"""Filas de las dos llaves de diagnostico del determinismo (fila 17 del TODO), con el
servidor arriba, leyendo su registro EN LOS DOS RANGOS de TP:

- ``llave QSA topk`` (VLLM_Q4_QSA_TOPK_ESTABLE): la seleccion del indexador QSA corrio
  por el sort estable (``[Q4 QSA topk] rango R: seleccion estable por torch.sort``).
- ``llave triton fijo`` (VLLM_TRITON_FORCE_FIRST_CONFIG, de vLLM): ningun autotune
  por tiempo; cada kernel con autotune anota su config fija
  (``[triton-autotune-disabled] kernel=K configs=N picked_index=I picked=C``).
"""

import pathlib
import re

TP = 2
_TOPK = re.compile(r"Worker_TP(\d+).*?\[Q4 QSA topk\] rango (\d+): seleccion estable "
                   r"por torch\.sort \(primera con (\d+) filas")
_FIJO = re.compile(r"Worker_TP(\d+).*?\[triton-autotune-disabled\] kernel=(\S+) "
                   r"configs=(\d+) picked_index=(\d+)")


def revisar_texto_topk(texto: str) -> tuple[bool, str]:
    vistos = {int(r): int(n) for r, _, n in _TOPK.findall(texto)}
    ok = sorted(vistos) == list(range(TP))
    partes = "; ".join(f"r{r}: primera con {n} filas"
                       for r, n in sorted(vistos.items()))
    return ok, (f"llave QSA topk {'ok ' if ok else 'MAL'} VLLM_Q4_QSA_TOPK_ESTABLE=1: "
                + (partes or "sin la linea [Q4 QSA topk]"))


def revisar_texto_fijo(texto: str) -> tuple[bool, str]:
    por_rango: dict[int, set[str]] = {}
    for r, k, _, _ in _FIJO.findall(texto):
        por_rango.setdefault(int(r), set()).add(k)
    ok = sorted(por_rango) == list(range(TP))
    partes = "; ".join(f"r{r}: {len(ks)} kernels"
                       for r, ks in sorted(por_rango.items()))
    return ok, (f"llave triton fijo {'ok ' if ok else 'MAL'} "
                "VLLM_TRITON_FORCE_FIRST_CONFIG=1: "
                + (partes or "ninguna linea [triton-autotune-disabled]"))


def revisar_qsa_topk(log: pathlib.Path, panel) -> None:
    ok, fila = revisar_texto_topk(log.read_text(errors="replace"))
    panel.anotar(fila)
    if not ok:
        raise SystemExit(f"VLLM_Q4_QSA_TOPK_ESTABLE=1 no llego a los dos rangos: "
                         f"ver {log}")


def revisar_triton_fijo(log: pathlib.Path, panel) -> None:
    ok, fila = revisar_texto_fijo(log.read_text(errors="replace"))
    panel.anotar(fila)
    if not ok:
        raise SystemExit(f"VLLM_TRITON_FORCE_FIRST_CONFIG=1 sin efecto en los dos "
                         f"rangos: ver {log}")


# ───────────── VLLM_Q4_VOLCADO_CAPAS ─────────────
_VOLCADO = re.compile(r"Worker_TP(\d+).*?\[Q4 volcado\] por capa, ultimo token de "
                      r"cada prefill, en (\S+)")


def revisar_texto_volcado(texto: str) -> tuple[bool, str]:
    vistos = dict(_VOLCADO.findall(texto))
    ok = sorted(int(r) for r in vistos) == list(range(TP))
    destino = next(iter(vistos.values()), "-")
    return ok, (f"llave volcado {'ok ' if ok else 'MAL'} VLLM_Q4_VOLCADO_CAPAS: "
                f"rangos {sorted(int(r) for r in vistos)} en {destino}")


def revisar_volcado(log: pathlib.Path, panel) -> None:
    ok, fila = revisar_texto_volcado(log.read_text(errors="replace"))
    panel.anotar(fila)
    if not ok:
        raise SystemExit(f"VLLM_Q4_VOLCADO_CAPAS no llego a los dos rangos: ver {log}")


def comparar_volcados(carpeta: pathlib.Path, t: int, panel, n: int = 3) -> list[str]:
    """Despues de la bateria: los ultimos ``n`` volcados de prefill con ``t`` filas
    de cada rango (el pedido de prosa medido y sus dos repeticiones), cada uno contra
    el primero: en que capa se separa el estado del ultimo token. Una fila por
    rango; devuelve las filas."""
    import numpy as np

    filas = []
    for r in range(TP):
        rutas = sorted(carpeta.glob(f"r{r}_*_T{t}.npz"))[-n:]
        if len(rutas) < 2:
            fila = (f"volcado      MAL r{r}: {len(rutas)} prefills de {t} filas en "
                    f"{carpeta}")
        else:
            datos = []
            for ruta in rutas:
                with np.load(ruta) as z:
                    datos.append({k: z[k] for k in z.files})
            partes = []
            for i, d in enumerate(datos[1:], 1):
                capa, dif, cual = _primera_distinta(datos[0], d)
                partes.append(f"{i} vs 0: " + ("iguales" if capa is None else
                                               f"capa {capa} ({cual}, {dif:.3g})"))
            igual = all(p.endswith("iguales") for p in partes)
            fila = (f"volcado      {'ok ' if igual else 'MAL'} r{r} {len(rutas)} "
                    f"prefills de {t}: " + "; ".join(partes))
        panel.anotar(fila)
        filas.append(fila)
    return filas


def _primera_distinta(a: dict, b: dict) -> tuple[int | None, float, str]:
    import numpy as np

    for i, c in enumerate(a["capas"]):
        for nombre in ("h", "b"):
            x, y = a[nombre][i], b[nombre][i]
            if not np.array_equal(x, y):
                return int(c), float(np.max(np.abs(x - y))), nombre
    return None, 0.0, "-"
