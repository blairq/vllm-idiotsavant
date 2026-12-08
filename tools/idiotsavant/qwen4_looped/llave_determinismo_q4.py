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

import registro_servidor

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
    ok, fila = revisar_texto_topk(registro_servidor.leer(log))
    panel.anotar(fila)
    if not ok:
        raise SystemExit(f"VLLM_Q4_QSA_TOPK_ESTABLE=1 no llego a los dos rangos: "
                         f"ver {log}")


_ORDEN = re.compile(r"Worker_TP(\d+).*?\[Q4 MoE orden\] rango (\d+): orden por "
                    r"experto estable \(primera con (\d+) posiciones")


def revisar_texto_orden(texto: str) -> tuple[bool, str]:
    vistos = {int(r): int(n) for r, _, n in _ORDEN.findall(texto)}
    ok = sorted(vistos) == list(range(TP))
    partes = "; ".join(f"r{r}: primera con {n} posiciones"
                       for r, n in sorted(vistos.items()))
    return ok, (f"llave MoE orden {'ok ' if ok else 'MAL'} "
                "VLLM_Q4_MOE_ORDEN_ESTABLE=1: "
                + (partes or "sin la linea [Q4 MoE orden]"))


def revisar_moe_orden(log: pathlib.Path, panel) -> None:
    ok, fila = revisar_texto_orden(registro_servidor.leer(log))
    panel.anotar(fila)
    if not ok:
        raise SystemExit(f"VLLM_Q4_MOE_ORDEN_ESTABLE=1 no llego a los dos rangos: "
                         f"ver {log}")


_ORDEN_SK = re.compile(r"Worker_TP(\d+).*?\[Q4 MoE orden SK\] rango (\d+): SK-91")


def revisar_texto_orden_sk(texto: str) -> tuple[bool, str]:
    rangos = sorted({int(r) for r, _ in _ORDEN_SK.findall(texto)})
    ok = rangos == list(range(TP)) and "[Q4 MoE orden SK] VLLM_Q4" not in texto
    return ok, (f"llave MoE orden SK {'ok ' if ok else 'MAL'} VLLM_Q4_MOE_ORDEN_SK=1: "
                f"SK-91 cargado en rangos {rangos}")


def revisar_moe_orden_sk(log: pathlib.Path, panel) -> None:
    ok, fila = revisar_texto_orden_sk(registro_servidor.leer(log))
    panel.anotar(fila)
    if not ok:
        raise SystemExit(f"VLLM_Q4_MOE_ORDEN_SK=1 no llego a los dos rangos: ver {log}")


def revisar_triton_fijo(log: pathlib.Path, panel) -> None:
    ok, fila = revisar_texto_fijo(registro_servidor.leer(log))
    panel.anotar(fila)
    if not ok:
        raise SystemExit(f"VLLM_TRITON_FORCE_FIRST_CONFIG=1 sin efecto en los dos "
                         f"rangos: ver {log}")


# ───────────── VLLM_Q4_VOLCADO_CAPAS ─────────────
_VOLCADO = re.compile(r"Worker_TP(\d+).*?\[Q4 volcado\] por capa y etapa, cada "
                      r"prefill, en (\S+)")
# el orden en que corren las etapas dentro de una capa (volcado_capas_q4.ETAPAS)
ETAPAS = ("ple", "lect_att", "qsa_ids", "att_ent", "att", "lect_moe", "router_ids",
          "router_pesos", "moe_q1", "moe_e1", "moe_orden", "moe_eids", "moe_c1",
          "moe_q2", "moe_e2", "moe_c3", "moe_pre", "moe", "salida_h", "salida_b")
ENTERAS = ("qsa_ids", "router_ids", "moe_q1", "moe_orden", "moe_eids", "moe_q2")


def revisar_texto_volcado(texto: str) -> tuple[bool, str]:
    vistos = dict(_VOLCADO.findall(texto))
    ok = sorted(int(r) for r in vistos) == list(range(TP))
    destino = next(iter(vistos.values()), "-")
    return ok, (f"llave volcado {'ok ' if ok else 'MAL'} VLLM_Q4_VOLCADO_CAPAS: "
                f"rangos {sorted(int(r) for r in vistos)} en {destino}")


def revisar_volcado(log: pathlib.Path, panel) -> None:
    ok, fila = revisar_texto_volcado(registro_servidor.leer(log))
    panel.anotar(fila)
    if not ok:
        raise SystemExit(f"VLLM_Q4_VOLCADO_CAPAS no llego a los dos rangos: ver {log}")


def _orden(clave: tuple[int, str]) -> tuple[int, int]:
    capa, etapa = clave
    return capa, ETAPAS.index(etapa) if etapa in ETAPAS else len(ETAPAS)


def leer_volcado(ruta: pathlib.Path) -> dict:
    """{(capa, etapa): {"fila", "suma", "norma"}} de un archivo de volcado."""
    import numpy as np

    salida: dict = {}
    with np.load(ruta) as z:
        for k in z.files:
            if k == "T":
                continue
            capa, etapa, campo = k.split("|")
            salida.setdefault((int(capa), etapa), {})[campo] = z[k]
    return salida


def diferencias(a: dict, b: dict) -> list[dict]:
    """Las etapas que difieren entre dos volcados, en el orden en que corren: capa,
    etapa, si es de enteros, |max| en la fila del ultimo token (o cuantos enteros
    cambian), la primera posicion cuya huella difiere y cuantas posiciones."""
    import numpy as np

    salida = []
    for clave in sorted(set(a) & set(b), key=_orden):
        x, y = a[clave], b[clave]
        filas = np.flatnonzero((x["suma"] != y["suma"]) | (x["norma"] != y["norma"]))
        ultima = not np.array_equal(x["fila"], y["fila"])
        if not ultima and not filas.size:
            continue
        entera = clave[1] in ENTERAS
        if entera:
            mag = float(np.count_nonzero(x["fila"] != y["fila"]))
        else:
            mag = float(np.max(np.abs(x["fila"].astype(np.float64)
                                      - y["fila"].astype(np.float64))))
        salida.append({"capa": clave[0], "etapa": clave[1], "entera": entera,
                       "ultima": ultima, "mag": mag,
                       "pos": int(filas[0]) if filas.size else None,
                       "n_pos": int(filas.size), "T": int(x["suma"].shape[0])})
    return salida


def describir(d: dict | None) -> str:
    if d is None:
        return "sin diferencia"
    ult = ((f"{int(d['mag'])} ids distintos" if d["entera"] else f"{d['mag']:.3g}")
           if d["ultima"] else "igual")
    pos = "-" if d["pos"] is None else f"{d['pos']}/{d['T']} ({d['n_pos']} pos)"
    return (f"capa {d['capa']} {d['etapa']}{' (ids)' if d['entera'] else ''}: "
            f"ultimo token {ult}, nace en pos {pos}")


def bloque_marlin(filas: int) -> int:
    """moe_q4.bloque_marlin(filas, LB_INT8): 9 slots, 257 expertos, minimo 16."""
    for b in (8, 16, 32, 48, 64):
        if filas * 9 / 257 / b < 0.9:
            break
    return max(b, 16)


def fila_moe(d: dict, capa: int, p: int) -> str:
    """Los expertos y pesos del token ``p`` en la capa y donde caen sus 9 slots en el
    orden por experto (bloque y lugar dentro del bloque), si el volcado los trae."""
    import numpy as np

    ids, pesos = d.get((capa, "router_ids"), {}), d.get((capa, "router_pesos"), {})
    orden = d.get((capa, "moe_orden"), {})
    if "todo" not in ids:
        return f"  token {p} capa {capa}: sin router en el volcado"
    e = ids["todo"][p].tolist()
    w = [f"{x:.4g}" for x in pesos["todo"][p]] if "todo" in pesos else []
    texto = f"  token {p} capa {capa}: expertos {e} pesos {w}"
    if "fila" in orden:
        o, bloque = orden["fila"], bloque_marlin(len(ids["suma"]))
        lugares = []
        for k in range(len(e)):
            donde = np.flatnonzero(o == p * len(e) + k)
            lugares.append("-" if not donde.size else
                           f"{int(donde[0]) // bloque}:{int(donde[0]) % bloque}")
        texto += f"; bloque {bloque}, bloque:lugar de cada slot {lugares}"
    return texto


def comparar_volcados(carpeta: pathlib.Path, t: int, panel, n: int = 3,
                      adjunto=None, exigir_orden: bool = False) -> list[str]:
    """Despues de la bateria: los ultimos ``n`` volcados de prefill con ``t`` filas
    de cada rango (el pedido de prosa medido y sus dos repeticiones), cada uno contra
    el primero. Una fila por rango y comparacion con la primera etapa que difiere
    (capa, etapa, si son ids, magnitud en el ultimo token y la posicion donde nace) y
    una fila de resumen con el rango donde aparece antes. ``adjunto(sufijo, texto)``
    guarda las primeras 40 diferencias de cada comparacion. Con ``exigir_orden``
    (VLLM_Q4_MOE_ORDEN_ESTABLE) la fila ``orden`` es MAL si ``moe_orden`` cambia entre
    pasadas en alguna capa."""
    import numpy as np

    filas, primeras, detalle = [], [], []
    for r in range(TP):
        rutas = sorted(carpeta.glob(f"r{r}_*_T{t}.npz"))[-n:]
        if len(rutas) < 2:
            fila = (f"volcado      MAL r{r}: {len(rutas)} prefills de {t} filas en "
                    f"{carpeta}")
            panel.anotar(fila)
            filas.append(fila)
            continue
        datos = [leer_volcado(ruta) for ruta in rutas]
        capas_orden = sorted(c for c, e in datos[0] if e == "moe_orden")
        distintas = sorted({c for d in datos[1:] for c in capas_orden
                            if (c, "moe_orden") in d and not np.array_equal(
                                datos[0][(c, "moe_orden")]["fila"],
                                d[(c, "moe_orden")]["fila"])})
        if capas_orden:
            mal = exigir_orden and bool(distintas)
            fila = (f"volcado      orden {'MAL' if mal else 'ok '} r{r}: moe_orden "
                    + (f"distinto en {len(distintas)} de {len(capas_orden)} capas "
                       f"(primera {distintas[0]})" if distintas else
                       f"igual en las {len(capas_orden)} capas")
                    + ("" if exigir_orden else " (sin la llave)"))
            panel.anotar(fila)
            filas.append(fila)
        for i, d in enumerate(datos[1:], 1):
            difs = diferencias(datos[0], d)
            primera = difs[0] if difs else None
            if primera is not None:
                primeras.append((_orden((primera["capa"], primera["etapa"])), r, i,
                                 primera))
            detalle.append(f"r{r} {i} vs 0 ({rutas[0].name} / {rutas[i].name}), "
                           f"{len(datos[0])} etapas, {len(difs)} distintas:")
            detalle += ["  " + describir(x) for x in difs[:40]]
            if primera is not None and primera["pos"] is not None:
                for nombre, dd in (("0", datos[0]), (str(i), d)):
                    detalle.append(f"  pasada {nombre}:" + fila_moe(
                        dd, primera["capa"], primera["pos"]))
            fila = (f"volcado      {'ok ' if primera is None else 'MAL'} r{r} {i}v0: "
                    + describir(primera))
            panel.anotar(fila)
            filas.append(fila)
    if primeras:
        _, r, i, p = min(primeras, key=lambda x: x[0])
        fila = (f"volcado      primera: r{r} {i}v0 capa {p['capa']} {p['etapa']}"
                f"{' (ids)' if p['entera'] else ''}")
        panel.anotar(fila)
        filas.append(fila)
    if adjunto is not None and detalle:
        ruta = adjunto("volcado", "\n".join(detalle) + "\n")
        if ruta is not None:
            panel.anotar(f"volcado      detalle en {ruta.name}")
    return filas
