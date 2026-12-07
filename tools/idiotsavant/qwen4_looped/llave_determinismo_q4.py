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
