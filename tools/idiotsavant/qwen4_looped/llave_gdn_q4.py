"""Filas ``llave GDN`` de pruebas_q4.py: VLLM_Q4_GDN_SIN_CEROS / VLLM_Q4_GDN_SK70
llegaron enteras al servidor.

Con el servidor arriba, lee su registro y comprueba EN LOS DOS RANGOS de TP la linea
``[SK-70] GDN decode: N capas sin rellenos, M por sk70_gdn_decode1, S sin juntar`` de
vllm/idiotsavant/gdn_sk70_q4.py: N + S = 30 (las GDN), S <= 1 (con --a8 la capa 0 no
se junta: su in_proj_ba no comparte escala global con qkvz, COMO_PROBAR "W4A8") y
M = N con --gdn-sk70 o 0 sin ella. MAL tambien si un paso de decode volvio a Triton
con SK-70 prendida (``VLLM_Q4_GDN_SK70=1 pero``).
"""

import pathlib
import re

TP = 2
CAPAS_GDN = 30
_CARGA = re.compile(
    r"Worker_TP(\d+).*?\[SK-70\] GDN decode: (\d+) capas sin rellenos, (\d+) por "
    r"sk70_gdn_decode1, (\d+) sin juntar")
SUELTAS_MAX = 1


def revisar_texto(texto: str, sk70: bool) -> tuple[bool, str]:
    rangos = {int(r): (int(n), int(m), int(s)) for r, n, m, s in _CARGA.findall(texto)}
    triton = texto.count("VLLM_Q4_GDN_SK70=1 pero")
    ok = (sorted(rangos) == list(range(TP)) and triton == 0
          and all(n + s == CAPAS_GDN and s <= SUELTAS_MAX and m == (n if sk70 else 0)
                  for n, m, s in rangos.values()))
    nombre = "VLLM_Q4_GDN_SK70" if sk70 else "VLLM_Q4_GDN_SIN_CEROS"
    partes = [f"r{r}: {n} sin rellenos, {m} por sk70, {s} sin juntar"
              for r, (n, m, s) in sorted(rangos.items())]
    fila = (f"llave GDN    {'ok ' if ok else 'MAL'} {nombre}=1: "
            + ("; ".join(partes) if partes else "sin linea de carga")
            + f" (de {CAPAS_GDN}, a lo sumo {SUELTAS_MAX} sin juntar)"
            + (f"; {triton} pasos de decode por Triton" if triton else ""))
    return ok, fila


def _revisar(log: pathlib.Path, panel, sk70: bool) -> None:
    ok, fila = revisar_texto(log.read_text(errors="replace"), sk70)
    panel.anotar(fila)
    if not ok:
        raise SystemExit(f"la llave del GDN no llego entera al modelo: ver {log}")


def revisar_gdn_sin_ceros(log: pathlib.Path, panel) -> None:
    """Firma de las revisiones de pruebas_q4.py; con --gdn-sk70 la fila la hace
    revisar_gdn_sk70 (esta no se queja de las 30 por sk70)."""
    texto = log.read_text(errors="replace")
    sk70 = bool(re.search(r"\[SK-70\] GDN decode: \d+ capas sin rellenos, [1-9]",
                          texto))
    if not sk70:
        _revisar(log, panel, False)


def revisar_gdn_sk70(log: pathlib.Path, panel) -> None:
    _revisar(log, panel, True)
