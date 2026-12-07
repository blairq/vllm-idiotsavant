"""Fila ``llave HC int8`` de pruebas_q4.py: VLLM_Q4_HC_INT8 llego entero al servidor.

Con el servidor arriba, lee su registro y comprueba EN LOS DOS RANGOS de TP la linea
``[HC int8] rango R: N lecturas con pesos w8fh ...`` de vllm/idiotsavant/hc_int8_q4.py:
N = 81 (2 por capa + el mezclador final del tronco; la cabeza MTP no se convierte) y
la lectura de 1 fila por SK-55. MAL tambien si el registro dice que SK-55 no entra en
la placa o que su barrera llego al tope.
"""

import pathlib
import re

TP = 2
LECTURAS = 81
_CARGA = re.compile(
    r"\[HC int8\] rango (\d+): (\d+) lecturas con pesos w8fh \((\d+) de la cache .*?, "
    r"(\d+) convertidas\); ([\d.]+) MiB mas por placa .*?; 1 fila por (SK-55|SK-53 \+ SK-54)"
)


def revisar_texto(texto: str) -> tuple[bool, str]:
    rangos = {}
    for m in _CARGA.finditer(texto):
        rangos[int(m.group(1))] = (int(m.group(2)), int(m.group(3)), int(m.group(4)),
                                   float(m.group(5)), m.group(6))
    no_entra = "SK-55 no entra en la placa" in texto
    tope = "la barrera de SK-55 llego al tope" in texto
    ok = (sorted(rangos) == list(range(TP)) and not no_entra and not tope
          and all(n == LECTURAS and k == "SK-55" for n, _, _, _, k in rangos.values()))
    partes = [f"r{r}: {v[0]} lecturas ({v[1]} cache, {v[2]} convertidas) +{v[3]:.0f} MiB "
              f"1 fila por {v[4]}" for r, v in sorted(rangos.items())]
    fila = (f"llave HC int8 {'ok ' if ok else 'MAL'} VLLM_Q4_HC_INT8=1: "
            + ("; ".join(partes) if partes else "sin linea de carga")
            + ("; SK-55 NO ENTRA" if no_entra else "")
            + ("; BARRERA AL TOPE" if tope else ""))
    return ok, fila


def revisar_hc_int8(log: pathlib.Path, panel, modo: str) -> None:
    """Con la firma de las revisiones de pruebas_q4.py: anota la fila y corta si MAL."""
    ok, fila = revisar_texto(log.read_text(errors="replace"))
    panel.anotar(fila)
    if not ok:
        raise SystemExit(f"VLLM_Q4_HC_INT8=1 no llego entero al modelo: ver {log}")
