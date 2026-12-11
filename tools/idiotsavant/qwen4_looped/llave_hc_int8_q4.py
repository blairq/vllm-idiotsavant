"""Fila ``llave HC int8`` de pruebas_q4.py: VLLM_Q4_HC_INT8 llego entero al servidor.

Con el servidor arriba, lee su registro y comprueba EN LOS DOS RANGOS de TP la linea
``[HC int8] rango R: N lecturas con pesos w8fh ...`` de vllm/idiotsavant/hc_int8_q4.py:
N = 81 (2 por capa + el mezclador final del tronco; la cabeza MTP no se convierte) y
la lectura de 1 fila por SK-55. MAL tambien si el registro dice que SK-55 no entra en
la placa o que su barrera llego al tope. Con ``--hc-a8`` la lectura de 1 a 16 filas va por
SK-81 (fila ``llave HC a8``, ``revisar_hc_a8``) y la de ``llave HC int8`` pide SK-81 en vez
de SK-55.
"""

import os
import pathlib
import re

import registro_servidor

TP = 2
LECTURAS = 81
# Tope de filas por SK-81, leido del codigo servido (hc_int8_q4.FILAS_SK81) para que la
# revision no quede atras si cambia (pasaba con 16 fijo; el 09-12 subio a 48 por tiles).
FILAS_SK81 = re.search(
    r"^FILAS_SK81 = (\d+)", (pathlib.Path(__file__).resolve().parents[3]
                             / "vllm/idiotsavant/hc_int8_q4.py").read_text(), re.M).group(1)
_CARGA = re.compile(
    r"\[HC int8\] rango (\d+): (\d+) lecturas con pesos w8fh \((\d+) de la cache .*?, "
    r"(\d+) convertidas\); ([\d.]+) MiB mas por placa .*?; 1 fila por (SK-55|SK-81|SK-53 \+ SK-54)"
)


def revisar_texto(texto: str, a8: bool = False) -> tuple[bool, str]:
    rangos = {}
    for m in _CARGA.finditer(texto):
        rangos[int(m.group(1))] = (int(m.group(2)), int(m.group(3)), int(m.group(4)),
                                   float(m.group(5)), m.group(6))
    no_entra = "SK-55 no entra en la placa" in texto
    tope = "la barrera de SK-55 llego al tope" in texto
    ok = (sorted(rangos) == list(range(TP)) and not no_entra and not tope and m is not None
          and all(n == LECTURAS and k == ("SK-81" if a8 else "SK-55")
                  for n, _, _, _, k in rangos.values()))
    partes = [f"r{r}: {v[0]} lecturas ({v[1]} cache, {v[2]} convertidas) +{v[3]:.0f} MiB "
              f"1 fila por {v[4]}" for r, v in sorted(rangos.items())]
    fila = (f"llave HC int8 {'ok ' if ok else 'MAL'} VLLM_Q4_HC_INT8=1: "
            + ("; ".join(partes) if partes else "sin linea de carga")
            + ("; SK-55 NO ENTRA" if no_entra else "")
            + ("; BARRERA AL TOPE" if tope else ""))
    return ok, fila


def revisar_hc_int8(log: pathlib.Path, panel, modo: str) -> None:
    """Con la firma de las revisiones de pruebas_q4.py: anota la fila y corta si MAL."""
    texto = registro_servidor.leer(log)
    ok, fila = revisar_texto(texto, a8=os.environ.get("VLLM_Q4_HC_A8") == "1")
    panel.anotar(fila)
    if not ok:
        raise SystemExit(f"VLLM_Q4_HC_INT8=1 no llego entero al modelo: ver {log}")


def revisar_texto_a8(texto: str) -> tuple[bool, str]:
    """Fila ``llave HC a8``: en los dos rangos, la lectura de 1 fila por SK-81 (entrada
    int8, receta w8a8h16, sin barreras) y la linea de cuantas filas van por SK-81
    (1 a FILAS_SK81; mas, el prefill, por bf16)."""
    rangos = {int(m.group(1)): m.group(6) for m in _CARGA.finditer(texto)}
    rep = "el repeat de los embeddings va dentro" in texto
    m = re.search(r"\[HC a8\] varias filas por SK-81 \(1 a (\d+);", texto)
    ok = (sorted(rangos) == list(range(TP)) and m is not None and m.group(1) == FILAS_SK81
          and all(k == "SK-81" for k in rangos.values()))
    partes = [f"r{r} {k}" for r, k in sorted(rangos.items())]
    fila = (f"llave HC a8   {'ok ' if ok else 'MAL'} VLLM_Q4_HC_A8=1 (w8a8h16): "
            + ("; ".join(partes) if partes else "sin linea de carga")
            + ("; repeat adentro" if rep else "; repeat afuera")
            + (f"; 1 a {m.group(1)} filas por SK-81" if m else "; varias filas ?"))
    return ok, fila


def revisar_hc_a8(log: pathlib.Path, panel, modo: str) -> None:
    ok, fila = revisar_texto_a8(registro_servidor.leer(log))
    panel.anotar(fila)
    if not ok:
        raise SystemExit(f"VLLM_Q4_HC_A8=1 no llego entero al modelo: ver {log}")
