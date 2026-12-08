"""Fila ``llave GEMV`` de pruebas_q4.py: VLLM_Q4_GEMV llego entero al servidor.

Con el servidor arriba, lee su registro y comprueba EN LOS DOS RANGOS de TP la linea
``[Q4 GEMV] rango R: SK-60 en N lineales (...; hoja=n ...); ...`` de
vllm/idiotsavant/gemv_q4.py: las cuatro lineales grandes del tronco (in_proj_qkvz,
out_proj, qkv_proj, o_proj) por SK-60 en todas sus capas segun layer_types del config
del modelo servido (q4-w4r368, o el de --modelo), hasta 16 filas, y que corrio el
primer SK-60 de 1 fila. MAL si el registro dice que SK-60 no sirve alguna lineal (la
carga falla: con la llave no hay repliegue). in_proj_ba e index_qk_proj juntadas no se
llaman: solo se informa cuantas.
"""

import json
import pathlib
import re

import llave_a8_q4
import registro_servidor

TP = 2
GRANDES = ("in_proj_qkvz", "out_proj", "qkv_proj", "o_proj")
_CARGA = re.compile(
    r"\[Q4 GEMV\] rango (\d+): SK-60 en (\d+) lineales "
    r"\(T <= (\d+); ((?:\w+=\d+ ?)*)\); "
    r"escalas int16 max (\d+), columnas con peor caso int32 de Marlin >= 2\^31: "
    r"(\d+) de (\d+); juntadas sin llamar: (\d+)"
)
_NO_SIRVE = re.compile(r"\[Q4 GEMV\] rango (\d+): SK-60 NO SIRVE (\d+) lineales")
FILAS = 16
_PRIMERO = re.compile(r"\[Q4 GEMV\] rango (\d+): primer SK-60 \((\d+) filas")


def revisar_texto(texto: str, cfg: dict) -> tuple[bool, str]:
    quiere = {h: v for h, v in llave_a8_q4.esperado(cfg).items() if h in GRANDES}
    rangos = {}
    for m in _CARGA.finditer(texto):
        cuentas = dict(
            (h, int(v)) for h, v in (c.split("=") for c in m.group(4).split())
        )
        rangos[int(m.group(1))] = (cuentas, int(m.group(5)), int(m.group(6)),
                                   int(m.group(7)), int(m.group(8)), int(m.group(3)))
    filas: dict[int, set] = {}
    for r, t in _PRIMERO.findall(texto):
        filas.setdefault(int(r), set()).add(int(t))
    no_sirve = _NO_SIRVE.findall(texto)
    ok = not no_sirve and sorted(rangos) == list(range(TP)) and all(
        {h: c.get(h, 0) for h in GRANDES} == quiere and 1 in filas.get(r, set())
        and tope == FILAS
        for r, (c, *_, tope) in rangos.items()
    )
    partes = [
        f"r{r}: {' '.join(f'{h}={c.get(h, 0)}' for h in GRANDES)} "
        f"(T <= {tope}; juntadas {fuera}; max s16 {smax}; riesgo int32 Marlin "
        f"{riesgo}/{cols}); filas {sorted(filas.get(r, set()))}"
        for r, (c, smax, riesgo, cols, fuera, tope) in sorted(rangos.items())
    ] + [f"r{r}: NO SIRVE {n} lineales" for r, n in no_sirve]
    fila = (f"llave GEMV   {'ok ' if ok else 'MAL'} VLLM_Q4_GEMV=1 (quiere "
            f"{' '.join(f'{h}={v}' for h, v in quiere.items())}): "
            + ("; ".join(partes) if partes else "sin linea de carga"))
    return ok, fila


def revisar_gemv(log: pathlib.Path, panel, datos: pathlib.Path,
                 modelo: pathlib.Path | None) -> None:
    """Con la firma de las revisiones de pruebas_q4.py: anota la fila y corta si MAL."""
    carpeta = modelo if modelo is not None else datos / "q4-w4r368"
    cfg = json.loads((carpeta / "config.json").read_text())
    ok, fila = revisar_texto(registro_servidor.leer(log), cfg)
    panel.anotar(fila)
    if not ok:
        raise SystemExit(f"VLLM_Q4_GEMV=1 no llego entero al modelo: ver {log}")
