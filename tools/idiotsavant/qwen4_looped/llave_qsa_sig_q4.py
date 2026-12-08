"""Fila ``llave QSA sig`` de pruebas_q4.py: VLLM_Q4_QSA_SIG llego entero al servidor.

Con el servidor arriba, lee su registro y comprueba EN LOS DOS RANGOS de TP la linea
``[Q4 SIG] rango R: SK-61bf en N capas QSA (o_proj); MTP sin tocar: M`` de
vllm/idiotsavant/sig_q4.py con N = capas full_attention de layer_types del config del
modelo servido (q4-w4r368, o el de --modelo), y que corrio la primera compuerta por
SK-61bf (``[Q4 SIG] rango R: primera compuerta + int8 por SK-61bf (T filas)``). MAL si
el registro dice que SK-61bf no sirve alguna capa (la carga falla: no hay repliegue).
"""

import json
import pathlib
import re

import llave_a8_q4
import registro_servidor

TP = 2
_CARGA = re.compile(
    r"\[Q4 SIG\] rango (\d+): SK-61bf en (\d+) capas QSA \(o_proj\); "
    r"MTP sin tocar: (\d+)"
)
_NO_SIRVE = re.compile(r"\[Q4 SIG\] rango (\d+): SK-61bf NO SIRVE (\d+) capas QSA")
_PRIMERA = re.compile(
    r"\[Q4 SIG\] rango (\d+): primera compuerta \+ int8 por SK-61bf \((\d+) filas\)"
)


def revisar_texto(texto: str, cfg: dict) -> tuple[bool, str]:
    quiere = llave_a8_q4.esperado(cfg)["o_proj"]
    rangos = {int(r): (int(n), int(m)) for r, n, m in _CARGA.findall(texto)}
    primera = {int(r): int(t) for r, t in _PRIMERA.findall(texto)}
    no_sirve = _NO_SIRVE.findall(texto)
    ok = (
        not no_sirve
        and sorted(rangos) == list(range(TP))
        and all(n == quiere for n, _ in rangos.values())
        and sorted(primera) == list(range(TP))
    )
    partes = [
        f"r{r}: {n} capas (MTP {m}), primera con {primera.get(r, '-')} filas"
        for r, (n, m) in sorted(rangos.items())
    ] + [f"r{r}: NO SIRVE {n} capas" for r, n in no_sirve]
    fila = (
        f"llave QSA sig {'ok ' if ok else 'MAL'} VLLM_Q4_QSA_SIG=1 (quiere {quiere} "
        "capas): " + ("; ".join(partes) if partes else "sin linea de carga")
    )
    return ok, fila


def revisar_qsa_sig(
    log: pathlib.Path, panel, datos: pathlib.Path, modelo: pathlib.Path | None
) -> None:
    """Con la firma de las revisiones de pruebas_q4.py: anota la fila y corta si MAL."""
    carpeta = modelo if modelo is not None else datos / "q4-w4r368"
    cfg = json.loads((carpeta / "config.json").read_text())
    ok, fila = revisar_texto(registro_servidor.leer(log), cfg)
    panel.anotar(fila)
    if not ok:
        raise SystemExit(f"VLLM_Q4_QSA_SIG=1 no llego entero al modelo: ver {log}")
