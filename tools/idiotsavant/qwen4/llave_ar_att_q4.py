"""Fila ``llave AR att`` de pruebas_q4.py: VLLM_Q4_AR_ATT llego entero al servidor.

Con el servidor arriba, lee su registro y comprueba EN LOS DOS RANGOS de TP que:
el P2P de vllm/idiotsavant/ar_q4.py quedo armado (``[Q4 AR MoE] P2P listo (rank R,
...``, ahora al cargar), que vllm/idiotsavant/placas_q4.py paso la suma de la atencion
al decoder en todas las capas del config del modelo servido (``[Q4 AR att] rango R:
suma de la atencion en el decoder en N capas``) y que corrio la primera suma exacta
por P2P (``[Q4 AR att] primera suma exacta por P2P (rank R, N filas, ...``) con menos
de 64 filas. MAL tambien si el registro dice ``P2P desactivado``, ``P2P NO SE ARMA``
o ``NO SIRVE`` (con la llave no hay repliegue: la carga falla).
"""

import json
import pathlib
import re

import registro_servidor

TP = 2
_LISTO = re.compile(r"\[Q4 AR MoE\] P2P listo \(rank (\d+),")
_CARGA = re.compile(
    r"\[Q4 AR att\] rango (\d+): suma de la atencion en el decoder en (\d+) capas"
)
_PRIMERA = re.compile(
    r"\[Q4 AR att\] primera suma exacta por P2P \(rank (\d+), "
    r"(\d+) filas, ancho (\d+)\)"
)


def _capas(cfg: dict) -> int:
    return len(cfg.get("text_config", cfg)["layer_types"])


def revisar_texto(texto: str, cfg: dict) -> tuple[bool, str]:
    quiere = _capas(cfg)
    listos = sorted({int(r) for r in _LISTO.findall(texto)})
    carga = {int(r): int(n) for r, n in _CARGA.findall(texto)}
    primera = {int(r): (int(m), int(h)) for r, m, h in _PRIMERA.findall(texto)}
    apagado = "[Q4 AR MoE] P2P desactivado" in texto
    falla = "[Q4 AR att]" in texto and ("NO SE ARMA" in texto or "NO SIRVE" in texto)
    ok = (
        listos == list(range(TP))
        and sorted(carga) == list(range(TP))
        and all(n == quiere for n in carga.values())
        and sorted(primera) == list(range(TP))
        and all(m < 64 for m, _ in primera.values())
        and not apagado
        and not falla
    )
    partes = [
        f"r{r}: {carga.get(r, '-')} capas, primera {m} filas x {h}"
        for r, (m, h) in sorted(primera.items())
    ]
    fila = (
        f"llave AR att {'ok ' if ok else 'MAL'} VLLM_Q4_AR_ATT=1 (quiere {quiere} "
        f"capas): P2P listo en {listos}; "
        + ("; ".join(partes) if partes else "sin primera suma exacta")
        + ("; P2P DESACTIVADO" if apagado else "")
        + ("; NO SE ARMA / NO SIRVE" if falla else "")
    )
    return ok, fila


def revisar_ar_att(
    log: pathlib.Path, panel, datos: pathlib.Path, modelo: pathlib.Path | None
) -> None:
    """Con la firma de las revisiones de pruebas_q4.py: anota la fila y corta si MAL."""
    import llaves_q4

    carpeta = modelo if modelo is not None else datos / llaves_q4.CANDIDATA["modelo"]
    cfg = json.loads((carpeta / "config.json").read_text())
    ok, fila = revisar_texto(registro_servidor.leer(log), cfg)
    panel.anotar(fila)
    if not ok:
        raise SystemExit(f"VLLM_Q4_AR_ATT=1 no llego entero al modelo: ver {log}")
