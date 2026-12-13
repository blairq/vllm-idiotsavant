"""Las tareas cortadas de pensar_q4.py: loop literal o largo sin repetir.

    lanzar_q4.py herramienta pensar_cortadas --fondo -- datos/t/pensar/CONFIG

Una cortada (llego al tope de tokens o de tiempo) es ``loop literal`` si en el ultimo
tercio de su pensamiento (de la respuesta, si no hay pensamiento: nivel ``off``) un
tramo de al menos ``TRAMO`` caracteres aparece identico al menos ``VECES`` veces sin
solaparse; si no, ``largo sin repetir``. pensar_q4.py lo anota al medir; esta
herramienta lo calcula sobre los adjuntos de una corrida ya hecha
(``resultados.jsonl`` y ``adjuntos/NIVEL/ID.txt``), imprime una ``fila`` por nivel y
por nivel y grupo, y deja ``cortadas.jsonl`` en la carpeta de la corrida.
"""

from __future__ import annotations

import json
import pathlib
import sys

TRAMO = 200
VECES = 3
LOOP, LARGO = "loop literal", "largo sin repetir"


def loop_literal(texto: str, tramo: int = TRAMO, veces: int = VECES) -> bool:
    """Si en el ultimo tercio de ``texto`` un tramo de ``tramo`` caracteres aparece
    ``veces`` veces sin solaparse. Basta mirar tramos de largo exacto ``tramo``: uno
    mas largo repetido contiene uno de ese largo repetido."""
    cola = texto[len(texto) - (len(texto) + 2) // 3:]
    if len(cola) < tramo * veces:
        return False
    ultima: dict[str, int] = {}
    cuenta: dict[str, int] = {}
    for i in range(len(cola) - tramo + 1):
        w = cola[i:i + tramo]
        if w in ultima and i - ultima[w] < tramo:
            continue
        ultima[w] = i
        cuenta[w] = cuenta.get(w, 0) + 1
        if cuenta[w] >= veces:
            return True
    return False


def clase(pensamiento: str, respuesta: str) -> str:
    return LOOP if loop_literal(pensamiento or respuesta) else LARGO


def leer_adjunto(ruta: pathlib.Path) -> tuple[str, str]:
    """(pensamiento, respuesta) de un adjunto de pensar_q4.py."""
    texto = ruta.read_text(errors="replace")
    _, _, resto = texto.partition("=== pensamiento\n")
    pens, _, resp = resto.partition("\n\n=== respuesta\n")
    return pens, resp.removesuffix("\n")


def nombre_adjunto(tarea_id: str) -> str:
    return tarea_id.replace("/", "_") + ".txt"


def filas(cortadas: list[dict]) -> list[str]:
    """Una fila por nivel y una por nivel y grupo (solo los grupos con cortadas)."""
    out = []
    for nivel in dict.fromkeys(c["nivel"] for c in cortadas):
        de = [c for c in cortadas if c["nivel"] == nivel]
        n_loop = sum(c["corte"] == LOOP for c in de)
        out.append(f"cortadas {nivel:<6} {len(de)}: {LOOP} {n_loop}, {LARGO} "
                   f"{len(de) - n_loop}")
        for g in sorted({c["grupo"] for c in de}):
            dg = [c for c in de if c["grupo"] == g]
            nl = sum(c["corte"] == LOOP for c in dg)
            out.append(f"  cortadas {nivel}/{g:<8} {len(dg)}: {LOOP} {nl}, {LARGO} "
                       f"{len(dg) - nl}")
    return out


def clasificar(carpeta: pathlib.Path) -> list[dict]:
    """Las cortadas de una corrida, con su clase, leidas de sus adjuntos."""
    out = []
    for linea in (carpeta / "resultados.jsonl").read_text().splitlines():
        if not linea.strip():
            continue
        r = json.loads(linea)
        if not r["cortada"]:
            continue
        adjunto = carpeta / "adjuntos" / r["nivel"] / nombre_adjunto(r["id"])
        pens, resp = leer_adjunto(adjunto)
        out.append({"id": r["id"], "nivel": r["nivel"], "grupo": r["grupo"],
                    "pens": r["pens"], "corte": clase(pens, resp)})
    return out


def main(argv: list[str]) -> None:
    if len(argv) != 1:
        raise SystemExit("uso: pensar_cortadas.py CARPETA_DE_LA_CORRIDA")
    carpeta = pathlib.Path(argv[0]).resolve()
    if not (carpeta / "resultados.jsonl").exists():
        raise SystemExit(f"sin {carpeta / 'resultados.jsonl'}")
    cortadas = clasificar(carpeta)
    with (carpeta / "cortadas.jsonl").open("w") as f:
        for c in cortadas:
            f.write(json.dumps(c) + "\n")
    print(f"fila cortadas ok {len(cortadas)} en {carpeta} (tramo >= {TRAMO} "
          f"caracteres repetido >= {VECES} veces en el ultimo tercio)", flush=True)
    for fila in filas(cortadas):
        print(f"fila {fila}", flush=True)
    print(f"fila detalle en {carpeta / 'cortadas.jsonl'}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
