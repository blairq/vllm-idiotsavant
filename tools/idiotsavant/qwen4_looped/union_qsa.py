"""U: la union de los grupos de 4 que elige el indexador de la QSA por bloque de filas
vecinas, para decidir si vale un kernel de prefill que recorra U una vez por bloque.

    python tools/idiotsavant/qwen4_looped/union_qsa.py DIR [--filas 8 16 32]

Lee los volcados ``DIR/sel_cCC.npy`` (uint8: ``np.packbits`` de las marcas [V, n, G]
de los grupos elegidos por fila; V ventanas, n filas desde ``desde`` del archivo
``DIR/sel.json``, G = grupos) y da por capa y por tamano de bloque: la media y el p90 de
U, el largo medio de la lista por fila (grupos) y el factor de trafico
``filas * lista / U`` (cuanto menos se leeria la KV que hoy, con sk58, una vez por
fila).

El volcado no existe todavia: lo escribe ``marcas_grupos`` desde la salida del indexador
(tokens elegidos [.., n, 2051], -1 = ninguno), en el gancho ``_indexer`` de
simular_w4a8.py o en ``_run_qsa`` del servidor. Ver ESTADO, "Diseno por union de
listas".
"""

from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

GRUPO = 4


def marcas_grupos(sel: np.ndarray, n: int) -> np.ndarray:
    """Tokens elegidos [..., filas, k] (-1 = ninguno, 0..n-1) -> bool [..., filas, G]
    con G = ceil(n / 4): el grupo de cada token elegido (la cola de la expansion cae en
    su grupo, como la leeria un kernel por grupos)."""
    sel = np.asarray(sel)
    G = -(-n // GRUPO)
    m = np.zeros(sel.shape[:-1] + (G + 1,), bool)
    g = np.where(sel >= 0, sel // GRUPO, G)
    np.put_along_axis(m, g.astype(np.int64), True, axis=-1)
    return m[..., :G]


def union_por_bloque(marcas: np.ndarray, filas: int) -> tuple[np.ndarray, np.ndarray]:
    """marcas bool [n, G] -> (U [bloques], suma de las listas del bloque [bloques]), en
    bloques de ``filas`` filas seguidas (el ultimo, si queda corto, no cuenta)."""
    n = marcas.shape[0] // filas * filas
    b = marcas[:n].reshape(-1, filas, marcas.shape[-1])
    return b.any(1).sum(-1), b.sum((1, 2))


def resumen(marcas: np.ndarray, filas: int) -> dict:
    """marcas bool [V, n, G]: U medio, p90, lista media por fila y factor de trafico."""
    us, listas = zip(*(union_por_bloque(m, filas) for m in marcas))
    u = np.concatenate(us).astype(np.float64)
    s = np.concatenate(listas).astype(np.float64)
    return {"filas": filas, "bloques": int(len(u)), "U_media": float(u.mean()),
            "U_p90": float(np.percentile(u, 90)),
            "lista_media": float(s.mean() / filas),
            "factor": float(s.sum() / u.sum())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dir")
    ap.add_argument("--filas", type=int, nargs="+", default=[8, 16, 32])
    a = ap.parse_args()
    d = pathlib.Path(a.dir)
    meta = json.loads((d / "sel.json").read_text())
    for ruta in sorted(d.glob("sel_c*.npy")):
        bits = np.load(ruta)
        marcas = np.unpackbits(bits, axis=-1, count=meta["G"]).astype(bool)
        for f in a.filas:
            r = resumen(marcas, f)
            print(f"{ruta.stem} filas {f}: U media {r['U_media']:.0f} (p90 "
                  f"{r['U_p90']:.0f}), lista por fila {r['lista_media']:.0f} grupos, "
                  f"trafico / {r['factor']:.1f} ({r['bloques']} bloques, desde "
                  f"{meta['desde']})")


if __name__ == "__main__":
    main()
