"""Tabla PLE en int4 por grupos de 32 (decision del 07-12, DECISIONES fila 10).

`medir`: sobre filas al azar de la tabla FP8 servida (CPU, por mmap), el error de las
cuentas enteras propuestas para el kernel de busqueda (`int4g32m`, `int4g32p` de
estudio_ple) contra int4g32 con escalas fp32 (la que simulo `--ple-variantes`), y el
de int4g32 contra el FP8, por fila y en total. Escribe un JSON.

El conversor FP8 -> int4 se escribe aca cuando el formato quede fijado (fila 32).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import estudio_ple  # noqa: E402

VARIANTES = ("int4g32m", "int4g32p")


def medir_filas(x: torch.Tensor) -> dict:
    """x [n, 128] fp32 (FP8 decodificado). Error relativo total (|y - r| / |x| sobre
    todo) y mediana y p99 por fila, con r = int4g32 escalas fp32; mas los nibbles de
    int4g32m iguales a los de int4g32."""
    ref = estudio_ple.variante_filas(x, "int4g32")
    nx = x.norm(dim=-1).clamp_min(1e-30)

    def err(y, r):
        d = (y - r).norm(dim=-1)
        f = (d / nx).numpy()
        return {
            "total": float(d.square().sum().sqrt() / nx.square().sum().sqrt()),
            "mediana": float(np.median(f)),
            "p99": float(np.quantile(f, 0.99)),
            "max": float(f.max()),
        }

    out = {"filas": int(x.shape[0]), "int4g32_vs_fp8": err(ref, x)}
    s = x.reshape(len(x), -1, 32).abs().amax(-1).clamp_min(1e-30) / 7
    q_ref = (x.reshape(len(x), -1, 32) / s[..., None]).round().clamp(-7, 7)
    for v in VARIANTES:
        y = estudio_ple.variante_filas(x, v)
        out[v] = {"vs_int4g32": err(y, ref), "vs_fp8": err(y, x)}
        if v == "int4g32m":
            q, _, _ = estudio_ple.int4g32_partes(x, v)
            out[v]["nibbles_iguales"] = bool(
                torch.equal(q.reshape(q_ref.shape).float(), q_ref)
            )
    return out


def medir(fp8: str, n: int, semilla: int) -> dict:
    t, _ = estudio_ple.tabla(fp8)
    rng = np.random.default_rng(semilla)
    ids = np.sort(rng.choice(t.filas_total, n, replace=False))
    x = torch.from_numpy(t.filas(ids))
    r = medir_filas(x)
    r.update({"fuente": fp8, "semilla": semilla, "filas_tabla": int(t.filas_total)})
    return r


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="modo", required=True)
    m = sub.add_parser("medir")
    m.add_argument("--fp8", required=True, help="carpeta con la tabla FP8 servida")
    m.add_argument("--muestra", type=int, default=262_144)
    m.add_argument("--semilla", type=int, default=0)
    m.add_argument("--salida", required=True)
    a = ap.parse_args()
    r = medir(a.fp8, a.muestra, a.semilla)
    pathlib.Path(a.salida).write_text(json.dumps(r, indent=1))
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
