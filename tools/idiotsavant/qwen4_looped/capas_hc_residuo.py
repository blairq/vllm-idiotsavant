"""Capa por capa: cuanto se separa el residuo de dos corridas de simular_w4a8.py.

Lee los residuos que deja `simular_w4a8.py --guardar-residuo DIR` (cXXp0.npy, bits
bf16 [ventanas, posiciones, 8192]) de dos corridas A y B y, por capa, da

  rel      sqrt(media por posicion de ||hA - hB||^2 / ||hB||^2)
  crec     rel de la capa / rel de la anterior

y, con --fp, lo mismo de B contra la referencia fp32 de `capas/base32` (ventanas 0
y 1, las mismas posiciones: base32 es de calib.eval.npy[:2, :2048]). Solo CPU.

    .venv/bin/python tools/idiotsavant/qwen4_looped/capas_hc_residuo.py \\
        --a datos/sim/residuo/hc_d1_w8a8h16 --b datos/sim/residuo/hc_d1_bf16 --fp
"""

import argparse
import pathlib

import numpy as np

AQUI = pathlib.Path(__file__).resolve().parent
DATOS = AQUI.parents[3] / "datos"
BASE32 = DATOS / "t" / "capas" / "base32"
PASO, LARGO = 4, 2048


def _f32(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def rel(a, b):
    num = np.square(a.astype(np.float64) - b).sum(-1)
    den = np.square(b.astype(np.float64)).sum(-1)
    return float(np.sqrt((num / den).mean()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--fp", action="store_true", help="B contra base32 (fp32)")
    a = ap.parse_args()
    A, B = pathlib.Path(a.a), pathlib.Path(a.b)
    capas = sorted(p.stem for p in B.glob("c*p0.npy"))
    print("capa\trel_A_B\tcrec\trel_B_fp\tcrec_fp")
    prev = prev_fp = None
    for c in capas:
        hb = _f32(np.load(B / f"{c}.npy"))
        ha = _f32(np.load(A / f"{c}.npy"))
        r = rel(ha, hb)
        fila = f"{c}\t{r:.3e}\t{r / prev:.3f}" if prev else f"{c}\t{r:.3e}\t-"
        prev = r
        if a.fp:
            ref = np.load(BASE32 / f"{c}.npy", mmap_mode="r")
            ref = np.asarray(ref[:2, :LARGO:PASO], np.float32)
            rf = rel(hb[:2], ref)
            fila += f"\t{rf:.3e}\t" + (f"{rf / prev_fp:.3f}" if prev_fp else "-")
            prev_fp = rf
        print(fila, flush=True)


if __name__ == "__main__":
    main()
