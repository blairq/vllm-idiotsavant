"""Gate G-HC (PLAN.md:87) desde las salidas de simular_w4a8.py --salida.

Por brazo: KL(ref || brazo) media, mediana, p90 y p99 por posicion; que fraccion de
las posiciones lleva el 50 % y el 80 % de la KL total; acuerdo del top-1 con la
referencia; NLL y top-1 = token real. Por par (brazo contra su base, mismas
posiciones): la KL extra media y su ruido, con las ventanas partidas en dos mitades
disjuntas (las primeras N/2 y las ultimas N/2): la KL extra de cada mitad y su
diferencia. Solo CPU; lee unos pocos MB.

    .venv/bin/python tools/idiotsavant/qwen4_looped/analizar_hc_kl.py \\
        --ref datos/t/ref_ed.npz --pares hc_d1_bf16:hc_d1_w8fh ... \\
        [--dir datos/t/sim] [--ventanas N]

Sin mascara de asistente (falta calib.eval_resp.npy): todo es sobre todas las
posiciones.
"""

import argparse
import pathlib

import numpy as np

AQUI = pathlib.Path(__file__).resolve().parent
DATOS = AQUI.parents[3] / "datos"


def cargar(ruta, n=None):
    z = np.load(ruta)
    d = {k: z[k] for k in ("top_ids", "lp_real", "kl")}
    if n:
        d = {k: v[:n] for k, v in d.items()}
    return d


def resumen(d, ref_top1, ids):
    kl = d["kl"].astype(np.float64).ravel()
    orden = np.sort(kl)[::-1]
    acum = np.cumsum(orden) / orden.sum()
    return {
        "kl": kl.mean(),
        "mediana": float(np.median(kl)),
        "p90": float(np.quantile(kl, 0.9)),
        "p99": float(np.quantile(kl, 0.99)),
        "pos_50": float((np.searchsorted(acum, 0.5) + 1) / kl.size),
        "pos_80": float((np.searchsorted(acum, 0.8) + 1) / kl.size),
        "top1_ref": float((d["top_ids"][..., 0] == ref_top1).mean()),
        "nll": float(-d["lp_real"].astype(np.float64).mean()),
        "top1_real": float((d["top_ids"][..., 0] == ids[:, 1:]).mean()),
        "posiciones": kl.size,
    }


def extra(base, brazo):
    """KL extra media sobre las mismas posiciones, por mitad de ventanas."""
    dk = brazo["kl"].astype(np.float64) - base["kl"].astype(np.float64)
    n = dk.shape[0]
    a, b = dk[: n // 2].mean(), dk[n // 2 :].mean()
    por_ventana = dk.mean(1)
    ee = por_ventana.std(ddof=1) / np.sqrt(n) if n > 1 else float("nan")
    return {"extra": dk.mean(), "mitad_a": a, "mitad_b": b, "ruido": abs(a - b),
            "ee_ventanas": ee,
            "acuerdo_top1_entre": float((brazo["top_ids"][..., 0]
                                          == base["top_ids"][..., 0]).mean())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ref", default=str(DATOS / "t" / "ref_ed.npz"))
    ap.add_argument("--dir", default=str(DATOS / "t" / "sim"))
    ap.add_argument("--pares", nargs="+", required=True, help="base:brazo")
    ap.add_argument("--tokens", default=str(DATOS / "calib.eval.npy"),
                    help="las ventanas de la simulacion (token real)")
    ap.add_argument("--ventanas", type=int, default=0, help="solo las primeras N")
    a = ap.parse_args()
    n = a.ventanas or None
    ref_top1 = np.load(a.ref)["top_ids"][:n, :, 0]
    ids = np.load(a.tokens)[:n].astype(np.int64)
    datos, vistos = {}, []
    for par in a.pares:
        for nombre in par.split(":"):
            if nombre not in datos:
                datos[nombre] = cargar(pathlib.Path(a.dir) / f"{nombre}.npz", n)
                vistos.append(nombre)
    print("brazo\tposiciones\tKL\tmediana\tp90\tp99\tpos_50%KL\tpos_80%KL\t"
          "top1_ref\tNLL\ttop1_real")
    for nombre in vistos:
        m = datos[nombre]["kl"].shape[0]
        r = resumen(datos[nombre], ref_top1[:m], ids[:m, : ref_top1.shape[1] + 1])
        print(f"{nombre}\t{r['posiciones']}\t{r['kl']:.5f}\t{r['mediana']:.5f}\t"
              f"{r['p90']:.4f}\t{r['p99']:.3f}\t{r['pos_50']:.4f}\t"
              f"{r['pos_80']:.4f}\t{r['top1_ref']:.4f}\t{r['nll']:.5f}\t"
              f"{r['top1_real']:.4f}")
    print("\nbase\tbrazo\tKL_extra\tmitad_a\tmitad_b\truido|a-b|\tee_ventanas\t"
          "acuerdo_top1_base_brazo")
    for par in a.pares:
        b, x = par.split(":")
        e = extra(datos[b], datos[x])
        print(f"{b}\t{x}\t{e['extra']:+.5f}\t{e['mitad_a']:+.5f}\t"
              f"{e['mitad_b']:+.5f}\t{e['ruido']:.5f}\t{e['ee_ventanas']:.5f}\t"
              f"{e['acuerdo_top1_entre']:.4f}")


if __name__ == "__main__":
    main()
