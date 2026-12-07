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
    d = {k: z[k] for k in ("top_ids", "lp_real", "top_lp") if k in z.files}
    d["kl"] = z["kl"] if "kl" in z.files else None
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


def _pareado(d, m=None):
    """(media, mitad a, mitad b, |a - b|, error estandar sobre ventanas) de d [N, L],
    sobre las posiciones de la mascara m si se da."""
    m = np.ones(d.shape, bool) if m is None else m
    n = d.shape[0]

    def media(s):
        return d[s][m[s]].mean()

    a, b = media(slice(0, n // 2)), media(slice(n // 2, n))
    v = np.array([d[i][m[i]].mean() for i in range(n)])
    ee = v.std(ddof=1) / np.sqrt(n) if n > 1 else float("nan")
    return media(slice(0, n)), a, b, abs(a - b), ee


def forma(d, ids, ref_ok):
    """Como es la distribucion: entropia sobre el top-20 con el resto de la masa
    como un cubo (cota inferior de la entera), probabilidad media del top-1 y del
    token real, y la NLL partida segun si el top-1 de la referencia acierta."""
    lp = d["top_lp"].astype(np.float64)
    p = np.exp(lp)
    resto = np.clip(1 - p.sum(-1), 1e-12, 1)
    h = -(p * lp).sum(-1) - resto * np.log(resto)
    nll = -d["lp_real"].astype(np.float64)
    return {
        "entropia_top20": float(h.mean()),
        "p_top1": float(p[..., 0].mean()),
        "p_real": float(np.exp(-nll).mean()),
        "top1_real": float((d["top_ids"][..., 0] == ids[:, 1:]).mean()),
        "nll_ref_acierta": float(nll[ref_ok].mean()),
        "nll_ref_falla": float(nll[~ref_ok].mean()),
        "nll": float(nll.mean()),
    }


def extra(base, brazo, ids, corte=0.025):
    """Pareado sobre las mismas posiciones: KL extra (todas y sin el `corte` de
    posiciones con mas KL en cualquiera de los dos), NLL extra y cambios del
    top-1 contra el token
    real."""
    kb = base["kl"].astype(np.float64)
    dk = brazo["kl"].astype(np.float64) - kb
    # Las de mas KL por el mayor de los dos brazos: elegirlas solo por la base
    # sesga (regresion a la media: las duras de la base bajan en el brazo).
    km = np.maximum(kb, brazo["kl"].astype(np.float64))
    fuera = km < np.quantile(km, 1 - corte)
    dn = -(brazo["lp_real"].astype(np.float64) - base["lp_real"].astype(np.float64))
    real = ids[:, 1:]
    ok_b = base["top_ids"][..., 0] == real
    ok_x = brazo["top_ids"][..., 0] == real
    return {
        "kl": _pareado(dk),
        "kl_sin_top": _pareado(dk, fuera),
        "kl_en_top": dk[~fuera].sum() / dk.sum() if dk.sum() else float("nan"),
        "nll": _pareado(dn),
        "gana": int((~ok_b & ok_x).sum()),
        "pierde": int((ok_b & ~ok_x).sum()),
        "acuerdo": float((brazo["top_ids"][..., 0] == base["top_ids"][..., 0]).mean()),
        "por_ventana": dk.mean(axis=1),
    }


def sobre_mascara(base, brazo, ids, m, corte=0.025, t95=1.753):
    """KL extra (brazo - base) sobre las posiciones de la mascara m [N, L]: media
    por posicion de todas las ventanas juntas, error estandar de esa razon entre
    ventanas (estimador de conglomerados), cota superior al 95 % de una cola (t con
    N-1 grados; 1,753 para 16 ventanas), la misma sin el `corte` de mas KL, la
    KL extra por ventana, y los cambios de top-1 contra el token real ahi."""
    kb = base["kl"].astype(np.float64)
    dk = brazo["kl"].astype(np.float64) - kb
    km = np.maximum(kb, brazo["kl"].astype(np.float64))

    def razon(d, mm):
        S, M = (d * mm).sum(1), mm.sum(1).astype(np.float64)
        media = S.sum() / M.sum()
        n = len(S)
        ee = np.sqrt(n / (n - 1) * ((S - media * M) ** 2).sum()) / M.sum()
        return media, ee, media + t95 * ee

    fuera = m & (km < np.quantile(km[m], 1 - corte))
    real = ids[:, 1:]
    ok_b = base["top_ids"][..., 0] == real
    ok_x = brazo["top_ids"][..., 0] == real
    return {
        "kl_base": float(kb[m].mean()), "kl_brazo": float(brazo["kl"][m].mean()),
        "extra": razon(dk, m), "extra_sin_top": razon(dk, fuera),
        "por_ventana": np.array([dk[i][m[i]].mean() if m[i].any() else np.nan
                                 for i in range(len(m))]),
        "gana": int((~ok_b & ok_x & m).sum()), "pierde": int((ok_b & ~ok_x & m).sum()),
        "cambia_top1": int(((base["top_ids"][..., 0] != brazo["top_ids"][..., 0])
                            & m).sum()),
        "posiciones": int(m.sum()),
    }


def detalle(a, tramos=16, cuantas=12) -> None:
    """--detalle W: la KL extra de cada par en la ventana W por tramos de
    posiciones, cuantas posiciones llevan la mitad, y las de mas KL extra con el
    token real, el top-1 de cada brazo y el texto de antes."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(pathlib.Path(a.tokenizer) / "tokenizer.json"))
    w = a.detalle
    ids = np.load(a.tokens)[w].astype(np.int64)
    ref = np.load(a.ref)
    kl_ref_top = ref["top_ids"][w, :, 0]
    for par in a.pares:
        b, x = (np.load(pathlib.Path(a.dir) / f"{n}.npz") for n in par.split(":"))
        kb, kx = b["kl"][w].astype(np.float64), x["kl"][w].astype(np.float64)
        d = kx - kb
        L = d.size
        print(f"\n{par} ventana {w}: KL base {kb.mean():.4f} brazo {kx.mean():.4f} "
              f"extra {d.mean():+.4f}")
        bordes = np.linspace(0, L, tramos + 1).astype(int)
        print("tramo\t" + "\t".join(f"{i}-{j}" for i, j in zip(bordes, bordes[1:])))
        print("extra\t" + "\t".join(f"{d[i:j].sum() / L:+.4f}"
                                     for i, j in zip(bordes, bordes[1:])))
        orden = np.argsort(d)[::-1]
        acum = np.cumsum(d[orden]) / d.sum() if d.sum() > 0 else np.zeros(L)
        print(f"posiciones que llevan el 50 % / 90 % de la KL extra: "
              f"{np.searchsorted(acum, 0.5) + 1} / {np.searchsorted(acum, 0.9) + 1} "
              f"de {L}; las {cuantas} mayores suman {d[orden[:cuantas]].sum() / L:+.4f}")
        print("pos\textra\tkl_base\tkl_brazo\treal\tref_top1\tbase_top1\t"
              "brazo_top1\ttexto antes")
        for p in orden[:cuantas]:
            def t(i):
                return repr(tok.decode([int(i)]))
            antes = tok.decode([int(i) for i in ids[max(0, p - 12): p + 1]])
            print(f"{p}\t{d[p]:+.3f}\t{kb[p]:.3f}\t{kx[p]:.3f}\t{t(ids[p + 1])}\t"
                  f"{t(kl_ref_top[p])}\t{t(b['top_ids'][w, p, 0])}\t"
                  f"{t(x['top_ids'][w, p, 0])}\t{antes[-60:]!r}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ref", default=str(DATOS / "t" / "ref_ed.npz"))
    ap.add_argument("--dir", default=str(DATOS / "t" / "sim"))
    ap.add_argument("--pares", nargs="+", required=True, help="base:brazo")
    ap.add_argument("--tokens", default=str(DATOS / "calib.eval.npy"),
                    help="las ventanas de la simulacion (token real)")
    ap.add_argument("--ventanas", type=int, default=0, help="solo las primeras N")
    ap.add_argument("--detalle", type=int, default=-1,
                    help="ventana W: perfil por posicion de la KL extra de cada par "
                         "y sus posiciones de mas KL extra con el texto")
    ap.add_argument("--mascara", nargs="*", default=[],
                    help="bool [N, L-1] (calib.eval_resp.npy, _texto.npy): KL extra "
                         "de cada par sobre esas posiciones")
    ap.add_argument("--tokenizer", default=str(DATOS / "q4-base" / "tokenizer-compat"))
    a = ap.parse_args()
    if a.detalle >= 0:
        return detalle(a)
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
    ref = cargar(a.ref, n)
    m0 = ref["top_ids"].shape[0]
    real = ids[:m0, : ref_top1.shape[1] + 1]
    ref_ok = ref["top_ids"][..., 0] == real[:, 1:]
    print("\nforma\tentropia_top20\tp_top1\tp_real\ttop1_real\tNLL\t"
          "NLL_ref_acierta\tNLL_ref_falla")
    for nombre, d in [("referencia", ref)] + [(k, datos[k]) for k in vistos]:
        m = d["top_ids"].shape[0]
        f = forma(d, real[:m], ref_ok[:m])
        print(f"{nombre}\t{f['entropia_top20']:.4f}\t{f['p_top1']:.4f}\t"
              f"{f['p_real']:.4f}\t{f['top1_real']:.4f}\t{f['nll']:.4f}\t"
              f"{f['nll_ref_acierta']:.4f}\t{f['nll_ref_falla']:.4f}")
    print("\npar\tmedida\tmedia\tmitad_a\tmitad_b\truido|a-b|\tee_ventanas")
    for par in a.pares:
        b, x = par.split(":")
        m = datos[b]["kl"].shape[0]
        e = extra(datos[b], datos[x], ids[:m, : ref_top1.shape[1] + 1])
        for k, nombre in (("kl", "KL extra"),
                          ("kl_sin_top", "KL extra sin el 2,5 % de mas KL"),
                          ("nll", "NLL extra")):
            v = e[k]
            print(f"{par}\t{nombre}\t{v[0]:+.5f}\t{v[1]:+.5f}\t{v[2]:+.5f}\t"
                  f"{v[3]:.5f}\t{v[4]:.5f}")
        print(f"{par}\tKL extra que cae en el 2,5 % de mas KL: {e['kl_en_top']:.3f}; "
              f"top-1 vs token real: gana {e['gana']}, pierde {e['pierde']}; "
              f"acuerdo top-1 base/brazo {e['acuerdo']:.4f}")
        print(f"{par}\tKL extra por ventana: "
              + " ".join(f"{v:+.4f}" for v in e["por_ventana"]))
    for ruta in a.mascara:
        mm = np.load(ruta).astype(bool)
        print(f"\nmascara {pathlib.Path(ruta).name}: {int(mm[:n].sum())} posiciones")
        print("par\tKL_base\tKL_brazo\textra\tee\tcota95\textra_sin_2,5%\tee\t"
              "cota95\tpeor_ventana\ttop1_gana\ttop1_pierde\ttop1_cambia")
        for par in a.pares:
            b, x = par.split(":")
            m = datos[b]["kl"].shape[0]
            e = sobre_mascara(datos[b], datos[x], ids[:m, : ref_top1.shape[1] + 1],
                              mm[:m])
            pv = e["por_ventana"]
            w = int(np.nanargmax(pv))
            print(f"{par}\t{e['kl_base']:.5f}\t{e['kl_brazo']:.5f}\t"
                  f"{e['extra'][0]:+.5f}\t{e['extra'][1]:.5f}\t{e['extra'][2]:+.5f}\t"
                  f"{e['extra_sin_top'][0]:+.5f}\t{e['extra_sin_top'][1]:.5f}\t"
                  f"{e['extra_sin_top'][2]:+.5f}\tv{w} {pv[w]:+.4f}\t{e['gana']}\t"
                  f"{e['pierde']}\t{e['cambia_top1']}")
            print(f"{par}\tpor ventana: " + " ".join(f"{v:+.4f}" for v in pv))


if __name__ == "__main__":
    main()
