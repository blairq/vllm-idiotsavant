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

Con --mascara (calib.eval_resp.npy de mascara_respuesta_q4.py: posiciones que predicen
un token del asistente) cada brazo tiene ademas su KL sobre esas posiciones, entera y
en las primeras --hasta posiciones de cada ventana (el largo de las ventanas del 27B),
con el error estandar entre ventanas, y cada par su KL extra ahi. --recortada A:B ...
da KL(A || B) con el estimador recortado de kl_servido_q4 (top-K de A, lo que falta
de B con su piso), por tramo de posicion y sobre la mascara; A y B son brazos, "ref"
(--ref) o "servido" (--servido, el top-20 guardado del servidor): sirve para poner la
distancia servidor-simulador al lado de la de dos corridas del simulador entre si.
Con dos o mas --recortada, cada una despues de la primera trae su diferencia pareada
con la primera (por posicion, media sobre el tramo o la mascara, error estandar entre
ventanas y cuantas ventanas dan menos): p. ej. ``ref:servido ref:BRAZO``.
El ``--servido`` tiene que ser de las ventanas de ``--tokens`` (las guarda
``pruebas_q4.py --kl``); si no, corta. Solo con --recortada, --pares puede faltar:

    .venv/bin/python tools/idiotsavant/qwen4_looped/analizar_hc_kl.py \\
        --ref datos/t/ref_base_27b.npz --tokens datos/mezcla/eval_27b.npy \\
        --mascara datos/mezcla/eval_27b_resp.npy \\
        --servido datos/t/kl/servido_CONFIG+eval_27b.npz --recortada ref:servido
Con --nll-ref-max X se repite cada cifra de KL sobre las posiciones
"normales", las que la REFERENCIA predice con NLL del token real <= X (se fija una vez
y es la misma para todos los brazos; en este conjunto hay ~17 % con NLL > 10, como
el `<|endoftext|>` despues de `</tool_call><|im_end|>`), y se dice que parte de la KL
de cada brazo cae fuera.
"""

import argparse
import pathlib

import numpy as np

AQUI = pathlib.Path(__file__).resolve().parent
import candado_gpu  # noqa: E402
DATOS = candado_gpu.datos()


def cargar(ruta, n=None):
    z = np.load(ruta)
    d = {k: z[k] for k in ("top_ids", "lp_real", "top_lp") if k in z.files}
    d["kl"] = z["kl"] if "kl" in z.files else None
    if n:
        d = {k: None if v is None else v[:n] for k, v in d.items()}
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


def por_ventana(x, m):
    """(media sobre las posiciones de m, error estandar entre las ventanas que tienen
    alguna, ventanas, posiciones)."""
    filas = [x[i][m[i]] for i in range(x.shape[0]) if m[i].any()]
    if not filas:
        return float("nan"), float("nan"), 0, 0
    v = np.array([f.mean() for f in filas])
    ee = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else float("nan")
    return float(np.concatenate(filas).mean()), float(ee), len(v), int(m.sum())


def otro_de(nombre, a, n):
    """top_ids/top_lp/lp_real/piso [W, L-1, ...] de un brazo, "ref" o "servido"."""
    import kl_servido_q4 as ks

    if nombre in ("servido", "servido_b"):
        z = np.load(a.servido if nombre == "servido" else a.servido_b)
        return {k: z[k] for k in ("top_ids", "top_lp", "lp_real", "piso")}
    z = np.load(a.ref if nombre == "ref" else pathlib.Path(a.dir) / f"{nombre}.npz")
    W = z["top_ids"].shape[0] if n is None else min(n, z["top_ids"].shape[0])
    ws = [ks.del_npz(z, w) for w in range(W)]
    return {k: np.stack([w[k] for w in ws]) for k in ws[0]}


def recortada(par, a, n, ids, mascaras, hasta):
    """KL(A || B) recortada por posicion [W, L-1] y sus filas por tramo y mascara."""
    import kl_servido_q4 as ks

    na, nb = par.split(":")
    A, B = otro_de(na, a, n), otro_de(nb, a, n)
    W = min(A["top_ids"].shape[0], B["top_ids"].shape[0])
    kl = np.zeros((W, A["top_ids"].shape[1]), np.float64)
    cob = np.zeros_like(kl)
    for w in range(W):
        kl[w], cob[w] = ks.kl_recortada(
            A["top_ids"][w], A["top_lp"][w], {k: B[k][w] for k in B}, ids[w, 1:])
    filas = [("todas", np.ones(kl.shape, bool))]
    for t0, t1 in ks.TRAMOS:
        m = np.zeros(kl.shape, bool)
        m[:, t0:t1] = True
        filas.append((f"{t0}-{t1}", m))
    for nm, mk in mascaras.items():
        filas.append((nm, mk[:W]))
        filas.append((f"{nm}<{hasta}", mk[:W] & (np.arange(kl.shape[1]) < hasta)))
    return W, [(t, por_ventana(kl, m), cob[m].mean() if m.any() else np.nan)
               for t, m in filas], kl, filas


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ref", default=str(DATOS / "t" / "ref_ed.npz"))
    ap.add_argument("--dir", default=str(DATOS / "t" / "sim"))
    ap.add_argument("--pares", nargs="*", default=[], help="base:brazo")
    ap.add_argument("--tokens", default=str(DATOS / "calib.eval.npy"),
                    help="las ventanas de la simulacion (token real)")
    ap.add_argument("--ventanas", type=int, default=0, help="solo las primeras N")
    ap.add_argument("--detalle", type=int, default=-1,
                    help="ventana W: perfil por posicion de la KL extra de cada par "
                         "y sus posiciones de mas KL extra con el texto")
    ap.add_argument("--tokenizer", default=str(DATOS / "q4-base" / "tokenizer-compat"))
    ap.add_argument("--nll-ref-max", type=float, default=0.0,
                    help="mascara de posiciones normales: NLL de la referencia <= X")
    ap.add_argument("--mascara", nargs="*", default=[],
                    help="mascaras bool [N, L-1] (calib.eval_resp.npy, _texto.npy): "
                         "KL de cada brazo y KL extra de cada par sobre esas "
                         "posiciones")
    ap.add_argument("--hasta", type=int, default=1024,
                    help="con --mascara, tambien solo las primeras N posiciones")
    ap.add_argument("--recortada", nargs="*", default=[], help="A:B (ref, servido)")
    ap.add_argument("--servido", default=str(DATOS / "t" / "kl" / "servido_base.npz"))
    ap.add_argument("--servido-b", default="",
                    help="otro top-20 servido: el brazo servido_b")
    a = ap.parse_args()
    if a.detalle >= 0:
        return detalle(a)
    if not a.pares and not a.recortada:
        ap.error("nada que medir: --pares o --recortada")
    n = a.ventanas or None
    mascaras = {pathlib.Path(r).stem.replace("calib.eval_", ""):
                np.load(r)[:n].astype(bool) for r in a.mascara}
    ref_top1 = np.load(a.ref)["top_ids"][:n, :, 0]
    normal = None
    if a.nll_ref_max:
        normal = -np.load(a.ref)["lp_real"][:n].astype(np.float64) <= a.nll_ref_max
        print(f"mascara: NLL de la referencia <= {a.nll_ref_max:g}: "
              f"{normal.mean():.4f} de las posiciones son normales\n")
    ids = np.load(a.tokens)[:n].astype(np.int64)
    for nombre, ruta in (("servido", a.servido), ("servido_b", a.servido_b)):
        if not any(nombre in par.split(":") for par in a.recortada):
            continue
        if not ruta:
            raise SystemExit(f"{nombre} en --recortada sin --servido-b")
        v = np.load(ruta)["ventanas"]
        m = min(len(v), len(ids))
        if v.shape[1] != ids.shape[1] or not (v[:m] == ids[:m]).all():
            raise SystemExit(f"--{nombre.replace('_', '-')} {ruta}: sus ventanas no "
                             f"son las de --tokens {a.tokens}")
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
    if normal is not None:
        print("\nbrazo\tKL_todas\tKL_normales\tfraccion_KL_fuera\ttop1_ref_normales")
        for nombre in vistos:
            d = datos[nombre]
            m = d["kl"].shape[0]
            kl, msk = d["kl"].astype(np.float64), normal[:m]
            top = (d["top_ids"][..., 0] == ref_top1[:m])[msk].mean()
            print(f"{nombre}\t{kl.mean():.5f}\t{kl[msk].mean():.5f}\t"
                  f"{kl[~msk].sum() / kl.sum():.3f}\t{top:.4f}")
    for nm, mk in mascaras.items():
        cerca = mk & (np.arange(mk.shape[1]) < a.hasta)
        print(f"\nmascara {nm}: {mk.sum(1).mean():.1f} posiciones por ventana, "
              f"{cerca.sum(1).mean():.1f} en las primeras {a.hasta}")
        print(f"brazo\tKL_{nm}\tee\tventanas\tpos\tKL_{nm}<{a.hasta}\tee\t"
              f"ventanas\tpos\tKL_todas<{a.hasta}")
        for nombre in vistos:
            kl = datos[nombre]["kl"].astype(np.float64)
            m = kl.shape[0]
            r1, r2 = por_ventana(kl, mk[:m]), por_ventana(kl, cerca[:m])
            print(f"{nombre}\t{r1[0]:.5f}\t{r1[1]:.5f}\t{r1[2]}\t{r1[3]}\t"
                  f"{r2[0]:.5f}\t{r2[1]:.5f}\t{r2[2]}\t{r2[3]}\t"
                  f"{kl[:, : a.hasta].mean():.5f}")
        # ee_ventanas: error estandar entre las medias por ventana (como la
        # --recortada); ee_razon y cota95: el de conglomerados de sobre_mascara.
        print(f"par\tKL_base\tKL_brazo\textra\tee_ventanas\tee_razon\tcota95\t"
              f"extra_sin_2,5%\tee_razon_sin\tcota95_sin\textra<{a.hasta}\t"
              f"ee_ventanas<{a.hasta}\tventanas_con_menos\tpeor_ventana\t"
              f"top1_gana\ttop1_pierde\ttop1_cambia")
        for par in a.pares:
            b, x = par.split(":")
            if b == x:
                continue
            m = min(datos[b]["kl"].shape[0], datos[x]["kl"].shape[0])
            real = ids[:m, : ref_top1.shape[1] + 1]
            e = sobre_mascara(datos[b], datos[x], real, mk[:m])
            dk = (datos[x]["kl"][:m].astype(np.float64)
                  - datos[b]["kl"][:m].astype(np.float64))
            r1, r2 = por_ventana(dk, mk[:m]), por_ventana(dk, cerca[:m])
            pv = e["por_ventana"]
            w = int(np.nanargmax(pv))
            menos = int((pv[~np.isnan(pv)] < 0).sum())
            print(f"{par}\t{e['kl_base']:.5f}\t{e['kl_brazo']:.5f}\t"
                  f"{e['extra'][0]:+.5f}\t{r1[1]:.5f}\t{e['extra'][1]:.5f}\t"
                  f"{e['extra'][2]:+.5f}\t{e['extra_sin_top'][0]:+.5f}\t"
                  f"{e['extra_sin_top'][1]:.5f}\t{e['extra_sin_top'][2]:+.5f}\t"
                  f"{r2[0]:+.5f}\t{r2[1]:.5f}\t{menos}/{r1[2]}\t"
                  f"v{w} {pv[w]:+.4f}\t{e['gana']}\t{e['pierde']}\t"
                  f"{e['cambia_top1']}")
            print(f"{par}\tpor ventana: " + " ".join(f"{v:+.4f}" for v in pv))
    primera = None
    for par in a.recortada:
        W, filas, kl_par, tramos = recortada(par, a, n, ids, mascaras, a.hasta)
        print(f"\nKL recortada {par} (KL(A||B), top-K de A), {W} ventanas")
        print("tramo\tKL\tee_ventanas\tventanas\tposiciones\tcobertura")
        for t, (kl, ee, v, pos), cob in filas:
            print(f"{t}\t{kl:.5f}\t{ee:.5f}\t{v}\t{pos}\t{cob:.3f}")
        if primera is None:
            primera = (par, kl_par)
            continue
        p0, kl0 = primera
        w = min(len(kl0), len(kl_par))
        print(f"\ndiferencia pareada {par} - {p0} (mismas ventanas y posiciones), "
              f"{w} ventanas")
        print("tramo\tdiferencia\tee_ventanas\tventanas\tposiciones\t"
              "ventanas_con_menos")
        for t, m in tramos:
            d = kl_par[:w] - kl0[:w]
            r = por_ventana(d, m[:w])
            menos = sum(int(d[i][m[i]].mean() < 0) for i in range(w) if m[i].any())
            print(f"{t}\t{r[0]:+.5f}\t{r[1]:.5f}\t{r[2]}\t{r[3]}\t{menos}")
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
        if normal is not None:
            dk = datos[x]["kl"].astype(np.float64) - datos[b]["kl"]
            e["kl_normal"] = _pareado(dk, normal[:m])
        for k, nombre in (("kl", "KL extra"),
                          ("kl_normal", "KL extra en las normales"),
                          ("kl_sin_top", "KL extra sin el 2,5 % de mas KL"),
                          ("nll", "NLL extra")):
            if k not in e:
                continue
            v = e[k]
            print(f"{par}\t{nombre}\t{v[0]:+.5f}\t{v[1]:+.5f}\t{v[2]:+.5f}\t"
                  f"{v[3]:.5f}\t{v[4]:.5f}")
        print(f"{par}\tKL extra que cae en el 2,5 % de mas KL: {e['kl_en_top']:.3f}; "
              f"top-1 vs token real: gana {e['gana']}, pierde {e['pierde']}; "
              f"acuerdo top-1 base/brazo {e['acuerdo']:.4f}")
        print(f"{par}\tKL extra por ventana: "
              + " ".join(f"{v:+.4f}" for v in e["por_ventana"]))


if __name__ == "__main__":
    main()
