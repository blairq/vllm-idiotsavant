"""KL del modelo servido contra la referencia (``ref_ed.npz``) por tramo de posicion.

La parte de puntaje de ``pruebas_q4.py MODO --kl``: no toca la GPU ni el servidor.

El servidor da, por ``prompt_logprobs`` del endpoint de completions, el top-K de cada
posicion del prompt mas el logprob del token real. La referencia (y el simulador)
guardan su top-K: ``top_ids``/``top_lp`` [N, L-1, K], ``lp_real`` [N, L-1]; la
posicion p predice el token p+1, que en la respuesta del servidor es la entrada p+1.

KL(ref || servido) con ``referencia.kl_topk`` (el mismo estimador que el simulador,
sobre el soporte top-K de la referencia). Ese estimador pide los logprobs del otro en
todo el vocabulario; del servidor solo se conocen su top-K y el token real. Los ids
de la referencia que el servidor no devolvio van con el k-esimo logprob que devolvio
en esa posicion (el ``piso``): el logprob verdadero es <= piso, asi que ese termino
queda por debajo del verdadero. ``cobertura`` es la parte de la masa top-K de la
referencia cuyos ids si vinieron; ``sesgo_del_estimador`` mide en el simulador (que
tiene la KL exacta) cuanto da de menos el recorte.

    python tools/idiotsavant/qwen4_looped/kl_servido_q4.py \\
        datos/t/kl/servido_CONFIG.npz --modo CONFIG --commit COMMIT \\
        --sim hc_d1_bf16 hc_fp_bf16

puntua un top-K servido ya guardado (si la corrida murio despues de guardarlo): las
mismas filas, sin GPU.
"""

import functools
import pathlib

import numpy as np

TRAMOS = [(0, 64), (64, 512), (512, 1024), (1024, 2048), (2048, 4095)]
# Las dos fronteras (512 y el trozo de prefill de 2048) con 64 posiciones a cada
# lado: un escalon ahi se ve como diferencia entre los dos tramos del par.
FRONTERAS = [(448, 512), (512, 576), (1984, 2048), (2048, 2112)]
TROZO = 64


def de_respuesta(plp: list, ventana, k: int) -> dict:
    """``prompt_logprobs`` de vLLM (L entradas, la 0 vacia) -> arreglos de la ventana:
    top_ids [L-1, k] int32, top_lp [L-1, k] float32 (por logprob descendente, los de
    rango <= k), lp_real [L-1], piso [L-1] (el k-esimo logprob: todo id que no vino
    tiene a lo sumo ese; el real puede estar mas abajo y no cuenta). Falla si falta
    una posicion, el token real o alguno del top-k."""
    L = len(ventana)
    if len(plp) != L:
        raise ValueError(f"prompt_logprobs con {len(plp)} entradas para {L} tokens")
    top_ids = np.zeros((L - 1, k), np.int32)
    top_lp = np.zeros((L - 1, k), np.float32)
    lp_real = np.zeros(L - 1, np.float32)
    piso = np.zeros(L - 1, np.float32)
    for p in range(L - 1):
        d = plp[p + 1]
        if not d:
            raise ValueError(f"posicion {p} sin logprobs")
        real = d.get(str(int(ventana[p + 1])), d.get(int(ventana[p + 1])))
        if real is None:
            raise ValueError(f"posicion {p}: falta el token real {ventana[p + 1]}")
        filas = sorted(((float(v["logprob"]), int(t), v.get("rank"))
                        for t, v in d.items()), reverse=True)
        top = [(lp, t) for lp, t, r in filas if r is None or r <= k][:k]
        if len(top) < k:
            raise ValueError(f"posicion {p}: {len(top)} de {k} en el top")
        top_ids[p] = [t for _, t in top]
        top_lp[p] = [lp for lp, _ in top]
        lp_real[p] = float(real["logprob"])
        piso[p] = top[-1][0]
    return {"top_ids": top_ids, "top_lp": top_lp, "lp_real": lp_real, "piso": piso}


def de_decodificado(choice: dict, ventana, P: int, k: int) -> tuple[dict, list[int]]:
    """Un pedido de ``--kl-decode`` (prompt ventana[:P], decode forzado al resto, con
    ``logprobs`` = k y ``return_tokens_as_token_ids``) -> (arreglos, ids generados).

    El paso t genero ventana[P + t] con la distribucion de la posicion P - 1 + t: los
    arreglos son los de ``de_respuesta`` para las posiciones P-1 .. L-2 ([L-P, ...]).
    Cada paso trae el token generado y el top-k (k o k + 1 entradas, sin rangos): el
    top-k es lo mejor de las que vinieron; el real es el generado. Falla si falta un
    paso o el top no llega a k."""
    lp = choice.get("logprobs") or {}
    tops, reales = lp.get("top_logprobs") or [], lp.get("token_logprobs") or []
    gen = [int(t) for t in choice.get("token_ids") or []]
    n = len(ventana) - P
    if len(tops) != n or len(reales) != n:
        raise ValueError(f"decode con {len(tops)} pasos para {n} tokens")
    top_ids = np.zeros((n, k), np.int32)
    top_lp = np.zeros((n, k), np.float32)
    for t, d in enumerate(tops):
        if not d or reales[t] is None:
            raise ValueError(f"paso {t} sin logprobs")
        filas = sorted(((float(v), int(str(c).rsplit(":", 1)[-1]))
                        for c, v in d.items()), reverse=True)[:k]
        if len(filas) < k:
            raise ValueError(f"paso {t}: {len(filas)} de {k} en el top")
        top_ids[t] = [i for _, i in filas]
        top_lp[t] = [v for v, _ in filas]
    arr = {"top_ids": top_ids, "top_lp": top_lp,
           "lp_real": np.asarray(reales, np.float32), "piso": top_lp[:, -1].copy()}
    return arr, gen


def _densa(ids, lps, real_ids, lp_real, piso, V):
    import torch

    n = len(ids)
    lp = torch.from_numpy(np.repeat(piso[:, None], V, 1).astype(np.float32))
    filas = torch.arange(n)[:, None]
    lp[filas, torch.from_numpy(real_ids.astype(np.int64))[:, None]] = torch.from_numpy(
        lp_real.astype(np.float32))[:, None]
    lp[filas, torch.from_numpy(ids.astype(np.int64))] = torch.from_numpy(
        lps.astype(np.float32))
    return lp


def kl_recortada(ref_ids, ref_lp, otro: dict, reales) -> tuple[np.ndarray, np.ndarray]:
    """KL(ref || otro) por posicion con ``referencia.kl_topk`` y la cobertura.

    ref_ids/ref_lp [n, K] de la referencia; ``otro`` con top_ids, top_lp, lp_real y
    piso [n] (lo que da ``de_respuesta``); reales [n] = ids del token siguiente."""
    from referencia import kl_topk

    n = len(ref_ids)
    V = int(max(ref_ids.max(), otro["top_ids"].max(), reales.max())) + 1
    kl = np.zeros(n, np.float32)
    for a in range(0, n, TROZO):
        b = min(n, a + TROZO)
        lp = _densa(otro["top_ids"][a:b], otro["top_lp"][a:b], reales[a:b],
                    otro["lp_real"][a:b], otro["piso"][a:b], V)
        kl[a:b] = kl_topk(ref_ids[a:b], ref_lp[a:b], lp).numpy()
    vino = (ref_ids[:, :, None] == otro["top_ids"][:, None, :]).any(-1)
    vino |= ref_ids == reales[:, None]
    p = np.exp(ref_lp.astype(np.float32))
    cobertura = (p * vino).sum(-1) / p.sum(-1)
    return kl, cobertura


def del_npz(z, w: int) -> dict:
    """Una ventana de un .npz de referencia.py/simulador como ``otro``: su top-K y el
    real; el piso es su menor logprob del top-K."""
    top_lp = z["top_lp"][w].astype(np.float32)
    return {"top_ids": z["top_ids"][w], "top_lp": top_lp,
            "lp_real": z["lp_real"][w].astype(np.float32), "piso": top_lp.min(-1)}


def por_tramo(valores: dict[str, np.ndarray], tramos=None) -> list[dict]:
    """Media de cada arreglo [W, L-1] por tramo de posicion; ``posiciones`` cuenta."""
    filas = []
    for a, b in tramos or TRAMOS + FRONTERAS:
        fila = {"tramo": f"{a}-{b}"}
        for nombre, x in valores.items():
            parte = x[:, a:b]
            fila["posiciones"] = int(parte.size)
            fila[nombre] = float(parte.mean()) if parte.size else float("nan")
        filas.append(fila)
    return filas


def sesgo_del_estimador(ref, sim, ventanas, W: int) -> list[dict]:
    """En el simulador: KL recortada (con su top-K, como el servidor) contra la exacta
    que guardo (``kl``), por tramo, en las primeras W ventanas."""
    rec = np.zeros((W, ref["top_ids"].shape[1]), np.float32)
    cob = np.zeros_like(rec)
    for w in range(W):
        rec[w], cob[w] = kl_recortada(ref["top_ids"][w], ref["top_lp"][w],
                                      del_npz(sim, w), ventanas[w, 1:])
    return por_tramo({"kl_recortada": rec, "kl_exacta": sim["kl"][:W],
                      "cobertura": cob})


def puntuar(servido: dict, contra, ventanas, W: int) -> list[dict]:
    """KL(contra || servido), top-1 igual y cobertura por tramo. ``servido`` con
    arreglos [W, L-1, ...] (los de ``de_respuesta`` apilados); ``contra`` un .npz con
    top_ids/top_lp (la referencia o un simulador)."""
    L1 = servido["top_ids"].shape[1]
    kl = np.zeros((W, L1), np.float32)
    cob = np.zeros_like(kl)
    for w in range(W):
        otro = {k: servido[k][w] for k in ("top_ids", "top_lp", "lp_real", "piso")}
        kl[w], cob[w] = kl_recortada(contra["top_ids"][w], contra["top_lp"][w], otro,
                                     ventanas[w, 1:])
    top1 = (servido["top_ids"][..., 0] == contra["top_ids"][:W, :, 0]).astype(
        np.float32)
    return por_tramo({"kl": kl, "top1": top1, "cobertura": cob,
                      "nll_servido": -servido["lp_real"],
                      "nll_contra": -contra["lp_real"][:W].astype(np.float32)})


COLUMNAS_KL = ["fecha", "modo", "contra", "tramo", "posiciones", "kl", "top1",
               "cobertura", "nll_servido", "nll_contra", "kl_ref_contra_exacta",
               "ventanas", "k", "commit", "sucio", "eval"]
COBERTURA_MINIMA = 0.9


class EntradaMal(Exception):
    """Una entrada de la KL que no da (ya anotada como MAL)."""


def ruta_sim(datos: pathlib.Path, nombre: str) -> pathlib.Path:
    """Un ``--sim``: con ruta tal cual; sin ruta, ``datos/t/sim/NOMBRE.npz``."""
    ruta = pathlib.Path(nombre)
    if ruta.parent == pathlib.Path("."):
        ruta = datos / "t" / "sim" / ruta
    return ruta if ruta.suffix == ".npz" else ruta.with_suffix(".npz")


def cargar_contra(ref_ruta, ev_ruta, sims: list[pathlib.Path], W: int, k: int,
                  anotar) -> dict:
    """Las entradas validadas: las ventanas son las de la referencia (top-1 = token
    real como en B5, ~0,6), las formas coinciden, y el sesgo del estimador recortado
    en cada simulador. Anota cada fila; si algo no da, MAL y ``EntradaMal``."""
    faltan = [str(r) for r in [ref_ruta, ev_ruta, *sims]
              if not pathlib.Path(r).exists()]
    if faltan:
        anotar(f"kl entradas MAL faltan {faltan}")
        raise EntradaMal(f"faltan {faltan}")
    ref = dict(np.load(ref_ruta))
    ev = np.load(ev_ruta).astype(np.int64)
    N, L = ev.shape
    forma = ref["top_ids"].shape
    top1 = float((ref["top_ids"][:W, :, 0] == ev[:W, 1:]).mean()) if forma[:2] == (
        N, L - 1) else 0.0
    bien = forma[:2] == (N, L - 1) and 0 < W <= N and forma[2] >= k and top1 > 0.4
    anotar(f"kl entradas {'ok ' if bien else 'MAL'} {W} de {N} ventanas de {L} "
           f"tokens, ref top-{forma[2]} {forma[:2]}, top-1 ref = token real "
           f"{top1:.3f} (B5: 0,596)")
    if not bien:
        raise EntradaMal("las ventanas no son las de la referencia")
    contra = [("ref", ref, None)]
    for ruta in sims:
        nom, z = pathlib.Path(ruta).stem, dict(np.load(ruta))
        if z["top_ids"].shape[:2] != (N, L - 1):
            anotar(f"kl sim {nom} MAL forma {z['top_ids'].shape}")
            raise EntradaMal(f"{ruta} no es de estas ventanas")
        sesgo = sesgo_del_estimador(ref, z, ev, W)
        for r in sesgo:
            anotar(f"kl estimador {nom} {r['tramo']:>9s} KL(ref||sim) recortada "
                   f"{r['kl_recortada']:.4f} exacta {r['kl_exacta']:.4f} "
                   f"cobertura {r['cobertura']:.3f} ({r['posiciones']} pos)")
        contra.append((nom, z, {r["tramo"]: r["kl_exacta"] for r in sesgo}))
    return {"ventanas": ev, "W": W, "contra": contra}


def puntaje(servido: dict, kd: dict, fila: dict, k: int, anotar, tsv) -> int:
    """Una fila por comparacion y tramo (al panel y a ``tsv``, si no es None):
    ok si cuenta W x ancho posiciones y la cobertura llega a COBERTURA_MINIMA.
    Devuelve cuantas filas dieron MAL."""
    import llaves_q4

    ev, W = kd["ventanas"], kd["W"]
    malas = 0
    tramos = {f"{a}-{b}" for a, b in TRAMOS}
    for nom, z, exacta in kd["contra"]:
        filas = puntuar(servido, z, ev, W)
        todas = [r for r in filas if r["tramo"] in tramos]
        pos = sum(r["posiciones"] for r in todas)
        media = {c: sum(r[c] * r["posiciones"] for r in todas) / pos
                 for c in ("kl", "top1", "cobertura")}
        anotar(f"kl resumen   {fila.get('eval') or '-'} {nom}: KL({nom}||servido) "
               f"{media['kl']:.5f} en {pos} posiciones (todas), top-1 igual "
               f"{media['top1']:.4f}, cobertura {media['cobertura']:.3f}")
        for r in filas:
            a, b = map(int, r["tramo"].split("-"))
            esperadas = W * (min(b, ev.shape[1] - 1) - a)
            bien = r["posiciones"] == esperadas and r["cobertura"] >= COBERTURA_MINIMA
            malas += not bien
            ex = "" if exacta is None else f"  KL(ref||{nom}) {exacta[r['tramo']]:.4f}"
            anotar(f"kl {nom:10s} {r['tramo']:>9s} {'ok ' if bien else 'MAL'} "
                   f"{r['posiciones']} pos  KL({nom}||servido) {r['kl']:.4f}  top-1 "
                   f"igual {r['top1']:.3f}  cobertura {r['cobertura']:.3f}  NLL "
                   f"servido {r['nll_servido']:.3f} {nom} {r['nll_contra']:.3f}{ex}")
            if tsv is not None:
                llaves_q4.agregar_fila(pathlib.Path(tsv), COLUMNAS_KL, {
                    **fila, "contra": nom, "tramo": r["tramo"],
                    "posiciones": r["posiciones"], "kl": round(r["kl"], 5),
                    "top1": round(r["top1"], 4), "cobertura": round(r["cobertura"], 4),
                    "nll_servido": round(r["nll_servido"], 4),
                    "nll_contra": round(r["nll_contra"], 4),
                    "kl_ref_contra_exacta": "" if exacta is None else round(
                        exacta[r["tramo"]], 5),
                    "ventanas": W, "k": k})
    return malas


def leer_servido(ruta, ev: np.ndarray, k: int) -> dict:
    """Un ``servido_CONFIG.npz`` guardado, validado contra las ventanas: forma
    [W, L-1, k], ventanas iguales a las primeras W de ``ev``, logprobs finitos, top-k
    descendente y el piso igual al k-esimo. ``ValueError`` si no."""
    z = dict(np.load(ruta))
    W = z["top_ids"].shape[0]
    L1 = ev.shape[1] - 1
    problemas = []
    if z["top_ids"].shape != (W, L1, k) or z["lp_real"].shape != (W, L1):
        problemas.append(f"forma {z['top_ids'].shape} (pedida ({W}, {L1}, {k}))")
    elif not (z["ventanas"] == ev[:W]).all():
        problemas.append("ventanas distintas de las de la referencia")
    elif not (np.isfinite(z["top_lp"]).all() and np.isfinite(z["lp_real"]).all()):
        problemas.append("logprobs no finitos")
    elif (np.diff(z["top_lp"], axis=-1) > 1e-6).any():
        problemas.append("top-k sin ordenar")
    elif not np.allclose(z["piso"], z["top_lp"][..., -1]):
        problemas.append("piso distinto del k-esimo")
    if problemas:
        raise ValueError(f"{ruta}: {problemas[0]}")
    return z


def main() -> None:
    """Puntua un ``servido_CONFIG.npz`` guardado por ``pruebas_q4.py --kl`` (por
    ejemplo si la corrida murio despues de guardarlo): las mismas filas, sin GPU."""
    import argparse
    import sys
    import time

    datos = pathlib.Path(__file__).resolve().parents[4] / "datos"
    ap = argparse.ArgumentParser(description=main.__doc__.splitlines()[0])
    ap.add_argument("servido", help="datos/t/kl/servido_CONFIG.npz")
    ap.add_argument("--modo", required=True, help="CONFIG de la corrida (columna modo)")
    ap.add_argument("--commit", required=True, help="commit con el que se midio")
    ap.add_argument("--sucio", default="0")
    ap.add_argument("--ref", default=str(datos / "t" / "ref_ed.npz"))
    ap.add_argument("--eval", default=str(datos / "calib.eval.npy"))
    ap.add_argument("--sim", nargs="*", default=[])
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--tsv", default=str(datos / "t" / "kl_servido.tsv"),
                    help="'-' para no escribir")
    a = ap.parse_args()
    anotar = functools.partial(print, flush=True)
    ev = np.load(a.eval).astype(np.int64)
    try:
        servido = leer_servido(a.servido, ev, a.k)
    except ValueError as e:
        anotar(f"kl servido MAL {e}")
        sys.exit(1)
    W = servido["top_ids"].shape[0]
    anotar(f"kl servido ok  {a.servido}: {W} ventanas x {ev.shape[1] - 1} posiciones "
           f"top-{a.k}, ventanas iguales a las de {a.eval}")
    try:
        kd = cargar_contra(a.ref, a.eval, [ruta_sim(datos, n) for n in a.sim], W, a.k,
                           anotar)
    except EntradaMal as e:
        sys.exit(f"--kl: {e}")
    fila = {"fecha": time.strftime("%F %T"), "modo": a.modo, "commit": a.commit,
            "sucio": a.sucio, "eval": pathlib.Path(a.eval).stem}
    malas = puntaje(servido, kd, fila, a.k, anotar, None if a.tsv == "-" else a.tsv)
    sys.exit(1 if malas else 0)


if __name__ == "__main__":
    main()
