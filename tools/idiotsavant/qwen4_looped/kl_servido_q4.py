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
"""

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
