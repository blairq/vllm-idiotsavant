"""Corrida sintetica del borrador vivo, con el formato real, para las pruebas.

    sintetica.py SALIDA [--filas 3000] [--pedidos 8] [--vocab 2048] [--semilla 0]
                 [--dejar-parcial]

Escribe ``ficha.json``, ``pasos/NNNNNN/`` con el escritor del servidor
(``vllm.idiotsavant.vivo.captura.Fragmento``), ``pedidos.jsonl``, ``serie/`` y
``eventos.jsonl``, y una cabeza chica propia (``sintetica/lm_head.safetensors`` con
``q`` int8 y ``s``, ``sintetica/selector.safetensors`` con las claves del
``candidate_selector``) que la ficha anota en ``sintetica``.

Como se arma cada paso (lo que el servidor haria con esa cabeza):

* ``h5`` al azar en un subespacio de ``dim_h`` (32 por defecto) dimensiones mas
  ruido chico (bf16); con ``dim_h`` None, isotropo en las 2048: el caso dificil,
  donde un adaptador con pocos datos no tiene de donde generalizar; candidatos y
  unarios con ``cabeza.Cabeza.top16`` (lm_head int8 emulado); ``pares`` con
  ``Cabeza.selector`` y el ancla (el ultimo emitido del pedido);
* recorrido del borrador con penalizaciones (la historia del pedido, sin prompt),
  filtros y sorteo de Gumbel; ``punt`` son los puntajes finales; tau 1, alfa 0;
* el "modelo": ``beta[tramo] * lm_head(h + (h U) V)`` con ``U, V`` de rango 4 por
  tramo; ``p`` sobre el vocabulario completo con penalizaciones (historia + borradores
  de las filas anteriores), temperatura, min_p, top_k y top_p;
* rechazo ``block`` sorteado tal cual lo hace el kernel (``u_i`` por posicion,
  aceptados = el ultimo ``i + 1`` con ``u_i <= h_i``), escrito aparte de la formula
  cerrada del reproductor para que el autocontrol las compare.

Estructura que un algoritmo puede aprovechar: ``beta`` distinto de 1 (la tau optima
no es 1) y el desvio ``U V`` (un adaptador sobre el estado final lo puede aprender).
El desvio (0,2 por defecto: |hUV| ~ 0,4 |h|) deja un borrador que acierta, como
uno real; con 0,6 el modelo y el borrador casi no coincidian (0,15 aceptados por
paso) y ni la tau ni la capa movian la aceptacion.
``--dejar-parcial``: el ultimo fragmento queda ``.parcial`` con la cabecera en N = 0,
como tras un corte.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from collections import Counter

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from vivo import borrador as B  # noqa: E402
from vivo import leer  # noqa: E402
from vivo.cabeza import Cabeza, aplicar_capa, unario_de  # noqa: E402
from vivo.estado import Registro, guardar_capa  # noqa: E402

H = 2048
K = 16  # candidatos (captura.NK)
DIM_H = 32


def _cabeza(carpeta: pathlib.Path, V: int, rango: int, rng) -> Cabeza:
    from safetensors.torch import save_file

    carpeta.mkdir(parents=True, exist_ok=True)
    q = np.clip(np.round(rng.normal(0, 40, (V, H))), -127, 127).astype(np.int8)
    save_file({"q": torch.from_numpy(q), "s": torch.ones(V)},
              str(carpeta / "lm_head.safetensors"))
    cab = Cabeza(carpeta / "lm_head.safetensors", _selector(carpeta, V, rango, rng))
    h = leer.f32_a_bf16(rng.normal(0, 1, (64, H)).astype(np.float32))
    escala = np.float32(3.0 / float(cab.logits(h).std()))
    save_file({"q": torch.from_numpy(q), "s": torch.full((V,), float(escala))},
              str(carpeta / "lm_head.safetensors"))
    return Cabeza(carpeta / "lm_head.safetensors", carpeta / "selector.safetensors")


def _selector(carpeta, V, rango, rng) -> pathlib.Path:
    from safetensors.torch import save_file

    p = "candidate_selector."
    bf = torch.bfloat16
    save_file({
        p + "hidden_projection.weight": torch.from_numpy(
            rng.normal(0, 0.02, (rango, H)).astype(np.float32)).to(bf),
        p + "predecessor_codebook": torch.from_numpy(
            rng.normal(0, 0.25, (V, rango)).astype(np.float32)).to(bf),
        p + "successor_codebook": torch.from_numpy(
            rng.normal(0, 0.25, (V, rango)).astype(np.float32)).to(bf),
    }, str(carpeta / "selector.safetensors"))
    return carpeta / "selector.safetensors"


def _procesar(lg, cuenta, temp, top_k, top_p, min_p, rep, frec, pres):
    """p del modelo sobre el vocabulario completo [F, V] (float64)."""
    flag = cuenta > 0
    pen = B.penalizar(lg[None], flag[None], cuenta[None], np.array([rep]),
                      np.array([frec]), np.array([pres]))[0].astype(np.float64)
    if temp == 0:
        p = np.zeros_like(pen)
        p[np.arange(len(p)), pen.argmax(-1)] = 1
        return p
    x = pen / temp
    if min_p > 0:
        x = np.where(x < x.max(-1, keepdims=True) + np.log(min_p), -np.inf, x)
    if 0 < top_k < x.shape[-1]:
        kth = -np.sort(-x, -1)[:, top_k - 1:top_k]
        x = np.where(x < kth, -np.inf, x)
    p = np.exp(x - x.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    if top_p < 1.0:
        o = np.argsort(x, -1, kind="stable")
        ps = np.take_along_axis(p, o, -1)
        cum = np.cumsum(ps, -1)
        vivos = np.isfinite(np.take_along_axis(x, o, -1))
        ultimo = np.arange(x.shape[-1])[None] == (x.shape[-1] - 1)
        fuera = (cum <= 1 - top_p) & ~ultimo & vivos
        f = np.zeros_like(fuera)
        np.put_along_axis(f, o, fuera, -1)
        p = np.where(f, 0.0, p)
        p /= p.sum(-1, keepdims=True)
    return p


def _bloque(p, cand, q, x, rng):
    """El rechazo block del kernel, sorteado: p [P + 1, V], q [P, K] sobre
    cand [P, K], x [P] tokens. Devuelve (aceptados, c [P], R [P], u [P]) con los
    nombres del kernel: c = ``cumulative_log_p`` tras el token i, R = masa
    residual que usa el paso i (NaN en el ultimo) y u el uniforme del paso i."""
    V, NP = p.shape[1], len(x)
    qf = np.zeros((NP, V))
    for j in range(NP):
        np.add.at(qf[j], cand[j], q[j])
    c = 0.0
    cs = np.zeros(NP)
    r = np.zeros(NP)
    for i in range(NP):
        with np.errstate(divide="ignore"):
            d = np.log(p[i, x[i]]) - np.log(qf[i, x[i]])
        c = -np.inf if np.isnan(d) else min(c + d, 0.0)
        cs[i] = c
        r[i] = np.exp(c)
    acept = 0
    Rs = np.full(NP, np.nan)
    us = np.zeros(NP)
    for i in range(NP):
        if i < NP - 1:
            R = np.maximum(r[i] * p[i + 1] - qf[i + 1], 0).sum()
            Rs[i] = R
            den = R + 1 - r[i]
            h = R / den if den > 0 else 1.0
        else:
            h = r[i]
        us[i] = rng.random()
        if us[i] <= h:
            acept = i + 1
    return acept, cs, Rs, us


def _remuestreo(p, cand, q, acept: int, cs) -> np.ndarray:
    """De donde sale el token emitido tras ``acept`` aceptados, como
    ``_resample_kernel``: en el rechazo, el residual max(e^c p - q, 0) (c del
    prefijo aceptado, 0 si no hubo), normalizado; sin rechazo (bonus), p."""
    NP = len(cand)
    if acept >= NP:
        return p[NP]
    qf = np.zeros(p.shape[1])
    np.add.at(qf, cand[acept], q[acept])
    r = np.exp(cs[acept - 1]) if acept > 0 else 1.0
    res = np.maximum(r * p[acept] - qf, 0.0)
    s = res.sum()
    return res / s if s > 0 else p[acept]


# Normalizador de los logits procesados de la sintetica (la p es exp(l - LSE)): uno
# distinto de 0 para que el lector tenga que restarlo.
LSE_SINT = 5.0


def formas_rechazo(P: int) -> dict:
    """Arreglos opcionales del muestreo por rechazo (los que pidio B al servidor):
    ``obj_lse``/``obj_emit`` [P+1] (lse de los logits procesados y logit procesado
    del emitido), ``obj_cand_lp`` [P, K] (log p procesada en los candidatos del
    borrador de cada fila verificada), ``rch_c``/``rch_r``/``rch_u`` [P] (c, R y u
    del kernel por paso) y ``bor_lse`` [P] (lse de ``draft_logits / T``)."""
    f4 = np.dtype("<f4")
    return {"obj_lse": ((P + 1,), f4), "obj_emit": ((P + 1,), f4),
            "obj_cand_lp": ((P, K), f4), "rch_c": ((P,), f4), "rch_r": ((P,), f4),
            "rch_u": ((P,), f4), "bor_lse": ((P,), f4)}


def _del_rechazo(pfull, cand, punt, temp, emit, cs, Rs, us) -> dict:
    P = len(cand)
    with np.errstate(divide="ignore"):
        lp = np.log(pfull)
    lse = np.full((1, P + 1), LSE_SINT, np.float32)
    emi = np.full((1, P + 1), np.nan, np.float32)
    for j, t in enumerate(emit):
        emi[0, j] = lp[j, int(t)] + LSE_SINT
    clp = np.take_along_axis(lp[:P], cand.astype(np.int64), 1).astype(np.float32)
    s = punt.astype(np.float64) / temp
    m = np.where(np.isfinite(s), s, -np.inf).max(-1, keepdims=True)
    blse = (m[:, 0] + np.log(np.where(np.isfinite(s), np.exp(s - m), 0.0).sum(-1)))
    return {"obj_lse": lse, "obj_emit": emi, "obj_cand_lp": clp[None],
            "rch_c": cs.astype(np.float32)[None], "rch_r": Rs.astype(np.float32)[None],
            "rch_u": us.astype(np.float32)[None],
            "bor_lse": blse.astype(np.float32)[None]}


def _tramo_pos(t: int, largo_tok: int) -> int:
    """Tramo de la posicion absoluta ``t`` de un pedido de ~``largo_tok`` tokens."""
    prog = t / max(largo_tok, 1)
    return 0 if prog < 0.4 else (2 if prog >= 0.6 else 1)


def _h_pos(semilla: int, pedido: int, t0: int, n: int, base_h) -> np.ndarray:
    """h [n, H] de las posiciones absolutas t0 .. t0 + n - 1 del pedido: funcion
    fija de (semilla, pedido, posicion)."""
    out = np.empty((n, H), np.float32)
    for i in range(n):
        g = np.random.default_rng([semilla, 7919, pedido, t0 + i])
        if base_h is None:
            out[i] = g.normal(0, 1, H)
        else:
            out[i] = g.normal(0, 1, base_h.shape[0]) @ base_h + 0.1 * g.normal(0, 1, H)
    return out


def generar(salida, filas: int = 3000, pedidos: int = 8, V: int = 2048,
            semilla: int = 0, rango: int = 32, frag_filas: int = 1000,
            dejar_parcial: bool = False, dt: float = 0.25,
            beta=(1.5, 1.0, 0.7), desvio=(0.2, 0.2, 0.2),
            control_cada: int = 4, *, posiciones: int,
            largo_medio: int | None = None,
            dim_h: int | None = DIM_H, capa: tuple | None = None,
            capa_fijo: bool = False,
            minp_alterno: float | None = None) -> pathlib.Path:
    """``largo_medio``: pasos medios por pedido (por defecto filas / pedidos);
    ``dim_h``: dimension del subespacio de ``h5`` (None = isotropo en H, el caso
    dificil: un adaptador no tiene de donde generalizar). ``minp_alterno``: los
    pedidos impares del grupo vivo recorren el borrador con ese multiplicador del
    min_p (``min(min_p * m, 1)`` antes de tau, como el servidor) y se registra en
    ``minp_m``; los demas con 1. Sin esto ``minp_m`` queda sin registrar (NaN)."""
    from vllm.idiotsavant.vivo import captura

    P = int(posiciones)
    if not 1 <= P <= 16:
        raise ValueError(f"posiciones {P}: van de 1 a 16")
    salida = pathlib.Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(semilla)
    cab = _cabeza(salida / "sintetica", V, rango, rng)
    U = [rng.normal(0, d / np.sqrt(H), (H, 4)).astype(np.float32) for d in desvio]
    # estados finales en un subespacio de DIM_H dimensiones (mas ruido chico), como
    # los reales (rango efectivo bajo); |h| ~ sqrt(H) igual que antes
    base_h = (None if dim_h is None else np.linalg.qr(rng.normal(
        0, 1, (H, dim_h)))[0].T * np.sqrt(H / dim_h))
    W = [rng.normal(0, 1.0, (4, H)).astype(np.float32) for _ in desvio]
    for t_, tn_ in enumerate(leer.TRAMOS):  # la capa "oraculo": h_obj = h + (hU)W
        guardar_capa(salida / "sintetica" / f"desvio_{tn_}.safetensors", U[t_], W[t_])
    formas = {**formas_rechazo(P), **captura.formas(H, P)}
    t_ini = 1_700_000_000.0
    hist: dict[int, Counter] = {}
    ult: dict[int, int] = {}
    largo: dict[int, int] = {}
    largo_tok: dict[int, int] = {}
    hechos: dict[int, int] = {}
    params: dict[int, tuple] = {}
    activos: list[int] = []
    siguiente = 0
    paso = 0
    escritas = 0
    numero = 0
    frag = None
    pedidos_fila = []
    while escritas < filas:
        while len(activos) < pedidos:
            p = siguiente
            siguiente += 1
            activos.append(p)
            lm = largo_medio or filas // pedidos
            largo[p] = int(rng.integers(max(lm // 2, 2), lm * 2))
            largo_tok[p] = 2 * largo[p]  # ~2 tokens por paso
            hechos[p] = 0
            hist[p] = Counter()
            ult[p] = int(rng.integers(V))
            params[p] = (0.7, -1 if rng.random() < 0.8 else 12,
                         1.0 if rng.random() < 0.8 else 0.95,
                         0.05 if rng.random() < 0.7 else 0.0,
                         1.0 if rng.random() < 0.7 else 1.05, 0.0, 0.0)
            pedidos_fila.append({"indice": p, "grupo": "control" if p % control_cada
                                 == 0 else "vivo", "entrada": t_ini + paso * dt})
        paso += 1
        lotes = []
        for p in list(activos):
            # todo lo del modelo depende de la POSICION absoluta en el texto del pedido
            # (h y tramo), no del paso que la verifica: dos pasos que ven la misma
            # posicion con el mismo prefijo ven la misma p, como un modelo de verdad
            # (lo necesita el evaluador condicionado al texto emitido)
            pos0 = sum(hist[p].values())
            tramos = np.array([_tramo_pos(t, largo_tok[p]) for t in
                               range(pos0, pos0 + P + 1)])
            tramo = int(tramos[0])
            temp, top_k, top_p, min_p, rep, frec, pres = params[p]
            h_todas = _h_pos(semilla, p, pos0, P + 1, base_h)
            hb = leer.f32_a_bf16(h_todas[:P])
            hf_todas = leer.bf16_a_f32(leer.f32_a_bf16(h_todas))
            # con ``capa`` (tramo, A, B, alfa) puesta en el grupo vivo de ese tramo,
            # el borrador lee h' = bf16(h + alfa bf16(bf16(h A) B)); h5 sigue siendo h
            usa = (capa is not None and tramo == capa[0]
                   and p % control_cada != 0)
            hd = aplicar_capa(hb, capa[1], capa[2], capa[3]) if usa else hb
            if usa and capa_fijo:
                # los candidatos de h (sin la capa), con el unario de h': el
                # conjunto fijo del juez
                cand, _ = cab.top16(hb)
                un = unario_de(cab, hd[None], cand[None])[0]
            else:
                cand, un = cab.top16(hd)
            pares = cab.selector(leer.bf16_a_f32(hd)[None], cand[None], un[None],
                                 np.array([ult[p]]))[0]
            # recorrido
            mult = (minp_alterno if minp_alterno is not None and p % 2 == 1
                    and p % control_cada != 0 else 1.0)
            mp_j = B.minp_efectivo(np.array([min_p]), np.full((1, P), mult))[0]
            borr = np.zeros(P, np.int64)
            punt = np.zeros((P, K), np.float32)
            q = np.zeros((P, K))
            prev = 0
            for j in range(P):
                s = pares[j, prev][None]
                cu = np.array([[hist[p][int(t)] + int((borr[:j] == t).sum())
                                for t in cand[j]]])
                s = B.penalizar(s, cu > 0, cu, np.array([rep]), np.array([frec]),
                                np.array([pres]))
                s = B.filtrar(s, np.array([temp]), np.array([top_k]),
                              np.array([top_p]), mp_j[j:j + 1])[0]
                lq = B.log_softmax(s / temp)
                g = rng.gumbel(size=K)
                e = int(np.argmax(np.where(np.isfinite(lq), lq + g, -np.inf)))
                borr[j] = cand[j, e]
                punt[j] = s
                q[j] = np.exp(lq)
                prev = e
            # modelo
            h_obj = np.stack([hf_todas[j] + (hf_todas[j] @ U[t_]) @ W[t_]
                              for j, t_ in enumerate(tramos)])
            lg = (cab.logits(leer.f32_a_bf16(h_obj)).numpy()
                  * np.asarray(beta)[tramos][:, None])
            cuentas = np.zeros((P + 1, V), np.int64)
            for t_, c_ in hist[p].items():
                cuentas[:, t_] += c_
            for j in range(1, P + 1):
                for t_ in borr[:j]:
                    cuentas[j, t_] += 1
            pfull = np.stack([_procesar(lg[j:j + 1], cuentas[j], temp, top_k, top_p,
                                        min_p, rep, frec, pres)[0]
                             for j in range(P + 1)])
            acept, cs, Rs, us = _bloque(pfull, cand, q, borr, rng)
            sig = int(rng.choice(V, p=_remuestreo(pfull, cand, q, acept, cs)))
            emit = list(borr[:acept]) + [sig]
            oi = np.argsort(-lg, -1, kind="stable")[:, :K]
            ol = np.take_along_axis(lg, oi, -1).astype(np.float32)
            prop = {"h5": hb, "cand": cand.astype(np.int32),
                    "unario": un.astype(np.float16),
                    "pares": pares.astype(np.float16), "punt": punt,
                    "borr": borr.astype(np.int32),
                    # lo que lee el walk: sin prompt; cuenta de la salida previa
                    "pen_prompt": np.zeros((P, K), np.uint8),
                    "pen_cuenta": np.array([[hist[p][int(t)] for t in cand[j]]
                                            for j in range(P)], np.int16),
                    "t_ns": int((t_ini + paso * dt) * 1e9), "paso": paso,
                    "pedido": p, "tramo": tramo,
                    "grupo": 1 if p % control_cada == 0 else 0,
                    "ranura": 1 + tramo if usa else 0,
                    "alfa": float(capa[3]) if usa else 0.0,
                    "tau": np.ones(P, np.float32), "temp": temp,
                    "top_k": top_k, "top_p": top_p, "min_p": min_p, "rep": rep,
                    "frec": frec, "pres": pres}
            if minp_alterno is not None:
                prop["minp_m"] = np.full(P, mult, np.float32)
            fila = captura.unir(prop, P, acept + 1, np.array(emit),
                                oi.astype(np.int32), ol)
            fila.update(_del_rechazo(pfull, cand, punt, temp, emit, cs, Rs, us))
            lotes.append(fila)
            hist[p].update(int(t) for t in emit)
            ult[p] = int(emit[-1])
            hechos[p] += 1
            if hechos[p] >= largo[p]:
                activos.remove(p)
        if frag is None:
            frag = captura.Fragmento(salida / "pasos", numero, formas)
            numero += 1
        frag.agregar(captura.juntar(lotes))
        escritas += len(lotes)
        if frag.filas >= frag_filas and escritas < filas:
            frag.cerrar()
            frag = None
    if frag is not None:
        if dejar_parcial:
            for f in frag.archivos.values():  # corte abrupto: cabecera con N = 0
                f._f.flush()
                f._f.seek(0)
                f._f.write(f._cabecera(0))
                f._f.close()
        else:
            frag.cerrar()
    ficha = {"formato": 1, "commit": "sintetica", "rama": "sintetica",
             "opciones": {}, "modelo": None, "borrador": None, "tp": 1,
             "posiciones": P, "candidatos": K, "oculto": H,
             "tramos": list(leer.TRAMOS), "grupos": list(leer.GRUPOS),
             "control_por_ciento": 100 // control_cada,
             "arreglos": captura.formas_ficha(H, P),
             "meta": [list(x) if len(x) == 2 else [x[0], x[1], list(x[2])]
                      for x in captura.meta(P).descr],
             "inicio": t_ini, "fin": t_ini + paso * dt,
             "sintetica": {"lm_head": "sintetica/lm_head.safetensors",
                           "selector": "sintetica/selector.safetensors",
                           "semilla_signos": 20260924, "beta": list(beta),
                           "dim_h": dim_h,
                           "oraculo": {tn: f"sintetica/desvio_{tn}.safetensors"
                                       for tn in leer.TRAMOS},
                           "desvio": list(desvio), "semilla": semilla}}
    (salida / "ficha.json").write_text(json.dumps(ficha, indent=1))
    with (salida / "pedidos.jsonl").open("w") as f:
        for x in pedidos_fila:
            f.write(json.dumps({**x, "hash": f"{x['indice']:016x}", "agente": None,
                                "fin": x["entrada"], "motivo": "stop",
                                "tokens_prompt": 0, "tokens_salida": 0,
                                "reasoning_effort": None}) + "\n")
    _serie(salida)
    return salida


def _serie(salida: pathlib.Path) -> None:
    from vivo import reproducir as Rp

    c = leer.Corrida(salida)
    m = c.meta().meta
    if not len(m):
        return
    real = m["n_acept"].astype(np.float64)
    P = int(c.ficha["posiciones"])
    pm = np.stack([(real > j) for j in range(P)], 1).astype(np.float64)
    Rp.escribir_serie(Registro(salida), m, real, pm, 10.0, None)
    (salida / "eventos.jsonl").write_text(json.dumps({
        "t": float(m["t_ns"].min()) / 1e9, "origen": "sintetica", "tipo": "captura",
        "antes": None, "despues": {"nivel": 1}, "motivo": "corrida sintetica",
        "resultado": None}) + "\n")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("salida")
    ap.add_argument("--filas", type=int, default=3000)
    ap.add_argument("--pedidos", type=int, default=8)
    ap.add_argument("--vocab", type=int, default=2048)
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--frag-filas", type=int, default=1000)
    ap.add_argument("--dejar-parcial", action="store_true")
    ap.add_argument("--posiciones", type=int, required=True)
    ap.add_argument("--dim-h", type=int, default=DIM_H, help="0 = h isotropo")
    ap.add_argument("--largo-medio", type=int, default=None)
    a = ap.parse_args(argv)
    t0 = time.time()
    s = generar(a.salida, a.filas, a.pedidos, a.vocab, a.semilla,
                frag_filas=a.frag_filas, dejar_parcial=a.dejar_parcial,
                posiciones=a.posiciones, largo_medio=a.largo_medio,
                dim_h=a.dim_h or None)
    print(f"fila sintetica {s}: {a.filas} filas en {time.time() - t0:.0f} s",
          flush=True)


if __name__ == "__main__":
    main()
