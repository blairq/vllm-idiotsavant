"""Algoritmos del borrador vivo FUERA DE LINEA sobre una corrida capturada (solo
lee la corrida; escribe en ``CORRIDA/reproducciones/NOMBRE/``).

    fuera_de_linea.py rejilla CORRIDA [--taus 0.4,0.5,...] [--entrenar 0.7] [--nombre N]
    fuera_de_linea.py adaptador CORRIDA [--entrenar 0.7] [--pasos 2000] [--tandas 10]
        [--rangos 8,16,32] [--controles] [--descomponer] [--extra CORRIDA2]
    fuera_de_linea.py sesion CORRIDA [--pasos 2000] [--rangos 8]  (adaptador con
        controles + rejilla, mismo corte por tramo)

``rejilla``: con las filas del primer ``--entrenar`` del tiempo de cada tramo, por
tramo y posicion j, cada tau de la lista solo en j (el resto, la registrada) contra
sin cambios con el juez del texto emitido (``texto``, apareado por fila; IC95
agrupado por pedido; el ESS de importancia queda como dato): el optimo de la celda
(y si cae en el borde). Se propone un cambio solo con la regla de ``tau_rejilla``
(``margen``, ``exigir_ic``); la combinacion propuesta se mide en las filas de la
eleccion (optimista) y en el resto de cada tramo (no visto al elegir).

``adaptador``: ``adaptador_rapido`` entrenado con las filas del primer
``--entrenar`` del tiempo de cada tramo (validacion interna, parada temprana, regla
del juez para proponer) y juzgado en el resto con el juez del texto: por tramo, la
capa (propuesta o no: la no propuesta se marca) contra sin capa en cada grada de
alfa, mas truncar y reusar como dato; la curva de validacion; con ``--descomponer``,
la ganancia en filas con el mismo conjunto de candidatos contra las que cambia,
solo reordenar (candidatos nuevos en -inf) y alfa 1e-6 (control); con
``--controles``, la capa nula (B = 0, tiene que dar 0), una al azar de la misma
norma y una entrenada con las etiquetas barajadas (tienen que dar <= 0 o un IC que
cruce 0). El juez usa el conjunto de candidatos registrado: solo ve reordenar, no
los candidatos nuevos (se queda corto).

``sesion``: ``adaptador`` con ``--controles`` y despues ``rejilla``, con el mismo
corte; una fila por tramo y grada con nula, azar, barajada y entrenada.

Filas ``fila fuera ...``; todo va tambien a ``resumen.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time

_VARS_HILOS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
               "NUMEXPR_NUM_THREADS")


def _hilos_de_argv(argv: list[str]) -> int | None:
    """``--hilos N`` leido de la linea de comandos ANTES de importar numpy y torch
    (las bibliotecas fijan su cantidad de hilos al cargarse)."""
    for i, x in enumerate(argv):
        if x == "--hilos" and i + 1 < len(argv):
            return int(argv[i + 1])
        if x.startswith("--hilos="):
            return int(x.split("=", 1)[1])
    return None


# solo como programa: importado (pruebas) no toca el entorno del proceso
_HILOS_PREVIOS = _hilos_de_argv(sys.argv[1:]) if __name__ == "__main__" else None
if _HILOS_PREVIOS is not None and _HILOS_PREVIOS >= 1:
    for _k in _VARS_HILOS:
        os.environ[_k] = str(_HILOS_PREVIOS)

import numpy as np  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from vivo import leer  # noqa: E402
from vivo import reproducir as Rp  # noqa: E402
from vivo.estado import (  # noqa: E402
    MINP_MAX,
    MINP_MIN,
    NT,
    TAU_MAX,
    TAU_MIN,
    TRAMOS,
    Estado,
    escribir_json,
    leer_capa,
)


def _fila(texto: str) -> None:
    print(f"fila fuera {texto}", flush=True)


def _tau_registrada(m, P) -> tuple[np.ndarray, dict]:
    """tau por tramo [NT, P]: la mediana de lo registrado en el grupo vivo, y cuantas
    filas se apartan de ella (si hay, la comparacion mezcla taus)."""
    out = np.ones((NT, P), np.float32)
    aparte = {}
    for t in range(NT):
        s = (m["tramo"] == t) & (m["n_prop"] > 0)
        if s.any():
            out[t] = np.median(m["tau"][s], 0)
            aparte[TRAMOS[t]] = int((np.abs(m["tau"][s] - out[t]) > 1e-6)
                                    .any(-1).sum())
    return out, aparte


def _corrida(a) -> leer.Corrida:
    """La corrida con solo los fragmentos de ``--fragmentos`` (todos si no se da),
    con una fila por fragmento usado: filas, tiempo y pedidos."""
    sel = getattr(a, "fragmentos", None)
    fj = getattr(a, "fragmentos_juicio", None)
    if fj and not sel:
        raise SystemExit("--fragmentos-juicio pide --fragmentos (los de elegir)")
    lista = None if not sel else sel.split(",") + (fj.split(",") if fj else [])
    c = leer.Corrida(a.corrida, lista)
    for fr in c.fragmentos():
        mm = c.lote(("meta",), [fr], opcionales=False).meta if fr.n else None
        _fila(f"fragmento {fr.carpeta.name}: {fr.n} filas"
              + (f", t {mm['t_ns'].min() / 1e9:.0f}-{mm['t_ns'].max() / 1e9:.0f} s "
                 f"({(mm['t_ns'].max() - mm['t_ns'].min()) / 6e10:.1f} min), "
                 f"{len(np.unique(mm['pedido']))} pedidos, aceptados por paso "
                 f"{mm['n_acept'].mean():.3f}" if mm is not None else ""))
    if not c.fragmentos():
        raise SystemExit(f"--fragmentos {sel}: ninguno en {c.ruta}")
    return c


def _separar_pedidos(a, lote) -> None:
    """Con ``--fragmentos-juicio`` (dos capturas en la misma corrida) el numero de
    pedido de las filas de juicio se corre 10 000 000: el indice de pedido puede
    repetirse entre capturas, y el texto emitido y el error agrupado van por pedido."""
    fj = getattr(a, "fragmentos_juicio", None)
    if not fj:
        return
    m = lote.meta.copy()
    j = np.isin(lote.origen[:, 0], [int(x) for x in fj.split(",")])
    m["pedido"] = np.where(j & (m["pedido"] >= 0), m["pedido"] + 10_000_000,
                           m["pedido"])
    lote.datos["meta"] = m


def _entrena(a, lote) -> np.ndarray:
    """[N] bool: filas para entrenar y elegir. Con ``--fragmentos-juicio``, las de
    ``--fragmentos`` (y se juzga en las otras: entre sesiones); si no, el primer
    ``--entrenar`` del tiempo de cada tramo."""
    fj = getattr(a, "fragmentos_juicio", None)
    if fj:
        return ~np.isin(lote.origen[:, 0], [int(x) for x in fj.split(",")])
    return _primero(lote.meta, a.entrenar)


def _partes_txt(a) -> tuple[str, str]:
    """(donde se elige o entrena, donde se juzga), para las filas."""
    fj = getattr(a, "fragmentos_juicio", None)
    if fj:
        return (f"los fragmentos {a.fragmentos}", f"los fragmentos de juicio {fj}")
    return (f"el primer {a.entrenar:.0%} del tiempo de cada tramo",
            f"el {1 - a.entrenar:.0%} final del tiempo de cada tramo")


def _condiciones(lote, sel: np.ndarray) -> dict[str, np.ndarray]:
    """Filas de ``sel`` agrupadas por tramo y condicion REGISTRADA de cada fila (tau
    y multiplicador del min_p por posicion, ``minp_m``; 1 si la captura no lo trae):
    con bloques alternados en una misma captura cada condicion va aparte, sin mirar
    el fragmento."""
    m = lote.meta
    tau = np.round(m["tau"].astype(np.float64), 4)
    mm = np.round(lote.minp_m().astype(np.float64), 4)
    out: dict[str, np.ndarray] = {}
    for t, tn in enumerate(TRAMOS):
        st = sel & (m["tramo"] == t)
        if not st.any():
            continue
        clave = np.concatenate([tau, mm], 1)[st]
        u, inv = np.unique(clave, axis=0, return_inverse=True)
        idx = np.flatnonzero(st)
        for i, k in enumerate(u):
            s = np.zeros(len(m), bool)
            s[idx[inv.reshape(-1) == i]] = True
            P = tau.shape[1]
            out[f"{tn} / tau {k[:P].tolist()} min_p x{k[P:].tolist()}"] = s
    return out


def _grupos_inversa(a, lote, sel) -> dict[str, np.ndarray]:
    """Por tramo, o con ``--por-condicion`` por tramo y condicion registrada."""
    if getattr(a, "por_condicion", False):
        return _condiciones(lote, sel)
    m = lote.meta
    return {tn: sel & (m["tramo"] == t) for t, tn in enumerate(TRAMOS)
            if (sel & (m["tramo"] == t)).any()}


def _primero(m, frac: float) -> np.ndarray:
    """[N] bool: el primer ``frac`` del tiempo DE CADA TRAMO (por ``t_ns``); el
    resto es lo que se juzga. Partir por tramo deja la misma proporcion en cada uno
    aunque los tramos no se repartan parejo en el tiempo."""
    out = np.zeros(len(m), bool)
    for t in np.unique(m["tramo"]):
        idx = np.flatnonzero(m["tramo"] == t)
        idx = idx[np.argsort(m["t_ns"][idx], kind="stable")]
        out[idx[:int(len(idx) * frac)]] = True
    return out


def _dif(r1, r0, sel, ped, tn, k="texto") -> dict:
    d = Rp.dif_pareada(r1.cota(k)[sel], r0.cota(k)[sel], ped[sel])
    e = (r1.ess or {}).get(tn, {})
    # el juez del texto no tiene pesos: siempre concluye (su IC es el que decide);
    # el ESS que se informa es el de importancia (secundaria)
    d.update({"cota": k, "ess": e.get("ess"), "ess_n": e.get("n"),
              "concluyente": True if k == "texto" else bool(e.get("concluyente"))})
    return d


def _fmt(d) -> str:
    if not d.get("n"):
        return "sin pasos"
    return (f"{d['dif']:+.4f} [{d['ic95'][0]:+.4f}, {d['ic95'][1]:+.4f}] "
            f"({d.get('cota', '?')}; {d['n']} filas, {d.get('grupos')} pedidos; ESS de "
            f"importancia {d['ess']}/{d.get('ess_n')} filas del tramo)"
            + ("" if d["concluyente"] else " NO CONCLUYENTE"))


def _cuentas(info) -> dict:
    return info.get("delta_camino", {})


def rejilla(a) -> dict:
    from vivo.algoritmos import leer_config

    cfg = leer_config(a.config)["tau_rejilla"]
    margen = float(cfg.get("margen", 0.01))
    exigir_ic = bool(cfg.get("exigir_ic", True))
    tau_min, tau_max = TAU_MIN, TAU_MAX     # los del servidor (vivo.estado)
    c = _corrida(a)
    P = c.posiciones
    lote = c.lote(Rp.SIN_H5)
    _separar_pedidos(a, lote)
    m = lote.meta
    ctx = Rp.Contexto(lote, a.tau_orden)
    base = Rp.evaluar_real(ctx)
    r0, i0 = Rp.evaluar(ctx, None, 0, a.semilla, base=base)
    ped = m["pedido"].astype(np.int64)
    # se elige en el primer ``entrenar`` del tiempo de cada tramo (o en los
    # fragmentos de elegir) y se mide en el resto
    elegir = _entrena(a, lote)
    tau0, aparte = _tau_registrada(m[elegir], P)
    _fila(f"rejilla {c.ruta.name}: {len(lote)} filas, P = {P}; elige en "
          f"{_partes_txt(a)[0]} ({int(elegir.sum())} filas), mide en "
          f"{_partes_txt(a)[1]}; solo tau (el min_p de cada fila, el registrado); "
          f"rango del servidor [{tau_min:g}, {tau_max:g}]"
          f"; regla: concluyente, ganancia >= {margen}"
          + (" e IC95 > 0" if exigir_ic else "") + f"; tau registrada por tramo "
          f"{tau0.tolist()}; filas con otra tau {aparte}; sin cambios: posiciones "
          f"{_cuentas(i0)}")
    taus = [float(x) for x in a.taus.split(",")]
    res: dict = {"taus": taus, "tau_registrada": tau0.tolist(), "margen": margen,
                 "exigir_ic": exigir_ic, "celdas": {}, "optimo": {}}
    propuesta = tau0.copy()
    # control: la tau registrada como variante tiene que dar exactamente 0
    e = Estado(P)
    e.minp_registrada = True
    e.tau_tramo = tau0.copy()
    rc, ic = Rp.evaluar(ctx, e, 0, a.semilla, base=base)
    res["control_tau_registrada"] = {}
    for t, tn in enumerate(TRAMOS):
        sel = (m["tramo"] == t) & (m["grupo"] == 0) & ctx.valido & elegir
        if sel.any():
            res["control_tau_registrada"][tn] = _dif(rc, r0, sel, ped, tn)
    _fila("rejilla control tau registrada contra sin cambios (tiene que dar 0): "
          + "; ".join(f"{tn} {d['dif']:+.6f} ESS {d['ess']}/{d['n']}" for tn, d in
                      res["control_tau_registrada"].items())
          + f"; posiciones {_cuentas(ic)}")
    t0 = time.time()
    for t, tn in enumerate(TRAMOS):
        sel = (m["tramo"] == t) & (m["grupo"] == 0) & ctx.valido & elegir
        if not sel.any():
            continue
        for j in range(P):
            celdas = {}
            for v in taus:
                if abs(v - tau0[t, j]) < 1e-6:
                    continue
                e = Estado(P)
                e.minp_registrada = True
                e.tau_tramo = tau0.copy()
                e.tau_tramo[t, j] = v
                r1, i1 = Rp.evaluar(ctx, e, 0, a.semilla, sel=sel, base=base)
                d = _dif(r1, r0, sel, ped, tn)
                d["posiciones"] = _cuentas(i1)
                celdas[f"{v:g}"] = d
            con = {k: d for k, d in celdas.items() if d["n"]}
            opt = max(con, key=lambda k: con[k]["dif"]) if con else None
            borde = opt is not None and float(opt) in (min(taus), max(taus))
            # solo dentro de lo que el servidor acepta (fuera: diagnostico)
            buenas = [k for k, d in con.items() if d["concluyente"]
                      and tau_min <= float(k) <= tau_max
                      and d["dif"] >= margen and (not exigir_ic or d["ic95"][0] > 0)]
            mejor = max(buenas, key=lambda k: con[k]["dif"]) if buenas else None
            if mejor is not None:
                propuesta[t, j] = float(mejor)
            res["celdas"][f"{tn}/{j}"] = celdas
            res["optimo"][f"{tn}/{j}"] = {"tau": opt, "en_el_borde": borde,
                                         "propuesta": float(propuesta[t, j])}
            _fila(f"rejilla {tn} posicion {j}: " + "; ".join(
                f"tau {k} {_fmt(d)}" for k, d in celdas.items())
                + f" -> optimo {opt}" + (" (BORDE de la rejilla)" if borde else "")
                + f", propuesta {propuesta[t, j]:g}")
    e = Estado(P)
    e.minp_registrada = True
    e.tau_tramo = propuesta
    r1, i1 = Rp.evaluar(ctx, e, 0, a.semilla, base=base)
    res["propuesta"] = propuesta.tolist()
    for parte, mask in (("eleccion", elegir), ("medicion", ~elegir)):
        res[f"combinada_{parte}"] = {}
        for t, tn in enumerate(TRAMOS):
            sel = (m["tramo"] == t) & (m["grupo"] == 0) & ctx.valido & mask
            if sel.any():
                # la ESS de r1 es de todas las filas del tramo: la de la parte sale
                # de evaluar solo esa parte
                r1p, _ = Rp.evaluar(ctx, e, 0, a.semilla, sel=sel, base=base)
                res[f"combinada_{parte}"][tn] = _dif(r1p, r0, sel, ped, tn)
        _fila(f"rejilla propuesta {propuesta.tolist()}; combinada contra sin cambios "
              f"en {parte} "
              + ("(los mismos datos con que se eligio: optimista)" if parte ==
                 "eleccion" else f"({_partes_txt(a)[1]}, no visto al elegir)")
              + ": "
              + "; ".join(f"{tn} {_fmt(d)}" for tn, d in
                          res[f"combinada_{parte}"].items()))
    _fila(f"rejilla posiciones de la combinada {_cuentas(i1)}; "
          f"{time.time() - t0:.0f} s")
    return res


def _ventana(lt, anc):
    from vivo.algoritmos import Ventana

    mm = lt.meta
    return Ventana(float(mm["t_ns"].min()) / 1e9, float(mm["t_ns"].max()) / 1e9, lt,
                   mm["n_acept"].astype(float), mm["alfa"].astype(float), anc)


def _entrenar(a, v_ent, cab, salida, rango, P, nombre):
    """Un ``adaptador_rapido`` entrenado sobre ``v_ent`` (``a.pasos`` pasos en
    ``a.tandas`` tandas) que publica una sola vez, al final."""
    from vivo.algoritmos import Entorno, crear, leer_config

    cfg = leer_config(a.config)["adaptador_rapido"]
    cfg.update({"publicar_s": 1e18, "historia_s": 1e18, "rango": rango,
                "pasos_por_tanda": max(1, a.pasos // a.tandas),
                "max_filas": len(v_ent.lote) + 1,
                **({"paciencia": a.paciencia} if a.paciencia is not None else {}),
                **({"objetivo": a.objetivo} if getattr(a, "objetivo", None) else {})})
    ent = Entorno(salida / nombre, lambda: cab, semilla=a.semilla, cota="texto")
    alg = crear("adaptador_rapido", {"adaptador_rapido": cfg}, ent)
    for t in range(NT):
        alg._tramo(t).ultimo_publicado = np.inf
    estado = Estado(P)
    if getattr(a, "tau_base", None) is not None:
        estado.tau_tramo = np.asarray(a.tau_base, np.float32).copy()
    t0 = time.time()
    for i in range(a.tandas):
        if i == a.tandas - 1:
            alg.publicar_s = -np.inf
        alg.paso(v_ent, estado)
    return alg, time.time() - t0


def _juzgar(alg, t, ctx, v_pru, A, B_, gradas, descomponer: bool) -> dict:
    """La capa contra sin capa en ``v_pru`` (vivo, tramo t) en cada grada, con
    importancia, truncar y reusar, ESS y posiciones; con ``descomponer``, a alfa 1:
    filas donde el conjunto de candidatos no cambia contra las que cambia, solo
    reordenar (candidatos nuevos en -inf) contra todo, y alfa 1e-6 (control: ~0)."""
    from vivo import cabeza as C

    mp = v_pru.lote.meta
    tn = TRAMOS[t]
    sel = ((mp["tramo"] == t) & (mp["grupo"] == 0) & ctx.valido & (mp["pedido"] >= 0)
           & (ctx.anclas >= 0))
    ped = mp["pedido"].astype(np.int64)
    base = Rp.evaluar_real(ctx)
    e0 = Estado(len(mp["tau"][0]))
    if getattr(ctx, "tau_base", None) is not None:
        e0.tau_tramo = np.asarray(ctx.tau_base, np.float32).copy()
    if getattr(ctx, "tau_registrada", False):
        # base: la condicion registrada de cada fila (tau y min_p)
        e0.tau_registrada = e0.minp_registrada = True
    r0, _ = Rp.evaluar(ctx, e0, alg.mc, alg.semilla, sel=sel, base=base)

    def con(alfa):
        e1 = e0.copia()
        e1.pesos[1 + t] = (A, B_)
        e1.ranura_tramo[t] = 1 + t
        e1.alfa_tramo[t] = alfa
        return e1

    out: dict = {"filas": int(sel.sum()), "gradas": {}}
    r1 = i1 = None
    # alfa 1e-6: h' = h en bf16; la capa pasa por la cabeza emulada igual (control)
    for al in list(gradas) + ([1e-6] if descomponer else []):
        r1, i1 = Rp.evaluar(ctx, con(al), alg.mc, alg.semilla, sel=sel, base=base)
        d = _dif(r1, r0, sel, ped, tn)
        d["cotas"] = {k: Rp.dif_pareada(r1.cota(k)[sel], r0.cota(k)[sel], ped[sel])
                      ["dif"] for k in Rp.COTAS}
        d["posiciones"] = i1.get("delta_camino")
        out["gradas"][f"{al:g}"] = d
        out.setdefault("_filas", {})[f"{al:g}"] = r1.cota("texto")[sel]
    out["_ped"] = ped[sel]
    combo = getattr(ctx, "combo", None)
    if combo and t in combo:
        # a alfa 1 encima de la mejor tau x min_p del tramo, contra esa sola
        from vivo import texto as Tx

        if getattr(ctx, "_xt_combo", None) is None:
            ctx._xt_combo = Tx.texto(ctx)
        tau_c, minp_c = combo[t]
        ec0 = Estado(len(mp["tau"][0]))
        ec0.tau_tramo = np.asarray(tau_c, np.float32).copy()
        ec0.minp_tramo = np.asarray(minp_c, np.float32).copy()
        ec1 = ec0.copia()
        ec1.pesos[1 + t] = (A, B_)
        ec1.ranura_tramo[t] = 1 + t
        ec1.alfa_tramo[t] = 1.0
        dn = np.arange(ec0.posiciones)[None] < mp["n_prop"].astype(np.int64)[:, None]
        sc = [np.where(dn, Tx.evaluar(ctx, e_, sel, ctx._xt_combo)["block"],
                       0.0).sum(1)
              for e_ in (ec0, ec1)]
        out["sobre_combinacion"] = Rp.dif_pareada(sc[1][sel], sc[0][sel], ped[sel])
    if not descomponer:
        return out
    r1, i1 = Rp.evaluar(ctx, con(1.0), alg.mc, alg.semilla, sel=sel, base=base)
    fs = np.flatnonzero(sel)
    h2 = C.aplicar_capa(v_pru.lote["h5"][fs], A, B_, 1.0)
    c2, _ = C.candidatos(ctx.cabeza, h2, ctx.vocab, Rp._extra(v_pru.lote, fs))
    creg = v_pru.lote["cand"][fs].astype(np.int64)
    n = mp["n_prop"][fs].astype(np.int64)
    dentro = np.arange(creg.shape[1])[None] < n[:, None]
    mismo = (np.sort(c2, -1) == np.sort(creg, -1)).all(-1) | ~dentro
    cambia = np.zeros(len(mp), bool)
    cambia[fs] = ~mismo.all(1)
    partes = {}
    for nom, msk in (("conjunto_igual", sel & ~cambia), ("conjunto_cambia",
                                                          sel & cambia)):
        partes[nom] = Rp.dif_pareada(r1.cota("texto")[msk],
                                     r0.cota("texto")[msk], ped[msk])
        partes[nom]["fraccion"] = float(msk.sum() / max(sel.sum(), 1))
    ctx.sin_nuevos = True
    try:
        rr, ir_ = Rp.evaluar(ctx, con(1.0), alg.mc, alg.semilla, sel=sel, base=base)
    finally:
        ctx.sin_nuevos = False
    partes["solo_reordenar"] = _dif(rr, r0, sel, ped, tn)
    partes["solo_reordenar"]["posiciones"] = ir_.get("delta_camino")
    out["descomposicion"] = partes
    return out


def _fmt_juicio(j) -> str:
    s = "; ".join(f"alfa {k} {_fmt(d)} (truncar {d['cotas']['truncar']:+.4f}, reusar "
                  f"{d['cotas']['reusar']:+.4f}) pos {d['posiciones']}"
                  for k, d in j["gradas"].items())
    if "descomposicion" in j:
        dd = j["descomposicion"]
        s += ("; a alfa 1: conjunto igual "
              f"{dd['conjunto_igual']['dif']} ({dd['conjunto_igual']['fraccion']:.2f}"
              f" de las filas), cambia {dd['conjunto_cambia']['dif']} "
              f"({dd['conjunto_cambia']['fraccion']:.2f}); solo reordenar "
              f"{_fmt(dd['solo_reordenar'])}")
    return s


def _capa_aleatoria(A, B_, h_bits, semilla):
    """Capa al azar con el mismo rango y la misma norma media de ``(h A) B`` sobre
    ``h_bits`` que (A, B)."""
    rng = np.random.default_rng(semilla + 99)
    h = leer.bf16_a_f32(h_bits).reshape(-1, h_bits.shape[-1])
    A2 = rng.normal(0, 1, A.shape).astype(np.float32)
    B2 = rng.normal(0, 1, B_.shape).astype(np.float32)
    n1 = np.linalg.norm((h @ A) @ B_, axis=-1).mean()
    n2 = np.linalg.norm((h @ A2) @ B2, axis=-1).mean()
    return A2, (B2 * (n1 / max(n2, 1e-12))).astype(np.float32)


def _barajar(lote, ent_mask_tramo, semilla):
    """Copia de ``lote`` con ``h5`` permutado entre filas del mismo tramo: las
    etiquetas (lo que emitio el modelo) quedan con la entrada de otra fila."""
    rng = np.random.default_rng(semilla + 7)
    datos = dict(lote.datos)
    h = datos["h5"].copy()
    for idx in ent_mask_tramo:
        h[idx] = h[rng.permutation(idx)]
    datos["h5"] = h
    return leer.Lote(datos, lote.origen)


PUESTOS = ((1, 16), (17, 32), (33, 100), (101, 1000), (1001, None))


def fuera16(a) -> dict:
    """En cada rechazo (posicion ``n_acept < n_prop``) la palabra correcta es la
    que emitio el modelo ahi (``emit[n_acept]``): si estaba entre los 16
    candidatos registrados y, con la cabeza servida (``cabeza.Cabeza.logits``:
    int8, bf16), en que puesto del vocabulario completo estaba. Por tramo y
    posicion; ``--muestra`` filas al azar (0: todas)."""
    import torch

    c = _corrida(a)
    lote = c.lote(("meta", "h5", "cand", "emit"))
    m = lote.meta
    j = m["n_acept"].astype(np.int64)
    rech = np.flatnonzero((m["n_prop"] > 0) & (j < m["n_prop"]))
    if a.muestra and len(rech) > a.muestra:
        rech = np.sort(np.random.default_rng(a.semilla).choice(rech, a.muestra,
                                                                replace=False))
    jj = j[rech]
    x = lote["emit"][rech, jj].astype(np.int64)
    ok = x >= 0
    rech, jj, x = rech[ok], jj[ok], x[ok]
    dentro = (lote["cand"][rech, jj] == x[:, None]).any(-1)
    cab = Rp.cabeza_de(c, Rp.argumentos([str(c.ruta)]))
    h = lote["h5"][rech, jj]
    puesto = np.zeros(len(rech), np.int64)
    t0 = time.time()
    for i in range(0, len(rech), 256):
        lg = cab.logits(h[i:i + 256])
        xi = torch.from_numpy(x[i:i + 256])
        v = lg.gather(1, xi[:, None])
        puesto[i:i + 256] = ((lg > v).sum(1) + 1).numpy()
        if i // 256 % 40 == 0:
            _fila(f"fuera16 {i + 256}/{len(rech)} rechazos ({time.time() - t0:.0f} s)")
    tr = m["tramo"][rech]
    res: dict = {"rechazos": int(len(rech)), "tramos": {}}
    for t, tn in enumerate(TRAMOS):
        d: dict = {}
        for p in [None, *range(c.posiciones)]:
            s = (tr == t) & ((jj == p) if p is not None else True)
            n = int(s.sum())
            if not n:
                continue
            fila = {"rechazos": n,
                    "fuera_de_los_16_registrados": float((~dentro[s]).mean())}
            for lo, hi in PUESTOS:
                en = (puesto[s] >= lo) & ((puesto[s] <= hi) if hi else True)
                fila[f"{lo}-{hi or 'mas'}"] = float(en.mean())
            d["todas" if p is None else str(p)] = fila
            _fila(f"fuera16 {tn} posicion {'todas' if p is None else p}: {n} "
                  f"rechazos; fuera de los 16 registrados "
                  f"{fila['fuera_de_los_16_registrados']:.3f}; puesto en la cabeza "
                  + ", ".join(f"{k} {fila[k]:.3f}" for k in fila
                              if k[0].isdigit()))
        res["tramos"][tn] = d
    res["coincide_registro_cabeza"] = float(((puesto <= 16) == dentro).mean())
    _fila(f"fuera16: dentro de los 16 segun la cabeza = segun lo registrado en "
          f"{res['coincide_registro_cabeza']:.4f} de los rechazos")
    return res


def _versiones_por_fila(c, m) -> tuple[np.ndarray, dict]:
    """Version de la capa con que corrio cada fila del grupo vivo (0: sin capa o
    alfa 0), desde las ordenes /vivo/ranura del controlador (``t`` de la orden:
    el de los datos de la ventana, aproximado) y la ranura registrada."""
    cargas: dict[int, list] = {}
    for f in sorted((c.ruta / "controlador").glob("*/controlador.jsonl")):
        for linea in f.read_text().splitlines():
            e = json.loads(linea)
            if e.get("tipo") == "ranura" and "error" not in (e.get("resultado") or {}):
                cu = e["cuerpo"]
                cargas.setdefault(int(cu["ranura"]), []).append(
                    (float(e["t"]), int(cu["version"]), cu["archivo"]))
    ver = np.zeros(len(m), np.int64)
    t = m["t_ns"].astype(np.float64) / 1e9
    for r, cs in cargas.items():
        cs.sort()
        ts = np.array([x[0] for x in cs])
        sel = (m["ranura"] == r) & (m["alfa"] > 0)
        k = np.searchsorted(ts, t[sel], side="right") - 1
        ver[np.flatnonzero(sel)] = np.where(k >= 0, np.array([x[1] for x in cs])[
            np.maximum(k, 0)], 0)
    return ver, cargas


def _fd(d) -> str:
    """Una diferencia apareada (``Rp.dif_pareada``) en una linea."""
    if not d.get("n"):
        return "sin pasos"
    return (f"{d['dif']:+.4f} [{d['ic95'][0]:+.4f}, {d['ic95'][1]:+.4f}] "
            f"({d['n']} filas, {d.get('grupos')} pedidos)")


def _version_elegida(fv, filas_v) -> bool:
    """La primera publicada (v2) y la ultima de cada tramo."""
    del_tramo = [x["version"] for x in filas_v if x["tramo"] == fv["tramo"]]
    return fv["version"] in (min(del_tramo), max(del_tramo))


def _condicion_vivo_previa(m, tau, mp, filas_c):
    """Para filas de control: tau y min_p de la ultima fila viva del mismo tramo
    antes (la condicion del servidor en ese momento)."""
    tf = tau.copy()
    mf = mp.copy()
    t = m["t_ns"]
    for tr in range(NT):
        vv = np.flatnonzero((m["tramo"] == tr) & (m["grupo"] == 0))
        if not len(vv):
            continue
        vv = vv[np.argsort(t[vv], kind="stable")]
        fc = filas_c[m["tramo"][filas_c] == tr]
        k = np.searchsorted(t[vv], t[fc], side="right") - 1
        src = vv[np.maximum(k, 0)]
        tf[fc] = tau[src]
        mf[fc] = mp[src]
    return tf, mf


def analisis(a) -> dict:
    """Sesion en vivo: de donde sale vivo - control por tramo. Sin cabeza: por
    pedido (y agente) y por grupo, por posicion y en el tiempo (con la tau, el
    min_p y la version vigentes). Con la cabeza (juez del texto, conjunto
    emulado, q reconstruida desde pares): en las filas de CONTROL (corrieron
    neutras) cuanto predice la condicion del grupo vivo en ese momento (tau y
    min_p) sin capa y con la capa vigente; y cada version guardada contra sin capa
    en esas filas, con la norma publicada y con la entrenada (B / recorte)."""
    from vivo import cabeza as C
    from vivo import texto as Tx

    c = _corrida(a)
    lote = c.lote()
    m = lote.meta
    P = c.posiciones
    ped = m["pedido"].astype(np.int64)
    agente = {}
    pj = c.ruta / "pedidos.jsonl"
    if pj.is_file():
        for linea in pj.read_text().splitlines():
            d = json.loads(linea)
            if d.get("indice", -1) >= 0:
                agente[int(d["indice"])] = (d.get("agente") or "-", d.get("grupo"),
                                            d.get("tokens_prompt"))
    ver, cargas = _versiones_por_fila(c, m)
    tau = m["tau"].astype(np.float32)
    mp = lote.minp_m()
    ok = m["n_prop"] > 0
    acc = m["n_acept"].astype(np.float64)
    res: dict = {"tramos": {}}
    t_s = m["t_ns"].astype(np.float64) / 1e9
    t0 = t_s.min()
    for t, tn in enumerate(TRAMOS):
        s = ok & (m["tramo"] == t)
        v, k = s & (m["grupo"] == 0), s & (m["grupo"] == 1)
        d: dict = {"crudo": dif_independiente(acc[v], ped[v], acc[k], ped[k])}
        d["pedidos"] = {"vivo": int(len(np.unique(ped[v]))),
                        "control": int(len(np.unique(ped[k])))}
        pos = {}
        for j in range(P):
            llega = m["n_prop"] > j
            pos[j] = [float((acc[g & llega] > j).mean()) if (g & llega).any()
                      else None for g in (v, k)]
        d["por_posicion"] = pos
        # por pedido
        filas = []
        for p_ in np.unique(ped[s]):
            f = s & (ped == p_)
            ag = agente.get(int(p_), ("?", None, None))
            filas.append({"pedido": int(p_), "grupo": int(m["grupo"][f][0]),
                          "agente": ag[0], "tokens_prompt": ag[2],
                          "pasos": int(f.sum()), "aceptados": float(acc[f].mean()),
                          "tau0": float(np.median(tau[f, 0])),
                          "minp0": float(np.median(mp[f, 0]))})
        filas.sort(key=lambda x: -x["pasos"])
        d["por_pedido"] = filas
        for x in filas[:12]:
            _fila(f"analisis {tn} pedido {x['pedido']} "
                  f"{'control' if x['grupo'] else 'vivo'} agente {x['agente']}: "
                  f"{x['pasos']} pasos, aceptados {x['aceptados']:.3f}, tau0 "
                  f"{x['tau0']:.2f} min_p x{x['minp0']:g}")
        # por agente
        ags = {}
        for x in filas:
            g = ags.setdefault(x["agente"], {"vivo": [0, 0.0], "control": [0, 0.0]})
            lado = g["control" if x["grupo"] else "vivo"]
            lado[0] += x["pasos"]
            lado[1] += x["pasos"] * x["aceptados"]
        d["por_agente"] = {ag: {lado: (n, (sm / n if n else None))
                                for lado, (n, sm) in g.items()}
                           for ag, g in ags.items()}
        for ag, g in d["por_agente"].items():
            _fila(f"analisis {tn} agente {ag}: vivo {g['vivo'][0]} pasos "
                  f"{g['vivo'][1] or float('nan'):.3f}; control {g['control'][0]} "
                  f"pasos {g['control'][1] or float('nan'):.3f}")
        # en el tiempo (bloques de 5 min)
        curva = []
        for b in range(int((t_s.max() - t0) // 300) + 1):
            en = (t_s >= t0 + 300 * b) & (t_s < t0 + 300 * (b + 1))
            vb, kb = v & en, k & en
            if not (vb.any() or kb.any()):
                continue
            curva.append({
                "min": 5 * b, "vivo": float(acc[vb].mean()) if vb.any() else None,
                "control": float(acc[kb].mean()) if kb.any() else None,
                "pasos": [int(vb.sum()), int(kb.sum())],
                "pedidos": [int(len(np.unique(ped[vb]))), int(len(np.unique(ped[kb])))],
                "tau0_vivo": float(np.median(tau[vb, 0])) if vb.any() else None,
                "minp0_vivo": float(np.median(mp[vb, 0])) if vb.any() else None,
                "version": int(np.median(ver[vb])) if vb.any() else None})
        d["curva"] = curva
        for x in curva:
            _fila(f"analisis {tn} min {x['min']:3d}: vivo "
                  f"{x['vivo'] if x['vivo'] is None else round(x['vivo'], 3)} "
                  f"control {x['control'] if x['control'] is None else round(x['control'], 3)}"  # noqa: E501
                  f" pasos {x['pasos']} pedidos {x['pedidos']} tau0 {x['tau0_vivo']}"
                  f" min_p x{x['minp0_vivo']} version {x['version']}")
        cr = d["crudo"]
        _fila(f"analisis {tn}: crudo vivo - control {cr['dif']:+.4f} IC95 "
              f"{cr['ic95']} ({d['pedidos']['vivo']} pedidos vivos, "
              f"{d['pedidos']['control']} de control); por posicion "
              + ", ".join(f"{j}: {x[0] or 0:.3f}/{x[1] or 0:.3f}"
                          for j, x in pos.items()))
        res["tramos"][tn] = d
    if a.sin_juez:
        return res
    # --- juez en las filas de control --------------------------------------------
    cab = Rp.cabeza_de(c, Rp.argumentos([str(c.ruta)]))
    ctx = Rp.Contexto(lote, a.tau_orden, cab, "completo", delta=False)
    ctx.conjunto = "emulado"
    xt = Tx.texto(ctx)
    dn = np.arange(P)[None] < m["n_prop"].astype(np.int64)[:, None]
    real_ctrl = np.flatnonzero(ok & (m["grupo"] == 1) & (ped >= 0)
                               & (ctx.anclas >= 0))
    rng = np.random.default_rng(a.semilla)
    if a.muestra and len(real_ctrl) > a.muestra:
        real_ctrl = np.sort(rng.choice(real_ctrl, a.muestra, replace=False))
    sel = np.zeros(len(m), bool)
    sel[real_ctrl] = True
    tf, mf = _condicion_vivo_previa(m, tau, mp, real_ctrl)

    def suma(e):
        r = Tx.evaluar(ctx, e, sel, xt)["block"]
        return np.where(dn, r, 0.0).sum(1)

    e_reg = Estado(P)
    e_reg.tau_registrada = e_reg.minp_registrada = True
    base = suma(e_reg)
    e_c = Estado(P)
    e_c.tau_filas, e_c.minp_filas = tf, mf
    cond = suma(e_c)
    # con la capa vigente del grupo vivo en ese momento (por version)
    ver_c = np.zeros(len(m), np.int64)
    capa_arch = {}
    for t in range(NT):
        cs = sorted(cargas.get(1 + t, []) + cargas.get(4 + t, []))
        if not cs:
            continue
        ts = np.array([x[0] for x in cs])
        fc = real_ctrl[m["tramo"][real_ctrl] == t]
        k = np.searchsorted(ts, t_s[fc], side="right") - 1
        ver_c[fc] = np.where(k >= 0, np.array([x[1] for x in cs])[np.maximum(k, 0)],
                             0)
        for _, vv, arch in cs:
            capa_arch[(t, vv)] = arch
    con_capa = cond.copy()
    for (t, vv), arch in sorted(capa_arch.items()):
        fs = (m["tramo"] == t) & (ver_c == vv) & sel
        if vv <= 1 or not fs.any():
            continue
        e = Estado(P)
        e.tau_filas, e.minp_filas = tf, mf
        e.pesos[1 + t] = leer_capa(arch)
        e.ranura_tramo[t], e.alfa_tramo[t] = 1 + t, 1.0
        sel_b = sel.copy()
        sel[:] = fs
        con_capa[fs] = suma(e)[fs]
        sel[:] = sel_b
    juez: dict = {}
    for t, tn in enumerate(TRAMOS):
        fs = sel & (m["tramo"] == t)
        if not fs.any():
            continue
        dc = Rp.dif_pareada(cond[fs], base[fs], ped[fs])
        dk = Rp.dif_pareada(con_capa[fs], base[fs], ped[fs])
        dl = Rp.dif_pareada(con_capa[fs], cond[fs], ped[fs])
        chk = Rp.dif_pareada(base[fs], acc[fs], ped[fs])
        juez[tn] = {"condicion": dc, "condicion_y_capa": dk, "solo_capa": dl,
                    "juez_menos_real_en_control": chk,
                    "filas": int(fs.sum())}
        _fila(f"analisis juez {tn} en {int(fs.sum())} filas de control: condicion "
              f"del vivo (tau y min_p) {_fd(dc)}; mas la capa vigente {_fd(dk)}; "
              f"solo la capa {_fd(dl)}; control juez - real {_fd(chk)}; vivo - "
              f"control real {res['tramos'][tn]['crudo']['dif']:+.4f}")
    res["juez_control"] = juez
    # --- cada version guardada, publicada y sin recorte --------------------------
    vers = {}
    vj = sorted((c.ruta / "controlador").glob("*/versiones.jsonl"))
    filas_v = []
    for f in vj:
        filas_v += [json.loads(x) for x in f.read_text().splitlines()]
    for fv in filas_v:
        t = TRAMOS.index(fv["tramo"])
        if not _version_elegida(fv, filas_v):
            continue
        fs = sel & (m["tramo"] == t)
        if not fs.any():
            continue
        A, B_ = leer_capa(fv["archivo"])
        n = fv["norma"]
        out = {}
        for nom, esc in (("publicada", 1.0),
                         ("entrenada", n["entrenada"] / max(n["publicada"], 1e-9))):
            e = Estado(P)
            e.tau_registrada = e.minp_registrada = True
            e.pesos[1 + t] = (A, B_ * esc)
            e.ranura_tramo[t], e.alfa_tramo[t] = 1 + t, 1.0
            sel_b = sel.copy()
            sel[:] = fs
            r = suma(e)
            sel[:] = sel_b
            out[nom] = Rp.dif_pareada(r[fs], base[fs], ped[fs])
        h = lote["h5"][np.flatnonzero(fs)[:300]]
        xs = xt[0][np.flatnonzero(fs)[:300]]
        okx = xs >= 0
        dentro = []
        for esc in (0.0, 1.0, n["entrenada"] / max(n["publicada"], 1e-9)):
            h2 = C.aplicar_capa(h, A, B_ * esc, 1.0)
            R_ = h2.shape[0]
            ids, _ = cab.top16(h2.reshape(R_ * P, -1))
            dentro.append((ids.reshape(R_, P, -1) == xs[..., None]).any(-1) & okx)
        nx = max(int(okx.sum()), 1)
        out["x_en_16"] = {"sin_capa": float(dentro[0].sum() / nx),
                          "publicada": float(dentro[1].sum() / nx),
                          "entrenada": float(dentro[2].sum() / nx)}
        vers[f"{fv['tramo']}/v{fv['version']}"] = out
        _fila(f"analisis version {fv['tramo']} v{fv['version']} (norma "
              f"{n['publicada']:.3f}, entrenada {n['entrenada']:.2f}) en control: "
              f"publicada {_fd(out['publicada'])}; sin recorte "
              f"{_fd(out['entrenada'])}; x* en los 16 sin capa "
              f"{out['x_en_16']['sin_capa']:.3f}, publicada "
              f"{out['x_en_16']['publicada']:.3f}, sin recorte "
              f"{out['x_en_16']['entrenada']:.3f}")
    res["versiones"] = vers
    return res


def _continuacion(vent: list[int], o: int) -> int:
    """La palabra que siguio a la aparicion previa MAS RECIENTE de las ultimas
    ``o`` (1 o 2) palabras de ``vent`` dentro de ``vent``; -1 si no aparecen."""
    n = len(vent)
    if n <= o:
        return -1
    ult = vent[-1]
    rev = vent[-2::-1]
    k = 0
    while True:
        try:
            k = rev.index(ult, k)
        except ValueError:
            return -1
        i = n - 2 - k
        if o == 1 or (i >= 1 and vent[i - 1] == vent[-2]):
            return vent[i + 1]
        k += 1


def _ngrama(vent: list[int]) -> int:
    """Contexto de 2 palabras; si no aparecen, de 1."""
    p = _continuacion(vent, 2)
    return p if p >= 0 else _continuacion(vent, 1)


MEM_VENTANAS = (20, 128, 512, 2000)
NG_VENTANAS = (128, 512)


def memoria(a) -> dict:
    """Memoria corta de lo emitido (sin entrenar), por tramo y posicion. En cada
    posicion j que el objetivo verifico (j <= n_acept: las aceptadas y la del
    rechazo), el contexto es lo emitido del pedido en los pasos anteriores mas la
    cadena registrada del borrador en este paso (``borr[:j]``, lo que el borrador
    sorteo antes; en j <= n_acept coincide con lo aceptado). La captura solo tiene
    lo GENERADO: no la entrada (prompt, resultados de herramientas).

    (a) en los rechazos (j = n_acept < n_prop, palabra correcta = ``emit[j]``): si
    esa palabra aparecio en los ultimos 20/128/512/2000 tokens del contexto,
    separando la correcta fuera de los 16, dentro, y dentro con q < 0,05 (q desde
    ``punt`` / (T tau), sin filtros: aproximada).
    (b) predictor de n-gramas (ventana 128 y 512; contexto de 1 y de 2 palabras;
    la continuacion mas reciente): en rechazos, acierta la correcta; en aceptadas,
    propone otra distinta de la emitida (estorbo); y cuantas veces no propone."""
    c = _corrida(a)
    lote = c.lote(("meta", "cand", "emit", "punt", "borr"))
    m = lote.meta
    orden = np.lexsort((m["paso"], m["pedido"]))
    tau = m["tau"].astype(np.float64)
    temp = np.where(m["temp"] > 0, m["temp"], 1.0).astype(np.float64)
    acum: dict = {}

    def sumar(clave, x):
        acum.setdefault(clave, [0, 0.0])
        acum[clave][0] += 1
        acum[clave][1] += float(x)

    t0 = time.time()
    ped = m["pedido"]
    for p_ in np.unique(ped):
        if p_ < 0:
            continue
        filas = orden[ped[orden] == p_]
        hist: list[int] = []
        for f in filas:
            na, npr, ne = int(m["n_acept"][f]), int(m["n_prop"][f]), int(m["n_emit"][f])
            em = lote["emit"][f]
            bo = lote["borr"][f]
            tn = TRAMOS[int(m["tramo"][f])]
            if npr > 0 and ne > 0 and hist:
                for j in range(min(na + 1, npr)):
                    x = int(em[j])
                    if x < 0:
                        break
                    ctxt = hist[-2000:] + [int(y) for y in bo[:j]]
                    rech = j == na
                    cand = lote["cand"][f, j]
                    dentro = bool((cand == x).any())
                    tipo = "rechazo" if rech else "aceptada"
                    clase = None
                    if rech:
                        sc = lote["punt"][f, j].astype(np.float64) / (
                            temp[f] * tau[f, j])
                        sc = np.where(np.isfinite(sc), sc, -np.inf)
                        q = np.exp(sc - sc.max())
                        q = q / q.sum()
                        qx = float(q[cand == x].sum()) if dentro else 0.0
                        clase = ("fuera" if not dentro else
                                 "dentro_q_baja" if qx < 0.05 else "dentro")
                        for w in MEM_VENTANAS:
                            for pos in ("todas", f"p{j}"):
                                sumar((tn, "a", clase, f"ultimos_{w}", pos),
                                      x in ctxt[-w:])
                    for w in NG_VENTANAS:
                        vent = ctxt[-w:]
                        for o in (1, 2):
                            pred = _continuacion(vent, o)
                            for pos in ("todas", f"p{j}"):
                                base = (tn, "b", f"w{w}", f"ctx{o}", tipo)
                                sumar((*base, "no_propone", pos), pred < 0)
                                if rech:
                                    sumar((*base, "acierta_sobre_todos", pos),
                                          pred == x)
                                else:
                                    sumar((*base, "estorbo_sobre_todos", pos),
                                          pred >= 0 and pred != x)
                                if pred < 0:
                                    continue
                                if rech:
                                    sumar((*base, "acierta", pos), pred == x)
                                    sumar((*base, f"acierta_{clase}", pos),
                                          pred == x)
                                else:
                                    sumar((*base, "estorbo", pos), pred != x)
            hist = (hist + [int(y) for y in em[:ne] if y >= 0])[-4000:]
    _fila(f"memoria: {len(m)} filas en {time.time() - t0:.0f} s")
    res = {"/".join(k): {"n": n, "frac": s / n if n else None}
           for k, (n, s) in sorted(acum.items())}
    for k, d in res.items():
        if k.endswith("/todas"):
            _fila(f"memoria {k[:-6]}: {d['frac']:.4f} de {d['n']}")
    res["aviso"] = ("la captura no tiene el contexto de entrada (prompt, "
                    "resultados de herramientas): solo lo generado por el modelo")
    if a.empujes:
        res["empuje"] = _empuje(a, c)
    return res



def _empuje(a, c) -> dict:
    """Empujon sin entrenar, medido con el juez del texto (conjunto fijo: solo
    puede subir una palabra que ya esta entre los 16; las de afuera no entran): en
    cada posicion, la palabra que predice el n-grama (``_ngrama`` sobre lo
    emitido del pedido mas el texto verdadero hasta ahi, ventana de 128) recibe
    ``+b`` en log q y se renormaliza (``texto.evaluar`` con ``ajuste``). Contra
    sin empujon, apareado por fila, por tramo y por posicion."""
    from vivo import texto as Tx

    lote = c.lote(Rp.SIN_H5)
    m = lote.meta
    P = c.posiciones
    ctx = Rp.Contexto(lote, a.tau_orden)
    xt = Tx.texto(ctx)
    x = xt[0]
    ped = m["pedido"].astype(np.int64)
    sel = (m["n_prop"] > 0) & (ped >= 0) & (ctx.anclas >= 0)
    idx = np.flatnonzero(sel)
    if a.muestra and len(idx) > a.muestra:
        idx = np.sort(np.random.default_rng(a.semilla).choice(idx, a.muestra,
                                                              replace=False))
    elegida = np.zeros(len(m), bool)
    elegida[idx] = True
    pred = np.full((len(m), P), -1, np.int64)
    orden = np.lexsort((m["paso"], m["pedido"]))
    t0 = time.time()
    for p_ in np.unique(ped[idx]):
        filas = orden[ped[orden] == p_]
        hist: list[int] = []
        for f in filas:
            if elegida[f]:
                base = hist[-128:]
                for j in range(P):
                    if j and x[f, j - 1] < 0:
                        break
                    pred[f, j] = _ngrama(base + [int(y) for y in x[f, :j]])
            ne = int(m["n_emit"][f])
            hist = (hist + [int(y) for y in lote["emit"][f, :ne] if y >= 0])[-512:]
    _fila(f"empuje: n-gramas de {len(idx)} filas en {time.time() - t0:.0f} s")
    cand = lote["cand"].astype(np.int64)
    dn = np.arange(P)[None] < m["n_prop"].astype(np.int64)[:, None]
    r0 = Tx.evaluar(ctx, None, elegida, xt)["block"]
    s0 = np.where(dn, r0, 0.0).sum(1)
    out: dict = {"filas": int(len(idx)),
                 "propone": float((pred[idx] >= 0).mean()),
                 "pred_en_los_16": float(((cand[idx] == pred[idx][..., None]).any(-1)
                                          & (pred[idx] >= 0)).mean())}
    for b in a.empujes:
        def ajuste(lq, filas, b=b):
            hit = (cand[filas] == pred[filas][..., None]) & np.isfinite(lq)
            z = lq + b * hit
            mx = np.max(np.where(np.isfinite(z), z, -np.inf), -1, keepdims=True)
            mx = np.where(np.isfinite(mx), mx, 0.0)
            lse = mx + np.log(np.exp(np.where(np.isfinite(z), z - mx, -np.inf)
                                     ).sum(-1, keepdims=True))
            return z - lse

        r1 = Tx.evaluar(ctx, None, elegida, xt, ajuste=ajuste)["block"]
        s1 = np.where(dn, r1, 0.0).sum(1)
        d_b: dict = {}
        for t, tn in enumerate(TRAMOS):
            fs = elegida & (m["tramo"] == t)
            if not fs.any():
                continue
            d = Rp.dif_pareada(s1[fs], s0[fs], ped[fs])
            pos = [float(np.nanmean(r1[fs, j] - r0[fs, j])) for j in range(P)]
            d_b[tn] = {"total": d, "por_posicion": pos}
            _fila(f"empuje +{b:g} {tn}: aceptados por paso {_fd(d)}; por posicion "
                  + ", ".join(f"{v:+.4f}" for v in pos))
        out[f"{b:g}"] = d_b
    return out


VENTANA_N = (128, 256, 512, 2000)
VENTANA_FORMAS = ("plano", "decae", "conteo")


def _pesos_ventana(forma: str, d: np.ndarray, cnt: np.ndarray, N: int) -> np.ndarray:
    """Peso de cada palabra de la ventana (antes de multiplicar por beta): plano 1;
    decae exp(-d / N) con d = distancia en tokens a su aparicion mas reciente (0 =
    la ultima emitida); conteo min(apariciones en la ventana, 3) / 3. Fuera de la
    ventana (d >= N) o relleno: 0."""
    dentro = (d >= 0) & (d < N)
    if forma == "plano":
        w = np.ones(d.shape, np.float32)
    elif forma == "decae":
        w = np.exp(-np.maximum(d, 0) / N).astype(np.float32)
    else:
        w = (np.minimum(cnt, 3) / 3.0).astype(np.float32)
    return np.where(dentro, w, 0.0).astype(np.float32)


def _lista_sale(t: list[int], N: int, politica: str = "recencia", vida: float = 0.0,
                corr: list[bool] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Lista de hasta N ids unicos recorrida sobre ``t``; con la lista llena, una
    palabra nueva entra en lugar de:

    * ``recencia``: la menos reciente (ultima aparicion);
    * ``conteo``: la de menos apariciones desde que entro (empate: la menos
      reciente). Es lo mismo que «por acierto previo»: cada aparicion de una
      palabra que ya estaba es una vez que el empujon le habria tocado;
    * ``proteg``: protegida por repeticion: primero las vistas una sola vez desde
      que entraron, la menos reciente; si no queda ninguna, la menos reciente;
    * ``correccion``: primero las que nunca aparecieron como correccion (``corr``:
      el objetivo puso esa palabra donde el borrador propuso otra) desde que
      entraron, la menos reciente; despues la menos reciente;
    * ``puntaje``: la de menor puntaje decaido con vida media ``vida`` (empate: la
      menos reciente; ``_puntaje_servidor``).

    Devuelve, por posicion q: el indice en que la palabra de q sale de la lista
    antes de volver a aparecer (len(t) si no), y si desde que entro aparecio
    alguna vez como correccion (hasta q incluido)."""
    import heapq

    n = len(t)
    corr = corr if corr is not None else [False] * n
    marca_q = [False] * n
    if politica == "puntaje":
        sale_p = _puntaje_servidor(t, N, vida)[1]
        ultp: dict[int, int] = {}
        for b, w in enumerate(t):
            q = ultp.get(w)
            sigue = q is not None and sale_p[q] > b
            marca_q[b] = bool(corr[b]) or (sigue and marca_q[q])
            ultp[w] = b
        return sale_p, np.asarray(marca_q, bool)
    sale = [n] * n
    ult: dict[int, int] = {}
    cnt: dict[int, int] = {}
    mc: dict[int, bool] = {}
    cola: list = []
    for b, w in enumerate(t):
        if w in ult:
            cnt[w] += 1
            mc[w] = mc[w] or bool(corr[b])
        else:
            while len(ult) >= N:
                _, q2, w2 = heapq.heappop(cola)
                if ult.get(w2) == q2:
                    del ult[w2], cnt[w2], mc[w2]
                    sale[q2] = b
            cnt[w] = 1
            mc[w] = bool(corr[b])
        ult[w] = b
        marca_q[b] = mc[w]
        if politica == "recencia":
            clave = b
        elif politica == "conteo":
            clave = cnt[w] * (n + 1) + b
        elif politica == "proteg":
            clave = min(cnt[w], 2) * (n + 1) + b
        elif politica == "correccion":
            clave = int(mc[w]) * (n + 1) + b
        else:
            raise SystemExit(f"desalojo {politica}?")
        heapq.heappush(cola, (clave, b, w))
    return np.asarray(sale, np.int64), np.asarray(marca_q, bool)


def _puntaje_servidor(t: list[int], N: int, vida: int):
    """La ventana del servidor recorrida sobre el texto ``t``: hasta N ids unicos
    con puntaje; al aparecer una palabra que esta, puntaje <- puntaje * 2^(-d /
    vida) + 1 (d = tokens desde su aparicion anterior); si no esta, entra con 1 y,
    si la ventana estaba llena, sale la de MENOR PUNTAJE DECAIDO al momento (a
    igual puntaje, la menos reciente). El decaido de i en t es s_i 2^(-(t - q_i) /
    vida), que ordena igual que log2 s_i + q_i / vida: una cola con prioridad fija.
    Devuelve, por posicion q: el puntaje recien actualizado y la posicion en que
    esa palabra sale de la ventana antes de volver a aparecer (len(t) si no)."""
    import heapq
    import math

    n = len(t)
    s = [1.0] * n
    sale = [n] * n
    ult: dict[int, int] = {}          # palabra -> ultima posicion, si esta
    cola: list = []
    for b, w in enumerate(t):
        q = ult.get(w)
        if q is not None:
            s[b] = s[q] * 0.5 ** ((b - q) / vida) + 1.0
        else:
            while len(ult) >= N:
                _, q2, w2 = heapq.heappop(cola)
                if ult.get(w2) == q2:
                    del ult[w2]
                    sale[q2] = b
        ult[w] = b
        heapq.heappush(cola, (math.log2(s[b]) + b / vida, b, w))
    return np.asarray(s, np.float64), np.asarray(sale, np.int64)


def servido(a) -> dict:
    """Juez del texto sobre una captura CON el empujon de la memoria (``mem_beta``:
    el w que llevo cada candidato, ya incluido en ``unario``). Aceptados por paso
    esperados, por tramo: ``registrada`` (q de lo servido, desde ``pares``);
    ``fijo_con`` (los 16 servidos con su unario y el selector recalculado);
    ``fijo_sin`` (los mismos 16 con unario - mem_beta); ``emulado_sin`` (top-16 de
    la cabeza emulada sin empujon). Mas la media real de n_acept."""
    import torch

    from vivo import texto as Tx
    from vivo.cabeza import K

    c = _corrida(a)
    lote = c.lote()
    if "mem_beta" not in lote.datos:
        raise SystemExit("la captura no trae mem_beta")
    m = lote.meta
    P = c.posiciones
    ped = m["pedido"].astype(np.int64)
    cab = Rp.cabeza_de(c, Rp.argumentos([str(c.ruta)]))
    ctx = Rp.Contexto(lote, a.tau_orden, cab, "completo", delta=False)
    xt = Tx.texto(ctx)
    ok = (m["n_prop"] > 0) & (ped >= 0) & (ctx.anclas >= 0)
    dn = np.arange(P)[None] < m["n_prop"].astype(np.int64)[:, None]
    cand = lote["cand"].astype(np.int64)
    un = lote["unario"].astype(np.float32)
    mb = np.nan_to_num(lote["mem_beta"].astype(np.float32))
    filas = np.flatnonzero(ok)
    t0 = time.time()
    top_i = np.zeros((len(m), P, K), np.int64)
    top_v = np.zeros((len(m), P, K), np.float32)
    for i in range(0, len(filas), 32):
        ff = filas[i:i + 32]
        h = lote["h5"][ff]
        lg = cab.logits(h.reshape(-1, h.shape[-1])).reshape(len(ff), P, -1)
        v, k_ = torch.topk(lg, K, dim=-1)
        top_i[ff], top_v[ff] = k_.numpy(), v.numpy()
    _fila(f"servido: cabeza emulada en {len(filas)} filas ({time.time() - t0:.0f} s); "
          f"mem_beta > 0 en {(mb > 0).mean():.3f} de los candidatos; los 16 "
          f"emulados sin empujon iguales a los servidos en "
          f"{np.mean(np.sort(top_i[filas], -1) == np.sort(cand[filas], -1)):.3f}")
    variantes = {
        "registrada": None,
        "fijo_con": lambda f, base: (cand[f], un[f]),
        "fijo_sin": lambda f, base: (cand[f], un[f] - mb[f]),
        "emulado_sin": lambda f, base: (top_i[f], top_v[f]),
    }
    sel = np.zeros(len(m), bool)
    sel[filas] = True
    s: dict = {}
    for nom, fn in variantes.items():
        ctx.candidatos_fn = fn
        r = Tx.evaluar(ctx, None, sel, xt)["block"]
        s[nom] = np.where(dn, r, 0.0).sum(1)
    ctx.candidatos_fn = None
    res: dict = {}
    for t, tn in enumerate([*TRAMOS, "todos"]):
        fs = sel & ((m["tramo"] == t) if tn != "todos" else True)
        if not fs.any():
            continue
        real = float(m["n_acept"][fs].mean())
        x = {"filas": int(fs.sum()), "n_acept_real": real}
        for nom in variantes:
            x[nom] = float(np.nanmean(s[nom][fs]))
        x["fijo_con_menos_sin"] = Rp.dif_pareada(s["fijo_con"][fs], s["fijo_sin"][fs],
                                                 ped[fs])
        x["registrada_menos_emulado_sin"] = Rp.dif_pareada(
            s["registrada"][fs], s["emulado_sin"][fs], ped[fs])
        res[tn] = x
        _fila(f"servido {tn}: {x['filas']} pasos; n_acept real {real:.3f}; juez: "
              f"registrada {x['registrada']:.3f}, fijo con {x['fijo_con']:.3f}, fijo "
              f"sin {x['fijo_sin']:.3f}, emulado sin {x['emulado_sin']:.3f}; con - sin "
              f"(fijo) {_fd(x['fijo_con_menos_sin'])}; registrada - emulado sin "
              f"{_fd(x['registrada_menos_emulado_sin'])}")
    # por pedido, con lo que dice pedidos.jsonl
    info: dict = {}
    pj = pathlib.Path(c.ruta) / "pedidos.jsonl"
    if pj.exists():
        for linea in pj.read_text().splitlines():
            if linea.strip():
                d_ = json.loads(linea)
                info[int(d_.get("indice", -1))] = d_
    largos = []
    res["por_pedido"] = {}
    for p_ in np.unique(ped[sel]):
        fs = sel & (ped == p_)
        d_ = info.get(int(p_), {})
        x = {"pasos": int(fs.sum()), "tokens": int(m["n_emit"][fs].sum()),
             "n_acept_real": float(m["n_acept"][fs].mean()),
             **{nom: float(np.nanmean(s[nom][fs])) for nom in variantes},
             "hash": d_.get("hash"), "tokens_prompt": d_.get("tokens_prompt"),
             "tokens_salida": d_.get("tokens_salida"), "motivo": d_.get("motivo"),
             "tramos": {tn: int((fs & (m["tramo"] == t)).sum())
                        for t, tn in enumerate(TRAMOS)}}
        res["por_pedido"][int(p_)] = x
        if (d_.get("tokens_salida") or 0) >= 2900:
            largos.append(int(p_))
        _fila(f"servido pedido {int(p_)} ({x['hash']}, prompt {x['tokens_prompt']}, "
              f"salida {x['tokens_salida']}, {x['motivo']}): {x['pasos']} pasos, "
              f"{x['tokens']} tokens; n_acept real {x['n_acept_real']:.3f}; juez "
              f"registrada {x['registrada']:.3f}, emulado sin {x['emulado_sin']:.3f}, "
              f"dif {x['registrada'] - x['emulado_sin']:+.3f}")
    if largos:
        fs = sel & np.isin(ped, largos)
        x = {"pedidos": largos, "pasos": int(fs.sum()),
             "n_acept_real": float(m["n_acept"][fs].mean()),
             **{nom: float(np.nanmean(s[nom][fs])) for nom in variantes},
             "dif": Rp.dif_pareada(s["registrada"][fs], s["emulado_sin"][fs],
                                   ped[fs])}
        res["largos"] = x
        _fila(f"servido pedidos de 3000 de salida {largos}: {x['pasos']} pasos; "
              f"n_acept real {x['n_acept_real']:.3f}; juez registrada "
              f"{x['registrada']:.3f}, emulado sin {x['emulado_sin']:.3f}; "
              f"{_fd(x['dif'])}")
    return res


def tabla(a) -> dict:
    """Tabla corta de un ``resumen.json`` de ``ventana`` (``a.corrida`` es el
    archivo): por variante y tramo/grupo, la ganancia contra beta 0 y la diferencia
    apareada contra su referencia, con IC; ``*`` si el IC no toca el cero."""
    r = json.loads(pathlib.Path(a.corrida).read_text())

    def f(d):
        if not d or not d.get("n"):
            return "-"
        lo, hi = d["ic95"]
        return (f"{d['dif']:+.4f} [{lo:+.4f},{hi:+.4f}]"
                + ("*" if lo > 0 or hi < 0 else ""))

    for clave, v in r.get("variantes", {}).items():
        for tg, x in v.items():
            if tg.endswith("/control"):
                continue
            cr = x.get("contra_ref") or {}
            _fila(f"T {clave} {tg}: vs b0 {f(x.get('ganancia'))}"
                  + (f"; vs {cr.get('ref')} {f(cr.get('ganancia'))}" if cr else ""))
    return {}


def _atribuir(clave, dr, em, dn, tramo, rango, tok) -> dict:
    """Reparto de la ganancia del juez entre palabras: la diferencia por posicion
    (empujado menos beta 0) se carga a la palabra correcta de esa posicion (la
    emitida). Por tramo: la parte de las 50 / 500 / 2000 mas frecuentes de la
    captura y del resto, y las 30 palabras que mas suman."""
    P = dr.shape[1]
    out: dict = {}
    for t, tn in enumerate(TRAMOS):
        fs = tramo == t
        if not fs.any():
            continue
        e = em[fs][:, :P]
        v = np.nan_to_num(dr[fs]) * (dn[fs] & (e >= 0))
        ids = np.maximum(e, 0).ravel()
        por = np.bincount(ids, v.ravel(), minlength=len(rango))
        tot = float(por.sum())
        n_f = int(fs.sum())
        partes = {}
        for k_ in (50, 500, 2000):
            partes[f"top{k_}"] = float(por[rango[:len(por)] < k_].sum())
        partes["resto"] = tot - partes["top2000"]
        mejores = np.argsort(-por)[:30]
        lista = [{"id": int(i), "texto": tok.decode([int(i)]) if tok else "",
                  "puesto": int(rango[i]), "suma_por_paso": float(por[i] / n_f)}
                 for i in mejores]
        out[tn] = {"total_por_paso": tot / n_f, "partes_por_paso":
                   {k_: x / n_f for k_, x in partes.items()}, "30_mejores": lista}
        _fila(f"atribucion {clave} {tn}: total {tot / n_f:+.4f} por paso; top50 "
              f"{partes['top50'] / n_f:+.4f}, top500 {partes['top500'] / n_f:+.4f}, "
              f"top2000 {partes['top2000'] / n_f:+.4f}, resto "
              f"{partes['resto'] / n_f:+.4f}")
        _fila(f"atribucion {clave} {tn} 30 mejores: " + " | ".join(
            f"{x['texto']!r} #{x['puesto']} {x['suma_por_paso']:+.4f}"
            for x in lista))
    return out


def ventana(a) -> dict:
    """Empujon a la ventana de lo emitido, en la cabeza del borrador y ANTES de
    elegir los 16: a los logits del ``lm_head`` int8 servido (``Cabeza.logits``,
    bf16; sin T, penalizaciones, filtros ni tau, que van despues en el recorrido) se
    suma ``beta * peso`` a cada palabra que aparecio en los ultimos N tokens
    emitidos del pedido (lo emitido hasta el paso anterior: aceptados y el extra;
    no lo que el borrador sortea en este paso, que el servidor no tiene cuando la
    cabeza calcula las P posiciones juntas); el top-16 se recalcula sobre eso (una
    palabra de afuera puede entrar: el nuevo top-16 esta contenido en el top-16 de
    antes mas las palabras de la ventana, porque el empujon no baja a nadie) y el
    unario que va al selector es el logit empujado. Se juzga con el juez del texto
    (q reconstruida desde pares, delta contra la misma emulacion con beta 0),
    apareado por fila contra beta 0, en una muestra de filas (la mitad de control
    si hay) y aparte en las de control. Ademas, en los rechazos registrados, la
    fraccion donde la correcta entra o sale de los 16, y en las posiciones
    aceptadas la fraccion donde la correcta sale."""
    import torch

    from vivo import texto as Tx
    from vivo.cabeza import K

    c = _corrida(a)
    lote = c.lote()
    rutas = [(pathlib.Path(c.ruta), 0)]
    if a.otra_captura:
        # otra captura: sus pedidos van corridos en OFF para no mezclarse
        OFF = 1_000_000
        c2 = leer.Corrida(a.otra_captura)
        if c2.posiciones != c.posiciones:
            raise SystemExit("--extra con otro P")
        l2 = c2.lote()
        m2 = l2.datos["meta"].copy()
        m2["pedido"] = np.where(m2["pedido"] >= 0, m2["pedido"] + OFF, m2["pedido"])
        l2.datos["meta"] = m2
        l2.origen = l2.origen + np.array([1000, 0])
        lote = leer.Lote.juntar([lote, l2])
        rutas.append((pathlib.Path(c2.ruta), OFF))
    m = lote.meta
    P = c.posiciones
    ped = m["pedido"].astype(np.int64)
    cab = Rp.cabeza_de(c, Rp.argumentos([str(c.ruta)]))
    ctx = Rp.Contexto(lote, a.tau_orden, cab, "completo", delta=False)
    xt = Tx.texto(ctx)
    ok = (m["n_prop"] > 0) & (ped >= 0) & (ctx.anclas >= 0)
    if a.salida_min:
        largos_p = set()
        for ruta, off in rutas:
            for linea in (ruta / "pedidos.jsonl").read_text().splitlines():
                if linea.strip():
                    d_ = json.loads(linea)
                    if ((d_.get("tokens_salida") or 0) >= a.salida_min
                            and int(d_.get("indice", -1)) >= 0):
                        largos_p.add(int(d_["indice"]) + off)
        ok &= np.isin(ped, sorted(largos_p))
        _fila(f"ventana: pedidos con >= {a.salida_min} tokens de salida: "
              f"{sorted(largos_p)}; {int(ok.sum())} pasos (pensamiento "
              f"{int((ok & (m['tramo'] == 0)).sum())}, respuesta "
              f"{int((ok & (m['tramo'] == 1)).sum())}, herramienta "
              f"{int((ok & (m['tramo'] == 2)).sum())}); n_acept real "
              f"{m['n_acept'][ok].mean():.3f}")
    rng = np.random.default_rng(a.semilla)
    ctrl = np.flatnonzero(ok & (m["grupo"] == 1))
    resto = np.flatnonzero(ok & (m["grupo"] != 1))
    n = a.muestra or 8000
    k = min(len(ctrl), n // 2)
    idx = np.sort(np.concatenate([rng.choice(ctrl, k, replace=False),
                                  rng.choice(resto, min(len(resto), n - k),
                                             replace=False)]))
    R = len(idx)
    pos_de = np.full(len(m), -1, np.int64)
    pos_de[idx] = np.arange(R)
    betas = a.empujes or [0.5, 1.0, 2.0, 3.0]
    ns = a.ventanas or list(VENTANA_N)
    formas = a.ventana_formas or list(VENTANA_FORMAS)
    raras = a.raras or ["no"]
    dudas = a.dudas or [0.0]
    vidas = a.lista_vidas or []
    pvidas = a.pares_vidas or []
    # historia por fila: lo emitido del pedido antes de esa fila, hasta H tokens
    # (la lista con vida media v mira 4 v hacia atras: lo anterior pesa < 6 %)
    H = max([*ns, *(min(40000, 4 * v) for v in [*vidas, *pvidas])])
    pares_sp: dict = {v: [] for v in pvidas}   # (fila, j, lugar, conteo)
    # listas de ids unicos: cN (compartida), tN o tNp-Nr-Nh (una por tramo), con
    # :conteo o :puntajeVIDA para el desalojo (sin nada: el menos reciente)
    listas: dict = {}
    for sp in a.listas or []:
        # tN[xC]: por tramo, con las listas de los otros tramos a peso C;
        # :pesocorr: beta x1,5 a las que entraron como correccion
        base, _, pol = sp.partition(":")
        tam, _, cz = base[1:].partition("x")
        Ns = [int(x) for x in tam.split("-")]
        vi, pc = 0.0, 1.0
        if pol.startswith("puntaje"):
            vi, pol = float(pol[7:]), "puntaje"
        elif pol == "pesocorr":
            pol, pc = "recencia", 1.5
        listas[sp] = (base[0] == "t", Ns * 3 if len(Ns) == 1 else Ns,
                      pol or "recencia", vi, float(cz or 0.0), pc)
    srv_n = a.servidor_n or []
    srv_v = (a.servidor_vidas or [200, 1000, 5000]) if srv_n else []
    H = max([H, *(min(40000, 4 * v) for v in srv_v),
             *([40000] if a.pedido_top else [])])
    orden = np.lexsort((m["paso"], m["pedido"]))
    win: list[tuple] = [None] * R
    largo = np.zeros(R, np.int64)      # tokens emitidos del pedido antes de la fila
    t0 = time.time()
    for p_ in np.unique(ped[idx]):
        filas = orden[ped[orden] == p_]
        texto = np.concatenate([np.zeros(0, np.int64)] + [
            lote["emit"][f, :int(m["n_emit"][f])].astype(np.int64) for f in filas])
        texto = texto[texto >= 0]
        s_srv = {}
        if srv_n:
            tl = texto.tolist()
            s_srv = {(N, v): _puntaje_servidor(tl, N, v) for N in srv_n
                     for v in srv_v}
        # listas de ids unicos (compartida o una por tramo): cuando sale cada
        # aparicion; las de tramo solo ven lo emitido en filas de ese tramo
        sale_l: dict = {}
        if listas:
            tram_l: list[int] = []
            corr_l: list[bool] = []
            for f in filas:
                e_ = lote["emit"][f, :int(m["n_emit"][f])]
                na_f, np_f = int(m["n_acept"][f]), int(m["n_prop"][f])
                for k_, y in enumerate(e_):
                    if y >= 0:
                        tram_l.append(int(m["tramo"][f]))
                        corr_l.append(k_ == na_f and na_f < np_f)
            tram = np.asarray(tram_l, np.int64)
            corr_a = np.asarray(corr_l, bool)
            for sp, (pt, Ns, pol, vi, _cz, _pc) in listas.items():
                if not pt:
                    sale_l[sp] = _lista_sale(texto.tolist(), Ns[0], pol, vi,
                                             corr_l)
                    continue
                sale_l[sp] = {}
                for t_ in range(len(TRAMOS)):
                    pos_t = np.flatnonzero(tram == t_)
                    sl = _lista_sale(texto[pos_t].tolist(), Ns[t_], pol, vi,
                                     corr_a[pos_t].tolist())
                    sale_l[sp][t_] = (pos_t, *sl)
        i0 = 0
        for f in filas:
            if pos_de[f] >= 0:
                hr = texto[max(0, i0 - H):i0][::-1]       # 0 = la ultima emitida
                ids, d, inv = np.unique(hr, return_index=True, return_inverse=True)
                nn = len(ids)
                # puntaje del servidor en su ultima aparicion, decaido hasta ahora;
                # 0 si ya salio de la ventana
                srv = {k_: np.where(sl_[i0 - 1 - d] >= i0, s_[i0 - 1 - d]
                                    * 0.5 ** (d / k_[1]), 0.0).astype(np.float32)
                       for k_, (s_, sl_) in s_srv.items()}
                tr = int(m["tramo"][f])
                for sp, (pt, Ns, pol, vi, cz, pc) in listas.items():
                    if not pt:
                        q = i0 - 1 - d
                        sale_q, marca_q = sale_l[sp]
                        mem = (sale_q[q] >= i0).astype(np.float32)
                        if pc != 1.0:
                            mem *= np.where(marca_q[q], pc, 1.0).astype(np.float32)
                        srv["L", sp] = mem
                        continue
                    mem = np.zeros(nn, np.float32)
                    for t2 in range(len(TRAMOS)):
                        w_t = 1.0 if t2 == tr else cz
                        if not w_t:
                            continue
                        pos_t, sale_t, marca_t = sale_l[sp][t2]
                        k_ = int(np.searchsorted(pos_t, i0))
                        if not k_:
                            continue
                        ids_t, d_t = np.unique(texto[pos_t[:k_]][::-1],
                                               return_index=True)
                        dentro = (sale_t[k_ - 1 - d_t] >= k_) & np.isin(ids_t, ids)
                        lug = np.searchsorted(ids, ids_t[dentro])
                        v_ = np.full(len(lug), w_t, np.float32)
                        if pc != 1.0:
                            v_ *= np.where(marca_t[k_ - 1 - d_t][dentro], pc, 1.0)
                        mem[lug] = np.maximum(mem[lug], v_)
                    srv["L", sp] = mem
                largo[pos_de[f]] = i0
                win[pos_de[f]] = (
                    ids, d, {N: np.bincount(inv[:N], minlength=nn) for N in ns},
                    np.bincount(inv, minlength=nn),
                    {v: np.bincount(inv, 0.5 ** (np.arange(len(hr)) / v),
                                    minlength=nn) for v in vidas}, srv)
                if pvidas and len(hr) > 1:
                    # pares (anterior -> siguiente) de la historia; la anterior en
                    # la posicion j es la del texto emitido (i0 + j - 1)
                    hc = hr[::-1]
                    edad = np.arange(len(hc) - 2, -1, -1)
                    lugar = inv[::-1][1:]
                    for j in range(P):
                        if not 0 <= i0 + j - 1 < len(texto):
                            continue
                        sel = hc[:-1] == texto[i0 + j - 1]
                        if not sel.any():
                            continue
                        for v in pvidas:
                            cnt = np.bincount(lugar[sel], 0.5 ** (edad[sel] / v),
                                              minlength=nn)
                            nz = np.flatnonzero(cnt)
                            pares_sp[v].append((np.full(len(nz), pos_de[f]),
                                                np.full(len(nz), j), nz,
                                                cnt[nz].astype(np.float32)))
            i0 += int((lote["emit"][f, :int(m["n_emit"][f])] >= 0).sum())
    W = max(1, max(len(w[0]) for w in win))
    wid = np.full((R, W), -1, np.int64)
    wd = np.full((R, W), -1, np.int32)
    wcnt = {N: np.zeros((R, W), np.int32) for N in ns}
    wtot = np.zeros((R, W), np.int32)
    wsc = {v: np.zeros((R, W), np.float32) for v in vidas}
    wsrv = {(N, v): np.zeros((R, W), np.float32) for N in srv_n for v in srv_v}
    wsrv |= {("L", sp): np.zeros((R, W), np.float32) for sp in listas}
    for r, (ids, d, cn, tot, sc, srv) in enumerate(win):
        n_ = len(ids)
        wid[r, :n_], wd[r, :n_], wtot[r, :n_] = ids, d, tot
        for N in ns:
            wcnt[N][r, :n_] = cn[N]
        for v in vidas:
            wsc[v][r, :n_] = sc[v]
        for k_, s_ in srv.items():
            wsrv[k_][r, :n_] = s_
    del win
    cpar = {}
    for v in pvidas:
        cpar[v] = np.zeros((R, P, W), np.float32)
        if pares_sp[v]:
            r_, j_, l_, c_ = (np.concatenate(x) for x in zip(*pares_sp[v],
                                                              strict=True))
            cpar[v][r_, j_, l_] = c_
    del pares_sp
    _fila(f"ventana: historia de hasta {H} tokens por fila, {W} palabras distintas "
          f"como maximo ({time.time() - t0:.0f} s)")
    # logits de la cabeza servida: top-16 y los de las palabras de la ventana
    t0 = time.time()
    top_i = np.zeros((R, P, K), np.int64)
    top_v = np.zeros((R, P, K), np.float32)
    wv = np.full((R, P, W), -np.inf, np.float32)
    p1 = np.zeros((R, P), np.float32)   # prob. de la primera, softmax de la cabeza
    for i in range(0, R, 32):
        rr = np.arange(i, min(R, i + 32))
        h = lote["h5"][idx[rr]]
        lg = cab.logits(h.reshape(-1, h.shape[-1])).reshape(len(rr), P, -1)
        v, k_ = torch.topk(lg, K, dim=-1)
        top_i[rr], top_v[rr] = k_.numpy(), v.numpy()
        p1[rr] = torch.exp(v[..., 0].float() - torch.logsumexp(lg.float(), -1)).numpy()
        g = torch.from_numpy(np.maximum(wid[rr], 0))[:, None, :].expand(-1, P, -1)
        wv[rr] = np.where(wid[rr][:, None, :] >= 0, lg.gather(-1, g).numpy(),
                          -np.inf)
        if i // 32 % 50 == 0:
            _fila(f"ventana: logits {i + len(rr)}/{R} filas "
                  f"({time.time() - t0:.0f} s)")
    en16 = np.zeros((R, P, W), bool)   # la palabra de la ventana ya esta en el top
    top_w = np.full((R, P, K), -1, np.int64)   # su lugar en la ventana, o -1
    for i in range(0, R, 64):
        s = slice(i, i + 64)
        eq = wid[s][:, None, None, :] == top_i[s][:, :, :, None]   # [r,P,K,W]
        en16[s] = eq.any(2)
        top_w[s] = np.where(eq.any(-1), eq.argmax(-1), -1)
    del eq

    # frecuencia global: lo emitido en toda la captura analizada (los fragmentos
    # dados), contado por palabra; rango 0 = la mas frecuente
    em_all = lote["emit"][lote["emit"] >= 0].astype(np.int64)
    frec = np.bincount(em_all, minlength=int(max(em_all.max(), wid.max())) + 1)
    rango = np.empty(len(frec), np.int64)
    rango[np.argsort(-frec, kind="stable")] = np.arange(len(frec))
    f_max = float(frec.max())
    f_2000 = float(max(1, np.sort(frec)[::-1][min(1999, len(frec) - 1)]))
    c_suave = max(1e-6, np.log(f_max / f_2000))
    _fila(f"ventana: frecuencias de {len(em_all)} tokens emitidos de esta captura; "
          f"f_max {f_max:.0f}, f en el puesto 2000 {f_2000:.0f}, c suave "
          f"{c_suave:.3f} (peso 1 desde el puesto 2000)")

    def peso_raras(nombre):
        if nombre == "no":
            return np.ones((R, W), np.float32)
        r_ = rango[np.maximum(wid, 0)]
        if nombre.startswith("comunes"):
            return (r_ < int(nombre[7:])).astype(np.float32)
        if nombre.startswith("duro"):
            return (r_ >= int(nombre[4:])).astype(np.float32)
        if nombre == "suave":
            f = np.maximum(frec[np.maximum(wid, 0)], 1).astype(np.float64)
            return np.minimum(1.0, np.log(f_max / f) / c_suave).astype(np.float32)
        raise SystemExit(f"--raras: {nombre}? (no, duroK, comunesK, suave)")

    def peso_lista(vida, X, forma, min2):
        """Lista por pedido: cada palabra emitida suma 1 a su puntaje y todos
        decaen con vida media ``vida`` tokens; quedan las X de mayor puntaje (con
        ``min2``, solo las vistas 2 veces o mas en la historia). Plano: 1; tope:
        min(puntaje, 3) / 3. Todas las palabras guardan puntaje (no hay desalojo
        que lo borre)."""
        sc = np.where(wid >= 0, wsc[vida], 0.0).astype(np.float32)
        if min2:
            sc = np.where(wtot >= 2, sc, 0.0).astype(np.float32)
        if 0 < X < W:
            kth = np.partition(sc, W - X, axis=1)[:, W - X:W - X + 1]
            sc = np.where(sc >= kth, sc, 0.0).astype(np.float32)
        if forma == "plano":
            return (sc > 0).astype(np.float32)
        return (np.minimum(sc, 3.0) / 3.0).astype(np.float32)

    def empujado(w, duda=0.0):
        """Top-16 con el empujon ``w`` [R, W] (beta ya incluido) en las palabras
        de la ventana: los del top (empujados si estan en la ventana) y las de la
        ventana que no estaban. Con ``duda``, solo en las posiciones con p1 menor."""
        c_o = np.empty((R, P, K), np.int64)
        u_o = np.empty((R, P, K), np.float32)
        for i in range(0, R, 128):
            s = slice(i, i + 128)
            n_ = len(wid[s])
            ws = (w[s] if w.ndim == 3
                  else np.broadcast_to(w[s][:, None, :], (n_, P, W)))
            if duda:
                ws = ws * (p1[s] < duda)[:, :, None]
            tw = top_w[s]
            b16 = np.where(tw >= 0, np.take_along_axis(ws, np.maximum(tw, 0), -1),
                           0.0)
            ids = np.concatenate([top_i[s], np.broadcast_to(wid[s][:, None, :],
                                                            (n_, P, W))], -1)
            val = np.concatenate([top_v[s] + b16,
                                  np.where(en16[s] | (ws <= 0), -np.inf,
                                           wv[s] + ws)], -1)
            o = np.argpartition(-val, K - 1, -1)[..., :K]
            o = np.take_along_axis(o, np.argsort(-np.take_along_axis(val, o, -1), -1,
                                                 kind="stable"), -1)
            c_o[s] = np.take_along_axis(ids, o, -1)
            u_o[s] = np.take_along_axis(val, o, -1)
        return c_o, u_o

    actual = {"c": top_i, "u": top_v}

    def fn(filas, base):
        r = pos_de[filas]
        if base:
            return top_i[r], top_v[r]
        return actual["c"][r], actual["u"][r]

    ctx.candidatos_fn = fn
    elegida = np.zeros(len(m), bool)
    elegida[idx] = True
    dn = np.arange(P)[None] < m["n_prop"].astype(np.int64)[:, None]
    r0 = Tx.evaluar(ctx, None, elegida, xt)["block"]
    s0 = np.where(dn, r0, 0.0).sum(1)
    if a.chequeo:
        # el juez con lo servido (q de pares, sin emular) contra la n_acept real
        ctx.candidatos_fn = None
        rr = Tx.evaluar(ctx, None, elegida, xt)["block"]
        ctx.candidatos_fn = fn
        sr = np.where(dn, rr, 0.0).sum(1)
        for t, tn in enumerate([*TRAMOS, "todos"]):
            fs = elegida & ((m["tramo"] == t) if tn != "todos" else True)
            if fs.any():
                _fila(f"ventana chequeo {tn}: {int(fs.sum())} pasos; n_acept real "
                      f"{m['n_acept'][fs].mean():.3f}, juez registrada "
                      f"{np.nanmean(sr[fs]):.3f}, juez emulado sin empujon "
                      f"{np.nanmean(s0[fs]):.3f}")
    # rechazos y aceptadas registradas en la muestra
    na = m["n_acept"][idx].astype(np.int64)
    npr = m["n_prop"][idx].astype(np.int64)
    em = lote["emit"][idx][:, :P].astype(np.int64)
    jj = np.arange(P)[None]
    rech = (jj == na[:, None]) & (na[:, None] < npr[:, None]) & (em >= 0)
    acep = (jj < na[:, None]) & (em >= 0)
    in0 = (top_i == em[..., None]).any(-1)
    grupos = {"todas": np.ones(R, bool), "control": m["grupo"][idx] == 1}
    if a.por_largo:
        bordes = [0, *(a.largos or [200, 1000]), None]
        nombres_l = []
        for lo, hi in zip(bordes[:-1], bordes[1:], strict=True):
            gn = f"largo{lo}-{hi}" if hi else f"largo>{lo}"
            grupos[gn] = (largo >= lo) & ((largo < hi) if hi else True)
            nombres_l.append(gn)
        nd = (wid >= 0).sum(1)
        for t, tn in enumerate(TRAMOS):
            for gn in nombres_l:
                g_ = grupos[gn] & (m["tramo"][idx] == t)
                _fila(f"ventana: {tn} {gn}: {g_.sum()} filas "
                      f"({g_.sum() / max(1, (m['tramo'][idx] == t).sum()):.3f}), "
                      f"palabras distintas en la historia "
                      f"{nd[g_].mean() if g_.any() else 0:.0f} de media")
        _fila(f"ventana: largo del pedido en la muestra: mediana "
              f"{np.median(largo):.0f}, p90 {np.percentile(largo, 90):.0f}")
    res: dict = {"filas": R, "control": int(k), "W": W, "variantes": {}}
    _fila(f"ventana: {R} filas ({k} de control), ventana de hasta {W} palabras; "
          f"la correcta esta en el top-16 emulado en {in0[rech].mean():.3f} de los "
          f"rechazos y {in0[acep].mean():.3f} de las aceptadas")
    for x_ in dudas:
        if x_:
            _fila(f"ventana: duda {x_:g}: la primera del borrador por debajo en "
                  f"{(p1 < x_).mean():.3f} de las posiciones de la muestra")

    def nombre(forma, N, beta, rara, duda):
        return (f"{forma}/N{N}/b{beta:g}" + (f"/{rara}" if rara != "no" else "")
                + (f"/duda{duda:g}" if duda else ""))

    def de_ventana(forma, N, beta, rara, duda):
        return (nombre(forma, N, beta, rara, duda), lambda: beta * _pesos_ventana(
            forma, wd, wcnt[N], N) * peso_raras(rara), duda,
            nombre(formas[0], N, beta, "no", 0.0))

    # (clave, peso [R, W], duda, clave de referencia para la comparacion apareada)
    combos: list[tuple] = []
    n_ref = 2000 if 2000 in ns else ns[0]
    if a.un_factor:
        for N in [n_ref, *(x for x in ns if x != n_ref)]:
            for b in betas:
                base = de_ventana(formas[0], N, b, "no", 0.0)
                combos.append((*base[:3], nombre(formas[0], n_ref, b, "no", 0.0)))
                combos += [de_ventana(fo, N, b, "no", 0.0) for fo in formas[1:]]
                combos += [de_ventana(formas[0], N, b, ra, 0.0) for ra in raras
                           if ra != "no"]
                combos += [de_ventana(formas[0], N, b, "no", du) for du in dudas
                           if du]
    elif not listas:
        combos = [de_ventana(fo, N, b, ra, du) for fo in formas for N in ns
                  for b in betas for ra in raras for du in dudas]
    for v in vidas:
        for X in a.lista_x or [50, 200, 1000]:
            for lf in a.lista_formas or ["plano", "tope"]:
                for b in betas:
                    for ra in [*raras, *(["min2"] if a.lista_min2 else [])]:
                        min2 = ra == "min2"
                        rr_ = "no" if min2 else ra
                        combos.append((
                            f"lista/v{v}/X{X or 'todo'}/{lf}/b{b:g}"
                            + (f"/{ra}" if ra != "no" else ""),
                            lambda v=v, X=X, lf=lf, b=b, m2=min2, r_=rr_: b
                            * peso_lista(v, X, lf, m2) * peso_raras(r_), 0.0,
                            nombre(formas[0], n_ref, b, "no", 0.0)))

    def peso_servidor(N, forma, v):
        dentro = (wsrv[N, v] > 0) & (wid >= 0)
        if forma == "plano":
            return dentro.astype(np.float32)
        if forma == "decae":
            return np.where(dentro, 0.5 ** (np.maximum(wd, 0) / v), 0.0).astype(
                np.float32)
        return np.where(dentro, np.minimum(wsrv[N, v], 3.0) / 3.0, 0.0).astype(
            np.float32)

    for N in srv_n:
        for sf in a.servidor_formas or ["plano", "decae", "tope"]:
            for v in srv_v:
                for b in betas:
                    for ra in raras:
                        combos.append((
                            f"servidor/N{N}/{sf}/v{v}/b{b:g}"
                            + (f"/{ra}" if ra != "no" else ""),
                            lambda N=N, sf=sf, v=v, b=b, r_=ra: b
                            * peso_servidor(N, sf, v) * peso_raras(r_), 0.0,
                            nombre(formas[0], n_ref, b, "no", 0.0)))
    def peso_pedido(K_):
        """Las K_ palabras mas repetidas del pedido (en la historia de H tokens),
        esten o no en la ventana reciente."""
        cn = np.where(wid >= 0, wtot, 0)
        if K_ < W:
            kth = np.partition(cn, W - K_, axis=1)[:, W - K_:W - K_ + 1]
            cn = np.where(cn >= np.maximum(kth, 1), cn, 0)
        return (cn > 0).astype(np.float32)

    tr_fila = m["tramo"][idx].astype(np.int64)
    for sp in listas:
        for bt in a.betas_tramo or ["1/1/2"]:
            bv = np.array([float(x) for x in bt.split("/")], np.float32)
            ref_map = dict(x.split("=", 1) for x in a.lista_ref or [] if "=" in x)
            ref_sp = ref_map.get(sp, sp.partition(":")[0] if ":" in sp else "")
            combos.append((f"lista_{sp}/b{bt}", lambda sp=sp, bv=bv:
                           bv[tr_fila][:, None] * wsrv["L", sp], 0.0,
                           f"lista_{ref_sp}/b{bt}" if ref_sp and ref_sp != sp
                           else ""))
    for K_ in a.pedido_top or []:
        for b in betas:
            combos.append((f"pedido/top{K_}/b{b:g}", lambda K_=K_, b=b: b
                           * peso_pedido(K_), 0.0,
                           nombre(formas[0], n_ref, b, "no", 0.0)))
    por_clave = {c_[0]: c_ for c_ in combos}
    for C in a.pares_con or []:
        if C not in por_clave:
            raise SystemExit(f"--pares-con {C}: no esta entre las combinaciones")

    def peso_pares(v, norma, b2, con):
        c_ = cpar[v]
        if norma == "frac":
            w = c_ / np.maximum(c_.sum(-1, keepdims=True), 1e-12)
        else:
            w = np.minimum(c_, 3.0) / 3.0
        w = (b2 * w).astype(np.float32)
        if con:
            w += por_clave[con][1]()[:, None, :]
        return w

    for v in pvidas:
        for norma in ("frac", "tope"):
            for b2 in a.empujes_pares or [0.5, 1.0, 2.0, 3.0]:
                for con in [None, *(a.pares_con or [])]:
                    combos.append((
                        (f"{con}+" if con else "") + f"pares/v{v}/{norma}/b{b2:g}",
                        lambda v=v, n_=norma, b2=b2, c_=con: peso_pares(v, n_, b2, c_),
                        0.0, con or ""))
    _fila(f"ventana: {len(combos)} combinaciones")
    tok = None
    if a.atribuir:
        import candado_gpu
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(candado_gpu.datos() / "q4-tok-oficial",
                                            trust_remote_code=True)
    refs: dict = {}
    t0 = time.time()
    for ic, (clave, wfn, duda, ref) in enumerate(combos):
        c2, u2 = empujado(wfn(), duda)
        actual["c"], actual["u"] = c2, u2
        r1 = Tx.evaluar(ctx, None, elegida, xt)["block"]
        s1 = np.where(dn, r1, 0.0).sum(1)
        in1 = (c2 == em[..., None]).any(-1)
        if any(c_[3] == clave for c_ in combos):
            refs[clave] = (s1, in1)
        d_v: dict = {}
        for t, tn in enumerate([*TRAMOS, "todos"]):
            for gn, gm in grupos.items():
                fs_r = ((m["tramo"][idx] == t) if tn != "todos" else True) & gm
                fs = np.zeros(len(m), bool)
                fs[idx[fs_r]] = True
                if not fs.any():
                    continue
                d = Rp.dif_pareada(s1[fs], s0[fs], ped[fs])
                rr_, aa_ = rech[fs_r], acep[fs_r]
                x = {"ganancia": d, "base": float(np.nanmean(s0[fs])),
                     "por_posicion": [float(np.nanmean(r1[fs, j] - r0[fs, j]))
                                      for j in range(P)],
                     "entra": float((in1[fs_r] & ~in0[fs_r])[rr_].mean())
                     if rr_.any() else None,
                     "sale": float((~in1[fs_r] & in0[fs_r])[rr_].mean())
                     if rr_.any() else None,
                     "sale_aceptadas": float((~in1[fs_r] & in0[fs_r])[aa_]
                                             .mean()) if aa_.any() else None}
                txt_ref = ""
                if ref != clave and ref in refs:
                    s_r, in_r = refs[ref]
                    x["contra_ref"] = {
                        "ref": ref,
                        "ganancia": Rp.dif_pareada(s1[fs], s_r[fs], ped[fs]),
                        "entra": float((in1[fs_r] & ~in_r[fs_r])[rr_].mean())
                        if rr_.any() else None,
                        "sale": float((~in1[fs_r] & in_r[fs_r])[rr_].mean())
                        if rr_.any() else None}
                    cr = x["contra_ref"]
                    txt_ref = (f"; contra {ref}: {_fd(cr['ganancia'])}, entra "
                               f"{cr['entra'] or 0:.3f} sale {cr['sale'] or 0:.3f}")
                d_v[f"{tn}/{gn}"] = x
                _fila(f"ventana {clave} {tn} {gn}: base {x['base']:.3f} aceptados "
                      f"por paso; {_fd(d)}; rechazos: entra "
                      f"{x['entra'] or 0:.3f} sale {x['sale'] or 0:.3f}; "
                      f"aceptadas: sale {x['sale_aceptadas'] or 0:.4f}; pos "
                      + " ".join(f"{v:+.3f}" for v in x["por_posicion"]) + txt_ref)
        if clave in (a.atribuir or []):
            res.setdefault("atribucion", {})[clave] = _atribuir(
                clave, r1[idx] - r0[idx], em, dn[idx], m["tramo"][idx], rango, tok)
        res["variantes"][clave] = d_v
        _fila(f"ventana: combinacion {ic + 1}/{len(combos)} en "
              f"{(time.time() - t0) / 60:.1f} min")
    # la mejor por tramo (todas las filas)
    for t, tn in enumerate(TRAMOS):
        mejor = max(((k_, v[f"{tn}/todas"]["ganancia"]) for k_, v in
                     res["variantes"].items() if f"{tn}/todas" in v
                     and v[f"{tn}/todas"]["ganancia"].get("n")),
                    key=lambda x: x[1]["dif"], default=None)
        if mejor:
            res.setdefault("mejor", {})[tn] = mejor[0]
            _fila(f"ventana mejor {tn}: {mejor[0]} {_fd(mejor[1])}")
    return res


PARES_VIDA = 1000


def _pares_cont(ta: np.ndarray, k: int, vida: int = PARES_VIDA) -> np.ndarray:
    """Las continuaciones conocidas de ``ta[k-1]`` en ``ta[:k]`` (ultimos 4 vida
    tokens), de mayor a menor conteo con vida media ``vida`` tokens."""
    if k < 2:
        return np.zeros(0, np.int64)
    h = ta[max(0, k - 4 * vida):k]
    sel = np.flatnonzero(h[:-1] == h[-1])
    if not len(sel):
        return np.zeros(0, np.int64)
    sig = h[sel + 1]
    ids, inv = np.unique(sig, return_inverse=True)
    cnt = np.bincount(inv, 0.5 ** ((len(h) - 2 - sel) / vida))
    return ids[np.argsort(-cnt, kind="stable")]


def _par_top1(ta: np.ndarray, k: int) -> int:
    c_ = _pares_cont(ta, k)
    return int(c_[0]) if len(c_) else -1


def _par_principal(ta: np.ndarray, k: int, vida: int = PARES_VIDA):
    """(continuacion principal de ``ta[k-1]``, su fraccion c/Sum c con decaimiento,
    sus apariciones sin decaer) en ``ta[:k]``; (-1, 0, 0) si no hay."""
    if k < 2:
        return -1, 0.0, 0
    h = ta[max(0, k - 4 * vida):k]
    sel = np.flatnonzero(h[:-1] == h[-1])
    if not len(sel):
        return -1, 0.0, 0
    ids, inv = np.unique(h[sel + 1], return_inverse=True)
    cnt = np.bincount(inv, 0.5 ** ((len(h) - 2 - sel) / vida))
    i = int(np.argmax(cnt))
    return int(ids[i]), float(cnt[i] / cnt.sum()), int((inv == i).sum())


PARES_FRAC = (0.7, 0.8, 0.9, 0.95)
PARES_MIN = (2, 3, 5)


def pares(a) -> dict:
    """Tabla de pares (anterior -> siguiente, por pedido, conteo con vida media
    ``PARES_VIDA``), techo POR COINCIDENCIA con el texto emitido. (1) Pares seguros:
    en cada posicion verificada j <= n_acept de una muestra de pasos, la
    continuacion principal de la palabra anterior del texto (contexto: lo emitido
    antes mas lo aceptado en el paso) con fraccion >= f y >= n apariciones; cuanto
    cubre, si el objetivo emitio esa palabra, la p procesada del objetivo para ella
    donde esta registrada (``obj_cand_lp`` si esta entre los candidatos, o
    ``obj_emit - obj_lse`` si es la emitida) y la aceptacion real registrada en esas
    posiciones (j < n_acept entre las j < n_prop). (2) Cola gratis: en los pasos
    aceptados enteros, cuantas palabras mas acierta seguir encadenando la
    continuacion principal sobre el texto emitido que sigue (desde la posicion P,
    hasta 8), sin umbral y con cada umbral de (1)."""
    c = _corrida(a)
    lote = c.lote(("meta", "emit", "borr", "cand"))
    m = lote.meta
    P = c.posiciones
    d = lote.datos
    reg = "obj_lse" in d and "obj_emit" in d and "obj_cand_lp" in d
    lote_r = lote
    ped = m["pedido"].astype(np.int64)
    na_ = m["n_acept"].astype(np.int64)
    np_ = m["n_prop"].astype(np.int64)
    ok = (np_ > 0) & (ped >= 0)
    filas_ok = np.flatnonzero(ok)
    n = a.muestra or 30000
    if len(filas_ok) > n:
        filas_ok = np.sort(np.random.default_rng(a.semilla).choice(
            filas_ok, n, replace=False))
    elegida = np.zeros(len(m), bool)
    elegida[filas_ok] = True
    orden = np.lexsort((m["paso"], m["pedido"]))
    umbrales = [(f_, n_) for f_ in PARES_FRAC for n_ in PARES_MIN]
    acum: dict = {}

    def sumar(clave, x):
        acum.setdefault(clave, [0, 0.0])
        acum[clave][0] += 1
        acum[clave][1] += float(x)

    t0 = time.time()
    hechos = 0
    for p_ in np.unique(ped[filas_ok]):
        fs = orden[ped[orden] == p_]
        texto: list[int] = []
        inicio = {}
        for f in fs:
            inicio[int(f)] = len(texto)
            texto += [int(y) for y in lote["emit"][f, :int(m["n_emit"][f])] if y >= 0]
        ta = np.asarray(texto, np.int64)
        for f in fs:
            f = int(f)
            if not elegida[f]:
                continue
            hechos += 1
            tn = TRAMOS[int(m["tramo"][f])]
            i0 = inicio[f]
            completo = na_[f] == np_[f] == P
            sumar((tn, "cola", "pasos"), completo)
            for j in range(int(na_[f]) + 1):
                x = int(lote["emit"][f, j])
                if x < 0 or i0 + j < 1:
                    continue
                w, fr, ap = _par_principal(ta, i0 + j)
                sumar((tn, "posiciones", "todas"), 1)
                sumar((tn, "posiciones", f"p{j}"), 1)
                if w < 0:
                    continue
                p_obj = np.nan
                if reg:
                    k_ = np.flatnonzero(lote["cand"][f, j] == w) if j < P else []
                    if len(k_) and np.isfinite(lote_r["obj_cand_lp"][f, j, k_[0]]):
                        p_obj = float(np.exp(lote_r["obj_cand_lp"][f, j, k_[0]]))
                    elif w == x and np.isfinite(lote_r["obj_lse"][f, j]):
                        p_obj = float(np.exp(lote_r["obj_emit"][f, j]
                                             - lote_r["obj_lse"][f, j]))
                for f_, n_ in umbrales:
                    if fr < f_ or ap < n_:
                        continue
                    u = f"f{f_:g}_n{n_}"
                    for pos in ("todas", f"p{j}"):
                        b = (tn, u, pos)
                        sumar((*b, "cubre"), 1)
                        sumar((*b, "acierta"), w == x)
                        if np.isfinite(p_obj):
                            sumar((*b, "p_obj"), p_obj)
                            sumar((*b, "p_obj_090"), p_obj >= 0.9)
                        if j < np_[f]:
                            sumar((*b, "acepto_real"), j < na_[f])
                            sumar((*b, "borrador_ya_la_propuso"),
                                  int(lote["borr"][f, j]) == w)
            if completo:
                k0 = i0 + P
                for u in ["sin_umbral", *(f"f{f_:g}_n{n_}" for f_, n_ in umbrales)]:
                    racha = 0
                    k = k0
                    while racha < 8 and k < len(ta):
                        w, fr, ap = _par_principal(ta, k)
                        if u != "sin_umbral":
                            f_, n_ = u[1:].split("_n")
                            if fr < float(f_) or ap < int(n_):
                                break
                        if w != ta[k]:
                            break
                        racha += 1
                        k += 1
                    sumar((tn, "cola", u), racha)
                    sumar((tn, "cola", f"{u}_ge1"), racha >= 1)
                    sumar((tn, "cola", f"{u}_ge2"), racha >= 2)
                    sumar((tn, "cola", f"{u}_ge3"), racha >= 3)
            if hechos % 2000 == 0:
                _fila(f"pares: {hechos}/{len(filas_ok)} pasos "
                      f"({time.time() - t0:.0f} s)")
    res: dict = {"aviso": "techo por coincidencia con el texto emitido; la p del "
                 "objetivo es la procesada que usa el rechazo, solo donde esta "
                 "registrada", "pasos_medidos": int(len(filas_ok)),
                 "p_registrada": bool(reg)}
    for k_, (n_, s) in sorted(acum.items()):
        res["/".join(k_)] = {"n": n_, "media": s / n_ if n_ else None}

    def media(*k_):
        n_, s = acum.get(k_, (0, 0.0))
        return (s / n_ if n_ else float("nan")), n_

    for tn in TRAMOS:
        n_pos = acum.get((tn, "posiciones", "todas"), (0, 0))[0]
        if not n_pos:
            continue
        for f_, n_ in umbrales:
            u = f"f{f_:g}_n{n_}"
            cb = acum.get((tn, u, "todas", "cubre"), (0, 0))[0]
            if not cb:
                continue
            _fila(f"pares {tn} {u}: cubre {cb / n_pos:.3f} de {n_pos} posiciones; "
                  f"acierta {media(tn, u, 'todas', 'acierta')[0]:.3f}; p objetivo "
                  f"{media(tn, u, 'todas', 'p_obj')[0]:.3f} (>= 0,9 en "
                  f"{media(tn, u, 'todas', 'p_obj_090')[0]:.3f}, "
                  f"{media(tn, u, 'todas', 'p_obj')[1]} registradas); aceptacion "
                  f"real {media(tn, u, 'todas', 'acepto_real')[0]:.3f}; el borrador "
                  "ya la proponia "
                  f"{media(tn, u, 'todas', 'borrador_ya_la_propuso')[0]:.3f}")
        fc, n_pasos = media(tn, "cola", "pasos")
        for u in ["sin_umbral", "f0.8_n3", "f0.9_n3", "f0.95_n5"]:
            mc, n_c = media(tn, "cola", u)
            if not n_c:
                continue
            _fila(f"pares cola {tn} {u}: {fc:.3f} de {n_pasos} pasos aceptados "
                  f"enteros; por paso entero {mc:.3f} palabras mas (>=1 "
                  f"{media(tn, 'cola', f'{u}_ge1')[0]:.3f}, >=2 "
                  f"{media(tn, 'cola', f'{u}_ge2')[0]:.3f}, >=3 "
                  f"{media(tn, 'cola', f'{u}_ge3')[0]:.3f}); por paso {mc * fc:.4f}")
    return res


def rama(a) -> dict:
    """Techo de un arbol de dos ramas, POR COINCIDENCIA DE PALABRAS (no la regla
    de rechazo con varios borradores; ignora el costo de verificar el doble): la
    principal es la cadena registrada; la alternativa nace en la posicion del
    rechazo j con la palabra que propone la memoria. Variantes: n-grama de 2
    palabras con respaldo de 1 (``_ngrama``) en ventanas de 128 y 512; y la palabra
    de la ventana (128 y 512) con mayor logit de la cabeza servida en esa posicion
    que no sea la rechazada (``borr[j]``). Acierta si es la que emitio el objetivo
    (``emit[j]``); despues, sobre el texto emitido que sigue, el n-grama encadenado
    (misma ventana) sigue mientras acierte, hasta la ultima posicion del bloque.
    Tokens extra del paso = largo de esa racha. Contexto: lo emitido del pedido
    hasta el paso anterior mas lo aceptado en este. Ademas ``par_topN``: las N
    continuaciones mas frecuentes de la palabra anterior (pares con conteo que
    decae, ``_pares_cont``) que no sean la rechazada, una rama por cada una (N + 1
    ramas en total); la racha sigue con la continuacion mas frecuente del par.
    Nacer en todas las posiciones
    no suma: en una posicion aceptada la alternativa es distinta de la palabra
    aceptada, que es la emitida, y nunca coincide."""
    c = _corrida(a)
    lote = c.lote(("meta", "emit", "borr", "h5"))
    m = lote.meta
    P = c.posiciones
    ped = m["pedido"].astype(np.int64)
    cab = Rp.cabeza_de(c, Rp.argumentos([str(c.ruta)]))
    orden = np.lexsort((m["paso"], m["pedido"]))
    na_ = m["n_acept"].astype(np.int64)
    np_ = m["n_prop"].astype(np.int64)
    es_rech = (np_ > 0) & (na_ < np_) & (ped >= 0)
    cand_r = np.flatnonzero(es_rech)
    if a.muestra and len(cand_r) > a.muestra:
        cand_r = np.sort(np.random.default_rng(a.semilla).choice(
            cand_r, a.muestra, replace=False))
    elegida = np.zeros(len(m), bool)
    elegida[cand_r] = True
    textos: dict[int, list[int]] = {}
    inicio: dict[int, int] = {}
    for p_ in np.unique(ped):
        if p_ < 0:
            continue
        texto: list[int] = []
        for f in orden[ped[orden] == p_]:
            inicio[int(f)] = len(texto)
            ne = int(m["n_emit"][f])
            texto += [int(y) for y in lote["emit"][f, :ne] if y >= 0]
        textos[int(p_)] = texto
    # la palabra de la ventana con mayor logit en la posicion del rechazo
    t0 = time.time()
    vmax: dict[tuple[int, int], int] = {}
    for i in range(0, len(cand_r), 256):
        ff = cand_r[i:i + 256]
        lg = cab.logits(lote["h5"][ff, na_[ff]]).float().numpy()
        for f, fila in zip(ff, lg):
            f = int(f)
            ctx_ = textos[int(ped[f])][:inicio[f] + int(na_[f])]
            for W in (128, 512):
                ids = np.unique(np.asarray(ctx_[-W:], np.int64))
                ids = ids[ids != int(lote["borr"][f, na_[f]])]
                vmax[f, W] = int(ids[np.argmax(fila[ids])]) if len(ids) else -1
        if i // 256 % 20 == 0:
            _fila(f"rama: logits {i + len(ff)}/{len(cand_r)} rechazos "
                  f"({time.time() - t0:.0f} s)")
    acum: dict = {}
    pasos = {}

    def sumar(clave, x):
        acum.setdefault(clave, [0, 0.0])
        acum[clave][0] += 1
        acum[clave][1] += float(x)

    for p_ in np.unique(ped):
        if p_ < 0:
            continue
        texto = textos[int(p_)]
        ta = np.asarray(texto, np.int64)
        for f in orden[ped[orden] == p_]:
            f = int(f)
            tn = TRAMOS[int(m["tramo"][f])]
            if np_[f] > 0:
                pasos[tn] = pasos.get(tn, 0) + 1
            if not elegida[f]:
                continue
            j = int(na_[f])
            i0 = inicio[f]
            x = int(lote["emit"][f, j])
            if x < 0:
                continue
            ctx_ = texto[:i0 + j]          # emitido antes + aceptado en este paso
            rech = int(lote["borr"][f, j])
            props: dict = {}
            for W in (128, 512):
                props[f"ngrama_w{W}"] = ([_ngrama(ctx_[-W:])], lambda k, W=W, t_=texto:
                                         _ngrama(t_[max(0, k - W):k]))
                props[f"ventana_max_w{W}"] = ([vmax[f, W]], props[f"ngrama_w{W}"][1])
            cont = _pares_cont(ta, i0 + j)
            cont = cont[cont != rech]
            for n_ in (1, 2, 3):
                props[f"par_top{n_}"] = (list(cont[:n_]) or [-1],
                                         lambda k, ta=ta: _par_top1(ta, k))
            for nom, (ws_, sigue) in props.items():
                acierta = x in ws_
                racha = 0
                if acierta:
                    racha = 1
                    k = i0 + j + 1
                    while j + racha < P and k < len(texto):
                        if sigue(k) != texto[k]:
                            break
                        racha += 1
                        k += 1
                for pos in ("todas", f"p{j}"):
                    base = (tn, nom, pos)
                    sumar((*base, "acierta"), acierta)
                    sumar((*base, "extra"), racha)
                    sumar((*base, "no_propone"), ws_[0] < 0)
    res: dict = {"aviso": "techo por coincidencia de palabras; no es la regla de "
                 "rechazo con varios borradores e ignora el costo de verificar el "
                 "doble de tokens; la captura no tiene la entrada, solo lo generado",
                 "rechazos_medidos": int(len(cand_r)), "pasos": pasos}
    for k_, (n, s) in sorted(acum.items()):
        res["/".join(k_)] = {"n": n, "media": s / n if n else None}
    tot_r = {tn: int((es_rech & (m["tramo"] == t)).sum())
             for t, tn in enumerate(TRAMOS)}
    for (tn, var, pos, que), (n, s) in sorted(acum.items()):
        if pos != "todas" or que == "no_propone":
            continue
        txt = f"rama {tn} {var}: {que} {s / n:.4f} por rechazo ({n} medidos)"
        if que == "extra" and pasos.get(tn):
            por_paso = s / n * tot_r[tn] / pasos[tn]
            res[f"{tn}/{var}/extra_por_paso"] = por_paso
            txt += (f"; techo de tokens extra por paso {por_paso:.4f} "
                    f"({tot_r[tn]} rechazos en {pasos[tn]} pasos)")
        _fila(txt)
    return res


def adaptador(a) -> dict:
    from vivo import cabeza as C

    c = _corrida(a)
    P = c.posiciones
    lote = c.lote()
    _separar_pedidos(a, lote)
    m = lote.meta
    cab = Rp.cabeza_de(c, Rp.argumentos([str(c.ruta)]))
    anc = C.anclas(m, lote["emit"])
    prim = _entrena(a, lote)
    ent_i, pru_i = np.flatnonzero(prim), np.flatnonzero(~prim)
    v_ent = _ventana(lote.tomar(ent_i), anc[ent_i])
    v_pru = _ventana(lote.tomar(pru_i), anc[pru_i])
    del lote  # quedan las dos partes (h5 bf16: ~29 KB por fila con P = 7)
    extra = ""
    if a.extra:
        c2 = leer.Corrida(a.extra)
        if c2.posiciones != P:
            raise SystemExit(f"--extra: P {c2.posiciones} != {P}")
        l2 = c2.lote()
        an2 = C.anclas(l2.meta, l2["emit"])
        l2.datos["meta"] = l2.meta.copy()
        l2.datos["meta"]["pedido"] = np.where(l2.meta["pedido"] >= 0,
                                              l2.meta["pedido"] + 1_000_000, -1)
        v_ent = _ventana(leer.Lote.juntar([v_ent.lote, l2]),
                         np.concatenate([v_ent.anclas, an2]))
        extra = f" + {c2.ruta.name} entera ({len(l2)} filas)"
        del l2
    me = v_ent.lote.meta
    _fila(f"adaptador {c.ruta.name}: entrena {len(ent_i)} filas ({_partes_txt(a)[0]})"
          f"{extra}, juzga {len(pru_i)} ({_partes_txt(a)[1]}); "
          f"pasos {a.pasos} "
          f"en {a.tandas} tandas, rangos {a.rangos}; filas de entrenamiento por tramo "
          + ", ".join(f"{tn} {int(((me['tramo'] == t) & (me['grupo'] == 0)).sum())}"
                      for t, tn in enumerate(TRAMOS)))
    salida = c.ruta / "reproducciones" / a.nombre
    ctx = Rp.Contexto(v_pru.lote, a.tau_orden, cab, "reducido", anclas_=v_pru.anclas)
    ctx.tau_base = getattr(a, "tau_base", None)
    ctx.combo = getattr(a, "combo", None)
    ctx.tau_registrada = bool(getattr(a, "fragmentos_juicio", None))
    pref = f"{a.objetivo}_" if getattr(a, "objetivo", None) else ""
    res: dict = {"entrena": int(len(v_ent.lote)), "juzga": int(len(pru_i)),
                 "configuraciones": {}}
    mejor = {}
    ctx_e = Rp.Contexto(v_ent.lote, a.tau_orden, anclas_=v_ent.anclas)
    for r in [int(x) for x in a.rangos.split(",")]:
        alg, seg = _entrenar(a, v_ent, cab, salida, r, P, f"{pref}rango{r}")
        for t, tn in enumerate(TRAMOS):
            tr = alg._t.get(t)
            ev = [p for p in alg.publicadas if p["tramo"] == tn]
            p = ev[-1] if ev else None
            e, v_, s_ = alg._datos(v_ent, ctx_e, t)
            out = {"rango": r, "segundos": seg, "pasos": tr.pasos if tr else 0,
                   "filas": {"entrena": len(e), "validacion": len(v_),
                             "apartados": len(s_)},
                   "curva": tr.curva if tr else [],
                   "validacion": p.get("validacion") if p else None,
                   "publicada": bool(p and p.get("publicada")),
                   "motivo": (p or {}).get("motivo") or (
                       None if p else "sin entrenar: " + "; ".join(
                           x for x in (
                               f"filas de entrenamiento {len(e)} < {alg.min_filas}"
                               if len(e) < alg.min_filas else "",
                               f"filas de validacion {len(v_)} < "
                               f"{alg.min_validacion} (reparto por hash de pedido)"
                               if len(v_) < alg.min_validacion else "") if x))}
            # se juzga tambien la que la regla no propuso (diagnostico: la misma
            # capa que habria salido, ya acercada), marcada como no propuesta
            cand = (leer_capa(p["archivo"]) if out["publicada"] else
                    tr.candidata if tr is not None and p else None)
            if cand is not None:
                A, B_ = cand
                out["juicio"] = _juzgar(alg, t, ctx, v_pru, A, B_, alg.gradas,
                                        a.descomponer)
                vn = p["validacion"]["nueva"]
                if tn not in mejor or vn < mejor[tn][0]:
                    mejor[tn] = (vn, r, A, B_, alg)
            res["configuraciones"][f"rango{r}/{tn}"] = out
            curva = ", ".join(f"{k}:{x:.4f}" for k, x in out["curva"][::max(
                1, len(out["curva"]) // 8)])
            _fila(f"adaptador rango {r} {tn}: {out['pasos']} pasos en {seg:.0f} s, "
                  f"filas {out['filas']}, validacion {out['validacion']}, curva "
                  f"[{curva}]; " + ("" if out["publicada"] else
                                    f"NO propuesta: {out['motivo']}; ")
                  + ((f"juicio en {_partes_txt(a)[1]}"
                      + ("" if out["publicada"] else " (de la no propuesta)")
                      + ": " + _fmt_juicio(out["juicio"])) if "juicio" in out
                     else ""))
    barajadas: dict = {}
    if a.controles:
        for tn, (_vn, r, A, B_, alg) in mejor.items():
            t = TRAMOS.index(tn)
            j = _juzgar(alg, t, ctx, v_pru, A, np.zeros_like(B_), alg.gradas, False)
            res["configuraciones"][f"nula/{tn}"] = j
            _fila(f"adaptador control capa nula (B = 0, tiene que dar 0) {tn}: "
                  + _fmt_juicio(j))
            fs = np.flatnonzero((v_pru.lote.meta["tramo"] == t)
                                & (v_pru.lote.meta["grupo"] == 0))[:2000]
            A2, B2 = _capa_aleatoria(A, B_, v_pru.lote["h5"][fs], a.semilla)
            j = _juzgar(alg, t, ctx, v_pru, A2, B2, alg.gradas, False)
            res["configuraciones"][f"aleatoria/{tn}"] = j
            _fila(f"adaptador control capa al azar (rango {r}, misma norma) {tn}: "
                  + _fmt_juicio(j))
            if r not in barajadas:  # una por rango: entrena todos los tramos
                mt = v_ent.lote.meta
                grupos = [np.flatnonzero(mt["tramo"] == t_) for t_ in range(NT)]
                vb = _ventana(_barajar(v_ent.lote, grupos, a.semilla), v_ent.anclas)
                barajadas[r] = _entrenar(a, vb, cab, salida, r, P,
                                         f"{pref}barajada{r}")[0]
                del vb
            alb = barajadas[r]
            ev = [p for p in alb.publicadas if p["tramo"] == tn]
            p = ev[-1] if ev else None
            out = {"validacion": p.get("validacion") if p else None,
                   "publicada": bool(p and p.get("publicada")),
                   "motivo": (p or {}).get("motivo")}
            trb = alb._t.get(t)
            cb = (leer_capa(p["archivo"]) if out["publicada"] else
                  trb.candidata if trb is not None and p else None)
            if cb is not None:
                out["juicio"] = _juzgar(alb, t, ctx, v_pru, *cb, alb.gradas, False)
            res["configuraciones"][f"barajada/{tn}"] = out
            _fila(f"adaptador control etiquetas barajadas (rango {r}) {tn}: "
                  f"validacion {out['validacion']}; "
                  + ("" if out["publicada"] else f"NO propuesta: {out['motivo']}; ")
                  + (_fmt_juicio(out["juicio"]) if "juicio" in out else ""))
    res["mejor_por_validacion"] = {tn: {"rango": x[1], "validacion": x[0]}
                                   for tn, x in mejor.items()}
    _fila(f"adaptador mejor por validacion {res['mejor_por_validacion']}")
    return res


def juzgar(a) -> dict:
    """Capas guardadas contra sin capa en el 30 % final (tramo ``--tramo``), con el
    conjunto de candidatos fijo, mas dos controles: la capa nula (B = 0: h' = h
    exacto, tiene que dar 0) y una al azar con la norma de la primera."""
    from types import SimpleNamespace

    from vivo import cabeza as C

    c = _corrida(a)
    lote = c.lote()
    _separar_pedidos(a, lote)
    m = lote.meta
    cab = Rp.cabeza_de(c, Rp.argumentos([str(c.ruta)]))
    anc = C.anclas(m, lote["emit"])
    pru_i = np.flatnonzero(~_entrena(a, lote))
    v_pru = _ventana(lote.tomar(pru_i), anc[pru_i])
    del lote
    ctx = Rp.Contexto(v_pru.lote, a.tau_orden, cab, "reducido", anclas_=v_pru.anclas)
    ctx.conjunto = a.conjunto
    t = TRAMOS.index(a.tramo)
    capas = {}
    for x in a.capa or []:
        nom, ruta = x.split("=", 1)
        capas[nom] = leer_capa(ruta)
    if not capas:
        raise SystemExit("juzgar pide --capa NOMBRE=ARCHIVO")
    A0, B0 = next(iter(capas.values()))
    mp = v_pru.lote.meta
    fs = np.flatnonzero((mp["tramo"] == t) & (mp["grupo"] == 0))[:2000]
    pruebas = {"nula (B = 0)": (A0, np.zeros_like(B0)),
               "azar (norma de " + next(iter(capas)) + ")": _capa_aleatoria(
                   A0, B0, v_pru.lote["h5"][fs], a.semilla)}
    pruebas.update(capas)
    _fila(f"juzgar {c.ruta.name} {a.tramo}: {len(pru_i)} filas del ultimo "
          f"{1 - a.entrenar:.0%} del tiempo de cada tramo; conjunto {a.conjunto}; "
          f"capas {list(pruebas)}")
    if a.fidelidad:
        fid = Rp.fidelidad(ctx, a.fidelidad, a.semilla)
        _fila(f"juzgar causa de candidatos distintos (h5 sin capa, vocabulario "
              f"completo): {fid.get('causa_candidatos')}; "
              f"cand_desde_h5 {fid.get('cand_desde_h5')}")
    alg = SimpleNamespace(mc=a.mc, semilla=a.semilla)
    res: dict = {"conjunto": a.conjunto, "juicios": {}}
    for nom, (A, B_) in pruebas.items():
        t0 = time.time()
        j = _juzgar(alg, t, ctx, v_pru, A, B_, [float(x) for x in a.gradas.split(",")],
                    False)
        res["juicios"][nom] = j
        _fila(f"juzgar {nom}: {_fmt_juicio(j)} ({time.time() - t0:.0f} s)")
    return res


def texto_modo(a) -> dict:
    """Evaluador condicionado al texto emitido (``vivo/texto.py``): sin cambios
    contra lo real por tramo y posicion (reglas token a token y ``block``), y las
    capas de ``--capa`` (mas la nula y una al azar) contra sin cambios."""
    from vivo import cabeza as C
    from vivo import texto as T

    c = _corrida(a)
    P = c.posiciones
    lote = c.lote() if a.capa else c.lote(Rp.SIN_H5)
    m = lote.meta
    cab = Rp.cabeza_de(c, Rp.argumentos([str(c.ruta)])) if a.capa else None
    anc = C.anclas(m, lote["emit"])
    ctx = Rp.Contexto(lote, a.tau_orden, cab, "reducido", anclas_=anc)
    ctx.conjunto = a.conjunto
    ped = m["pedido"].astype(np.int64)
    t0 = time.time()
    xt = T.texto(ctx)
    fuentes = _fila_fuentes(ctx, "texto")
    vivo = (m["grupo"] == 0) & ctx.valido & (m["pedido"] >= 0)
    r0 = T.evaluar(ctx, None, vivo, xt)
    real = np.stack([(m["n_acept"] > j) for j in range(P)], 1).astype(np.float64)
    n = m["n_prop"].astype(np.int64)
    dentro = np.arange(P)[None] < n[:, None]
    completa = ~np.isnan(r0["block"]).any(1)
    res: dict = {"filas": int(vivo.sum()), "cobertura": {}, "sin_cambios": {},
                 "fuentes": fuentes}
    for t, tn in enumerate(TRAMOS):
        s = vivo & (m["tramo"] == t)
        if not s.any():
            continue
        sc = s & completa
        res["cobertura"][tn] = {"filas": int(s.sum()), "completas": int(sc.sum()),
                                "fin_de_pedido": int((s & ~completa
                                                      & xt[2]).sum())}
        d = {}
        for regla in ("token", "block"):
            est = np.where(dentro, r0[regla], 0.0)[sc]
            d[regla] = {
                "total": Rp.dif_pareada(est.sum(1), real[sc].sum(1), ped[sc]),
                "por_posicion": [round(float(est[:, j].mean() - real[sc, j].mean()),
                                       4) for j in range(P)]}
        d["real_por_posicion"] = [round(float(real[sc, j].mean()), 4)
                                  for j in range(P)]
        res["sin_cambios"][tn] = d
        _fila(f"texto sin cambios {tn}: {int(sc.sum())}/{int(s.sum())} filas con "
              f"texto completo; real {real[sc].sum(1).mean():.4f} "
              f"{d['real_por_posicion']}; block "
              f"{d['block']['total']['media_a']:.4f} dif "
              f"{d['block']['total']['dif']:+.4f} "
              f"[{d['block']['total']['ic95'][0]:+.4f}"
              f", {d['block']['total']['ic95'][1]:+.4f}] por posicion "
              f"{d['block']['por_posicion']}; token a token dif "
              f"{d['token']['total']['dif']:+.4f} por posicion "
              f"{d['token']['por_posicion']}")
    _fila(f"texto info {r0['info']}; {time.time() - t0:.0f} s")
    if not a.capa:
        return res
    t = TRAMOS.index(a.tramo)
    capas = {}
    for x in a.capa:
        nom, ruta = x.split("=", 1)
        capas[nom] = leer_capa(ruta)
    A0, B0 = next(iter(capas.values()))
    fs = np.flatnonzero((m["tramo"] == t) & (m["grupo"] == 0))[:2000]
    pruebas = {"nula (B = 0)": (A0, np.zeros_like(B0)),
               "azar (norma de " + next(iter(capas)) + ")": _capa_aleatoria(
                   A0, B0, lote["h5"][fs], a.semilla)}
    pruebas.update(capas)
    orden = np.argsort(m["t_ns"], kind="stable")
    final = np.zeros(len(m), bool)
    final[orden[int(len(orden) * a.entrenar):]] = True
    sel = vivo & (m["tramo"] == t) & completa & final & (anc >= 0)
    res["capas"] = {}
    for nom, (A, B_) in pruebas.items():
        out = {}
        for al in [float(x) for x in a.gradas.split(",")]:
            e = Estado(P)
            e.pesos[1 + t] = (A, B_)
            e.ranura_tramo[t] = 1 + t
            e.alfa_tramo[t] = al
            r1 = T.evaluar(ctx, e, sel, xt)
            d = {}
            for regla in ("token", "block"):
                v1 = np.where(dentro, r1[regla], 0.0)[sel].sum(1)
                v0 = np.where(dentro, r0[regla], 0.0)[sel].sum(1)
                d[regla] = Rp.dif_pareada(v1, v0, ped[sel])
            d["posiciones"] = r1["info"].get("delta_texto")
            out[f"{al:g}"] = d
        res["capas"][nom] = out
        _fila(f"texto capa {nom} ({a.tramo}, 30 % final, {int(sel.sum())} filas): "
              + "; ".join(f"alfa {k} block {d['block']['dif']:+.4f} "
                          f"[{d['block']['ic95'][0]:+.4f}, "
                          f"{d['block']['ic95'][1]:+.4f}]"
                          f" token {d['token']['dif']:+.4f} pos {d['posiciones']}"
                          for k, d in out.items()))
    return res


def posicion0(a) -> dict:
    """Diagnostico de la posicion 0 sin cambios (sin prefijo ni cadena: las dos
    reglas coinciden): con x* el emitido, a = min(1, q(x*) / p(x*)) contra la
    aceptacion real (``n_acept >= 1``). Calibracion por tramos de a y cortes por
    tramo, grupo, cola de p conocida, penalizacion activa, greedy, ``n_prop`` y
    perfil de muestreo (nada que dependa del resultado, como emitido = propuesto)."""
    from vivo import cabeza as C
    from vivo import texto as T

    c = _corrida(a)
    lote = c.lote(Rp.SIN_H5)
    m = lote.meta
    ctx = Rp.Contexto(lote, a.tau_orden, None, "reducido",
                      anclas_=C.anclas(m, lote["emit"]))
    t0 = time.time()
    xt = T.texto(ctx)
    fuentes = _fila_fuentes(ctx, "posicion0")
    base = ctx.valido & (m["pedido"] >= 0)
    r0 = T.evaluar(ctx, None, base, xt)
    av = r0["token"][:, 0]
    sel = base & ~np.isnan(av)
    acc = (m["n_acept"] >= 1).astype(np.float64)
    ped = m["pedido"].astype(np.int64)
    x0 = xt[0][:, 0]
    igual = x0 == lote["borr"][:, 0]
    cola = ctx.obj.cola_conocida[:, 0]
    res: dict = {"filas": int(base.sum()), "con_a": int(sel.sum()), "fuentes": fuentes,
                 "sin_p_del_emitido": int((base & np.isnan(av)).sum()),
                 "info": r0["info"]}

    def corte(nombre: str, s: np.ndarray) -> dict:
        s = s & sel
        if not s.any():
            return {"n": 0}
        d = Rp.dif_pareada(av[s], acc[s], ped[s])
        out = {"n": int(s.sum()), "a": round(d["media_a"], 4),
               "real": round(d["media_b"], 4), "dif": round(d["dif"], 4),
               "ic95": [round(v, 4) for v in d["ic95"]]}
        _fila(f"posicion0 {nombre}: n {out['n']} a {out['a']:.4f} real "
              f"{out['real']:.4f} dif {out['dif']:+.4f} {out['ic95']}")
        return out

    res["todas"] = corte("todas", sel)
    bordes = np.r_[np.linspace(0, 0.9, 10), 1.0 - 1e-9]
    res["calibracion"] = {}
    for lo, hi in zip(bordes[:-1], bordes[1:]):
        res["calibracion"][f"[{lo:.1f},{hi:.2f})"] = corte(
            f"calibracion a en [{lo:.1f}, {hi:.2f})", (av >= lo) & (av < hi))
    res["calibracion"]["a=1"] = corte("calibracion a = 1", av >= 1.0 - 1e-9)
    cortes = {f"tramo {tn}": m["tramo"] == t for t, tn in enumerate(TRAMOS)}
    cortes.update({"grupo vivo": m["grupo"] == 0, "grupo control": m["grupo"] == 1,
                   "cola de p conocida": cola, "cola de p desconocida": ~cola,
                   "penalizacion activa": ctx.penal.activa,
                   "sin penalizacion": ~ctx.penal.activa,
                   "greedy": ctx.greedy, "con temperatura": ~ctx.greedy,
                   "n_prop = 1": m["n_prop"] == 1, "n_prop > 1": m["n_prop"] > 1})
    res["cortes"] = {k: corte(k, s) for k, s in cortes.items()}
    # consistencia: aceptado implica emitido = propuesto en la posicion 0
    res["aceptado_y_distinto"] = int((sel & (acc > 0) & ~igual).sum())
    res["rechazado_e_igual"] = int((sel & (acc == 0) & igual).sum())
    _fila(f"posicion0 consistencia: aceptado con emitido != propuesto "
          f"{res['aceptado_y_distinto']}; rechazado con emitido = propuesto "
          f"{res['rechazado_e_igual']} (con block puede pasar si p >= q en x)")
    claves = ("temp", "top_k", "top_p", "min_p", "rep", "frec", "pres")
    perfil = np.stack([np.round(m[k].astype(np.float64), 4) for k in claves], 1)
    uniq, inv, cnt = np.unique(perfil[sel], axis=0, return_inverse=True,
                               return_counts=True)
    res["perfiles"] = []
    idx_sel = np.flatnonzero(sel)
    for u in np.argsort(-cnt)[:8]:
        s = np.zeros(len(m), bool)
        s[idx_sel[inv.ravel() == u]] = True
        nom = ", ".join(f"{k} {v:g}" for k, v in zip(claves, uniq[u]))
        res["perfiles"].append({"perfil": dict(zip(claves, uniq[u].tolist())),
                                **corte(f"perfil {nom}", s)})
    for g, gn in ((0, "vivo"), (1, "control")):
        s = sel & (m["grupo"] == g)
        res[f"actuadores_{gn}"] = {
            "tau": np.unique(m["tau"][s]).round(4).tolist(),
            "alfa": np.unique(m["alfa"][s]).round(4).tolist(),
            "ranura": np.unique(m["ranura"][s]).tolist()}
        _fila(f"posicion0 actuadores registrados grupo {gn}: "
              f"{res[f'actuadores_{gn}']}")
    res["contraejemplos"] = _contraejemplos(ctx, lote, sel, av, acc, xt, a.listar)
    _fila(f"posicion0 {res['con_a']}/{res['filas']} filas con a; sin p del emitido "
          f"{res['sin_p_del_emitido']}; {time.time() - t0:.0f} s")
    return res


def _contraejemplos(ctx, lote, sel, av, acc, xt, n: int) -> dict:
    """Filas con a = 1 (q(x*) >= p(x*) con nuestros numeros) que el servidor
    rechazo: x* salio del remuestreo max(p - q, 0), asi que ahi el servidor tenia
    p(x*) > q(x*). Las primeras ``n`` con todo lo que tenemos de la posicion 0."""
    from vivo import borrador as B

    m = ctx.meta
    malas = np.flatnonzero(sel & (av >= 1.0 - 1e-9) & (acc == 0))
    filas = []
    for f in malas[:n]:
        x = int(xt[0][f, 0])
        T = float(m["temp"][f])
        cand = lote["cand"][f, 0].astype(np.int64)
        punt = lote["punt"][f, 0].astype(np.float64)
        lq = B.log_softmax(punt / (T if T else 1.0))
        k = np.flatnonzero(cand == x)
        b0 = int(lote["borr"][f, 0])
        kb = np.flatnonzero(cand == b0)
        ids = ctx.obj.ids[f, 0]
        p = ctx.obj.p[f, 0]
        lg = lote["obj_logits"][f, 0].astype(np.float64)
        ko = np.flatnonzero(ids == x)
        kbo = np.flatnonzero(ids == b0)
        fl, cu = ctx.penal.base(np.array([f]), np.array([[x, b0]]))
        lse16 = float(np.log(np.exp(lg / (T or 1.0) - (lg / (T or 1.0)).max()).sum())
                      + (lg / (T or 1.0)).max())
        d = {
            "origen": lote.origen[f].tolist(), "pedido": int(m["pedido"][f]),
            "paso": int(m["paso"][f]), "tramo": TRAMOS[int(m["tramo"][f])],
            "grupo": int(m["grupo"][f]),
            "muestreo": {k_: round(float(m[k_][f]), 4) for k_ in
                         ("temp", "top_k", "top_p", "min_p", "rep", "frec", "pres")},
            "n_prop": int(m["n_prop"][f]), "n_acept": int(m["n_acept"][f]),
            "n_emit": int(m["n_emit"][f]),
            "emit": lote["emit"][f].tolist(), "borr": lote["borr"][f].tolist(),
            "x*": x, "x*_en_candidatos": int(len(k)),
            "q(x*)": round(float(np.exp(lq[k[0]])), 5) if len(k) else 0.0,
            "p(x*)": round(float(p[ko[0]]), 5) if len(ko) else None,
            "logit(x*)": round(float(lg[ko[0]]), 4) if len(ko) else None,
            "rango_de_x*_en_el_modelo": int(ko[0]) if len(ko) else None,
            "borr0": b0, "q(borr0)": round(float(np.exp(lq[kb[0]])), 5),
            "p(borr0)": round(float(p[kbo[0]]), 5) if len(kbo) else 0.0,
            "candidatos_repetidos": int(len(cand) - len(np.unique(cand))),
            "penal_activa": bool(ctx.penal.activa[f]),
            "penal_x*_borr0": {"marca": fl[0].tolist(), "cuenta": cu[0].tolist()},
            "cola_conocida": bool(ctx.obj.cola_conocida[f, 0]),
            "lse16_tras_T": round(lse16, 4),
            "logits_modelo": [round(float(v), 3) for v in lg],
            "ids_modelo": ids.tolist(),
            "punt": [round(float(v), 3) for v in punt], "cand": cand.tolist(),
            # lo minimo que tiene que valer p del servidor en x* para poder
            # remuestrearlo, con nuestra q
            "p_servidor_minima": round(float(np.exp(lq[k[0]])), 5) if len(k) else 0.0,
        }
        filas.append(d)
        _fila(f"posicion0 contraejemplo {json.dumps(d, ensure_ascii=False)}")
    _fila(f"posicion0 contraejemplos: {len(malas)} filas con a = 1 rechazadas; "
          f"listadas {len(filas)}")
    return {"total": int(len(malas)), "filas": filas}


def _fila_fuentes(ctx, modo: str) -> dict:
    f = Rp.fuentes(ctx)
    _fila(f"{modo} fuentes: " + "; ".join(f"{k} {v}" for k, v in f.items()))
    return f


def _h_kernel(c, R, n):
    """h por paso como ``_rejection_kernel`` (block): [F, P] desde c y R
    registrados; ``n`` [F] borradores verificados."""
    F, P = c.shape
    r = np.exp(c)
    den = R + 1.0 - r
    valido = ~np.isnan(R) & ~np.isnan(r)
    with np.errstate(invalid="ignore", divide="ignore"):
        hm = np.where(valido, np.where(den > 0, R / np.where(den > 0, den, 1.0), 1.0),
                      0.0)
    j = np.arange(P)[None]
    ult = np.where(np.isnan(r), 0.0, r)
    return np.where(j < n[:, None] - 1, hm, np.where(j == n[:, None] - 1, ult, 0.0))


def _l_kernel(h, u, n):
    """``accepted_length``: el i + 1 mas grande con u_i <= h_i (i < n), o 0."""
    P = h.shape[1]
    j = np.arange(P)[None]
    ok = (u <= h) & (j < n[:, None])
    return np.where(ok, j + 1, 0).max(1)


def rechazo(a) -> dict:
    """Con c, R y u del kernel registrados (``rch_*``): reproduce cada aceptacion
    de forma determinista con la regla de ``_rejection_kernel`` y cuenta las
    discrepancias contra ``n_acept`` (prueba la regla); compara nuestra c y nuestra R
    (p de ``borrador.objetivo``, q de ``punt``) con las del kernel (prueba p y q) y
    el lse de nuestra q con ``bor_lse`` (prueba q sola)."""
    from vivo import borrador as B

    c = _corrida(a)
    lote = c.lote(Rp.SIN_H5)
    m = lote.meta
    ctx = Rp.Contexto(lote, a.tau_orden)
    fuentes = _fila_fuentes(ctx, "rechazo")
    res: dict = {"fuentes": fuentes}
    d = lote.datos
    if not all(k in d for k in ("rch_c", "rch_r", "rch_u")):
        _fila("rechazo: la corrida no tiene rch_c, rch_r, rch_u; nada que reproducir")
        return res
    t0 = time.time()
    n = m["n_prop"].astype(np.int64)
    greedy = m["temp"] == 0
    sel = (n > 0) & ~greedy
    # filas sin lo del kernel (nan en c): afuera, contadas
    dentro0 = np.arange(d["rch_c"].shape[1])[None] < n[:, None]
    sin_rch = sel & (np.isnan(d["rch_c"]) & dentro0).any(1)
    res["sin_rch"] = int(sin_rch.sum())
    sel &= ~sin_rch
    cK = d["rch_c"].astype(np.float64)[sel]
    RK = d["rch_r"].astype(np.float64)[sel]
    uK = d["rch_u"].astype(np.float64)[sel]
    ns = n[sel]
    largo = _l_kernel(_h_kernel(cK, RK, ns), uK, ns)
    real = m["n_acept"][sel].astype(np.int64)
    malas = np.flatnonzero(largo != real)
    filas_sel = np.flatnonzero(sel)
    res["regla"] = {"filas": int(sel.sum()), "greedy_fuera": int((greedy & (n > 0))
                                                                 .sum()),
                    "discrepancias": int(len(malas)),
                    "ejemplos": [{"origen": lote.origen[filas_sel[i]].tolist(),
                                  "largo": int(largo[i]), "n_acept": int(real[i])}
                                 for i in malas[:5]]}
    _fila(f"rechazo regla: con c, R y u del kernel, L = n_acept en "
          f"{len(largo) - len(malas)}/{len(largo)} filas; discrepancias {len(malas)} "
          f"{res['regla']['ejemplos']}; greedy fuera {res['regla']['greedy_fuera']}; "
          f"sin rch_* (afuera) {res['sin_rch']}")
    # nuestra c y nuestra R (las del reproductor, sin cambios)
    P = lote["borr"].shape[1]
    filas = filas_sel
    x = lote["borr"][filas].astype(np.int64)
    T = m["temp"][filas].astype(np.float64)[:, None, None]
    s = lote["punt"][filas].astype(np.float64) / T
    lq = B.log_softmax(s)
    cand = lote["cand"][filas].astype(np.int64)
    pid, pp = ctx.obj.ids[filas], ctx.obj.p[filas]
    lpx = np.full((len(filas), P), -np.inf)
    lqx = np.full((len(filas), P), -np.inf)
    for j in range(P):
        i, hay = B._busca(pid[:, j], x[:, j])
        pv = np.where(hay, np.take_along_axis(pp[:, j], i[:, None], 1)[:, 0], 0.0)
        with np.errstate(divide="ignore"):
            lpx[:, j] = np.log(pv)
        i2, hay2 = B._busca(cand[:, j], x[:, j])
        lqx[:, j] = np.where(hay2, np.take_along_axis(lq[:, j], i2[:, None], 1)[:, 0],
                             -np.inf)
    cO = np.zeros((len(filas), P))
    cc = np.zeros(len(filas))
    with np.errstate(invalid="ignore"):
        for j in range(P):
            dd = lpx[:, j] - lqx[:, j]
            cc = np.where(np.isnan(dd), -np.inf, np.minimum(cc + dd, 0.0))
            cO[:, j] = cc
    RO = np.full((len(filas), P), np.nan)
    q = np.exp(lq)
    for j in range(P - 1):
        eq = cand[:, j + 1, :, None] == pid[:, j + 1, None, :]
        pq = (eq * pp[:, j + 1, None, :]).sum(-1)
        rr = np.exp(cO[:, j])[:, None]
        RO[:, j] = (np.maximum(rr * pq - q[:, j + 1], 0).sum(-1)
                    + rr[:, 0] * (1 - pq.sum(-1)))
    dentro = np.arange(P)[None] < ns[:, None]
    dentroR = np.arange(P)[None] < ns[:, None] - 1

    def comparar(nombre, ours, kern, msk, tol):
        both = msk & np.isfinite(ours) & np.isfinite(kern)
        solo = msk & (np.isfinite(ours) != np.isfinite(kern))
        # solo donde las dos son finitas (fuera hay -inf o NaN: inf - inf avisa)
        d_ = np.abs(np.where(both, ours, 0.0) - np.where(both, kern, 0.0))
        dif = d_[both]
        malas_ = ((d_ > tol) & both) | solo
        out = {"comparadas": int(both.sum()),
               "max_dif": float(dif.max()) if dif.size else None,
               "filas_con_dif": int(((d_ > tol) & both).any(1).sum()
                                    + solo.any(1).sum()),
               "finita_en_una_sola": int(solo.sum()), "tolerancia": tol,
               "origen": [_origen_fila(lote, filas[i], np.flatnonzero(malas_[i]),
                                       ours[i], kern[i])
                          for i in np.flatnonzero(malas_.any(1))[:5]]}
        _fila(f"rechazo {nombre} nuestra contra kernel: " + str(
            {k: v for k, v in out.items() if k != "origen"}))
        for o in out["origen"]:
            _fila(f"rechazo {nombre} fila con diferencia: {o}")
        return out

    res["c"] = comparar("c", cO, cK, dentro, 1e-4)
    res["R"] = comparar("R", RO, RK, dentroR, 1e-4)
    if "bor_lse" in d:
        fin = np.isfinite(s)
        mx = np.where(fin, s, -np.inf).max(-1, keepdims=True)
        lse = mx[..., 0] + np.log(np.where(fin, np.exp(s - mx), 0.0).sum(-1))
        res["lse_q"] = comparar("lse de q", lse, d["bor_lse"].astype(np.float64)[sel],
                                dentro, 1e-4)
    # con nuestra c y R y el u del kernel: cuantas aceptaciones cambian
    largo2 = _l_kernel(_h_kernel(cO, RO, ns), uK, ns)
    res["con_nuestra_c_y_R"] = {"discrepancias": int((largo2 != real).sum()),
                                "aceptados_nuestros": float(largo2.mean()),
                                "aceptados_reales": float(real.mean())}
    _fila(f"rechazo con nuestra c y R y el u del kernel: discrepancias "
          f"{res['con_nuestra_c_y_R']['discrepancias']}/{len(largo2)}; aceptados "
          f"{largo2.mean():.4f} contra {real.mean():.4f} reales; "
          f"{time.time() - t0:.0f} s")
    return res


def _origen_fila(lote, f: int, pos: np.ndarray, ours, kern) -> dict:
    """De donde sale una fila con diferencia en ``rechazo``: fragmento e indice,
    pedido, tramo, grupo, posiciones, T, min_p del pedido, multiplicador, tau y
    cuantos candidatos finitos quedan en ``punt`` en cada posicion."""
    m = lote.meta
    punt = lote["punt"][f]
    return {"fragmento": int(lote.origen[f, 0]), "indice": int(lote.origen[f, 1]),
            "pedido": int(m["pedido"][f]), "tramo": TRAMOS[int(m["tramo"][f])],
            "grupo": int(m["grupo"][f]), "posiciones": pos.tolist(),
            "n_prop": int(m["n_prop"][f]), "n_acept": int(m["n_acept"][f]),
            "T": float(m["temp"][f]), "min_p": float(m["min_p"][f]),
            "top_k": int(m["top_k"][f]), "top_p": float(m["top_p"][f]),
            "minp_m": lote.minp_m([f])[0][pos].tolist(),
            "tau": m["tau"][f][pos].astype(float).round(4).tolist(),
            "finitos_en_punt": np.isfinite(punt[pos]).sum(-1).tolist(),
            "nuestra": np.asarray(ours)[pos].astype(float).round(4).tolist(),
            "kernel": np.asarray(kern)[pos].astype(float).round(4).tolist()}


def aproximaciones(a) -> dict:
    """Cuanto sesgo mete cada aproximacion, sobre una corrida con todo registrado
    (sintetica: ``--generar FILAS`` la crea en CORRIDA). Con todo exacto el
    autocontrol, el evaluador del texto emitido (``block`` y token a token) y la
    posicion 0 tienen que contener lo real; despues se quita de a uno lo
    registrado (p del emitido, p en los candidatos, penalizaciones) y al final
    todo, y se mide cada diferencia."""
    from vivo import cabeza as C
    from vivo import sintetica
    from vivo import texto as T

    if a.generar:
        sintetica.generar(pathlib.Path(a.corrida), filas=a.generar, pedidos=8,
                          frag_filas=4000, posiciones=7, largo_medio=50,
                          semilla=a.semilla)
    c = _corrida(a)
    todo = c.lote(Rp.SIN_H5)
    m = todo.meta
    ped = m["pedido"].astype(np.int64)
    real = m["n_acept"].astype(np.float64)
    P = c.posiciones
    quitar = {"exacto": (),
              "sin p del emitido registrada": ("obj_emit",),
              "sin p en candidatos registrada": ("obj_cand_lp",),
              "sin penalizaciones registradas": ("pen_prompt", "pen_cuenta"),
              "todo reconstruido": leer.OPCIONALES}
    res: dict = {}
    anc = C.anclas(m, todo["emit"])
    for nombre, fuera in quitar.items():
        t0 = time.time()
        lote = leer.Lote({k: v for k, v in todo.datos.items() if k not in fuera},
                         todo.origen)
        ctx = Rp.Contexto(lote, a.tau_orden, anclas_=anc)
        fu = Rp.fuentes(ctx)
        val = ctx.valido & (ped >= 0)
        base = Rp.evaluar_real(ctx)
        auto = Rp.dif_pareada(base.el[val], real[val], ped[val])
        xt = T.texto(ctx)
        r = T.evaluar(ctx, None, val, xt)
        dentro = np.arange(P)[None] < m["n_prop"][:, None]
        ok = val & ~np.isnan(r["block"]).any(1)
        tx = {k: Rp.dif_pareada(np.where(dentro, r[k], 0.0)[ok].sum(1), real[ok],
                                ped[ok]) for k in ("block", "token")}
        a0 = r["token"][:, 0]
        ok0 = val & ~np.isnan(a0)
        p0 = Rp.dif_pareada(a0[ok0], (real[ok0] >= 1).astype(np.float64), ped[ok0])
        fin = val & ~ok & xt[2]
        sinp = val & ~ok & ~xt[2]
        realj = np.stack([real > j for j in range(P)], 1).astype(np.float64)
        por_pos = {k: [round(float(np.where(dentro, r[k], 0.0)[ok][:, j].mean()
                                     - realj[ok][:, j].mean()), 4) for j in range(P)]
                   for k in ("block", "token")}
        tx["por_posicion"] = por_pos
        res[nombre] = {"fuentes": fu, "autocontrol": auto, "texto": tx,
                       "posicion0": p0, "filas": int(val.sum()),
                       "texto_completo": int(ok.sum()), "fuera_fin_de_pedido":
                       int(fin.sum()), "fuera_otras": int(sinp.sum())}

        def f(d):
            return f"{d['dif']:+.4f} [{d['ic95'][0]:+.4f}, {d['ic95'][1]:+.4f}]"

        _fila(f"aproximaciones {nombre}: autocontrol {f(auto)}; texto block "
              f"{f(tx['block'])}, token {f(tx['token'])} ({int(ok.sum())}/"
              f"{int(val.sum())} filas; fuera por fin de pedido {int(fin.sum())}, "
              f"otras {int(sinp.sum())}); posicion0 {f(p0)}; "
              f"{time.time() - t0:.0f} s")
        _fila(f"aproximaciones {nombre} texto por posicion: block {por_pos['block']}"
              f"; token {por_pos['token']}")
    return res


def _media_ic(x: np.ndarray, grupos: np.ndarray) -> tuple[float, float]:
    """Media y error estandar agrupado por ``grupos``."""
    mu = float(x.mean())
    _, inv = np.unique(grupos, return_inverse=True)
    s = np.bincount(inv, weights=x - mu)
    return mu, float(np.sqrt((s ** 2).sum()) / len(x))


def validar(a) -> dict:
    """Valida el juez del texto emitido contra la verdad del generador: dos
    sinteticas con la misma semilla, ``CORRIDA/base`` y ``CORRIDA/oraculo`` (la
    capa oraculo del tramo ``--tramo`` puesta con alfa 1 en el grupo vivo). En
    ``base`` el juez compara, sobre el mismo texto, variante contra sin cambios
    (apareado por fila): capa nula (tiene que dar 0 exacto), al azar de la misma
    norma, barajada (las columnas de B del oraculo permutadas: misma norma, sin
    la direccion) y el oraculo. La verdad del oraculo es la aceptacion real de
    ``oraculo`` menos la de ``base`` en ese tramo y grupo."""
    from vivo import cabeza as C
    from vivo import sintetica
    from vivo import texto as T

    raiz = pathlib.Path(a.corrida)
    t = TRAMOS.index(a.tramo)
    rb, ro = raiz / "base", raiz / "oraculo"
    filas = a.generar or 12000
    kw = {"filas": filas, "pedidos": 8, "frag_filas": 4000, "posiciones": 7,
          "largo_medio": 50, "semilla": a.semilla}
    if not (rb / "ficha.json").is_file():
        sintetica.generar(rb, **kw)
    A, Bo = leer_capa(rb / "sintetica" / f"desvio_{a.tramo}.safetensors")
    if not (ro / "ficha.json").is_file():
        sintetica.generar(ro, capa=(t, A, Bo, 1.0), **kw)
    t0 = time.time()
    c = leer.Corrida(rb)
    P = c.posiciones
    lote = c.lote()
    m = lote.meta
    cab = Rp.cabeza_de(c, Rp.argumentos([str(rb)]))
    anc = C.anclas(m, lote["emit"])
    ctx = Rp.Contexto(lote, a.tau_orden, cab, "reducido", anclas_=anc)
    ped = m["pedido"].astype(np.int64)
    xt = T.texto(ctx)
    vivo = (m["grupo"] == 0) & ctx.valido & (ped >= 0) & (m["tramo"] == t)
    r0 = T.evaluar(ctx, None, vivo, xt)
    completa = ~np.isnan(r0["block"]).any(1)
    sel = vivo & completa & (anc >= 0)
    dentro = np.arange(P)[None] < m["n_prop"][:, None]
    perm = np.random.default_rng(a.semilla + 3).permutation(Bo.shape[1])
    fs = np.flatnonzero(vivo)[:2000]
    pruebas = {"nula (B = 0)": (A, np.zeros_like(Bo)),
               "azar (norma del oraculo)": _capa_aleatoria(A, Bo, lote["h5"][fs],
                                                          a.semilla),
               "barajada (columnas de B permutadas)": (A, Bo[:, perm]),
               "oraculo": (A, Bo)}
    res: dict = {"filas_juzgadas": int(sel.sum()), "fuentes": Rp.fuentes(ctx),
                 "juez": {}}
    for nom, (A_, B_) in pruebas.items():
        e = Estado(P)
        e.pesos[1 + t] = (A_, B_)
        e.ranura_tramo[t] = 1 + t
        e.alfa_tramo[t] = 1.0
        r1 = T.evaluar(ctx, e, sel, xt)
        d = {}
        for regla in ("block", "token"):
            v1 = np.where(dentro, r1[regla], 0.0)[sel].sum(1)
            v0 = np.where(dentro, r0[regla], 0.0)[sel].sum(1)
            d[regla] = Rp.dif_pareada(v1, v0, ped[sel])
            d[regla]["exacto_cero"] = bool(np.array_equal(v1, v0))
        hw = (d["block"]["ic95"][1] - d["block"]["ic95"][0]) / 2
        d["semiancho"] = hw
        res["juez"][nom] = d
        _fila(f"validar juez {nom} ({a.tramo}, {int(sel.sum())} filas): block "
              f"{d['block']['dif']:+.4f} [{d['block']['ic95'][0]:+.4f}, "
              f"{d['block']['ic95'][1]:+.4f}] (semiancho {hw:.4f}"
              f"{', identico' if d['block']['exacto_cero'] else ''}); token "
              f"{d['token']['dif']:+.4f}")
    # verdad: aceptacion real con la capa puesta contra sin ella
    lo = leer.Corrida(ro).meta()
    mo = lo.meta
    so = (mo["grupo"] == 0) & (mo["n_prop"] > 0) & (mo["pedido"] >= 0) & (
        mo["tramo"] == t)
    sb = vivo
    mu_o, se_o = _media_ic(mo["n_acept"][so].astype(np.float64),
                           mo["pedido"][so].astype(np.int64))
    mu_b, se_b = _media_ic(m["n_acept"][sb].astype(np.float64), ped[sb])
    se = float(np.hypot(se_o, se_b))
    verdad = {"oraculo": mu_o, "base": mu_b, "dif": mu_o - mu_b,
              "ic95": [mu_o - mu_b - 1.96 * se, mu_o - mu_b + 1.96 * se],
              "filas_oraculo": int(so.sum()), "filas_base": int(sb.sum())}
    res["verdad"] = verdad
    j = res["juez"]["oraculo"]["block"]
    _fila(f"validar verdad del oraculo ({a.tramo}): aceptados {mu_o:.4f} con la capa "
          f"contra {mu_b:.4f} sin ella, dif {verdad['dif']:+.4f} "
          f"[{verdad['ic95'][0]:+.4f}, {verdad['ic95'][1]:+.4f}]; el juez dice "
          f"{j['dif']:+.4f} [{j['ic95'][0]:+.4f}, {j['ic95'][1]:+.4f}]")
    hw = res["juez"]["azar (norma del oraculo)"]["semiancho"]
    n = int(sel.sum())
    res["filas_para_semiancho_0_01"] = int(np.ceil(n * (hw / 0.01) ** 2))
    _fila(f"validar potencia: semiancho del juez {hw:.4f} con {n} filas de "
          f"{a.tramo} (capa al azar); para un semiancho de 0,01 hacen falta ~"
          f"{res['filas_para_semiancho_0_01']} filas del tramo; "
          f"{time.time() - t0:.0f} s")
    return res


def calibrar(a) -> dict:
    """Curva del juez del texto emitido contra la verdad del generador, por alfa
    de la capa oraculo (``--alfas``), sobre ``RAIZ/base`` (la de ``validar``):
    una sintetica por alfa con la capa puesta (``RAIZ/oraculo_A``), razon
    juez / verdad y semiancho del juez. Descompone la brecha a alfa 1: la verdad
    con el conjunto de candidatos de la base (``RAIZ/oraculo_fijo``, sin
    candidatos nuevos, el del juez) separa lo del conjunto; el resto es de las
    anclas (el juez evalua en los puntos del texto de la base) y de lo demas. Pasa
    el semiancho a minutos de captura con ``--pasos-min`` y ``--frac-tramo``."""
    from vivo import cabeza as C
    from vivo import sintetica
    from vivo import texto as T

    raiz = pathlib.Path(a.corrida)
    t = TRAMOS.index(a.tramo)
    rb = raiz / "base"
    kw = {"filas": a.generar or 12000, "pedidos": 8, "frag_filas": 4000,
          "posiciones": 7, "largo_medio": 50, "semilla": a.semilla}
    if not (rb / "ficha.json").is_file():
        sintetica.generar(rb, **kw)
    A, Bo = leer_capa(rb / "sintetica" / f"desvio_{a.tramo}.safetensors")
    alfas = [float(x) for x in a.alfas.split(",")]
    t0 = time.time()
    c = leer.Corrida(rb)
    P = c.posiciones
    lote = c.lote()
    m = lote.meta
    cab = Rp.cabeza_de(c, Rp.argumentos([str(rb)]))
    anc = C.anclas(m, lote["emit"])
    ctx = Rp.Contexto(lote, a.tau_orden, cab, "reducido", anclas_=anc)
    ped = m["pedido"].astype(np.int64)
    xt = T.texto(ctx)
    vivo = (m["grupo"] == 0) & ctx.valido & (ped >= 0) & (m["tramo"] == t)
    r0 = T.evaluar(ctx, None, vivo, xt)
    sel = vivo & ~np.isnan(r0["block"]).any(1) & (anc >= 0)
    dentro = np.arange(P)[None] < m["n_prop"][:, None]
    v0 = np.where(dentro, r0["block"], 0.0)[sel].sum(1)
    mu_b, se_b = _media_ic(m["n_acept"][vivo].astype(np.float64), ped[vivo])

    def verdad(ruta) -> dict:
        mo = leer.Corrida(ruta).meta().meta
        so = (mo["grupo"] == 0) & (mo["n_prop"] > 0) & (mo["pedido"] >= 0) & (
            mo["tramo"] == t)
        mu, se = _media_ic(mo["n_acept"][so].astype(np.float64),
                           mo["pedido"][so].astype(np.int64))
        s = float(np.hypot(se, se_b))
        return {"dif": mu - mu_b, "ic95": [mu - mu_b - 1.96 * s, mu - mu_b + 1.96 * s],
                "con_capa": mu, "sin_capa": mu_b}

    res: dict = {"filas_juzgadas": int(sel.sum()), "curva": {}}
    for al in alfas:
        ro = raiz / f"oraculo_{al:g}"
        if not (ro / "ficha.json").is_file():
            sintetica.generar(ro, capa=(t, A, Bo, al), **kw)
        e = Estado(P)
        e.pesos[1 + t] = (A, Bo)
        e.ranura_tramo[t] = 1 + t
        e.alfa_tramo[t] = al
        r1 = T.evaluar(ctx, e, sel, xt)
        j = Rp.dif_pareada(np.where(dentro, r1["block"], 0.0)[sel].sum(1), v0,
                           ped[sel])
        v = verdad(ro)
        hw = (j["ic95"][1] - j["ic95"][0]) / 2
        razon = j["dif"] / v["dif"] if v["dif"] else None
        res["curva"][f"{al:g}"] = {"juez": j, "verdad": v, "semiancho": hw,
                                   "razon": razon}
        _fila(f"calibrar alfa {al:g}: juez {j['dif']:+.4f} [{j['ic95'][0]:+.4f}, "
              f"{j['ic95'][1]:+.4f}] (semiancho {hw:.4f}); verdad {v['dif']:+.4f} "
              f"[{v['ic95'][0]:+.4f}, {v['ic95'][1]:+.4f}]; razon juez/verdad "
              f"{razon if razon is None else round(razon, 3)}; "
              f"{time.time() - t0:.0f} s")
    # brecha a alfa 1: conjunto fijo
    rf = raiz / "oraculo_fijo"
    if not (rf / "ficha.json").is_file():
        sintetica.generar(rf, capa=(t, A, Bo, 1.0), capa_fijo=True, **kw)
    vf = verdad(rf)
    c1 = res["curva"].get("1")
    if c1 is not None:
        vt, jz = c1["verdad"]["dif"], c1["juez"]["dif"]
        res["brecha_alfa_1"] = {"verdad": vt, "verdad_conjunto_fijo": vf["dif"],
                                "juez": jz, "por_conjunto": vt - vf["dif"],
                                "resto_anclas_y_demas": vf["dif"] - jz}
        _fila(f"calibrar brecha a alfa 1: verdad {vt:+.4f}; con el conjunto de la "
              f"base {vf['dif']:+.4f} [{vf['ic95'][0]:+.4f}, {vf['ic95'][1]:+.4f}];"
              f" juez {jz:+.4f}. Por el conjunto {vt - vf['dif']:+.4f}; resto "
              f"(anclas y lo demas) {vf['dif'] - jz:+.4f}")
    # potencia: semiancho de los efectos chicos, a minutos de la sesion real
    n = int(sel.sum())
    por_min = a.pasos_min * a.frac_tramo
    res["potencia"] = {}
    for al in alfas:
        x = res["curva"][f"{al:g}"]
        if x["verdad"]["dif"] > 0.2:
            continue
        filas = int(np.ceil(n * (x["semiancho"] / 0.01) ** 2))
        res["potencia"][f"{al:g}"] = {"semiancho": x["semiancho"],
                                     "filas_para_0_01": filas,
                                     "minutos": filas / por_min}
        _fila(f"calibrar potencia alfa {al:g} (verdad {x['verdad']['dif']:+.4f}): "
              f"semiancho {x['semiancho']:.4f} con {n} filas; para +-0,01 ~{filas} "
              f"filas del tramo = {filas / por_min:.1f} min a {a.pasos_min:g} "
              f"pasos/min x {a.frac_tramo:g} (todos los pasos del tramo, sin "
              f"descontar el grupo de control)")
    return res


def real(a) -> dict:
    """Validacion del juez en una corrida real con lo que registra el rechazo: en
    una sola pasada ``rechazo``, ``posicion0`` y ``texto`` sin cambios."""
    return {"rechazo": rechazo(a), "posicion0": posicion0(a),
            "texto": texto_modo(a)}


def _renorm(lq, keep):
    """log q renormalizada sobre ``keep``; donde ``keep`` no quita nada de lo finito,
    la misma ``lq`` (bit a bit)."""
    fin = np.isfinite(lq)
    keep = keep & fin
    keep = np.where(keep.any(-1, keepdims=True), keep, fin)   # nunca vaciar
    x = np.where(keep, lq, -np.inf)
    mx = np.where(np.isfinite(x), x, -np.inf).max(-1, keepdims=True)
    mx = np.where(np.isfinite(mx), mx, 0.0)
    with np.errstate(divide="ignore"):
        lse = mx + np.log(np.exp(x - mx).sum(-1, keepdims=True))
    igual = (keep == fin).all(-1, keepdims=True)
    return np.where(igual, lq, x - lse)


def _aj_minp(pa, f: float):
    """Ajuste de la q final: min_p del pedido por ``f`` contra el maximo de q."""
    def aj(lq, filas):
        mp = np.minimum(pa.min_p[filas].astype(np.float64) * f, 1.0)
        with np.errstate(divide="ignore"):
            corte = np.where(mp > 0, np.log(np.where(mp > 0, mp, 1.0)), -np.inf)
        mx = np.where(np.isfinite(lq), lq, -np.inf).max(-1, keepdims=True)
        return _renorm(lq, lq >= mx + corte[:, None, None])
    return aj


def _cotas(lote, xt, blk0, dentro, grupos, etiqueta: str) -> dict:
    """Por grupo y posicion: lo registrado (juez, P(L > j)) y el oraculo q = p en los
    16 fijos (acepta mientras x* este entre los candidatos); una fila por grupo."""
    x = xt[0]
    cand = lote["cand"].astype(np.int64)
    entre = (cand == x[..., None]).any(-1) & (x >= 0)
    completo = np.cumprod((x >= 0) | ~dentro, 1).astype(bool).all(1)
    orac = np.where(dentro, np.cumprod(entre | ~dentro, 1), 0).astype(float)
    reg = np.where(dentro, blk0, 0.0)
    ok = completo & ~np.isnan(reg).any(1)
    out = {}
    for gn, s in grupos.items():
        s = s & ok
        if not s.any():
            continue
        d = {"filas": int(s.sum()),
             "registrada": round(float(reg[s].sum(1).mean()), 4),
             "oraculo": round(float(orac[s].sum(1).mean()), 4),
             "registrada_por_posicion": np.round(reg[s].mean(0), 4).tolist(),
             "oraculo_por_posicion": np.round(orac[s].mean(0), 4).tolist()}
        out[gn] = d
        _fila(f"{etiqueta} techo {gn}: {d['filas']} filas; registrada "
              f"{d['registrada']:.4f}, oraculo q = p en los 16 {d['oraculo']:.4f}; por "
              f"posicion registrada {d['registrada_por_posicion']} oraculo "
              f"{d['oraculo_por_posicion']}")
    return out


def _rango(lq):
    """[.., K] rango de cada candidato en q (0 = el maximo; empates por indice)."""
    K = lq.shape[-1]
    x = np.where(np.isfinite(lq), lq, -np.inf)
    ind = np.arange(K)
    mayor = (x[..., None, :] > x[..., :, None]) | (
        (x[..., None, :] == x[..., :, None]) & (ind[None, :] < ind[:, None]))
    return mayor.sum(-1)


def _perfiles(m, sel, n=2) -> dict:
    """Los ``n`` perfiles (temperatura, min_p) mas frecuentes en ``sel`` y "otro"."""
    clave = np.round(m["temp"].astype(np.float64), 3) * 1000 + np.round(
        m["min_p"].astype(np.float64), 3)
    u, cnt = np.unique(clave[sel], return_counts=True)
    out = {}
    for k in u[np.argsort(-cnt)][:n]:
        s = sel & (clave == k)
        i = np.flatnonzero(s)[0]
        out[f"T {float(m['temp'][i]):g} min_p {float(m['min_p'][i]):g}"] = s
    resto = sel & ~np.logical_or.reduce(list(out.values())) if out else sel
    if resto.any():
        out["otro"] = resto
    return out


def filtros(a) -> dict:
    """Filtros del borrador sobre la q de los 16 candidatos (conjunto fijo: solo
    repesar), con el juez del texto apareado, por tramo y perfil de muestreo.

    1. Posicion 0 con lo registrado: p(x) = 0 del token propuesto contra p(x) > 0
       con q > p y con q <= p, la aceptacion de cada grupo, el rango y la q del
       propuesto cuando p(x) = 0, y si el emitido x* estaba entre los 16 (rango y q).
    2. Variantes (repesar la q final, ya penalizada, filtrada y con tau): controles
       identica (0 exacto), los filtros del pedido otra vez (0 si la emulacion
       coincide con el servidor) y al azar del mismo tamano que min_p x4; min_p mas
       duro como lo hace el servidor (multiplicador por posicion sobre s / T, antes
       de tau: ``Estado.minp_tramo``) y, como diagnostico, sobre la q final; argmax,
       top_k menor, tau mas baja y combinaciones. Con un ajuste de la q final cuenta
       cuantas veces la variante deja x* sin q (corta).
    3. Cotas con los 16 fijos: argmax de q y el oraculo q = p restringida (acepta
       mientras x* este entre los 16)."""
    from vivo import borrador as B
    from vivo import texto as T

    c = _corrida(a)
    P = c.posiciones
    lote = c.lote(Rp.SIN_H5)
    m = lote.meta
    ctx = Rp.Contexto(lote, a.tau_orden)
    t0 = time.time()
    fuentes = _fila_fuentes(ctx, "filtros")
    op = c.ficha.get("opciones", {})
    _fila("filtros servidor: VLLM_Q4_BORRADOR_PENAL "
          f"{op.get('VLLM_Q4_BORRADOR_PENAL', 'no')}, VLLM_Q4_BORRADOR_FILTROS "
          f"{op.get('VLLM_Q4_BORRADOR_FILTROS', 'no')} (ficha); q = softmax(punt / T)"
          " con punt ya penalizado, filtrado y con tau; la referencia en CPU "
          "(borrador.recorrer) penaliza (penalizar), filtra (filtrar: min_p, top_k, "
          "top_p sobre s / T) y divide por tau en ese orden")
    xt = T.texto(ctx)
    ped = m["pedido"].astype(np.int64)
    sel = (ctx.valido & (m["pedido"] >= 0) & ~ctx.greedy & (m["n_prop"] >= 1)
           & (m["grupo"] == 0))
    grupos = {}
    for t, tn in enumerate(TRAMOS):
        st = sel & (m["tramo"] == t)
        if st.any():
            grupos[tn] = st
            for pn, sp in _perfiles(m, st).items():
                grupos[f"{tn} / {pn}"] = sp
    res: dict = {"fuentes": fuentes, "filas": int(sel.sum())}

    # 1. posicion 0 con lo registrado
    cand0 = lote["cand"][:, 0].astype(np.int64)
    lq0 = B.q_de_puntajes(lote["punt"][:, 0], m["temp"])
    clp0 = (lote["obj_cand_lp"][:, 0].astype(np.float64)
            if "obj_cand_lp" in lote.datos else None)
    if clp0 is None:
        raise SystemExit("filtros: hace falta obj_cand_lp (p en los candidatos)")
    rg0 = _rango(lq0)
    ib, hb = B._busca(cand0, lote["borr"][:, 0].astype(np.int64))
    def tomar(v, i):
        return np.take_along_axis(v, i[:, None], 1)[:, 0]

    px, qx, rx = np.exp(tomar(clp0, ib)), np.exp(tomar(lq0, ib)), tomar(rg0, ib)
    xs0 = xt[0][:, 0]
    ie, he = B._busca(cand0, xs0)
    qe, re_ = np.exp(tomar(lq0, ie)), tomar(rg0, ie)
    acc0 = m["n_acept"] >= 1
    p0 = hb & (px == 0)
    qmas = hb & (px > 0) & (qx > px)
    qmenos = hb & (px > 0) & (qx <= px)
    masa0 = np.where(np.isfinite(lq0) & ~(clp0 > -np.inf), np.exp(lq0), 0.0).sum(1)
    c0 = lote["rch_c"][:, 0] if "rch_c" in lote.datos else None
    res["posicion0"] = {}

    def frac(x, s):
        return round(float(x[s].mean()), 4) if s.any() else None

    def rangos(r, s):
        if not s.any():
            return {}
        r = r[s]
        return {"0": frac(r == 0, np.ones(len(r), bool)),
                "1": frac(r == 1, np.ones(len(r), bool)),
                "2-3": frac((r >= 2) & (r <= 3), np.ones(len(r), bool)),
                "4+": frac(r >= 4, np.ones(len(r), bool))}

    for gn, s in grupos.items():
        n = int(s.sum())
        d = {"n": n, "acepta_0": frac(acc0, s),
             "p_cero": frac(p0, s), "acepta_si_p_cero": frac(acc0, s & p0),
             "q_mayor_p": frac(qmas, s), "acepta_si_q_mayor_p": frac(acc0, s & qmas),
             "q_menor_igual_p": frac(qmenos, s),
             "acepta_si_q_menor_igual_p": frac(acc0, s & qmenos),
             "rechazo_0_explicado_por_p_cero": (
                 round(float((s & p0).sum() / max((s & ~acc0).sum(), 1)), 4)),
             "masa_de_q_con_p_cero": round(float(masa0[s].mean()), 4),
             "p_cero_rango_del_propuesto_en_q": rangos(rx, s & p0),
             "p_cero_q_del_propuesto_media": frac(qx, s & p0),
             "emitido_entre_los_16": frac(he, s),
             "emitido_rango_en_q": rangos(re_, s & he),
             "emitido_q_media": frac(qe, s & he),
             "propuesto_fuera_de_cand": int((s & ~hb).sum()),
             "n_p_cero": int((s & p0).sum())}
        if c0 is not None:
            d["c0_menos_inf"] = int((s & ~(c0 > -np.inf)).sum())
        res["posicion0"][gn] = d
        _fila(f"filtros posicion0 {gn}: {d}")

    # 2. variantes con el juez
    tau0, aparte = _tau_registrada(m, P)
    tau_reg = m["tau"].astype(np.float64)
    temp = m["temp"].astype(np.float64)
    pa = B.Params.de(m)
    rng = np.random.default_rng(a.semilla + 31)

    def con_minp(f):
        return _aj_minp(pa, f)

    def con_topk(k):
        return lambda lq, filas: _renorm(lq, _rango(lq) < k)

    def pedido(lq, filas):
        # los filtros del pedido otra vez sobre s / T = lq * tau (invariante al
        # corrimiento): la emulacion de ``filtrar`` contra lo que ya hizo el servidor
        R, P_, K = lq.shape
        x = (lq * tau_reg[filas][:, :, None] * np.where(temp[filas] != 0, temp[filas],
                                                         1.0)[:, None, None])
        x = np.where(np.isfinite(lq), x, -np.inf).astype(np.float32)
        f = B.filtrar(x.reshape(R * P_, K), np.repeat(pa.temp[filas], P_),
                      np.repeat(pa.top_k[filas], P_), np.repeat(pa.top_p[filas], P_),
                      np.repeat(pa.min_p[filas], P_)).reshape(R, P_, K)
        return _renorm(lq, np.isfinite(f))

    def azar_como(f):
        aj_f = con_minp(f)

        def aj(lq, filas):
            k = np.isfinite(aj_f(lq, filas)).sum(-1)          # cuantos deja
            fin = np.isfinite(lq)
            r = np.where(fin, rng.random(lq.shape), np.inf)
            orden = np.argsort(np.argsort(r, -1), -1)
            return _renorm(lq, orden < k[..., None])
        return aj

    def con_tau(f, minp=None):
        # tau del tramo x f; min_p: el registrado de cada fila, o el multiplicador
        # ``minp`` del servidor (antes de tau, sobre s / T: borrador.recorrer)
        e = Estado(P)
        e.tau_tramo = (tau0 * f).astype(np.float32)
        if minp is None:
            e.minp_registrada = True
        else:
            e.minp_tramo[:] = minp
        return e

    def con_minp_srv(f):
        e = Estado(P)
        e.tau_registrada = True
        e.minp_tramo[:] = f
        return e

    variantes = {"identica (control: 0 exacto)": (lambda lq, f: lq, None),
                 "filtros del pedido otra vez (control: 0 si la emulacion coincide)":
                     (pedido, None),
                 "al azar del tamano de min_p x4 sobre la q final (control: no gana)":
                     (azar_como(4.0), None)}
    for f in (1.5, 2.0, 4.0, 8.0):
        variantes[f"min_p x{f:g}"] = (None, con_minp_srv(f))
    for f in (2.0, 4.0):
        variantes[f"min_p x{f:g} sobre la q final (diagnostico: el servidor no lo "
                  f"hace asi)"] = (con_minp(f), None)
    variantes["argmax de q"] = (con_topk(1), None)
    for k in (8, 4, 2):
        variantes[f"top_k {k}"] = (con_topk(k), None)
    for f in (0.8, 0.6):
        variantes[f"tau x{f:g}"] = (None, con_tau(f))
    for f in (2.0, 4.0):
        variantes[f"min_p x{f:g} + tau x0.8"] = (None, con_tau(0.8, f))
    variantes["top_k 4 + tau x0.8"] = (con_topk(4), con_tau(0.8))
    _fila(f"filtros variantes sobre {int(sel.sum())} filas con sorteo del grupo vivo"
          f"; tau registrada por tramo {np.round(tau0, 3).tolist()} (filas con otra "
          f"tau {aparte}: las de tau x f usan la del tramo)")
    r0 = T.evaluar(ctx, None, sel, xt)
    n = m["n_prop"].astype(np.int64)
    dentro = np.arange(P)[None] < n[:, None]
    S0 = np.where(dentro, r0["block"], 0.0).sum(1)
    res["sin_cambios"] = {gn: Rp.dif_pareada(S0[s], m["n_acept"][s].astype(
        np.float64), ped[s]) for gn, s in grupos.items()}
    _fila("filtros sin cambios (juez) contra lo real: " + "; ".join(
        f"{gn} {d['media_a']:.4f} contra {d['media_b']:.4f} dif {d['dif']:+.4f}"
        for gn, d in res["sin_cambios"].items()))
    res["variantes"] = {}
    for nom, (aj, est) in variantes.items():
        t1 = time.time()
        r1 = T.evaluar(ctx, est, sel, xt, ajuste=aj)
        S1 = np.where(dentro, r1["block"], 0.0).sum(1)
        info = r1["info"]
        out = {gn: Rp.dif_pareada(S1[s], S0[s], ped[s]) for gn, s in grupos.items()}
        res["variantes"][nom] = {"grupos": out, "corta_x": info.get("corta_x"),
                                 "corta_x0": info.get("corta_x0"),
                                 "posiciones_x": info.get("posiciones_x")}
        _fila(f"filtros {nom}: " + "; ".join(
            f"{gn} {d['dif']:+.4f} [{d['ic95'][0]:+.4f}, {d['ic95'][1]:+.4f}]"
            for gn, d in out.items() if d["n"])
            + (f"; x* sin q (cadena cortada) {info.get('corta_x')} de "
               f"{info.get('posiciones_x')} posiciones, {info.get('corta_x0')} en la 0"
               if aj is not None else "") + f" ({time.time() - t1:.0f} s)")

    # 3. cotas con los 16 fijos
    x = xt[0]
    cand = lote["cand"].astype(np.int64)
    entre = (cand == x[..., None]).any(-1) & (x >= 0)
    hay = (x >= 0) | ~dentro
    completo = np.cumprod(hay, 1).astype(bool).all(1)
    orac = np.where(dentro, np.cumprod(entre | ~dentro, 1), 0).sum(1).astype(float)
    orac = np.where(completo, orac, np.nan)
    res["cotas"] = {}
    for gn, s in grupos.items():
        d = Rp.dif_pareada(orac[s], S0[s], ped[s])
        res["cotas"][gn] = {"registrada": round(d["media_b"], 4),
                            "oraculo_q_igual_p_en_los_16": round(d["media_a"], 4),
                            "ganancia_oraculo": round(d["dif"], 4),
                            "argmax": res["variantes"]["argmax de q"]["grupos"][gn]}
    _fila("filtros cotas con los 16 fijos (juez, aceptados por paso): " + "; ".join(
        f"{gn} registrada {d['registrada']:.4f}, argmax de q "
        f"{d['registrada'] + d['argmax']['dif']:.4f}, oraculo q = p en los 16 "
        f"{d['oraculo_q_igual_p_en_los_16']:.4f}" for gn, d in res["cotas"].items()))
    res["techo"] = _cotas(lote, xt, r0["block"], dentro, grupos, "filtros")
    _fila(f"filtros {time.time() - t0:.0f} s")
    return res


def inversa(a) -> dict:
    """Una captura con tau aplicada: ``rechazo`` (la regla del kernel con c, R, u
    registrados y nuestra q con la tau registrada), el juez sin cambios contra lo
    real, el control identico (la tau registrada del tramo como variante: 0 exacto
    en las filas que la tienen) y tau uniforme de ``--taus-uniformes`` contra lo
    registrado por tramo (con 1: volver a sin tau). Con ``--sin-delta`` todo (lo
    registrado tambien) sale de la q reconstruida desde ``pares``, sin la
    diferencia sobre ``punt``: un candidato que el filtro registrado dejo en -inf
    puede volver (la via con delta no puede deshacer un filtro)."""
    from vivo import texto as T

    res: dict = {"rechazo": rechazo(a)}
    c = _corrida(a)
    P = c.posiciones
    lote = c.lote(Rp.SIN_H5)
    m = lote.meta
    sin_delta = bool(getattr(a, "sin_delta", False))
    ctx = Rp.Contexto(lote, a.tau_orden, delta=not sin_delta)
    res["delta"] = not sin_delta
    _fila("inversa via " + ("SIN delta: q reconstruida desde pares, tambien lo "
                            "registrado" if sin_delta else "con delta sobre punt"))
    xt = T.texto(ctx)
    ped = m["pedido"].astype(np.int64)
    sel = ctx.valido & (m["pedido"] >= 0) & (m["grupo"] == 0) & (m["n_prop"] >= 1)
    dentro = np.arange(P)[None] < m["n_prop"].astype(np.int64)[:, None]
    tau0, aparte = _tau_registrada(m, P)
    r0 = T.evaluar(ctx, None, sel, xt)
    S0 = np.where(dentro, r0["block"], 0.0).sum(1)
    e = Estado(P)
    e.minp_registrada = True
    e.tau_tramo = tau0.copy()
    Sid = np.where(dentro, T.evaluar(ctx, e, sel, xt)["block"], 0.0).sum(1)
    igual = (np.abs(m["tau"] - tau0[m["tramo"].astype(np.int64)]) < 1e-6).all(1)
    S = {}
    # tau uniforme con el min_p registrado de cada fila (solo se deshace la tau)
    for v in [float(x) for x in a.taus_uniformes.split(",")]:
        e = Estado(P)
        e.minp_registrada = True
        e.tau_tramo[:] = v
        S[f"tau {v:g} uniforme"] = np.where(dentro, T.evaluar(ctx, e, sel, xt)[
            "block"], 0.0).sum(1)
    mreg = lote.minp_m()
    if (sel[:, None] & (mreg != 1)).any():
        # la captura tiene min_p del borrador cambiado: deshacer todo (tau 1, x1)
        S["neutro (tau 1, min_p x1)"] = np.where(dentro, T.evaluar(
            ctx, Estado(P), sel, xt)["block"], 0.0).sum(1)
    if getattr(a, "condicion", None):
        # la condicion "con" de una sesion alternada como variante en todas las
        # filas: en las registradas con ella da 0 exacto (control); en las neutras,
        # lo que el juez predice de ponerla
        ec, nom_c = _estado_condicion(a.condicion, P)
        S[nom_c] = np.where(dentro, T.evaluar(ctx, ec, sel, xt)["block"], 0.0).sum(1)
        _fila(f"inversa 'condicion' = {nom_c}; 'neutro' = tau 1, min_p x1")
    res["minp"] = _fila_minp(lote)
    real = m["n_acept"].astype(np.float64)
    res["por_condicion"] = bool(getattr(a, "por_condicion", False))
    res["tramos"] = {}
    grupos = _grupos_inversa(a, lote, sel)
    for gn, st in grupos.items():
        tn = gn.split(" / ")[0]
        t = TRAMOS.index(tn)
        d = {"filas": int(st.sum()), "pedidos": int(len(np.unique(ped[st]))),
             "pasos": int(len(np.unique(m["paso"][st]))),
             "real_por_paso": _media_ic(real[st], ped[st]),
             "tau_registrada": np.round(tau0[t], 4).tolist(),
             "filas_con_otra_tau": aparte.get(tn),
             "sin_cambios_contra_real": Rp.dif_pareada(S0[st], real[st], ped[st]),
             "identica": Rp.dif_pareada(Sid[st & igual], S0[st & igual],
                                        ped[st & igual]),
             "variantes": {k: Rp.dif_pareada(s_[st], S0[st], ped[st])
                           for k, s_ in S.items()}}
        res["tramos"][gn] = d
        mu, se = d["real_por_paso"]
        # filas cortas, el dato primero (el panel corta las filas largas): una de
        # cuentas, una del sesgo del juez y una por variante
        ec = _corto(gn)
        _fila(f"inversa {ec} cuentas: {d['filas']} filas, {d['pedidos']} pedidos, "
              f"{d['pasos']} pasos; real por paso {mu:.4f} (error por pedido "
              f"{se:.4f}); tau mas frecuente del tramo {d['tau_registrada']} (filas "
              f"con otra {d['filas_con_otra_tau']})")
        _fila(f"inversa {ec} juez sin cambios - real "
              f"{_fmt_d(d['sin_cambios_contra_real'])}; identica "
              f"{d['identica']['dif']!r}")
        for k, x in d["variantes"].items():
            _fila(f"inversa {ec} {_corto_var(k)} - registrado {_fmt_d(x)}")
    if res["por_condicion"]:
        res["crudo"] = _crudo_por_condicion(grupos, real, ped)
    return res


def _estado_condicion(textos: list[str], P: int) -> tuple[Estado, str]:
    """``TRAMO=TAU:M`` (repetible) -> Estado con esa tau y ese multiplicador del
    min_p uniformes en las P posiciones del tramo; los demas tramos neutros."""
    e = Estado(P)
    partes = []
    for x in textos:
        tn, v = x.split("=")
        tau, mm = (float(y) for y in v.split(":"))
        if not (TAU_MIN <= tau <= TAU_MAX and MINP_MIN <= mm <= MINP_MAX):
            raise SystemExit(f"--condicion {x}: tau en [{TAU_MIN:g}, {TAU_MAX:g}], "
                             f"min_p x en [{MINP_MIN:g}, {MINP_MAX:g}]")
        t = TRAMOS.index(tn)
        e.tau_tramo[t] = tau
        e.minp_tramo[t] = mm
        partes.append(f"{tn} tau {tau:g} x{mm:g}")
    return e, "condicion (" + ", ".join(partes) + ")"


def _fila_minp(lote) -> dict:
    """Filas con multiplicador del min_p != 1 por grupo y tramo, y cuantas de esas
    tienen tau 1 (en una sesion alternada: 0 en control, y las del grupo vivo
    coinciden con los bloques con tau)."""
    m = lote.meta
    mm = lote.minp_m()
    distinto = (mm != 1).any(1)
    con_tau = (np.abs(m["tau"] - 1.0) > 1e-6).any(1)
    out: dict = {}
    for g, gn in enumerate(leer.GRUPOS):
        for t, tn in enumerate(TRAMOS):
            s = (m["grupo"] == g) & (m["tramo"] == t)
            if s.any():
                out[f"{gn}/{tn}"] = {
                    "filas": int(s.sum()), "minp_distinto": int((s & distinto).sum()),
                    "minp_distinto_con_tau_1": int((s & distinto & ~con_tau).sum()),
                    "tau_distinta_con_minp_1": int((s & con_tau & ~distinto).sum()),
                    "valores": sorted({float(x) for x in np.unique(mm[s])})}
    _fila("inversa minp: " + "; ".join(f"{k} {v}" for k, v in out.items()))
    return out


def dif_independiente(ya, ga, yb, gb) -> dict:
    """Media de ``ya`` menos media de ``yb`` (muestras NO apareadas) con IC del 95 %
    agrupado por pedido: un pedido puede tener filas en las dos muestras (bloques
    alternados), asi que se suma la funcion de influencia de las dos por pedido;
    correccion G / (G - 1) y t de Student con G - 1 grados, como ``dif_pareada``."""
    ya, yb = np.asarray(ya, np.float64), np.asarray(yb, np.float64)
    na, nb = len(ya), len(yb)
    if not na or not nb:
        return {"na": na, "nb": nb, "dif": None, "ic95": None}
    mua, mub = ya.mean(), yb.mean()
    psi = np.concatenate([(ya - mua) / na, -(yb - mub) / nb])
    g = np.concatenate([np.asarray(ga), np.asarray(gb)])
    _, inv = np.unique(g, return_inverse=True)
    sumas = np.bincount(inv, weights=psi)
    G = len(sumas)
    se = float(np.sqrt((sumas ** 2).sum() * G / max(G - 1, 1)))
    z = Rp._t975(G - 1)
    d = float(mua - mub)
    return {"na": int(na), "nb": int(nb), "media_a": float(mua),
            "media_b": float(mub), "dif": d, "ic95": [d - z * se, d + z * se],
            "grupos": int(G), "t": round(z, 3)}


def _crudo_por_condicion(grupos: dict, real, ped) -> dict:
    """Aceptados por paso reales de cada condicion contra la neutra del mismo tramo
    (tau 1 y min_p x1 en todas las posiciones), no apareado: mide el efecto mas el
    cambio de contenido entre bloques."""
    out: dict = {}
    for gn, s in grupos.items():
        tn = gn.split(" / ")[0]
        neutro = next((s2 for g2, s2 in grupos.items() if g2.startswith(tn + " / ")
                       and _es_neutra(g2)), None)
        if neutro is None or _es_neutra(gn):
            continue
        d = dif_independiente(real[s], ped[s], real[neutro], ped[neutro])
        out[gn] = d
        _fila(f"inversa crudo {_corto(gn)} - neutra: dif {d['dif']:+.4f} "
              f"[{d['ic95'][0]:+.4f}, {d['ic95'][1]:+.4f}] ({d['grupos']} pedidos; "
              f"{d['media_a']:.4f} en {d['na']} filas contra {d['media_b']:.4f} en "
              f"{d['nb']}; no apareado, IC por pedido)")
    return out


def _corto(gn: str) -> str:
    """Etiqueta corta de una celda: ``herramienta t0.8 m8`` (vector uniforme) o
    la clave entera si las posiciones difieren."""
    if " / " not in gn:
        return gn
    tn, resto = gn.split(" / ", 1)
    tau_txt, m_txt = resto.split(" min_p x")
    tau = [float(x) for x in tau_txt.removeprefix("tau ").strip("[] ").split(",")]
    mm = [float(x) for x in m_txt.strip("[] ").split(",")]
    if len(set(tau)) == 1 and len(set(mm)) == 1:
        return f"{tn} t{tau[0]:g} m{mm[0]:g}"
    return gn


def _corto_var(k: str) -> str:
    if k.startswith("condicion ("):
        return "condicion"
    if k.startswith("neutro"):
        return "neutro"
    return k


def _es_neutra(gn: str) -> bool:
    """Clave de ``_condiciones`` con tau 1 y min_p x1 en todas las posiciones."""
    _, resto = gn.split(" / ", 1)
    tau_txt, m_txt = resto.split(" min_p x")
    tau = [float(x) for x in tau_txt.removeprefix("tau ").strip("[] ").split(",")]
    mm = [float(x) for x in m_txt.strip("[] ").split(",")]
    return all(x == 1.0 for x in tau + mm)


def _modelo_h(forma: str, H: int, semilla: int):
    """Transformacion de h5 para las cotas: ``capaR`` (h + (h A) B, rango R; R = H es
    rango completo) o ``mlpN`` (h + W2 gelu(W1 h + b1), N ocultas). Arranca en la
    identidad (B = 0, W2 = 0)."""
    import torch

    g = torch.Generator().manual_seed(semilla)
    if forma.startswith("capa"):
        r = int(forma[4:])

        class Capa(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.A = torch.nn.Parameter(torch.randn(H, r, generator=g) / H ** 0.5
                                            * 0.1)
                self.B = torch.nn.Parameter(torch.zeros(r, H))

            def forward(self, h):
                return h + (h @ self.A) @ self.B
        return Capa()
    if forma.startswith("mlp"):
        n = int(forma[3:])

        class Mlp(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.W1 = torch.nn.Parameter(torch.randn(H, n, generator=g) / H ** 0.5)
                self.b1 = torch.nn.Parameter(torch.zeros(n))
                self.W2 = torch.nn.Parameter(torch.zeros(n, H))

            def forward(self, h):
                return h + torch.nn.functional.gelu(h @ self.W1 + self.b1) @ self.W2
        return Mlp()
    raise SystemExit(f"--formas: {forma!r} (capaR o mlpN)")


def _como_capa(modelo):
    """El modelo como ``A_`` llamable de ``reproducir.variante``: bits bf16 ->
    bits bf16 con ``h + alfa (modelo(h) - h)`` en float32."""
    import torch

    def f(h_bits, alfa):
        h = leer.bf16_a_f32(h_bits)
        with torch.no_grad():
            d = modelo(torch.from_numpy(h)).numpy() - h
        al = np.asarray(alfa, np.float32)
        if al.ndim:
            al = al.reshape(-1, *([1] * (h.ndim - 1)))
        return leer.f32_a_bf16(h + al * d)
    return f


def cota(a) -> dict:
    """Cuanto del techo se alcanza con la informacion de h5, sin restricciones del
    servidor: por tramo, para cada forma de ``--formas`` (``capa8``, ``capa32``,
    ``capa2048`` = rango completo, ``mlp512``), se entrena con el objetivo juez
    (``--objetivo``) en las filas de elegir (``--fragmentos`` con
    ``--fragmentos-juicio``, o el 70 % de cada tramo) y se juzga en las otras a
    alfa 1 contra sin capa con el juez del texto, en cada punto de ``--cortes``
    (pasos); con ``--fracciones`` se repite la primera forma con menos filas de
    entrenamiento. Al final el techo (oraculo q = p en los 16) en las mismas filas."""
    import torch

    from vivo import cabeza as C
    from vivo import texto as Tx
    from vivo.algoritmos import Entorno, crear

    c = _corrida(a)
    P = c.posiciones
    lote = c.lote()
    _separar_pedidos(a, lote)
    m = lote.meta
    cab = Rp.cabeza_de(c, Rp.argumentos([str(c.ruta)]))
    anc = C.anclas(m, lote["emit"])
    prim = _entrena(a, lote)
    ent_i, pru_i = np.flatnonzero(prim), np.flatnonzero(~prim)
    v_ent = _ventana(lote.tomar(ent_i), anc[ent_i])
    v_pru = _ventana(lote.tomar(pru_i), anc[pru_i])
    del lote
    H = v_ent.lote["h5"].shape[-1]
    ctx_e = Rp.Contexto(v_ent.lote, a.tau_orden, anclas_=v_ent.anclas)
    ctx = Rp.Contexto(v_pru.lote, a.tau_orden, cab, "reducido", anclas_=v_pru.anclas)
    ctx.tau_registrada = True
    cfg = _config(a)["adaptador_rapido"]
    cfg.update({"objetivo": a.objetivo or "juez", "tope_distancia": 1e9})
    salida = c.ruta / "reproducciones" / a.nombre
    alg = crear("adaptador_rapido", {"adaptador_rapido": cfg},
                Entorno(salida / "alg", lambda: cab, semilla=a.semilla, cota="texto"))
    alg._xt = Tx.texto(ctx_e)[:2]
    tau = v_ent.lote.meta["tau"].astype(np.float32)
    cortes = sorted(int(x) for x in a.cortes.split(","))
    formas = a.formas.split(",")
    fracs = [float(x) for x in a.fracciones.split(",")] if a.fracciones else []
    _fila(f"cota {c.ruta.name}: entrena {len(ent_i)} filas, juzga {len(pru_i)}; "
          f"formas {formas}, cortes {cortes}, fracciones {fracs}; objetivo "
          f"{cfg['objetivo']}; lote {alg.lote}, lr {a.lr}")
    sel_j = ctx.valido & (v_pru.lote.meta["pedido"] >= 0) & (v_pru.lote.meta["grupo"]
                                                             == 0)
    xt_j = Tx.texto(ctx)
    mp = v_pru.lote.meta
    dentro = np.arange(P)[None] < mp["n_prop"].astype(np.int64)[:, None]
    r0 = Tx.evaluar(ctx, None, sel_j, xt_j)
    grupos = {tn: sel_j & (mp["tramo"] == t) for t, tn in enumerate(TRAMOS)}
    res: dict = {"techo": _cotas(v_pru.lote, xt_j, r0["block"], dentro, grupos,
                                 "cota"), "corridas": {}}
    rng = np.random.default_rng(a.semilla)
    pruebas = [(f, 1.0) for f in formas] + [(formas[0], fr) for fr in fracs]
    total = NT * len(pruebas) * max(cortes)
    hechos = 0
    t_ini = time.time()
    for t, tn in enumerate(TRAMOS):
        entren, valid, _ = alg._datos(v_ent, ctx_e, t)
        if len(entren) < alg.min_filas or len(valid) < alg.min_validacion:
            _fila(f"cota {tn}: pocas filas ({len(entren)}, validacion {len(valid)})")
            continue
        tr = alg._tramo(t)
        for forma, fr in pruebas:
            torch.manual_seed(a.semilla)
            mod = _modelo_h(forma, H, a.semilla)
            opt = torch.optim.Adam(mod.parameters(), lr=a.lr)
            ent_f = (np.sort(rng.choice(entren, max(int(len(entren) * fr), 1),
                                        replace=False)) if fr < 1 else entren)
            nom = f"{forma}" + (f" con {fr:g} de las filas" if fr < 1 else "")
            curva = {}
            t0 = time.time()
            paso = 0
            for corte_ in cortes:
                while paso < corte_:
                    lote_ = rng.choice(ent_f, min(alg.lote, len(ent_f)), replace=False)
                    perd = alg.perdida(tr, v_ent.lote, lote_, ctx_e.obj,
                                       ctx_e.anclas[lote_], tau, transf=mod)
                    paso += 1
                    hechos += 1
                    if perd is None:
                        continue
                    opt.zero_grad()
                    perd.backward()
                    opt.step()
                tot = n_ = 0.0
                with torch.no_grad():
                    for i in range(0, len(valid), 256):
                        f_ = valid[i:i + 256]
                        p_ = alg.perdida(tr, v_ent.lote, f_, ctx_e.obj,
                                         ctx_e.anclas[f_], tau, transf=mod)
                        if p_ is not None:
                            tot += float(p_) * len(f_)
                            n_ += len(f_)
                val = tot / n_ if n_ else float("nan")
                e1 = Estado(P)
                e1.tau_registrada = e1.minp_registrada = True
                e1.pesos[1 + t] = (_como_capa(mod), None)
                e1.ranura_tramo[t] = 1 + t
                e1.alfa_tramo[t] = 1.0
                s = grupos[tn]
                r1 = Tx.evaluar(ctx, e1, s, xt_j)
                S1 = np.where(dentro, r1["block"], 0.0).sum(1)
                S0 = np.where(dentro, r0["block"], 0.0).sum(1)
                d = Rp.dif_pareada(S1[s], S0[s], mp["pedido"][s].astype(np.int64))
                curva[str(corte_)] = {"validacion": val, "juez": d,
                                      "segundos": round(time.time() - t0, 1)}
                _fila(f"cota {tn} {nom} {corte_} pasos ({time.time() - t0:.0f} s): "
                      f"validacion -E[L] {val:.4f}; juez en el juicio {_fmt_d(d)}")
                if hechos:
                    proy = (time.time() - t_ini) / hechos * total / 60
                    _fila(f"cota avance {hechos}/{total} pasos en "
                          f"{(time.time() - t_ini) / 60:.1f} min; proyectado ~{proy:.0f} min "
                          "al ritmo medio hasta aca (las formas grandes van mas lentas)"
                          + (" -- PASA DE 2 h 30" if proy > 150 else ""))
            res["corridas"][f"{tn}/{nom}"] = curva
    return res


def sesion(a) -> dict:
    """Todo lo de una corrida real en una pasada: ``adaptador`` con controles
    (entrena en el primer ``--entrenar`` de cada tramo; juzga en el resto nula, azar,
    etiquetas barajadas y la entrenada, por grada, con el juez del texto apareado) y
    la ``rejilla`` de tau con el mismo juez y el mismo corte. Al final, una fila por
    tramo y grada con las cuatro, y la comparacion con ``inversa`` en las filas de
    juicio: lo elegido (tau uniforme, tau x min_p y tau por posicion de la rejilla)
    contra tau 1 y contra lo registrado, apareado."""
    from vivo import texto as T

    a.controles = True
    c = _corrida(a)
    P = c.posiciones
    lote = c.lote(Rp.SIN_H5)
    _separar_pedidos(a, lote)
    m = lote.meta
    ctx = Rp.Contexto(lote, a.tau_orden)
    fuentes_sesion = _fila_fuentes(ctx, "sesion")
    xt = T.texto(ctx)
    ped = m["pedido"].astype(np.int64)
    elegir = _entrena(a, lote)
    sel = ctx.valido & (m["pedido"] >= 0) & (m["grupo"] == 0) & (m["n_prop"] >= 1)
    dentro = np.arange(P)[None] < m["n_prop"].astype(np.int64)[:, None]
    # 1. afilado: tau uniforme (absoluta, todas las posiciones) x multiplicador del
    # min_p del borrador (el del servidor: sobre s / T, antes de tau); se elige por
    # tramo en la parte de elegir y se mide en la de juicio. tau 1 x1 es la variante
    # inversa de una captura con tau < 1.
    r0 = T.evaluar(ctx, None, sel, xt)
    S0 = np.where(dentro, r0["block"], 0.0).sum(1)
    taus = [float(x) for x in a.taus_uniformes.split(",")]
    fms = [float(x) for x in a.minp_factores.split(",")]
    fuera = [f for f in fms if not MINP_MIN <= f <= MINP_MAX]
    if fuera:
        raise SystemExit(f"--minp-factores {fuera}: el servidor acepta "
                         f"[{MINP_MIN:g}, {MINP_MAX:g}]")
    S = {}
    t0 = time.time()
    for v in taus:
        for f in fms:
            e = Estado(P)
            e.tau_tramo[:] = v
            e.minp_tramo[:] = f
            r = T.evaluar(ctx, e, sel, xt)
            S[(v, f)] = np.where(dentro, r["block"], 0.0).sum(1)
    afilado: dict = {}
    combo: dict = {}
    elegidos: dict = {}
    tau_base = np.ones((NT, P), np.float32)
    for t, tn in enumerate(TRAMOS):
        st = sel & (m["tramo"] == t)
        if not st.any():
            continue
        ce, cm = st & elegir, st & ~elegir
        dif = {k: Rp.dif_pareada(s_[ce], S0[ce], ped[ce])["dif"] for k, s_ in S.items()}
        mejor = max(dif, key=lambda k: dif[k] if dif[k] is not None else -np.inf)
        en_rango = [k for k in dif if TAU_MIN <= k[0] <= TAU_MAX and k[1] == 1
                    and dif[k] is not None]
        mejor_srv = max(en_rango, key=lambda k: dif[k]) if en_rango else (1.0, 1.0)
        tau_base[t] = mejor_srv[0]
        combo[t] = (np.full((NT, P), mejor[0], np.float32),
                    np.full((NT, P), mejor[1], np.float32))
        elegidos[t] = {"tau": mejor_srv, "tau_minp": mejor}

        def medir(k, cm=cm):
            return Rp.dif_pareada(S[k][cm], S0[cm], ped[cm])

        afilado[tn] = {
            "eleccion": {f"tau {k[0]:g} min_p x{k[1]:g}": d for k, d in dif.items()},
            "mejor": {"tau": mejor[0], "min_p_x": mejor[1], "medicion": medir(mejor)},
            "mejor_tau_del_servidor": {"tau": mejor_srv[0],
                                       "medicion": medir(mejor_srv)}}
        for v in (0.5, 1.0):
            if (v, 1.0) in S:
                afilado[tn][f"tau {v:g} uniforme"] = medir((v, 1.0))
        pe, pj = _partes_txt(a)
        _fila(f"sesion afilado {tn} (contra lo registrado; elige en {pe}, mide en "
              f"{pj}): tau {mejor[0]:g} min_p x{mejor[1]:g} -> {_fmt_d(medir(mejor))}"
              f"; solo tau (min_p x1) tau {mejor_srv[0]:g} -> "
              f"{_fmt_d(medir(mejor_srv))}" + "".join(
                  f"; tau {v:g} uniforme {_fmt_d(afilado[tn][f'tau {v:g} uniforme'])}"
                  for v in (0.5, 1.0) if f"tau {v:g} uniforme" in afilado[tn])
              + "; eleccion (dif donde se elige): " + ", ".join(
                  f"{k[0]:g}/x{k[1]:g} {d:+.4f}" for k, d in dif.items()
                  if d is not None))
    _fila(f"sesion afilado: {len(S)} combinaciones (min_p del servidor, antes de "
          f"tau) en {time.time() - t0:.0f} s; tau base de la capa (la mejor solo tau "
          f"por tramo, rango del servidor [{TAU_MIN:g}, {TAU_MAX:g}]) "
          f"{tau_base[:, 0].tolist()}")
    grupos = {tn: sel & ~elegir & (m["tramo"] == t) for t, tn in enumerate(TRAMOS)}
    techo = _cotas(lote, xt, r0["block"], dentro, grupos, "sesion")
    # grupos de la comparacion final (por tramo o por condicion registrada)
    grupos_cmp = _grupos_inversa(a, lote, sel & ~elegir)
    if (1.0, 1.0) not in S:
        S[(1.0, 1.0)] = np.where(dentro, T.evaluar(ctx, Estado(P), sel, xt)["block"],
                                 0.0).sum(1)
    del lote, ctx
    # 2. la capa encima de esa tau (entrenada con ella puesta) contra la tau sola, y
    # ademas encima de la mejor tau x min_p del tramo; un adaptador por objetivo
    a.tau_base = tau_base
    a.combo = combo
    base_txt = ("la tau registrada de cada fila"
                if getattr(a, "fragmentos_juicio", None) else "la tau base")
    ads: dict = {}
    entrenadas: dict = {}
    for obj in a.objetivos.split(","):
        a.objetivo = obj
        _fila(f"sesion objetivo {obj}: entrena y juzga")
        ad = adaptador(a)
        cf = ad["configuraciones"]
        for tn in list(ad["mejor_por_validacion"]):
            ent = cf.get(f"rango{ad['mejor_por_validacion'][tn]['rango']}/{tn}", {})
            jb = cf.get(f"barajada/{tn}", {}).get("juicio")
            je = ent.get("juicio")
            if je:
                entrenadas.setdefault(tn, {})[obj] = je
            if not (je and jb):
                continue
            cf[f"entrenada_menos_barajada/{tn}"] = d_eb = {}
            for g in je["_filas"]:
                if g in jb["_filas"]:
                    d_eb[g] = Rp.dif_pareada(je["_filas"][g], jb["_filas"][g],
                                             je["_ped"])
            _fila(f"sesion {obj} {tn} entrenada - barajada (lo que la capa aprende "
                  "fila a fila, mas alla del afilado): " + "; ".join(
                      f"alfa {g} {_fmt_d(d)}" for g, d in d_eb.items()))
        ads[obj] = ad
    comparacion: dict = {}
    objs = a.objetivos.split(",")
    if len(objs) == 2:
        o1, o2 = objs
        for tn, js in entrenadas.items():
            if o1 in js and o2 in js:
                j1, j2 = js[o1], js[o2]
                comparacion[tn] = {g: Rp.dif_pareada(j1["_filas"][g], j2["_filas"][g],
                                                     j1["_ped"])
                                   for g in j1["_filas"] if g in j2["_filas"]}
                _fila(f"sesion {tn} capa con objetivo {o1} - con {o2} (pareado, "
                      "fuera de muestra): " + "; ".join(
                          f"alfa {g} {_fmt_d(d)}" for g, d in comparacion[tn].items()))
    rj = rejilla(a)
    _sin_privados(ads)
    tabla: dict = {}
    for obj, ad in ads.items():
        cf = ad["configuraciones"]
        tabla[obj] = {}
        for tn, mj in ad["mejor_por_validacion"].items():
            ent = cf.get(f"rango{mj['rango']}/{tn}", {})
            fuentes_ = {"nula": cf.get(f"nula/{tn}"),
                        "azar": cf.get(f"aleatoria/{tn}"),
                        "barajada": cf.get(f"barajada/{tn}", {}).get("juicio"),
                        "entrenada": ent.get("juicio")}
            gradas = next((list(j["gradas"]) for j in fuentes_.values() if j), [])
            tabla[obj][tn] = {}
            for g in gradas:
                tabla[obj][tn][g] = {k: (j["gradas"][g] if j else None)
                                     for k, j in fuentes_.items()}
                _fila(f"sesion {obj} {tn} alfa {g} (contra {base_txt}): " + "; ".join(
                    f"{k} " + (_fmt(d) if d else "sin capa") for k, d in
                    tabla[obj][tn][g].items())
                    + f"; filas del entrenamiento {ent.get('filas')}"
                    + ("" if ent.get("publicada") else " (la entrenada NO se propuso)"))
            sc = {k: (j or {}).get("sobre_combinacion") for k, j in fuentes_.items()}
            if any(sc.values()):
                _fila(f"sesion {obj} {tn} a alfa 1 encima de la mejor tau x min_p "
                      f"(tau {combo[TRAMOS.index(tn)][0][0, 0]:g}, min_p "
                      f"x{combo[TRAMOS.index(tn)][1][0, 0]:g}) contra esa combinacion "
                      "sola: "
                      + "; ".join(f"{k} {_fmt_d(d)}" for k, d in sc.items() if d))
        for tn in TRAMOS:
            if tn not in tabla[obj]:
                _fila(f"sesion {obj} {tn}: sin capa entrenada (ver la fila del "
                      "adaptador)")
    # 3. comparacion con ``inversa`` en las filas de juicio: lo elegido contra tau 1
    # (min_p x1) y contra lo registrado de cada fila; la rejilla (tau por posicion,
    # min_p registrado) se evalua aca con el mismo juez y las mismas filas
    lote = c.lote(Rp.SIN_H5)
    _separar_pedidos(a, lote)
    ctx = Rp.Contexto(lote, a.tau_orden)
    e = Estado(P)
    e.minp_registrada = True
    e.tau_tramo = np.asarray(rj["propuesta"], np.float32)
    S_rej = np.where(dentro, T.evaluar(ctx, e, sel & ~elegir, T.texto(ctx))["block"],
                     0.0).sum(1)
    del lote, ctx
    contra_inversa: dict = {}
    for gn, sg in grupos_cmp.items():
        t = TRAMOS.index(gn.split(" / ")[0])
        if t not in elegidos:
            continue
        k_t, k_tm = elegidos[t]["tau"], elegidos[t]["tau_minp"]
        cand_ = {f"tau {k_t[0]:g} uniforme": S[k_t],
                 f"tau {k_tm[0]:g} min_p x{k_tm[1]:g}": S[k_tm],
                 f"rejilla por posicion {np.round(rj['propuesta'][t], 3).tolist()}":
                     S_rej}
        d = {}
        for nom, s_ in cand_.items():
            d[nom] = {"contra_tau_1": Rp.dif_pareada(s_[sg], S[(1.0, 1.0)][sg],
                                                     ped[sg]),
                      "contra_registrada": Rp.dif_pareada(s_[sg], S0[sg], ped[sg])}
        d["registrada_contra_tau_1"] = Rp.dif_pareada(S0[sg], S[(1.0, 1.0)][sg],
                                                      ped[sg])
        contra_inversa[gn] = d
        _fila(f"sesion contra inversa {gn} (en {_partes_txt(a)[1]}, elegido en "
              f"{_partes_txt(a)[0]}): " + "; ".join(
                  f"{nom}: contra tau 1 {_fmt_d(x['contra_tau_1'])}, contra lo "
                  f"registrado {_fmt_d(x['contra_registrada'])}"
                  for nom, x in d.items() if nom != "registrada_contra_tau_1")
              + f"; lo registrado contra tau 1 "
              f"{_fmt_d(d['registrada_contra_tau_1'])}")
    return {"fuentes": fuentes_sesion, "afilado": afilado, "techo": techo,
            "tau_base": tau_base.tolist(), "adaptadores": ads,
            "objetivo_comparacion": comparacion, "rejilla": rj, "tabla": tabla,
            "contra_inversa": contra_inversa}


def _fmt_d(d) -> str:
    if not d or not d.get("n"):
        return "sin filas"
    return (f"{d['dif']:+.4f} [{d['ic95'][0]:+.4f}, {d['ic95'][1]:+.4f}] "
            f"({d['n']} filas, {d.get('grupos')} pedidos)")


def _sin_privados(x):
    """Quita las claves ``_...`` (arreglos por fila) antes de escribir el JSON."""
    if isinstance(x, dict):
        for k in [k for k in x if isinstance(k, str) and k.startswith("_")]:
            del x[k]
        for v in x.values():
            _sin_privados(v)
    elif isinstance(x, list):
        for v in x:
            _sin_privados(v)


def _config(a) -> dict:
    from vivo.algoritmos import leer_config

    return leer_config(getattr(a, "config", None))


def argumentos(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("modo", choices=("rejilla", "adaptador", "juzgar", "texto",
                                     "posicion0", "rechazo", "aproximaciones",
                                     "validar", "calibrar", "real", "sesion",
                                     "filtros", "inversa", "cota", "fuera16",
                                     "analisis", "memoria", "ventana", "rama",
                                     "pares", "servido", "tabla"))
    ap.add_argument("corrida")
    ap.add_argument("--nombre", default=None)
    ap.add_argument("--taus", default="0.01,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0,"
                    "1.1,1.25,1.5", help="rejilla por posicion (0.01 ~ argmax)")
    ap.add_argument("--taus-uniformes", default="1,0.8,0.6,0.5,0.4,0.3,0.2",
                    help="sesion: tau uniforme por tramo (absoluta)")
    ap.add_argument("--minp-factores", default="1,2,4,8",
                    help="sesion: multiplicador del min_p del borrador (el del "
                    "servidor, /vivo/minp: sobre s / T antes de tau; de 1 a 16)")
    ap.add_argument("--condicion", action="append", default=None,
                    help="inversa: TRAMO=TAU:M (repetible), la condicion 'con' de una "
                    "sesion alternada como variante en todas las filas")
    ap.add_argument("--sin-delta", action="store_true",
                    help="inversa: q reconstruida desde pares en vez de la "
                    "diferencia sobre punt (puede revivir candidatos filtrados)")
    ap.add_argument("--por-condicion", action="store_true",
                    help="inversa y sesion: filas agrupadas por tramo y condicion "
                    "registrada de cada fila (tau y minp_m por posicion), no por "
                    "fragmento (bloques alternados en una captura)")
    ap.add_argument("--objetivo", choices=("tv", "juez"), default=None,
                    help="adaptador: objetivo de entrenamiento (TOML: tv)")
    ap.add_argument("--objetivos", default="juez,tv",
                    help="sesion: un adaptador por objetivo, comparados pareados")
    ap.add_argument("--entrenar", type=float, default=0.7,
                    help="fraccion inicial del tiempo para entrenar (adaptador) o "
                    "elegir tau (rejilla); se mide en el resto")
    ap.add_argument("--tandas", type=int, default=10)
    ap.add_argument("--capa", action="append", help="juzgar: NOMBRE=ARCHIVO")
    ap.add_argument("--tramo", default="pensamiento")
    ap.add_argument("--conjunto", choices=("fijo", "emulado"), default="fijo")
    ap.add_argument("--gradas", default="0.1,0.25,0.5,1.0")
    ap.add_argument("--mc", type=int, default=4)
    ap.add_argument("--fidelidad", type=int, default=200,
                    help="juzgar: filas para medir la causa de candidatos distintos")
    ap.add_argument("--pasos", type=int, default=200, help="pasos de entrenamiento")
    ap.add_argument("--paciencia", type=int, default=None,
                    help="evaluaciones sin mejorar antes de cortar la tanda (TOML: 3)")
    ap.add_argument("--rangos", default="8", help="lista: 8,16,32")
    ap.add_argument("--controles", action="store_true",
                    help="capa al azar de la misma norma y etiquetas barajadas")
    ap.add_argument("--descomponer", action="store_true",
                    help="ganancia por conjunto igual/cambia, solo reordenar, alfa 0")
    ap.add_argument("--extra", default=None,
                    help="otra corrida entera para entrenar (se juzga igual)")
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--muestra", type=int, default=0,
                    help="fuera16: rechazos al azar; analisis: filas de control "
                    "para el juez (0: todos)")
    ap.add_argument("--empujes", type=lambda s: [float(x) for x in s.split(",")],
                    default=None, help="memoria: empujones en log q (p. ej. "
                    "0.5,1,2) medidos con el juez")
    ap.add_argument("--ventanas", type=lambda s: [int(x) for x in s.split(",")],
                    default=None, help="ventana: N (tokens emitidos)")
    ap.add_argument("--ventana-formas", type=lambda s: s.split(","), default=None,
                    help="ventana: plano, decae, conteo")
    ap.add_argument("--raras", type=lambda s: s.split(","), default=None,
                    help="ventana: no, duro500, duro2000, suave (peso por "
                    "frecuencia global de la palabra)")
    ap.add_argument("--dudas", type=lambda s: [float(x) for x in s.split(",")],
                    default=None, help="ventana: umbrales de prob. de la primera "
                    "del borrador; el empujon solo si es menor (0: siempre)")
    ap.add_argument("--un-factor", action="store_true",
                    help="ventana: la primera forma sin raras ni duda en cada N y "
                    "beta, y cada otra forma, rara o duda de a una contra ella")
    ap.add_argument("--lista-vidas", type=lambda s: [int(x) for x in s.split(",")],
                    default=None, help="ventana: lista con puntaje que decae, "
                    "vidas medias en tokens (p. ej. 200,1000,5000)")
    ap.add_argument("--lista-x", type=lambda s: [int(x) for x in s.split(",")],
                    default=None, help="ventana: largo de la lista (50,200,1000)")
    ap.add_argument("--lista-formas", type=lambda s: s.split(","), default=None,
                    help="ventana: plano, tope")
    ap.add_argument("--servidor-n", type=lambda s: [int(x) for x in s.split(",")],
                    default=None, help="ventana: ventana del servidor, N ids unicos "
                    "por recencia con puntaje que decae (p. ej. 50,200,1000,2048)")
    ap.add_argument("--servidor-vidas", type=lambda s: [int(x) for x in
                                                        s.split(",")],
                    default=None, help="ventana: vidas medias del puntaje del "
                    "servidor (200,1000,5000)")
    ap.add_argument("--servidor-formas", type=lambda s: s.split(","), default=None,
                    help="ventana: plano, decae, tope")
    ap.add_argument("--pedido-top", type=lambda s: [int(x) for x in s.split(",")],
                    default=None, help="ventana: empujon a las K mas repetidas del "
                    "pedido, esten o no en la ventana reciente")
    ap.add_argument("--listas", type=lambda s: s.split(","), default=None,
                    help="ventana: listas de ids unicos, p. ej. c512, t512, "
                    "t512-512-128, c64:conteo, c64:puntaje1000")
    ap.add_argument("--lista-ref", type=lambda s: s.split(","), default=None,
                    help="ventana: LISTA=REF, la diferencia apareada de cada lista "
                    "contra otra (por defecto, la de N igual sin :politica)")
    ap.add_argument("--otra-captura", default=None,
                    help="ventana: otra captura que se suma (pedidos aparte)")
    ap.add_argument("--betas-tramo", type=lambda s: s.split(","), default=None,
                    help="ventana: beta plano por tramo para --listas, p. ej. 1/1/2")
    ap.add_argument("--salida-min", type=int, default=0,
                    help="ventana: solo pedidos con al menos estos tokens de salida "
                    "(pedidos.jsonl)")
    ap.add_argument("--largos", type=lambda s: [int(x) for x in s.split(",")],
                    default=None, help="ventana: bordes de --por-largo "
                    "(200,1000 por defecto)")
    ap.add_argument("--chequeo", action="store_true",
                    help="ventana: juez con lo servido contra la n_acept real")
    ap.add_argument("--por-largo", action="store_true",
                    help="ventana: ademas por largo del pedido (tokens emitidos antes "
                    "de la fila: < 200, 200-1000, > 1000)")
    ap.add_argument("--atribuir", type=lambda s: s.split(","), default=None,
                    help="ventana: claves cuya ganancia se reparte por palabra")
    ap.add_argument("--lista-min2", action="store_true",
                    help="ventana: tambien la lista solo con palabras vistas 2 veces")
    ap.add_argument("--pares-vidas", type=lambda s: [int(x) for x in s.split(",")],
                    default=None, help="ventana: pares anterior -> siguiente con "
                    "conteo que decae, vidas medias en tokens")
    ap.add_argument("--empujes-pares", type=lambda s: [float(x) for x in
                                                       s.split(",")],
                    default=None, help="ventana: beta2 de los pares")
    ap.add_argument("--pares-con", type=lambda s: s.split(","), default=None,
                    help="ventana: claves de combinaciones a sumar a los pares")
    ap.add_argument("--sin-juez", action="store_true",
                    help="analisis: solo las cuentas, sin la cabeza")
    ap.add_argument("--fragmentos", default=None,
                    help="numeros de fragmento a usar, p. ej. 1 o 1,2 (una captura)")
    ap.add_argument("--fragmentos-juicio", default=None,
                    help="elegir y entrenar con --fragmentos y juzgar en estos "
                    "(entre sesiones); sin esto, 70/30 por tiempo")
    ap.add_argument("--formas", default="capa8,capa32,capa2048,mlp512",
                    help="cota: capaR (R = 2048: rango completo) o mlpN")
    ap.add_argument("--cortes", default="250,500,1000,2000",
                    help="cota: pasos donde se juzga (curva)")
    ap.add_argument("--fracciones", default="",
                    help="cota: fracciones de filas de entrenamiento (primera forma)")
    ap.add_argument("--lr", type=float, default=1e-3, help="cota: Adam")
    ap.add_argument("--config", default=None,
                    help="TOML que pisa algoritmos.toml (rejilla y adaptador)")
    ap.add_argument("--generar", type=int, default=0,
                    help="aproximaciones: crea una sintetica de N filas en CORRIDA")
    ap.add_argument("--alfas", default="0.02,0.05,0.1,0.25,0.5,1")
    ap.add_argument("--pasos-min", type=float, default=4481.0,
                    help="calibrar: pasos por minuto de la sesion real")
    ap.add_argument("--frac-tramo", type=float, default=0.74,
                    help="calibrar: fraccion de los pasos en el tramo")
    ap.add_argument("--listar", type=int, default=10,
                    help="posicion0: contraejemplos (a = 1 y rechazada) a listar")
    ap.add_argument("--tau-orden", choices=("despues", "antes"), default="despues")
    ap.add_argument("--hilos", type=int, default=None,
                    help="hilos de calculo: OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS "
                    "antes de importar numpy y torch.set_num_threads (sin esto, "
                    "los de las bibliotecas: todos los nucleos)")
    return ap.parse_args(argv)


def _fijar_hilos(n: int | None) -> dict:
    """Fija y verifica los hilos; una fila con lo que quedo."""
    nucleos = os.cpu_count()
    if n is None:
        _fila(f"hilos: sin --hilos (las bibliotecas eligen; {nucleos} nucleos)")
        return {"hilos": None, "nucleos": nucleos}
    if n < 1:
        raise SystemExit(f"--hilos {n}: va >= 1")
    import torch

    torch.set_num_threads(n)
    antes = n == _HILOS_PREVIOS
    for k in _VARS_HILOS:
        os.environ[k] = str(n)   # para procesos hijos; numpy ya esta cargado
    d = {"hilos": n, "nucleos": nucleos, "torch": torch.get_num_threads(),
         "entorno_antes_de_numpy": antes,
         "entorno": {k: os.environ.get(k) for k in _VARS_HILOS}}
    try:
        from threadpoolctl import threadpool_info

        d["numpy_blas"] = sorted({int(x["num_threads"]) for x in threadpool_info()})
    except ImportError:
        d["numpy_blas"] = "threadpoolctl no instalado: sin verificar"
    _fila(f"hilos: {n} de {nucleos} nucleos; torch {d['torch']}; BLAS de numpy "
          f"{d['numpy_blas']}; variables fijadas antes de importar numpy: "
          + ("si" if antes else "NO (importado como modulo: solo torch y procesos "
                                 "hijos)"))
    if d["torch"] != n:
        raise SystemExit(f"--hilos {n}: torch quedo con {d['torch']}")
    return d


def main(argv=None) -> None:
    a = argumentos(argv)
    hilos = _fijar_hilos(a.hilos)
    a.nombre = a.nombre or f"fuera_{a.modo}"
    t0 = time.time()
    if a.modo == "tabla":
        tabla(a)
        return
    res = {"rejilla": rejilla, "adaptador": adaptador, "juzgar": juzgar,
           "texto": texto_modo, "posicion0": posicion0,
           "rechazo": rechazo, "aproximaciones": aproximaciones,
           "validar": validar, "calibrar": calibrar,
           "real": real, "sesion": sesion,
           "filtros": filtros, "inversa": inversa,
           "cota": cota, "fuera16": fuera16, "analisis": analisis,
           "memoria": memoria, "ventana": ventana,
           "rama": rama, "pares": pares, "servido": servido}[a.modo](a)
    _sin_privados(res)
    res["segundos_total"] = time.time() - t0
    res["hilos"] = hilos
    sal = pathlib.Path(a.corrida) / "reproducciones" / a.nombre
    sal.mkdir(parents=True, exist_ok=True)
    escribir_json(sal / "resumen.json", res)
    _fila(f"{a.modo} salida {sal} ({res['segundos_total']:.0f} s)")


if __name__ == "__main__":
    main()
