"""Algoritmos del borrador vivo FUERA DE LINEA sobre una corrida capturada (solo
lee la corrida; escribe en ``CORRIDA/reproducciones/NOMBRE/``).

    fuera_de_linea.py rejilla CORRIDA [--taus 0.4,0.5,...] [--entrenar 0.7] [--nombre N]
    fuera_de_linea.py adaptador CORRIDA [--entrenar 0.7] [--tandas 10] [--nombre N]

``rejilla``: con las filas del primer ``--entrenar`` del tiempo, por tramo y
posicion j, cada tau de la lista solo en j (el resto, la registrada) contra sin
cambios, con importancia sobre el camino registrado y la variante como diferencia
sobre la q registrada (``B.recorrer(delta=True)``): valor, IC95 agrupado por pedido
y ESS; el optimo de la celda (y si cae en el borde de la rejilla). Se propone un
cambio solo con la regla de ``tau_rejilla`` (``margen``, ``exigir_ic``) y ESS
concluyente; la combinacion propuesta se mide en las filas de la eleccion
(optimista) y en el resto del tiempo (no visto al elegir).

``adaptador``: ``adaptador_rapido`` entrenado con las filas del primer ``--entrenar``
del tiempo (validacion interna, parada temprana, regla de no proponer sin mejorar)
y juzgado en el resto: por tramo, la capa publicada contra sin capa en cada grada de
alfa, con la cota del entorno (importancia) y las tres a alfa 1, y la ESS.

Filas ``fila fuera ...``; todo va tambien a ``resumen.json``.
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from vivo import leer  # noqa: E402
from vivo import reproducir as Rp  # noqa: E402
from vivo.estado import NT, TRAMOS, Estado, escribir_json, leer_capa  # noqa: E402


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


def _dif(r1, r0, sel, ped, tn, k="importancia") -> dict:
    d = Rp.dif_pareada(r1.cota(k)[sel], r0.cota(k)[sel], ped[sel])
    e = (r1.ess or {}).get(tn, {})
    d.update({"ess": e.get("ess"), "concluyente": bool(e.get("concluyente"))})
    return d


def _fmt(d) -> str:
    if not d.get("n"):
        return "sin pasos"
    return (f"{d['dif']:+.4f} [{d['ic95'][0]:+.4f}, {d['ic95'][1]:+.4f}] ESS "
            f"{d['ess']}/{d['n']}" + ("" if d["concluyente"] else " NO CONCLUYENTE"))


def _cuentas(info) -> dict:
    return info.get("delta_camino", {})


def rejilla(a) -> dict:
    from vivo.algoritmos import leer_config

    cfg = leer_config()["tau_rejilla"]
    margen = float(cfg.get("margen", 0.01))
    exigir_ic = bool(cfg.get("exigir_ic", True))
    c = leer.Corrida(a.corrida)
    P = c.posiciones
    lote = c.lote(Rp.SIN_H5)
    m = lote.meta
    ctx = Rp.Contexto(lote, a.tau_orden)
    base = Rp.evaluar_real(ctx)
    r0, i0 = Rp.evaluar(ctx, None, 0, a.semilla, base=base)
    ped = m["pedido"].astype(np.int64)
    tau0, aparte = _tau_registrada(m, P)
    # se elige en el primer ``entrenar`` del tiempo y se mide en el resto
    orden = np.argsort(m["t_ns"], kind="stable")
    elegir = np.zeros(len(m), bool)
    elegir[orden[:int(len(orden) * a.entrenar)]] = True
    _fila(f"rejilla {c.ruta.name}: {len(lote)} filas, P = {P}; elige en el primer "
          f"{a.entrenar:.0%} del tiempo ({int(elegir.sum())} filas), mide en el resto"
          f"; regla: concluyente, ganancia >= {margen}"
          + (" e IC95 > 0" if exigir_ic else "") + f"; tau registrada por tramo "
          f"{tau0.tolist()}; filas con otra tau {aparte}; sin cambios: posiciones "
          f"{_cuentas(i0)}")
    taus = [float(x) for x in a.taus.split(",")]
    res: dict = {"taus": taus, "tau_registrada": tau0.tolist(), "margen": margen,
                 "exigir_ic": exigir_ic, "celdas": {}, "optimo": {}}
    propuesta = tau0.copy()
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
                e.tau_tramo = tau0.copy()
                e.tau_tramo[t, j] = v
                r1, i1 = Rp.evaluar(ctx, e, 0, a.semilla, sel=sel, base=base)
                d = _dif(r1, r0, sel, ped, tn)
                d["posiciones"] = _cuentas(i1)
                celdas[f"{v:g}"] = d
            con = {k: d for k, d in celdas.items() if d["n"]}
            opt = max(con, key=lambda k: con[k]["dif"]) if con else None
            borde = opt is not None and float(opt) in (min(taus), max(taus))
            buenas = [k for k, d in con.items() if d["concluyente"]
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
              f"(importancia) en {parte} "
              + ("(los mismos datos con que se eligio: optimista)" if parte ==
                 "eleccion" else "(30 % final, no visto al elegir)") + ": "
              + "; ".join(f"{tn} {_fmt(d)}" for tn, d in
                          res[f"combinada_{parte}"].items()))
    _fila(f"rejilla posiciones de la combinada {_cuentas(i1)}; "
          f"{time.time() - t0:.0f} s")
    return res


def adaptador(a) -> dict:
    from vivo import cabeza as C
    from vivo.algoritmos import Entorno, Ventana, crear, leer_config

    c = leer.Corrida(a.corrida)
    P = c.posiciones
    lote = c.lote()
    m = lote.meta
    cab = Rp.cabeza_de(c, Rp.argumentos([str(c.ruta)]))
    anc = C.anclas(m, lote["emit"])
    orden = np.argsort(m["t_ns"], kind="stable")
    corte = int(len(orden) * a.entrenar)
    ent_i, pru_i = np.sort(orden[:corte]), np.sort(orden[corte:])
    t_corte = float(m["t_ns"][orden[corte]]) / 1e9 if corte < len(orden) else None

    def ventana(todo, idx):
        lt = todo.tomar(idx)
        mm = lt.meta
        return Ventana(float(mm["t_ns"].min()) / 1e9, float(mm["t_ns"].max()) / 1e9,
                       lt, mm["n_acept"].astype(float), mm["alfa"].astype(float),
                       anc[idx])

    v_ent, v_pru = ventana(lote, ent_i), ventana(lote, pru_i)
    del lote  # quedan las dos partes (h5 bf16: ~29 KB por fila con P = 7)
    cfg = leer_config()["adaptador_rapido"]
    cfg.update({"publicar_s": 1e18, "historia_s": 1e18,
                "max_filas": len(ent_i) + 1})
    salida = c.ruta / "reproducciones" / a.nombre
    ent = Entorno(salida, lambda: cab, semilla=a.semilla, cota="importancia")
    alg = crear("adaptador_rapido", {"adaptador_rapido": cfg}, ent)
    _fila(f"adaptador {c.ruta.name}: entrena {len(ent_i)} filas (hasta "
          f"{t_corte}), juzga {len(pru_i)}; rango {alg.rango}, gradas {alg.gradas}")
    t0 = time.time()
    estado = Estado(P)
    for i in range(a.tandas):
        if i == a.tandas - 1:
            alg.publicar_s = 0.0
        alg.paso(v_ent, estado)
    seg = time.time() - t0
    res: dict = {"entrena": int(len(ent_i)), "juzga": int(len(pru_i)),
                 "segundos": seg, "tramos": {}}
    ctx = Rp.Contexto(v_pru.lote, ent.tau_orden, cab, "reducido",
                      anclas_=v_pru.anclas)
    mp = v_pru.lote.meta
    for p in alg.publicadas:
        tn = p["tramo"]
        t = TRAMOS.index(tn)
        tr = alg._t.get(t)
        out = {"pasos": tr.pasos if tr else 0, "validacion": p.get("validacion"),
               "publicada": p.get("publicada"), "motivo": p.get("motivo"),
               "sombra_entrenamiento": p.get("sombra")}
        if p.get("publicada"):
            A, B_ = leer_capa(p["archivo"])
            juez = np.flatnonzero((mp["tramo"] == t) & (mp["grupo"] == 0)
                                  & ctx.valido & (mp["pedido"] >= 0))
            out.update(alg._sombra(t, v_pru, ctx, juez, estado, A, B_))
        res["tramos"][tn] = out
        sm = out.get("sombra")
        _fila(f"adaptador {tn}: {out['pasos']} pasos, validacion "
              f"{out['validacion']}, "
              + ("NO propuesta: " + str(out["motivo"]) if not out["publicada"] else
                 "juzgada en el 30 % final por grada (importancia): "
                 + "; ".join(f"alfa {k} {_fmt(d)}" for k, d in sm["gradas"].items())
                 + f"; a alfa 1 por cota {out.get('sombra_cotas')}; posiciones "
                 f"{(out.get('sombra_info') or {}).get('delta_camino')}"))
    _fila(f"adaptador entrenamiento {seg:.0f} s")
    return res


def argumentos(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("modo", choices=("rejilla", "adaptador"))
    ap.add_argument("corrida")
    ap.add_argument("--nombre", default=None)
    ap.add_argument("--taus", default="0.4,0.5,0.6,0.7,0.8,0.9,1.0,1.1,1.25,1.5")
    ap.add_argument("--entrenar", type=float, default=0.7,
                    help="fraccion inicial del tiempo para entrenar (adaptador) o "
                    "elegir tau (rejilla); se mide en el resto")
    ap.add_argument("--tandas", type=int, default=10)
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--tau-orden", choices=("despues", "antes"), default="despues")
    return ap.parse_args(argv)


def main(argv=None) -> None:
    a = argumentos(argv)
    a.nombre = a.nombre or f"fuera_{a.modo}"
    t0 = time.time()
    res = rejilla(a) if a.modo == "rejilla" else adaptador(a)
    res["segundos_total"] = time.time() - t0
    sal = pathlib.Path(a.corrida) / "reproducciones" / a.nombre
    sal.mkdir(parents=True, exist_ok=True)
    escribir_json(sal / "resumen.json", res)
    _fila(f"{a.modo} salida {sal} ({res['segundos_total']:.0f} s)")


if __name__ == "__main__":
    main()
