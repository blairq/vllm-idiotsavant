# SPDX-License-Identifier: Apache-2.0
"""Borrador vivo (B), prueba general de las herramientas de afuera
(``tools/idiotsavant/qwen4/vivo/``): tanda ``vivo`` del panel.

    lanzar_q4.py pruebas --tanda vivo --cpu --fondo

Sobre dos corridas sinteticas con el formato real, una con P = 5 posiciones y otra
con P = 7 (``sintetica.py``, escritas con el
escritor del servidor) y una cabeza chica propia:

* lectura: fragmentos cerrados y un ``.parcial`` cortado con la cabecera en N = 0
  (N por tamano), ida y vuelta contra lo escrito, bf16 <-> float32 como torch
  (``vivo formato``);
* lm_head int8 emulado: mismos bits que ``lm_head_int8_q4.emular`` y los mismos
  signos (``vivo lm_head``);
* reproductor: autocontrol (formula cerrada del rechazo block contra el rechazo
  sorteado tal cual del generador) dentro de su intervalo, la reconstruccion de q
  desde ``pares`` cerca de ``punt``, y una tau mejor que 1 donde el modelo es mas
  agudo o mas plano que el borrador (``vivo reproducir``, ``vivo tau``);
* ``tau_rejilla`` mueve la tau hacia donde gana (``vivo tau_rejilla``);
* ``adaptador_rapido`` aprende el desvio del modelo: su version sube la aceptacion
  reproducida de los pedidos apartados (``vivo adaptador``);
* ``vigia``: carga con sombra positiva, sube por la escalera con confirmaciones,
  baja de golpe ante una caida contra el control y se detiene tras N vueltas atras
  (``vivo vigia``);
* controlador: ``--simular`` con los tres algoritmos escribe ``serie``, ``eventos`` y
  ``resumen.json``; ``informe.py`` tabla, eventos, comparar y ``limpiar``; las
  ordenes por HTTP contra un servidor falso con la clave de la variable de entorno
  y el cambio de rutas host/contenedor (``vivo controlador``, ``vivo informe``,
  ``vivo http``).
"""

import http.server
import json
import os
import pathlib
import shutil
import sys
import threading
import time

import numpy as np
import pytest
import torch

RAIZ = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "tools" / "idiotsavant" / "qwen4"))

from vivo import cabeza as C  # noqa: E402
from vivo import controlador as Ct  # noqa: E402
from vivo import informe as I  # noqa: E402
from vivo import leer  # noqa: E402
from vivo import reproducir as Rp  # noqa: E402
from vivo import sintetica  # noqa: E402
from vllm.idiotsavant.vivo import captura  # noqa: E402
from vivo.algoritmos import Entorno, Ventana, crear, leer_config  # noqa: E402
from vivo.estado import Estado, Orden, leer_capa  # noqa: E402

FILAS = 1600


def fila(texto: str) -> None:
    print(f"\nfila {texto}", flush=True)


@pytest.fixture(scope="module", params=[5, 7], ids=["P5", "P7"])
def corrida(request, tmp_path_factory):
    t0 = time.time()
    P = request.param
    ruta = sintetica.generar(tmp_path_factory.mktemp(f"vivo{P}") / "20261215-120000",
                             filas=FILAS, pedidos=8, frag_filas=600,
                             dejar_parcial=True, dt=0.25, posiciones=P,
                             largo_medio=50)
    fila(f"vivo sintetica P={P}: {FILAS} filas en {time.time() - t0:.0f} s")
    return ruta


def _args(ruta, *extra):
    return Rp.argumentos([str(ruta), *extra])


def test_formato(corrida, tmp_path):
    c = leer.Corrida(corrida)
    frs = c.fragmentos()
    parciales = [f for f in frs if f.parcial]
    assert len(parciales) == 1, [f.carpeta.name for f in frs]
    hdr = leer._cabecera(parciales[0].carpeta / "meta.npy")
    assert hdr[0][0] == 0, "el .parcial tenia que quedar con la cabecera en N = 0"
    total = sum(f.n for f in frs)
    assert total == FILAS, (total, [(f.carpeta.name, f.n) for f in frs])
    for f in frs:
        if f.parcial:
            continue
        for k in leer.PASOS:
            assert np.array_equal(np.load(f.carpeta / f"{k}.npy"), f.arreglo(k)), k
    lote = c.lote()
    P = c.posiciones
    assert P == int(json.loads((corrida / "ficha.json").read_text())["posiciones"])
    assert len(lote) == FILAS and lote["h5"].shape == (FILAS, P, 2048)
    assert lote["obj_ids"].shape == (FILAS, P + 1, 16)
    assert lote["pares"].shape == (FILAS, P, 16, 16)
    assert lote.meta["tau"].shape == (FILAS, P)
    m = lote.meta
    assert (m["n_emit"] == m["n_acept"] + 1).all()
    h = lote["h5"][:4]
    ref = torch.from_numpy(h.copy()).view(torch.bfloat16).float().numpy()
    assert np.array_equal(leer.bf16_a_f32(h), ref)
    x = np.random.default_rng(1).normal(0, 3, (1000,)).astype(np.float32)
    assert np.array_equal(leer.f32_a_bf16(x),
                          torch.from_numpy(x).to(torch.bfloat16).view(torch.int16)
                          .numpy())
    assert len(c.pedidos()) > 0 and len(c.serie()) > 0
    # cerrar el .parcial (en una copia) con captura.recuperar_parcial: mismas filas
    copia = tmp_path / corrida.name
    shutil.copytree(corrida / "pasos", copia / "pasos")
    shutil.copy(corrida / "ficha.json", copia)
    cerrados = leer.Corrida(copia).recuperar()
    c2 = leer.Corrida(copia)
    assert len(cerrados) == 1 and not any(f.parcial for f in c2.fragmentos())
    l2 = c2.lote()
    assert all(np.array_equal(l2[k], lote[k]) for k in leer.PASOS)
    fila(f"vivo formato ok P={P}: {len(frs)} fragmentos ({parciales[0].n} filas del "
         f".parcial por tamano, iguales tras recuperar_parcial), {total} filas, ida "
         f"y vuelta igual")


def test_lm_head():
    from vllm.idiotsavant import lm_head_int8_q4 as L

    assert np.array_equal(C.signos(), L.signos().numpy())
    g = torch.Generator().manual_seed(0)
    xq = torch.randint(-127, 128, (8, 2048), generator=g, dtype=torch.int32)
    xq[0] = 127
    q = torch.randint(-127, 128, (64, 2048), generator=g, dtype=torch.int32)
    q[:4] = 127
    q[4:8] = -127
    sx = torch.rand(8, generator=g) * 0.01
    s = torch.rand(64, generator=g) * 0.01
    ref = L.emular(xq.to(torch.int8), sx, q.to(torch.int8), s).float()
    cab = C.Cabeza.__new__(C.Cabeza)
    mio = cab._producto(xq.float(), sx, q.float(), s)
    assert torch.equal(mio, ref)
    fila("vivo lm_head ok: producto en dos mitades fp32 = emular (bits), signos "
         "iguales")


def test_reproducir(corrida):
    r = Rp.principal(_args(corrida, "--nombre", "auto", "--mc", "4",
                           "--fidelidad", "200", "--fidelidad-cabeza"))
    ac = r["autocontrol"]
    lo, hi = ac["ic95"]
    fila(f"vivo reproducir autocontrol esperado {ac['media_a']:.4f} real "
         f"{ac['media_b']:.4f} dif {ac['dif']:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    # el IC95 tiene que contener 0 (o el desvio ser menor que el 1 % de la media)
    assert lo <= 0 <= hi or abs(ac["dif"]) < 0.01 * ac["media_b"], ac
    # sin cambios por recorrido (q rehecha desde pares, tokens sorteados de nuevo):
    # con "reusar" es exacto en la sintetica (ver test_tau); "truncar" es cota baja
    s1 = r["sin_cambios_recorrido_reusar"]
    st = r["sin_cambios_recorrido"]
    fila(f"vivo reproducir sin cambios (reusar) dif {s1['dif']:+.4f} IC95 "
         f"{s1['ic95']}; truncar {st['dif']:+.4f}; acept/paso real "
         f"{s1['media_b']:.3f}")
    assert (s1["ic95"][0] <= 0 <= s1["ic95"][1]
            or abs(s1["dif"]) < 0.02 * s1["media_b"]), s1
    # importancia sobre el camino registrado, sin cambios: tiene que dar lo real
    for k in ("importancia",):
        si = r[f"sin_cambios_{k}"]
        fila(f"vivo reproducir sin cambios ({k}) dif {si['dif']:+.4f} IC95 "
             f"{si['ic95']}; ESS {si['ess']}")
        assert (si["ic95"][0] <= 0 <= si["ic95"][1]
                or abs(si["dif"]) < 0.02 * si["media_b"]), si
    fid = r["fidelidad"]
    fila(f"vivo reproducir fidelidad tv {fid['q_recorrido_vs_punt_tv_media']:.2e} "
         f"cand {fid['cand_desde_h5']} pares {fid['pares_desde_h5']}")
    assert fid["q_recorrido_vs_punt_tv_media"] < 0.01, fid
    assert fid["cand_desde_h5"]["mismo_conjunto"] == 1.0, fid
    assert fid["pares_desde_h5"]["max_dif"] < 0.05, fid
    sal = corrida / "reproducciones" / "auto"
    assert (sal / "resumen.json").is_file() and (sal / "eventos.jsonl").is_file()
    assert list((sal / "serie").glob("*.jsonl"))


def test_tau(corrida):
    # sintetica: beta 1.5 en pensamiento (modelo mas agudo: tau < 1 gana) y 0.7 en
    # herramienta (mas plano: tau > 1 gana). Se juzga con la cota "reusar": en la
    # sintetica la p del modelo de cada fila no depende del prefijo (salvo las
    # penalizaciones), asi que es la cuenta exacta; "truncar" es una cota baja que
    # castiga a la variante que mas se aparta de lo realizado y se informa aparte.
    P = leer.Corrida(corrida).posiciones
    r = Rp.principal(_args(corrida, "--nombre", "tau", "--mc", "4", "--fidelidad",
                           "0", "--tau", "pensamiento:" + ",".join(["0.7"] * P),
                           "--tau", "herramienta:" + ",".join(["1.4"] * P)))
    d = r["variante_vs_sin_cambios_reusar"]
    dt = r["variante_vs_sin_cambios"]
    fila(f"vivo tau P={P} variante contra sin cambios (reusar) {d['dif']:+.4f} "
         f"IC95 {d['ic95']}; truncar {dt['dif']:+.4f} IC95 {dt['ic95']}")
    assert d["ic95"][0] > 0, d
    for k in ("importancia",):
        di = r[f"variante_vs_sin_cambios_{k}"]
        ok = _coinciden(di, d)
        fila(f"vivo tau P={P} {k} {di['dif']:+.4f} IC95 {di['ic95']} contra reusar "
             f"{d['dif']:+.4f}: {'coinciden' if ok else 'NO coinciden'}; ESS "
             f"{di['ess']}{'' if di['concluyente'] else ' NO CONCLUYENTE'}")
        assert ok and di["concluyente"], (di, d)


def _coinciden(a: dict, b: dict) -> bool:
    """Dos estimaciones de la misma diferencia, dentro de sus intervalos juntos."""
    ha = (a["ic95"][1] - a["ic95"][0]) / 2
    hb = (b["ic95"][1] - b["ic95"][0]) / 2
    return abs(a["dif"] - b["dif"]) <= (ha * ha + hb * hb) ** 0.5


def test_tau_rejilla(corrida):
    cfg = leer_config()
    # la corrida sintetica dura ~50 s: decisiones cada 5 s sobre lo acumulado. Con
    # "importancia" (camino registrado, sin sorteo: mc 0) cada comparacion es
    # apareada fila a fila y sin ruido de Monte Carlo.
    cfg["tau_rejilla"].update({"cada_s": 5, "ventana_s": 60, "min_pasos": 80,
                               "mc": 0})  # margen y exigir_ic: los del TOML
    p = corrida / "cfg_tau.toml"
    p.write_text("[tau_rejilla]\n" + "\n".join(
        f"{k} = {str(v).lower() if isinstance(v, bool) else v}"
        for k, v in cfg["tau_rejilla"].items()) + "\n")
    a = Ct.argumentos(["--simular", str(corrida), "--nombre", "rejilla",
                       "--algoritmos", "tau_rejilla", "--config", str(p),
                       "--cada", "5", "--mc", "0", "--cota", "importancia"])
    res = Ct.simular(a)
    tau = np.array(res["estado_final"]["tau_tramo"])
    d = res["politica_vs_sin_cambios"]
    fila(f"vivo tau_rejilla tau final {tau.round(2).tolist()}; politica contra sin "
         f"cambios {d['dif']:+.4f} IC95 {d['ic95']}; {res['ordenes']} ordenes")
    assert res["ordenes"] > 0
    assert tau[0].mean() < 1.0 and tau[2].mean() > 1.0, tau
    assert d["dif"] > 0, d


def _adaptador(ruta, cota="reusar", **cambios):
    c = leer.Corrida(ruta)
    lote = c.lote()
    m = lote.meta
    cfg = leer_config()["adaptador_rapido"]
    cfg.update({"publicar_s": 0, "tope_distancia": 10.0, "pasos_por_tanda": 50,
                "min_filas": 50, "min_sombra": 30, "apartado_pct": 25,
                "min_validacion": 30, **cambios})
    cab = Rp.cabeza_de(c, Rp.argumentos([str(ruta)]))
    ent = Entorno(ruta / "reproducciones" / "adaptador", lambda: cab, cota=cota)
    alg = crear("adaptador_rapido", {"adaptador_rapido": cfg}, ent)
    anc = C.anclas(m, lote["emit"])
    v = Ventana(float(m["t_ns"].min()) / 1e9, float(m["t_ns"].max()) / 1e9, lote,
                m["n_acept"].astype(float), m["alfa"].astype(float), anc)
    return c, lote, cab, alg, anc, v


def _fmt_gradas(sm) -> str:
    return "; ".join(f"alfa {a} {g['dif']:+.4f} IC95 [{g['ic95'][0]:+.4f}, "
                     f"{g['ic95'][1]:+.4f}] ESS {g['ess']}"
                     + ("" if g["concluyente"] else " NO CONCLUYENTE")
                     for a, g in sm["gradas"].items())


def test_adaptador(corrida):
    c, lote, cab, alg, anc, v = _adaptador(corrida)
    m = lote.meta
    P = c.posiciones
    # la capa "oraculo" de la sintetica (h_obj = h + (hU)W, sin la beta): el camino
    # de evaluacion con capa tiene que verla ganar; si no, el defecto es de la
    # evaluacion y no del entrenamiento. Con importancia, en cada alfa de la escalera
    U, W = leer_capa(corrida / c.ficha["sintetica"]["oraculo"]["pensamiento"])
    ctx = Rp.Contexto(lote, "despues", cab, "reducido", anclas_=anc)
    sel = (m["tramo"] == 0) & (m["grupo"] == 0)
    e0 = Estado(P)
    base = Rp.evaluar_real(ctx)
    r0, _ = Rp.evaluar(ctx, e0, 2, 0, sel=sel, base=base)
    ped = m["pedido"]
    orac, ess = {}, {}
    for a in (0.1, 0.25, 1.0):
        e1 = Estado(P)
        e1.pesos[1], e1.ranura_tramo[0], e1.alfa_tramo[0] = (U, W), 1, a
        r1, _ = Rp.evaluar(ctx, e1, 2, 0, sel=sel, base=base)
        orac[a] = {k: Rp.dif_pareada(r1.cota(k)[sel], r0.cota(k)[sel], ped[sel])
                   for k in Rp.COTAS}
        ess[a] = r1.ess["pensamiento"]
        fila(f"vivo adaptador oraculo (U, W de la sintetica) a alfa {a} contra sin "
             "capa: " + "; ".join(f"{k} {d['dif']:+.4f} IC95 [{d['ic95'][0]:+.4f}, "
                                  f"{d['ic95'][1]:+.4f}]" for k, d in orac[a].items())
             + f"; ESS pensamiento {ess[a]}")
    t0 = time.time()
    ordenes = []
    for _ in range(3):
        ordenes = alg.paso(v, Estado(P))
    seg = time.time() - t0
    pub = [p for p in alg.publicadas if p["tramo"] == "pensamiento" and p["publicada"]]
    assert pub, alg.publicadas
    ult = pub[-1]
    A, B_ = leer_capa(ult["archivo"])
    assert A.shape == (2048, alg.rango) and B_.shape == (alg.rango, 2048)
    # la perdida de entrenamiento en los apartados: sin capa, entrenada y oraculo
    _, _, sombra = alg._datos(v, ctx, 0)
    tau = np.ones((len(lote), P), np.float32)
    perd = {n_: alg.perdida_media(0, lote, sombra, ctx.obj, anc, tau, a_, b_)
            for n_, (a_, b_) in {"sin_capa": (np.zeros_like(A), np.zeros_like(B_)),
                                 "entrenada": (A, B_), "oraculo": (U, W)}.items()}
    sm = ult["sombra"]
    fila(f"vivo adaptador rango {alg.rango}, {alg._t[0].pasos} pasos en {seg:.0f} s, "
         f"validacion {ult['validacion']}; perdida en apartados "
         + ", ".join(f"{k} {x:.4f}" for k, x in perd.items())
         + f"; sombra (apartados, {sm['cota']}) por grada: {_fmt_gradas(sm)}; "
         f"a alfa 1 por cota {ult['sombra_cotas']}")
    assert orac[1.0]["reusar"]["dif"] > 0, orac
    assert _coinciden(orac[1.0]["importancia"], orac[1.0]["reusar"]), orac
    assert ess[0.1]["ess"] >= ess[1.0]["ess"], ess
    assert ult["validacion"]["nueva"] < ult["validacion"]["vigente"], ult
    assert perd["entrenada"] < perd["sin_capa"], perd
    assert sm["dif"] > 0, sm
    assert set(sm["gradas"]) == {f"{a:g}" for a in alg.gradas}, sm
    assert all(o.ruta == "/vivo/externo" for o in ordenes)


def test_adaptador_dificil(tmp_path):
    """El caso dificil: h isotropo en las 2048 dimensiones y pocos datos. El desvio
    existe pero no hay de donde aprenderlo: lo correcto es no proponer nada (la
    validacion interna no mejora a la vigente) y no empeorar."""
    t0 = time.time()
    ruta = sintetica.generar(tmp_path / "20261215-130000", filas=800, pedidos=8,
                             frag_filas=600, dt=0.25, posiciones=5, largo_medio=20,
                             dim_h=None)
    c, lote, cab, alg, anc, v = _adaptador(ruta, min_validacion=20)
    for _ in range(3):
        alg.paso(v, Estado(c.posiciones))
    ev = [p for p in alg.publicadas if p["tramo"] == "pensamiento"]
    pub = [p for p in ev if p["publicada"]]
    tr = alg._t.get(0)
    fila(f"vivo adaptador dificil (h isotropo, 800 filas) {time.time() - t0:.0f} s: "
         f"{tr and tr.pasos} pasos, {len(ev)} evaluaciones, {len(pub)} propuestas; "
         + "; ".join(f"validacion {p['validacion']}"
                     + (f", sombra {_fmt_gradas(p['sombra'])}"
                        if p.get("sombra") else "") for p in ev))
    assert tr is not None and tr.pasos > 0 and ev, alg.publicadas
    assert all("validacion" in p for p in ev), ev
    assert not pub, pub


def _ventana(t0, t1, tramo, dif, alfa, n=60, base=2.0):
    m = np.zeros(2 * n, dtype=captura.meta(7))
    m["t_ns"] = np.linspace(t0, t1, 2 * n) * 1e9
    m["tramo"] = tramo
    m["grupo"][n:] = 1
    m["n_prop"] = 7
    acept = np.r_[np.full(n, base + dif), np.full(n, base)]
    al = np.r_[np.full(n, alfa), np.zeros(n)]
    return Ventana(t0, t1, leer.Lote({"meta": m}, np.zeros((2 * n, 2), np.int64)),
                   acept, al)


def test_vigia():
    cfg = leer_config()["vigia"]
    cfg.update({"sub_s": 10, "n_sub": 4, "min_sub": 3, "confirmar": 2,
                "min_entre_cambios_s": 0, "max_vueltas": 2})
    vg = crear("vigia", {"vigia": cfg}, Entorno(pathlib.Path("/nada")))
    e = Estado(7)
    t = 0.0
    for _ in range(4):  # linea de base en el ancla
        assert vg.paso(_ventana(t, t + 10, 0, 0.0, 0.0), e) == []
        t += 10
    e.externo["entrenador/0"] = {"version": 1, "archivo": "/x/v000001.safetensors",
                                 "sombra": {"n": 500, "dif": 0.2, "ic95": [0.1, 0.3]}}
    os_ = vg.paso(_ventana(t, t + 10, 0, 0.0, 0.0), e)
    t += 10
    rutas = [o.ruta for o in os_]
    assert "/vivo/ranura" in rutas and "/vivo/alfa" in rutas, rutas
    for o in os_:
        if o.tipo != "ranura":
            e.aplicar(o)
    assert e.alfa_tramo[0] == 0.1
    alfas = [0.1]
    for _ in range(30):
        a = alfas[-1]
        for o in vg.paso(_ventana(t, t + 10, 0, 0.3, a), e):
            if o.tipo == "alfa":
                alfas.append(o.cuerpo["alfa"])
        t += 10
    fila(f"vivo vigia escalera {alfas}; estado {vg.estado_publico()['pensamiento']}")
    assert alfas == [0.1, 0.25, 0.5, 1.0], alfas
    assert vg.estado_publico()["pensamiento"]["estado"] == "estable"
    # caida contra el control: abajo de golpe
    caida = []
    for _ in range(3):
        caida += vg.paso(_ventana(t, t + 10, 0, -0.4, 1.0), e)
        t += 10
    al = [o for o in caida if o.tipo == "alfa"]
    assert al and al[0].cuerpo["alfa"] == 0.0 and "caida" in al[0].cuerpo["motivo"]
    st = vg.estado_publico()["pensamiento"]
    assert st["vueltas_atras"] == 1, st
    # segunda version, segunda caida: detenido (max_vueltas = 2)
    e.externo["entrenador/0"] = {"version": 2, "archivo": "/x/v000002.safetensors",
                                 "sombra": {"n": 500, "dif": 0.3, "ic95": [0.2, 0.4]}}
    vg.paso(_ventana(t, t + 10, 0, 0.0, 0.0), e)
    t += 10
    for _ in range(4):
        vg.paso(_ventana(t, t + 10, 0, -0.4, 0.1), e)
        t += 10
    st = vg.estado_publico()["pensamiento"]
    fila(f"vivo vigia caida -> alfa 0 con motivo; tras 2 vueltas atras: {st}")
    assert st["estado"] == "detenido", st
    motivos = [d["motivo"] for d in vg.decisiones]
    assert all(motivos), motivos


def test_vigia_gradas():
    """La sombra por grada: se carga en la grada concluyente y positiva mas chica y
    no se sube a una grada cuya sombra no concluye, aunque el control en vivo gane."""
    cfg = leer_config()["vigia"]
    cfg.update({"sub_s": 10, "n_sub": 4, "min_sub": 3, "confirmar": 2,
                "min_entre_cambios_s": 0, "escalera": [0.1, 0.25, 0.5, 1.0]})

    def g(dif, lo, conc=True, ess=500.0):
        return {"n": 400, "dif": dif, "ic95": [lo, dif + (dif - lo)], "ess": ess,
                "concluyente": conc}

    def sombra(gradas):
        return {**gradas["1"], "gradas": gradas}

    nada = sombra({"0.1": g(0.01, -0.01), "0.25": g(0.03, 0.01, False, 80.0),
                   "0.5": g(0.05, 0.02, False, 40.0), "1": g(0.1, 0.05, False, 9.0)})
    vg = crear("vigia", {"vigia": cfg}, Entorno(pathlib.Path("/nada")))
    e = Estado(7)
    t = 0.0
    for _ in range(4):
        vg.paso(_ventana(t, t + 10, 0, 0.0, 0.0), e)
        t += 10
    e.externo["entrenador/0"] = {"version": 1, "archivo": "/x/v1", "sombra": nada}
    assert vg.paso(_ventana(t, t + 10, 0, 0.0, 0.0), e) == []
    t += 10
    # 0,1 no es positiva, 0,25 si y concluye: se carga en 0,25; 0,5 no concluye
    media = sombra({"0.1": g(0.01, -0.01), "0.25": g(0.04, 0.01),
                    "0.5": g(0.08, 0.02, False, 60.0), "1": g(0.15, 0.05, False, 9.0)})
    e.externo["entrenador/0"] = {"version": 2, "archivo": "/x/v2", "sombra": media}
    os_ = vg.paso(_ventana(t, t + 10, 0, 0.0, 0.0), e)
    t += 10
    al = [o.cuerpo["alfa"] for o in os_ if o.tipo == "alfa"]
    assert al == [0.25], al
    for _ in range(12):
        for o in vg.paso(_ventana(t, t + 10, 0, 0.3, 0.25), e):
            assert o.tipo != "alfa", o.cuerpo
        t += 10
    dec = [d for d in vg.decisiones if d["decision"] == "quedarse"]
    fila(f"vivo vigia gradas: ninguna concluyente -> no carga; carga en alfa {al}; "
         f"ganancia en vivo con 0,5 no concluyente -> "
         f"{dec[0]['motivo'] if dec else dec}")
    assert len(dec) == 1 and vg.estado_publico()["pensamiento"]["grada"] == 1, dec


def test_controlador_simular_e_informe(corrida, tmp_path):
    cfg = tmp_path / "cfg.toml"
    cfg.write_text("[tau_rejilla]\ncada_s = 30\nmin_pasos = 80\n"
                   "[adaptador_rapido]\npublicar_s = 30\nmin_filas = 50\n"
                   "pasos_por_tanda = 5\nmin_sombra = 20\ntope_distancia = 1.0\n"
                   "[vigia]\nsub_s = 10\nmin_sub = 2\nmin_entre_cambios_s = 0\n")
    a = Ct.argumentos(["--simular", str(corrida), "--nombre", "todo", "--cada", "15",
                       "--mc", "2", "--config", str(cfg)])
    t0 = time.time()
    res = Ct.simular(a)
    sal = corrida / "reproducciones" / "todo"
    assert (sal / "resumen.json").is_file() and list((sal / "serie").glob("*.jsonl"))
    ev = leer.Corrida(sal).eventos()
    assert ev and all({"t", "origen", "tipo", "antes", "despues", "motivo"} <= set(x)
                      for x in ev)
    fila(f"vivo controlador simular {time.time() - t0:.0f} s, {res['ordenes']} ordenes"
         f", {len(ev)} eventos, politica {res['politica_vs_sin_cambios']['dif']:+.4f}")
    filas, origen = I.tabla(sal, 30)
    assert origen == "serie" and filas
    filas_c, origen_c = I.tabla(corrida, 30)
    assert origen_c == "serie" and filas_c
    I.eventos(sal)
    comp = I.comparar(corrida / "reproducciones" / "auto", sal, 30)
    assert comp
    # limpiar: conserva las N mas nuevas, nunca la que se toco hace poco
    base = tmp_path / "corridas"
    viejas = []
    for i in range(5):
        p = base / f"2026121{i}-000000"
        (p / "pasos").mkdir(parents=True)
        (p / "ficha.json").write_text("{}")
        viejas.append(p)
    (base / "capas").mkdir()
    for p in viejas[:4]:
        for x in [p, p / "ficha.json", p / "pasos"]:
            os.utime(x, (time.time() - 7200, time.time() - 7200))
    borradas = I.limpiar(base, conservar=2, activa_min=30)
    assert [b.name for b in borradas] == [v.name for v in viejas[:3]]
    assert (base / "capas").is_dir() and viejas[3].is_dir() and viejas[4].is_dir()
    fila("vivo informe ok: tabla de corrida y reproduccion, eventos, comparar; "
         "limpiar conservo 2 y la carpeta capas")


class _Falso(http.server.BaseHTTPRequestHandler):
    recibidos: list = []

    def log_message(self, *a):
        pass

    def _responder(self, d):
        b = json.dumps(d).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        self.recibidos.append(("GET", self.path, self.headers.get("Authorization"),
                               None))
        self._responder({"tau_tramo": [[1.0] * 5] * 3, "alfa_tramo": [0.0] * 3,
                         "ranura_tramo": [0] * 3, "version_ranura": [0] * 8,
                         "carpeta": "/cont/corridas/x", "commit": "c", "rama": "r"})

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        cuerpo = json.loads(self.rfile.read(n))
        self.recibidos.append(("POST", self.path, self.headers.get("Authorization"),
                               cuerpo))
        self._responder({"tipo": self.path.rsplit("/", 1)[1], "resultados": [{}]})


def test_http(monkeypatch):
    srv = http.server.HTTPServer(("127.0.0.1", 0), _Falso)
    hilo = threading.Thread(target=srv.serve_forever, daemon=True)
    hilo.start()
    try:
        monkeypatch.setenv("VIVO_CLAVE_PRUEBA", "secreto-de-prueba")
        cli = Ct.Cliente(f"http://127.0.0.1:{srv.server_port}", "VIVO_CLAVE_PRUEBA",
                         [("/host/datos", "/cont")])
        est = Estado.de_json(cli.estado())
        assert est.posiciones == 5 and est.tau_tramo.shape == (3, 5)
        with pytest.raises(ValueError):  # servidor con 5 y corrida con 7
            Estado.de_json(cli.estado(), 7)
        with pytest.raises(ValueError):  # tau con otra cantidad de posiciones
            est.aplicar(Orden("/vivo/temperatura", {"tramo": 0, "valores": [1.0] * 7}))
        assert cli.al_host("/cont/corridas/x") == "/host/datos/corridas/x"
        ordenes = [
            Orden("/vivo/temperatura", {"tramo": 0, "valores": [0.9] * 5,
                                        "motivo": "m"}),
            Orden("/vivo/ranura", {"ranura": 1, "archivo":
                                   "/host/datos/capas/pensamiento/v1.safetensors",
                                   "version": 1, "motivo": "m"}),
            Orden("/vivo/alfa", {"tramo": 0, "alfa": 0.25, "ranura": 1,
                                 "motivo": "m"}),
            Orden("/vivo/externo", {"origen": "vigia", "tramo": 0,
                                    "valores": {"estado": 1}, "motivo": "m"}),
        ]
        for o in ordenes:
            cli.mandar(o)
        rec = _Falso.recibidos
        assert [r[1] for r in rec] == ["/vivo/estado", "/vivo/estado",
                                       "/vivo/temperatura",
                                       "/vivo/ranura", "/vivo/alfa", "/vivo/externo"]
        assert all(r[2] == "Bearer secreto-de-prueba" for r in rec)
        assert rec[3][3]["archivo"] == "/cont/capas/pensamiento/v1.safetensors"
        assert rec[2][3] == ordenes[0].cuerpo
        fila("vivo http ok: GET /vivo/estado y los 4 POST con la clave de la "
             "variable de entorno y la ruta del contenedor")
    finally:
        srv.shutdown()


def test_block_condicionado():
    """Exacto, por enumeracion (V = 4, P = 3, p y q que dependen del prefijo): con
    la regla ``block`` de ``borrador.aceptacion``, P(L >= i | borrador x_1..i) =
    r_i = min(1, r_{i-1} p_i / q_i); y q(x_1..i) r_i / p(x_1..i) = min(1,
    min_k prod_{m<=k} q_m / p_m), la forma que usa ``texto.py``."""
    from itertools import product

    from vivo import borrador as Bo

    V, P = 4, 3
    rng = np.random.default_rng(3)
    tabla_p, tabla_q = {}, {}

    def dist(tabla, pref):
        if pref not in tabla:
            tabla[pref] = rng.dirichlet(np.full(V, 0.7))
        return tabla[pref]

    caminos = list(product(range(V), repeat=P))
    R = len(caminos)
    ids = np.tile(np.arange(V), (R, P + 1, 1))
    pp = np.zeros((R, P + 1, V))
    lq = np.zeros((R, P, V))
    for r, x in enumerate(caminos):
        for j in range(P + 1):
            pp[r, j] = dist(tabla_p, x[:j])
        for j in range(P):
            lq[r, j] = np.log(dist(tabla_q, x[:j]))
    obj = Bo.Objetivo(ids, pp, ids[:, :, 0], np.ones((R, P + 1), bool))
    x = np.asarray(caminos)
    pm = Bo.aceptacion(obj, np.arange(R), x, ids[:, :P], lq, np.full(R, P),
                       np.zeros(R, bool))["truncar"][1]
    peor = 0.0
    for i in range(1, P + 1):
        for pref in product(range(V), repeat=i):
            sel = [r for r, c in enumerate(caminos) if c[:i] == pref]
            qr = np.array([np.prod([np.exp(lq[r, m, x[r, m]]) for m in range(i, P)])
                           for r in sel])
            lado = float((qr * pm[sel, i - 1]).sum())
            ri, qx, px, ming = 1.0, 1.0, 1.0, 1.0
            for m in range(i):
                pm_ = tabla_p[pref[:m]][pref[m]]
                qm_ = tabla_q[pref[:m]][pref[m]]
                ri = min(1.0, ri * pm_ / qm_)
                qx, px = qx * qm_, px * pm_
                ming = min(ming, qx / px)
            peor = max(peor, abs(lado - ri), abs(qx * ri / px - ming))
    fila(f"vivo block condicionado al prefijo: max |P(L>=i | x_1..i) - r_i| y "
         f"|q r / p - min prod q/p| = {peor:.2e} ({R} caminos)")
    assert peor < 1e-9, peor
