# SPDX-License-Identifier: Apache-2.0
"""Borrador vivo (B), pruebas ESTADISTICAS de las herramientas de afuera sobre el
generador sintetico (``vivo/sintetica.py``, congelado: no se toca salvo para
corregir un error demostrado): tanda lenta ``vivo_estadistico``.

    lanzar_q4.py pruebas --tanda vivo_estadistico --cpu --fondo

Una sola corrida, P = 7, semilla fija. Tamano: con 1600 filas el IC95 del
autocontrol tenia +-0,047 (error agrupado por pedido), o sea una desviacion efectiva
de ~0,96 aceptados por fila. El efecto mas chico que se pide ver es el de tau en el
generador (+0,02 aceptados/paso con reusar): para 80 % de potencia a dos colas,
n = ((1,96 + 0,84) 0,96 / 0,02)^2 ~ 18 000 filas; con 12 000 el efecto de 0,024
medido antes tiene ~80 %. Pedidos cortos (``largo_medio`` 50): ~240 pedidos, para
que el error agrupado tenga grados de libertad. Lo que se afirma:

* autocontrol, sin cambios (reusar, el juez del texto emitido y la importancia)
  y el evaluador del texto (``block``) contienen lo real;
* tau sube donde el modelo es mas agudo y baja donde es mas plano: el juez del
  texto (principal) lo ve con IC > 0; la importancia (secundaria) coincide con
  reusar;
* ``tau_rejilla`` (escala + pendiente, validacion diferida) con el juez mueve hacia
  ahi;
* ``adaptador_rapido`` (publica por el juez) gana con h en un subespacio y se
  abstiene con h isotropo.
"""

import pathlib
import sys
import time

import numpy as np
import pytest

RAIZ = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "tools" / "idiotsavant" / "qwen4"))

from vivo import cabeza as C  # noqa: E402
from vivo import controlador as Ct  # noqa: E402
from vivo import leer, sintetica  # noqa: E402
from vivo import reproducir as Rp  # noqa: E402
from vivo import texto as Tx  # noqa: E402
from vivo.algoritmos import Entorno, Ventana, crear, leer_config  # noqa: E402
from vivo.estado import TAU_MAX, TAU_MIN, Estado, leer_capa  # noqa: E402

FILAS = 12_000


def fila(texto: str) -> None:
    print(f"\nfila {texto}", flush=True)


@pytest.fixture(scope="module")
def corrida(tmp_path_factory):
    t0 = time.time()
    ruta = sintetica.generar(tmp_path_factory.mktemp("vivo7") / "20261215-120000",
                             filas=FILAS, pedidos=8, frag_filas=4000, dt=0.25,
                             posiciones=7, largo_medio=50)
    fila(f"vivo sintetica P=7: {FILAS} filas en {time.time() - t0:.0f} s")
    return ruta


def _args(ruta, *extra):
    return Rp.argumentos([str(ruta), *extra])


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
    # el juez del texto (principal) y la importancia sobre el camino registrado
    # (secundaria), sin cambios: los dos tienen que dar lo real
    for k in ("texto", "importancia"):
        si = r[f"sin_cambios_{k}"]
        fila(f"vivo reproducir sin cambios ({k}) dif {si['dif']:+.4f} IC95 "
             f"{si['ic95']}; n {si['n']}; ESS {si['ess'] or '(juez sin pesos)'}")
        # el juez sin cambios es exacto en esperanza: el IC tiene que contener 0
        assert (si["ic95"][0] <= 0 <= si["ic95"][1]
                or (k != "texto" and abs(si["dif"]) < 0.02 * si["media_b"])), si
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
    # principal: el juez del texto ve la ganancia (es conservador: no se le pide
    # coincidir con reusar, solo el signo y concluir)
    dj = r["variante_vs_sin_cambios_texto"]
    fila(f"vivo tau P={P} juez del texto {dj['dif']:+.4f} IC95 {dj['ic95']} contra "
         f"reusar {d['dif']:+.4f} (razon {dj['dif'] / d['dif']:.2f})")
    assert dj["ic95"][0] > 0, (dj, d)
    # secundaria: importancia sobre el camino registrado coincide con reusar
    di = r["variante_vs_sin_cambios_importancia"]
    ok = _coinciden(di, d)
    fila(f"vivo tau P={P} importancia {di['dif']:+.4f} IC95 {di['ic95']} contra "
         f"reusar {d['dif']:+.4f}: {'coinciden' if ok else 'NO coinciden'}; ESS "
         f"{di['ess']}{'' if di['concluyente'] else ' NO CONCLUYENTE'}")
    assert ok and di["concluyente"], (di, d)


def _coinciden(a: dict, b: dict) -> bool:
    """Dos estimaciones de la misma diferencia, dentro de sus intervalos juntos."""
    ha = (a["ic95"][1] - a["ic95"][0]) / 2
    hb = (b["ic95"][1] - b["ic95"][0]) / 2
    return abs(a["dif"] - b["dif"]) <= (ha * ha + hb * hb) ** 0.5


def test_tau_rejilla(corrida):
    """Forma escala + pendiente con validacion diferida (los valores del TOML): la
    rejilla propone, la propuesta queda pendiente y se aplica solo si se sostiene
    en filas posteriores. La corrida dura ~3000 s: decisiones cada 30 s sobre los
    ultimos 300 s. Con el juez del texto (principal) cada comparacion es apareada
    fila a fila, sobre el texto emitido, sin pesos ni Monte Carlo."""
    cfg = leer_config()
    t = cfg["tau_rejilla"]
    assert t["forma"] == "escala_pendiente" and t["validar_despues"] is True, t
    t.update({"cada_s": 30, "ventana_s": 300, "min_pasos": 80, "mc": 0})
    p = corrida / "cfg_tau.toml"
    p.write_text("[tau_rejilla]\n" + "\n".join(
        f"{k} = " + (str(v).lower() if isinstance(v, bool)
                     else f'"{v}"' if isinstance(v, str) else str(v))
        for k, v in t.items()) + "\n")
    a = Ct.argumentos(["--simular", str(corrida), "--nombre", "rejilla",
                       "--algoritmos", "tau_rejilla", "--config", str(p),
                       "--cada", "30", "--mc", "0", "--cota", "texto"])
    res = Ct.simular(a)
    tau = np.array(res["estado_final"]["tau_tramo"])
    d = res["politica_vs_sin_cambios"]
    fila(f"vivo tau_rejilla (escala_pendiente, validar_despues) tau final "
         f"{tau.round(2).tolist()}; politica contra sin cambios {d['dif']:+.4f} IC95 "
         f"{d['ic95']}; {res['ordenes']} ordenes")
    assert res["ordenes"] > 0
    assert ((tau >= TAU_MIN - 1e-6) & (tau <= TAU_MAX + 1e-6)).all(), tau
    assert tau[0].mean() < 1.0 and tau[2].mean() > 1.0, tau
    assert d["dif"] > 0, d


def _adaptador(ruta, cota="texto", **cambios):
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
    # evaluacion y no del entrenamiento. Con el juez del texto (principal) y las
    # otras cotas como dato, en cada alfa de la escalera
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
    assert all(orac[a]["texto"]["ic95"][0] > 0 for a in orac), orac
    # importancia (secundaria) solo donde la capa mueve poco a q: a alfa 1 el ESS
    # se derrumba y la importancia deja de ser fiable (queda en la fila)
    assert _coinciden(orac[0.1]["importancia"], orac[0.1]["reusar"]), orac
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


def test_texto_sin_cambios(corrida):
    """El evaluador condicionado al texto emitido, sin cambios: con ``block``
    contiene la aceptacion real (la sintetica rechaza con ``block``); token a token
    queda debajo."""
    c = leer.Corrida(corrida)
    lote = c.lote(Rp.SIN_H5)
    m = lote.meta
    ctx = Rp.Contexto(lote, "despues")
    vivo = (m["grupo"] == 0) & ctx.valido & (m["pedido"] >= 0)
    r = Tx.evaluar(ctx, None, vivo)
    P = c.posiciones
    dentro = np.arange(P)[None] < m["n_prop"][:, None]
    ok = vivo & ~np.isnan(r["block"]).any(1)
    real = m["n_acept"].astype(np.float64)
    ped = m["pedido"].astype(np.int64)
    d = {k: Rp.dif_pareada(np.where(dentro, r[k], 0.0)[ok].sum(1), real[ok], ped[ok])
         for k in ("block", "token")}
    fila(f"vivo texto sin cambios: {int(ok.sum())}/{int(vivo.sum())} filas con "
         f"texto completo; block {d['block']['dif']:+.4f} IC95 {d['block']['ic95']}; "
         f"token {d['token']['dif']:+.4f}; info {r['info']}")
    assert d["block"]["ic95"][0] <= 0 <= d["block"]["ic95"][1], d
    assert d["token"]["dif"] <= d["block"]["dif"], d
