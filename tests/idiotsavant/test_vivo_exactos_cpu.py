# SPDX-License-Identifier: Apache-2.0
"""Borrador vivo (B), pruebas EXACTAS de las herramientas de afuera
(``tools/idiotsavant/qwen4/vivo/``): tanda ``vivo``, tienen que quedar en verde
completo. Sin afirmaciones estadisticas (esas estan en
``test_vivo_estadisticos_cpu.py``, tanda ``vivo_estadistico``).

    lanzar_q4.py pruebas --tanda vivo --cpu --fondo

Sobre dos corridas sinteticas chicas con el formato real (P = 5 y P = 7):

* formato: fragmentos, ``.parcial`` cortado, ``pen_*``, bf16 como torch, recuperar;
* lm_head int8 emulado: los mismos bits que ``lm_head_int8_q4.emular``;
* identidades de la delta: sin cambios por importancia = autocontrol exacto y ESS =
  n; la q reconstruida por delta = ``punt`` (TV 0); capa nula (B = 0) y tau
  registrada = sin cambios exacto; el evaluador del texto emitido igual con la capa
  nula y token a token <= ``block``;
* la capa contra la referencia del servidor (``h' = bf16(h + a bf16(bf16(hA)B))``,
  productos en float32; alfa 0 deja los bits);
* ``block`` condicionado al prefijo por enumeracion;
* vigia y controlador con datos fijos, informe y http.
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
from vivo import fuera_de_linea as Fl  # noqa: E402
from vivo import informe as I  # noqa: E402
from vivo import leer, sintetica  # noqa: E402
from vivo import reproducir as Rp  # noqa: E402
from vivo import texto as Tx  # noqa: E402
from vivo.algoritmos import Entorno, Ventana, crear, leer_config  # noqa: E402
from vivo.estado import Estado, Orden  # noqa: E402

from vllm.idiotsavant.vivo import captura  # noqa: E402

FILAS = 600


def fila(texto: str) -> None:
    print(f"\nfila {texto}", flush=True)


@pytest.fixture(scope="module", params=[5, 7], ids=["P5", "P7"])
def corrida(request, tmp_path_factory):
    t0 = time.time()
    P = request.param
    ruta = sintetica.generar(tmp_path_factory.mktemp(f"vivo{P}") / "20261215-120000",
                             filas=FILAS, pedidos=8, frag_filas=250,
                             dejar_parcial=True, dt=0.25, posiciones=P,
                             largo_medio=50)
    fila(f"vivo sintetica P={P}: {FILAS} filas en {time.time() - t0:.0f} s")
    return ruta


def _args(ruta, *extra):
    return Rp.argumentos([str(ruta), *extra])


def _iguales(a, b) -> bool:
    """Bit a bit; los NaN de relleno (``obj_emit``, ``rch_r``) cuentan iguales."""
    a, b = np.asarray(a), np.asarray(b)
    return np.array_equal(a, b, equal_nan=a.dtype.kind == "f")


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
        for k in leer.PASOS + leer.OPCIONALES:
            assert _iguales(np.load(f.carpeta / f"{k}.npy"), f.arreglo(k)), k
    lote = c.lote()
    P = c.posiciones
    assert int(json.loads((corrida / "ficha.json").read_text())["posiciones"]) == P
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
    assert all(_iguales(l2[k], lote[k]) for k in leer.PASOS + leer.OPCIONALES)
    assert "pen_prompt" in lote.datos and lote["pen_cuenta"].shape == (FILAS, P, 16)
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



def test_delta_identidades(corrida):
    """Sin cambios = lo registrado, exacto: importancia contra autocontrol 0 y ESS =
    n; la q de la delta = la de ``punt``; las penalizaciones de ``pen_*``."""
    r = Rp.principal(_args(corrida, "--nombre", "exacto", "--mc", "2",
                           "--fidelidad", "100"))
    da = r["sin_cambios_importancia_vs_autocontrol"]
    ess = r["sin_cambios_importancia"]["ess"]
    fid = r["fidelidad"]
    fila(f"vivo delta sin cambios: importancia - autocontrol {da['dif']!r}, ESS "
         f"{ess}; q delta contra punt tv max {fid['q_delta_vs_punt_tv_max']!r}; "
         f"reconstruccion tv media {fid['q_recorrido_vs_punt_tv_media']:.2e}")
    assert da["dif"] == 0.0, da
    assert all(v["ess"] == v["n"] for v in ess.values()), ess
    assert fid["q_delta_vs_punt_tv_max"] == 0.0, fid
    assert fid["q_recorrido_vs_punt_tv_media"] < 0.01, fid
    sal = corrida / "reproducciones" / "exacto"
    assert (sal / "resumen.json").is_file() and (sal / "eventos.jsonl").is_file()


def test_nulas(corrida):
    """La capa nula (B = 0: h' = h) y la tau registrada dan sin cambios EXACTO con
    las tres cotas; el evaluador del texto emitido tambien, y ahi token a token <=
    block en cada fila y posicion."""
    c = leer.Corrida(corrida)
    P = c.posiciones
    lote = c.lote()
    m = lote.meta
    cab = Rp.cabeza_de(c, _args(corrida))
    ctx = Rp.Contexto(lote, "despues", cab, "reducido")
    base = Rp.evaluar_real(ctx)
    r0, _ = Rp.evaluar(ctx, None, 2, 0, base=base)
    rng = np.random.default_rng(0)
    A = rng.normal(0, 0.02, (2048, 8)).astype(np.float32)
    nula = Estado(P)
    nula.pesos[1], nula.ranura_tramo[0], nula.alfa_tramo[0] = (
        A, np.zeros((8, 2048), np.float32)), 1, 1.0
    tau_reg = Estado(P)
    tau_reg.tau_tramo[:] = 1.0
    assert (m["tau"] == 1.0).all()
    vivo = (m["grupo"] == 0) & ctx.valido & (m["pedido"] >= 0)
    t0 = Tx.evaluar(ctx, None, vivo)
    for nombre, e in (("capa nula", nula), ("tau registrada", tau_reg)):
        r1, _ = Rp.evaluar(ctx, e, 2, 0, base=base)
        for k in Rp.COTAS:
            a, b = r1.cota(k), r0.cota(k)
            assert np.array_equal(a, b, equal_nan=True), (nombre, k)
        t1 = Tx.evaluar(ctx, e, vivo)
        for regla in ("token", "block"):
            assert np.array_equal(t1[regla], t0[regla], equal_nan=True), (nombre,
                                                                         regla)
    tok, blk = t0["token"], t0["block"]
    ok = ~np.isnan(blk)
    assert (tok[ok] <= blk[ok] + 1e-12).all()
    fila(f"vivo nulas P={P}: capa nula y tau registrada = sin cambios exacto (tres "
         f"cotas y texto emitido); token <= block en {int(ok.sum())} posiciones")


def test_rechazo_registrado(corrida):
    """Con lo que registra el rechazo (c, R y u del kernel; p procesada en los
    candidatos; lse de q): la regla de ``_rejection_kernel`` reproduce cada
    aceptacion sin una discrepancia, y nuestra c, nuestra R y el lse de nuestra q
    son las del generador; ``objetivo`` usa la p registrada y no reconstruye."""
    res = Fl.rechazo(Fl.argumentos(["rechazo", str(corrida), "--nombre", "rech"]))
    assert res["regla"]["discrepancias"] == 0, res["regla"]
    for k in ("c", "R", "lse_q"):   # sin diferencias: sin origenes que listar
        assert res[k]["origen"] == [], (k, res[k]["origen"])
    lt = leer.Corrida(corrida).lote(Rp.SIN_H5)
    o = Fl._origen_fila(lt, 3, np.array([0, 2]), np.arange(8.0), np.arange(8.0) + 1)
    assert o["posiciones"] == [0, 2] and o["nuestra"] == [0.0, 2.0]
    assert o["kernel"] == [1.0, 3.0] and o["minp_m"] == [1.0, 1.0], o
    assert o["finitos_en_punt"] == np.isfinite(lt["punt"][3][[0, 2]]).sum(-1).tolist()
    assert (o["fragmento"], o["indice"]) == tuple(lt.origen[3].tolist())
    for k in ("c", "R", "lse_q"):
        assert res[k]["comparadas"] > 0, (k, res[k])
        assert res[k]["filas_con_dif"] == 0 and res[k]["finita_en_una_sola"] == 0, (
            k, res[k])
    assert res["fuentes"]["p_en_candidatos"].startswith("registrada"), res["fuentes"]
    assert res["fuentes"]["penalizaciones"].startswith("registradas")
    lote = leer.Corrida(corrida).lote(Rp.SIN_H5)
    ctx = Rp.Contexto(lote)
    P = lote["cand"].shape[1]
    reg = ctx.obj.registrada[:, :P]
    assert reg[ctx.valido].all()
    clp = lote["obj_cand_lp"].astype(np.float64)
    pv = np.take_along_axis(ctx.obj.p[:, :P], np.zeros_like(lote["cand"][..., :1],
                                                          np.int64), -1)[..., 0]
    assert np.array_equal(pv, np.exp(clp[..., 0])), "p del primer candidato"
    fila(f"vivo rechazo registrado P={P}: regla del kernel = n_acept en "
         f"{res['regla']['filas']} filas; c max dif {res['c']['max_dif']:.1e}, R "
         f"{res['R']['max_dif']:.1e}, lse de q {res['lse_q']['max_dif']:.1e}; "
         f"con nuestra c y R {res['con_nuestra_c_y_R']['discrepancias']} "
         f"discrepancias")


def test_sesion(corrida, tmp_path):
    """El comando de una captura real (``fuera_de_linea sesion``) de punta a punta:
    corte 70 / 30 dentro de cada tramo, el adaptador entrena y se juzga con sus
    controles, y los controles exactos dan 0 (capa nula, tau registrada)."""
    c = leer.Corrida(corrida)
    if c.posiciones != 7:
        pytest.skip("una sola P alcanza para el recorrido del comando")
    m = c.lote(Rp.SIN_H5).meta
    prim = Fl._primero(m, 0.7)
    for t in np.unique(m["tramo"]):
        s = m["tramo"] == t
        assert prim[s].sum() == int(s.sum() * 0.7), t
        assert m["t_ns"][s & prim].max() <= m["t_ns"][s & ~prim].min(), t
    cfg = tmp_path / "cfg.toml"
    # la sintetica tiene ~14 pedidos: con el 20 % por hash la validacion puede
    # quedar vacia; con la mitad hay de sobra
    cfg.write_text("[adaptador_rapido]\nmin_filas = 30\nmin_validacion = 10\n"
                   "min_sombra = 10\nvalidacion_pct = 50.0\n")
    res = Fl.sesion(Fl.argumentos(["sesion", str(corrida), "--nombre", "ses",
                                   "--pasos", "20", "--tandas", "2", "--taus",
                                   "0.8,1.2", "--taus-uniformes", "1,0.8",
                                   "--minp-factores", "1,2", "--config", str(cfg)]))
    # la tau registrada de la sintetica es 1: tau 1 uniforme = sin cambios exacto
    for tn, af in res["afilado"].items():
        assert af["tau 1 uniforme"]["dif"] == 0.0, (tn, af["tau 1 uniforme"])
    assert res["techo"] and all(d["oraculo"] >= d["registrada"]
                                for d in res["techo"].values()), res["techo"]
    assert set(res["tabla"]) == {"juez", "tv"}, res["tabla"]
    for obj, tab in res["tabla"].items():
        assert "pensamiento" in tab, (obj, res["adaptadores"][obj]["configuraciones"])
        for tn, gr in tab.items():
            assert set(gr) == {"0.1", "0.25", "0.5", "1"}, gr
            for g, d in gr.items():
                assert d["nula"]["dif"] == 0.0, (obj, tn, g, d["nula"])
                assert d["entrenada"] is not None and d["azar"] is not None, (tn, g)
        # la nula encima de la mejor tau x min_p: 0 exacto contra esa sola
        for tn in tab:
            nula = res["adaptadores"][obj]["configuraciones"][f"nula/{tn}"]
            assert nula["sobre_combinacion"]["dif"] == 0.0, (obj, tn, nula)
    assert "pensamiento" in res["objetivo_comparacion"], res["objetivo_comparacion"]
    for tn, d in res["rejilla"]["control_tau_registrada"].items():
        assert d["dif"] == 0.0, (tn, d)
    # comparacion con inversa: la sintetica tiene tau 1 y min_p x1 registrados
    assert res["contra_inversa"] and set(res["contra_inversa"]) <= set(
        res["afilado"]), res["contra_inversa"]
    for tn, d in res["contra_inversa"].items():
        assert d["registrada_contra_tau_1"]["dif"] == 0.0, (tn, d)
        for nom, x in d.items():
            if nom != "registrada_contra_tau_1":
                assert x["contra_tau_1"]["dif"] == x["contra_registrada"]["dif"], (
                    tn, nom, x)
    fila("vivo sesion P=7: " + "; ".join(
        f"{obj} {tn} alfa 1 entrenada {gr['1']['entrenada']['dif']:+.4f}, nula "
        f"{gr['1']['nula']['dif']:+.4f}" for obj, tab in res["tabla"].items()
        for tn, gr in tab.items()))


def test_sesion_entre_fragmentos(corrida, tmp_path):
    """``sesion --fragmentos-juicio``: elige y entrena en unos fragmentos y juzga en
    otro contra la tau registrada de cada fila (la capa nula da 0 exacto)."""
    c = leer.Corrida(corrida)
    if c.posiciones != 7:
        pytest.skip("una sola P alcanza para el recorrido del modo")
    nums = [f.numero for f in c.fragmentos()]
    cfg = tmp_path / "cfg.toml"
    cfg.write_text("[adaptador_rapido]\nmin_filas = 30\nmin_validacion = 10\n"
                   "min_sombra = 10\nvalidacion_pct = 50.0\n")
    res = Fl.sesion(Fl.argumentos([
        "sesion", str(corrida), "--nombre", "ses_frag", "--fragmentos",
        ",".join(str(n) for n in nums[:-1]), "--fragmentos-juicio", str(nums[-1]),
        "--pasos", "20", "--tandas", "2", "--taus", "0.8", "--taus-uniformes", "1,0.8",
        "--minp-factores", "1,2", "--objetivos", "tv", "--config", str(cfg)]))
    for tn, af in res["afilado"].items():
        assert af["tau 1 uniforme"]["dif"] == 0.0, (tn, af["tau 1 uniforme"])
    for tn, gr in res["tabla"]["tv"].items():
        for g, d in gr.items():
            assert d["nula"]["dif"] == 0.0, (tn, g, d["nula"])
    fila(f"vivo sesion entre fragmentos P=7: elige en {nums[:-1]}, juzga en "
         f"{nums[-1]}; nula y tau 1 = 0 exacto")


def test_cota(corrida, tmp_path):
    """Modo ``cota``: con 0 pasos (capa y MLP en la identidad) el juez da 0 exacto;
    la curva tiene cada corte y el techo esta en las mismas filas."""
    if leer.Corrida(corrida).posiciones != 7:
        pytest.skip("una sola P alcanza para el recorrido del modo")
    cfg = tmp_path / "cfg.toml"
    cfg.write_text("[adaptador_rapido]\nmin_filas = 30\nmin_validacion = 10\n"
                   "validacion_pct = 50.0\n")
    res = Fl.cota(Fl.argumentos(["cota", str(corrida), "--nombre", "cota",
                                 "--formas", "capa4,mlp16", "--cortes", "0,5",
                                 "--fracciones", "0.5", "--config", str(cfg)]))
    assert res["techo"], res
    assert any(k.startswith("pensamiento/") for k in res["corridas"]), res["corridas"]
    for k, curva in res["corridas"].items():
        assert set(curva) == {"0", "5"}, (k, curva)
        assert curva["0"]["juez"]["dif"] == 0.0, (k, curva["0"])
    fila("vivo cota P=7: identidad = 0 exacto en " + ", ".join(res["corridas"]))


def test_inversa(corrida):
    """Modo ``inversa``: la regla del kernel cierra, la tau registrada como variante
    da 0 exacto y (sintetica con tau 1) tau 1 uniforme tambien."""
    if leer.Corrida(corrida).posiciones != 7:
        pytest.skip("una sola P alcanza para el recorrido del modo")
    res = Fl.inversa(Fl.argumentos(["inversa", str(corrida), "--nombre", "inv",
                                    "--taus-uniformes", "1,0.5"]))
    assert res["rechazo"]["regla"]["discrepancias"] == 0
    assert res["tramos"]
    for tn, d in res["tramos"].items():
        assert d["identica"]["dif"] == 0.0, (tn, d["identica"])
        v1 = d["variantes"]["tau 1 uniforme"]
        assert v1["dif"] == 0.0, (tn, v1)
        # la sintetica sin minp_m registrado: no hay variante neutra aparte
        assert "neutro (tau 1, min_p x1)" not in d["variantes"], d["variantes"]
    fila("vivo inversa P=7: identica y tau 1 = 0 exacto; tau 0.5 " + "; ".join(
        f"{tn} {d['variantes']['tau 0.5 uniforme']['dif']:+.4f}"
        for tn, d in res["tramos"].items()))


def test_rangos_del_servidor(tmp_path):
    """Los rangos de tau y del multiplicador del min_p salen de un solo lugar del
    lado de las herramientas (``vivo.estado``) y son los del servidor; la rejilla no
    acepta una copia en la configuracion; ``Estado.aplicar`` recorta la orden
    ``minp`` como el servidor."""
    import tomllib
    from vivo import estado as Es
    from vivo.algoritmos.tau_rejilla import TauRejilla

    from vllm.idiotsavant.vivo import opciones

    assert (Es.TAU_MIN, Es.TAU_MAX) == (opciones.TAU_MIN, opciones.TAU_MAX)
    assert (Es.MINP_MIN, Es.MINP_MAX) == (opciones.MINP_MIN, opciones.MINP_MAX)
    toml = tomllib.loads((RAIZ / "tools" / "idiotsavant" / "qwen4" / "vivo"
                          / "algoritmos.toml").read_text())
    assert "tau_min" not in toml["tau_rejilla"] and "tau_max" not in toml[
        "tau_rejilla"], toml["tau_rejilla"]
    with pytest.raises(ValueError, match="tau_min"):
        TauRejilla({"tau_min": 0.5}, Entorno(tmp_path / "r", None))
    e = Estado(4)
    assert (e.minp_tramo == 1.0).all()
    antes, despues = e.aplicar(Orden("/vivo/minp", {"tramos": ["respuesta", 2],
                                                    "valores": [0.5, 2, 16, 40]}))
    assert despues["minp"]["respuesta"] == [1.0, 2.0, 16.0, 16.0], despues
    assert (e.minp_tramo[0] == 1).all() and (e.minp_tramo[2] == e.minp_tramo[1]).all()
    e.aplicar(Orden("/vivo/temperatura", {"tramo": 0, "valores": [0.05, 0.1, 1, 3]}))
    assert e.tau_tramo[0].tolist() == pytest.approx([0.1, 0.1, 1.0, 2.0])
    e2 = Estado.de_json(e.a_json())
    assert np.array_equal(e2.minp_tramo, e.minp_tramo)
    fila(f"vivo rangos: tau [{Es.TAU_MIN}, {Es.TAU_MAX}] y min_p x[{Es.MINP_MIN}, "
         f"{Es.MINP_MAX}] = los del servidor; la configuracion no los copia; orden "
         f"minp recortada {despues['minp']['respuesta']}")


@pytest.fixture(scope="module")
def corrida_minp(tmp_path_factory):
    """Sintetica (P = 5) con min_p x4 en los pedidos impares del grupo vivo."""
    return sintetica.generar(tmp_path_factory.mktemp("vivominp") / "20261215-130000",
                             filas=400, pedidos=8, frag_filas=150, dt=0.25,
                             posiciones=5, largo_medio=40, minp_alterno=4.0)


def test_minp_registrado(corrida_minp):
    """Multiplicador del min_p del borrador: con 1 el min_p efectivo son los bits
    de siempre; la q del recorrido sin delta con el multiplicador registrado por
    fila queda sobre la de ``punt`` (TV < 0,01; con 1, al menos 5 veces mas lejos);
    el registrado como variante da 0 exacto y
    quitarlo cambia la q; ``inversa --por-condicion`` separa las condiciones."""
    from vivo import borrador as B

    lote = leer.Corrida(corrida_minp).lote(Rp.SIN_H5)
    m = lote.meta
    mm = lote.minp_m()
    assert set(np.unique(mm).tolist()) == {1.0, 4.0}, np.unique(mm)
    con4 = (mm == 4.0).all(1)
    assert (m["grupo"][con4] == 0).all() and (m["pedido"][con4] % 2 == 1).all()
    mp = m["min_p"].astype(np.float32)
    assert np.array_equal(B.minp_efectivo(mp, np.ones((len(m), 5))),
                          np.repeat(mp[:, None], 5, 1))
    assert (B.minp_efectivo(np.array([0.3, 0.0]), np.full((2, 1), 4.0)).ravel()
            == np.array([1.0, 0.0], np.float32)).all()
    ctx = Rp.Contexto(lote)
    # reconstruccion sin delta (la cabeza en fp16): con el multiplicador registrado
    # la q del recorrido queda sobre la de ``punt``; con 1 en las filas x4, no
    f4 = np.flatnonzero(con4 & ctx.valido & (m["temp"] > 0))
    borr = lote["borr"][f4].astype(np.int64)
    q_reg = np.exp(B.q_de_puntajes(lote["punt"][f4], m["temp"][f4]))
    tv = {}
    for nom, mm_ in (("registrado", None), ("x1", np.ones((len(f4), 5)))):
        _, lq_, _ = B.recorrer(lote, ctx.penal, f4, m["tau"][f4].astype(np.float32),
                               np.zeros((1, len(f4), 5, 16)), forzar=borr,
                               minp_m=mm_)
        tv[nom] = float(0.5 * np.nan_to_num(np.abs(np.exp(lq_[0]) - q_reg))
                        .sum(-1).mean())
    assert tv["registrado"] < 0.01 and tv["x1"] > 5 * tv["registrado"], tv
    vivo = (m["grupo"] == 0) & ctx.valido & (m["pedido"] >= 0)
    t0 = Tx.evaluar(ctx, None, vivo)
    e4 = Estado(5)
    e4.minp_tramo[:] = 4.0
    e1 = Estado(5)
    t4, t1 = Tx.evaluar(ctx, e4, vivo), Tx.evaluar(ctx, e1, vivo)
    s4, s1 = vivo & con4, vivo & ~con4
    assert s4.any() and s1.any()
    assert np.array_equal(t4["block"][s4], t0["block"][s4], equal_nan=True)
    assert np.array_equal(t1["block"][s1], t0["block"][s1], equal_nan=True)
    cambia = ~np.isclose(t1["block"][s4], t0["block"][s4], equal_nan=True)
    assert cambia.any(), "quitar min_p x4 no cambio ninguna q"
    inv = Fl.inversa(Fl.argumentos(["inversa", str(corrida_minp), "--nombre", "inv",
                                    "--taus-uniformes", "1", "--por-condicion",
                                    "--condicion", "pensamiento=1:4",
                                    "--condicion", "respuesta=1:4",
                                    "--condicion", "herramienta=1:4"]))
    assert inv["por_condicion"]
    claves = list(inv["tramos"])
    assert any("min_p x[4.0" in k for k in claves) and any(
        "min_p x[1.0" in k for k in claves), claves
    nom_c = ("condicion (pensamiento tau 1 x4, respuesta tau 1 x4, herramienta tau "
             "1 x4)")
    for gn, d in inv["tramos"].items():
        assert d["identica"]["dif"] == 0.0, (gn, d["identica"])
        neutro = d["variantes"]["neutro (tau 1, min_p x1)"]
        if "min_p x[1.0" in gn:
            assert neutro["dif"] == 0.0, (gn, neutro)
        else:
            # la condicion registrada como variante: 0 exacto
            assert d["variantes"][nom_c]["dif"] == 0.0, (gn, d["variantes"][nom_c])
        # tau 1 uniforme con el min_p registrado: la sintetica tiene tau 1
        assert d["variantes"]["tau 1 uniforme"]["dif"] == 0.0, (gn, d["variantes"])
        assert d["pedidos"] >= 1 and d["pasos"] >= 1, d
    # crudo: una celda por condicion x4, contra la neutra del mismo tramo
    esperado = {k for k in claves if "min_p x[4.0" in k and any(
        c.startswith(k.split(" / ")[0] + " / ") and "min_p x[1.0" in c
        for c in claves)}
    assert esperado and set(inv["crudo"]) == esperado, (inv["crudo"], claves)
    mi = inv["minp"]
    assert all(v["minp_distinto"] == 0 for k, v in mi.items()
               if k.startswith("control/")), mi
    # dif_independiente contra la cuenta a mano: medias 2,5 y 2/3; influencia por
    # pedido -0,5, 0,375, 0,125 (a) y 2/9, -2/9 (b); G = 5, t(4) = 2,776
    ya, yb = np.array([1.0, 2.0, 4.0, 3.0]), np.array([0.0, 1.0, 1.0])
    d = Fl.dif_independiente(ya, np.array([0, 0, 1, 2]), yb, np.array([3, 4, 4]))
    se = np.sqrt((0.25 + 0.375 ** 2 + 0.125 ** 2 + 2 * (2 / 9) ** 2) * 5 / 4)
    assert d["dif"] == pytest.approx(2.5 - 2.0 / 3.0)
    assert d["ic95"] == pytest.approx([d["dif"] - 2.776 * se, d["dif"] + 2.776 * se])
    assert d["grupos"] == 5
    # --sin-delta: q reconstruida desde pares (fp16), tambien lo registrado
    sd = Fl.inversa(Fl.argumentos(["inversa", str(corrida_minp), "--nombre", "inv_sd",
                                   "--taus-uniformes", "1", "--por-condicion",
                                   "--sin-delta",
                                   "--condicion", "pensamiento=1:4",
                                   "--condicion", "respuesta=1:4",
                                   "--condicion", "herramienta=1:4"]))
    assert sd["delta"] is False and inv["delta"] is True
    assert set(sd["tramos"]) == set(inv["tramos"])
    # filas x4 donde el filtro registrado mato candidatos (punt -inf)
    mato = (~np.isfinite(lote["punt"][s4])).any()
    assert mato, "la sintetica x4 no filtro ningun candidato"
    dif_neutras, dif_con = {}, {}
    for gn in inv["tramos"]:
        vd, vs = inv["tramos"][gn]["variantes"], sd["tramos"][gn]["variantes"]
        if "min_p x[1.0" in gn:
            # la condicion sobre filas neutras solo saca candidatos: las dos vias
            # coinciden dentro del error de reconstruir q desde pares en fp16 (la
            # misma cota que la TV < 0,01 de arriba, en aceptados por paso)
            dif_neutras[gn] = vs[nom_c]["dif"] - vd[nom_c]["dif"]
            assert abs(dif_neutras[gn]) < 0.01, (gn, vs[nom_c], vd[nom_c])
        else:
            # neutro sobre filas x4: la via con delta no revive lo filtrado, la
            # reconstruida si
            dif_con[gn] = vs["neutro (tau 1, min_p x1)"]["dif"] - vd[
                "neutro (tau 1, min_p x1)"]["dif"]
            assert dif_con[gn] != 0.0, (gn, vs, vd)
            # la condicion registrada como variante sigue en 0 exacto sin delta
            assert vs[nom_c]["dif"] == 0.0, (gn, vs[nom_c])
    # lo mismo fila a fila: neutro (x1) en las filas x4; con delta ningun candidato
    # en -inf en punt recibe q, reconstruida desde pares si
    revive = {}
    for d_ in (True, False):
        _, lq_, _ = B.recorrer(lote, ctx.penal, f4, m["tau"][f4].astype(np.float32),
                               np.zeros((1, len(f4), 5, 16)), forzar=borr,
                               delta=d_, minp_m=np.ones((len(f4), 5)))
        muerto = ~np.isfinite(lote["punt"][f4])
        revive[d_] = int((np.isfinite(lq_[0]) & muerto).sum())
    assert revive[True] == 0 and revive[False] > 0, revive
    fila(f"vivo inversa sin delta: condicion en neutras sin - con delta "
         f"{ {k.split(' / ')[0]: round(v, 5) for k, v in dif_neutras.items()} }; "
         f"neutro en x4 sin - con delta "
         f"{ {k.split(' / ')[0]: round(v, 5) for k, v in dif_con.items()} }")
    fila(f"vivo minp registrado: {int(con4.sum())} filas con x4; TV de la q contra "
         f"punt {tv['registrado']:.2e} (con x1 {tv['x1']:.2e}); x4 como variante = "
         f"0 exacto; quitarlo cambia "
         f"{int(cambia.sum())} posiciones; inversa por condicion "
         f"{len(claves)} grupos")


def test_hilos(monkeypatch):
    """``--hilos N``: se lee de la linea de comandos antes de importar numpy (como
    programa); ``_fijar_hilos`` deja torch en N y las variables en N, y lo dice. Al
    final torch vuelve a lo de antes."""
    assert Fl._hilos_de_argv(["inversa", "C", "--hilos", "12"]) == 12
    assert Fl._hilos_de_argv(["inversa", "--hilos=3"]) == 3
    assert Fl._hilos_de_argv(["inversa", "C"]) is None
    assert Fl.argumentos(["inversa", "C", "--hilos", "12"]).hilos == 12
    for k in Fl._VARS_HILOS:
        monkeypatch.setenv(k, "0")      # el monkeypatch las restaura al salir
    n0 = torch.get_num_threads()
    try:
        d = Fl._fijar_hilos(2)
        assert d["torch"] == 2 and torch.get_num_threads() == 2, d
        assert all(v == "2" for v in d["entorno"].values()), d
        assert d["entorno_antes_de_numpy"] is False, d   # importado, no programa
    finally:
        torch.set_num_threads(n0)
    with pytest.raises(SystemExit):
        Fl._fijar_hilos(0)


def test_juntar_neutro():
    """Un fragmento sin ``minp_m`` junto a uno con: se completa con 1 (neutro)."""
    meta = np.zeros(2, [("tau", np.float32, (3,))])
    a = leer.Lote({"meta": meta, "minp_m": np.full((2, 3), 4.0, np.float32)},
                  np.zeros((2, 2), np.int64))
    b = leer.Lote({"meta": meta}, np.ones((2, 2), np.int64))
    j = leer.Lote.juntar([a, b])
    assert j["minp_m"].tolist() == [[4.0] * 3] * 2 + [[1.0] * 3] * 2
    assert leer.Lote.juntar([b, b]).minp_m().tolist() == [[1.0] * 3] * 4


def test_perdida_juez_gradiente():
    """Objetivo ``juez`` del adaptador: el valor es -E[L] (token a token) por fila y
    el gradiente en log q'(x*) es el de E[L] (diferencias finitas en float64)."""
    from types import SimpleNamespace

    from vivo.algoritmos.adaptador_rapido import AdaptadorRapido

    rng = np.random.default_rng(3)
    R, P, K = 4, 5, 6
    cand = torch.from_numpy(rng.permutation(np.arange(500))[:R * P * K]
                            .reshape(R, P, K).astype(np.int64))
    xs = cand[:, :, 2].numpy().copy()
    xs[1, 3] = 999                                   # fuera de los candidatos
    lpx = rng.uniform(-2.0, -0.05, (R, P))
    valida = np.ones((R, P), bool)
    valida[2, 4] = False
    base = torch.from_numpy(rng.normal(0, 1, (R, P, K)))
    lq0 = torch.log_softmax(base, -1)
    yo = SimpleNamespace(l2=0.0)
    z = torch.zeros(1, 1, dtype=torch.float64)

    def valor(lq):
        lqx = lq[..., 2].numpy()
        hay = (xs == cand[:, :, 2].numpy()) & valida
        a = np.where(hay, np.exp(np.minimum(lqx - lpx, 0.0)), 0.0)
        return -np.cumprod(a, 1).sum() / R

    lq = lq0.clone().requires_grad_(True)
    perd = AdaptadorRapido._perdida_juez(yo, lq, cand, xs, lpx, valida, z, z, z)
    assert abs(float(perd) - valor(lq0)) < 1e-6, (float(perd), valor(lq0))
    perd.backward()
    g = lq.grad[..., 2].numpy()
    eps = 1e-6
    num = np.zeros((R, P))
    for r in range(R):
        for j in range(P):
            d = torch.zeros_like(lq0)
            d[r, j, 2] = eps
            num[r, j] = (valor(lq0 + d) - valor(lq0 - d)) / (2 * eps)
    # en rho = 1 la derivada salta; con estos numeros ninguna cae ahi
    assert np.allclose(g, num, atol=1e-5), (g, num)
    assert (lq.grad[..., [0, 1, 3, 4, 5]] == 0).all()
    fila(f"vivo perdida juez: valor -E[L] {float(perd):.4f} y gradiente = "
         f"diferencias finitas (max dif {np.abs(g - num).max():.1e})")


def test_filtros(corrida):
    """Modo ``filtros``: la variante identica da 0 exacto en cada tramo y perfil;
    un propuesto con p = 0 nunca se acepta y coincide con c = -inf del kernel; el
    oraculo q = p en los 16 nunca queda debajo de lo registrado (por fila)."""
    if leer.Corrida(corrida).posiciones != 7:
        pytest.skip("una sola P alcanza para el recorrido del modo")
    res = Fl.filtros(Fl.argumentos(["filtros", str(corrida), "--nombre", "filt"]))
    ident = res["variantes"]["identica (control: 0 exacto)"]["grupos"]
    assert ident and all(d["dif"] == 0.0 for d in ident.values() if d["n"]), ident
    assert res["variantes"]["identica (control: 0 exacto)"]["corta_x"] == 0
    for gn, d in res["posicion0"].items():
        assert d["acepta_si_p_cero"] in (None, 0.0), (gn, d)
        assert d["c0_menos_inf"] == d["n_p_cero"], (gn, d)
        assert d["emitido_entre_los_16"] is not None, (gn, d)
    for gn, d in res["cotas"].items():
        assert d["ganancia_oraculo"] >= 0.0, (gn, d)
    fila("vivo filtros P=7: identica 0 exacto en " + str(len(ident))
         + " grupos; p = 0 nunca aceptado y = c -inf del kernel; " + "; ".join(
             f"{gn} oraculo +{d['ganancia_oraculo']:.4f}"
             for gn, d in res["cotas"].items()))


def test_capa_referencia():
    """``cabeza.aplicar_capa`` contra la cuenta del servidor en torch: x =
    bf16(h A), d = bf16(x B) con productos en float32, h' = bf16(h + a d); con
    alfa 0, los bits de entrada."""
    g = torch.Generator().manual_seed(1)
    h = (torch.randn(3, 5, 2048, generator=g) * 2).to(torch.bfloat16)
    A = (torch.randn(2048, 8, generator=g) * 0.02).to(torch.bfloat16)
    B_ = (torch.randn(8, 2048, generator=g) * 0.02).to(torch.bfloat16)
    bits = h.view(torch.int16).numpy()
    for a in (0.0, 0.25, 1.0):
        x = (h.float() @ A.float()).to(torch.bfloat16)
        d = (x.float() @ B_.float()).to(torch.bfloat16)
        ref = (h.float() + a * d.float()).to(torch.bfloat16).view(torch.int16)
        mio = C.aplicar_capa(bits, A.float().numpy(), B_.float().numpy(), a)
        dif = int((mio != ref.numpy()).sum())
        assert dif == 0 or (a > 0 and dif <= 0.001 * mio.size), (a, dif)
        if a == 0.0:
            assert np.array_equal(mio, bits)
    fila("vivo capa contra la referencia del servidor: bits iguales (alfa 0 deja la "
         "entrada)")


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
    """La tuberia del controlador simulado (serie, eventos con su forma, informe),
    no si gana: en una corrida de 150 s no se puede esperar una decision concluyente.
    Para que haya ordenes siempre, la rejilla acepta cualquier candidato (margen
    -1, sin IC ni validacion diferida); lo estadistico esta en
    test_vivo_estadisticos_cpu.py."""
    cfg = tmp_path / "cfg.toml"
    cfg.write_text("[tau_rejilla]\ncada_s = 30\nmin_pasos = 20\nmargen = -1.0\n"
                   "exigir_ic = false\nvalidar_despues = false\n"
                   "[adaptador_rapido]\npublicar_s = 30\nmin_filas = 50\n"
                   "pasos_por_tanda = 5\nmin_sombra = 20\ntope_distancia = 1.0\n"
                   "[vigia]\nsub_s = 10\nmin_sub = 2\nmin_entre_cambios_s = 0\n")
    a = Ct.argumentos(["--simular", str(corrida), "--nombre", "todo", "--cada", "15",
                       "--mc", "2", "--config", str(cfg)])
    t0 = time.time()
    res = Ct.simular(a)
    assert res["ordenes"] > 0, res["ordenes"]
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
    comp = I.comparar(corrida / "reproducciones" / "exacto", sal, 30)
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
