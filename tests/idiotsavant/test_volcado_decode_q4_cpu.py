# SPDX-License-Identifier: Apache-2.0
"""VLLM_Q4_VOLCADO_DECODE y la herramienta comparar_decode, sin placa.

Que garantiza
-------------
* Los anillos de vllm/idiotsavant/volcado_capas_q4.py: solo los pasos de UNA fila y
  las tres etapas; tras dar la vuelta quedan las ultimas PASOS_DEC filas en orden y el
  total anotado; se escribe una vez por tanda de anotaciones; un paso de mas de una
  fila los escribe y, sin VLLM_Q4_VOLCADO_CAPAS, no vuelca el prefill; dentro de una
  captura, un anillo que falta es error.
* ``comparar_capas``: con dos volcados iguales, cero; con una diferencia puesta en una
  capa y etapa, esa cifra exacta en esa fila; totales distintos o la entrada de la
  capa 0 distinta: alineacion MAL.
* ``comparar_salida``: dos .npz iguales dan token elegido 100 % y KL 0; con el primero
  cambiado en una posicion, lo cuenta; ventanas distintas: MAL.
* La fila de la llave y el control del volcado escrito (``resumen_volcado``).

    lanzar_q4.py pruebas test_volcado_decode_q4_cpu.py --cpu --fondo
"""

import os

os.environ.setdefault("VLLM_TARGET_DEVICE", "cpu")

import pathlib  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

QL = pathlib.Path(__file__).resolve().parents[2] / "tools/idiotsavant/qwen4_looped"
sys.path.insert(0, str(QL))

import llaves_q4  # noqa: E402
import volcado_decode_q4 as vd  # noqa: E402

from vllm.idiotsavant import volcado_capas_q4 as vc  # noqa: E402

CAPAS, ANCHO = 3, 8


@pytest.fixture
def anillos(monkeypatch, tmp_path):
    monkeypatch.setattr(vc, "DECODE", str(tmp_path))
    monkeypatch.setattr(vc, "_anillos", {})
    monkeypatch.setattr(vc, "_dec", {"escrito": -1})
    monkeypatch.setattr(vc, "_estado", {"T": None, "n": 0, "destino": ""})
    monkeypatch.setattr(vc, "_reg", {})
    monkeypatch.delenv("VLLM_Q4_VOLCADO_CAPAS", raising=False)
    pedido = vc.preparar_decode(torch.device("cpu"), CAPAS, ANCHO, torch.bfloat16)
    assert pedido == CAPAS * 3 * vc.PASOS_DEC * ANCHO * 2
    return tmp_path


def _fila(paso, capa, etapa, ruido=0.0):
    g = torch.Generator().manual_seed(1000 * paso + 10 * capa + vd.ETAPAS.index(etapa))
    return (torch.randn(1, ANCHO, generator=g) + ruido).bfloat16()


def _pasos(desde, hasta, ruido=None):
    for paso in range(desde, hasta):
        for capa in range(CAPAS):
            for etapa in vd.ETAPAS:
                r = ruido.get((capa, etapa), 0.0) if ruido else 0.0
                vc.registrar(capa, etapa, _fila(paso, capa, etapa, r))
            # lo que no se anota: otra etapa y un paso de mas de una fila
            vc.registrar(capa, "att", torch.ones(1, ANCHO).bfloat16())
            vc.registrar(capa, "moe", torch.ones(5, ANCHO).bfloat16())


def test_constantes_iguales_en_el_modelo_y_en_la_herramienta():
    assert vd.ETAPAS == vc.ETAPAS_DEC and vd.PASOS == vc.PASOS_DEC


def test_anillo_guarda_los_ultimos_pasos_en_orden(anillos):
    n = vc.PASOS_DEC + 37
    _pasos(0, n)
    ruta = vc.escribir_decode()
    assert ruta == anillos / "dec_r0.npz"
    d = vd.leer(ruta)
    assert set(d) == {(c, e) for c in range(CAPAS) for e in vd.ETAPAS}
    for (capa, etapa), v in d.items():
        assert v["total"] == n and v["x"].shape == (vc.PASOS_DEC, ANCHO)
        esperado = torch.cat([_fila(p, capa, etapa)
                              for p in range(n - vc.PASOS_DEC, n)]).float().numpy()
        np.testing.assert_array_equal(v["x"], esperado)
    # sin anotaciones nuevas no se vuelve a escribir
    assert vc.escribir_decode() is None
    ok, texto = vd.resumen_volcado(anillos, vc.PASOS_DEC)
    assert not ok and "falta dec_r1.npz" in texto and f"r0: {CAPAS} capas" in texto


def test_antes_de_dar_la_vuelta(anillos):
    _pasos(0, 5)
    d = vd.leer(vc.escribir_decode())
    assert d[(1, "moe")]["total"] == 5 and d[(1, "moe")]["x"].shape == (5, ANCHO)
    np.testing.assert_array_equal(d[(1, "moe")]["x"][4],
                                  _fila(4, 1, "moe").float().numpy()[0])


def test_un_prefill_escribe_los_anillos_y_no_se_vuelca(anillos):
    _pasos(0, 3)
    vc.abrir(torch.tensor([0, 1]), 1)            # un paso de 1 fila: no escribe
    assert not (anillos / "dec_r0.npz").exists()
    vc.abrir(torch.tensor([0, 40]), 40)
    assert (anillos / "dec_r0.npz").is_file()
    assert not vc.vivo()                          # sin VLLM_Q4_VOLCADO_CAPAS
    vc.registrar(0, "moe", torch.ones(40, ANCHO))
    assert vc.cerrar() is None


def test_en_una_captura_sin_anillo_es_error(anillos, monkeypatch):
    monkeypatch.setattr(vc, "_capturando", lambda: True)
    vc.registrar(0, "moe", _fila(0, 0, "moe"))    # el que ya existe: bien
    with pytest.raises(RuntimeError, match="sin anillo dentro de una captura"):
        vc.registrar(0, "moe", torch.ones(1, ANCHO + 1).bfloat16())
    with pytest.raises(RuntimeError, match="sin anillo dentro de una captura"):
        vc.registrar(CAPAS, "moe", _fila(0, 0, "moe"))
    assert vc.escribir_decode() is None           # ni se escribe en una captura
    monkeypatch.setattr(vc, "_capturando", lambda: False)
    vc.registrar(CAPAS, "moe", _fila(0, 0, "moe"))  # fuera: se crea


def _volcado(tmp, nombre, n, ruido=None, monkeypatch=None):
    monkeypatch.setattr(vc, "DECODE", str(tmp / nombre))
    monkeypatch.setattr(vc, "_anillos", {})
    monkeypatch.setattr(vc, "_dec", {"escrito": -1})
    vc.preparar_decode(torch.device("cpu"), CAPAS, ANCHO, torch.bfloat16)
    _pasos(0, n, ruido)
    return vd.leer(vc.escribir_decode())


def test_comparar_capas(anillos, monkeypatch):
    n = 20
    a = _volcado(anillos, "a", n, monkeypatch=monkeypatch)
    igual = _volcado(anillos, "b", n, monkeypatch=monkeypatch)
    alin, filas = vd.comparar_capas(a, igual)
    assert alin["ok"] and alin["pasos"] == n
    assert all(f["max"] == 0 and f["iguales"] == n for f in filas)

    otro = _volcado(anillos, "c", n, {(2, "moe"): 0.25}, monkeypatch)
    alin, filas = vd.comparar_capas(a, otro)
    assert alin["ok"], alin
    por = {(f["capa"], f["etapa"]): f for f in filas}
    xa, xb = a[(2, "moe")]["x"], otro[(2, "moe")]["x"]
    assert por[(2, "moe")]["max"] == float(np.abs(xa.astype(np.float64) - xb).max())
    assert por[(2, "moe")]["max"] > 0.1 and por[(2, "moe")]["iguales"] == 0
    assert por[(2, "moe")]["rel"] == por[(2, "moe")]["max"] / float(np.abs(xa).max())
    assert all(f["max"] == 0 for k, f in por.items() if k != (2, "moe"))

    # la entrada de la capa 0 distinta: los pasos no son los mismos
    corrido = _volcado(anillos, "d", n, {(0, "lect_att"): 0.25}, monkeypatch)
    alin, _ = vd.comparar_capas(a, corrido)
    assert not alin["ok"] and f"bit a bit en 0/{n}" in alin["texto"]
    # otra cantidad de anotaciones
    corto = _volcado(anillos, "e", n - 1, monkeypatch=monkeypatch)
    alin, _ = vd.comparar_capas(a, corto)
    assert not alin["ok"] and "DISTINTOS" in alin["texto"]
    assert vd.iguales_entre_rangos(a, igual) and not vd.iguales_entre_rangos(a, otro)


def _servido(ruta, logits, ventanas, desde, k=4):
    lp = torch.log_softmax(torch.from_numpy(logits), -1)
    top_lp, top_ids = lp.topk(k, -1)
    real = torch.from_numpy(ventanas[:, 1:].astype(np.int64))
    lp_real = lp.gather(-1, real[..., None])[..., 0]
    np.savez(ruta, top_ids=top_ids.numpy().astype(np.int32),
             top_lp=top_lp.numpy().astype(np.float32),
             lp_real=lp_real.numpy().astype(np.float32),
             piso=top_lp[..., -1].numpy().astype(np.float32), ventanas=ventanas,
             desde=desde)
    return np.load(ruta)


def test_comparar_salida(tmp_path):
    rng = np.random.default_rng(3)
    W, L, V, desde = 2, 12, 40, 3
    ventanas = rng.integers(0, V, (W, L)).astype(np.int32)
    logits = (rng.standard_normal((W, L - 1, V)) * 3).astype(np.float32)
    za = _servido(tmp_path / "a.npz", logits, ventanas, desde)
    ok, texto, c = vd.comparar_salida(
        za, _servido(tmp_path / "b.npz", logits, ventanas, desde))
    n = W * (L - 1 - desde)
    assert ok and f"token elegido igual en {n}/{n} (100.000 %)" in texto
    assert c["pasos"] == c["iguales"] == n and c["dif_forzado"] == 0
    assert abs(c["kl_media"]) < 1e-6 and abs(c["kl_max"]) < 1e-6

    otro = logits.copy()
    otro[0, 0, np.argsort(otro[0, 0])[-2]] += 50.0   # una de prefill: no cuenta
    w, j = 1, desde + 2                              # una posicion de decode
    segundo = np.argsort(otro[w, j])[-2]
    otro[w, j, segundo] = otro[w, j].max() + 1.0
    ok, texto, c = vd.comparar_salida(
        za, _servido(tmp_path / "c.npz", otro, ventanas, desde))
    assert ok and f"token elegido igual en {n - 1}/{n} " in texto
    assert c["iguales"] == n - 1 and c["kl_max"] > 1e-3 and c["dif_forzado"] > 0

    distintas = ventanas.copy()
    distintas[0, 5] = (distintas[0, 5] + 1) % V
    ok, texto, _ = vd.comparar_salida(
        za, _servido(tmp_path / "d.npz", logits, distintas, desde))
    assert not ok and "ventanas" in texto


def test_fila_de_la_llave_y_registro():
    linea = ("(Worker_TP{r} pid=1) INFO 12-08 [model.py:960] [Q4 volcado decode] 40 "
             "capas x lect_att/lect_moe/moe, 128 pasos de 1 fila en la placa (58 MB), "
             "en /d/t/adj/S_decode\n")
    ok, fila = vd.revisar_texto(linea.format(r=0) + linea.format(r=1))
    assert ok and fila.startswith("llave volcado decode ok ")
    assert "r1: 40 capas, 128 pasos, 58 MB" in fila and fila.endswith("/S_decode")
    ok, fila = vd.revisar_texto(linea.format(r=0))
    assert not ok and "MAL" in fila
    assert not vd.revisar_texto("")[0]
    ll = {x.sufijo: x for x in llaves_q4.LLAVES}["volcado_decode"]
    assert ll.variable == "VLLM_Q4_VOLCADO_DECODE" and ll.modos == ("base",)
    assert ll.entorno == (("VLLM_Q4_VOLCADO_DECODE", "{adjuntos}/{sello}_decode"),)
    assert "volcado_decode" not in llaves_q4.CANDIDATA["llaves"]
