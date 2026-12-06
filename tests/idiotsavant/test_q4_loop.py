# SPDX-License-Identifier: Apache-2.0
"""El loop de Looped-Qwen4 sobre la referencia capa por capa.

``tools/idiotsavant/qwen4_looped/loop.py`` repite el nucleo T veces con la entrada del
workspace y los mezcladores entre pasadas. Con el modelo chico de
``test_q4_referencia.py`` y un sidecar chico con las mismas claves que el publicado
garantiza:

- el plan de pasos tiene la estructura del loop para cualquier geometria (preludio y
  coda una vez, nucleo T veces, entrada al empezar cada pasada extra leyendo el ancla y
  la salida del nucleo anterior, mezclador justo antes de sus capas);
- T = 1 es el modelo sin adaptador, y un adaptador neutro (compuertas en cero) con
  T = 2 o 3 da lo mismo que T = 1;
- ``Entrada`` y ``Mezclador`` dan la formula escrita aparte en numpy (float64), y la
  corrida entera con un adaptador al azar coincide, paso por paso, con la composicion
  hecha en memoria con las capas del modelo entero de transformers;
- el sidecar real (``mlx/default_t3``) carga en modulos de la geometria real (2048 x 4
  streams) con todos sus tensores usados y ninguno faltante (se saltea si no esta el
  archivo; ruta en ``Q4_ADAPTADOR``);
- un sidecar con claves de mas o de menos, otro formato u otro T se rechaza;
- una corrida con loop interrumpida se retoma y da lo mismo.

No prueba que el loop mejore la NLL: eso pide los pesos reales (PLAN 0.3b).

    python -m pytest -q --noconftest -p no:cacheprovider \
        tests/idiotsavant/test_q4_loop.py
"""

import importlib.util
import json
import os
import pathlib
import sys
import types

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file

pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")

_AQUI = pathlib.Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "q4_base", _AQUI / "test_q4_referencia.py"
)
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)
referencia = base.referencia
loop = base.herramienta("loop")

ADAPTADOR_REAL = pathlib.Path(
    os.environ.get("Q4_ADAPTADOR", base.DESCARGAS / "mlx_t3.safetensors")
)
HC, OCULTO, ANCHO = 4, 64, 256
INI, FIN, MEZCLA = 2, 6, (3, 5)


@pytest.fixture(scope="module", autouse=True)
def _un_hilo():
    hilos = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(hilos)


@pytest.fixture(scope="module")
def chico(tmp_path_factory):
    d = tmp_path_factory.mktemp("q4_chico")
    modelo = base.modelo_chico()
    modelo.save_pretrained(d, max_shard_size="400KB")
    ids = base.ventanas()
    estados, lp = base.oraculo(modelo, ids)
    return types.SimpleNamespace(dir=d, modelo=modelo, ids=ids, estados=estados, lp=lp)


def sidecar(d, T: int, neutro: bool = False, semilla: int = 11, rango: int = 8):
    """Escribe un sidecar chico con las claves y los dtypes del publicado."""
    d = pathlib.Path(d)
    d.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(semilla)

    def canal(escala):
        return escala * torch.randn(HC, OCULTO, generator=g)

    def matriz(filas, columnas):
        m = torch.randn(filas, columnas, generator=g) / filas**0.5
        return m.to(torch.bfloat16)

    t = {
        "workspace_entry.entry_a_t": matriz(2 * ANCHO, rango),
        "workspace_entry.entry_b_t": matriz(rango, ANCHO),
        "workspace_entry.norm_s.weight": canal(0.05),
        "workspace_entry.norm_a.weight": canal(0.05),
    }
    for c in MEZCLA:
        t[f"mixer.{c}.mix_a_t"] = matriz(ANCHO, rango)
        t[f"mixer.{c}.mix_b_t"] = matriz(rango, ANCHO)
        t[f"mixer.{c}.norm.weight"] = canal(0.05)
    fuerza = 0.0 if neutro else 0.4
    for p in range(1, T):
        gm = canal(fuerza)
        t[f"pass.{p}.workspace_entry.gs_tanh"] = torch.tanh(canal(fuerza))
        t[f"pass.{p}.workspace_entry.gm"] = gm
        t[f"pass.{p}.workspace_entry.gm_tanh"] = torch.tanh(gm)
        for c in MEZCLA:
            gamma, kappa = canal(fuerza), 1 + canal(fuerza)
            t[f"pass.{p}.mixer.{c}.gamma"] = gamma
            t[f"pass.{p}.mixer.{c}.gamma_tanh"] = torch.tanh(gamma)
            t[f"pass.{p}.mixer.{c}.one_plus_dkappa"] = kappa
            t[f"pass.{p}.mixer.{c}.one_plus_dkappa_tanh"] = 1 + torch.tanh(kappa - 1)
    meta = {
        "format": "mlx_serve_looped_qwen4_exp_v1",
        "num_passes": T,
        "core_start": INI,
        "core_end": FIN,
        "hc_count": HC,
        "hidden_size": OCULTO,
        "mixer_layers": list(MEZCLA),
        "mixer_source": "core_exit",
        "s_hat_mode": "rms_match",
        "delta_rms_match": True,
        "sushi_compat": False,
        "strip_zero_loras": True,
        "loop_cd_omega": 0.0,
        "tensor_count": len(t),
    }
    save_file(t, d / "loop_adapter_mlx.safetensors")
    (d / "loop_adapter_mlx.json").write_text(json.dumps(meta))
    return d


# La formula del adaptador, escrita aparte en float64 desde las claves crudas del
# sidecar (sin las *_tanh): es contra lo que se mide loop.py.


def _f64(t):
    return t.double().numpy()


def _rms(x, hc):
    g = x.reshape(*x.shape[:-1], hc, -1)
    r = np.sqrt((g * g).mean(-1, keepdims=True) + 1e-6)
    return np.broadcast_to(r, g.shape).reshape(x.shape)


def _norma(x, w, hc):
    return x / _rms(x, hc) * (1.0 + _f64(w).reshape(-1))


def entrada_np(t, p, ancla, previo, hc=HC):
    e, pe = "workspace_entry.", f"pass.{p}.workspace_entry."
    ns = _norma(previo, t[e + "norm_s.weight"], hc)
    na = _norma(ancla, t[e + "norm_a.weight"], hc)
    delta = np.concatenate([ns, na], -1) @ _f64(t[e + "entry_a_t"])
    delta = delta @ _f64(t[e + "entry_b_t"])
    delta = delta * _rms(ancla, hc) / _rms(delta, hc)
    gs = _f64(t[pe + "gs_tanh"]).reshape(-1)
    gm = np.tanh(_f64(t[pe + "gm"])).reshape(-1)
    return ancla + gs * (ns * _rms(ancla, hc) - ancla) + gm * delta


def mezclador_np(t, capa, p, x, previo, hc=HC):
    m, pm = f"mixer.{capa}.", f"pass.{p}.mixer.{capa}."
    u = _norma(previo, t[m + "norm.weight"], hc)
    delta = u @ _f64(t[m + "mix_a_t"]) @ _f64(t[m + "mix_b_t"])
    delta = delta * _rms(x, hc) / _rms(delta, hc)
    kappa = 1.0 + np.tanh(_f64(t[pm + "one_plus_dkappa"]) - 1.0).reshape(-1)
    gamma = np.tanh(_f64(t[pm + "gamma"])).reshape(-1)
    return kappa * x + gamma * delta


def correr(chico, trabajo, adaptador=None, **kw):
    mod = referencia.Modelo(chico.dir, None, "cpu", "fp32")
    a = types.SimpleNamespace(adaptador=str(adaptador or ""), pasadas=kw.pop("T", 0))
    pasos, extra, etiqueta = loop.preparar(a, mod)
    kw.setdefault("micro", len(chico.ids))
    if kw.get("conservar") == "todos":
        kw["conservar"] = [p.nombre for p in pasos]
    return referencia.Corrida(
        mod, chico.ids, trabajo, pasos, extra=extra, etiqueta=etiqueta, **kw
    )


def logprobs(c):
    return torch.stack([c.logprobs(s) for s in range(c.N)])


def test_plan_estructura():
    g = np.random.default_rng(0)
    for _ in range(300):
        n = int(g.integers(1, 14))
        ini = int(g.integers(0, n))
        fin = int(g.integers(ini + 1, n + 1))
        T = int(g.integers(1, 5))
        mezcla = sorted({int(c) for c in g.integers(ini, fin, g.integers(0, 4))})
        pasos = loop.plan(n, T, ini, fin, mezcla)
        nombres = [p.nombre for p in pasos]
        assert len(set(nombres)) == len(nombres) and "emb" not in nombres
        capas = [p for p in pasos if p.tipo == "capa"]
        esperadas = [(i, 0) for i in range(ini)]
        esperadas += [(i, p) for p in range(T) for i in range(ini, fin)]
        esperadas += [(i, T - 1) for i in range(fin, n)]
        assert [(p.capa, p.pasada) for p in capas] == esperadas
        # Cada paso lee lo ultimo que se escribio (una sola cadena) ...
        antes = "emb"
        for p in pasos:
            assert p.tipo == "entrada" or p.lee[0] == antes
            assert len(p.lee) == (1 if p.tipo == "capa" else 2)
            antes = p.nombre
        # ... salvo la entrada, que lee el ancla y la salida del nucleo anterior.
        ancla = f"c{ini - 1:02d}p0" if ini else "emb"
        entradas = [p for p in pasos if p.tipo == "entrada"]
        assert [p.pasada for p in entradas] == list(range(1, T))
        for p in entradas:
            salida_previa = f"c{fin - 1:02d}p{p.pasada - 1}"
            assert p.lee == (ancla, salida_previa)
            k = nombres.index(p.nombre)
            assert nombres[k - 1] == salida_previa
            sigue = pasos[k + 1]
            assert sigue.tipo == ("mezclador" if ini in mezcla else "capa")
            assert (sigue.capa, sigue.pasada, sigue.lee[0]) == (ini, p.pasada, p.nombre)
        mezcladores = [p for p in pasos if p.tipo == "mezclador"]
        assert [(p.pasada, p.capa) for p in mezcladores] == [
            (p, c) for p in range(1, T) for c in mezcla
        ]
        for p in mezcladores:
            k = nombres.index(p.nombre)
            assert p.lee == (nombres[k - 1], f"c{fin - 1:02d}p{p.pasada - 1}")
            sigue = pasos[k + 1]
            assert (sigue.tipo, sigue.capa, sigue.pasada) == ("capa", p.capa, p.pasada)
            assert sigue.lee == (p.nombre,)
        if T == 1:
            assert pasos == referencia.plan_base(n)
        assert loop.ultima(pasos, n - 1).pasada == T - 1
        assert loop.ultima(pasos, ini).pasada == T - 1
    with pytest.raises(ValueError):
        loop.plan(8, 2, 2, 6, [6])
    with pytest.raises(ValueError):
        loop.plan(8, 2, 6, 6)


def test_plan_del_35b():
    nombres = [p.nombre for p in loop.plan(40, 3, 12, 28, [15, 19, 23, 27])]
    assert len(nombres) == 40 + 2 * 16 + 2 + 2 * 4
    assert nombres[26:34] == [
        *("c26p0", "c27p0", "e1", "c12p1", "c13p1", "c14p1", "m15p1", "c15p1")
    ]
    assert nombres[-13:-11] == ["c27p2", "c28p2"] and nombres[-1] == "c39p2"


def test_T1_es_el_modelo_sin_adaptador(chico, tmp_path):
    c = correr(chico, tmp_path / "sin", T=1)
    assert c.pasos == referencia.plan_base(8)
    assert float((logprobs(c.correr()) - chico.lp).abs().max()) < 1e-6
    # Con un adaptador a mano, --pasadas 1 lo ignora.
    con = correr(chico, tmp_path / "con", sidecar(tmp_path / "ad", 2), T=1)
    assert con.pasos == c.pasos


@pytest.mark.parametrize("T", [2, 3])
def test_adaptador_neutro_igual_a_T1(chico, tmp_path, T):
    ad = sidecar(tmp_path / "ad", T, neutro=True)
    c = correr(chico, tmp_path / "t", ad, conservar=["c05p0", f"c05p{T - 1}"])
    assert len(c.pasos) == 8 + (T - 1) * (4 + 1 + 2)
    c.correr()
    # La entrada devuelve el ancla y los mezcladores no tocan nada: cada pasada extra
    # repite la primera bit a bit.
    np.testing.assert_array_equal(c.estado(f"c05p{T - 1}"), c.estado("c05p0"))
    assert float((logprobs(c) - chico.lp).abs().max()) < 1e-6


def test_entrada_y_mezclador_son_la_formula(tmp_path):
    ad = loop.Adaptador(sidecar(tmp_path, 3))
    t = load_file(str(ad.ruta))
    g = torch.Generator().manual_seed(2)
    for escala in (0.01, 1.0, 300.0):
        a = escala * torch.randn(2, 5, ANCHO, generator=g)
        s = 3 * escala * torch.randn(2, 5, ANCHO, generator=g)
        for p in (1, 2):
            esperado = entrada_np(t, p, _f64(a), _f64(s))
            mio = ad.entradas[p](a, s)
            assert mio.dtype == a.dtype
            np.testing.assert_allclose(mio, esperado, rtol=2e-4, atol=2e-5 * escala)
            assert np.abs(esperado - _f64(a)).max() > 0.05 * escala
            for capa in MEZCLA:
                esperado = mezclador_np(t, capa, p, _f64(a), _f64(s))
                mio = ad.mezcladores[capa, p](a, s)
                np.testing.assert_allclose(mio, esperado, rtol=2e-4, atol=2e-5 * escala)
    # La cuenta es fp32 aunque el residuo venga en BF16, y vuelve en BF16.
    a16, s16 = a.to(torch.bfloat16), s.to(torch.bfloat16)
    mio = ad.entradas[1](a16, s16)
    assert mio.dtype == torch.bfloat16
    assert torch.equal(mio, ad.entradas[1](a16.float(), s16.float()).to(torch.bfloat16))


@pytest.mark.parametrize("T", [2, 3])
def test_loop_igual_a_la_composicion_en_memoria(chico, tmp_path, T):
    """Las capas del modelo entero de transformers, llamadas a mano en el orden del
    loop, con la entrada y los mezcladores de la formula en numpy."""
    ad = sidecar(tmp_path / "ad", T)
    t = load_file(str(ad / "loop_adapter_mlx.safetensors"))
    modelo, ids = chico.modelo, torch.from_numpy(chico.ids)
    args = {}
    asa = modelo.model.layers[0].register_forward_pre_hook(
        lambda _m, a, kw: args.update(kw, x=a[0]), with_kwargs=True
    )
    with torch.no_grad():
        modelo(input_ids=ids)
    asa.remove()
    x = args.pop("x")
    args["cache"] = None

    def formula(f, *estados):
        return torch.from_numpy(f(*[_f64(e) for e in estados])).float()

    estados = {"emb": x}
    with torch.no_grad():
        for i in range(INI):
            x = estados[f"c{i:02d}p0"] = modelo.model.layers[i](x, **args)
        ancla = previo = x
        for p in range(T):
            if p:
                previo = x
                x = estados[f"e{p}"] = formula(
                    lambda a, s, p=p: entrada_np(t, p, a, s), ancla, previo
                )
            for i in range(INI, FIN):
                if p and i in MEZCLA:
                    x = estados[f"m{i:02d}p{p}"] = formula(
                        lambda a, s, i=i, p=p: mezclador_np(t, i, p, a, s), x, previo
                    )
                x = estados[f"c{i:02d}p{p}"] = modelo.model.layers[i](x, **args)
        for i in range(FIN, 8):
            x = estados[f"c{i:02d}p{T - 1}"] = modelo.model.layers[i](x, **args)
        esperado = modelo.lm_head(modelo.model.hyper_connection_mixer(x))
        esperado = esperado.log_softmax(-1)

    c = correr(chico, tmp_path / "t", ad, conservar="todos").correr()
    assert set(estados) == {"emb", *c.conservar}
    for paso in c.pasos:
        mio = torch.from_numpy(np.array(c.estado(paso.nombre)))
        error = float((mio - estados[paso.nombre]).abs().max())
        assert error < 2e-3, (paso.nombre, error)
    assert float((logprobs(c) - esperado).abs().max()) < 2e-3
    # El adaptador hace algo: no es la corrida de T = 1.
    assert float((logprobs(c) - chico.lp).abs().max()) > 0.05


def test_sidecar_mal_formado_se_rechaza(tmp_path):
    bueno = sidecar(tmp_path / "bueno", 3)
    ad = loop.Adaptador(bueno)
    assert (ad.T, ad.ini, ad.fin, ad.capas) == (3, INI, FIN, list(MEZCLA))
    assert ad.usadas == set(load_file(str(ad.ruta)))
    assert set(ad.norma_delta.values()) == {True}
    with pytest.raises(ValueError, match="T=2"):
        loop.Adaptador(bueno, 2)

    def variante(nombre, tensores=None, **meta):
        d = sidecar(tmp_path / nombre, 3)
        archivo = d / "loop_adapter_mlx.safetensors"
        t = load_file(str(archivo))
        if tensores:
            tensores(t)
            save_file(t, archivo)
        m = json.loads((d / "loop_adapter_mlx.json").read_text())
        m.update(meta, tensor_count=len(t))
        (d / "loop_adapter_mlx.json").write_text(json.dumps(m))
        return d

    falta = variante("falta", lambda t: t.pop("pass.2.mixer.5.gamma_tanh"))
    with pytest.raises(KeyError, match="falta pass.2.mixer.5.gamma_tanh"):
        loop.Adaptador(falta)
    lora = "core_steps.0.lora.q_proj.b"
    sobra = variante("sobra", lambda t: t.update({lora: torch.ones(2, 2)}))
    with pytest.raises(KeyError, match="no usa.*lora"):
        loop.Adaptador(sobra)
    with pytest.raises(ValueError, match="gm_tanh"):
        loop.Adaptador(
            variante("tanh", lambda t: t["pass.1.workspace_entry.gm_tanh"].add_(0.1))
        )
    with pytest.raises(ValueError, match="forma"):
        loop.Adaptador(
            variante(
                "forma",
                lambda t: t.update({"mixer.3.norm.weight": torch.zeros(HC * OCULTO)}),
            )
        )
    for cambio in (
        {"format": "looped-qwen4-exp-v1"},
        {"delta_rms_match": False},
        {"loop_cd_omega": 0.5},
        {"mixer_source": "pass_exit"},
        {"coda_lora_layers": 8},
    ):
        with pytest.raises(NotImplementedError):
            loop.Adaptador(variante("meta_" + next(iter(cambio)), **cambio))

    # Una norma guardada centrada en uno se usa tal cual.
    en_uno = variante("uno", lambda t: t["mixer.3.norm.weight"].add_(1.0))
    otro = loop.Adaptador(en_uno)
    assert otro.norma_delta["mixer.3.norm.weight"] is False
    assert torch.allclose(otro.mezcladores[3, 1].w, ad.mezcladores[3, 1].w)

    cfg = types.SimpleNamespace(hc_count=4, hidden_size=128, num_hidden_layers=8)
    with pytest.raises(ValueError, match="adaptador de 4 x 64"):
        ad.comprobar(cfg)


def test_adaptador_real():
    """El sidecar publicado entra entero en los modulos de la geometria real."""
    if not ADAPTADOR_REAL.exists():
        pytest.skip(f"falta {ADAPTADOR_REAL} (Q4_ADAPTADOR)")
    ad = loop.Adaptador(ADAPTADOR_REAL)
    t = load_file(str(ADAPTADOR_REAL))
    assert ad.usadas == set(t) and len(t) == ad.meta["tensor_count"] == 54
    assert (ad.T, ad.ini, ad.fin, ad.capas) == (3, 12, 28, [15, 19, 23, 27])
    assert (ad.hc, ad.hidden) == (4, 2048)
    assert sorted(ad.entradas) == [1, 2]
    assert sorted(ad.mezcladores) == [(c, p) for c in ad.capas for p in (1, 2)]
    for p, e in ad.entradas.items():
        assert e.a_t.shape == (2 * 8192, 128) and e.b_t.shape == (128, 8192)
        assert e.a_t.dtype == torch.float32
        for canal in (e.w_s, e.w_a, e.gs, e.gm):
            assert canal.shape == (4, 2048)
        assert torch.equal(e.gs, t[f"pass.{p}.workspace_entry.gs_tanh"])
    for m in ad.mezcladores.values():
        assert m.a_t.shape == (8192, 128) and m.b_t.shape == (128, 8192)
    # Las normas vienen centradas en cero: la escala que se usa es 1 + w.
    assert set(ad.norma_delta.values()) == {True} and len(ad.norma_delta) == 6
    assert abs(float(ad.entradas[1].w_s.mean()) - 1) < 1e-2

    cfg = types.SimpleNamespace(hc_count=4, hidden_size=2048, num_hidden_layers=40)
    ad.comprobar(cfg)
    pasos = ad.plan(40)
    assert len(pasos) == 82 and pasos == loop.plan(40, 3, 12, 28, [15, 19, 23, 27])
    with pytest.raises(ValueError, match="default_t2"):
        loop.Adaptador(ADAPTADOR_REAL, 2)

    g = torch.Generator().manual_seed(4)
    a = 20 * torch.randn(1, 3, 8192, generator=g)
    s = 30 * torch.randn(1, 3, 8192, generator=g)
    for p in (1, 2):
        mio = ad.entradas[p](a, s)
        esperado = entrada_np(t, p, _f64(a), _f64(s), 4)
        np.testing.assert_allclose(mio, esperado, rtol=2e-4, atol=2e-4)
        # Compuertas chicas: la pasada extra arranca cerca del ancla.
        relativo = float((mio - a).norm() / a.norm())
        assert 1e-4 < relativo < 0.2
        for capa in ad.capas:
            mio = ad.mezcladores[capa, p](a, s)
            esperado = mezclador_np(t, capa, p, _f64(a), _f64(s), 4)
            np.testing.assert_allclose(mio, esperado, rtol=2e-4, atol=2e-4)


class Corta(referencia.Observador):
    def __init__(self, en):
        self.en = en

    def al_cargar(self, paso, modulo):
        if paso.nombre == self.en:
            raise KeyboardInterrupt


def test_retomar_con_loop(chico, tmp_path):
    ad = sidecar(tmp_path / "ad", 3)
    entera = correr(chico, tmp_path / "entera", ad).correr()
    assert sorted(p.name for p in (tmp_path / "entera").glob("*.npy")) == ["c07p2.npy"]
    for corte in ("c03p1", "m05p2"):
        d = tmp_path / corte
        with pytest.raises(KeyboardInterrupt):
            correr(chico, d, ad, observadores=[Corta(corte)]).correr()
        vivos = {p.stem for p in d.glob("*.npy")}
        # Quedan el ancla (hasta la ultima entrada) y la salida del nucleo anterior.
        assert vivos >= ({"c01p0", "c05p0"} if corte == "c03p1" else {"c05p1"})
        assert "c01p0" not in vivos or corte == "c03p1"
        retomada = correr(chico, d, ad).correr()
        np.testing.assert_array_equal(retomada.estado("c07p2"), entera.estado("c07p2"))
    # Otro adaptador en el mismo directorio de trabajo no se mezcla.
    with pytest.raises(SystemExit):
        correr(chico, tmp_path / "entera", sidecar(tmp_path / "ad2", 3, semilla=5))


def test_cli(chico, tmp_path, monkeypatch, capsys):
    np.save(tmp_path / "v.npy", chico.ids)
    ad = sidecar(tmp_path / "ad", 2)
    comun = [
        "loop.py",
        "--modelo",
        str(chico.dir),
        "--ventanas",
        str(tmp_path / "v.npy"),
    ]
    comun += ["--dispositivo", "cpu", "--dtype", "fp32", "--micro", "3", "--k", "320"]

    def correr_cli(*extra):
        monkeypatch.setattr(sys, "argv", [*comun, *extra])
        loop.main()
        return capsys.readouterr().out

    t1 = str(tmp_path / "t1.npz")
    correr_cli("--trabajo", str(tmp_path / "t1"), "--pasadas", "1", "--salida", t1)
    np.testing.assert_array_equal(np.load(t1)["siguiente"], chico.lp.argmax(-1))
    t2 = str(tmp_path / "t2.npz")
    texto = correr_cli(
        *("--trabajo", str(tmp_path / "t2"), "--adaptador", str(ad)),
        *("--salida", t2, "--ref", t1),
    )
    assert "loop T=2: nucleo 2..5, mezcladores antes de [3, 5], 21 tensores" in texto
    assert "KL(ref||esta)" in texto
    r = np.load(t2)
    assert r["kl"].shape == (3, 39) and r["kl"].mean() > 1e-3
    with pytest.raises(SystemExit, match="necesita --adaptador"):
        correr_cli("--trabajo", str(tmp_path / "t3"), "--pasadas", "2")
