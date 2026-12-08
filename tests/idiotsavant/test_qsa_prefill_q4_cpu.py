# SPDX-License-Identifier: Apache-2.0
"""La llave VLLM_Q4_QSA_PREFILL_SK (sk57 + sk58 en el prefill de la QSA), en CPU.

Que garantiza:

* ``envs``: apagada por defecto; ``--qsa-prefill-sk`` prende tambien ``--kv-int8`` y le
  suma ``+qsa_prefill_sk`` al nombre de la configuracion.
* ``Qwen4QSAKVInt8._run_qsa`` (con el indexador, sk47 y los lanzadores de mentira):
  apagada, siempre ``atender`` (sk46) y el indexador elige, como antes; prendida,
  ``atender_prefill`` solo con T > tokens_partidos (decode y verificacion corta igual
  que antes); el indexador no elige solo si ``max_seq_len`` <= 2051 y la capa no es
  del MTP; un paso del MTP que reusa la seleccion (skip_topk) sigue por sk46; las
  posiciones que recibe son ``logical_positions``.
* ``atender_prefill``: rechaza entradas que sk57 / sk58 no leen bien.
* ``revisar_texto`` de llave_qsa_prefill_q4.py sobre registros armados.
* Con la llave y sin la KV int8, el modelo no se arma (error, no repliegue).

    VLLM_TARGET_DEVICE=cpu .venv/bin/python -m pytest -q \\
        --confcutdir=tests/idiotsavant -p no:cacheprovider \\
        tests/idiotsavant/test_qsa_prefill_q4_cpu.py
"""

import os

os.environ.setdefault("VLLM_TARGET_DEVICE", "cpu")

import argparse  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402
import types  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

from vllm.idiotsavant import qsa_kv_int8_q4 as q4  # noqa: E402

RAIZ = pathlib.Path(__file__).resolve().parents[2]
Q4 = RAIZ / "tools/idiotsavant/qwen4_looped"
sys.path.insert(0, str(Q4))
sys.path.insert(0, str(RAIZ / "tests/idiotsavant"))
import llave_qsa_prefill_q4 as llave  # noqa: E402
import llaves_q4  # noqa: E402

SMS = 82


def test_envs_y_llaves(monkeypatch):
    from vllm import envs

    monkeypatch.delenv("VLLM_Q4_QSA_PREFILL_SK", raising=False)
    assert envs.VLLM_Q4_QSA_PREFILL_SK is False
    monkeypatch.setenv("VLLM_Q4_QSA_PREFILL_SK", "1")
    assert envs.VLLM_Q4_QSA_PREFILL_SK is True
    for ll in llaves_q4.LLAVES:     # setenv: monkeypatch las saca al terminar
        monkeypatch.setenv(ll.variable, "0")
    ap = argparse.ArgumentParser()
    ap.add_argument("modo")
    llaves_q4.agregar(ap)
    a = ap.parse_args(["base", "--qsa-prefill-sk"])
    assert llaves_q4.configuracion(a) == "base+kv_int8+qsa_prefill_sk"
    llaves_q4.prender(a, ya_arriba=False)
    assert os.environ["VLLM_Q4_QSA_PREFILL_SK"] == "1"
    assert os.environ["VLLM_Q4_KV_INT8"] == "1"


# --- el ruteo de _run_qsa -------------------------------------------------------------


class _Indexador:
    def __init__(self, skip_topk=False):
        self.skip_topk = skip_topk
        self.output_width = q4.NIDX
        self.raw_key_cache = types.SimpleNamespace(prefix="lado")
        self.seleccionar = []

    def __call__(self, h, pos, out, seleccionar=True):
        self.seleccionar.append(seleccionar)
        return out


def _correr(monkeypatch, *, llave, t, max_seq_len, capa="model.layers.3.self_attn.attn",
            skip_topk=False):
    from vllm.models.qwen4_exp.nvidia import model  # noqa: F401  (orden de imports)
    from vllm.models.qwen4_exp.nvidia import qsa_kv_int8 as mod

    llamadas = []
    monkeypatch.setattr(q4, "espacio", lambda dev, n: {"sms": SMS})
    monkeypatch.setattr(q4, "escribir", lambda *a: llamadas.append(("escribir",)))
    monkeypatch.setattr(q4, "atender", lambda *a: llamadas.append(("atender", a)))
    monkeypatch.setattr(q4, "atender_prefill",
                        lambda *a, **kw: llamadas.append(("prefill", a, kw)))
    capa_obj = object.__new__(mod.Qwen4QSAKVInt8)
    torch.nn.Module.__init__(capa_obj)
    capa_obj.layer_name = capa
    capa_obj.indexer = _Indexador(skip_topk)
    capa_obj.kv_cache = torch.zeros(4, dtype=torch.int8)
    capa_obj.topk_indices_buffer = torch.zeros(64, q4.NIDX, dtype=torch.int32)
    capa_obj._q4_ek, capa_obj._q4_magias = 7, (11, 13)
    capa_obj._q4_max_tokens = 64
    capa_obj._q4_prefill_sk = llave
    capa_obj._q4_es_mtp = "mtp" in capa.split(".")
    principal = types.SimpleNamespace(num_actual_tokens=t, max_seq_len=max_seq_len,
                                      slot_mapping=torch.zeros(t, dtype=torch.int64),
                                      block_table=torch.zeros(1, 4, dtype=torch.int32))
    posiciones = torch.arange(t, dtype=torch.int64) + 100
    lado = types.SimpleNamespace(num_actual_tokens=t,
                                 token_to_req=torch.zeros(t, dtype=torch.int32),
                                 logical_positions=posiciones)
    ctx = types.SimpleNamespace(attn_metadata={capa: principal, "lado": lado})
    monkeypatch.setattr(mod, "get_forward_context", lambda: ctx)
    x = torch.zeros(t, 8, 256)
    out = torch.zeros(t, 8, 256)
    capa_obj._run_qsa(x, posiciones, x, x, x, out)
    assert llamadas[0] == ("escribir",) and len(llamadas) == 2
    return llamadas[1], capa_obj.indexer.seleccionar, posiciones


@pytest.mark.parametrize("t", [1, 41, 42, 64])
@pytest.mark.parametrize("max_seq_len", [100, 40000])
def test_apagada_es_el_camino_de_siempre(monkeypatch, t, max_seq_len):
    atencion, sel, _ = _correr(monkeypatch, llave=False, t=t, max_seq_len=max_seq_len)
    assert atencion[0] == "atender" and sel == [True]


@pytest.mark.parametrize("t", [1, 4, q4.tokens_partidos(SMS)])
def test_decode_y_verificacion_no_cambian(monkeypatch, t):
    atencion, sel, _ = _correr(monkeypatch, llave=True, t=t, max_seq_len=100)
    assert atencion[0] == "atender" and sel == [True]


@pytest.mark.parametrize("max_seq_len, lista", [(64, False), (q4.NIDX, False),
                                                (q4.NIDX + 1, True), (40000, True)])
def test_prefill_por_sk57_y_sk58(monkeypatch, max_seq_len, lista):
    t = q4.tokens_partidos(SMS) + 1
    atencion, sel, posiciones = _correr(monkeypatch, llave=True, t=t,
                                        max_seq_len=max_seq_len)
    assert atencion[0] == "prefill"
    assert atencion[2] == {"lista": lista,
                           "causales": q4.causales_al_menos(t, max_seq_len)}
    assert sel == [lista]
    assert atencion[1][0] == t and torch.equal(atencion[1][5], posiciones)


def test_el_mtp_siempre_elige(monkeypatch):
    t = 64
    capa = "mtp.layers.40.self_attn.attn"
    atencion, sel, _ = _correr(monkeypatch, llave=True, t=t, max_seq_len=100,
                               capa=capa)
    assert atencion[0] == "prefill" and atencion[2]["lista"] is True
    assert sel == [True]
    atencion, _, _ = _correr(monkeypatch, llave=True, t=t, max_seq_len=100, capa=capa,
                             skip_topk=True)
    assert atencion[0] == "atender"


def test_atender_prefill_rechaza_entradas(monkeypatch):
    lanzados = []
    monkeypatch.setattr(q4, "_kernel", lambda n: types.SimpleNamespace(
        lanzar=lambda grid, args, shared: lanzados.append((n, grid, shared))))
    monkeypatch.setattr(q4, "bloque", lambda kv: (2096, 52323648, 5))
    t = 50
    idx = torch.zeros(t, q4.NIDX, dtype=torch.int32)
    t2r = torch.zeros(t, dtype=torch.int32)
    bt = torch.zeros(1, 8, dtype=torch.int32)
    pos = torch.zeros(t, dtype=torch.int64)
    out = torch.zeros(t, 8, 256, dtype=torch.bfloat16)
    esp = {"q8": None, "mqb": None}
    q4.atender_prefill(t, None, idx, t2r, bt, pos, out, esp, 3)
    assert lanzados == [("causal", (13, 1), q4.SHARED_CAUSAL),
                        ("prefill", (t, 1), q4.SHARED_PREFILL)]
    lanzados.clear()
    q4.atender_prefill(t, None, idx, t2r, bt, pos, out, esp, 3, causales=t, corte=t)
    assert [x[0] for x in lanzados] == ["causal", "prefill"]
    lanzados.clear()
    q4.atender_prefill(t, None, idx[:, :5], t2r, bt, pos, out, esp, 3, lista=False)
    assert [x[0] for x in lanzados] == ["causal"]
    for malo in (dict(pos=pos.int()), dict(idx=idx[:, :5]),
                 dict(out=out.float())):
        kw = dict(idx=idx, pos=pos, out=out) | malo
        with pytest.raises(ValueError):
            q4.atender_prefill(t, None, kw["idx"], t2r, bt, kw["pos"], kw["out"], esp,
                               3)
    monkeypatch.setattr(q4, "bloque", lambda kv: (8192, 1 << 20, 5))
    with pytest.raises(RuntimeError, match="sk58"):
        q4.atender_prefill(t, None, idx, t2r, bt, pos, out, esp, 3)


def test_corte_por_filas_causales(monkeypatch):
    """Con menos filas causales que el corte, sk58 sola con causal_max = -1, y las
    filas de pos < 0 quedan en cero (como las deja sk57); con lista=False, sk57."""
    lanzados = []
    monkeypatch.setattr(q4, "_kernel", lambda n: types.SimpleNamespace(
        lanzar=lambda grid, args, shared: lanzados.append((n, grid, args[-1]))))
    monkeypatch.setattr(q4, "bloque", lambda kv: (2096, 52323648, 5))
    monkeypatch.delenv("VLLM_Q4_QSA_PREFILL_CORTE", raising=False)
    t = 50
    idx = torch.zeros(t, q4.NIDX, dtype=torch.int32)
    t2r = torch.zeros(t, dtype=torch.int32)
    bt = torch.zeros(1, 8, dtype=torch.int32)
    pos = torch.arange(t, dtype=torch.int64) + 3000
    pos[-4:] = -1
    out = torch.ones(t, 8, 256, dtype=torch.bfloat16)
    esp = {"q8": None, "mqb": None}
    assert q4.corte_causales() == 228
    q4.atender_prefill(t, None, idx, t2r, bt, pos, out, esp, 3, causales=3)
    assert lanzados == [("prefill", (t, 1), -1)]
    assert not out[-4:].any() and out[:-4].eq(1).all()
    lanzados.clear()
    monkeypatch.setenv("VLLM_Q4_QSA_PREFILL_CORTE", "2")
    q4.atender_prefill(t, None, idx, t2r, bt, pos, out, esp, 3, causales=3)
    assert [x[0] for x in lanzados] == ["causal", "prefill"]
    lanzados.clear()
    q4.atender_prefill(t, None, idx, t2r, bt, pos, out, esp, 3, lista=False,
                       causales=0, corte=228)
    assert [x[0] for x in lanzados] == ["causal"]


@pytest.mark.parametrize("t, max_seq_len, esperado", [
    (2048, 2048, 2048), (2048, 4096, 3), (2048, 3072, 1027), (2048, 8192, 0),
    (100, 2051, 100), (100, 2100, 51)])
def test_causales_al_menos(t, max_seq_len, esperado):
    assert q4.causales_al_menos(t, max_seq_len) == esperado
    pos = torch.arange(max_seq_len - t, max_seq_len)
    assert esperado == int((pos <= q4.CAUSAL_MAX).sum())


# --- la fila del panel ----------------------------------------------------------------


def _registro(rangos=(0, 1), capas=None, mtp=(), extra=""):
    capas = range(3, 40, 4) if capas is None else capas
    lineas = []
    for r in rangos:
        nombres = [f"model.layers.{i}.self_attn.attn" for i in capas]
        nombres += [f"mtp.layers.{40 + i}.self_attn.attn" for i in mtp]
        for n in nombres:
            cola = "; el MTP siempre elige" if n.startswith("mtp.") else ""
            lineas.append(f"(Worker_TP{r} pid=2) INFO [qsa_kv_int8.py:115] [Q4 QSA "
                          f"prefill] {n} rank {r}: prefill por sk57 (causal, 4 tokens "
                          f"por bloque) y sk58 (lista){cola}")
    return "\n".join(lineas) + "\n" + extra


def _datos(tmp_path):
    for nombre, cfg in ((llaves_q4.CANDIDATA["modelo"], {"text_config": {
            "layer_types": (
            ["linear_attention"] * 3 + ["full_attention"]) * 10}}),
            ("q4-w4-mtp", {"text_config": {"mtp_num_hidden_layers": 1}})):
        (tmp_path / nombre).mkdir()
        (tmp_path / nombre / "config.json").write_text(json.dumps(cfg))
    return tmp_path


class _Panel:
    def __init__(self):
        self.filas = []

    def anotar(self, texto):
        self.filas.append(texto)


@pytest.mark.parametrize("modo, texto, ok", [
    ("base", _registro(), True),
    ("mtp2", _registro(mtp=[0]), True),
    ("mtp2", _registro(), False),
    ("base", _registro(rangos=(0,)), False),
    ("base", _registro(capas=range(3, 36, 4)), False),
    ("base", _registro(extra="NotImplementedError: VLLM_Q4_QSA_PREFILL_SK=1: sk58 "
                             "pide BS <= 4096"), False),
])
def test_revisar_qsa_prefill(tmp_path, modo, texto, ok):
    log = tmp_path / "s.log"
    log.write_text(texto)
    panel = _Panel()
    if ok:
        llave.revisar_qsa_prefill(log, panel, _datos(tmp_path), modo)
        assert panel.filas[0].startswith("llave QSA prefill ok ")
    else:
        with pytest.raises(SystemExit):
            llave.revisar_qsa_prefill(log, panel, _datos(tmp_path), modo)
        assert "MAL" in panel.filas[0]


def test_revisar_pasa_por_llaves_q4(tmp_path, monkeypatch):
    vistas = []
    monkeypatch.setattr(llave, "revisar_qsa_prefill", lambda *x: vistas.append(x))
    ap = argparse.ArgumentParser()
    ap.add_argument("modo")
    llaves_q4.agregar(ap)
    a = ap.parse_args(["base", "--qsa-prefill-sk"])
    funciones = {"revisar_kv_int8": lambda *x: vistas.append(("kv",) + x)}
    llaves_q4.revisar(a, funciones, tmp_path / "log", "p", tmp_path)
    assert vistas == [("kv", tmp_path / "log", "p", tmp_path, "base"),
                      (tmp_path / "log", "p", tmp_path, "base")]


# --- el modelo chico ------------------------------------------------------------------


def test_modelo_chico_con_la_llave(monkeypatch):
    """Sin la KV int8 (el modelo chico no la puede usar: head_dim 32) la llave no se
    usaria: es error al armar el modelo, no un repliegue callado; apagada, arma."""
    import test_q4_vllm_vs_hf as hf

    monkeypatch.delenv("VLLM_Q4_KV_INT8", raising=False)
    for valor in ("0", "1"):
        monkeypatch.setenv("VLLM_Q4_QSA_PREFILL_SK", valor)
        with pytest.MonkeyPatch.context() as mp:
            hf.sustituir(mp)
            if valor == "1":
                with pytest.raises(NotImplementedError, match="VLLM_Q4_KV_INT8"):
                    hf.armar_fork()
            else:
                hf.armar_fork()
