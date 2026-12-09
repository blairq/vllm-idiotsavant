# SPDX-License-Identifier: Apache-2.0
"""El cableado de VLLM_Q4_GDN_SIN_CEROS y VLLM_Q4_GDN_SK70 en CPU (sin kernels).

Que garantiza
-------------
* El op ``qwen4_gdn_decode`` (gdn_sk70_q4.gdn_decode_q4), con una capa de mentira que
  anota lo que se le llama:
  - en un paso de decode sin especular y sin SK-70, llama a los dos metodos de la clase
    base que usa hoy ``_forward_core_fused_norm`` en ese paso, con las mismas vistas
    (qkv, b, a, compuerta), y NO rellena la salida con ceros;
  - fuera de decode (sin metadatos, prefill, especulativo) rellena con ceros y sigue por
    ``_forward_core_fused_norm_packed``, como siempre;
  - con SK-70, lanza el kernel con la grilla (8, 8, n), los punteros y los pasos del
    estado en layout SD, y no llama a Triton; con mas de NMAX tokens es error (no hay
    repliegue en silencio con la llave prendida).
* ``motivo_geometria`` acepta la geometria del Qwen4 por placa con TP=2 y rechaza otra.
* El modelo chico (``datos/q4_chico``): con las llaves, al_cargar corre al cargar y no
  toca capas sin juntar.

    VLLM_TARGET_DEVICE=cpu .venv/bin/python -m pytest -q \
        --confcutdir=tests/idiotsavant \
        -p no:cacheprovider tests/idiotsavant/test_gdn_sk70_q4_cpu.py
"""

import os

os.environ.setdefault("VLLM_TARGET_DEVICE", "cpu")

import pathlib  # noqa: E402
import sys  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from vllm.idiotsavant import gdn_sk70_q4 as g70  # noqa: E402

COLS = 6144 + 32 + 16


class Capa:
    """Lo que gdn_decode_q4 usa de una Qwen4GDNJuntas; anota las llamadas."""

    def __init__(self, sk70=False):
        self.prefix = "model.layers.0.linear_attn"
        self._q4_juntas = (6144, 32)
        self.key_dim, self.value_dim, self.tp_size, self.head_v_dim = 2048, 4096, 2, 128
        self.enable_packed_recurrent_decode = True
        self.llamadas = []
        self.kv_cache = (torch.zeros(5, 3, 4096, dtype=torch.bfloat16),
                         torch.zeros(5, 16, 128, 128))
        if sk70:
            self._q4_sk70_par = (torch.zeros(16), torch.zeros(16), torch.zeros(128),
                                 torch.zeros(4096, 4, dtype=torch.bfloat16))
            self._q4_gdn_placa = {"k": self, "o32": torch.zeros(16, 16, 128),
                                  "cnt": torch.zeros(16, 8, dtype=torch.int32)}

    def split_ba(self, ba):
        return ba.chunk(2, dim=-1)

    def _forward_core_decode_non_spec(self, **kw):
        self.llamadas.append(("decode", kw))

    def _rms_norm_gated_cuda(self, x, gate, out):
        self.llamadas.append(("norma", (x, gate, out)))

    def _forward_core_fused_norm_packed(self, **kw):
        self.llamadas.append(("siempre", kw))

    def lanzar(self, grid, args, shared=0, sync=False):
        self.llamadas.append(("sk70", (grid, args)))


def _md(n=1, decode=True, spec=False):
    return SimpleNamespace(
        spec_sequence_masks=torch.ones(1) if spec else None,
        num_prefills=0 if decode else 1, num_decodes=n if decode else 0,
        num_actual_tokens=n, num_spec_decodes=1 if spec else 0,
        non_spec_state_indices_tensor=torch.arange(1, n + 1, dtype=torch.int32))


@pytest.fixture
def contexto(monkeypatch):
    import vllm.forward_context as fc

    estado = {}
    monkeypatch.setattr(fc, "get_forward_context", lambda: SimpleNamespace(
        attn_metadata=estado.get("md")))
    return estado


def _correr(capa, md_capa, contexto, n=1):
    contexto["md"] = None if md_capa is None else {capa.prefix: md_capa}
    juntas = torch.randn(n, COLS).bfloat16()
    sal = torch.full((n, 16, 128), 7.0, dtype=torch.bfloat16)
    g70.gdn_decode_q4(juntas, sal, capa)
    return juntas, sal


def test_decode_sin_ceros_mismas_vistas_y_sin_relleno(contexto):
    capa = Capa()
    juntas, sal = _correr(capa, _md(), contexto)
    assert [c[0] for c in capa.llamadas] == ["decode", "norma"]
    kw = capa.llamadas[0][1]
    assert torch.equal(kw["mixed_qkv"], juntas[:, :4096])
    assert torch.equal(kw["b"], juntas[:, 6144:6160])
    assert torch.equal(kw["a"], juntas[:, 6160:6176])
    assert kw["core_attn_out"] is sal
    x, gate, out = capa.llamadas[1][1]
    assert torch.equal(gate, juntas[:, 4096:6144].reshape(1, 16, 128))
    assert x.data_ptr() == out.data_ptr() == sal.data_ptr()
    assert (sal == 7.0).all()  # nadie la relleno


@pytest.mark.parametrize("caso", ["sin_metadatos", "prefill", "especulativo"])
def test_fuera_de_decode_como_siempre(contexto, caso):
    capa = Capa(sk70=True)
    md = {"sin_metadatos": None, "prefill": _md(decode=False),
          "especulativo": _md(spec=True)}[caso]
    juntas, sal = _correr(capa, md, contexto)
    assert [c[0] for c in capa.llamadas] == ["siempre"]
    kw = capa.llamadas[0][1]
    assert torch.equal(kw["mixed_qkvz"], juntas[:, :6144])
    assert torch.equal(kw["ba"], juntas[:, 6144:6176])
    assert not sal.any()


def test_sk70_lanza_con_los_pasos_del_estado(contexto):
    capa = Capa(sk70=True)
    juntas, sal = _correr(capa, _md(n=2), contexto, n=2)
    assert [c[0] for c in capa.llamadas] == ["sk70"]
    grid, args = capa.llamadas[0][1]
    assert grid == (8, 8, 2)
    assert args[0] is juntas and args[1].data_ptr() == juntas[:, 6144:].data_ptr()
    assert args[2] == COLS
    # estado de la conv SD [5, 3, 4096] visto [5, 4096, 3]: canal paso 1, token 4096
    assert tuple(args[5:8]) == (3 * 4096, 1, 4096)
    assert args[9] == 16 * 128 * 128 and args[-1] is sal
    assert (sal == 7.0).all()


def test_sk70_con_muchos_tokens_es_error(contexto):
    """Regla: con la llave prendida no hay repliegue en silencio."""
    capa = Capa(sk70=True)
    n = g70.NMAX + 1
    with pytest.raises(RuntimeError, match="VLLM_Q4_GDN_SK70=1 pero"):
        _correr(capa, _md(n=n), contexto, n=n)
    assert capa.llamadas == []


@pytest.mark.parametrize("spec,seqs", [(object(), 1), (None, g70.NMAX + 1)])
def test_sk70_lo_que_no_cubre_es_error_al_cargar(monkeypatch, spec, seqs):
    """Con la llave prendida, especular o mas de NMAX pedidos no se repliegan."""
    import types
    monkeypatch.setenv("VLLM_Q4_GEMM_JUNTAS", "1")
    monkeypatch.setenv("VLLM_Q4_GDN_SK70", "1")
    sc = types.SimpleNamespace(max_num_batched_tokens=2048, max_num_seqs=seqs)
    modelo = torch.nn.Module()
    modelo.vllm_config = types.SimpleNamespace(speculative_config=spec,
                                               scheduler_config=sc)
    with pytest.raises(ValueError, match="VLLM_Q4_GDN_SK70=1"):
        g70.al_cargar(modelo)


class Capa71(Capa):
    """Capa con SK-71 prendida; ``k`` filas de borrador (0 = sin especular)."""

    def __init__(self, k=0):
        super().__init__(sk70=True)
        self._q4_sk71 = k + 1
        self.kv_cache = (torch.zeros(5, k + 3, 4096, dtype=torch.bfloat16),
                         torch.zeros(5, 16, 128, 128))
        self._g122_cinta = torch.zeros(4, max(k, 1), 8 * 128 + 16 * 128 + 32)
        self._q4_gdn_placa = {"k": self, "o32": torch.zeros(8, 16, 128),
                              "cnt": torch.zeros(1, 8, dtype=torch.int32),
                              "unos": torch.ones(1, dtype=torch.int32), "pedidos": 1,
                              "k70": self, "o32_70": torch.zeros(16, 16, 128),
                              "cnt70": torch.zeros(16, 8, dtype=torch.int32)}


def _md_spec(n=1, k=7, filas=None, prefills=0):
    filas = n * (k + 1) if filas is None else filas
    return SimpleNamespace(
        spec_sequence_masks=torch.ones(n), num_prefills=prefills, num_decodes=0,
        num_spec_decodes=n, num_spec_decode_tokens=filas, num_actual_tokens=filas,
        spec_query_start_loc=torch.arange(0, (n + 1) * (k + 1), k + 1,
                                          dtype=torch.int32),
        spec_state_indices_tensor=torch.arange(1, 1 + n * (k + 1), dtype=torch.int32
                                               ).view(n, k + 1),
        num_accepted_tokens=torch.ones(n, dtype=torch.int32),
        g122_slots=torch.ones(n, dtype=torch.int32))


def _md_dec(n=1):
    md = _md(n=n)
    md.num_spec_decodes, md.num_decode_tokens = 0, n
    md.non_spec_query_start_loc = torch.arange(n + 1, dtype=torch.int32)
    return md


def test_sk71_verificacion_lanza_con_la_cinta_y_la_columna_0(contexto):
    capa = Capa71(k=7)
    juntas, sal = _correr(capa, _md_spec(), contexto, n=8)
    assert [c[0] for c in capa.llamadas] == ["sk70"]  # el lanzador de mentira
    grid, a = capa.llamadas[0][1]
    assert grid == (8, 8, 1)
    assert a[3].tolist() == [0, 8]  # cu
    assert tuple(a[6:9]) == (10 * 4096, 1, 4096)  # estado de la conv de L = 10
    assert a[11].tolist() == [[1, 2, 3, 4, 5, 6, 7, 8]] and a[12] == 8  # columna 0
    assert a[14].value == 0 and a[15].value == 0  # camino y padre NULL: cadena
    assert a[17] is capa._g122_cinta and a[18] == capa._g122_cinta.stride(0)
    assert a[24] is sal and (sal == 7.0).all()


@pytest.mark.parametrize("k", [0, 7])
def test_sk71_decode_de_una_fila_va_por_sk70(contexto, k):
    """T = 1 por el cuerpo de SK-70, sobre las columnas 0..2 del estado de la conv de
    K + 3 columnas (lo que lee la verificacion siguiente)."""
    capa = Capa71(k=k)
    juntas, sal = _correr(capa, _md_dec(), contexto)
    grid, a = capa.llamadas[0][1]
    assert grid == (8, 8, 1) and len(a) == 17  # la firma de sk70_gdn_decode1
    assert tuple(a[5:8]) == ((k + 3) * 4096, 1, 4096)
    assert a[14] is capa._q4_gdn_placa["o32_70"] and a[-1] is sal


def test_sk71_decode_con_muchos_pedidos_va_por_sk71(contexto):
    capa = Capa71(k=0)
    n = g70.NMAX + 1
    capa._q4_gdn_placa["pedidos"] = n
    _correr(capa, _md_dec(n=n), contexto, n=n)
    grid, a = capa.llamadas[0][1]
    assert grid == (8, 8, n) and len(a) == 30 and a[12] == 1 and a[18] == 0
    assert all(x.value == 0 for x in a[25:])  # sin out_proj A8: q8 NULL


@pytest.mark.parametrize("md, motivo", [
    (_md_spec(filas=9), "de 1 a 8 filas por pedido"),  # mas filas que K + 1
    (_md_spec(prefills=1), "paso mixto sin spec_token_indx"),
])
def test_sk71_lo_que_no_cubre_es_error_en_el_paso(contexto, md, motivo):
    capa = Capa71(k=7)
    with pytest.raises(RuntimeError, match=motivo):
        _correr(capa, md, contexto, n=8)
    assert capa.llamadas == []


def test_sk71_paso_mixto_spec_y_decode(contexto):
    capa = Capa71(k=7)
    capa._q4_gdn_placa["pedidos"] = 2
    md = _md_spec(n=1, filas=8)
    md.num_decodes = 1
    md.num_decode_tokens = 1
    md.num_actual_tokens = 9
    md.spec_token_indx = torch.arange(8, dtype=torch.int64)
    md.non_spec_token_indx = torch.tensor([8], dtype=torch.int64)
    md.non_spec_query_start_loc = torch.tensor([0, 1], dtype=torch.int32)
    md.non_spec_state_indices_tensor = torch.tensor([2], dtype=torch.int32)
    _correr(capa, md, contexto, n=9)
    assert len(capa.llamadas) == 2
    assert len(capa.llamadas[0][1][1]) == 30  # parte spec -> sk71_gdn_verif
    assert len(capa.llamadas[1][1][1]) == 17  # parte decode -> sk70_gdn_decode1


def test_sk71_prefill_como_siempre(contexto):
    capa = Capa71(k=7)
    _correr(capa, _md(decode=False), contexto)
    assert [c[0] for c in capa.llamadas] == ["siempre"]


def _vc(k=7, seqs=1, modo="none"):
    spec = None if k is None else SimpleNamespace(num_speculative_tokens=k)
    return SimpleNamespace(speculative_config=spec,
                           scheduler_config=SimpleNamespace(max_num_seqs=seqs),
                           cache_config=SimpleNamespace(mamba_cache_mode=modo))


@pytest.mark.parametrize("vc, t, motivo", [
    (_vc(k=None), 1, None),
    (_vc(), 8, None),
    (_vc(k=8), 9, "tope 8"),
    (_vc(seqs=2), 8, None),
    (_vc(modo="align"), 8, None),
])
def test_sk71_al_cargar_sabe_si_se_puede_usar(monkeypatch, vc, t, motivo):
    from vllm.idiotsavant import gdn_cinta

    monkeypatch.setattr(gdn_cinta, "arbol", lambda: False)  # opciones del servidor
    tt, m = g70.filas_sk71(vc)
    assert tt == t and (m is None if motivo is None else motivo in m)


def test_sk70_y_sk71_juntas_es_error(monkeypatch):
    monkeypatch.setenv("VLLM_Q4_GEMM_JUNTAS", "1")
    monkeypatch.setenv("VLLM_Q4_GDN_SK70", "1")
    monkeypatch.setenv("VLLM_Q4_GDN_SK71", "1")
    with pytest.raises(ValueError, match="una sola"):
        g70.al_cargar(torch.nn.Module())


def test_pn122_materializar_acepta_fp32_y_marca_sk71():
    """_init_meta soporta ssm fp32 (Qwen4) y distingue capas SK-71 (cinta con e=exp(g))
    de capas PN122 (cinta con g)."""
    from vllm.idiotsavant import gdn_cinta

    capa0 = SimpleNamespace(_g122_cinta=torch.zeros(1),
                            kv_cache=(None, torch.zeros(2, 16, 128, 128)),
                            num_k_heads=16, num_v_heads=32, head_k_dim=128,
                            head_v_dim=128, tp_size=2, num_spec=7)
    capa1 = SimpleNamespace(_g122_cinta=torch.zeros(1), _q4_sk71=8,
                            kv_cache=(None, torch.zeros(2, 16, 128, 128)),
                            num_k_heads=16, num_v_heads=32, head_k_dim=128,
                            head_v_dim=128, tp_size=2, num_spec=7)
    ctx = SimpleNamespace(mamba_group_ids=[0])
    kvc = SimpleNamespace(kv_cache_groups=[SimpleNamespace(layer_names=["l0", "l1"])])
    gdn_cinta._meta.ssm_addrs = None
    assert gdn_cinta._init_meta(ctx, kvc, {"l0": capa0, "l1": capa1}) is True
    assert gdn_cinta._meta.ssm_fp32 is True
    assert gdn_cinta._meta.es_sk71.tolist() == [0, 1]
    gdn_cinta._meta.ssm_addrs = None


def _capa_q8(k=7):
    capa = Capa71(k=k)
    capa.out_proj = SimpleNamespace(_q4a8_signos=torch.ones(2048, dtype=torch.int32),
                                    input_global_scale=torch.ones(1))
    q8 = (torch.zeros(8, 2048, dtype=torch.int8), torch.zeros(8, 1))
    capa._q4_gdn_placa["cnt2"] = torch.zeros(1, dtype=torch.int32)
    return capa, q8


@pytest.mark.parametrize("md, filas", [(_md_spec(), 8), (_md_dec(), 1)])
def test_sk71_con_out_proj_a8_escribe_la_entrada_int8(contexto, md, filas):
    """Con out_proj W4A8, SK-71 recibe signos, q8, esc, gscale y cnt2 de out_proj, y
    el decode de 1 fila va por SK-71 (SK-70 no rota)."""
    capa, q8 = _capa_q8(k=7 if filas == 8 else 0)
    if filas == 1:
        capa.kv_cache = (torch.zeros(5, 3, 4096, dtype=torch.bfloat16),
                         capa.kv_cache[1])
    contexto["md"] = {capa.prefix: md}
    juntas = torch.randn(filas, COLS).bfloat16()
    sal = torch.zeros(filas, 16, 128, dtype=torch.bfloat16)
    g70.gdn_decode_q4(juntas, sal, capa, q8)
    grid, a = capa.llamadas[0][1]
    assert len(a) == 30 and a[24] is sal
    assert a[25] is capa.out_proj._q4a8_signos and a[26] is q8[0] and a[27] is q8[1]
    assert a[28] is capa.out_proj.input_global_scale
    assert a[29] is capa._q4_gdn_placa["cnt2"]


def test_sk71_prefill_con_out_proj_a8_corre_sk42bf(contexto, monkeypatch):
    from vllm.idiotsavant import a8_q4

    capa, q8 = _capa_q8()
    monkeypatch.setattr(a8_q4, "_kernel", lambda *a: capa)
    contexto["md"] = {capa.prefix: _md(decode=False)}
    sal = torch.zeros(1, 16, 128, dtype=torch.bfloat16)
    g70.gdn_decode_q4(torch.randn(1, COLS).bfloat16(), sal, capa, q8)
    assert [c[0] for c in capa.llamadas] == ["siempre", "sk70"]  # el lanzador
    grid, a = capa.llamadas[1][1]
    assert grid == (1, 1) and a[2] is q8[0] and a[3] is q8[1] and a[5] == 2048


def test_out_proj_q8_es_gemm_int8_y_la_reduccion(monkeypatch):
    from vllm.idiotsavant import a8_q4
    from vllm.model_executor.layers import linear as lin_mod

    vistos = []
    monkeypatch.setattr(a8_q4, "gemm_int8", lambda k, lin, q, e: (vistos.append(
        (k, q, e)), q.float())[1])
    monkeypatch.setattr(lin_mod._g120, "activo", lambda: False)
    monkeypatch.setattr(lin_mod, "tensor_model_parallel_all_reduce", lambda x: x + 1)
    lin = SimpleNamespace(scheme=SimpleNamespace(kernel="k"), reduce_results=True,
                          tp_size=2)
    q, e = torch.ones(2, 3, dtype=torch.int8), torch.ones(2, 1)
    out = g70.out_proj_q8(lin, q, e)
    assert vistos == [("k", q, e)] and torch.equal(out, q.float() + 1)


def test_geometria():
    norma = SimpleNamespace(activation="sigmoid", norm_before_gate=True,
                            group_size=None, bias=None, eps=1e-6)
    capa = SimpleNamespace(
        tp_size=2, num_k_heads=16, num_v_heads=32, head_k_dim=128, head_v_dim=128,
        conv1d=SimpleNamespace(weight=torch.zeros(4096, 1, 4, dtype=torch.bfloat16),
                               bias=None),
        activation="silu", norm=norma, layer_norm_epsilon=1e-6, _q4_juntas=(6144, 32))
    assert g70.motivo_geometria(capa) is None
    capa.tp_size = 1
    assert "cabezas" in g70.motivo_geometria(capa)
    capa.tp_size, norma.activation = 2, "silu"
    assert "norma" in g70.motivo_geometria(capa)


@pytest.mark.parametrize("llave", ["VLLM_Q4_GDN_SK70", "VLLM_Q4_GDN_SK71"])
def test_modelo_chico_con_las_llaves(monkeypatch, llave):
    """Con las llaves, el modelo chico llama a al_cargar y no toca capas sin juntar."""
    import test_q4_vllm_vs_hf as hf

    from vllm.model_executor.model_loader.utils import process_weights_after_loading

    monkeypatch.setenv("VLLM_Q4_GEMM_JUNTAS", "1")
    monkeypatch.setenv(llave, "1")
    vistos = []
    original = g70.al_cargar
    monkeypatch.setattr(g70, "al_cargar", lambda mod: (vistos.append(mod),
                                                       original(mod)))
    with pytest.MonkeyPatch.context() as mp:
        hf.sustituir(mp)
        oraculo = hf.armar_oraculo()
        fork, vc = hf.armar_fork()
        fork.load_weights(hf.pesos_como_checkpoint(oraculo))
        process_weights_after_loading(fork, vc.model_config, torch.device("cpu"))
    assert len(vistos) == 1
    from vllm.models.qwen4_exp.nvidia.gdn_juntas import Qwen4GDNJuntas

    capas = [m for m in fork.modules() if isinstance(m, Qwen4GDNJuntas)]
    assert capas and all(m._q4_gdn_sal is None for m in capas)


def _cc_despues_del_gancho(monkeypatch, llaves):
    """Una CompilationConfig por el gancho del Qwen4 y por set_splitting_ops_for_v1."""
    from vllm.config import CompilationConfig
    from vllm.config.compilation import CompilationMode
    from vllm.model_executor.models import config as mc

    for v in ("VLLM_Q4_GDN_SIN_CEROS", "VLLM_Q4_GDN_SK70", "VLLM_Q4_GDN_SK71"):
        monkeypatch.setenv(v, "1" if v in llaves else "0")
    cc = CompilationConfig(mode=CompilationMode.VLLM_COMPILE)
    # solo el tramo del gancho: lo demas de verify_and_update_config pide un modelo
    if llaves:
        g70.sumar_op_de_corte(cc)
    texto = pathlib.Path(mc.__file__).read_text()
    assert ("if (envs.VLLM_Q4_GDN_SIN_CEROS or envs.VLLM_Q4_GDN_SK70\n"
            "                or envs.VLLM_Q4_GDN_SK71):") in texto
    cc.set_splitting_ops_for_v1(all2all_backend="allgather_reducescatter")
    return cc


def test_apagadas_la_lista_y_la_huella_son_las_de_siempre(monkeypatch):
    """Apagadas: la lista de la clase no nombra el op, el gancho no toca la instancia
    y la huella es la de una CompilationConfig sin gancho. Prendidas: el op corta."""
    from vllm.config import CompilationConfig
    from vllm.config.compilation import CompilationMode

    assert g70.OP not in CompilationConfig._attention_ops
    base = CompilationConfig(mode=CompilationMode.VLLM_COMPILE)
    base.set_splitting_ops_for_v1(all2all_backend="allgather_reducescatter")
    cc = _cc_despues_del_gancho(monkeypatch, ())
    monkeypatch.setenv("VLLM_Q4_GDN_SK70", "0")
    g70.sumar_op_de_corte(cc)  # apagadas: no hace nada aunque se llame
    assert "_attention_ops" not in vars(cc)
    assert cc.splitting_ops == base.splitting_ops
    assert cc.compute_hash() == base.compute_hash()
    for llave in ("VLLM_Q4_GDN_SIN_CEROS", "VLLM_Q4_GDN_SK70", "VLLM_Q4_GDN_SK71"):
        on = _cc_despues_del_gancho(monkeypatch, (llave,))
        assert g70.OP in on.splitting_ops and on.splitting_ops_contain_attention()
        assert g70.OP not in CompilationConfig._attention_ops
