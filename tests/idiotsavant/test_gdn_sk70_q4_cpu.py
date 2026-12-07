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
        num_actual_tokens=n,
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


def test_modelo_chico_con_las_llaves(monkeypatch):
    """Con las llaves, el modelo chico llama a al_cargar y no toca capas sin juntar."""
    import test_q4_vllm_vs_hf as hf

    from vllm.model_executor.model_loader.utils import process_weights_after_loading

    monkeypatch.setenv("VLLM_Q4_GEMM_JUNTAS", "1")
    monkeypatch.setenv("VLLM_Q4_GDN_SK70", "1")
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

    for v in ("VLLM_Q4_GDN_SIN_CEROS", "VLLM_Q4_GDN_SK70"):
        monkeypatch.setenv(v, "1" if v in llaves else "0")
    cc = CompilationConfig(mode=CompilationMode.VLLM_COMPILE)
    # solo el tramo del gancho: lo demas de verify_and_update_config pide un modelo
    if any(v in llaves for v in ("VLLM_Q4_GDN_SIN_CEROS", "VLLM_Q4_GDN_SK70")):
        g70.sumar_op_de_corte(cc)
    texto = pathlib.Path(mc.__file__).read_text()
    assert "if envs.VLLM_Q4_GDN_SIN_CEROS or envs.VLLM_Q4_GDN_SK70:" in texto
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
    for llave in ("VLLM_Q4_GDN_SIN_CEROS", "VLLM_Q4_GDN_SK70"):
        on = _cc_despues_del_gancho(monkeypatch, (llave,))
        assert g70.OP in on.splitting_ops and on.splitting_ops_contain_attention()
        assert g70.OP not in CompilationConfig._attention_ops
