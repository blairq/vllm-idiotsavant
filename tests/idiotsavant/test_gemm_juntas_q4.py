# SPDX-License-Identifier: Apache-2.0
"""GEMM juntas del Qwen4 (vllm/idiotsavant/gemm_juntas_q4.py, PLAN 4.3).

Que garantiza
-------------
* ``juntar(grande, chica)`` deja en ``grande`` un Marlin cuya salida es
  ``[grande | chica | ceros]``. Las lineales se arman como en la carga: pesos int4
  empaquetados al azar en formato compressed-tensors (pack-quantized, grupo 128,
  escalas bf16) y el ``MarlinLinearKernel.process_weights_after_loading`` de siempre
  (repack, permutacion de escalas y, en in_proj_ba, el relleno de 32 a 64 columnas).
* Con 1 y 2 filas (el decode) la salida es BIT A BIT la de los dos GEMM separados.
  Con mas filas no siempre: Marlin reparte el trabajo segun el ancho y el orden de la
  suma en fp32 cambia. Medido (3 semillas): GDN exacto hasta 16 filas, con 32 y 64
  difieren 37-114 de 196.608-393.216 elementos de la grande; QSA, en la chica,
  1-3 elementos con 4-16 filas y 4-10 con 32-64, en la grande 35-91 con 32-64.
  Maxima diferencia 3,1e-3 del maximo de |y|: un ulp de bf16. Con mas de
  FILAS_EXACTAS filas se pide eso (2**-7 del maximo) y se imprime cuantos difieren.
* Formas por rango con TP=2 del Qwen4-35B-A3B (hidden 2048):
    GDN  in_proj_qkvz 6144 + in_proj_ba 32 (64 en Marlin) -> 6272 (relleno a 128)
    QSA  qkv_proj 4608 + index_qk_proj 640 (replicada)    -> 5248
* Los tiempos (grafo CUDA, 1 fila) de los dos GEMM separados contra el juntado se
  imprimen con ``-s``. Cada llamada usa los pesos de otra de ``CAPAS`` copias, asi
  los pesos no quedan en la L2 de una llamada a la siguiente (como en el decode, donde
  entre capa y capa pasan otros 30 MB).
"""

import time
from types import SimpleNamespace

import pytest
import torch
from torch import nn

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita GPU")

DEV = "cuda"
K = 2048
GRUPO = 128
CAPAS = 8
FORMAS = {"gdn": (6144, 32), "qsa": (4608, 640)}
ANCHO = {"gdn": 6272, "qsa": 5248}
FILAS = [1, 2, 4, 8, 16, 32, 64]
# Medido: bit a bit con 1 y 2 filas (ver la cabecera).
FILAS_EXACTAS = 2


@pytest.fixture(scope="module")
def tp1():
    """Grupo de TP de 1 proceso: los parametros de vLLM lo piden al construirse."""
    import socket

    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import (
        cleanup_dist_env_and_memory,
        ensure_model_parallel_initialized,
        init_distributed_environment,
    )

    with socket.socket() as so:
        so.bind(("127.0.0.1", 0))
        puerto = so.getsockname()[1]
    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment(1, 0, f"tcp://127.0.0.1:{puerto}", 0)
        ensure_model_parallel_initialized(1, 1)
        yield
    cleanup_dist_env_and_memory()


def _lineal(n: int, g: torch.Generator) -> nn.Module:
    """Una lineal W4A16 de n columnas como la deja la carga de compressed-tensors."""
    from vllm.model_executor.kernels.linear.mixed_precision.marlin import (
        MarlinLinearKernel,
    )
    from vllm.model_executor.kernels.linear.mixed_precision.MPLinearKernel import (
        MPLinearLayerConfig,
    )
    from vllm.model_executor.parameter import (
        GroupQuantScaleParameter,
        PackedvLLMParameter,
    )
    from vllm.scalar_type import scalar_types

    def nada(*a, **kw):
        return None

    lin = nn.Module()
    wq = torch.randint(
        -(2**31), 2**31 - 1, (n, K // 8), dtype=torch.int32, generator=g, device=DEV
    )
    esc = torch.rand((n, K // GRUPO), generator=g, device=DEV) * 0.014 + 0.002
    lin.register_parameter(
        "weight_packed",
        PackedvLLMParameter(
            data=wq,
            input_dim=1,
            output_dim=0,
            packed_dim=1,
            packed_factor=8,
            weight_loader=nada,
        ),
    )
    lin.register_parameter(
        "weight_scale",
        GroupQuantScaleParameter(
            data=esc.bfloat16(), output_dim=0, input_dim=1, weight_loader=nada
        ),
    )
    cfg = MPLinearLayerConfig(
        full_weight_shape=(K, n),
        partition_weight_shape=(K, n),
        weight_type=scalar_types.uint4b8,
        act_type=torch.bfloat16,
        group_size=GRUPO,
        zero_points=False,
        has_g_idx=False,
    )
    kernel = MarlinLinearKernel(
        cfg,
        w_q_param_name="weight_packed",
        w_s_param_name="weight_scale",
        w_zp_param_name="weight_zero_point",
        w_gidx_param_name="weight_g_idx",
    )
    kernel.process_weights_after_loading(lin)
    lin.scheme = SimpleNamespace(kernel=kernel)
    return lin


def _aplicar(lin: nn.Module, x: torch.Tensor) -> torch.Tensor:
    return lin.scheme.kernel.apply_weights(lin, x, None)


def _par(nombre: str, g: torch.Generator):
    n_grande, n_chica = FORMAS[nombre]
    return _lineal(n_grande, g), _lineal(n_chica, g)


def _dif(y: torch.Tensor, ref: torch.Tensor) -> tuple[int, float]:
    """(elementos distintos, maxima diferencia sobre el maximo de |ref|)."""
    d = (y.float() - ref.float()).abs()
    return int((d > 0).sum()), float(d.max() / ref.float().abs().max())


@pytest.mark.parametrize("nombre", sorted(FORMAS))
@pytest.mark.parametrize("filas", FILAS)
@pytest.mark.parametrize("semilla", [11, 12, 13])
def test_bit_a_bit(tp1, nombre, filas, semilla):
    from vllm.idiotsavant import gemm_juntas_q4

    g = torch.Generator(device=DEV).manual_seed(semilla)
    grande, chica = _par(nombre, g)
    x = torch.randn((filas, K), generator=g, device=DEV).bfloat16()
    y_grande, y_chica = _aplicar(grande, x), _aplicar(chica, x)
    assert torch.isfinite(y_grande).all() and torch.isfinite(y_chica).all()

    r = gemm_juntas_q4.juntar(grande, chica)
    assert r == FORMAS[nombre]
    n0, nc = r
    y = _aplicar(grande, x)
    assert y.shape == (filas, ANCHO[nombre])
    assert (y[:, n0 + nc :] == 0).all()
    dg, dc = _dif(y[:, :n0], y_grande), _dif(y[:, n0 : n0 + nc], y_chica)
    print(
        f"\n{nombre} filas={filas} semilla={semilla}: distintos, dif/max: "
        f"grande {dg[0]} {dg[1]:.1e}, chica {dc[0]} {dc[1]:.1e}"
    )
    if filas <= FILAS_EXACTAS:
        assert dg[0] == dc[0] == 0
    else:
        assert dg[1] <= 2**-7 and dc[1] <= 2**-7


def _us(fs, reps=CAPAS * 4):
    """Tiempo de placa por paso (us): reps pasos en un grafo CUDA; el paso i usa la
    copia i % CAPAS de los pesos."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for f in fs:
            f()
    torch.cuda.current_stream().wait_stream(s)
    grafo = torch.cuda.CUDAGraph()
    with torch.cuda.graph(grafo):
        for i in range(reps):
            fs[i % len(fs)]()
    grafo.replay()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(10):
        grafo.replay()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) * 1e3 / (10 * reps)


@pytest.mark.parametrize("nombre", sorted(FORMAS))
def test_tiempos_una_fila(tp1, nombre):
    from vllm.idiotsavant import gemm_juntas_q4

    g = torch.Generator(device=DEV).manual_seed(5)
    x = torch.randn((1, K), generator=g, device=DEV).bfloat16()
    pares = [_par(nombre, g) for _ in range(CAPAS)]
    t_grande = _us([lambda p=p: _aplicar(p[0], x) for p in pares])
    t_chica = _us([lambda p=p: _aplicar(p[1], x) for p in pares])
    t_separados = _us(
        [lambda p=p: (_aplicar(p[0], x), _aplicar(p[1], x)) for p in pares]
    )
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for grande, chica in pares:
        assert gemm_juntas_q4.juntar(grande, chica) is not None
    torch.cuda.synchronize()
    t_union = (time.perf_counter() - t0) * 1e3 / CAPAS
    t_junto = _us([lambda p=p: _aplicar(p[0], x) for p in pares])
    print(
        f"\n{nombre}, 1 fila, us por paso: grande {t_grande:.1f}, chica "
        f"{t_chica:.1f}, las dos {t_separados:.1f}, juntas {t_junto:.1f}; "
        f"juntar: {t_union:.2f} ms por capa"
    )
    assert t_junto < t_separados


def test_hook_del_cargador(tp1, monkeypatch):
    """El camino de la carga de punta a punta, con formas chicas de verdad: la clase
    que sirve vLLM (Qwen4ExpForConditionalGeneration, con el Qwen4ExpForCausalLM
    adentro) pasa por el process_weights_after_loading del cargador y quedan juntados
    el GDN y la QSA. El 06-12 el hook estaba solo en Qwen4ExpForCausalLM y el cargador
    lo llama en el modelo de arriba: la corrida del modelo no junto nada."""
    from vllm.model_executor.model_loader.utils import process_weights_after_loading
    from vllm.models.qwen4_exp.nvidia.gdn_juntas import Qwen4GDNJuntas
    from vllm.models.qwen4_exp.nvidia.model import (
        Qwen4ExpForCausalLM,
        Qwen4ExpForConditionalGeneration,
    )
    from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSAAttention

    def vacio(cls):
        m = cls.__new__(cls)
        nn.Module.__init__(m)
        return m

    g = torch.Generator(device=DEV).manual_seed(3)
    gdn = vacio(Qwen4GDNJuntas)
    gdn.in_proj_qkvz, gdn.in_proj_ba = _par("gdn", g)
    gdn.gqa_interleaved_layout = gdn.disable_tp_for_ba_proj = False
    gdn.prefix = "model.layers.0.linear_attn"
    qsa = vacio(Qwen4ExpQSAAttention)
    qsa.qkv_proj, qk = _par("qsa", g)
    qsa.indexer = nn.Module()
    qsa.indexer.index_qk_proj = qk
    qsa.indexer.qk_proyectado = False
    qsa._q4_juntas = None
    lm = vacio(Qwen4ExpForCausalLM)
    lm.gdn, lm.qsa = gdn, qsa
    lm.vllm_config = SimpleNamespace(  # lo lee a8_q4.al_cargar (sin rotacion: nada)
        model_config=SimpleNamespace(hf_config=SimpleNamespace()),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
    )
    arriba = vacio(Qwen4ExpForConditionalGeneration)
    arriba.language_model = lm

    x = torch.randn((1, K), generator=g, device=DEV).bfloat16()
    ref = (_aplicar(gdn.in_proj_qkvz, x), _aplicar(gdn.in_proj_ba, x))
    cfg = SimpleNamespace(
        word_embeddings_untied_by_checkpoint=False,
        quantization="compressed-tensors",
        dtype=torch.bfloat16,
    )
    monkeypatch.setenv("VLLM_Q4_GEMM_JUNTAS", "1")
    process_weights_after_loading(arriba, cfg, torch.device(DEV))

    assert gdn._q4_juntas == FORMAS["gdn"]
    assert qsa._q4_juntas == FORMAS["qsa"] and qsa.indexer.qk_proyectado
    y = _aplicar(gdn.in_proj_qkvz, x)
    assert torch.equal(y[:, :6144], ref[0]) and torch.equal(y[:, 6144:6176], ref[1])
    with pytest.raises(RuntimeError, match="ya estaba juntada"):
        lm.process_weights_after_loading()
