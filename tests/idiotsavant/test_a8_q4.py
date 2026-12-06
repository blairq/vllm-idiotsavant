# SPDX-License-Identifier: Apache-2.0
"""VLLM_Q4_A8 en la placa, sin modelo: lineal densa, GEMM juntas y MoE en W4A8.

Pesos al azar cuantizados con las piezas de vLLM (marlin_quantize con
input_dtype=int8, marlin_act_int8_process_scales), formas de un rango con TP=2.

Que garantiza
-------------
* Lineal densa: SK-42bf + Marlin W4A8 (``a8_q4.gemm_int8``) da la cuenta de la
  simulacion (int8 rotado decuantizado por el peso decuantizado) a error de las
  escalas int16 y de la suma fp32 (< 1e-2 relativo), con 1, 9 y 300 filas. Y una fila
  da lo mismo sola que dentro de 9 (verificacion especulativa).
* Dos lineales W4A8 con la misma escala global juntadas por gemm_juntas_q4 dan,
  por columnas, lo mismo que por separado (el formato Marlin de activacion int8 se
  puede concatenar como el bf16).
* MoE: ``a8_q4.moe_nucleo`` (SK-42bfr, SK-43bf, 2 Marlin MoE W4A8, SK-23bf, moe_sum)
  contra el MoE bf16 de moe_q4 con la entrada rotada en float y H256 aplicada a
  SiLU*up: < 3e-2 relativo en las filas que eligen los mismos 8 (el error del int8
  por token y por fila). Tambien en grafo CUDA, 5 repeticiones bit a bit iguales.

ESTADO: corrio en la placa el 06-12 (ver ESTADO.md, W4A8). test_tiempos_una_fila
imprime los tiempos con una fila (los recoge tiempos_q4.py).

    PATH=/usr/local/cuda/bin:$PATH .venv/bin/python -m pytest -q -s --noconftest \
        -p no:cacheprovider tests/idiotsavant/test_a8_q4.py
"""

import types

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita GPU")

DEV = "cuda"
HS, E, N, GRUPO = 2048, 256, 256, 128


def _signos():
    from vllm.idiotsavant import a8_q4

    return torch.from_numpy(a8_q4.signos_semilla(HS, 20260924)).to(DEV)


def _rotar(x, sg, bloque=HS):
    """x @ (diag(s) H) por bloques en float64, la de cuant.rotar."""
    h = torch.ones(1, 1, dtype=torch.float64, device=x.device)
    while h.shape[0] < bloque:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    y = x.double() * (1 if sg is None else sg.double())
    return (y.reshape(*y.shape[:-1], -1, bloque) @ (h / bloque**0.5)).reshape(y.shape)


def _q8(y):
    amax = y.abs().amax(-1, keepdim=True).clamp_min(1e-10)
    t = y * (127 / amax)
    return (torch.trunc(t) + torch.sign(t) * ((t - torch.trunc(t)).abs() >= 0.5)) * (
        amax / 127
    )


def _cuantizar(w, ocho=True):
    """w [n, k] -> (w_ref [k, n] decuantizado, q Marlin, s Marlin)."""
    from vllm.model_executor.layers.quantization.utils.marlin_utils_test import (
        marlin_quantize,
    )
    from vllm.scalar_type import scalar_types

    w_ref, q, s, _, _, _ = marlin_quantize(
        w.T.contiguous(),
        scalar_types.uint4b8,
        GRUPO,
        False,
        input_dtype=torch.int8 if ocho else None,
    )
    return w_ref, q, s


class _Lin:
    """Lo que a8_q4.gemm_int8 lee de la lineal y de su kernel."""

    def __init__(self, n, semilla):
        from vllm.model_executor.layers.quantization.utils.marlin_utils import (
            marlin_act_int8_process_scales,
            marlin_make_workspace_new,
        )
        from vllm.scalar_type import scalar_types

        g = torch.Generator(device=DEV).manual_seed(semilla)
        w = (torch.randn((n, HS), generator=g, device=DEV) * 0.03).bfloat16()
        self.w_ref, q, s = _cuantizar(w)
        s16, gs = marlin_act_int8_process_scales(s)
        self.input_global_scale = gs.reshape(1).float()
        self.q, self.s = q, s16
        vacio = torch.empty(0, dtype=torch.int32, device=DEV)
        self.g_idx_sort_indices = vacio
        cfg = types.SimpleNamespace(
            weight_type=scalar_types.uint4b8, partition_weight_shape=(HS, n)
        )
        self.k = types.SimpleNamespace(
            config=cfg,
            workspace=marlin_make_workspace_new(torch.device(DEV), 2),
            is_k_full=True,
            _get_weight_params=lambda layer: (self.q, self.s, vacio, vacio),
        )

    def __call__(self, x, sg):
        from vllm.idiotsavant import a8_q4

        q, esc = a8_q4.q8_cuda(x, sg, self.input_global_scale)
        return a8_q4.gemm_int8(self.k, self, q, esc)


def _x(filas, semilla):
    g = torch.Generator(device=DEV).manual_seed(semilla)
    return (torch.randn((filas, HS), generator=g, device=DEV) * 2).bfloat16()


@pytest.mark.parametrize("filas", (1, 9, 300))
def test_lineal_densa(filas):
    sg, lin = _signos(), _Lin(6144, 1)
    x = _x(filas, filas)
    out = lin(x, sg).double()
    ref = _q8(_rotar(x, sg)) @ lin.w_ref.double()
    e = float((out - ref).norm() / ref.norm())
    print(f"densa {filas} filas: {e:.2e}")
    assert e < 1e-2


def test_fila_sola_igual_que_en_lote():
    sg, lin = _signos(), _Lin(6144, 2)
    x = _x(9, 3)
    lote = lin(x, sg)
    for i in (0, 8):
        sola = lin(x[i : i + 1].clone(), sg)
        d = float((sola.float() - lote[i : i + 1].float()).abs().max())
        print(f"fila {i}: sola contra lote {d:.2e}")
        assert d <= float(lote[i].float().abs().max()) * 2**-7


def test_juntas_en_int8():
    """El torch.cat de los formatos Marlin int8 (gemm_juntas_q4.juntar) da las
    columnas de cada una, con la escala global unificada (a8_q4.unificar_escalas)."""
    from vllm.idiotsavant import gemm_juntas_q4

    sg = _signos()
    grande, chica = _Lin(6144, 4), _Lin(64, 5)
    r = float(chica.input_global_scale) / float(grande.input_global_scale)
    if r > 1:
        grande, chica = chica, grande
        r = 1 / r
    chica.s = (chica.s.view(torch.int16).float() * r).round().to(torch.int16)
    chica.s = chica.s.view(torch.bfloat16)
    chica.input_global_scale = grande.input_global_scale
    x = _x(9, 6)
    sep = torch.cat([grande(x, sg), chica(x, sg)], dim=1)
    junta = _Lin(6144, 4)
    junta.q = gemm_juntas_q4.pegar_columnas([grande.q, chica.q], True)
    junta.s = torch.cat([grande.s, chica.s], dim=1)
    junta.input_global_scale = grande.input_global_scale
    n = (
        grande.k.config.partition_weight_shape[1]
        + chica.k.config.partition_weight_shape[1]
    )
    junta.k.config.partition_weight_shape = (HS, n)
    out = junta(x, sg)
    ref = _q8(_rotar(x, sg)) @ torch.cat([grande.w_ref, chica.w_ref], 1).double()
    ng = grande.k.config.partition_weight_shape[1]
    for nombre, a, b in (
        ("grande", sep[:, :ng], out[:, :ng]),
        ("chica", sep[:, ng:], out[:, ng:]),
    ):
        r = ref[:, :ng] if nombre == "grande" else ref[:, ng:]
        es = float((a.double() - r).norm() / r.norm())
        ej = float((b.double() - r).norm() / r.norm())
        print(f"juntas int8 {nombre}: separada {es:.2e}, junta {ej:.2e}")
    d = float((out.float() - sep.float()).abs().max())
    print(f"juntas int8: max |junta - separadas| = {d:.2e}")
    assert d <= float(sep.float().abs().max()) * 2**-8


def test_repack_int8_como_el_de_python():
    """La carga usa ops.gptq_marlin_repack(is_a_8bit=True): mismo formato que el
    marlin_quantize de las pruebas de arriba (y que pegar_columnas supone)."""
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.quantization.utils.marlin_utils_test import (
        get_weight_perm,
        marlin_weights,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        gptq_pack,
        gptq_quantize_weights,
    )
    from vllm.scalar_type import scalar_types

    g = torch.Generator(device=DEV).manual_seed(3)
    n = 192
    w = (torch.randn((HS, n), generator=g, device=DEV) * 0.03).bfloat16()
    _, q_w, _, _, _ = gptq_quantize_weights(w, scalar_types.uint4b8, GRUPO, False)
    py = marlin_weights(q_w, HS, n, 4, get_weight_perm(4, True), is_a_8bit=True)
    vacio = torch.empty(0, dtype=torch.int32, device=DEV)
    cc = ops.gptq_marlin_repack(gptq_pack(q_w, 4, HS, n), vacio, HS, n, 4, True)
    assert torch.equal(cc, py)


class _Moe:
    """Los 257 expertos en Marlin MoE W4A8 y los mismos en bf16 (para la referencia)."""

    def __init__(self, semilla, distintos=8):
        from vllm.model_executor.layers.quantization.utils.marlin_utils import (
            marlin_act_int8_process_scales,
            marlin_make_workspace_new,
        )
        from vllm.scalar_type import scalar_types

        g = torch.Generator(device=DEV).manual_seed(semilla)
        a8, bf = [], []
        for _ in range(distintos):
            w13 = (torch.randn((2 * N, HS), generator=g, device=DEV) * 0.05).bfloat16()
            w2 = (torch.randn((HS, N), generator=g, device=DEV) * 0.05).bfloat16()
            a8.append((_cuantizar(w13), _cuantizar(w2)))
            bf.append((_cuantizar(w13, False), _cuantizar(w2, False)))
        cual = torch.randint(0, distintos, (E + 1,), generator=g, device=DEV).tolist()

        def armar(ps, ocho):
            w13 = torch.stack([ps[i][0][1] for i in cual]).contiguous()
            s13 = torch.stack([ps[i][0][2] for i in cual]).contiguous()
            w2 = torch.stack([ps[i][1][1] for i in cual]).contiguous()
            s2 = torch.stack([ps[i][1][2] for i in cual]).contiguous()
            g1 = g2 = None
            if ocho:
                s13, g1 = marlin_act_int8_process_scales(s13)
                s2, g2 = marlin_act_int8_process_scales(s2)
            return (
                dict(
                    w1=w13,
                    w2=w2,
                    bias1=None,
                    bias2=None,
                    w1_scale=s13,
                    w2_scale=s2,
                    quant_type=scalar_types.uint4b8,
                    global_scale1=None,
                    global_scale2=None,
                    g_idx1=None,
                    g_idx2=None,
                    sort_indices1=None,
                    sort_indices2=None,
                    w1_zeros=None,
                    w2_zeros=None,
                    workspace=marlin_make_workspace_new(torch.device(DEV), 4),
                    is_k_full=True,
                ),
                g1,
                g2,
            )

        self.a8, g1, g2 = armar(a8, True)
        self.g1, self.g2 = g1.reshape(1).float(), g2.reshape(1).float()
        self.bf, _, _ = armar(bf, False)
        self.wr = (torch.randn((E + 1, HS), generator=g, device=DEV) * 0.04).bfloat16()

    def nuestro(self, x, sg):
        from vllm.idiotsavant import a8_q4, moe_q4

        moe_q4.trabajo(torch.device(DEV))
        return a8_q4.moe_nucleo(x, self.wr, self.a8, sg, self.g1, self.g2)

    def referencia(self, x, sg):
        """moe_q4 en bf16 con la entrada rotada y H256 sobre SiLU*up."""
        from vllm.idiotsavant import moe_q4
        from vllm.model_executor.layers.fused_moe.activation import MoEActivation

        def act(activation, output, input, **_):
            g, u = input.float().chunk(2, dim=-1)
            output.copy_(_rotar(torch.nn.functional.silu(g) * u, None, N).bfloat16())

        xr = _rotar(x, sg).bfloat16()
        m = dict(
            self.bf,
            activation=MoEActivation.SILU,
            activation_func=act,
            input_global_scale1=None,
            input_global_scale2=None,
            input_dtype=None,
        )
        moe_q4.trabajo(torch.device(DEV))
        return moe_q4.moe_nucleo(xr, self.wr, m, 3), xr


@pytest.mark.parametrize("filas", (1, 9, 40))
def test_moe(filas):
    from vllm.idiotsavant import moe_q4

    sg, moe = _signos(), _Moe(11)
    x = _x(filas, 100 + filas)
    out = moe.nuestro(x, sg).double()
    ref, xr = moe.referencia(x, sg)
    ref = ref.double()
    from vllm.idiotsavant import a8_q4

    yb, _, _ = a8_q4.q8r_cuda(x, sg, moe.g1)
    ia = moe_q4.router_fork(yb, moe.wr, 16)[0][:, :8].sort(-1).values
    ib = moe_q4.router_fork(xr, moe.wr, 16)[0][:, :8].sort(-1).values
    iguales = (ia == ib).all(-1)
    print(f"MoE A8 {filas} filas: {int((~iguales).sum())} eligen otros 8")
    assert int(iguales.sum()) >= max(1, filas - 2)
    e = float((out[iguales] - ref[iguales]).norm() / ref[iguales].norm())
    print(f"MoE A8 {filas} filas: {e:.2e}")
    assert e < 3e-2


def test_moe_en_grafo():
    sg, moe = _signos(), _Moe(12)
    x = _x(1, 7)
    moe.nuestro(x, sg)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y = moe.nuestro(x, sg)
    salidas = []
    for _ in range(5):
        g.replay()
        torch.cuda.synchronize()
        salidas.append(y.clone())
    assert all(torch.equal(salidas[0], s) for s in salidas[1:])


# --------------------------------------------------------------------- tiempos

COPIAS = 16  # pesos distintos por llamada: que no queden en la L2 (como en el decode)
FORMAS_DENSAS = {"gdn juntas": 6272, "qsa juntas": 5248, "o_proj/out_proj": HS}


def _us(llamadas, veces=20) -> float:
    """us por llamada: un grafo CUDA con las llamadas en fila, repetido."""
    for f in llamadas:
        f()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for f in llamadas:
            f()
    g.replay()
    torch.cuda.synchronize()
    a = torch.cuda.Event(enable_timing=True)
    b = torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(veces):
        g.replay()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) * 1e3 / (veces * len(llamadas))


def _fila(kernel, config, us, ref, us_ref):
    print(f"A8 tiempo T=1: {kernel} | {config} | us {us:.2f} | {ref} us {us_ref:.2f}")


def test_tiempos_una_fila():
    """Los kernels del A8 con una fila (el decode), cada uno contra lo que reemplaza.
    Lineas ``A8 tiempo T=1: kernel | config | us X | referencia us Y`` (las lee
    tiempos_q4.py)."""
    from vllm import _custom_ops as ops
    from vllm.idiotsavant import a8_q4, moe_q4
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.quantization.utils.int8_utils import (
        per_token_quant_int8,
    )
    from vllm.model_executor.layers.quantization.utils.marlin_utils import (
        marlin_make_workspace_new,
    )
    from vllm.scalar_type import scalar_types

    g = torch.Generator(device=DEV).manual_seed(5)
    sg = _signos()
    gs = torch.tensor([0.0123], dtype=torch.float32, device=DEV)
    xs = [_x(1, 200 + i) for i in range(COPIAS)]
    gu = [(torch.randn((9, 2 * N), generator=g, device=DEV)).bfloat16() for _ in xs]

    def silu(v):
        out = v.new_empty((v.shape[0], N))
        torch.ops._C.silu_and_mul(out, v)
        return out

    us = _us([lambda x=x: a8_q4.q8_cuda(x, sg, gs) for x in xs])
    ref = _us([lambda x=x: per_token_quant_int8(x) for x in xs])
    _fila("sk42bf", "1 fila", us, "per_token_quant_int8 sin rotar", ref)
    us_r = _us([lambda x=x: a8_q4.q8r_cuda(x, sg, gs) for x in xs])
    _fila("sk42bfr", "1 fila (+ bf16 rotada)", us_r, "sk42bf", us)
    us = _us([lambda v=v: a8_q4.silu_q8_cuda(v, gs) for v in gu])
    ref = _us([lambda v=v: per_token_quant_int8(silu(v)) for v in gu])
    _fila("sk23bf", "9 filas x 512", us, "silu_and_mul + per_token_quant_int8", ref)

    vacio = torch.empty(0, dtype=torch.int32, device=DEV)
    ws = marlin_make_workspace_new(torch.device(DEV), 4)
    for nombre, n in FORMAS_DENSAS.items():
        llamadas = {True: [], False: []}
        for ocho in (True, False):
            for x in xs:
                wq = torch.randint(
                    -(2**31),
                    2**31 - 1,
                    (HS // 16, 2 * n),
                    dtype=torch.int32,
                    generator=g,
                    device=DEV,
                )
                if ocho:
                    s = torch.randint(
                        1,
                        4097,
                        (HS // GRUPO, n),
                        dtype=torch.int16,
                        generator=g,
                        device=DEV,
                    ).view(torch.bfloat16)
                    a, esc = a8_q4.q8_cuda(x, sg, gs)
                else:
                    s = torch.rand((HS // GRUPO, n), generator=g, device=DEV) * 0.01
                    s = (s + 1e-3).bfloat16()
                    a, esc = x, None
                llamadas[ocho].append(
                    lambda a=a, wq=wq, s=s, esc=esc, n=n: ops.marlin_gemm(
                        a,
                        None,
                        wq,
                        None,
                        s,
                        esc,
                        None,
                        vacio,
                        vacio,
                        vacio,
                        ws,
                        scalar_types.uint4b8,
                        size_m=1,
                        size_n=n,
                        size_k=HS,
                        is_k_full=True,
                        use_atomic_add=False,
                        use_fp32_reduce=True,
                        is_zp_float=False,
                    )
                )
        _fila(
            "marlin w4a8",
            f"{nombre} {HS}x{n}",
            _us(llamadas[True]),
            "marlin w4a16",
            _us(llamadas[False]),
        )

    moe = _Moe(13)
    moe_q4.trabajo(torch.device(DEV))
    bf = dict(
        moe.bf,
        activation=MoEActivation.SILU,
        activation_func=None,
        input_global_scale1=None,
        input_global_scale2=None,
        input_dtype=None,
    )
    us = _us([lambda x=x: moe.nuestro(x, sg) for x in xs])
    ref = _us([lambda x=x: moe_q4.moe_nucleo(x, moe.wr, bf, 3) for x in xs])
    _fila("moe a8", "capa entera (sin all-reduce)", us, "moe_q4 bf16", ref)
