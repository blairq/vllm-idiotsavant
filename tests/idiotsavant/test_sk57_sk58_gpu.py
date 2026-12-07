# SPDX-License-Identifier: Apache-2.0
"""sk57_qsa_causal y sk58_qsa_prefill en la placa (la parte CPU: test_sk57_sk58.py).

Que garantiza: la seleccion real del indexador (qsa_select_paged_tokens) es 0..pos
hasta 2050; sk57 + sk58 dan los bits de sk46 (P = 1) y de la emulacion en un trozo mixto
(filas <= 2050 y > 2050), con uno y dos pedidos, T no multiplo de 4 y filas centinela;
sk58 solo toca sus filas; sk58 con causal_max = -1 da los bits de sk45_emu en los casos
de test_sk45; dos trozos de 2048 tokens (0..2047 y 2048..4095) iguales a sk46.

    PATH=/usr/local/cuda/bin:$PATH .venv/bin/python -m pytest -q \\
        --confcutdir=tests/idiotsavant -p no:cacheprovider \\
        tests/idiotsavant/test_sk57_sk58_gpu.py
"""

import importlib.util
import pathlib

import numpy as np
import pytest
import torch

RAIZ = pathlib.Path(__file__).resolve().parents[2]
CENTINELA = 0x5A5A

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita GPU")


def _cargar(nombre, ruta):
    spec = importlib.util.spec_from_file_location(nombre, ruta)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


Q4 = RAIZ / "tools/idiotsavant/qwen4_looped"
R = _cargar("sk45_emu", Q4 / "sk45_emu.py")
C = _cargar("sk57_emu", Q4 / "sk57_emu.py")
T45 = _cargar("test_sk45_casos", RAIZ / "tests/idiotsavant/test_sk45.py")
T46 = _cargar("test_sk46_casos", RAIZ / "tests/idiotsavant/test_sk46.py")
TC = _cargar("test_sk57_sk58_casos", RAIZ / "tests/idiotsavant/test_sk57_sk58.py")
caso_prefill = TC.caso_prefill

@pytest.fixture(scope="module")
def kernels():
    from vllm.idiotsavant.kernels.ptx_lab import Kernel

    return {"57": Kernel("sk57_qsa_causal.cu", "sk57_qsa_causal", warps=16),
            "58": Kernel("sk58_qsa_prefill.cu", "sk58_qsa_prefill", warps=4),
            "46": Kernel("sk46_qsa_partes.cu", "sk46_qsa_partes", defs=[], warps=4)}


def _gpu(*arrays):
    return [torch.from_numpy(np.ascontiguousarray(a)).cuda() for a in arrays]


def _lanzar_prefill(kernels, args, pos, causal_max=C.CAUSAL_MAX, con57=True):
    """sk57 (si ``con57``) y sk58 sobre la misma salida; filas centinela a los lados."""
    from vllm.idiotsavant import qsa_kv_int8_q4 as q4

    q8, mqb, pool, idx, t2r, bt, bs, blk = args
    t = q8.shape[0]
    g = _gpu(q8, mqb, pool, idx, t2r, bt, pos)
    out = torch.full((t + 2, 8, 256), CENTINELA, dtype=torch.int16).cuda()
    comunes = [bs, R.magia_bs(bs), blk, bt.shape[1], bt.shape[0], pool.size // blk]
    if con57:
        kernels["57"].lanzar((-(-t // q4.NTB_CAUSAL), 1),
                             [g[0], g[1], g[2], g[6], g[4], g[5], out[1:], t, *comunes],
                             shared=q4.SHARED_CAUSAL, sync=True)
    kernels["58"].lanzar((t, 1), [*g[:6], g[6], out[1:], *comunes, causal_max],
                         shared=q4.SHARED_PREFILL, sync=True)
    bits = out.cpu().numpy().view(np.uint16)
    assert (bits[0] == CENTINELA).all() and (bits[-1] == CENTINELA).all()
    return bits[1:-1]


def _distintos(a, b):
    d = np.argwhere(a != b)
    return f"{len(d)} distintos" + (f", el primero {d[0]}" if len(d) else "")


@gpu
def test_seleccion_real_del_indexador_es_causal_hasta_2050():
    from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_select_paged_tokens

    seq, pagina = 2600, 16
    pos = torch.tensor([0, 1, 3, 4, 5, 1000, 2047, 2049, 2050, 2051, 2400],
                       dtype=torch.int64)
    paginas = -(-(seq // 4) // pagina) + 1
    q = torch.randn(len(pos), 4, 128, dtype=torch.bfloat16).cuda()
    k = torch.randn(paginas, pagina, 1, 128, dtype=torch.bfloat16).cuda()
    tabla = torch.randperm(paginas, dtype=torch.int32)[None].cuda()
    sel = qsa_select_paged_tokens(
        q, k, tabla, torch.zeros(len(pos), dtype=torch.int32).cuda(), pos.cuda(),
        torch.tensor([seq], dtype=torch.int32).cuda(), 2048, 4).cpu().numpy()
    for fila, p in zip(sel, pos.tolist()):
        if p <= C.CAUSAL_MAX:
            assert np.array_equal(np.sort(fila[fila >= 0]), np.arange(p + 1)), p
        else:
            assert (fila >= 0).sum() < p + 1, p


@gpu
@pytest.mark.parametrize("dos", [False, True])
def test_trozo_mixto_igual_a_sk46_y_a_la_emulacion(kernels, dos):
    posiciones = [0, 1, 2, 3, 4, 5, 6, 63, 64, 65, 511, 1500, 2047, 2048, 2049, 2050,
                  2051, 2052, 2300, 2599, -1]   # 21 filas (no multiplo de 4); relleno
    args, pos = caso_prefill(7 + dos, posiciones, 2600, dos_pedidos=dos)
    esperado = C.prefill_emu(*args[:4], args[4], args[5], pos, args[6], args[7])
    assert np.array_equal(esperado, R.sk45_emu(*args))
    bits46, _ = T46._lanzar46(kernels["46"], args, 33)          # P = 1
    assert np.array_equal(bits46, esperado), _distintos(bits46, esperado)
    bits = _lanzar_prefill(kernels, args, pos)
    assert np.array_equal(bits, esperado), _distintos(bits, esperado)


@gpu
def test_cada_kernel_toca_solo_sus_filas(kernels):
    args, pos = caso_prefill(9, [10, 2060, 30, 2100, 2050, 2051, -1], 2600)
    solo58 = _lanzar_prefill(kernels, args, pos, con57=False)
    causal = pos <= C.CAUSAL_MAX
    assert (solo58[causal] == CENTINELA).all()          # ni las de relleno
    assert np.array_equal(solo58[~causal], R.sk45_emu(*args)[~causal])


@gpu
@pytest.mark.parametrize("nombre", T45.CASOS)
def test_sk58_con_listas_cualquiera(kernels, nombre):
    """causal_max = -1: sk58 hace todas las filas, como sk46 (casos de sk45)."""
    args = T45._caso(nombre)
    pos = np.full(args[0].shape[0], 1 << 20, np.int64)
    esperado = R.sk45_emu(*args)
    bits = _lanzar_prefill(kernels, args, pos, causal_max=-1, con57=False)
    assert np.array_equal(bits, esperado), _distintos(bits, esperado)


@gpu
def test_2048_tokens_igual_a_sk46(kernels):
    """Un trozo de prefill entero desde 0 (pos 0..2047) y otro de 2048..4095."""
    for semilla, desde in ((11, 0), (12, 2048)):
        posiciones = np.arange(desde, desde + 2048)
        args, pos = caso_prefill(semilla, posiciones, desde + 2048)
        bits46, _ = T46._lanzar46(kernels["46"], args, 33)
        bits = _lanzar_prefill(kernels, args, pos)
        assert np.array_equal(bits, bits46), _distintos(bits, bits46)
