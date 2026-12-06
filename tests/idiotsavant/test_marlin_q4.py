# SPDX-License-Identifier: Apache-2.0
"""Marlin int4 del Qwen4 en el decode (M = 1): configuracion, shared y tamanos.

Que mide
--------
* ``test_igual_al_de_vllm``: la copia propia (vllm/idiotsavant/kernels/marlin_q4,
  op ``idiotsavant_marlin_q4.marlin_gemm_q4``) con los cuatro enteros en -1 da BIT A
  BIT lo mismo que ``ops.marlin_gemm`` (el _C de vLLM) en las formas del Qwen4. Es la
  condicion para que los tiempos de la copia digan algo del kernel servido.
* ``test_barrido_denso`` (-s): por forma, el tiempo (grafo CUDA, 1 fila, pesos
  rotando entre ``CAPAS`` copias para no leer de la L2) de vLLM tal cual, de vLLM
  con N rellenado, y de la copia con thread_k/thread_n, bloques y etapas a mano; y
  cuantos elementos de la salida cambian contra vLLM.
* ``test_barrido_moe`` (-s): el Marlin MoE de vLLM con thread_k/thread_n/
  blocks_per_sm a mano (la op ya los recibe), gate_up y down, 8 y 9 slots.

Los pesos son int32 al azar ya en formato Marlin (cualquier patron de bits es un
int4 valido) y escalas bf16 chicas: alcanza para tiempos y para comparar kernels
entre si. Antes de medir se exige que ``nvidia-smi`` no muestre otro proceso.

    PATH=/usr/local/cuda/bin:$PATH .venv/bin/python -m pytest -q -s --noconftest \
        -p no:cacheprovider tests/idiotsavant/test_marlin_q4.py

Medido 2026-12-06 (RTX 3090, cuda:0, dos corridas; us por llamada):

    forma             vLLM          mejor de la copia (tk, tn, bloques, etapas)
    gdn_in 6272     12,47-12,48   11,78-11,80 (128, 64, 164, 3); 11,92 (128,128,82,3)
    qsa_qkv 5248    10,45-10,47    9,43- 9,56 (128, 64,  82, 4)  <- 82 mosaicos de
                                   64 columnas = 82 bloques: sin reduccion entre bloques
    gdn_out 2048     6,92- 7,00    6,90 (128, 64, 82, 3/4) = la de vLLM
    qsa_o 2048       6,76- 6,80    ninguna mejor
    moe down 9 slots 7,55          7,12 (thread_k 64, thread_n 128, 2 por SM), exacto
    moe gate_up 9    10,45         ninguna mejor

Rellenar N con vLLM no gana mas de 0,45 us (6272 -> 6336: 12,03). Con thread_k 64 y
3 etapas la copia da MAL (error 0,5 contra fp64): esa combinacion no la usa vLLM y no
sirve. La copia con los parametros por defecto tarda ~0,9 us mas que vLLM en 5248
(11,3-11,4): el codigo compilado no es el mismo (96 registros contra 128).
"""

import os
import subprocess

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita GPU")

DEV = "cuda:0"
K = 2048
GRUPO = 128
CAPAS = 8
SO = os.path.join(
    os.path.dirname(__file__),
    "..",
    "..",
    "vllm",
    "idiotsavant",
    "kernels",
    "marlin_q4",
    "build",
    "idiotsavant_marlin_q4.so",
)
# nombre: (N, K) por rango con TP=2
DENSAS = {
    "gdn_in_juntas": (6272, 2048),
    "qsa_qkv_juntas": (5248, 2048),
    "gdn_out": (2048, 2048),
    "qsa_o": (2048, 2048),
}
RELLENOS = {
    "gdn_in_juntas": [6208, 6272, 6336, 6400, 6464, 6528],
    "qsa_qkv_juntas": [5248, 5312, 5376],
    "gdn_out": [2048, 2112, 2176, 2304, 2624],
}
CONFIGS = [(128, 128), (64, 128), (128, 64)]
BLOQUES = [41, 62, 82, 123, 164, 246]
ETAPAS = [3, 4, 6, 8]


@pytest.fixture(scope="module")
def q4():
    if not os.path.exists(SO):
        pytest.skip(f"falta {SO}: correr vllm/idiotsavant/kernels/marlin_q4/build.py")
    torch.ops.load_library(SO)
    return torch.ops.idiotsavant_marlin_q4.marlin_gemm_q4


@pytest.fixture(scope="module")
def placa_libre():
    out = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    propios = str(os.getpid())
    otros = [ln for ln in out.splitlines() if ln and not ln.startswith(propios)]
    if otros:
        pytest.skip(f"placa ocupada, no se mide: {otros}")


def _pesos(n, k, g):
    wq = torch.randint(
        -(2**31), 2**31 - 1, (k // 16, n * 2), dtype=torch.int32, generator=g,
        device=DEV,
    )
    s = (torch.rand((k // GRUPO, n), generator=g, device=DEV) * 0.014 + 0.002)
    return wq, s.bfloat16()


def _real(n, k, g):
    """Pesos con referencia: int4 GPTQ al azar, reempaquetados a Marlin por vLLM.
    Devuelve (peso Marlin, escalas Marlin, W en fp64 [k, n])."""
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.quantization.utils.marlin_utils import (
        marlin_permute_scales,
    )

    q = torch.randint(0, 16, (k, n), generator=g, device=DEV, dtype=torch.int32)
    s = (torch.rand((k // GRUPO, n), generator=g, device=DEV) * 0.014 + 0.002)
    s = s.bfloat16()
    gptq = torch.zeros((k // 8, n), dtype=torch.int32, device=DEV)
    for i in range(8):
        gptq |= q[i::8] << (4 * i)
    wq = ops.gptq_marlin_repack(gptq, _vacio(), k, n, 4)
    sm = marlin_permute_scales(s, k, n, GRUPO)
    w = (q.double() - 8) * s.double().repeat_interleave(GRUPO, 0)
    return wq, sm, w


def _err(y, ref64):
    """max |y - ref| / max |ref|, contra la referencia fp64."""
    return float((y.double() - ref64).abs().max() / ref64.abs().max())


def _vacio():
    return torch.empty(0, dtype=torch.int32, device=DEV)


def _ws(n=1024):
    return torch.zeros(n, dtype=torch.int32, device=DEV)


def _vllm(x, wq, s, n, k, ws, fp32=True):
    from vllm import _custom_ops as ops
    from vllm.scalar_type import scalar_types

    return ops.marlin_gemm(
        x, None, wq, None, s, None, None, _vacio(), _vacio(), _vacio(), ws,
        scalar_types.uint4b8, x.shape[0], n, k, True, False, fp32, False,
    )


def _propio(q4, x, wq, s, n, k, ws, tk=-1, tn=-1, bloques=-1, etapas=-1):
    from vllm.scalar_type import scalar_types

    return q4(
        x, None, wq, None, s, None, None, _vacio(), _vacio(), _vacio(), ws,
        scalar_types.uint4b8.id, x.shape[0], n, k, True, False, True, False,
        tk, tn, bloques, etapas,
    )


def _us(fs, reps=CAPAS * 4):
    """us por llamada: reps llamadas en un grafo CUDA, la i usa la copia i % CAPAS."""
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
    mejor = float("inf")
    for _ in range(3):
        a.record()
        for _ in range(10):
            grafo.replay()
        b.record()
        torch.cuda.synchronize()
        mejor = min(mejor, a.elapsed_time(b) * 1e3 / (10 * reps))
    return mejor


def _bytes(n, k):
    return n * k // 2 + (k // GRUPO) * n * 2


@pytest.mark.parametrize("nombre", sorted(DENSAS))
@pytest.mark.parametrize("filas", [1, 2])
def test_igual_al_de_vllm(q4, nombre, filas):
    torch.cuda.set_device(0)
    n, k = DENSAS[nombre]
    g = torch.Generator(device=DEV).manual_seed(7)
    wq, s = _pesos(n, k, g)
    x = torch.randn((filas, k), generator=g, device=DEV).bfloat16()
    ref = _vllm(x, wq, s, n, k, _ws())
    y = _propio(q4, x, wq, s, n, k, _ws())
    assert torch.isfinite(ref).all()
    assert torch.equal(y, ref)


@pytest.mark.parametrize("nombre", sorted(DENSAS))
def test_barrido_denso(q4, placa_libre, nombre):
    torch.cuda.set_device(0)
    n, k = DENSAS[nombre]
    g = torch.Generator(device=DEV).manual_seed(5)
    x = torch.randn((1, k), generator=g, device=DEV).bfloat16()
    ws = _ws()
    wq0, s0, w64 = _real(n, k, g)
    copias = [(wq0, s0)] + [_pesos(n, k, g) for _ in range(CAPAS - 1)]
    mb = _bytes(n, k) / 1e6
    ref = _vllm(x, *copias[0], n, k, ws)
    ref64 = x.double() @ w64
    e0 = _err(ref, ref64)
    t0 = _us([lambda c=c: _vllm(x, *c, n, k, ws) for c in copias])
    filas = [f"\n[{nombre}] N={n} K={k} {mb:.2f} MB: vLLM {t0:.2f} us "
             f"({mb * 1e3 / t0:.0f} GB/s), error vs fp64 {e0:.2e}"]
    t = _us([lambda c=c: _vllm(x, *c, n, k, ws, fp32=False) for c in copias])
    yb = _vllm(x, *copias[0], n, k, ws, fp32=False)
    d = int((yb != ref).sum())
    filas.append(f"  vLLM reduccion bf16: {t:.2f} us, {d} distintos, "
                 f"error vs fp64 {_err(yb, ref64):.2e}")
    for nn in RELLENOS.get(nombre, []):
        if nn == n:
            continue
        cp = [_pesos(nn, k, g) for _ in range(CAPAS)]
        t = _us([lambda c=c: _vllm(x, *c, nn, k, ws) for c in cp])
        filas.append(f"  vLLM con N={nn}: {t:.2f} us")
        del cp
    mejores = []
    y = _propio(q4, x, *copias[0], n, k, ws)
    t = _us([lambda c=c: _propio(q4, x, *c, n, k, ws) for c in copias])
    mejores.append((round(t, 2), -1, -1, -1, -1, int((y != ref).sum()), "0",
                    f"{_err(y, ref64):.2e}"))
    for tk, tn in CONFIGS:
        if n % tn or k % tk:
            continue
        for bl in BLOQUES:
            for et in ETAPAS:
                def f(c, tk=tk, tn=tn, bl=bl, et=et):
                    return _propio(q4, x, *c, n, k, ws, tk, tn, bl, et)

                try:
                    y = f(copias[0])
                except RuntimeError as e:
                    filas.append(f"  ({tk},{tn}) b={bl} e={et}: {str(e)[:90]}")
                    continue
                d = int((y != ref).sum())
                dr = float((y.float() - ref.float()).abs().max()
                           / ref.float().abs().max())
                t = _us([lambda c=c: f(c) for c in copias])
                mejores.append((round(t, 2), tk, tn, bl, et, d, f"{dr:.1e}",
                                f"{_err(y, ref64):.2e}"))
    mejores.sort()
    filas.append("  copia, los 12 mejores (us, thread_k, thread_n, bloques, etapas, "
                 "distintos de vLLM, dif max/max vs vLLM, error vs fp64):")
    filas += [f"    {m}" for m in mejores[:12]]
    filas.append(f"    peor: {mejores[-1]}")
    rotos = [m[1:5] for m in mejores if float(m[7]) > 10 * e0]
    filas.append(f"    MAL (error vs fp64 > 10x el de vLLM): {rotos}")
    pred = [m for m in mejores if m[1:5] == (-1, -1, -1, -1)]
    filas.append(f"    copia por defecto: {pred}")
    print("\n".join(filas))


def _moe(n, k, e, g):
    wq = torch.randint(
        -(2**31), 2**31 - 1, (e, k // 16, n * 2), dtype=torch.int32, generator=g,
        device=DEV,
    )
    s = (torch.rand((e, k // GRUPO, n), generator=g, device=DEV) * 0.014 + 0.002)
    return wq, s.bfloat16()


@pytest.mark.parametrize("slots", [8, 9])
def test_barrido_moe(placa_libre, slots):
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size,
    )
    from vllm.scalar_type import scalar_types

    torch.cuda.set_device(0)
    E, BLOQUE = 257, 8
    g = torch.Generator(device=DEV).manual_seed(9)
    ws = torch.zeros(82 * 4, dtype=torch.int32, device=DEV)
    rutas, ids0 = [], None
    for _ in range(CAPAS):
        ids = torch.randperm(E, generator=g, device=DEV)[:slots].view(1, slots)
        ids0 = ids if ids0 is None else ids0
        pesos = torch.rand((1, slots), generator=g, device=DEV)
        st, ei, npp = moe_align_block_size(ids.int(), BLOQUE, E)
        rutas.append((st, ei, npp, pesos))
    # gate_up: x [1, 2048] -> [slots, 512]; down: [slots, 256] -> [slots, 2048]
    formas = {"gate_up": (512, 2048, 1, slots, False),
              "down": (2048, 256, slots, 1, True)}
    filas = []
    for nombre, (n, k, m, topk, mul) in formas.items():
        w, s = _moe(n, k, E, g)
        x = torch.randn((m, k), generator=g, device=DEV).bfloat16()
        # los expertos de la ruta 0 con pesos de verdad y su referencia fp64
        ref64 = torch.empty((slots, n), dtype=torch.float64, device=DEV)
        for j, e in enumerate(ids0[0].tolist()):
            w[e], s[e], w64 = _real(n, k, g)
            xj = x[0] if m == 1 else x[j]
            ref64[j] = xj.double() @ w64
            if mul:
                ref64[j] *= rutas[0][3][0, j].double()

        def f(r, tk=-1, tn=-1, bps=-1, n=n, k=k, m=m, topk=topk, mul=mul, w=w,
              s=s, x=x):
            st, ei, npp, pesos = r
            return ops.moe_wna16_marlin_gemm(
                x, None, w, None, s, None, None, None, None, None, ws, st, ei,
                npp, pesos, BLOQUE, topk, mul, scalar_types.uint4b8, m, n, k,
                True, False, True, False, tk, tn, bps,
            )

        ref = f(rutas[0])
        t0 = _us([lambda r=r: f(r) for r in rutas])
        mb = slots * _bytes(n, k) / 1e6
        filas.append(f"\n[moe {nombre}, {slots} slots] N={n} K={k} {mb:.2f} MB: "
                     f"vLLM {t0:.2f} us ({mb * 1e3 / t0:.0f} GB/s), error vs fp64 "
                     f"{_err(ref, ref64):.2e}")
        res = []
        for tk, tn in CONFIGS:
            if n % tn or k % tk:
                continue
            for bps in (1, 2, 3, 4):
                try:
                    y = f(rutas[0], tk, tn, bps)
                except RuntimeError as e:
                    filas.append(f"  ({tk},{tn}) bps={bps}: {str(e)[:90]}")
                    continue
                d = int((y != ref).sum())
                dr = float((y.float() - ref.float()).abs().max()
                           / ref.float().abs().max())
                t = _us([lambda r=r, tk=tk, tn=tn, bps=bps: f(r, tk, tn, bps)
                         for r in rutas])
                res.append((round(t, 2), tk, tn, bps, d, f"{dr:.1e}",
                            f"{_err(y, ref64):.2e}"))
        res.sort()
        filas.append("  (us, thread_k, thread_n, bloques/SM, distintos, dif max/max "
                     "vs vLLM, error vs fp64)")
        filas += [f"  {r}" for r in res]
        del w, s
    print("\n".join(filas))
