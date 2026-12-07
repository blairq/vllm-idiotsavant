# SPDX-License-Identifier: Apache-2.0
"""VLLM_Q4_SUMA_SLOTS: SK-24bfs da los mismos bits que moe_sum + SK-24bf (lo de hoy).

Dos procesos, uno por placa, sin cargar el modelo. Partes [T, 9, 2048] bf16 con
exponentes muy distintos, ceros, -0 y cancelaciones, T = 1, 2, 4, 8 y 63:

  * SK-24bfs (``suma_slots_q4.suma_cuda``) da en las dos placas los mismos bits que
    ``ops.moe_sum`` seguido de ``ar_q4.all_reduce_exacto`` y que la emulacion
    (sk24bfs_emu.py);
  * lo mismo grabado en un grafo CUDA y repetido (los dos caminos en el mismo grafo);
  * tiempos en grafo, us por capa (20 repeticiones de 16 capas): hoy (moe_sum + SK-24bf)
    contra SK-24bfs. Imprime ``slots T=t: hoy X us | sk24bfs Y us``.

    PATH=/usr/local/cuda/bin:$PATH .venv/bin/python -m pytest -q -s \\
        --confcutdir=tests/idiotsavant -p no:cacheprovider \\
        tests/idiotsavant/test_suma_slots_q4.py
"""

import os
import pathlib
import socket
import sys

import numpy as np
import pytest
import torch
import torch.multiprocessing as mp

sys.path.insert(
    0,
    str(pathlib.Path(__file__).resolve().parents[2] / "tools/idiotsavant/qwen4_looped"),
)

import sk24bfs_emu as emu  # noqa: E402

pytestmark = pytest.mark.skipif(
    torch.cuda.device_count() < 2, reason="hace falta 2 GPU"
)

FILAS = [1, 2, 4, 8, 63]
VUELTAS = 3
CAPAS = 16
TOPE_S = 120  # tope de toda la espera: la prueba no retiene el candado
HS, SLOTS = 2048, 9


def _parte(rank: int, T: int, i: int) -> np.ndarray:
    r = np.random.default_rng(9000 + 100 * i + rank)
    x = r.standard_normal((T, SLOTS, HS)) * np.exp(r.uniform(-10, 3, (T, SLOTS, HS)))
    b = emu.f32_a_bf16(x.astype(np.float32))
    b[:, 1, :64] = b[:, 0, :64] ^ 0x8000
    b[:, :, 64:72] = 0x8000
    b[:, 3, 72:80] = 0
    return b


def _gpu(b):
    return torch.from_numpy(b.view(np.int16)).cuda().view(torch.bfloat16)


def _bits(t):
    return t.cpu().view(torch.int16).numpy().view(np.uint16)


def _trabajador(rank: int, puerto: int, cola, fin) -> None:
    import torch.distributed as dist

    from vllm import _custom_ops as ops
    from vllm.idiotsavant import ar_q4, suma_slots_q4

    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method=f"tcp://127.0.0.1:{puerto}",
        rank=rank,
        world_size=2,
        device_id=torch.device("cuda", rank),
    )
    gloo = dist.new_group(backend="gloo")
    ar_q4.inicializar(rank, 2, gloo, ar_q4._bytes_ranura(2048, HS))

    def hoy(c3):
        y = torch.empty((c3.shape[0], HS), dtype=torch.bfloat16, device="cuda")
        ops.moe_sum(c3, y)
        return ar_q4.all_reduce_exacto(y)

    res = []
    for i, T in enumerate(FILAS):
        c3 = _gpu(_parte(rank, T, i))
        res.append((_bits(suma_slots_q4.suma_cuda(c3)), _bits(hoy(c3))))
    xs = [_gpu(_parte(rank, T, 10 + i)) for i, T in enumerate(FILAS)]
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    salidas = []
    with torch.cuda.graph(g):
        for c3 in xs:
            salidas.append((suma_slots_q4.suma_cuda(c3), hoy(c3)))
    grafo = []
    for _ in range(VUELTAS):
        g.replay()
        torch.cuda.synchronize()
        grafo.append([(_bits(a), _bits(b)) for a, b in salidas])
    tiempos = []
    for T in (1, 2, 4, 8):
        capas = [_gpu(_parte(rank, T, 50 + k)) for k in range(CAPAS)]
        fila = []
        for f in (hoy, suma_slots_q4.suma_cuda):
            for c3 in capas:
                f(c3)
            torch.cuda.synchronize()
            gg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gg):
                for c3 in capas:
                    f(c3)
            gg.replay()
            torch.cuda.synchronize()
            a = torch.cuda.Event(enable_timing=True)
            b = torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(20):
                gg.replay()
            b.record()
            torch.cuda.synchronize()
            fila.append(a.elapsed_time(b) * 1e3 / (20 * CAPAS))
        tiempos.append((T, *fila))
    cola.put((rank, res, grafo, tiempos))
    # Sin barrier ni destroy_process_group (ver test_ar_att_q4.py): el padre termina.
    fin.get()


@pytest.fixture(scope="module")
def salidas():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        puerto = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    cola = ctx.Queue()
    fin = ctx.Queue()
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    procs = [
        ctx.Process(target=_trabajador, args=(r, puerto, cola, fin), daemon=True)
        for r in range(2)
    ]
    for p in procs:
        p.start()
    got = {}
    import time

    hasta = time.monotonic() + TOPE_S
    try:
        for _ in range(2):
            r, res, grafo, tiempos = cola.get(
                timeout=max(1.0, hasta - time.monotonic())
            )
            got[r] = (res, grafo, tiempos)
    finally:
        for p in procs:
            p.terminate()
        for p in procs:
            p.join(30)
            if p.is_alive():
                p.kill()
    return got


@pytest.mark.parametrize("i", range(len(FILAS)))
def test_igual_a_hoy(salidas, i):
    T = FILAS[i]
    ref = emu.sk24bfs(_parte(0, T, i), _parte(1, T, i))
    for r in (0, 1):
        nuevo, hoy = salidas[r][0][i]
        print(f"slots T={T} rango {r}: {int((nuevo != hoy).sum())} distintos de hoy")
        assert np.array_equal(nuevo, hoy)
        assert np.array_equal(nuevo, ref)


def test_en_grafo(salidas):
    for r in (0, 1):
        for v in salidas[r][1]:
            for i, T in enumerate(FILAS):
                nuevo, hoy = v[i]
                assert np.array_equal(nuevo, hoy), (r, T)
                assert np.array_equal(
                    nuevo, emu.sk24bfs(_parte(0, T, 10 + i), _parte(1, T, 10 + i))
                )


def test_tiempos(salidas):
    print()
    for r in (0, 1):
        for T, hoy, nuevo in salidas[r][2]:
            print(f"slots T={T}: hoy {hoy:.2f} us | sk24bfs {nuevo:.2f} us (rango {r})")
