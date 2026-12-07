# SPDX-License-Identifier: Apache-2.0
"""VLLM_Q4_AR_ATT: la suma exacta P2P de ar_q4 (SK-24bf) da los mismos bits que NCCL.

Dos procesos, uno por placa, sin cargar el modelo. Con las formas del decode (1, 2, 7
y 63 filas de 2048, y una de 192 de ancho) y partes con valores de exponentes muy
distintos (atipicos x 40, ceros, negativos que cancelan):

  * SK-24bf (``ar_q4.all_reduce_exacto``) en las dos placas da los mismos bits que
    ``dist.all_reduce`` de NCCL en bf16 (lo que corre hoy en el grafo del decode) y
    que la suma bf16 de torch;
  * lo mismo con las dos sumas grabadas en un grafo CUDA y repetidas (SK-24bf y NCCL
    en el mismo grafo, una despues de la otra, como en el modelo con la llave: la
    atencion por P2P y lo que quede por NCCL).

Los tiempos (SK-24bf exacta contra NCCL, en grafo) ya los da la fuente ``ar`` de
tiempos_q4.py (benchmarks/kernels/benchmark_ar_q4.py). Necesita 2 GPU con P2P.

    PATH=/usr/local/cuda/bin:$PATH .venv/bin/python -m pytest -q \\
        --confcutdir=tests/idiotsavant -p no:cacheprovider \\
        tests/idiotsavant/test_ar_att_q4.py
"""

import os
import socket

import pytest
import torch
import torch.multiprocessing as mp

pytestmark = pytest.mark.skipif(
    torch.cuda.device_count() < 2, reason="hace falta 2 GPU"
)

FORMAS = [(1, 2048), (2, 2048), (7, 2048), (63, 2048), (5, 192)]
VUELTAS = 3
TOPE_S = 90  # tope de toda la espera: la prueba tarda segundos y no retiene el candado


def _parte(rank: int, filas: int, ancho: int, i: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(7000 + 100 * i + rank)
    x = torch.randn(filas, ancho, generator=g) * torch.exp(
        torch.empty(filas, ancho).uniform_(-12, 4, generator=g))
    x[torch.rand(filas, ancho, generator=g) < 0.01] *= 40.0
    x[torch.rand(filas, ancho, generator=g) < 0.01] = 0.0
    if rank == 1:
        # cancelaciones: el rango 1 repite el negativo del 0 en algunas posiciones
        otro = _parte(0, filas, ancho, i).float()
        m = torch.rand(filas, ancho, generator=g) < 0.02
        x[m] = -otro[m]
    return x.to(torch.bfloat16)


def _trabajador(rank: int, puerto: int, cola, fin) -> None:
    import torch.distributed as dist

    from vllm.idiotsavant import ar_q4

    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{puerto}",
                            rank=rank, world_size=2,
                            device_id=torch.device("cuda", rank))
    gloo = dist.new_group(backend="gloo")
    ar_q4.inicializar(rank, 2, gloo, ar_q4._bytes_ranura(2048, 2048))
    res = []
    for i, (filas, ancho) in enumerate(FORMAS):
        x = _parte(rank, filas, ancho, i).cuda()
        p2p = ar_q4.all_reduce_exacto(x)
        nccl = x.clone()
        dist.all_reduce(nccl)
        res.append((p2p.cpu().view(torch.int16).numpy(),
                    nccl.cpu().view(torch.int16).numpy()))
    # en un grafo: SK-24bf y NCCL una tras otra, varias formas
    xs = [_parte(rank, f, a, 10 + i).cuda() for i, (f, a) in enumerate(FORMAS)]
    torch.cuda.synchronize()
    st = torch.cuda.Stream()
    with torch.cuda.stream(st):
        for x in xs:  # calienta NCCL fuera de la captura
            y = x.clone()
            dist.all_reduce(y)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    salidas = []
    with torch.cuda.graph(g):
        for x in xs:
            n = x.clone()
            dist.all_reduce(n)
            salidas.append((ar_q4.all_reduce_exacto(x), n))
    grafo = []
    for _ in range(VUELTAS):
        g.replay()
        torch.cuda.synchronize()
        grafo.append([(p.cpu().view(torch.int16).numpy(),
                       n.cpu().view(torch.int16).numpy()) for p, n in salidas])
    torch.cuda.synchronize()
    cola.put((rank, res, grafo))
    # Sin barrier ni destroy_process_group: con NCCL grabado en un grafo se colgaban
    # (corrida del 07-12, watchdog de NCCL a los 480 s). El padre termina el proceso.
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
    procs = [ctx.Process(target=_trabajador, args=(r, puerto, cola, fin), daemon=True)
             for r in range(2)]
    for p in procs:
        p.start()
    got = {}
    import time

    hasta = time.monotonic() + TOPE_S
    try:
        for _ in range(2):
            # tope propio: con las placas colgadas la prueba FALLA (queue.Empty)
            # en vez de quedarse con el candado
            r, res, grafo = cola.get(timeout=max(1.0, hasta - time.monotonic()))
            got[r] = (res, grafo)
    finally:
        for p in procs:
            p.terminate()
        for p in procs:
            p.join(30)
            if p.is_alive():
                p.kill()
    return got


def _t(a):
    return torch.from_numpy(a)


@pytest.mark.parametrize("i", range(len(FORMAS)))
def test_igual_a_nccl(salidas, i):
    filas, ancho = FORMAS[i]
    p0, p1 = _parte(0, filas, ancho, i), _parte(1, filas, ancho, i)
    torch_ = (p0 + p1).view(torch.int16)
    for r in (0, 1):
        p2p, nccl = salidas[r][0][i]
        distintos = int((_t(p2p) != _t(nccl)).sum())
        print(f"AR att {filas}x{ancho} rango {r}: {distintos} distintos de NCCL")
        assert torch.equal(_t(p2p), _t(nccl))
        assert torch.equal(_t(p2p), torch_)


def test_en_grafo(salidas):
    for r in (0, 1):
        vueltas = salidas[r][1]
        for i, (filas, ancho) in enumerate(FORMAS):
            p0 = _parte(0, filas, ancho, 10 + i)
            p1 = _parte(1, filas, ancho, 10 + i)
            ref = (p0 + p1).view(torch.int16)
            for v in vueltas:
                p2p, nccl = v[i]
                assert torch.equal(_t(p2p), _t(nccl)), (r, i)
                assert torch.equal(_t(p2p), ref), (r, i)
