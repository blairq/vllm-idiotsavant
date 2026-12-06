# SPDX-License-Identifier: Apache-2.0
"""SK-24bf (vllm/idiotsavant/ar_q4.py): la suma entre placas de la salida del MoE.

Dos procesos, uno por placa, sin cargar el modelo. Por cada forma se comprueba:

  * int8 (sk24bf_ar_i8): la suma queda a menos de la cota de cuantizacion de la suma
    en float de las dos partes, y las dos placas terminan con los mismos bits;
  * exacta (sk24bf_ar): bit a bit la suma bf16 de torch, igual en las dos placas;
  * varias llamadas seguidas de tallas distintas (paridad de la epoca y de la ranura).

Necesita 2 GPU con P2P.

    PATH=/usr/local/cuda/bin:$PATH .venv/bin/python -m pytest -q --noconftest \\
        -p no:cacheprovider tests/idiotsavant/test_ar_q4.py
"""

import os
import socket

import pytest
import torch
import torch.multiprocessing as mp

pytestmark = pytest.mark.skipif(
    torch.cuda.device_count() < 2, reason="hace falta 2 GPU"
)

ANCHO = 2048
# (filas, ancho, camino). 2048 filas es el chunk del prefill; 1 el decode; 3 x 192
# deja 9 grupos (no multiplo de 4: la escritura de escalas de a una).
FORMAS = [(2048, ANCHO, "i8"), (1, ANCHO, "exacto"), (64, ANCHO, "i8"),
          (63, ANCHO, "exacto"), (3, 192, "i8"), (7, ANCHO, "i8"),
          (2048, ANCHO, "i8"), (4, ANCHO, "exacto")]


def _parte(rank: int, filas: int, ancho: int, i: int) -> torch.Tensor:
    """Parte de un rango, con valores atipicos dispersos como la salida real del MoE."""
    g = torch.Generator().manual_seed(1000 * i + rank)
    x = torch.randn(filas, ancho, generator=g) * 0.05
    atip = torch.rand(filas, ancho, generator=g) < 0.002
    x[atip] *= 40.0
    return x.to(torch.bfloat16)


def _trabajador(rank: int, puerto: int, cola) -> None:
    import torch.distributed as dist

    from vllm.idiotsavant import ar_q4

    torch.cuda.set_device(rank)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{puerto}",
                            rank=rank, world_size=2)
    ar_q4.inicializar(rank, 2, dist.group.WORLD,
                      ar_q4._bytes_ranura(2048, ANCHO))
    res = []
    for i, (filas, ancho, camino) in enumerate(FORMAS):
        x = _parte(rank, filas, ancho, i).cuda()
        if camino == "i8":
            y = ar_q4.all_reduce_i8(x)
        else:
            y = ar_q4.all_reduce_exacto(x)
        res.append(y.cpu().view(torch.int16).numpy())  # numpy: sin memoria compartida
    torch.cuda.synchronize()
    cola.put((rank, res))
    dist.barrier()
    dist.destroy_process_group()


@pytest.fixture(scope="module")
def salidas():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        puerto = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    cola = ctx.Queue()
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    procs = [ctx.Process(target=_trabajador, args=(r, puerto, cola))
             for r in range(2)]
    for p in procs:
        p.start()
    got = {}
    for _ in range(2):
        r, res = cola.get(timeout=300)
        got[r] = [torch.from_numpy(a).view(torch.bfloat16) for a in res]
    for p in procs:
        p.join(60)
        assert p.exitcode == 0, f"el proceso salio con {p.exitcode}"
    return got


def _cota(p0: torch.Tensor, p1: torch.Tensor) -> torch.Tensor:
    """|error| maximo por elemento: medio paso de cuantizacion de cada parte (escala
    amax/127 por grupo de 64) mas 1e-4 de paso por el reciproco aproximado, mas
    medio ulp de bf16 del resultado."""
    def medio_paso(p):
        m, h = p.shape
        a = p.float().view(m, h // 64, 64).abs().amax(-1, keepdim=True) / 127.0
        return (a * (0.5 + 1e-4)).expand(m, h // 64, 64).reshape(m, h)

    ref = p0.float() + p1.float()
    ulp = torch.ldexp(torch.ones_like(ref),
                      torch.frexp(ref.abs() + medio_paso(p0) + medio_paso(p1))[1] - 9)
    return medio_paso(p0) + medio_paso(p1) + ulp


@pytest.mark.parametrize("i", range(len(FORMAS)))
def test_suma(salidas, i):
    filas, ancho, camino = FORMAS[i]
    y0, y1 = salidas[0][i], salidas[1][i]
    assert torch.equal(y0.view(torch.int16), y1.view(torch.int16)), \
        "las dos placas no terminaron con los mismos bits"
    p0, p1 = _parte(0, filas, ancho, i), _parte(1, filas, ancho, i)
    if camino == "exacto":
        assert torch.equal(y0.view(torch.int16), (p0 + p1).view(torch.int16))
        return
    err = (y0.float() - (p0.float() + p1.float())).abs()
    cota = _cota(p0, p1)
    assert bool((err <= cota).all()), (
        f"error {err.max().item():.3e} fuera de cota en "
        f"{int((err > cota).sum())} elementos")
    rel = err.norm() / (p0.float() + p1.float()).norm()
    print(f"{filas}x{ancho} int8: error relativo {rel.item():.3e}")
