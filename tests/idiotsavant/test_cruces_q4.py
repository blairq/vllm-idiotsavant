# SPDX-License-Identifier: Apache-2.0
"""VLLM_Q4_PLE_P2P y VLLM_Q4_EMB_P2P en las dos placas: los mismos bits que NCCL.

Dos procesos, uno por placa, sin cargar el modelo. T = 1, 2, 8, 16 y 63 filas:

  * tabla de n-gramas: ``cruces_q4.suma_bytes`` (SK-96) y el op
    ``idiotsavant_q4_ple_p2p`` contra ``dist.all_reduce`` de NCCL sobre int8 (el camino
    de hoy) y contra la emulacion (sk96_emu), con bytes cualesquiera en las dos placas
    (la suma con vuelta) y con un solo dueno por fila (el uso real);
  * embedding: el op ``idiotsavant_q4_emb_p2p`` (SK-24bf) y, hasta 4 filas,
    ``ar_ll_q4.suma`` (SK-24ll, lo que corre con VLLM_Q4_AR_LL) contra
    ``dist.all_reduce`` de NCCL en bf16, con un solo dueno por fila, -0, ceros e
    infinitos; aparte, con subnormales;
  * lo mismo grabado en un grafo CUDA, alternando SK-96, el embedding y SK-24ll (SK-96
    comparte el estado de SK-24ll), repetido;
  * ``test_carrera``: un grafo de 64 sumas SK-96 seguidas de 8 filas con entradas
    distintas, repetido 50 veces (3200 sumas): cada salida igual a la de NCCL. Una mitad
    de linea aceptada con datos de otra suma daria otra salida;
  * tiempos en grafo, us por suma (20 repeticiones de 16): SK-96 contra NCCL int8 y el
    embedding por P2P contra NCCL bf16. Imprime ``cruces T=t: ...``.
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

import sk96_emu as emu  # noqa: E402

pytestmark = pytest.mark.skipif(
    torch.cuda.device_count() < 2, reason="hace falta 2 GPU"
)

FILAS = [1, 2, 8, 16, 63]
FILAS_TIEMPO = (1, 2, 4, 8, 16)
VUELTAS = 3
CAPAS = 16
SEGUIDAS, REPETIR = 64, 50
TOPE_S = 180
HS, FILA = 2048, 2080


def _bytes(rank: int, T: int, i: int, dueno: bool) -> np.ndarray:
    if not dueno:
        r = np.random.default_rng(9500 + 100 * i + rank)
        return r.integers(0, 256, (T, FILA), dtype=np.uint8)
    r = np.random.default_rng(9000 + 100 * i)
    todo = r.integers(0, 256, (T, FILA), dtype=np.uint8)
    de = r.integers(0, 2, T)
    return np.where((de == rank)[:, None], todo, 0).astype(np.uint8)


def _emb(rank: int, T: int, i: int, subnormales: bool = False) -> np.ndarray:
    """Bits bf16 [T, 2048] de la parte de ``rank``: un solo dueno por fila."""
    r = np.random.default_rng(8000 + 100 * i)
    x = r.standard_normal((T, HS)) * np.exp(r.uniform(-12, 4, (T, HS)))
    b = emu.ll.base.f32_a_bf16(x.astype(np.float32))
    b[:, :32] = 0x8000
    b[:, 32:64] = 0
    b[:, 64:66] = 0x7F80
    b[:, 66:68] = 0xFF80
    if subnormales:
        s = r.integers(1, 0x80, (T, 64)).astype(np.uint16)
        b[:, 128:192] = s
        b[:, 192:256] = s | 0x8000
    de = r.integers(0, 2, T)
    return np.where((de == rank)[:, None], b, 0).astype(np.uint16)


def _gpu8(b):
    return torch.from_numpy(b.reshape(-1).view(np.int8)).cuda()


def _gpu16(b):
    return torch.from_numpy(b.view(np.int16)).cuda().view(torch.bfloat16)


def _b8(t):
    return t.cpu().numpy().view(np.uint8).reshape(-1)


def _b16(t):
    return t.cpu().view(torch.int16).numpy().view(np.uint16)


def _medir(f, xs):
    for x in xs:
        f(x)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for x in xs:
            f(x)
    g.replay()
    torch.cuda.synchronize()
    a = torch.cuda.Event(enable_timing=True)
    b = torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(20):
        g.replay()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) * 1e3 / (20 * len(xs))


def _trabajador(rank: int, puerto: int, cola, fin) -> None:
    import torch.distributed as dist

    from vllm.idiotsavant import ar_ll_q4, ar_q4, cruces_q4

    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method=f"tcp://127.0.0.1:{puerto}",
        rank=rank,
        world_size=2,
        device_id=torch.device("cuda", rank),
    )
    gloo = dist.new_group(backend="gloo")
    assert not ar_ll_q4.pedido()
    ar_q4.inicializar(rank, 2, gloo, ar_q4._bytes_ranura(2048, HS))
    ar_ll_q4.inicializar(rank, 2, gloo)
    op_ple = torch.ops.vllm.idiotsavant_q4_ple_p2p
    op_emb = torch.ops.vllm.idiotsavant_q4_emb_p2p

    def nccl(t):
        n = t.clone()
        dist.all_reduce(n)
        return n

    res = []
    for i, T in enumerate(FILAS):
        fila = {}
        for dueno in (False, True):
            buf = _gpu8(_bytes(rank, T, i, dueno))
            fila[dueno] = (_b8(cruces_q4.suma_bytes(buf)), _b8(op_ple(buf)),
                           _b8(nccl(buf)))
        x = _gpu16(_emb(rank, T, i))
        s = _gpu16(_emb(rank, T, 20 + i, subnormales=True))
        ll = _b16(ar_ll_q4.suma(x)) if T <= ar_ll_q4.FILAS_SUMA else None
        res.append((fila, _b16(op_emb(x)), ll, _b16(nccl(x)),
                    _b16(op_emb(s)), _b16(nccl(s))))

    bs = [_gpu8(_bytes(rank, T, 40 + i, i % 2 == 0)) for i, T in enumerate(FILAS)]
    xs = [_gpu16(_emb(rank, T, 40 + i)) for i, T in enumerate(FILAS)]
    esperado_x = [_b16(nccl(x)) for x in xs]
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    salidas = []
    with torch.cuda.graph(g):
        for b, x in zip(bs, xs):
            salidas.append((cruces_q4.suma_bytes(b), op_emb(x), ar_ll_q4.suma(x),
                            op_ple(b)))
    grafo = []
    for _ in range(VUELTAS):
        g.replay()
        torch.cuda.synchronize()
        grafo.append([(_b8(a), _b16(b), _b16(c), _b8(d)) for a, b, c, d in salidas])

    seguidas = [_gpu8(_bytes(rank, 8, 100 + k, k % 2 == 0)) for k in range(SEGUIDAS)]
    esperado = [nccl(b) for b in seguidas]
    torch.cuda.synchronize()
    g2 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g2):
        outs = [cruces_q4.suma_bytes(b) for b in seguidas]
    distintas = 0
    for _ in range(REPETIR):
        g2.replay()
        torch.cuda.synchronize()
        distintas += sum(int((o != e).sum()) for o, e in zip(outs, esperado))

    st = torch.cuda.Stream()
    with torch.cuda.stream(st):  # calienta NCCL fuera de la captura
        for T in FILAS_TIEMPO:
            nccl(_gpu8(_bytes(rank, T, 190, True)))
            nccl(_gpu16(_emb(rank, T, 190)))
    torch.cuda.synchronize()
    tiempos = []
    for T in FILAS_TIEMPO:
        bs = [_gpu8(_bytes(rank, T, 200 + k, True)) for k in range(CAPAS)]
        xs = [_gpu16(_emb(rank, T, 300 + k)) for k in range(CAPAS)]
        # NCCL suma en el lugar: copias propias (los valores cambian en cada vuelta).
        bn = [b.clone() for b in bs]
        xn = [x.clone() for x in xs]
        tiempos.append((T, _medir(cruces_q4.suma_bytes, bs),
                        _medir(dist.all_reduce, bn),
                        _medir(op_emb, xs), _medir(dist.all_reduce, xn)))
    cola.put((rank, res, grafo, esperado_x, distintas, tiempos))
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
    os.environ.pop("VLLM_Q4_AR_LL", None)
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
            r, *resto = cola.get(timeout=max(1.0, hasta - time.monotonic()))
            got[r] = resto
    finally:
        for p in procs:
            p.terminate()
        for p in procs:
            p.join(30)
            if p.is_alive():
                p.kill()
    return got


@pytest.mark.parametrize("i", range(len(FILAS)))
def test_tabla_igual_a_nccl_int8(salidas, i):
    T = FILAS[i]
    for dueno in (False, True):
        ref = emu.suma(_bytes(0, T, i, dueno), _bytes(1, T, i, dueno))
        for r in (0, 1):
            sk96, op, nccl = salidas[r][0][i][0][dueno]
            print(f"cruces tabla T={T} rango {r} "
                  f"{'un dueno' if dueno else 'bytes cualesquiera'}: "
                  f"{int((sk96 != nccl).sum())} bytes distintos de NCCL, "
                  f"{int((sk96 != ref).sum())} de la emulacion")
            assert np.array_equal(sk96, nccl) and np.array_equal(sk96, ref)
            assert np.array_equal(op, nccl)


@pytest.mark.parametrize("i", range(len(FILAS)))
def test_embedding_igual_a_nccl_bf16(salidas, i):
    T = FILAS[i]
    for r in (0, 1):
        _, op, ll, nccl, _, _ = salidas[r][0][i]
        print(f"cruces embedding T={T} rango {r}: {int((op != nccl).sum())} valores "
              f"distintos de NCCL por SK-24bf"
              + ("" if ll is None else f", {int((ll != nccl).sum())} por SK-24ll"))
        assert np.array_equal(op, nccl)
        assert ll is None or np.array_equal(ll, nccl)
    assert np.array_equal(salidas[0][0][i][1], salidas[1][0][i][1])


@pytest.mark.parametrize("i", range(len(FILAS)))
def test_embedding_con_subnormales(salidas, i):
    T = FILAS[i]
    for r in (0, 1):
        op, nccl = salidas[r][0][i][4:6]
        print(f"cruces embedding subnormales T={T} rango {r}: "
              f"{int((op != nccl).sum())} valores distintos de NCCL")
        assert np.array_equal(op, nccl)


def test_en_grafo(salidas):
    for r in (0, 1):
        for v in salidas[r][1]:
            for i, T in enumerate(FILAS):
                sk96, emb, ll, op = v[i]
                ref = emu.suma(_bytes(0, T, 40 + i, i % 2 == 0),
                               _bytes(1, T, 40 + i, i % 2 == 0))
                assert np.array_equal(sk96, ref) and np.array_equal(op, ref), (r, T)
                assert np.array_equal(emb, salidas[r][2][i]), (r, T)
                assert np.array_equal(ll, salidas[r][2][i]), (r, T)


def test_carrera(salidas):
    for r in (0, 1):
        print(f"cruces rango {r}: {SEGUIDAS * REPETIR} sumas SK-96 seguidas, "
              f"{salidas[r][3]} bytes distintos de NCCL")
        assert salidas[r][3] == 0


def test_tiempos(salidas):
    print()
    for r in (0, 1):
        for T, sk96, n8, emb, n16 in salidas[r][4]:
            print(f"cruces T={T}: tabla sk96 {sk96:.2f} us | NCCL int8 {n8:.2f} us | "
                  f"embedding p2p {emb:.2f} us | NCCL bf16 {n16:.2f} us (rango {r})")
