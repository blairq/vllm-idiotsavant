# SPDX-License-Identifier: Apache-2.0
"""VLLM_Q4_AR_LL: SK-24ll da los mismos bits que SK-24bf y SK-24bfs, en un viaje.

Dos procesos, uno por placa, sin cargar el modelo. Partes bf16 con exponentes muy
distintos, -0 y cancelaciones, T = 1, 2, 4, 8 y 63:

  * ``ar_ll_q4.suma`` contra ``ar_q4.all_reduce_exacto`` (SK-24bf, la llave apagada en
    este proceso) y ``ar_ll_q4.suma_slots`` contra ``suma_slots_q4.suma_cuda``
    (SK-24bfs) y la emulacion (sk24ll_emu / sk24bfs_emu), en las dos placas;
  * lo mismo grabado en un grafo CUDA, alternando las dos entradas, repetido;
  * ``test_sin_palabras_partidas``: un grafo de 64 sumas seguidas de 8 filas con
    entradas distintas en cada una, repetido 50 veces (3200 sumas): cada salida igual a
    la esperada. Una mitad de linea aceptada con datos de otra suma (escritura de 16
    bytes partida, o bandera vieja) daria otra salida;
  * el contrato de punto flotante del .cu (``PTX-FP``/``SASS-FP``, ptx_sin_fp);
  * tiempos en grafo, us por suma (20 repeticiones de 16): SK-24bf contra SK-24ll y
    SK-24bfs contra SK-24ll slots. Imprime ``ar_ll T=t: ...``.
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

import sk24ll_emu as emu  # noqa: E402

pytestmark = pytest.mark.skipif(
    torch.cuda.device_count() < 2, reason="hace falta 2 GPU"
)

FILAS = [1, 2, 4, 8, 63]
VUELTAS = 3
CAPAS = 16
SEGUIDAS, REPETIR = 64, 50
TOPE_S = 180
HS, SLOTS = 2048, 9


def _parte(rank: int, forma, i: int) -> np.ndarray:
    r = np.random.default_rng(7000 + 100 * i + rank)
    x = r.standard_normal(forma) * np.exp(r.uniform(-10, 3, forma))
    b = emu.base.f32_a_bf16(x.astype(np.float32))
    b[..., :64] = b[..., 64:128] ^ 0x8000
    b[..., 128:136] = 0x8000
    return b


def _gpu(b):
    return torch.from_numpy(b.view(np.int16)).cuda().view(torch.bfloat16)


def _bits(t):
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

    from vllm.idiotsavant import ar_ll_q4, ar_q4, suma_slots_q4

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

    res = []
    for i, T in enumerate(FILAS):
        x = _gpu(_parte(rank, (T, HS), i))
        c3 = _gpu(_parte(rank, (T, SLOTS, HS), 20 + i))
        res.append((_bits(ar_ll_q4.suma(x)), _bits(ar_q4.all_reduce_exacto(x)),
                    _bits(ar_ll_q4.suma_slots(c3)), _bits(suma_slots_q4.suma_cuda(c3))))

    xs = [_gpu(_parte(rank, (T, HS), 40 + i)) for i, T in enumerate(FILAS)]
    cs = [_gpu(_parte(rank, (T, SLOTS, HS), 60 + i)) for i, T in enumerate(FILAS)]
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    salidas = []
    with torch.cuda.graph(g):
        for x, c3 in zip(xs, cs):
            salidas.append((ar_ll_q4.suma(x), ar_ll_q4.suma_slots(c3)))
    grafo = []
    for _ in range(VUELTAS):
        g.replay()
        torch.cuda.synchronize()
        grafo.append([(_bits(a), _bits(b)) for a, b in salidas])

    seguidas = [_gpu(_parte(rank, (8, HS), 100 + k)) for k in range(SEGUIDAS)]
    esperado = [ar_q4.all_reduce_exacto(x) for x in seguidas]
    torch.cuda.synchronize()
    g2 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g2):
        outs = [ar_ll_q4.suma(x) for x in seguidas]
    distintas = 0
    for _ in range(REPETIR):
        g2.replay()
        torch.cuda.synchronize()
        distintas += sum(int((o != e).sum()) for o, e in zip(outs, esperado))

    tiempos = []
    for T in (1, 2, 4, 8):
        xs = [_gpu(_parte(rank, (T, HS), 200 + k)) for k in range(CAPAS)]
        cs = [_gpu(_parte(rank, (T, SLOTS, HS), 300 + k)) for k in range(CAPAS)]
        tiempos.append((T, _medir(ar_q4.all_reduce_exacto, xs),
                        _medir(ar_ll_q4.suma, xs),
                        _medir(suma_slots_q4.suma_cuda, cs),
                        _medir(ar_ll_q4.suma_slots, cs)))
    cola.put((rank, res, grafo, distintas, tiempos))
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
def test_igual_a_sk24bf_y_sk24bfs(salidas, i):
    T = FILAS[i]
    ref = emu.sumar_placas(_parte(0, (T, HS), i), _parte(1, (T, HS), i))
    ref_s = emu.sk24bfs(_parte(0, (T, SLOTS, HS), 20 + i),
                        _parte(1, (T, SLOTS, HS), 20 + i))
    for r in (0, 1):
        ll, hoy, ll_s, hoy_s = salidas[r][0][i]
        print(f"ar_ll T={T} rango {r}: {int((ll != hoy).sum())} distintos de SK-24bf, "
              f"{int((ll_s != hoy_s).sum())} de SK-24bfs")
        assert np.array_equal(ll, hoy) and np.array_equal(ll, ref)
        assert np.array_equal(ll_s, hoy_s) and np.array_equal(ll_s, ref_s)


def test_en_grafo(salidas):
    for r in (0, 1):
        for v in salidas[r][1]:
            for i, T in enumerate(FILAS):
                a, b = v[i]
                assert np.array_equal(a, emu.sumar_placas(
                    _parte(0, (T, HS), 40 + i), _parte(1, (T, HS), 40 + i))), (r, T)
                assert np.array_equal(b, emu.sk24bfs(
                    _parte(0, (T, SLOTS, HS), 60 + i),
                    _parte(1, (T, SLOTS, HS), 60 + i))), (r, T)


def test_sin_palabras_partidas(salidas):
    for r in (0, 1):
        print(f"ar_ll rango {r}: {SEGUIDAS * REPETIR} sumas seguidas, "
              f"{salidas[r][2]} valores distintos de SK-24bf")
        assert salidas[r][2] == 0


def test_contrato_de_punto_flotante():
    import subprocess

    raiz = pathlib.Path(__file__).resolve().parents[2]
    fuente = raiz / "vllm/idiotsavant/kernels/cuda/sk24ll_ar_ll.cu"
    r = subprocess.run([sys.executable, str(raiz / "tools/idiotsavant/ptx_sin_fp.py"),
                        str(fuente), "--estricto"], capture_output=True, text=True,
                       cwd=raiz)
    assert r.returncode == 0, r.stdout + r.stderr
    assert sum("ptx ok, sass ok" in x for x in r.stdout.splitlines()) == 2, r.stdout


def test_tiempos(salidas):
    print()
    for r in (0, 1):
        for T, bf, ll, bfs, lls in salidas[r][3]:
            print(f"ar_ll T={T}: sk24bf {bf:.2f} us | sk24ll {ll:.2f} us | "
                  f"sk24bfs {bfs:.2f} us | sk24ll slots {lls:.2f} us (rango {r})")
