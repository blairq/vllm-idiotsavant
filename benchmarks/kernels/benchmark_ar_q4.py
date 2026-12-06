# SPDX-License-Identifier: Apache-2.0
"""Tiempos de la suma entre placas de la salida del MoE del Qwen4 (ar_q4.py), 2 GPU.

Por talla (filas x 2048 bf16) compara, en las dos 3090 por PCIe:

  sk24bf_i8   SK-24bf/i8: cuantiza, manda por P2P y suma en un lanzamiento
  sk24bf      SK-24bf: suma bf16 exacta por P2P
  nccl_ar     all_reduce bf16 de NCCL (lo que corre hoy en el decode)
  nccl_ag_i8  los dos all_gather de PN120 (int8 + escalas), solo la comunicacion: los
              kernels de cuantizado y suma de PN120 van aparte (perfil: ~13 + ~19 us)
  custom_ar   cross_device_reduce_1stage de vLLM sin registrar (copia + kernel), lo
              que corre hoy en el prefill

Las tallas chicas se miden en un grafo CUDA (como el decode; custom_ar no se graba,
igual que en el fork: parche B3); las del prefill en eager, como corren. Es una
medicion aislada: sin el resto del modelo compitiendo por el PCIe ni por los SM.

    PATH=/usr/local/cuda/bin:$PATH .venv/bin/python \
        benchmarks/kernels/benchmark_ar_q4.py
"""

import os
import socket

import torch
import torch.multiprocessing as mp

ANCHO = 2048
FILAS = [1, 4, 16, 64, 256, 1024, 2048]
GRAFO_HASTA = 64
REPS = 50
BARRIDO = [8, 16, 32, 64, 82, 128, 164]  # bloques de sk24bf_i8 con 1024 y 2048 filas


def _medir(fn, grafo: bool) -> float:
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    if grafo:
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.cuda.graph(g, stream=s):
            for _ in range(REPS):
                fn()
        torch.cuda.synchronize()
        g.replay()
        torch.cuda.synchronize()
        corre = g.replay
        n = REPS
    else:
        def corre():
            for _ in range(REPS):
                fn()
        n = REPS
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    corre()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) * 1000.0 / n


def _trabajador(rank: int, puerto: int, cola) -> None:
    import torch.distributed as dist

    from vllm.idiotsavant import ar_q4

    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{puerto}",
                            rank=rank, world_size=2,
                            device_id=torch.device("cuda", rank))
    gloo = dist.new_group(backend="gloo")
    global BLOQUES_I8
    BLOQUES_I8 = ar_q4._BLOQUES_I8
    ar_q4.inicializar(rank, 2, gloo, ar_q4._bytes_ranura(max(FILAS), ANCHO))
    car = None
    try:
        from vllm.distributed.device_communicators.custom_all_reduce import (
            CustomAllreduce,
        )

        car = CustomAllreduce(gloo, torch.device("cuda", rank))
        if car.disabled:
            car = None
    except Exception as e:  # sin custom AR: se informa y se sigue
        if rank == 0:
            print(f"custom_ar no disponible: {e!r}")
    filas_res = []
    for m in FILAS:
        x = (torch.randn(m, ANCHO, device="cuda") * 0.05).to(torch.bfloat16)
        q = torch.empty(m, ANCHO, dtype=torch.int8, device="cuda")
        s = torch.empty(m, ANCHO // 64, dtype=torch.bfloat16, device="cuda")
        qg = torch.empty(2 * m, ANCHO, dtype=torch.int8, device="cuda")
        sg = torch.empty(2 * m, ANCHO // 64, dtype=torch.bfloat16, device="cuda")
        grafo = m <= GRAFO_HASTA
        t = {}
        t["sk24bf_i8"] = _medir(lambda: ar_q4.all_reduce_i8(x), grafo)
        if m * ANCHO * 2 <= ar_q4._estado["maxbytes"]:
            t["sk24bf"] = _medir(lambda: ar_q4.all_reduce_exacto(x), grafo)
        y = x.clone()  # en su lugar: se duplica en cada llamada, entra en bf16
        t["nccl_ar"] = _medir(lambda: dist.all_reduce(y), grafo)

        def ag():
            dist.all_gather_into_tensor(qg, q)
            dist.all_gather_into_tensor(sg, s)
        t["nccl_ag_i8"] = _medir(ag, grafo)
        if car is not None and car.should_custom_ar(x):
            t["custom_ar"] = _medir(lambda: car.all_reduce(x), False)
        if m >= 1024:
            for nb in BARRIDO:
                ar_q4._BLOQUES_I8 = nb
                t[f"i8_b{nb}"] = _medir(lambda: ar_q4.all_reduce_i8(x), grafo)
            ar_q4._BLOQUES_I8 = BLOQUES_I8
        filas_res.append((m, grafo, t))
    cola.put((rank, filas_res))
    dist.barrier()
    dist.destroy_process_group()


def main() -> None:
    with socket.socket() as so:
        so.bind(("127.0.0.1", 0))
        puerto = so.getsockname()[1]
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    ctx = mp.get_context("spawn")
    cola = ctx.Queue()
    procs = [ctx.Process(target=_trabajador, args=(r, puerto, cola)) for r in range(2)]
    for p in procs:
        p.start()
    res = dict(cola.get(timeout=600) for _ in range(2))
    for p in procs:
        p.join(60)
    cols = ["sk24bf_i8", "sk24bf", "nccl_ar", "nccl_ag_i8", "custom_ar"]
    print(f"{'filas':>6} {'modo':>6} " + " ".join(f"{c:>11}" for c in cols)
          + "   (us por llamada, promedio de los 2 rangos)")
    for (m, grafo, t0), (_, _, t1) in zip(res[0], res[1]):
        celdas = []
        for c in cols:
            if c in t0 and c in t1:
                celdas.append(f"{(t0[c] + t1[c]) / 2:11.1f}")
            else:
                celdas.append(f"{'-':>11}")
        print(f"{m:6d} {'grafo' if grafo else 'eager':>6} " + " ".join(celdas))
        barrido = [c for c in t0 if c.startswith("i8_b")]
        if barrido:
            print("       bloques de sk24bf_i8: " + "  ".join(
                f"{c[4:]}={(t0[c] + t1[c]) / 2:.1f}" for c in barrido))


if __name__ == "__main__":
    main()
