# SPDX-License-Identifier: Apache-2.0
"""Tiempos de la búsqueda de la tabla PLE del Qwen4: fork contra SK-51, una GPU.

Por filas (1 = decode, 8 = verificación de DFlash2 con 7 propuestos, 2048 = un trozo
de prefill), en un grafo CUDA:

  fork   lo que SK-51 reemplaza en un rango: ``compute_ngram_ids`` (los 53 kernels),
         la máscara de ``VocabParallelEmbedding``, ``F.embedding`` y ``masked_fill``
  sk51   SK-51 con ``ESCRIBIR_IDS=0``, como en el servidor

La tabla está en RAM fijada y se lee por UVA (como ``ple_en_ram``), con constantes
escaladas a ``--gib`` por rango (los mismos multiplicadores; primos más chicos) y el
corte de TP=2 de la placa 0 (2-gramas propios, 3-gramas a cero). El all-reduce int8 y
lo que viene después no cambian y no se miden. Comprueba que las dos salidas son
iguales antes de medir. Es una medición aislada: sin el resto del modelo compitiendo
por el PCIe ni por los SM.

    PATH=/usr/local/cuda/bin:$PATH .venv/bin/python \\
        benchmarks/kernels/benchmark_ple_q4.py [--gib 1]
"""

import argparse
import pathlib
import sys

import numpy as np
import torch
import torch.nn.functional as F

RAIZ = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "tools/idiotsavant/qwen4_looped"))

import sk51_emu as emu  # noqa: E402

FILAS = [1, 8, 2048]
REPS = 200
VOCAB = 248320


def _medir(fn) -> float:
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    g.replay()
    torch.cuda.synchronize()
    a.record()
    for _ in range(REPS):
        g.replay()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) * 1000 / REPS


def main() -> None:
    from vllm.idiotsavant import ple_q4
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        get_masked_input_and_mask,
    )
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gib", type=float, default=1.0, help="tabla por rango, GiB")
    args = ap.parse_args()
    filas = int(args.gib * 2**30) // 128
    K = emu.escaladas(filas)
    inicio, fin = 0, K.desp[8] + 37
    fijada = torch.empty((fin - inicio, 128), dtype=torch.uint8, pin_memory=True)
    for i in range(0, fijada.shape[0], 1 << 18):
        j = min(i + (1 << 18), fijada.shape[0])
        fijada[i:j] = torch.from_numpy(emu.fila_sintetica(np.arange(i, j)))
    tabla = get_accelerator_view_from_cpu_tensor(fijada)
    tabla_f8 = tabla.view(torch.float8_e4m3fn)
    consts = (K.mult, K.primos, K.desp, K.eos)
    print(
        f"tabla {fin - inicio:,} filas ({fijada.numel() / 2**30:.2f} GiB, fijada+UVA)"
    )
    print(f"{'filas':>6} {'fork µs':>10} {'sk51 µs':>10}")
    rng = np.random.default_rng(0)
    for T in FILAS:
        ids = torch.from_numpy(rng.integers(0, VOCAB, T).astype(np.int32)).to("cuda")
        qsl = torch.tensor([0, T], dtype=torch.int32, device="cuda")
        ctx = torch.tensor([[11, 12]], dtype=torch.int32, device="cuda")
        capa = emu.capa_fork(K, T, 1, "cuda")
        sal = torch.empty((T, 16, 128), dtype=torch.int8, device="cuda")
        res = {}

        def fork(capa=capa, ids=ids, qsl=qsl, ctx=ctx, res=res):
            th = capa.compute_ngram_ids(ids, qsl, ctx)
            m, mask = get_masked_input_and_mask(th, inicio, fin, 0, 0, 0)
            o = F.embedding(m.long(), tabla_f8).view(torch.int8)
            o.masked_fill_(mask.unsqueeze(-1), 0)
            res["fork"] = o

        def sk51(ids=ids, qsl=qsl, ctx=ctx, sal=sal):
            ple_q4.sk51_cuda(ids, qsl, ctx, tabla, None, sal, consts, inicio, fin)

        fork()
        sk51()
        torch.cuda.synchronize()
        if not torch.equal(res["fork"], sal):
            raise SystemExit(f"MAL: con {T} filas sk51 no da lo mismo que el fork")
        print(f"{T:>6} {_medir(fork):>10.1f} {_medir(sk51):>10.1f}")


if __name__ == "__main__":
    main()
