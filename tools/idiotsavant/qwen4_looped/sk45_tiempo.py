"""Tiempo de sk45_qsa_decode contra sk44_qsa_decode (y de sk47), aislados en un grafo.

Un token (T = 1), lista llena de 2051 indices, BS = 16. Cada medida es un grafo con 64
lanzamientos seguidos, repetido; se informa la mediana por lanzamiento. Dos regimenes:

- caliente: el mismo pool en los 64 lanzamientos (la KV queda en la L2);
- frio: 24 pools distintos en rueda (~25 MB, mas que los 6 MB de L2 de la 3090), como
  en un paso de decode, donde cada capa lee su propia KV.

sk44 tiene la forma de TP=1 (2 cabezas KV, grilla y = 2); se mide con y = 1 (una cabeza
KV, el mismo trabajo que sk45 por placa con TP=2) y con y = 2 (como esta escrito).
sk47 se mide con T = 1 (un token de decode: K, V y 8 q).

sk46 (sk45 partido en P piezas por token, el de VLLM_Q4_KV_INT8): con T = 1 y TP = 1,
2, 3, 4 y 33 (P = 33, 17, 11, 9 y 1), y con T = 9 (verificacion de mtp8) con el TP de
``qsa_kv_int8_q4.elegir_piezas`` y con TP = 33; cada medida cuenta los dos lanzamientos
(maximos y pasada B) cuando P > 1. Antes de medir, cada configuracion tiene que dar los
bits de sk45_emu.

Antes de medir mira la memoria y el uso de las placas con nvidia-smi y lo anota: si hay
otro proceso usando la placa, la medida tiene ruido.

    .venv/bin/python tools/idiotsavant/qwen4_looped/sk45_tiempo.py --fondo

Segundos. Registro: datos/t/sk45/tiempo.log; resultado: datos/t/sk45/tiempo.json.
"""

import ctypes
import json
import os
import pathlib
import shutil
import subprocess
import sys

import numpy as np

AQUI = pathlib.Path(__file__).resolve().parent
import candado_gpu  # noqa: E402
SALIDA = candado_gpu.datos() / "t" / "sk45"
sys.path.insert(0, str(AQUI))
# El vllm es el del arbol desde el que se lanza (el .venv instala el principal):
# llaves_q4.revisar_vllm lo comprueba en la fila vllm.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

LANZAMIENTOS = 64
REPETICIONES = 20
POOLS_FRIOS = 24


def placas() -> str:
    r = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu",
         "--format=csv,noheader"], capture_output=True, text=True)
    return " | ".join(x.strip() for x in r.stdout.strip().splitlines())


def medir(lanzar, n_pools):
    """Mediana en microsegundos por lanzamiento de un grafo de LANZAMIENTOS."""
    import torch

    for i in range(3):
        lanzar(i % n_pools)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        with torch.cuda.graph(g, stream=s):
            for i in range(LANZAMIENTOS):
                lanzar(i % n_pools)
    torch.cuda.synchronize()
    g.replay()
    torch.cuda.synchronize()
    tiempos = []
    for _ in range(REPETICIONES):
        a = torch.cuda.Event(enable_timing=True)
        b = torch.cuda.Event(enable_timing=True)
        a.record()
        g.replay()
        b.record()
        torch.cuda.synchronize()
        tiempos.append(a.elapsed_time(b) * 1000 / LANZAMIENTOS)
    return float(np.median(tiempos)), float(np.min(tiempos))


def main() -> None:
    from panel_q4 import Panel, al_fondo

    al_fondo(SALIDA / "tiempo.log")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    # ptx_lab ensambla con nvcc y ptxas (como servir_q4.sh, que agrega el toolkit).
    if not shutil.which("ptxas"):
        os.environ["PATH"] = "/usr/local/cuda/bin:" + os.environ["PATH"]
    import torch

    import sk44_emu as E44
    import sk45_emu as R
    import sk47_emu as W
    from vllm.idiotsavant.kernels.ptx_lab import Kernel

    SALIDA.mkdir(parents=True, exist_ok=True)
    panel = Panel("sk45_tiempo", SALIDA / "tiempo.log")
    import llaves_q4

    codigo = llaves_q4.revisar_codigo(panel, "--exigir-limpio" in sys.argv)
    llaves_q4.revisar_vllm(panel)
    res = {"commit": codigo["commit"], "sucio": codigo["sucio"]}
    try:
        panel.etapa("preparar", 60)
        estado = placas()
        res["placas_antes"] = estado
        panel.anotar(f"ok placas antes de medir (indice, memoria, uso): {estado}")
        dev = torch.device("cuda")
        bs = 16
        rng = np.random.default_rng(0)
        seq = 2051
        npag = -(-seq // bs)
        idx = torch.from_numpy(rng.permutation(seq).astype(np.int32)[None]).to(dev)
        bt = torch.arange(npag, dtype=torch.int32, device=dev)[None]
        t2r = torch.zeros(1, dtype=torch.int32, device=dev)

        # sk45 / sk47: KV real de la emulacion, un pool por rueda (copias).
        blk45 = bs * R.BYTES_TOKEN
        k = W.a_bf16(rng.standard_normal((seq, 256)))
        v = W.a_bf16(rng.standard_normal((seq, 256)))
        q = W.a_bf16(rng.standard_normal((1, 8, 256)))
        pool = np.zeros(npag * blk45, np.int8)
        W.sk47_emu(q[:0], k, v, np.arange(seq), 0, pool, bs, blk45)
        q8, mqb = W.sk47_emu(q, k[:0], v[:0], np.zeros(0, np.int64), 0, pool, bs, blk45)
        pools45 = [torch.from_numpy(pool).to(dev) for _ in range(POOLS_FRIOS)]
        q8g, mqbg = torch.from_numpy(q8).to(dev), torch.from_numpy(mqb).to(dev)
        out45 = torch.empty((1, 8, 256), dtype=torch.int16, device=dev)
        k45 = Kernel("sk45_qsa_decode.cu", "sk45_qsa_decode", defs=[], warps=4)
        ent45 = [bs, R.magia_bs(bs), blk45, npag, 1, npag]

        def l45(i):
            k45.lanzar((1, 1), [q8g, mqbg, pools45[i], idx, t2r, bt, out45, *ent45],
                       shared=73744)

        # sk44: su propio formato (2 cabezas KV), mismos indices.
        blk44 = bs * E44.NH * E44.BYTES_TOKEN_CABEZA
        caso = E44.caso_sintetico(1, tokens=1, seq=seq, bs=bs)
        q8_44, mqb44, dcap44, pool44 = caso["args"][:4]
        pools44 = [torch.from_numpy(pool44).to(dev) for _ in range(POOLS_FRIOS)]
        bt44 = torch.from_numpy(caso["args"][6]).to(dev)
        t2r44 = torch.from_numpy(caso["args"][5]).to(dev)
        idx44 = torch.from_numpy(caso["args"][4]).to(dev)
        refs44 = torch.from_numpy(caso["args"][7]).to(dev)
        g44 = [torch.from_numpy(x).to(dev) for x in (q8_44, mqb44, dcap44)]
        out44 = torch.empty((1, 16, 256), dtype=torch.int16, device=dev)
        k44 = Kernel("sk44_qsa_decode.cu", "sk44_qsa_decode", defs=[], warps=4)
        ent44 = [bs, E44.magia_bs(bs), blk44, bt44.shape[1], bt44.shape[0],
                 pool44.size // blk44]
        if int((caso["args"][4] >= 0).sum()) != seq:
            raise SystemExit("el caso de sk44 no tiene la lista llena")

        def l44(y):
            def f(i):
                k44.lanzar((1, y), [*g44[:3], pools44[i], idx44, t2r44, bt44, refs44,
                                    out44, *ent44], shared=71936)
            return f

        # sk47 con un token.
        k47 = Kernel("sk47_qsa_escribir.cu", "sk47_qsa_escribir", defs=[], warps=10)
        tq = torch.from_numpy(q.reshape(1, -1).view(np.int16)).to(dev)
        tk = torch.from_numpy(k[:1].view(np.int16)).to(dev)
        tv = torch.from_numpy(v[:1].view(np.int16)).to(dev)
        sl = torch.tensor([5], dtype=torch.int64, device=dev)
        q8o = torch.empty((1, 8, 256), dtype=torch.int8, device=dev)
        mqo = torch.empty((1, 8), dtype=torch.int32, device=dev)

        def l47(i):
            k47.lanzar((1, 1), [tq, tk, tv, sl, pools45[i], q8o, mqo, 2048, 256, 256, 0,
                                bs, ctypes.c_uint64(W.magia64(bs)), blk45])

        # sk46: los mismos pools; T = 1 y T = 9 (q y listas al azar por token).
        from vllm.idiotsavant import qsa_kv_int8_q4 as Q

        sms = torch.cuda.get_device_properties(dev).multi_processor_count
        k46 = Kernel("sk46_qsa_partes.cu", "sk46_qsa_partes", defs=[], warps=4)
        q9 = W.a_bf16(rng.standard_normal((9, 8, 256)))
        q8_9, mqb9 = W.sk47_emu(q9, k[:0], v[:0], np.zeros(0, np.int64), 0, pool, bs,
                                blk45)
        idx9n = np.stack([rng.permutation(seq).astype(np.int32) for _ in range(9)])
        casos46 = {
            1: (q8g, mqbg, idx, t2r, q8, mqb, idx.cpu().numpy()),
            9: (torch.from_numpy(q8_9).to(dev), torch.from_numpy(mqb9).to(dev),
                torch.from_numpy(idx9n).to(dev),
                torch.zeros(9, dtype=torch.int32, device=dev), q8_9, mqb9, idx9n),
        }
        esp46 = (torch.empty((9, 33, 16), dtype=torch.int32, device=dev),
                 torch.zeros((9, 8 * 256 + 8), dtype=torch.int64, device=dev),
                 torch.zeros(9, dtype=torch.int32, device=dev))
        out46 = torch.empty((9, 8, 256), dtype=torch.int16, device=dev)

        def l46(tokens, tp):
            q8x, mqx, idxx, t2rx = casos46[tokens][:4]
            P = -(-33 // tp)

            def f(i):
                a = [q8x, mqx, pools45[i], idxx, t2rx, bt, out46, *esp46, *ent45, tp, P]
                if P > 1:
                    k46.lanzar((tokens, P), [*a, 0], shared=73744)
                k46.lanzar((tokens, P), [*a, 1], shared=73744)
            return f

        medidas46 = [(1, tp) for tp in (1, 2, 3, 4, 33)]
        medidas46 += [(9, Q.elegir_piezas(9, sms)[0]), (9, 33)]
        for tokens, tp in medidas46:
            l46(tokens, tp)(0)
            torch.cuda.synchronize()
            _, _, _, _, q8n, mqn, idxn = casos46[tokens]
            esperado = R.sk45_emu(q8n, mqn, pool, idxn, np.zeros(tokens, np.int32),
                                  np.arange(npag, dtype=np.int32)[None], bs, blk45)
            bits = out46[:tokens].cpu().numpy().view(np.uint16)
            ok = (np.array_equal(bits, esperado) and not esp46[1].any()
                  and not esp46[2].any())
            panel.anotar(f"{'ok' if ok else 'MAL'} sk46 T={tokens} TP={tp} da los bits "
                         f"de sk45_emu y deja las sumas en cero")
            if not ok:
                raise SystemExit("sk46 no coincide con sk45_emu: no se mide")

        l45(0)
        torch.cuda.synchronize()
        bits = out45.cpu().numpy().view(np.uint16)
        idx_n = idx.cpu().numpy()
        esperado = R.sk45_emu(q8, mqb, pool, idx_n, np.zeros(1, np.int32),
                              np.arange(npag, dtype=np.int32)[None], bs, blk45)
        ok = np.array_equal(bits, esperado)
        panel.anotar(f"{'ok' if ok else 'MAL'} sk45 da los bits de su emulacion "
                     f"(lista de {seq} indices)")
        if not ok:
            raise SystemExit("sk45 no coincide con su emulacion: no se mide")

        panel.etapa("medir", 120)
        for nombre, f in (("sk44 (1 cabeza KV)", l44(1)),
                          ("sk44 (2 cabezas KV)", l44(2)),
                          ("sk45", l45), ("sk47 (T=1)", l47),
                          *((f"sk46 T={tk} TP={tp} P={-(-33 // tp)}", l46(tk, tp))
                            for tk, tp in medidas46)):
            for regimen, n in (("caliente", 1), ("frio", POOLS_FRIOS)):
                med, mn = medir(f, n)
                res[f"{nombre} {regimen}"] = {"us_mediana": med, "us_min": mn}
                panel.anotar(f"ok {nombre} {regimen}: {med:.2f} us por lanzamiento "
                             f"(minimo {mn:.2f})")
        estado = placas()
        res["placas_despues"] = estado
        panel.anotar(f"ok placas despues de medir: {estado}")
        (SALIDA / "tiempo.json").write_text(json.dumps(res, indent=1))
        panel.prueba = f"terminado: {SALIDA / 'tiempo.json'}"
    finally:
        panel.cerrar()


if __name__ == "__main__":
    import panel_q4

    panel_q4.principal(main)
