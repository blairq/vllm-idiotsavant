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

Verificacion (DFlash2, hasta 8 filas): sk46 con T = 2, 4 y 8 y el TP de
``elegir_piezas``, y sk58 (un bloque por fila, causal_max = -1) con T = 1, 2, 4 y 8,
las mismas listas; los dos dan antes los bits de sk45_emu.

Prefill con VLLM_Q4_QSA_PREFILL_SK, T = 2048 tokens sobre una KV de 4096 (BS = 16):

- lista causal (pos 0..2047, lo que el indexador elige ahi): sk46 con P = 1 contra
  sk57_qsa_causal;
- lista elegida (pos 2048..4095, 2051 posiciones al azar entre 0 y pos; las filas
  2048..2050 con 0..pos): sk46 con P = 1 contra sk57 + sk58_qsa_prefill (lo que lanza
  ``atender_prefill``) y contra sk58 sola con causal_max = -1.

Antes de medir, los bits de cada uno son los de sk46 en las 2048 filas y los de
sk57_emu / sk45_emu en 12 filas (la emulacion entera son minutos de CPU).

Antes de medir mira la memoria y el uso de las placas con nvidia-smi y lo anota: si hay
otro proceso usando la placa, la medida tiene ruido.

    .venv/bin/python tools/idiotsavant/qwen4_looped/sk45_tiempo.py --fondo

Menos de un minuto (las filas de T = 2048: unos 20 s de emulacion y de armar la KV).
Registro: datos/t/sk45/tiempo.log; resultado: datos/t/sk45/tiempo.json.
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
SALIDA = AQUI.parents[3] / "datos" / "t" / "sk45"
sys.path.insert(0, str(AQUI))
# El vllm medido es el del arbol desde el que se lanza (no el de la instalacion del
# .venv, que es el arbol principal): llaves_q4.revisar_vllm lo comprueba en una fila.
sys.path.insert(0, str(AQUI.parents[2]))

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

    try:
        llaves_q4.revisar_vllm(panel)
        codigo = llaves_q4.revisar_codigo(panel, "--exigir-limpio" in sys.argv)
    except BaseException:
        panel.cerrar()
        raise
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
        # verificacion (DFlash2: hasta 8 filas). Otro nombre que ``tv``: l47 lee
        # ``tv`` (el v de sk47) cuando se mide, y un entero ahi es el puntero 8.
        for filas in (2, 4, 8):
            a = casos46[9]
            casos46[filas] = tuple(x[:filas] for x in a[:7])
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
        medidas46 += [(f, Q.elegir_piezas(f, sms)[0]) for f in (2, 4, 8)]

        # sk58 (un bloque por fila, dos por SM) con T = 1, 2, 4, 8 y las listas de sk46:
        # la otra opcion para la verificacion (causal_max = -1: todas las filas).
        k58v = Kernel("sk58_qsa_prefill.cu", "sk58_qsa_prefill", warps=4)
        pos58 = torch.full((9,), 1 << 20, dtype=torch.int64, device=dev)

        def l58(tokens):
            q8x, mqx, idxx, t2rx = casos46[tokens][:4]

            def f(i):
                k58v.lanzar((tokens, 1), [q8x, mqx, pools45[i], idxx, t2rx, bt, pos58,
                                          out46, *ent45, -1], shared=Q.SHARED_PREFILL)
            return f

        medidas58 = (1, 2, 4, 8)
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

        for tokens in medidas58:
            l58(tokens)(0)
            torch.cuda.synchronize()
            _, _, _, _, q8n, mqn, idxn = casos46[tokens]
            esperado = R.sk45_emu(q8n, mqn, pool, idxn, np.zeros(tokens, np.int32),
                                  np.arange(npag, dtype=np.int32)[None], bs, blk45)
            ok = np.array_equal(out46[:tokens].cpu().numpy().view(np.uint16), esperado)
            panel.anotar(f"{'ok' if ok else 'MAL'} sk58 T={tokens} da los bits de "
                         f"sk45_emu")
            if not ok:
                raise SystemExit("sk58 no coincide con sk45_emu: no se mide")

        # Prefill (VLLM_Q4_QSA_PREFILL_SK): T = 2048 sobre una KV de 4096.
        import sk57_emu as C

        tp_ = 2048
        seq_p = 2 * tp_
        npag_p = seq_p // bs
        kp = W.a_bf16(rng.standard_normal((seq_p, 256)))
        vp = W.a_bf16(rng.standard_normal((seq_p, 256)))
        qp = W.a_bf16(rng.standard_normal((tp_, 8, 256)))
        pool_p = np.zeros(npag_p * blk45, np.int8)
        W.sk47_emu(qp[:0], kp, vp, np.arange(seq_p), 0, pool_p, bs, blk45)
        q8p, mqbp = W.sk47_emu(qp, kp[:0], vp[:0], np.zeros(0, np.int64), 0, pool_p, bs,
                               blk45)
        pools_p = [torch.from_numpy(pool_p).to(dev) for _ in range(POOLS_FRIOS)]
        bt_pn = np.arange(npag_p, dtype=np.int32)[None]
        bt_p = torch.from_numpy(bt_pn).to(dev)
        t2r_pn = np.zeros(tp_, np.int32)
        t2r_p = torch.from_numpy(t2r_pn).to(dev)
        ent_p = [bs, R.magia_bs(bs), blk45, npag_p, 1, npag_p]
        listas = {}
        # mixta: pos 1024..3071, la mitad de las filas causales (el corte de sk57 en
        # atender_prefill, VLLM_Q4_QSA_PREFILL_CORTE, se mide con este tramo).
        for nombre_l, desde in (("causal", 0), ("elegida", tp_), ("mixta", tp_ // 2)):
            posn = np.arange(desde, desde + tp_, dtype=np.int64)
            idxn = np.full((tp_, R.NIDX), -1, np.int32)
            for t, pp in enumerate(posn):
                if pp <= C.CAUSAL_MAX:
                    idxn[t] = C.lista_causal(int(pp))
                else:
                    idxn[t] = rng.choice(int(pp) + 1, R.NIDX, replace=False)
            listas[nombre_l] = (posn, idxn, torch.from_numpy(posn).to(dev),
                                torch.from_numpy(idxn).to(dev))
        q8pg, mqbpg = torch.from_numpy(q8p).to(dev), torch.from_numpy(mqbp).to(dev)
        esp_p = (torch.empty((tp_, 33, 16), dtype=torch.int32, device=dev),
                 torch.zeros((tp_, 8 * 256 + 8), dtype=torch.int64, device=dev),
                 torch.zeros(tp_, dtype=torch.int32, device=dev))
        out_p = torch.empty((tp_, 8, 256), dtype=torch.int16, device=dev)
        k57 = Kernel("sk57_qsa_causal.cu", "sk57_qsa_causal", warps=4 * Q.NTB_CAUSAL)
        k58 = Kernel("sk58_qsa_prefill.cu", "sk58_qsa_prefill", warps=4)

        def lp(cual, lista):
            _, _, posg, idxg = listas[lista]

            def f(i):
                pl = pools_p[i]
                if cual == "sk46":
                    k46.lanzar((tp_, 1), [q8pg, mqbpg, pl, idxg, t2r_p, bt_p, out_p,
                                          *esp_p, *ent_p, 33, 1, 1], shared=73744)
                if cual in ("sk57", "sk57+sk58"):
                    k57.lanzar((-(-tp_ // Q.NTB_CAUSAL), 1),
                               [q8pg, mqbpg, pl, posg, t2r_p, bt_p, out_p, tp_, *ent_p],
                               shared=Q.SHARED_CAUSAL)
                if cual in ("sk57+sk58", "sk58"):
                    cmax = Q.CAUSAL_MAX if cual == "sk57+sk58" else -1
                    k58.lanzar((tp_, 1), [q8pg, mqbpg, pl, idxg, t2r_p, bt_p, posg,
                                          out_p, *ent_p, cmax], shared=Q.SHARED_PREFILL)
            return f

        medidas_p = [("sk46", "causal"), ("sk57", "causal"), ("sk46", "elegida"),
                     ("sk57+sk58", "elegida"), ("sk58", "elegida"), ("sk46", "mixta"),
                     ("sk57+sk58", "mixta"), ("sk58", "mixta")]
        muestra = np.r_[0:4, 1000, 2045:2048, 2048:2051, 2600]
        for lista in ("causal", "elegida", "mixta"):
            posn, idxn = listas[lista][:2]
            lp("sk46", lista)(0)
            torch.cuda.synchronize()
            ref = out_p.cpu().numpy().view(np.uint16).copy()
            filas = muestra[muestra < tp_]
            emu = R.sk45_emu(q8p[filas], mqbp[filas], pool_p, idxn[filas],
                             t2r_pn[filas], bt_pn, bs, blk45)
            causal = posn[filas] <= C.CAUSAL_MAX
            emu57 = C.sk57_emu(q8p[filas][causal], mqbp[filas][causal], pool_p,
                               posn[filas][causal], t2r_pn[filas][causal], bt_pn, bs,
                               blk45)
            ok = (np.array_equal(ref[filas], emu)
                  and np.array_equal(emu57, emu[causal]))
            panel.anotar(f"{'ok' if ok else 'MAL'} sk46 T={tp_} lista {lista} da los "
                         f"bits de sk45_emu en {len(filas)} filas ({int(causal.sum())} "
                         f"causales, iguales en sk57_emu)")
            if not ok:
                raise SystemExit("sk46 de prefill no da la emulacion: no se mide")
            for cual, l2 in medidas_p:
                if l2 != lista or cual == "sk46":
                    continue
                out_p.fill_(0x5A5A)
                lp(cual, lista)(0)
                torch.cuda.synchronize()
                bits = out_p.cpu().numpy().view(np.uint16)
                ok = np.array_equal(bits, ref)
                panel.anotar(f"{'ok' if ok else 'MAL'} {cual} T={tp_} lista {lista} da "
                             f"los bits de sk46 en las {tp_} filas "
                             f"({int((bits != ref).any(axis=(1, 2)).sum())} distintas)")
                if not ok:
                    raise SystemExit(f"{cual} no coincide con sk46: no se mide")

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
                            for tk, tp in medidas46),
                          *((f"{c} T={tp_} lista {lista}", lp(c, lista))
                            for c, lista in medidas_p),
                          *((f"sk58 T={tk} (un bloque por fila)", l58(tk))
                            for tk in medidas58)):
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
    except BaseException as e:
        # toda salida por excepcion deja su fila MAL (una SystemExit ya anoto la suya)
        if not isinstance(e, SystemExit):
            motivo = (str(e).strip().splitlines() or [""])[0][:160]
            panel.anotar(f"MAL excepcion {type(e).__name__}: {motivo}")
        raise
    finally:
        panel.cerrar()


if __name__ == "__main__":
    main()
