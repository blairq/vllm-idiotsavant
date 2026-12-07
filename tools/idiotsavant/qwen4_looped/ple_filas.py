"""Costo y filas calientes de la tabla PLE (n-gramas) del Qwen4, todo en CPU.

Dos modos, sin placa:

- ``traza``: parte el camino de la PLE de cada paso en ids, búsqueda en la tabla, all-reduce,
  proyecciones y resto, con las trazas de ``perfil_q4.py`` (``datos/t/perfil/trazas_*``).
  El ancla es el ``vectorized_gather_kernel`` (la lectura de la tabla por UVA); el tramo va
  del ``_hc_combine_kernel`` anterior a la ``conv_depthwise`` siguiente.
- ``filas``: calcula los ids que buscaría el modelo sobre la calibración
  (``datos/calib.npy``), la evaluación apartada (``calib.eval.npy``) y los prompts de la
  batería, y dice qué fracción de las búsquedas de cada placa (TP=2: la placa 0 tiene las
  cabezas de 2-gramas, la 1 las de 3-gramas) serviría una caché de las N filas más
  frecuentes de la calibración, para 64 MB, 256 MB, 1 GB y 2 GB por placa.

    CUDA_VISIBLE_DEVICES= .venv/bin/python tools/idiotsavant/qwen4_looped/ple_filas.py traza
    CUDA_VISIBLE_DEVICES= .venv/bin/python tools/idiotsavant/qwen4_looped/ple_filas.py filas
"""

import argparse
import gzip
import json
import os
import statistics
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import torch

RAIZ = Path(__file__).resolve().parents[3]
import candado_gpu  # noqa: E402
DATOS = candado_gpu.datos()
PRESUPUESTOS = {
    "64 MB": 64 << 20,
    "256 MB": 256 << 20,
    "1 GB": 1 << 30,
    "2 GB": 2 << 30,
}
BYTES_FILA = 128  # head_dim 128 en F8_E4M3


def _tramos(ruta: Path) -> list[dict]:
    t = json.load(gzip.open(ruta))
    ks = sorted(
        (
            e
            for e in t["traceEvents"]
            if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")
        ),
        key=lambda e: e["ts"],
    )
    filas = []
    for g, e in enumerate(ks):
        if "vectorized_gather_kernel" not in e["name"]:
            continue
        a = g
        while a > 0 and "_hc_combine_kernel" not in ks[a]["name"] and g - a < 400:
            a -= 1
        a += 1
        while "direct_copy" in ks[a]["name"]:
            a += 1
        b = g
        while b < len(ks) - 1 and "conv_depthwise" not in ks[b]["name"] and b - g < 400:
            b += 1
        tramo = ks[a : b + 3]
        dur = lambda s: sum(x.get("dur", 0) for x in s)  # noqa: E731
        gi = g - a
        ids, resto = tramo[: gi - 1], tramo[gi + 2 :]
        ar = [x for x in resto[:3] if "AllReduce" in x["name"]]
        proy = [
            x
            for x in resto
            if "gemm" in x["name"].lower() or "gemv" in x["name"].lower()
        ]
        filas.append(
            {
                "kernels de ids": len(ids),
                "ids": dur(ids),
                "lectura de la tabla": e["dur"],
                "máscaras": dur(tramo[gi - 1 : gi + 2]) - e["dur"],
                "all-reduce int8": dur(ar),
                "key_proj + value_proj": dur(proy),
                "resto": dur(resto) - dur(ar) - dur(proy),
                "total": dur(tramo),
                "pared": tramo[-1]["ts"] + tramo[-1].get("dur", 0) - tramo[0]["ts"],
            }
        )
    return filas


def traza(args) -> None:
    for ruta in sorted(Path(args.trazas).glob("*rank*.pt.trace.json.gz")):
        filas = _tramos(ruta)
        grupos: dict[str, list[dict]] = {}
        for f in filas:
            clase = "prefill" if f["key_proj + value_proj"] > 200 else "decode"
            grupos.setdefault(clase, []).append(f)
        print(f"== {ruta.name.split('.')[0]}")
        for clase, fs in grupos.items():
            med = {k: statistics.median(f[k] for f in fs) for k in fs[0]}
            print(f"  {clase}: {len(fs)} pasos, µs por paso (mediana)")
            for k, v in med.items():
                print(f"    {k:22s} {v:9.1f}")


def _ids_secuencia(E, cfg, M, S, O, tok) -> np.ndarray:
    """Ids [T, cabezas] de un pedido que empieza de cero, como compute_ngram_ids."""
    n, h, eos = cfg["ngram_size"], cfg["heads_per_ngram"], cfg["eos_token_id"]
    ctx = torch.cat(
        [
            torch.full((1, n - 1), eos, dtype=torch.long),
            torch.as_tensor(np.asarray(tok, dtype=np.int64)).view(1, -1),
        ],
        1,
    )
    pos, pis = E._shift_precompute(ctx, eos)
    sh = [ctx] + [E._shift_apply(ctx, pos, pis, s, eos) for s in range(1, n)]
    bloques = []
    for orden in range(2, n + 1):
        ini = (orden - 2) * h
        mezcla = sh[0] * M[0]
        for i in range(1, orden):
            mezcla = torch.bitwise_xor(mezcla, sh[i] * M[i])
        ids = torch.remainder(mezcla.unsqueeze(-1), S[ini : ini + h]) + O[ini : ini + h]
        bloques.append(ids[0, n - 1 :])
    return torch.cat(bloques, -1).numpy()


def filas(args) -> None:
    sys.path.insert(0, str(RAIZ))
    from vllm.models.qwen4_exp.nvidia.ple_layer import Qwen4ExpNGramEmbedding as E

    cfg = json.load(open(DATOS / "q4-fp8" / "config.json"))["text_config"]
    n, h = cfg["ngram_size"], cfg["heads_per_ngram"]
    cabezas = (n - 1) * h
    M = torch.tensor(
        E._make_layer_multipliers(
            ngram_size=n,
            unigram_vocab_size=cfg["vocab_size"],
            seed=cfg.get("seed", 1234),
            ple_dense_layer_id=0,
        )
    )
    tam, desp, total = E._make_vocab_layout(
        ngram_vocab_size_base=cfg["ngram_vocab_size_base"],
        ngram_heads=cabezas,
        ple_dense_layer_id=0,
    )
    S, O = torch.tensor(tam), torch.tensor(desp)
    div = cfg["make_ngram_vocab_size_divisible_by"]
    corte = ((total + div - 1) // div * div) // 2
    print(
        f"tabla {total:,} filas; corte TP=2 en la fila {corte:,} "
        f"(cabeza {max(i for i in range(cabezas) if desp[i] < corte)} partida)"
    )

    def ids(secs):
        return np.concatenate([_ids_secuencia(E, cfg, M, S, O, s) for s in secs], 0)

    cal = ids(list(np.load(DATOS / "calib.npy")))
    ev = ids(list(np.load(DATOS / "calib.eval.npy")))
    from transformers import AutoTokenizer

    sys.path.insert(0, str(Path(__file__).parent))
    import pruebas_q4 as P

    tk = AutoTokenizer.from_pretrained(DATOS / "q4-tok-oficial", trust_remote_code=True)
    bat = ids(
        [P.prompt_ids(tk, P.DOCUMENTO + "\n\n" + v) for v in P.PEDIDOS.values()]
        + [P.prompt_ids(tk, q) for q, _ in P.COHERENCIA]
    )
    print(
        f"tokens: calibración {len(cal):,}, evaluación {len(ev):,}, batería {len(bat):,}"
    )
    for placa, hs in ((0, list(range(h))), (1, list(range(h, cabezas)))):
        u, c = np.unique(cal[:, hs].ravel(), return_counts=True)
        orden = u[np.argsort(-c, kind="stable")]
        print(
            f"\nplaca {placa} ({placa + 2}-gramas): {len(u):,} filas distintas en la calibración"
        )
        for nombre, b in PRESUPUESTOS.items():
            cache = orden[: b // BYTES_FILA]
            cob = [
                np.isin(A[:, hs].ravel(), cache).mean() * 100 for A in (cal, ev, bat)
            ]
            print(
                f"  {nombre:7s} top {len(cache):>10,}: calibración {cob[0]:5.1f} %  "
                f"evaluación {cob[1]:5.1f} %  batería {cob[2]:5.1f} %"
            )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="modo", required=True)
    t = sub.add_parser("traza")
    t.add_argument("--trazas", default=str(DATOS / "t" / "perfil" / "trazas_base"))
    sub.add_parser("filas")
    args = ap.parse_args()
    {"traza": traza, "filas": filas}[args.modo](args)


if __name__ == "__main__":
    main()
