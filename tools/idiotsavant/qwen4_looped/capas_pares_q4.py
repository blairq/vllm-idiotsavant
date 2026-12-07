"""Sobre los estados de ``capas_q4.py todo``: si vLLM agrega error encima del bf16.

``capas_q4`` compara cada version con su verdad (vllm y w4_16 contra w4_32). Esto
pone las dos al lado, pareadas por posicion:

* por capa, el error relativo L2 del residuo (y de la salida de la atencion y del
  MoE) de vllm y de w4_16 contra w4_32, y la distancia directa vllm <-> w4_16; la
  primera capa donde vllm se despega de w4_16 (cociente > ``--despegue``);
* en los logits finales (``Modelo.final`` en fp32, en CPU), KL(verdad || vllm) y
  KL(verdad || w4_16) con verdad = base32 y w4_32, y su diferencia pareada por
  posicion con error estandar entre bloques de 256 posiciones; sobre todas las
  posiciones y sobre la mascara de respuesta (``calib.eval_resp.npy``, las mismas
  ventanas y posiciones que capas_q4).

Solo CPU, lee los estados con mmap.

    .venv/bin/python tools/idiotsavant/qwen4_looped/capas_pares_q4.py
"""

import argparse
import pathlib
import sys

import numpy as np

AQUI = pathlib.Path(__file__).resolve().parent
DATOS = AQUI.parents[3] / "datos"
TRABAJO = DATOS / "t" / "capas"
NOMBRES = ("base32", "w4_32", "w4_16", "vllm")
BLOQUE = 256


def leer(trabajo: pathlib.Path, nombre: str, i: int) -> np.ndarray:
    x = np.load(trabajo / nombre / f"c{i:02d}p0.npy", mmap_mode="r")
    if x.dtype == np.int16:  # bf16 guardado como int16
        return (np.asarray(x).astype(np.int32) << 16).view(np.float32)
    return np.asarray(x, np.float32)


def rel(a: np.ndarray, b: np.ndarray) -> float:
    d = (a.astype(np.float64) - b).ravel()
    return float(np.sqrt(d @ d) / np.sqrt((b.astype(np.float64).ravel() ** 2).sum()))


def por_capa(trabajo: pathlib.Path, capas: int) -> list[dict]:
    """Error relativo por capa: residuo, attn y mlp de vllm y w4_16 contra w4_32 y
    la distancia vllm <-> w4_16."""
    filas = []
    for i in range(capas):
        r = {n: leer(trabajo, n, i) for n in ("w4_32", "w4_16", "vllm")}
        s = {n: dict(np.load(trabajo / n / f"sub_c{i:02d}.npz"))
             for n in ("w4_32", "w4_16", "vllm")}
        f = {"capa": i}
        for parte, x in [("res", r), ("attn", {n: s[n]["attn"] for n in s}),
                         ("mlp", {n: s[n]["mlp"] for n in s})]:
            f[f"{parte}_vllm"] = rel(x["vllm"], x["w4_32"])
            f[f"{parte}_w4_16"] = rel(x["w4_16"], x["w4_32"])
            f[f"{parte}_directa"] = rel(x["vllm"], x["w4_16"])
        filas.append(f)
    return filas


def kl_por_posicion(lp_verdad, lp_otro) -> np.ndarray:
    """KL(verdad || otro) por fila de log-probabilidades [n, V]."""
    return (np.exp(lp_verdad) * (lp_verdad - lp_otro)).sum(-1)


def pareado(d: np.ndarray, m: np.ndarray, bloque: int = BLOQUE):
    """Media de d [S, L] sobre m y error estandar entre bloques de ``bloque``
    posiciones (los que tienen alguna posicion de m)."""
    medias = []
    for s in range(d.shape[0]):
        for p0 in range(0, d.shape[1], bloque):
            mm = m[s, p0 : p0 + bloque]
            if mm.any():
                medias.append(d[s, p0 : p0 + bloque][mm].mean())
    v = np.array(medias)
    ee = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else float("nan")
    return float(d[m].mean()), float(ee), len(v), int(m.sum())


def kl_finales(ultimos: dict, logprobs, trozo: int = BLOQUE) -> dict:
    """KL por posicion [S, L] de cada par (verdad, otro) con verdad base32 y w4_32;
    ``logprobs(h)`` da log-softmax [n, V] de un trozo de residuo [n, ancho]."""
    S, L = next(iter(ultimos.values())).shape[:2]
    pares = [(v, o) for v in ("base32", "w4_32") for o in ("vllm", "w4_16")
             if v in ultimos and o in ultimos]
    kl = {p: np.zeros((S, L)) for p in pares}
    for s in range(S):
        for p0 in range(0, L, trozo):
            lp = {n: logprobs(h[s, p0 : p0 + trozo]) for n, h in ultimos.items()}
            for v, o in pares:
                kl[(v, o)][s, p0 : p0 + trozo] = kl_por_posicion(lp[v], lp[o])
    return kl


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--trabajo", default=str(TRABAJO))
    ap.add_argument("--mascara", default=str(DATOS / "calib.eval_resp.npy"))
    ap.add_argument("--despegue", type=float, default=1.05)
    ap.add_argument("--hilos", type=int, default=8)
    a = ap.parse_args()
    import torch

    torch.set_num_threads(a.hilos)
    sys.path.insert(0, str(AQUI))
    import referencia as ref

    trabajo = pathlib.Path(a.trabajo)
    modelo = ref.Modelo(DATOS / "q4-bf16", DATOS / "q4-fp8", "cpu", "fp32",
                        DATOS / "q4-ediciones" / "yanauto" / "edit_basis.safetensors")
    capas = modelo.cfg.num_hidden_layers
    print("capa\tres_vllm\tres_w4_16\tres_directa\tattn_vllm\tattn_w4_16\t"
          "attn_directa\tmlp_vllm\tmlp_w4_16\tmlp_directa")
    despega = None
    for f in por_capa(trabajo, capas):
        print("\t".join([str(f["capa"])] + [
            f"{f[f'{p}_{c}']:.5f}" for p in ("res", "attn", "mlp")
            for c in ("vllm", "w4_16", "directa")]), flush=True)
        if despega is None and f["res_vllm"] > a.despegue * f["res_w4_16"]:
            despega = f["capa"]
    print(f"primera capa con residuo de vllm > {a.despegue} x el de w4_16: {despega}")

    fin = modelo.final()
    ultimos = {n: leer(trabajo, n, capas - 1) for n in NOMBRES}

    def logprobs(h):
        with torch.no_grad():
            return fin(torch.from_numpy(np.ascontiguousarray(h))).float().log_softmax(
                -1).numpy().astype(np.float64)

    kl = kl_finales(ultimos, logprobs)
    S, L = next(iter(kl.values())).shape
    mascaras = {"todas": np.ones((S, L), bool)}
    if pathlib.Path(a.mascara).exists():
        mascaras["respuesta"] = np.load(a.mascara)[:S, :L].astype(bool)
    print("\nverdad\tposiciones\tKL(v||vllm)\tKL(v||w4_16)\tvllm-w4_16\tee_bloques\t"
          "bloques\tn")
    for v in ("base32", "w4_32"):
        for nm, m in mascaras.items():
            a_ = pareado(kl[(v, "vllm")], m)
            b_ = pareado(kl[(v, "w4_16")], m)
            d = pareado(kl[(v, "vllm")] - kl[(v, "w4_16")], m)
            print(f"{v}\t{nm}\t{a_[0]:.5f}\t{b_[0]:.5f}\t{d[0]:+.5f}\t{d[1]:.5f}\t"
                  f"{d[2]}\t{d[3]}")


if __name__ == "__main__":
    main()
