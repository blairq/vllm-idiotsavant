"""Estudio A8 sin correr el modelo: cresta medida, pesos reales, activaciones sinteticas.

Lo que se puede decir hoy, mientras `estudio_a8.py` (captura real) espera aprobacion:

1. analitico  Con la cresta medida en B7 (`datos/t/cresta.tsv`, real, Qwen4): el SQNR
              del int8 por fila es 10 log10(12 * 127^2 / c^2) = 52,9 - 20 log10(c) con
              c = max|x| / rms(x) de la fila (ruido de redondeo uniforme). Por familia,
              sin rotar y con la rotacion del plan, en p50 y p99 de las filas. La formula
              se contrasta con las sinteticas de 2 (columna `sqnr_formula`).
2. lineales   Pesos W4 servidos (`datos/q4-w4`, capas 3 y 37), activaciones SINTETICAS
              con la cresta por fila de esa capa y familia (lognormal entre p50 y p99
              medidos) en dos modelos de outlier: `canal` (4 canales fijos, signo fijo,
              como las activaciones masivas) y `token` (4 canales al azar por fila).
              Mismos esquemas que `estudio_a8.py`.
3. kv         Capas QSA 3, 19 y 39: una entrada sintetica (modelo `canal`, cresta de
              qkv_proj de esa capa) pasa por q/k/v_proj W4 reales, q_norm/k_norm reales y
              RoPE: la K y la V heredan la estructura de canales de los pesos reales, pero
              la atencion de tokens al azar es casi uniforme (no hay sumideros ni picos
              reales). Mismos esquemas de KV que `estudio_a8.py`, con sk44 entero.

Todo en CPU, solo pesos de 3 capas. Salida en datos/t/estudio_a8/: analitico.tsv,
sint_lineales.tsv, sint_kv.tsv.

    .venv/bin/python tools/idiotsavant/qwen4_looped/estudio_a8_sint.py
"""

import csv
import json
import math
import os
import pathlib
import statistics
import sys
import time

import torch

AQUI = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import cuant  # noqa: E402
import estudio_a8 as ea  # noqa: E402

CRESTA = ea.DATOS / "t" / "cresta.tsv"
N_FILAS = 2048
K_OUT = 4
SEMILLA = 8


def sqnr_formula(c: float) -> float:
    return 10 * math.log10(12 * 127**2 / c**2)


def leer_cresta() -> list[dict]:
    with open(CRESTA) as f:
        return [r for r in csv.DictReader(f, delimiter="\t") if r["experto"] == "-"]


# ------------------------------------------------------------------- 1. analitico


def analitico(filas_cresta) -> list[dict]:
    por_fam: dict[str, list] = {}
    for r in filas_cresta:
        if r["cresta_p50"]:
            por_fam.setdefault(r["familia"], []).append(r)
    out = []
    for fam, rs in sorted(por_fam.items()):
        def med(k, rs=rs):
            return statistics.median(float(r[k]) for r in rs)

        def peor(k, rs=rs):
            return max(float(r[k]) for r in rs)

        out.append({
            "familia": fam, "capas": len(rs), "dim": rs[0]["dim"],
            "bloque_rot": rs[0]["bloque"], "rotacion": rs[0]["rotacion"],
            "c_p50": round(med("cresta_p50"), 2), "c_p99": round(med("cresta_p99"), 2),
            "c_p99_peor": round(peor("cresta_p99"), 2),
            "had_p50": round(med("had_p50"), 2), "had_p99": round(med("had_p99"), 2),
            "had_p99_peor": round(peor("had_p99"), 2),
            "sqnr_token_p50": round(sqnr_formula(med("cresta_p50")), 1),
            "sqnr_token_p99": round(sqnr_formula(med("cresta_p99")), 1),
            "sqnr_token_peor": round(sqnr_formula(peor("cresta_p99")), 1),
            "sqnr_rot_p50": round(sqnr_formula(med("had_p50")), 1),
            "sqnr_rot_p99": round(sqnr_formula(med("had_p99")), 1),
            "sqnr_rot_peor": round(sqnr_formula(peor("had_p99")), 1),
        })
    return out


# ------------------------------------------------------------------- 2. lineales


def sintetica(n, c50, c99, modelo, filas=N_FILAS, gen=None):
    """Filas gaussianas con K_OUT outliers que dan cresta lognormal(c50, c99)."""
    sigma = max(math.log(c99 / c50), 1e-3) / 2.326
    c = torch.exp(math.log(c50) + sigma * torch.randn(filas, generator=gen))
    c = c.clamp(max=0.95 * math.sqrt(n / K_OUT))
    # A con max/rms = c cuando hay K_OUT canales de amplitud A sobre ruido unitario.
    A = c * torch.sqrt((n - K_OUT) / (n - c**2 * K_OUT))
    x = torch.randn(filas, n, generator=gen)
    if modelo == "canal":
        canales = torch.arange(K_OUT).repeat(filas, 1) * (n // K_OUT) + 7
        signo = torch.ones(filas, K_OUT)
    else:
        canales = torch.stack([torch.randperm(n, generator=gen)[:K_OUT]
                               for _ in range(filas)])
        signo = torch.randint(0, 2, (filas, K_OUT), generator=gen) * 2.0 - 1
    x.scatter_(1, canales, A[:, None] * signo)
    return x


def cresta_de(filas_cresta, capa, fam):
    for r in filas_cresta:
        if r["capa"] == str(capa) and r["familia"] == fam:
            return float(r["cresta_p50"]), float(r["cresta_p99"])
    raise KeyError((capa, fam))


def lineales(filas_cresta, dev) -> list[dict]:
    out = []
    casos = {
        3: ("full_attention", {
            "qkv_proj": (("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
                         "self_attn.q_proj"),
            "o_proj": (("self_attn.o_proj",), "self_attn.o_proj"),
            "down_proj_comp": (("mlp.shared_expert.down_proj",),
                               "mlp.shared_expert.down_proj"),
        }),
        37: ("linear_attention", {
            "in_proj_qkvz": (tuple(f"linear_attn.in_proj_{s}"
                                   for s in ("qkv", "z", "a", "b")),
                             "linear_attn.in_proj_qkv"),
            "out_proj": (("linear_attn.out_proj",), "linear_attn.out_proj"),
            "moe": (("mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj"),
                    "mlp.gate"),
        }),
    }
    for capa, (tipo, fams) in casos.items():
        t0 = time.time()
        w4 = ea.pesos_w4(capa, tipo)
        for fam, (nombres, rep) in fams.items():
            W = torch.cat([w4[n] for n in nombres], 0)
            if fam == "moe":
                W = torch.cat([W] + [w4["mlp.experts.gate_up_proj"][e]
                                     for e in range(8)], 0)
            n = W.shape[1]
            c50, c99 = cresta_de(filas_cresta, capa, fam)
            for modelo in ("canal", "token"):
                gen = torch.Generator().manual_seed(SEMILLA)
                xc = sintetica(n, c50, c99, modelo, gen=gen)
                xe = sintetica(n, c50, c99, modelo, gen=gen)
                cr = xe.abs().amax(-1) / xe.square().mean(-1).sqrt()
                plan = cuant.rotacion_de(rep)
                for nombre, fn, nota in ea.esquemas(fam, xc, n, W, plan):
                    xq = fn(xe)
                    err = ea.err_salida(dev, xe, xq, [(slice(None), W)])
                    out.append({
                        "capa": capa, "familia": fam, "modelo": modelo, "dim": n,
                        "c_p50_medida": c50, "c_p99_medida": c99,
                        "c_p50_sint": round(float(cr.median()), 2),
                        "esquema": nombre, "sqnr_db": round(ea.sqnr(xe, xq), 2),
                        "sqnr_formula_c_p50": round(sqnr_formula(float(cr.median())),
                                                    1) if nombre == "token" else "",
                        "err_salida": f"{err:.3e}",
                        "nota": nota,
                    })
            print(f"c{capa} {fam} n={n} c50={c50:.1f} c99={c99:.1f}", flush=True)
        print(f"capa {capa}: {time.time() - t0:.0f} s", flush=True)
        del w4
    return out


# ------------------------------------------------------------------- 3. KV


def _rope(cfg, L):
    from transformers.models.qwen4_moe import modeling_qwen4_moe as q4

    rot = q4.Qwen4MoeTextRotaryEmbedding(cfg)
    pos = torch.arange(L).view(1, 1, -1).expand(3, 1, -1)
    return rot(torch.empty(1, L, 0), pos)


def _norma(x, w, eps=1e-6):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * (1 + w)


def kv(filas_cresta) -> list[dict]:
    from safetensors import safe_open
    from transformers.models.qwen4_moe import modeling_qwen4_moe as q4

    cfg_d = json.loads((ea.DATOS / "q4-bf16" / "config.json").read_text())
    cfg = q4.Qwen4MoeTextConfig.from_dict(cfg_d.get("text_config", cfg_d))
    mapa = json.loads((ea.CKPT_W4 / "model.safetensors.index.json").read_text())
    mapa = mapa["weight_map"]
    L = N_FILAS
    cos, sin = _rope(cfg, L)
    out = []
    for capa in (3, 19, 39):
        t0 = time.time()
        w4 = ea.pesos_w4(capa, "full_attention")
        normas = {}
        for n in ("q_norm", "k_norm"):
            k = f"model.language_model.layers.{capa}.self_attn.{n}.weight"
            with safe_open(str(ea.CKPT_W4 / mapa[k]), "pt") as f:
                normas[n] = f.get_tensor(k).float()
        c50, c99 = cresta_de(filas_cresta, capa, "qkv_proj")
        gen = torch.Generator().manual_seed(SEMILLA + capa)

        def qkv(x):
            qg = (x @ w4["self_attn.q_proj"].T).view(1, L, 16, 512)
            qq, g = qg[..., :256], qg.reshape(1, L, -1)
            kk = (x @ w4["self_attn.k_proj"].T).view(1, L, 2, 256)
            vv = (x @ w4["self_attn.v_proj"].T).view(1, L, 2, 256)
            qq = _norma(qq, normas["q_norm"]).transpose(1, 2)
            kk = _norma(kk, normas["k_norm"]).transpose(1, 2)
            qq, kk = q4.apply_rotary_pos_emb(qq, kk, cos, sin)
            return qq, kk, vv.transpose(1, 2), g

        qc, kc, _, _ = qkv(sintetica(2048, c50, c99, "canal", L, gen))
        q, k, v, g = qkv(sintetica(2048, c50, c99, "canal", L, gen))
        filas: list[dict] = []
        ea.comparar_kv(capa, q, k, v, None, qc, kc, g, w4["self_attn.o_proj"], filas)
        ck = (k.abs().amax(-1) / k.square().mean(-1).sqrt()).flatten()
        cv = (v.abs().amax(-1) / v.square().mean(-1).sqrt()).flatten()
        for r in filas:
            r["cresta_k_p50_p99"] = f"{ck.median():.2f}/{ck.quantile(0.99):.2f}"
            r["cresta_v_p50_p99"] = f"{cv.median():.2f}/{cv.quantile(0.99):.2f}"
        out += filas
        print(f"KV c{capa}: {time.time() - t0:.0f} s", flush=True)
        del w4
    return out


def main() -> None:
    torch.set_num_threads(max(1, (os.cpu_count() or 2) - 2))
    ea.SALIDA.mkdir(parents=True, exist_ok=True)
    fc = leer_cresta()
    ea.escribir(ea.SALIDA / "analitico.tsv", analitico(fc))
    print("analitico listo", flush=True)
    dev = torch.device("cpu")
    ea.escribir(ea.SALIDA / "sint_lineales.tsv", lineales(fc, dev))
    ea.escribir(ea.SALIDA / "sint_kv.tsv", kv(fc))
    print(f"listo: {ea.SALIDA}", flush=True)


if __name__ == "__main__":
    main()
