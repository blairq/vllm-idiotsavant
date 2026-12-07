"""Bytes de cada familia del checkpoint W4 por placa, hoy y en int8, y el costo en KV.

Lee solo las cabeceras de los safetensors de --checkpoint (sin cargar pesos). Por
familia de `simular_w4a8.MIXTA` (y lm_head, embedding, PLE, HC): bytes en disco
(peso empaquetado + escalas), por placa con --tp placas (todas se parten entre las
placas salvo las de `REPLICADAS`, una suposicion a verificar contra el cargador), y
en int8 por fila (1 byte por peso + una escala por fila). Con --por-capa, una fila
por (familia, capa). Los tokens de KV por GiB salen de la config: K y V bf16 de las
capas de atencion completa, cabezas KV repartidas entre las placas, mas la cache
del indexer.

    .venv/bin/python tools/idiotsavant/qwen4_looped/presupuesto_q4.py \\
        --checkpoint ../datos/q4-w4 [--tp 2] [--por-capa] [--tabla ...tsv]
"""

import argparse
import json
import pathlib
import re
import struct

TAM = {"BF16": 2, "F16": 2, "F32": 4, "I32": 4, "I8": 1, "U8": 1, "F8_E4M3": 1,
       "I64": 8}
GIB = 1024**3
FAMILIAS = (
    ("ple", r"\.ple\.ple_embedding\."),
    ("exp_gate_up", r"\.mlp\.experts\.\d+\.(gate|up)_proj\."),
    ("exp_down", r"\.mlp\.experts\.\d+\.down_proj\."),
    ("compartido", r"\.mlp\.shared_expert\.(gate|up|down)_proj\."),
    ("router", r"\.mlp\.(gate|shared_expert_gate)\."),
    ("in_proj", r"\.linear_attn\.in_proj_"),
    ("out_proj", r"\.linear_attn\.out_proj\."),
    ("index_qk", r"\.index_qk_proj\."),
    ("qkv", r"\.self_attn\.[qkv]_proj\."),
    ("o_proj", r"\.self_attn\.o_proj\."),
    ("hc", r"hyper_connection"),
    ("lm_head", r"^lm_head\."),
    ("embed", r"embed_tokens"),
    ("vision", r"visual|vision"),
)
# Sin partir entre placas (suposicion: el indexer tiene una cabeza KV).
REPLICADAS = ("index_qk",)
W4 = ("in_proj", "out_proj", "qkv", "index_qk", "o_proj", "compartido",
      "exp_gate_up", "exp_down")


def familia(clave: str) -> str:
    for fam, patron in FAMILIAS:
        if re.search(patron, clave):
            return fam
    return "otro"


def cabeceras(d: pathlib.Path):
    for p in sorted(d.glob("*.safetensors")):
        with open(p, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            h = json.loads(f.read(n))
        for k, v in h.items():
            if k != "__metadata__":
                yield k, v


def contar(d: pathlib.Path) -> dict:
    """{(familia, capa): {"bytes": ..., "pesos": ..., "filas": ...}}; capa -1 fuera
    de las capas. `pesos` cuenta los pesos (8 por int32 empaquetado en las W4)."""
    out: dict = {}
    for k, v in cabeceras(d):
        n = 1
        for s in v["shape"]:
            n *= s
        m = re.search(r"\.layers\.(\d+)\.", k)
        clave = (familia(k), int(m.group(1)) if m else -1)
        c = out.setdefault(clave, {"bytes": 0, "pesos": 0, "filas": 0})
        c["bytes"] += n * TAM[v["dtype"]]
        if k.endswith(".weight_packed"):
            c["pesos"] += n * 8
            c["filas"] += v["shape"][0]
        elif k.endswith(".weight") and v["dtype"] in ("BF16", "F16"):
            c["pesos"] += n
            c["filas"] += v["shape"][0] if len(v["shape"]) > 1 else 1
    return out


def kv_tokens_por_gib(cfg: dict, tp: int) -> dict:
    t = cfg.get("text_config", cfg)
    capas = sum(x == "full_attention" or x == "indexed_attention"
                for x in t["layer_types"])
    kv = max(t["num_key_value_heads"] // tp, 1)
    por_token = capas * 2 * kv * t["head_dim"] * 2
    ix = t.get("indexer_head_dim", 0) * t.get("indexer_kv_heads", 0)
    ix_token = capas * ix * 2 / max(t.get("indexer_compress_ratio", 1), 1)
    return {"capas": capas, "kv_bytes": por_token, "indexer_bytes": ix_token,
            "tokens_por_gib": GIB / (por_token + ix_token),
            "tokens_por_gib_sin_indexer": GIB / por_token}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--por-capa", action="store_true")
    ap.add_argument("--tabla", default="")
    a = ap.parse_args(argv)
    d = pathlib.Path(a.checkpoint)
    c = contar(d)
    fams: dict = {}
    for (fam, capa), v in c.items():
        f = fams.setdefault(fam, {"bytes": 0, "pesos": 0, "filas": 0})
        for k in f:
            f[k] += v[k]
    filas = []
    for fam, v in sorted(fams.items(), key=lambda x: -x[1]["bytes"]):
        partes = 1 if fam in REPLICADAS else a.tp
        hoy = v["bytes"] / partes / GIB
        int8 = (v["pesos"] + 2 * v["filas"]) / partes / GIB if fam in W4 + (
            "lm_head",) else float("nan")
        filas.append({"familia": fam, "capa": "todas", "gib_placa": hoy,
                      "gib_placa_int8": int8, "extra_int8": int8 - hoy})
        if a.por_capa and fam in W4:
            for (f2, capa), w in sorted(c.items()):
                if f2 == fam and capa >= 0:
                    h = w["bytes"] / partes / GIB
                    i8 = (w["pesos"] + 2 * w["filas"]) / partes / GIB
                    filas.append({"familia": fam, "capa": capa, "gib_placa": h,
                                  "gib_placa_int8": i8, "extra_int8": i8 - h})
    print("familia\tcapa\tGiB_placa\tGiB_placa_int8\textra_int8")
    for f in filas:
        print(f"{f['familia']}\t{f['capa']}\t{f['gib_placa']:.4f}\t"
              f"{f['gib_placa_int8']:.4f}\t{f['extra_int8']:+.4f}")
    cfg = json.loads((d / "config.json").read_text())
    kv = kv_tokens_por_gib(cfg, a.tp)
    print(f"\nKV por placa (bf16, tp={a.tp}): {kv['capas']} capas de atencion, "
          f"{kv['kv_bytes']} B/token de K y V + {kv['indexer_bytes']:.0f} del "
          f"indexer -> {kv['tokens_por_gib']:.0f} tokens por GiB "
          f"({kv['tokens_por_gib_sin_indexer']:.0f} sin el indexer)")
    if a.tabla:
        with open(a.tabla, "w") as fh:
            fh.write("familia\tcapa\tgib_placa\tgib_placa_int8\textra_int8\n")
            for f in filas:
                fh.write(f"{f['familia']}\t{f['capa']}\t{f['gib_placa']:.6f}\t"
                         f"{f['gib_placa_int8']:.6f}\t{f['extra_int8']:.6f}\n")


if __name__ == "__main__":
    main()
