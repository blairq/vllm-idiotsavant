"""Error de los pesos W4 de dos checkpoints de cuantizar_q4.py, familia por familia.

Lee solo los `informe_q4.json` (sin GPU, sin pesos): por capa y lineal el error
relativo del peso (`error_pesos`, ||W - Wq|| / ||W||; con rotacion se mide en la base
rotada, que no cambia la norma) y el de la salida sobre las ventanas apartadas de la
calibracion (`error_salida`, solo los pesos: entradas sin int8), y de los expertos la
mediana sobre los 256. Escribe una fila por (capa, lineal) con los dos y su razon B/A,
y resume por familia (mediana de la razon, cuantas capas mejoran).

    .venv/bin/python tools/idiotsavant/qwen4_looped/informes_q4.py \\
        --a ../datos/q4-w4 --b ../datos/q4-w4r --tabla ../datos/t/sim/informes.tsv
"""

import argparse
import json
import pathlib
import statistics

FAMILIA = {
    "linear_attn.in_proj_qkv": "in_proj",
    "linear_attn.in_proj_z": "in_proj",
    "linear_attn.in_proj_a": "in_proj",
    "linear_attn.in_proj_b": "in_proj",
    "linear_attn.out_proj": "out_proj",
    "self_attn.q_proj": "qkv",
    "self_attn.k_proj": "qkv",
    "self_attn.v_proj": "qkv",
    "self_attn.o_proj": "o_proj",
    "self_attn.indexer.index_qk_proj": "index_qk",
    "mlp.shared_expert.gate_proj": "compartido",
    "mlp.shared_expert.up_proj": "compartido",
    "mlp.shared_expert.down_proj": "compartido",
    "mlp.experts.gate_up_proj": "exp_gate_up",
    "mlp.experts.down_proj": "exp_down",
}
COLUMNAS = ["capa", "lineal", "familia", "pesos_a", "pesos_b", "pesos_razon",
            "salida_a", "salida_b", "salida_razon", "expertos_pesos_med_a",
            "expertos_pesos_med_b"]


def filas(a: dict, b: dict) -> list[dict]:
    out = []
    for capa in sorted(a, key=int):
        ia, ib = a[capa], b[capa]
        for lineal, fam in FAMILIA.items():
            if lineal not in ia["error_pesos"]:
                continue
            f = {"capa": int(capa), "lineal": lineal, "familia": fam}
            for k, clave in (("pesos", "error_pesos"), ("salida", "error_salida")):
                va, vb = ia[clave][lineal], ib[clave][lineal]
                f.update({f"{k}_a": va, f"{k}_b": vb, f"{k}_razon": vb / va})
            if lineal in ia.get("expertos", {}):
                for lado, inf in (("a", ia), ("b", ib)):
                    ew = inf["expertos"][lineal]["error_pesos"]
                    f[f"expertos_pesos_med_{lado}"] = statistics.median(ew)
            out.append(f)
    return out


def resumen(fs: list[dict]) -> list[str]:
    lineas = []
    for fam in dict.fromkeys(FAMILIA.values()):
        g = [f for f in fs if f["familia"] == fam]
        if not g:
            continue
        rp = statistics.median(f["pesos_razon"] for f in g)
        rs = [f["salida_razon"] for f in g]
        mejora = sum(r < 1 for r in rs)
        lineas.append(
            f"{fam:12s} n={len(g):3d}  peso B/A mediana {rp:.3f}  salida B/A "
            f"mediana {statistics.median(rs):.3f} (min {min(rs):.3f}, max "
            f"{max(rs):.3f}), mejora en {mejora}/{len(g)}"
        )
    return lineas


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--a", required=True, help="checkpoint A (p. ej. sin rotar)")
    ap.add_argument("--b", required=True, help="checkpoint B (p. ej. rotado)")
    ap.add_argument("--tabla", default="", help="TSV de salida")
    a = ap.parse_args(argv)
    ia = json.loads((pathlib.Path(a.a) / "informe_q4.json").read_text())
    ib = json.loads((pathlib.Path(a.b) / "informe_q4.json").read_text())
    if sorted(ia) != sorted(ib):
        raise SystemExit("los dos informes no tienen las mismas capas")
    fs = filas(ia, ib)
    print(f"A = {a.a}, B = {a.b}; {len(fs)} lineales")
    print("\n".join(resumen(fs)))
    if a.tabla:
        with open(a.tabla, "w") as fh:
            fh.write("\t".join(COLUMNAS) + "\n")
            for f in fs:
                fh.write("\t".join(
                    f"{f[c]:.6g}" if isinstance(f.get(c), float) else str(f.get(c, ""))
                    for c in COLUMNAS) + "\n")
        print(f"tabla: {a.tabla}")


if __name__ == "__main__":
    main()
