"""Arma la calibracion mezclada de Qwen4 y sus dos sets de evaluacion, reproducible.

Fuentes (todas con revision y semilla fijas; la ficha anota de donde salio cada fila):

  27B       las 256 ventanas de calib_256x4096.npy del idiotSavant del 27B (se
            distribuye en el repo: no se puede rearmar desde datos publicos),
            re-renderizadas con la plantilla de Qwen4 (calibracion_q4.de_27b). Se
            apartan --apartar-27b (con semilla) para evaluar; el resto calibra.
  nebius    nebius/SWE-rebench-openhands-trajectories en --rev-nebius, armadas como
            datos/calib.npy (256 + 16, semilla 1234, 4096 tokens): se comprueba que
            den esos archivos byte a byte (--sha-nebius) y se usan las primeras
            --n-nebius, con los ultimos --largo tokens.
  charla    mlabonne/open-perfectblend en --rev-charla: conversaciones en orden de
            una permutacion con semilla, cada una con la plantilla de Qwen4, pegadas
            hasta llenar una ventana (se queda la cola). Las de evaluacion siguen en
            la misma permutacion: no comparten conversaciones con las de calibracion.

Salidas en --salida (directorio):

  calib.npy             int32 [240 + 96 + 32, L]: 27B, nebius, charla, en ese orden
  eval_27b.npy          las apartadas del 27B
  eval_charla.npy       las de charla de evaluacion
  eval_*_resp.npy, eval_*_resp_texto.npy   sus mascaras de respuesta
  ficha.json            revisiones, semillas, filas de cada fuente, sha256 de las
                        entradas (archivo del 27B, parquets, tokenizer) y salidas

Las descargas son de HF con telemetria apagada y sin datos personales.

    .venv/bin/python tools/idiotsavant/qwen4_looped/mezcla_calib_q4.py \\
        --tokenizer datos/q4-tok-oficial --de-27b ruta/calib_256x4096.npy \\
        --salida datos/mezcla
"""

import argparse
import json
import os
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import calibracion_q4 as cq  # noqa: E402
import mascara_respuesta_q4 as mr  # noqa: E402

SHA_27B = "6350cc69b93724318e53863514393dca2d62968533fc449b6a49cbe8a494eb67"
SHA_NEBIUS = (
    "17d53e3eaadc05f96823c50e7dd1b5e27063712edb4bab5607d192a278a8d124",  # calib.npy
    "7d72cc64bf6d1a677a47ed4bb2ec7fe882526660df6a89a355531d35bd70bd10",  # .eval.npy
)
CHARLA = "mlabonne/open-perfectblend"
REV_CHARLA = "af60f3c18201652a83a93f46fcfee1b646ba3df7"
ROLES = {"system": "system", "human": "user", "gpt": "assistant"}


def sha_array(a: np.ndarray) -> str:
    """sha256 del .npy que escribe np.save (el encabezado es determinista)."""
    import hashlib
    import io

    b = io.BytesIO()
    np.save(b, a)
    return hashlib.sha256(b.getvalue()).hexdigest()


def del_27b(tok, ruta: str, largo: int, apartar: int, semilla: int, sha: str):
    if sha and cq.sha256(ruta) != sha:
        raise SystemExit(f"{ruta}: sha256 distinto de {sha}")
    crudo = np.load(ruta)
    filas = [cq.de_27b(tok, v, {}) for v in crudo]
    corta = min(len(f) for f in filas)
    if corta < largo:
        raise SystemExit(f"27B: la ventana mas corta tiene {corta} < {largo} tokens")
    arr = np.stack([np.asarray(f[-largo:], np.int32) for f in filas])
    ev = np.sort(np.random.default_rng(semilla).choice(len(arr), apartar, False))
    ca = np.setdiff1d(np.arange(len(arr)), ev)
    return arr[ca], arr[ev], {"calib": ca.tolist(), "eval": ev.tolist(),
                              "largos": [len(f) for f in filas]}


def de_nebius(tok, rev: str, largo: int, n: int, shas, cache: str | None):
    parquet = cq.parquet_nebius(rev, cache)
    filas: list = []
    arr, info = cq.juntar(cq.desde_hf(4096, 1234, parquet, filas), tok, {}, 272, 4096)
    calib, ev = cq.partir(arr, 16)
    hechos = (sha_array(calib), sha_array(ev))
    if shas and hechos != tuple(shas):
        raise SystemExit(f"nebius no da datos/calib.npy byte a byte: {hechos}")
    usadas = [filas[k] for k in info["usadas"]]
    return calib[:n, -largo:], {
        "revision": rev, "parquet_sha256": cq.sha256(parquet), "semilla": 1234,
        "sha256_256_16": hechos, "filas": usadas[:n], "eval_filas": usadas[256:]}


def mensajes_charla(conv) -> list[dict] | None:
    msgs = []
    for t in conv:
        rol = ROLES.get(t["from"])
        if rol is None or not t["value"]:
            return None
        msgs.append({"role": rol, "content": t["value"]})
    if not msgs or msgs[-1]["role"] != "assistant":
        return None
    return msgs


def de_charla(tok, rev: str, largo: int, n: int, n_eval: int, semilla: int,
              cache: str | None):
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    raiz = pathlib.Path(snapshot_download(CHARLA, repo_type="dataset", revision=rev,
                                          cache_dir=cache))
    partes = sorted(raiz.glob("data/*.parquet"))
    tam = [pq.ParquetFile(p).metadata.num_rows for p in partes]
    ini = np.cumsum([0] + tam)
    orden = np.random.default_rng(semilla).permutation(int(ini[-1]))
    ventanas, fuentes, acum, ids = [], [], [], []
    tablas: dict = {}
    for g in orden.tolist():
        if len(ventanas) >= n + n_eval:
            break
        p = int(np.searchsorted(ini, g, side="right") - 1)
        if p not in tablas:
            tablas[p] = pq.read_table(partes[p], columns=["conversations"])
        conv = tablas[p].column(0)[g - int(ini[p])].as_py()
        msgs = mensajes_charla(conv)
        if msgs is None:
            continue
        ids += cq.tokenizar(tok, msgs, None, {})
        acum.append((partes[p].name, g - int(ini[p])))
        if len(ids) >= largo:
            ventanas.append(np.asarray(ids[-largo:], np.int32))
            fuentes.append(acum)
            ids, acum = [], []
    arr = np.stack(ventanas)
    return arr[:n], arr[n:], {
        "revision": rev, "semilla": semilla,
        "parquets": {p.name: cq.sha256(p) for p in partes},
        "filas": fuentes[:n], "eval_filas": fuentes[n:]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tokenizer", required=True, help="tokenizer oficial de Qwen4")
    ap.add_argument("--de-27b", required=True, help="calib_256x4096.npy del 27B")
    ap.add_argument("--sha-27b", default=SHA_27B)
    ap.add_argument("--apartar-27b", type=int, default=16)
    ap.add_argument("--semilla-27b", type=int, default=0)
    ap.add_argument("--rev-nebius", default=cq.REVISION)
    ap.add_argument("--n-nebius", type=int, default=96)
    ap.add_argument("--sin-comprobar-nebius", action="store_true",
                    help="no exigir que de datos/calib.npy byte a byte")
    ap.add_argument("--rev-charla", default=REV_CHARLA)
    ap.add_argument("--n-charla", type=int, default=32)
    ap.add_argument("--eval-charla", type=int, default=16)
    ap.add_argument("--semilla-charla", type=int, default=0)
    ap.add_argument("--largo", type=int, default=4080)
    ap.add_argument("--cache", default=None, help="cache_dir de huggingface_hub")
    ap.add_argument("--salida", required=True)
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.tokenizer, trust_remote_code=True)
    c27, e27, f27 = del_27b(tok, a.de_27b, a.largo, a.apartar_27b, a.semilla_27b,
                            a.sha_27b)
    cneb, fneb = de_nebius(tok, a.rev_nebius, a.largo, a.n_nebius,
                           None if a.sin_comprobar_nebius else SHA_NEBIUS, a.cache)
    cch, ech, fch = de_charla(tok, a.rev_charla, a.largo, a.n_charla, a.eval_charla,
                              a.semilla_charla, a.cache)
    d = pathlib.Path(a.salida)
    d.mkdir(parents=True, exist_ok=True)
    salidas = {"calib.npy": np.concatenate([c27, cneb, cch]),
               "eval_27b.npy": e27, "eval_charla.npy": ech}
    t = mr.ids_especiales(a.tokenizer)
    for nombre in ("eval_27b", "eval_charla"):
        incl, texto, _ = mr.mascaras(salidas[nombre + ".npy"], t)
        salidas[nombre + "_resp.npy"] = incl
        salidas[nombre + "_resp_texto.npy"] = texto
    for nombre, arr in salidas.items():
        np.save(d / nombre, arr)
    tok_dir = pathlib.Path(a.tokenizer)
    ficha = {
        "argumentos": vars(a),
        "bloques": {"27b": [0, len(c27)], "nebius": [len(c27), len(c27) + len(cneb)],
                    "charla": [len(c27) + len(cneb), len(salidas["calib.npy"])]},
        "27b": f27 | {"sha256": cq.sha256(a.de_27b)},
        "nebius": fneb,
        "charla": fch,
        "tokenizer_sha256": {p.name: cq.sha256(p) for p in sorted(tok_dir.iterdir())
                             if p.is_file()},
        "sha256": {n: cq.sha256(d / n) for n in salidas},
    }
    (d / "ficha.json").write_text(json.dumps(ficha, indent=1))
    print({n: list(v.shape) for n, v in salidas.items()}, "->", d)


if __name__ == "__main__":
    main()
