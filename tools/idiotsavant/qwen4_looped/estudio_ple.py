"""Estudio de la tabla de n-gramas (PLE) del Qwen4 con lo que ya hay en disco, en CPU.

Sin placa y sin correr el modelo: solo la tabla y los ids de token.

    filas    los ids de fila de 2 y 3-gramas de cada conjunto de evaluacion (la
             cuenta de `Qwen4MoeTextNGramEmbedding`, con el corte por EOS): filas
             distintas por cabeza, n-gramas distintos y choques (n-gramas
             distintos en la misma fila), y cuantas caen en la parte de la tabla
             que esta en BF16 en disco.
    bytes    distribucion de los bytes F8_E4M3 de la tabla servida (ceros, subnormales,
             saturados, exponentes) en una muestra de filas al azar de toda la tabla y
             en las filas que tocan las ventanas de evaluacion.
    error    donde hay filas BF16 oficiales en disco (los trozos que trae
             q4-bf16/model-00011): error por fila y por elemento del FP8 servido, y el
             de int8 por fila y de int8 por fila rotada (Hadamard 128 con signos) sobre
             las mismas filas, medidos.

    Q=tools/idiotsavant/qwen4_looped/estudio_ple.py
    D=../datos
    Q4_MEMORIA=8G .venv/bin/python $Q --fp8 $D/q4-fp8 --bf16 $D/q4-bf16 \\
        --ventanas $D/calib.eval.npy $D/mezcla/eval_27b.npy $D/mezcla/eval_charla.npy \\
        --salida $D/t/estudio_ple.json --fondo
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cuant  # noqa: E402
import referencia  # noqa: E402

TANDA = 1 << 17


def disposicion(d: str) -> dict:
    """Multiplicadores, primos y desplazamientos de la capa PLE, de sus buffers en
    disco, y el eos del config."""
    P = referencia.Pesos(d)
    base = P.claves("")
    pref = next(k for k in base if k.endswith("ple.ple_embedding.layer_multipliers"))
    pref = pref[: -len("layer_multipliers")]
    out = {k: P.get(pref + k).numpy().astype(np.int64)
           for k in ("layer_multipliers", "ngram_heads_vocab_sizes",
                     "ngram_heads_offsets")}
    with open(os.path.join(d, "config.json")) as f:
        cfg = json.load(f)
    cfg = cfg.get("text_config", cfg)
    eos = cfg["eos_token_id"]
    out["eos"] = int(eos[0] if isinstance(eos, list) else eos)
    out["ngram_size"] = int(cfg["ngram_size"])
    out["heads_per_ngram"] = int(cfg["heads_per_ngram"])
    return out


def corridos(ids: np.ndarray, n: int, eos: int) -> list[np.ndarray]:
    """ids corridos 0..n-1 posiciones con EOS antes del principio y despues de cada
    EOS (como `_shift_right_ignore_eos`, sin cache: el contexto previo es EOS)."""
    B, L = ids.shape
    pos = np.arange(L)
    ult = np.maximum.accumulate(np.where(ids == eos, pos, -1), axis=1)
    previo = np.concatenate([np.full((B, 1), -1), ult[:, :-1]], axis=1)
    en_seg = pos[None] - (previo + 1)
    out = [ids]
    for s in range(1, n):
        src = np.take_along_axis(ids, np.clip(pos - s, 0, None)[None].repeat(B, 0), 1)
        out.append(np.where(en_seg >= s, src, eos))
    return out


def ids_ngram(ids: np.ndarray, disp: dict) -> np.ndarray:
    """Las filas [B, L, H] que lee cada token (H = (n-1) * cabezas por n-grama)."""
    ids = np.asarray(ids, np.int64)
    n, hpn = disp["ngram_size"], disp["heads_per_ngram"]
    m = disp["layer_multipliers"]
    sh = corridos(ids, n, disp["eos"])
    bloques = []
    with np.errstate(over="ignore"):
        for g in range(2, n + 1):
            x = sh[0] * m[0]
            for p in range(1, g):
                x = np.bitwise_xor(x, sh[p] * m[p])
            sl = slice((g - 2) * hpn, (g - 1) * hpn)
            primos = disp["ngram_heads_vocab_sizes"][sl]
            desde = disp["ngram_heads_offsets"][sl]
            bloques.append(np.remainder(x[..., None], primos) + desde)
    return np.concatenate(bloques, -1)


def ngramas(ids: np.ndarray, disp: dict) -> list[np.ndarray]:
    """Los n-gramas [B*L, g] (tokens, con EOS de relleno) de g = 2..n."""
    sh = corridos(np.asarray(ids, np.int64), disp["ngram_size"], disp["eos"])
    return [np.stack([s.reshape(-1) for s in sh[:g]], 1)
            for g in range(2, disp["ngram_size"] + 1)]


def choques(filas: np.ndarray, grams: np.ndarray) -> tuple[int, int, int]:
    """(n-gramas distintos, filas distintas, filas con mas de un n-grama distinto)
    en una cabeza: filas [N], grams [N, g]."""
    par = np.unique(np.concatenate([filas[:, None], grams], 1), axis=0)
    f, cuenta = np.unique(par[:, 0], return_counts=True)
    return len(np.unique(grams, axis=0)), len(f), int((cuenta > 1).sum())


def bytes_e4m3(b: np.ndarray) -> dict:
    """Cuentas de los bytes F8_E4M3: ceros, subnormales, saturados (+-448), NaN e
    histograma del exponente (0..15)."""
    b = np.asarray(b, np.uint8).reshape(-1)
    exp, man = (b >> 3) & 0xF, b & 7
    mag = b & 0x7F
    return {
        "n": int(b.size),
        "cero": int((mag == 0).sum()),
        "subnormal": int(((exp == 0) & (man != 0)).sum()),
        "saturado": int((mag == 0x7E).sum()),
        "nan": int((mag == 0x7F).sum()),
        "exponente": np.bincount(exp, minlength=16).tolist(),
    }


def sumar(a: dict | None, b: dict) -> dict:
    if a is None:
        return b
    return {k: (np.add(a[k], b[k]).tolist() if isinstance(a[k], list) else a[k] + b[k])
            for k in a}


def int8_fila(x: torch.Tensor) -> torch.Tensor:
    """RTN int8 por fila (escala max/127) y de vuelta a fp32."""
    s = x.abs().amax(-1, keepdim=True).clamp_min(1e-30) / 127
    return (x / s).round().clamp(-127, 127) * s


def int8_fila_rotada(x: torch.Tensor, sg: torch.Tensor) -> torch.Tensor:
    """int8 por fila de x R (R = signos por Hadamard), de vuelta: (q R^T)."""
    return cuant.desrotar(int8_fila(cuant.rotar(x, x.shape[-1], sg)), x.shape[-1], sg)


def fp8_global(x: torch.Tensor, escala: float) -> torch.Tensor:
    """RTN a F8_E4M3 con la escala global (como el checkpoint FP8), de vuelta."""
    return (x / escala).to(torch.float8_e4m3fn).float() * escala


class Errores:
    """Acumula, por variante, el error relativo por fila y la suma de cuadrados."""

    def __init__(self):
        self.por_fila: dict[str, list] = {}
        self.d2: dict[str, float] = {}
        self.r2 = 0.0

    def agregar(self, ref: torch.Tensor, variantes: dict[str, torch.Tensor]) -> None:
        nr = ref.norm(dim=-1)
        self.r2 += float((nr.double() ** 2).sum())
        vivas = nr > 0
        for k, v in variantes.items():
            d = (v - ref).norm(dim=-1)
            self.d2[k] = self.d2.get(k, 0.0) + float((d.double() ** 2).sum())
            self.por_fila.setdefault(k, []).append((d[vivas] / nr[vivas]).numpy())

    def resumen(self) -> dict:
        out = {}
        for k, v in self.por_fila.items():
            r = np.concatenate(v)
            out[k] = {
                "rel_total": (self.d2[k] / self.r2) ** 0.5,
                "rel_fila_mediana": float(np.median(r)),
                "rel_fila_p99": float(np.quantile(r, 0.99)),
                "rel_fila_max": float(r.max()),
                "filas": int(r.size),
            }
        return out


def tabla(d: str) -> tuple[referencia.Tabla, list[int]]:
    """La tabla PLE con los trozos que estan en disco y sus numeros de trozo."""
    P = referencia.Pesos(d)
    trozos = []
    for k in P.mapa:
        m = re.search(r"ngram_embedding\.shard_(\d+)\.weight$", k)
        if m and os.path.exists(os.path.join(d, P.mapa[k])):
            trozos.append((int(m.group(1)), k))
    trozos.sort()
    escala = 1.0
    ks = [k for k in P.mapa if k.endswith("ngram_embedding.weight_scale")]
    if ks:
        escala = float(P.get(ks[0]).float().reshape(-1)[0])
    return (referencia.Tabla([(P.ruta(k), k) for _, k in trozos], escala),
            [n for n, _ in trozos])


def crudos(t: referencia.Tabla, filas: np.ndarray) -> np.ndarray:
    """Los bytes de esas filas (tabla F8), sin pasar a fp32."""
    filas = np.sort(np.asarray(filas, np.int64))
    out = np.empty((len(filas), t.dim), np.uint8)
    parte = np.searchsorted(t.ini, filas, side="right") - 1
    for p in np.unique(parte):
        sel = np.nonzero(parte == p)[0]
        ruta, _, ini, forma = t.mm[p]
        mm = np.memmap(ruta, np.uint8, "r", ini, forma)
        out[sel] = mm[filas[sel] - t.ini[p]]
        del mm
    return out


def por_tandas(filas: np.ndarray):
    for i in range(0, len(filas), TANDA):
        yield filas[i : i + TANDA]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fp8", required=True)
    ap.add_argument("--bf16", required=True)
    ap.add_argument("--ventanas", nargs="+", required=True)
    ap.add_argument("--muestra", type=int, default=2_000_000,
                    help="filas al azar de la tabla entera (bytes) y de la parte BF16")
    ap.add_argument("--salida", required=True)
    ap.add_argument("--fondo", action="store_true")
    ap.add_argument("--exigir-limpio", action="store_true")
    a = ap.parse_args()
    import llaves_q4
    import panel_q4

    registro = pathlib.Path(a.salida).parent / "avance_estudio_ple.log"
    if a.fondo:
        panel_q4.al_fondo(registro)
    panel = panel_q4.Panel("estudio-ple", registro)
    try:
        llaves_q4.revisar_codigo(panel, a.exigir_limpio)
        torch.set_grad_enabled(False)
        panel.anotar(f"ok RAM del host al empezar: {referencia_ram()}")
        _estudiar(a, panel)
    except BaseException as e:
        panel.anotar(f"MAL {type(e).__name__}: {e}")
        raise
    finally:
        panel.cerrar()


def referencia_ram() -> str:
    import resource

    return f"pico {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.2f} GiB"


def _estudiar(a, panel) -> None:
    res: dict = {"args": vars(a) | {"fondo": False}}
    disp = disposicion(a.bf16)
    t8, trozos8 = tabla(a.fp8)
    t16, trozos16 = tabla(a.bf16)
    if trozos8 != list(range(len(trozos8))):
        raise SystemExit(f"la tabla FP8 no esta entera: {len(trozos8)} trozos")
    por_trozo = int(t8.mm[0][3][0])
    ini16 = trozos16[0] * por_trozo
    if trozos16 != list(range(trozos16[0], trozos16[0] + len(trozos16))):
        raise SystemExit(f"trozos BF16 salteados: {trozos16}")
    fin16 = ini16 + t16.filas_total
    primos, desde = disp["ngram_heads_vocab_sizes"], disp["ngram_heads_offsets"]
    total = int(desde[-1] + primos[-1])
    res["tabla"] = {
        "fp8_forma": [t8.filas_total, t8.dim], "fp8_tipo": t8.tipo,
        "escala": float(t8.escala), "trozos": len(trozos8),
        "filas_por_trozo": por_trozo,
        "filas_usadas": total, "relleno": t8.filas_total - total,
        "bf16_trozos": [trozos16[0], trozos16[-1]], "bf16_filas": [ini16, fin16],
        "cabezas": [{"primo": int(p), "desde": int(o)}
                    for p, o in zip(primos, desde, strict=True)],
        "multiplicadores": disp["layer_multipliers"].tolist(), "eos": disp["eos"],
    }
    cab16 = [h for h in range(len(primos)) if desde[h] + primos[h] > ini16]
    panel.anotar(f"ok tabla FP8 {t8.filas_total}x{t8.dim} {t8.tipo} escala "
                 f"{t8.escala:.6g}, {total} filas de {len(primos)} cabezas; BF16 en "
                 f"disco filas {ini16}.."
                 f"{fin16 - 1} (trozos {trozos16[0]}-{trozos16[-1]}, cabezas {cab16})")

    panel.etapa("filas", None)
    tocadas, res["conjuntos"] = [], {}
    for ruta in a.ventanas:
        ids = np.load(ruta)
        f = ids_ngram(ids, disp)
        gr = ngramas(ids, disp)
        H, hpn = f.shape[-1], disp["heads_per_ngram"]  # noqa: N806
        plano = f.reshape(-1, H)
        por_cab = []
        for h in range(H):
            g = gr[h // hpn]
            n_g, n_f, chocan = choques(plano[:, h], g)
            por_cab.append({"ngramas": n_g, "filas": n_f, "filas_con_choque": chocan})
        u = np.unique(plano)
        tocadas.append(u)
        en16 = int(((u >= ini16) & (u < fin16)).sum())
        nombre = pathlib.Path(ruta).stem
        res["conjuntos"][nombre] = {
            "ventanas": list(ids.shape), "filas_distintas": int(len(u)),
            "en_bf16": en16, "por_cabeza": por_cab,
        }
        ch = sum(c["filas_con_choque"] for c in por_cab)
        panel.anotar(f"ok {nombre} {ids.shape}: {len(u)} filas distintas, {en16} en la "
                     f"parte BF16; 2-gramas {por_cab[0]['ngramas']}, 3-gramas "
                     f"{por_cab[-1]['ngramas']} distintos; filas con choque {ch}")
    todas = np.unique(np.concatenate(tocadas))
    res["filas_distintas_3_conjuntos"] = int(len(todas))
    panel.anotar(f"ok 3 conjuntos: {len(todas)} filas distintas, "
                 f"{len(todas) * t8.dim / 2**20:.1f} MiB en FP8, "
                 f"{len(todas) * t8.dim * 2 / 2**20:.1f} MiB en BF16")

    panel.etapa("bytes", None)
    g = np.random.default_rng(20261207)
    azar = np.unique(g.integers(0, total, a.muestra))
    for nombre, filas in (("azar", azar), ("evaluacion", todas)):
        cuenta, normas = None, []
        for tr in por_tandas(filas):
            cuenta = sumar(cuenta, bytes_e4m3(crudos(t8, tr)))
            normas.append(np.linalg.norm(t8.filas(tr), axis=-1))
            referencia.soltar_leidos()
        nn = np.concatenate(normas)
        cuenta["norma_fila"] = {"mediana": float(np.median(nn)),
                                "p99": float(np.quantile(nn, 0.99)),
                                "max": float(nn.max()), "ceros": int((nn == 0).sum())}
        res[f"bytes_{nombre}"] = cuenta
        n = cuenta["n"]
        panel.anotar(f"ok bytes {nombre} ({len(filas)} filas): ceros "
                     f"{cuenta['cero'] / n:.4%}, subnormales "
                     f"{cuenta['subnormal'] / n:.4%}"
                     f", saturados {cuenta['saturado']}, NaN {cuenta['nan']}; exp "
                     f"{cuenta['exponente']}")

    panel.etapa("error", None)
    sg = cuant.signos(t8.dim)
    for nombre, filas in (
        ("azar_bf16", np.unique(g.integers(ini16, min(fin16, total), a.muestra))),
        ("evaluacion_bf16", todas[(todas >= ini16) & (todas < fin16)]),
    ):
        err, igual = Errores(), 0
        for tr in por_tandas(filas):
            ref = torch.from_numpy(t16.filas(tr - ini16))
            f8 = torch.from_numpy(t8.filas(tr))
            nuestro = fp8_global(ref, float(t8.escala))
            igual += int((nuestro == f8).all(-1).sum())
            err.agregar(ref, {"fp8_servido": f8, "int8_fila": int8_fila(ref),
                              "int8_fila_rotada": int8_fila_rotada(ref, sg)})
            referencia.soltar_leidos()
        r = err.resumen()
        r["fp8_igual_a_rtn_global"] = igual
        res[f"error_{nombre}"] = r
        txt = ", ".join(f"{k} {v['rel_total']:.4f} (fila med "
                        f"{v['rel_fila_mediana']:.4f} max {v['rel_fila_max']:.4f})"
                        for k, v in r.items()
                        if isinstance(v, dict))
        panel.anotar(f"ok error {nombre} ({len(filas)} filas; FP8 = RTN global en "
                     f"{igual}): {txt}")
    panel.anotar(f"ok RAM del host: {referencia_ram()}")
    pathlib.Path(a.salida).write_text(json.dumps(res, indent=1))
    panel.anotar(f"ok guardado {a.salida}")


if __name__ == "__main__":
    t0 = time.time()
    main()
