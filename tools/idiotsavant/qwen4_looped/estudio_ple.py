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
    variantes el error por fila de cada recuantizacion de VARIANTES_PLE (las de fila)
             contra el FP8 decodificado y, en la ultima cabeza (la que esta en BF16),
             contra la original.

    Q=tools/idiotsavant/qwen4_looped/estudio_ple.py
    D=../datos
    Q4_MEMORIA=8G .venv/bin/python $Q --fp8 $D/q4-fp8 --bf16 $D/q4-bf16 \\
        --ventanas $D/calib.eval.npy $D/mezcla/eval_27b.npy $D/mezcla/eval_charla.npy \\
        --salida $D/t/estudio_ple.json --codigos $D/t/ple_pq.pt --fondo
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


# Recuantizaciones de la tabla partiendo del FP8 decodificado (no recuperan lo que el
# FP8 ya perdio: cada una agrega error sobre el FP8). Sirven de prueba de
# sensibilidad y para ver que formato mas chico aguanta.
#   fp8     la tabla servida, tal cual.
#   int8f   int8 por fila (escala max/127).
#   int8fr  la fila rotada (signos de la semilla del proyecto por Hadamard 128), int8
#           por fila, y de vuelta.
#   int4fr  lo mismo con [-7, 7]: la mitad de bytes que el FP8.
#   int4g32 int4 [-7, 7] con escala por grupo de 32 (sin rotar): 72 B por fila.
#   int8fn, int4fn, int4frn  int8f, int4 por fila sin rotar e int4fr con la escala de
#           la fila corregida para que la norma de la fila quede igual a la del FP8
#           (restauracion de norma; misma memoria).
#   int8fh  int8 por fila con GPTQ (la escala de int8f) y la H de la cabeza de la fila:
#           H_h = V_h^T V_h / |V|^2 + K_h^T K_h / |K|^2, con V_h y K_h las columnas de
#           value_proj y key_proj que lee esa cabeza (heuristica: la compuerta y las
#           normas despues de key_proj no entran).
#   ruido2  FP8 mas un ruido fijo por fila (el mismo cada vez que se lee la fila) de
#           norma RUIDO_FP8 de la fila: el error del FP8 medido contra la BF16 en
#           disco, otra vez (el error cuadratico se duplica).
#   cero    la PLE anulada: cota de cuanto pesa la tabla.
#   int4g32n int4g32 con la norma de la fila restaurada.
#   int4g32m la cuenta entera de la busqueda (DECISIONES fila 32, fijada el 07-12): los
#           nibbles de int4g32 (misma escala s_g = max/7 del grupo), S = max_g s_g,
#           m_g = round(255 s_g / S) en u8 por grupo y S' = fp16(16 S / 255) guardada;
#           el kernel entrega int8 = (v m_g + 8) >> 4 con la escala S'. 72 B por fila
#           (`int4g32_partes`; el conversor es vllm/idiotsavant/ple_int4_q4.py).
#   int4g32p alternativa sin redondeo en el kernel: escala del grupo S 2^(e_g - 4) con
#           e_g en 0..4 (la menor que cubre s_g), los nibbles con esa escala e
#           int8 = v << e_g, escala por fila S / 16 (S en fp16). 72 B por fila.
# Por cabeza (16 cabezas: las 8 primeras leen el 2-grama y las 8 ultimas el 3-grama;
# todas con los mismos multiplicadores de la capa y cada una con su primo):
#   int4c2  int4g32n en las cabezas de 2-gramas, int8f en las de 3-gramas.
#   int4c3  al reves: int4g32n en las de 3-gramas.
#   int4mA  int4g32n en la primera mitad de cada orden (0-3 y 8-11), int8f el resto.
#   int4mB  int4g32n en la segunda mitad (4-7 y 12-15), int8f el resto.
# Desde la original (con --ple-original: la BF16 en disco, solo la ultima cabeza; las
# filas que no estan en disco quedan en FP8):
#   bf16c15  la ultima cabeza con sus filas BF16, las demas en FP8.
#   int8c15o la ultima cabeza en int8 por fila hecho desde la BF16, las demas en FP8.
# Con codebook (product quantization, sin reentrenar; codebooks de k-means sobre filas
# del FP8 al azar, `ajustar_pq`, en el archivo de --ple-codigos), con la norma de la
# fila restaurada (2 B mas por fila):
#   pq1     subvectores de 8, 256 codigos por posicion: 1 bit por valor (16 B).
#   pq2     subvectores de 4, 256 codigos por posicion: 2 bits por valor (32 B).
VARIANTES_PLE = ("fp8", "int8f", "int8fr", "int4fr", "int4g32", "int4g32n", "int8fn",
                 "int4fn", "int4frn", "int8fh", "int4g32m", "int4g32p", "ruido2",
                 "cero", "int4c2", "int4c3",
                 "int4mA", "int4mB", "bf16c15", "int8c15o", "pq1", "pq2")
PQ = {"pq1": 8, "pq2": 4}
CODIGOS: dict[str, torch.Tensor] = {}
POR_CABEZA = ("int4c2", "int4c3", "int4mA", "int4mB", "bf16c15", "int8c15o")
CON_ORIGINAL = ("bf16c15", "int8c15o")
# Medido con estudio_ple (2026-12-07): FP8 servido contra la BF16 de los trozos
# 120-127, 1.812.312 filas al azar, error relativo total.
RUIDO_FP8 = 0.0267
_SM = (0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB)


def intn_fila(x: torch.Tensor, qmax: int) -> torch.Tensor:
    """RTN simetrico [-qmax, qmax] por fila (escala max/qmax) y de vuelta a fp32."""
    s = x.abs().amax(-1, keepdim=True).clamp_min(1e-30) / qmax
    return (x / s).round().clamp(-qmax, qmax) * s


def intn_grupo(x: torch.Tensor, qmax: int, grupo: int) -> torch.Tensor:
    """`intn_fila` por grupos de `grupo` columnas (la fila entera si es mas corta)."""
    grupo = min(grupo, x.shape[-1])
    return intn_fila(x.reshape(*x.shape[:-1], -1, grupo), qmax).reshape(x.shape)


def int4g32_partes(x: torch.Tensor, v: str = "int4g32m"):
    """Lo que guarda la fila en int4g32m / int4g32p: (nibbles v int8 [n, d] en
    [-7, 7], por grupo m_g (u8, int4g32m) o e_g (0..4, int4g32p) [n, G], escala fp16
    [n]). Grupos de 32 (la fila entera si es mas corta, como `intn_grupo`).

    int4g32m (DECISIONES fila 32), en este orden y en fp32: s_g = max(|x_g|, 1e-30)/7,
    S = max_g s_g, v = round(x / s_g) en [-7, 7], m_g = round(255 s_g / S) en [0, 255],
    S' = fp16(16 S / 255) (lo que se guarda: la escala de salida). Fila toda cero: m y
    S' en cero. int4g32p: S en fp16 y la escala del grupo S 2^(e_g - 4)."""
    n, d = x.shape
    gr = min(32, d)
    g = x.reshape(n, d // gr, gr)
    a = g.abs().amax(-1)
    s = a.clamp_min(1e-30) / 7
    if v == "int4g32m":
        S = s.amax(-1)
        q = (g / s[..., None]).round().clamp(-7, 7)
        m = (255 * s / S[:, None]).round().clamp(0, 255)
        cero = a.amax(-1) == 0
        m[cero] = 0
        Sp = (16 * S / 255).half()
        Sp[cero] = 0
        return q.reshape(n, d).to(torch.int8), m.to(torch.uint8), Sp
    S = s.amax(-1).half()
    Sf = S.float()
    e = torch.full_like(s, 4, dtype=torch.int64)
    for k in range(4, -1, -1):
        e = torch.where(s <= Sf[:, None] * 2.0 ** (k - 4), torch.full_like(e, k), e)
    esc = Sf[:, None] * torch.pow(2.0, (e - 4).float())
    q = torch.where(esc[..., None] > 0, g / esc[..., None].clamp_min(1e-30),
                    torch.zeros_like(g)).round().clamp(-7, 7)
    return q.reshape(n, d).to(torch.int8), e.to(torch.uint8), S


def int4g32_entero(x: torch.Tensor, v: str = "int4g32m"):
    """La salida del kernel: (int8 [n, d], escala fp32 por fila [n])."""
    q, m, S = int4g32_partes(x, v)
    n, d = q.shape
    q = q.reshape(n, m.shape[1], -1).to(torch.int32)
    if v == "int4g32m":
        q8 = (q * m.to(torch.int32)[..., None] + 8) >> 4
        esc = S.float()
    else:
        q8 = q << m.to(torch.int32)[..., None]
        esc = S.float() / 16
    return q8.reshape(n, d).to(torch.int8), esc


def con_norma(q: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """q con la escala de cada fila corregida para que |q| = |x|."""
    nq = q.norm(dim=-1, keepdim=True)
    f = x.norm(dim=-1, keepdim=True) / nq.clamp_min(1e-30)
    return torch.where(nq > 0, q * f, q)


def ruido_fijo(ids: np.ndarray, d: int, semilla: int = cuant.SEMILLA) -> np.ndarray:
    """[n, d] uniforme de varianza 1, funcion solo de (id de fila, columna, semilla)
    (splitmix64): la misma fila recibe siempre el mismo ruido."""
    k = (np.asarray(ids, np.uint64).reshape(-1, 1) * np.uint64(d)
         + np.arange(d, dtype=np.uint64)) ^ np.uint64(semilla)
    with np.errstate(over="ignore"):
        z = k + np.uint64(_SM[0])
        z = (z ^ (z >> np.uint64(30))) * np.uint64(_SM[1])
        z = (z ^ (z >> np.uint64(27))) * np.uint64(_SM[2])
        z = z ^ (z >> np.uint64(31))
    u = (z >> np.uint64(11)).astype(np.float64) / 2.0**53
    return (np.sqrt(3.0) * (2 * u - 1)).astype(np.float32)


def kmeans(x: torch.Tensor, k: int = 256, iters: int = 25,
           semilla: int = cuant.SEMILLA) -> torch.Tensor:
    """Centros [k, s] de k-means (Lloyd) sobre x [n, s]; inicio en k filas al azar
    (semilla fija); un centro vacio toma la fila peor representada."""
    g = torch.Generator().manual_seed(semilla)
    c = x[torch.randperm(len(x), generator=g)[:k]].clone()
    for _ in range(iters):
        idx = asignar(x, c)
        suma = torch.zeros_like(c).index_add_(0, idx, x)
        n = torch.bincount(idx, minlength=k).float()
        vacios = n == 0
        c = torch.where(vacios[:, None], c, suma / n.clamp_min(1)[:, None])
        if vacios.any():
            d = (x - c[idx]).pow(2).sum(-1)
            c[vacios] = x[d.topk(int(vacios.sum())).indices]
    return c


def asignar(x: torch.Tensor, c: torch.Tensor, trozo: int = 65536) -> torch.Tensor:
    """El indice del centro mas cercano de cada fila de x."""
    out = torch.empty(len(x), dtype=torch.long)
    c2 = c.pow(2).sum(-1)
    for i in range(0, len(x), trozo):
        xs = x[i : i + trozo]
        out[i : i + trozo] = (c2[None] - 2 * xs @ c.T).argmin(-1)
    return out


def ajustar_pq(filas: torch.Tensor, sub: int, k: int = 256, iters: int = 25):
    """Codebooks [d / sub, k, sub] de product quantization, uno por posicion."""
    n, d = filas.shape
    xs = filas.float().reshape(n, d // sub, sub)
    return torch.stack([kmeans(xs[:, p].contiguous(), k, iters, cuant.SEMILLA + p)
                        for p in range(d // sub)])


def pq(x: torch.Tensor, cb: torch.Tensor) -> torch.Tensor:
    """Cada subvector de x [n, d] por su codigo mas cercano de `cb` [P, k, sub]."""
    P, _, sub = cb.shape
    xs = x.float().reshape(len(x), P, sub)
    out = torch.empty_like(xs)
    for p in range(P):
        out[:, p] = cb[p][asignar(xs[:, p].contiguous(), cb[p])]
    return out.reshape(x.shape)


def cargar_codigos(ruta: str) -> dict:
    """Los codebooks de `ajustar_pq` guardados por estudio_ple (--codigos)."""
    if CODIGOS.get("_ruta") != ruta:
        CODIGOS.clear()
        CODIGOS.update(torch.load(ruta, weights_only=True))
        CODIGOS["_ruta"] = ruta
    return CODIGOS


def hessianas_ple(K: torch.Tensor, V: torch.Tensor, cabezas: int) -> torch.Tensor:
    """[cabezas, d, d]: la H de `int8fh` para cada cabeza (K [hc*hidden, E],
    V [hidden, E], E = cabezas * d)."""
    K, V = K.double(), V.double()
    K, V = K / K.norm(), V / V.norm()
    d = K.shape[1] // cabezas
    out = []
    for h in range(cabezas):
        k, v = K[:, h * d : (h + 1) * d], V[:, h * d : (h + 1) * d]
        out.append(k.T @ k + v.T @ v)
    return torch.stack(out).float()


def variante_filas(x: torch.Tensor, v: str, ids=None, H=None, sg=None) -> torch.Tensor:
    """Las filas `x` [n, d] (FP8 decodificado, fp32) con la variante `v`; `ids` [n]
    (ruido2), `H` [d, d] de la cabeza de esas filas (int8fh), `sg` signos [d]."""
    if v == "fp8":
        return x
    if v == "cero":
        return torch.zeros_like(x)
    if v in ("int8f", "int8fn", "int4fn"):
        q = intn_fila(x, 7 if v == "int4fn" else 127)
        return q if v == "int8f" else con_norma(q, x)
    if v in ("int4g32", "int4g32n"):
        q = intn_grupo(x, 7, 32)
        return q if v == "int4g32" else con_norma(q, x)
    if v in ("int4g32m", "int4g32p"):
        q8, esc = int4g32_entero(x, v)
        return q8.float() * esc[:, None]
    if v in ("int8fr", "int4fr", "int4frn"):
        sg = cuant.signos(x.shape[-1]) if sg is None else sg
        q = intn_fila(cuant.rotar(x, x.shape[-1], sg), 127 if v == "int8fr" else 7)
        q = cuant.desrotar(q, x.shape[-1], sg)
        return con_norma(q, x) if v == "int4frn" else q
    if v == "int8fh":
        Q, S = cuant.gptq_fila(x, H, 127)
        return Q.float() * S[:, None]
    if v in PQ:
        if v not in CODIGOS:
            raise ValueError(f"{v}: sin codebooks (--ple-codigos)")
        return con_norma(pq(x, CODIGOS[v]), x)
    if v == "ruido2":
        if not RUIDO_FP8 > 0:
            raise ValueError("ruido2 sin RUIDO_FP8 medido")
        r = torch.from_numpy(ruido_fijo(ids, x.shape[-1]))
        return x + RUIDO_FP8 * x.norm(dim=-1, keepdim=True) / x.shape[-1] ** 0.5 * r
    raise ValueError(f"variante PLE {v!r}: no es de {VARIANTES_PLE}")


def de_cabeza(v: str, h: int, C: int) -> tuple[str, bool]:
    """(variante de fila, desde la original) de la cabeza h de C para la variante v."""
    mitad = C // 2
    if v not in POR_CABEZA:
        return v, False
    if v in CON_ORIGINAL:
        if h != C - 1:
            return "fp8", False
        return ("fp8" if v == "bf16c15" else "int8f"), True
    int4 = {"int4c2": h < mitad, "int4c3": h >= mitad,
            "int4mA": h % mitad < mitad // 2, "int4mB": h % mitad >= mitad // 2}[v]
    return ("int4g32n" if int4 else "int8f"), False


class Original:
    """Las filas de la tabla original que estan en disco: `tabla` (BF16) empieza en la
    fila global `ini`."""

    def __init__(self, tabla, ini: int):
        self.tabla, self.ini = tabla, int(ini)
        self.fin = self.ini + tabla.filas_total
        self.leidas = self.faltan = 0

    def poner(self, x: torch.Tensor, ids: np.ndarray) -> torch.Tensor:
        """x [n, d] con las filas de `ids` que estan en disco reemplazadas."""
        m = (ids >= self.ini) & (ids < self.fin)
        self.leidas += int(m.sum())
        self.faltan += int((~m).sum())
        if m.any():
            x = x.clone()
            x[torch.from_numpy(m)] = torch.from_numpy(
                self.tabla.filas(ids[m] - self.ini))
        return x


def variante_tabla(x: torch.Tensor, ids: np.ndarray, v: str, hess=None,
                   sg=None, original: Original | None = None) -> torch.Tensor:
    """`variante_filas` sobre lo que devuelve la busqueda: x [..., C, d] con ids
    [..., C] (C cabezas); cada cabeza con su H y, en POR_CABEZA, su variante."""
    if v in ("fp8", "cero"):
        return variante_filas(x, v)
    if v in CON_ORIGINAL and original is None:
        raise ValueError(f"{v}: hace falta la tabla original (--ple-original)")
    C, d = x.shape[-2:]
    xs, ids = x.reshape(-1, C, d), np.asarray(ids).reshape(-1, C)
    out = torch.empty_like(xs)
    for h in range(C):
        vh, orig = de_cabeza(v, h, C)
        fila = xs[:, h].float()
        if orig:
            fila = original.poner(fila, ids[:, h])
        out[:, h] = variante_filas(fila, vh, ids[:, h],
                                   None if hess is None else hess[h], sg).to(x.dtype)
    return out.reshape(x.shape)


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
    ap.add_argument("--codigos", required=True,
                    help="donde guardar los codebooks de pq1 y pq2 (.pt)")
    ap.add_argument("--muestra-pq", type=int, default=262_144,
                    help="filas al azar del FP8 para el k-means de los codebooks")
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


def comprimir(datos: bytes) -> dict:
    """Bytes despues de zstd -19 (el de /usr/bin) y de lzma (preset 9)."""
    import lzma
    import subprocess

    z = subprocess.run(["zstd", "-19", "-q", "-c", "-T0"], input=datos,
                       capture_output=True, check=True).stdout
    return {"crudo": len(datos), "zstd19": len(z),
            "lzma9": len(lzma.compress(datos, preset=9))}


def estructura(x: torch.Tensor) -> dict:
    """Filas x [n, d] de una cabeza: energia acumulada de los valores singulares
    (sin centrar y centrada), dimensiones para 90/99/99,9 %, correlacion media entre
    columnas, curtosis en exceso de los valores (por fila estandarizados) y normas."""
    x = x.double()
    out = {}
    for nombre, y in (("sin_centrar", x), ("centrada", x - x.mean(0))):
        ev = torch.linalg.eigvalsh(y.T @ y / len(y)).flip(0).clamp_min(0)
        acum = (ev.cumsum(0) / ev.sum()).numpy()
        out[nombre] = {
            "energia_acumulada": {k: float(acum[k - 1]) for k in (1, 2, 4, 8, 16,
                                                                  32, 64, 96, 128)
                                  if k <= len(acum)},
            "dims_90_99_999": [int(np.searchsorted(acum, q) + 1)
                               for q in (0.9, 0.99, 0.999)],
            "mayor_sobre_media": float(ev[0] / ev.mean()),
        }
    c = torch.corrcoef(x.T)
    fuera = c[~torch.eye(len(c), dtype=torch.bool)].abs()
    z = (x - x.mean(-1, keepdim=True)) / x.std(-1, keepdim=True)
    n = x.norm(dim=-1).numpy()
    out |= {
        "corr_abs_media": float(fuera.mean()), "corr_abs_max": float(fuera.max()),
        "curtosis_exceso": float((z**4).mean() - 3),
        "media_columnas_sobre_rms": float(x.mean(0).norm() / x.pow(2).mean(0).sum()
                                          .sqrt()),
        "norma": {"p01": float(np.quantile(n, 0.01)), "mediana": float(np.median(n)),
                  "p99": float(np.quantile(n, 0.99)),
                  "cv": float(n.std() / n.mean())},
    }
    return out


def _estructura(a, panel, res, t8, azar: np.ndarray, desde) -> None:
    """Estructura de las filas por cabeza, compresion sin perdida de los bytes y
    los codebooks de pq1 y pq2 (k-means sobre filas del FP8 al azar)."""
    panel.etapa("estructura", None)
    cab = np.searchsorted(desde, azar, side="right") - 1
    res["estructura"] = {}
    for h in range(len(desde)):
        x = torch.from_numpy(t8.filas(azar[cab == h]))
        referencia.soltar_leidos()
        e = estructura(x)
        res["estructura"][h] = e | {"filas": int(len(x))}
        sc, ce = e["sin_centrar"], e["centrada"]
        panel.anotar(f"ok estructura cabeza {h} ({len(x)} filas): dims 90/99/99,9 % "
                     f"{ce['dims_90_99_999']} (centrada), mayor autovalor / medio "
                     f"{sc['mayor_sobre_media']:.2f}, corr abs media "
                     f"{e['corr_abs_media']:.4f}, curtosis {e['curtosis_exceso']:+.3f}"
                     f", norma cv {e['norma']['cv']:.3f}")
    g = np.random.default_rng(7)
    m = np.sort(g.choice(azar, min(100_000, len(azar)), replace=False))
    f8 = crudos(t8, m)
    x = torch.from_numpy(t8.filas(m))
    referencia.soltar_leidos()
    Q = (x / (x.abs().amax(-1, keepdim=True) / 127)).round().to(torch.int8)
    S = (x.abs().amax(-1) / 127).half()
    res["compresion"] = {
        "filas": int(len(m)),
        "fp8": comprimir(f8.tobytes()),
        "int8f_valores": comprimir(Q.numpy().tobytes()),
        "int8f_escalas": comprimir(S.numpy().tobytes()),
    }
    c = res["compresion"]
    panel.anotar("ok compresion sin perdida de {} filas: FP8 zstd {:.3f} lzma {:.3f};"
                 " int8 por fila zstd {:.3f} lzma {:.3f} (del tamano crudo)".format(
                     len(m), c["fp8"]["zstd19"] / c["fp8"]["crudo"],
                     c["fp8"]["lzma9"] / c["fp8"]["crudo"],
                     c["int8f_valores"]["zstd19"] / c["int8f_valores"]["crudo"],
                     c["int8f_valores"]["lzma9"] / c["int8f_valores"]["crudo"]))
    panel.etapa("codebooks", None)
    m = np.sort(g.choice(azar, min(a.muestra_pq, len(azar)), replace=False))
    x = torch.from_numpy(t8.filas(m))
    referencia.soltar_leidos()
    t0 = time.time()
    cb = {v: ajustar_pq(x, sub) for v, sub in PQ.items()}
    torch.save(cb, a.codigos)
    cargar_codigos(a.codigos)
    res["codigos"] = {"ruta": a.codigos, "filas": int(len(m)),
                      "segundos": round(time.time() - t0, 1),
                      "formas": {v: list(c.shape) for v, c in cb.items()}}
    panel.anotar(f"ok codebooks pq1 y pq2 con k-means (25 vueltas) sobre {len(m)} "
                 f"filas del FP8 al azar en {time.time() - t0:.0f} s: {a.codigos}")


def _variantes(a, panel, res, t8, t16, ini16, fin16, todas, desde) -> None:
    """Error por fila de cada variante de VARIANTES_PLE en las filas de evaluacion:
    contra el FP8 decodificado (todas) y contra la BF16 (las de la parte en disco)."""
    global RUIDO_FP8
    panel.etapa("variantes", None)
    if not RUIDO_FP8 > 0:
        RUIDO_FP8 = res["error_evaluacion_bf16"]["fp8_servido"]["rel_total"]
    res["ruido_fp8"] = RUIDO_FP8
    P = referencia.Pesos(a.bf16)
    clave = next(k for k in P.mapa if k.endswith("ple.key_proj.weight"))
    pref = clave[: -len("key_proj.weight")]
    hess = hessianas_ple(P.get(pref + "key_proj.weight"),
                         P.get(pref + "value_proj.weight"), len(desde))
    sg = cuant.signos(t8.dim)
    cab = np.searchsorted(desde, todas, side="right") - 1
    en16 = (todas >= ini16) & (todas < fin16)
    vs8, vs16 = Errores(), Errores()
    for h in np.unique(cab):
        filas = todas[cab == h]
        for tr in por_tandas(filas):
            f8 = torch.from_numpy(t8.filas(tr))
            var = {v: variante_filas(f8, v, tr, hess[h], sg)
                   for v in VARIANTES_PLE
                   if v not in ("fp8", "cero") and v not in POR_CABEZA}
            vs8.agregar(f8, var)
            m = (tr >= ini16) & (tr < fin16)
            if m.any():
                ref = torch.from_numpy(t16.filas(tr[m] - ini16))
                vs16.agregar(ref, {"fp8": f8[m]} | {v: x[m] for v, x in var.items()})
            referencia.soltar_leidos()
        panel.prueba = f"variantes: cabeza {h + 1}/{len(desde)}"
        panel.dibujar()
    res["variantes_contra_fp8"] = vs8.resumen()
    res["variantes_contra_bf16"] = vs16.resumen()
    res["variantes_filas"] = {"todas": int(len(todas)), "bf16": int(en16.sum())}
    for nombre, r in (("FP8", vs8.resumen()), ("BF16", vs16.resumen())):
        txt = ", ".join(f"{k} {v['rel_total']:.4f}" for k, v in r.items())
        panel.anotar(f"ok variantes contra {nombre} (error relativo total): {txt}")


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
        err, igual, igual_e = Errores(), 0, 0
        for tr in por_tandas(filas):
            ref = torch.from_numpy(t16.filas(tr - ini16))
            f8 = torch.from_numpy(t8.filas(tr))
            nuestro = fp8_global(ref, float(t8.escala))
            igual += int((nuestro == f8).all(-1).sum())
            igual_e += int((nuestro == f8).sum())
            err.agregar(ref, {"fp8_servido": f8, "int8_fila": int8_fila(ref),
                              "int8_fila_rotada": int8_fila_rotada(ref, sg)})
            referencia.soltar_leidos()
        r = err.resumen()
        r["fp8_igual_a_rtn_global"] = igual
        r["fp8_igual_a_rtn_global_elementos"] = igual_e / (len(filas) * t8.dim)
        res[f"error_{nombre}"] = r
        txt = ", ".join(f"{k} {v['rel_total']:.4f} (fila med "
                        f"{v['rel_fila_mediana']:.4f} max {v['rel_fila_max']:.4f})"
                        for k, v in r.items()
                        if isinstance(v, dict))
        panel.anotar(f"ok error {nombre} ({len(filas)} filas; FP8 = RTN global en "
                     f"{igual} filas y {igual_e / (len(filas) * t8.dim):.2%} de los "
                     f"elementos): {txt}")
    _estructura(a, panel, res, t8, azar, desde)
    _variantes(a, panel, res, t8, t16, ini16, fin16, todas, desde)
    panel.anotar(f"ok RAM del host: {referencia_ram()}")
    pathlib.Path(a.salida).write_text(json.dumps(res, indent=1))
    panel.anotar(f"ok guardado {a.salida}")


if __name__ == "__main__":
    import panel_q4

    t0 = time.time()
    panel_q4.principal(main)
