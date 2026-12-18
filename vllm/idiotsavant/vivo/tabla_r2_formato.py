# SPDX-License-Identifier: Apache-2.0
"""Formato de la tabla R2 del borrador (``VLLM_Q4_VIVO_TABLA``, ``tabla_r2.py``):
tablas, hash, archivo y la cuenta de referencia.

R2 (DECISIONES 97 y 99) va en el lugar de g de la capa correctora: por (pedido,
posicion j, prev) y candidato k,

    g[prev, k] = C[h(t_k)] + sum_m prim_m A[h(t_m, t_k)] + B[h(x, t_k)]
    out[prev, k] = pares[prev, k] + tau_j * T * clip(g, -G, G)

con t los 16 candidatos de la posicion, ``prim_m`` 1 en la primera aparicion de t_m
entre los 16 (la suma incluye m = k), x el token anterior de la cadena (j >= 1: el
candidato prev de la posicion j - 1; j = 0: el ultimo token del pedido, ``NO_HAY``
si no hay) y h el hash de ``corrector_ablacion._hash``: x = a * C1 (uint64 con
desborde), con par x = (x ^ b) * C2, x ^= x >> 29, lugar = x >> (64 - bits). Sin
posicion, sin tramo, sin probabilidades como entradas.

Las tres tablas van juntas en un vector float32 de ``NTOT`` = 2^18 + 2^20 + 2^18
(C, A, B en ese orden). La ranura 0 es todo cero: g = 0 y ``out = pares`` bit a bit.
"""

from __future__ import annotations

import base64
import hashlib
import json
import pathlib
import zlib

import numpy as np

BITS = {"C": 18, "A": 20, "B": 18}
TAMANO = {k: 1 << b for k, b in BITS.items()}
OFFSET = {"C": 0, "A": TAMANO["C"], "B": TAMANO["C"] + TAMANO["A"]}
NTOT = sum(TAMANO.values())
RANURAS = 3
NO_HAY = 248320          # id reservado (el vocabulario del Qwen4): sin token anterior
VALOR_MAX = 64.0         # |celda| (g se recorta igual a +-G)
FORMATO = "tabla_r2/1"
PESOS_MAX_BYTES = 4 * NTOT + (1 << 16)
C1 = np.uint64(0x9E3779B97F4A7C15)
C2 = np.uint64(0xBF58476D1CE4E5B9)


def hash_r2(a: np.ndarray, bits: int, b: np.ndarray | None = None) -> np.ndarray:
    """Lugar en una tabla de 2^bits de un id (o de un par de ids); el mismo de
    ``corrector_ablacion._hash``."""
    with np.errstate(over="ignore"):
        x = np.asarray(a).astype(np.uint64) * C1
        if b is not None:
            x = (x ^ np.asarray(b).astype(np.uint64)) * C2
    x ^= x >> np.uint64(29)
    return (x >> np.uint64(64 - bits)).astype(np.int64)


def primeros(cand: np.ndarray) -> np.ndarray:
    """[M, 16] bool: primera aparicion de cada id entre los 16."""
    igual = cand[:, :, None] == cand[:, None, :]
    return ~np.tril(igual, -1).any(2)


def g_ref(w: np.ndarray, cand: np.ndarray, x: np.ndarray) -> np.ndarray:
    """g [M, 16] float32 sin recorte: ``cand`` [M, 16] y ``x`` [M] (token anterior,
    ``NO_HAY`` si no hay) con el vector ``w`` [NTOT]."""
    cand = np.asarray(cand, np.int64)
    x = np.where(np.asarray(x, np.int64) >= 0, x, NO_HAY)
    w = np.asarray(w, np.float32)
    gc = w[OFFSET["C"] + hash_r2(cand, BITS["C"])]
    ga = w[OFFSET["A"] + hash_r2(cand[:, :, None], BITS["A"], cand[:, None, :])]
    ga = (ga * primeros(cand)[:, :, None]).sum(1, dtype=np.float32)
    gb = w[OFFSET["B"] + hash_r2(np.broadcast_to(x[:, None], cand.shape), BITS["B"],
                                 cand)]
    return (gc + ga + gb).astype(np.float32)


def de_tablas(t: dict[str, np.ndarray]) -> np.ndarray:
    """{C, A, B} -> el vector [NTOT]."""
    return np.concatenate([np.asarray(t[k], np.float32).reshape(-1)
                           for k in ("C", "A", "B")])


def validar(w: np.ndarray) -> None:
    w = np.asarray(w)
    if w.shape != (NTOT,) or w.dtype != np.float32:
        raise ValueError(f"tabla: {w.shape} {w.dtype}; va ({NTOT},) float32")
    if not np.isfinite(w).all() or float(np.abs(w).max(initial=0.0)) > VALOR_MAX:
        raise ValueError(f"tabla: valores no finitos o con |v| > {VALOR_MAX:g}")


def crc32(w: np.ndarray) -> int:
    return zlib.crc32(np.ascontiguousarray(w, np.float32).tobytes())


def escribir(ruta: str | pathlib.Path, w: np.ndarray, version: int,
             extra: dict | None = None) -> str:
    """El safetensors (``w``, con ``formato``, ``version`` y ``extra``), a un
    temporal y renombrado; devuelve su sha256."""
    from safetensors.numpy import save

    validar(w)
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise ValueError(f"version {version!r}: va un entero >= 1")
    meta = {"formato": FORMATO, "version": str(version),
            "extra": json.dumps(extra or {}, sort_keys=True)}
    datos = save({"w": np.ascontiguousarray(w, np.float32)}, metadata=meta)
    ruta = pathlib.Path(ruta)
    tmp = ruta.with_name(ruta.name + ".tmp")
    tmp.write_bytes(datos)
    tmp.replace(ruta)
    return hashlib.sha256(datos).hexdigest()


def leer(datos: bytes) -> dict:
    """``{"w", "version", "sha256", "crc32", "extra"}``; ValueError si no sirve."""
    from safetensors.numpy import load

    if not 0 < len(datos) <= PESOS_MAX_BYTES:
        raise ValueError(f"tabla: {len(datos)} bytes (de 1 a {PESOS_MAX_BYTES})")
    try:
        t = load(datos)
        n = int.from_bytes(datos[:8], "little")
        meta = json.loads(datos[8:8 + n]).get("__metadata__") or {}
    except Exception as e:  # noqa: BLE001 - el motivo va en el rechazo
        raise ValueError(f"tabla: no es un safetensors legible ({type(e).__name__}: "
                         f"{e})") from None
    if meta.get("formato") != FORMATO or set(t) != {"w"}:
        raise ValueError(f"tabla: formato {meta.get('formato')!r}; va {FORMATO!r}")
    try:
        version = int(meta.get("version", ""))
    except ValueError:
        raise ValueError(f"tabla: version {meta.get('version')!r}") from None
    if version < 1:
        raise ValueError(f"tabla: version {version}; va >= 1")
    w = np.asarray(t["w"])
    validar(w)
    return {"w": w, "version": version, "sha256": hashlib.sha256(datos).hexdigest(),
            "crc32": crc32(w), "extra": json.loads(meta.get("extra") or "{}")}


def a_orden(w: np.ndarray) -> dict:
    """Como viaja en la orden a los rangos: solo las celdas distintas de cero
    (lugar int32 y valor float32, bytes exactos en base64)."""
    w = np.asarray(w, np.float32)
    i = np.flatnonzero(w).astype("<i4")
    return {"n": int(len(i)), "i": base64.b64encode(i.tobytes()).decode(),
            "v": base64.b64encode(np.ascontiguousarray(w[i], "<f4").tobytes())
            .decode()}


def de_orden(d: dict) -> np.ndarray:
    i = np.frombuffer(base64.b64decode(d["i"]), "<i4").astype(np.int64)
    v = np.frombuffer(base64.b64decode(d["v"]), "<f4")
    if len(i) != len(v) or len(i) != int(d["n"]):
        raise ValueError("tabla: lugares y valores de distinto largo")
    if len(i) and (i.min() < 0 or i.max() >= NTOT):
        raise ValueError("tabla: lugar fuera de la tabla")
    w = np.zeros(NTOT, np.float32)
    w[i] = v
    validar(w)
    return w
