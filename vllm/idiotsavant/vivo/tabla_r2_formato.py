# SPDX-License-Identifier: Apache-2.0
"""Formato de la tabla R2 del borrador (``VLLM_Q4_VIVO_TABLA``, ``tabla_r2.py``):
disposicion de las tablas, hash, archivo y la cuenta de referencia.

R2 (DECISIONES 97 y 99) va en el lugar de g de la capa correctora: por (pedido,
posicion j, prev) y candidato k,

    g[prev, k] = C[h(t_k)] + sum_m prim_m A[h(t_m, t_k)] + B[h(x, t_k)]
    out[prev, k] = pares[prev, k] + tau_j * T * clip(g, -G, G)

con t los 16 candidatos de la posicion, ``prim_m`` 1 en la primera aparicion de t_m
entre los 16 (la suma incluye m = k), x el token anterior de la cadena (j >= 1: el
candidato prev de la posicion j - 1; j = 0: el ultimo token del pedido, ``NO_HAY``
si no hay) y h el hash de ``corrector_ablacion._hash``: x = a * C1 (uint64 con
desborde), con par x = (x ^ b) * C2, x ^= x >> 29, lugar = x >> (64 - bits).

Disposicion (``Disposicion``): por defecto UNA sola tabla compartida de 2^10 = 1024
casillas (C, A y B leen la misma tabla, con los mismos hash de 10 bits; orden del
duenio, 18-12: «las tablas tienen que ser de 1024 de largo y daba mejor si habia una
sola tabla que compartia»); o tres separadas de 2^18, 2^20 y 2^18 (la del estudio)
en un vector C, A, B. La ranura 0 es todo cero: g = 0 y ``out = pares`` bit a bit.
"""

from __future__ import annotations

import base64
import hashlib
import json
import pathlib
import zlib

import numpy as np

RANURAS = 3
NO_HAY = 248320          # id reservado (el vocabulario del Qwen4): sin token anterior
VALOR_MAX = 64.0         # |celda| (g se recorta igual a +-G)
FORMATO = "tabla_r2/2"
BITS_DEFECTO = 20
SEPARADAS = {"C": 18, "A": 20, "B": 18}
C1 = np.uint64(0x9E3779B97F4A7C15)
C2 = np.uint64(0xBF58476D1CE4E5B9)


class Disposicion:
    """``compartida``: una tabla de 2^bits para C, A y B (lugares 0..2^bits - 1);
    si no, las tres separadas de ``SEPARADAS`` una detras de la otra."""

    def __init__(self, compartida: bool = True, bits: int = BITS_DEFECTO) -> None:
        if compartida and not 4 <= int(bits) <= 24:
            raise ValueError(f"tabla: bits {bits}; van de 4 a 24")
        self.compartida = bool(compartida)
        if self.compartida:
            self.bits = {k: int(bits) for k in ("C", "A", "B")}
            self.offset = {"C": 0, "A": 0, "B": 0}
            self.ntot = 1 << int(bits)
        else:
            self.bits = dict(SEPARADAS)
            t = {k: 1 << b for k, b in SEPARADAS.items()}
            self.offset = {"C": 0, "A": t["C"], "B": t["C"] + t["A"]}
            self.ntot = sum(t.values())

    def __eq__(self, o) -> bool:
        return isinstance(o, Disposicion) and self.texto() == o.texto()

    def texto(self) -> str:
        return (f"compartida 2^{self.bits['C']}" if self.compartida else
                "separadas 2^" + "/2^".join(str(self.bits[k]) for k in "CAB"))

    def meta(self) -> dict:
        return {"compartida": self.compartida, "bits": self.bits["C"]}

    @classmethod
    def de_meta(cls, m: dict) -> "Disposicion":
        return cls(bool(m.get("compartida", True)), int(m.get("bits",
                                                              BITS_DEFECTO)))

    def max_bytes(self) -> int:
        return 4 * self.ntot + (1 << 16)


DEFECTO = Disposicion()


def hash_r2(a: np.ndarray, bits: int, b: np.ndarray | None = None) -> np.ndarray:
    """Lugar en una tabla de 2^bits de un id (o de un par de ids); el mismo de
    ``corrector_ablacion._hash``."""
    with np.errstate(over="ignore"):
        x = np.asarray(a).astype(np.uint64) * C1
        if b is not None:
            x = (x ^ np.asarray(b).astype(np.uint64)) * C2
    x ^= x >> np.uint64(29)
    return (x >> np.uint64(64 - bits)).astype(np.int64)


def hash_r3(a: np.ndarray, b: np.ndarray, c: np.ndarray,
            bits: int) -> np.ndarray:
    """Lugar en una tabla de 2^bits de una terna de ids (trigrama)."""
    with np.errstate(over="ignore"):
        x = (np.asarray(a).astype(np.uint64) * C1
             ^ np.asarray(b).astype(np.uint64)) * C2
        x = (x ^ np.asarray(c).astype(np.uint64)) * C1
    x ^= x >> np.uint64(29)
    return (x >> np.uint64(64 - bits)).astype(np.int64)


def primeros(cand: np.ndarray) -> np.ndarray:
    """[M, 16] bool: primera aparicion de cada id entre los 16."""
    igual = cand[:, :, None] == cand[:, None, :]
    return ~np.tril(igual, -1).any(2)


def lugares(cand: np.ndarray, x: np.ndarray, d: Disposicion = DEFECTO,
            x2: np.ndarray | None = None) -> dict:
    """Los lugares en el vector de ``cand`` [M, 16], ``x`` [M] y ``x2`` [M]:
    ``C`` [M, 16], ``A`` [M, m, k], ``B`` [M, 16], ``T`` [M, 16] (trigrama
    ``(x2, x, cand)``) y ``prim`` [M, 16] (primera aparicion de t_m)."""
    cand = np.asarray(cand, np.int64)
    x = np.where(np.asarray(x, np.int64) >= 0, x, NO_HAY)
    if x2 is None:
        x2_a = np.full(len(x), NO_HAY, np.int64)
    else:
        x2_a = np.asarray(x2, np.int64)
        x2_a = np.where(x2_a >= 0, x2_a, NO_HAY)
    xb = np.broadcast_to(x[:, None], cand.shape)
    x2b = np.broadcast_to(x2_a[:, None], cand.shape)
    return {
        "C": d.offset["C"] + hash_r2(cand, d.bits["C"]),
        "A": d.offset["A"] + hash_r2(cand[:, :, None], d.bits["A"],
                                     cand[:, None, :]),
        "B": d.offset["B"] + hash_r2(xb, d.bits["B"], cand),
        "T": d.offset["B"] + hash_r3(x2b, xb, cand, d.bits["B"]),
        "prim": primeros(cand)}


def g_ref(w: np.ndarray, cand: np.ndarray, x: np.ndarray,
          d: Disposicion = DEFECTO,
          x2: np.ndarray | None = None) -> np.ndarray:
    """g [M, 16] float32 sin recorte con el vector ``w`` [ntot]
    (``A`` normalizada por ``sqrt(N_prim)`` + trigrama ``T``)."""
    w = np.asarray(w, np.float32)
    lu = lugares(cand, x, d, x2)
    prim = lu["prim"]
    denom = np.sqrt(np.maximum(prim.sum(1, dtype=np.float32), 1.0))[:, None]
    ga = (w[lu["A"]] * prim[:, :, None]).sum(1, dtype=np.float32) / denom
    return (w[lu["C"]] + ga + w[lu["B"]] + w[lu["T"]]).astype(np.float32)


def validar(w: np.ndarray, d: Disposicion = DEFECTO) -> None:
    w = np.asarray(w)
    if w.shape != (d.ntot,) or w.dtype != np.float32:
        raise ValueError(f"tabla: {w.shape} {w.dtype}; va ({d.ntot},) float32 "
                         f"({d.texto()})")
    if not np.isfinite(w).all() or float(np.abs(w).max(initial=0.0)) > VALOR_MAX:
        raise ValueError(f"tabla: valores no finitos o con |v| > {VALOR_MAX:g}")


def crc32(w: np.ndarray) -> int:
    return zlib.crc32(np.ascontiguousarray(w, np.float32).tobytes())


def escribir(ruta: str | pathlib.Path, w: np.ndarray, version: int,
             d: Disposicion = DEFECTO, extra: dict | None = None) -> str:
    """El safetensors (``w``, con ``formato``, ``version``, la disposicion y
    ``extra``), a un temporal y renombrado; devuelve su sha256."""
    from safetensors.numpy import save

    validar(w, d)
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise ValueError(f"version {version!r}: va un entero >= 1")
    meta = {"formato": FORMATO, "version": str(version),
            "disposicion": json.dumps(d.meta(), sort_keys=True),
            "extra": json.dumps(extra or {}, sort_keys=True)}
    datos = save({"w": np.ascontiguousarray(w, np.float32)}, metadata=meta)
    ruta = pathlib.Path(ruta)
    tmp = ruta.with_name(ruta.name + ".tmp")
    tmp.write_bytes(datos)
    tmp.replace(ruta)
    return hashlib.sha256(datos).hexdigest()


def leer(datos: bytes) -> dict:
    """``{"w", "version", "disposicion", "sha256", "crc32", "extra"}``; ValueError si
    no sirve."""
    from safetensors.numpy import load

    tope = max(Disposicion(False).max_bytes(), Disposicion(True, 24).max_bytes())
    if not 0 < len(datos) <= tope:
        raise ValueError(f"tabla: {len(datos)} bytes (de 1 a {tope})")
    try:
        t = load(datos)
        n = int.from_bytes(datos[:8], "little")
        meta = json.loads(datos[8:8 + n]).get("__metadata__") or {}
        d = Disposicion.de_meta(json.loads(meta.get("disposicion") or "{}"))
    except Exception as e:  # noqa: BLE001 - el motivo va en el rechazo
        raise ValueError(f"tabla: no es un safetensors legible ({type(e).__name__}: "
                         f"{e})") from None
    if len(datos) > d.max_bytes():
        raise ValueError(f"tabla: {len(datos)} bytes (tope {d.max_bytes()} para "
                         f"{d.texto()})")
    if meta.get("formato") != FORMATO or set(t) != {"w"}:
        raise ValueError(f"tabla: formato {meta.get('formato')!r}; va {FORMATO!r}")
    try:
        version = int(meta.get("version", ""))
    except ValueError:
        raise ValueError(f"tabla: version {meta.get('version')!r}") from None
    if version < 1:
        raise ValueError(f"tabla: version {version}; va >= 1")
    w = np.asarray(t["w"])
    validar(w, d)
    return {"w": w, "version": version, "disposicion": d,
            "sha256": hashlib.sha256(datos).hexdigest(), "crc32": crc32(w),
            "extra": json.loads(meta.get("extra") or "{}")}


def a_orden(w: np.ndarray, d: Disposicion = DEFECTO) -> dict:
    """Como viaja en la orden a los rangos: la tabla entera (bytes exactos en
    base64) y su disposicion."""
    return {"disposicion": d.meta(),
            "b64": base64.b64encode(np.ascontiguousarray(w, "<f4").tobytes())
            .decode()}


def de_orden(o: dict, d: Disposicion = DEFECTO) -> np.ndarray:
    if Disposicion.de_meta(o.get("disposicion") or {}) != d:
        raise ValueError(f"tabla: disposicion {o.get('disposicion')}; el engine va "
                         f"con {d.texto()}")
    w = np.frombuffer(base64.b64decode(o["b64"]), "<f4").astype(np.float32)
    validar(w, d)
    return w
