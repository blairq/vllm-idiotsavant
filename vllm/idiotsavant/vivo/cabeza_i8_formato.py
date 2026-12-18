# SPDX-License-Identifier: Apache-2.0
"""Formato de la capa int8 de la cabeza del borrador (``VLLM_Q4_VIVO_CABEZA``,
``cabeza_i8.py``): pesos, su archivo y la cuenta entera de referencia.

La capa va entre SK-42bf y SK-56 de la cabeza del DFlash2 del Qwen4: entra ``xq``
int8 [T, HS] (la salida de SK-42bf, con su escala por token ``sx`` que pasa sin
tocar) y sale ``xq'`` int8 [T, HS] con la misma escala. Todo en enteros, por fila:

    a_r  = sum_k V[r, k] * xq[k]                          int32 (|a| < 2^25)
    z_r  = min(sat((max(a_r + b_r, 0) * mv_r + medio(sv_r)) >> sv_r), 127)
    d_c  = sum_r U[c, r] * z_r                            int32 (|d| < 2^19)
    e_c  = (d_c * mu_c + medio(su_c)) >> su_c             int64, corrimiento aritmetico
    xq'_c = min(max(xq_c + e_c, -127), 127)

``medio(s)`` = 2^(s - 1) si s > 0, 0 si s = 0 (redondeo al mas cercano, mitades hacia
arriba). Los productos por el multiplicador van en int64 (``max(a + b, 0) < 2^31``,
``mv < 2^15``). Con ``V``, ``b`` y ``U`` en cero (la ranura 0): z = 0, d = 0, e = 0
y ``xq' = xq`` bit a bit, sea cual sea el multiplicador.

Rangos (``validar_pesos``): V y U int8 en [-127, 127]; b int32 con |b| < 2^30
(``a + b`` no desborda int32); mv y mu int32 en [0, 2^15); sv y su int32 en [0, 40].
"""

from __future__ import annotations

import base64
import hashlib
import json
import pathlib
import zlib

import numpy as np

HS = 2048            # el ancho de SK-42bf (lm_head_int8_q4.HS)
R = 32               # unidades de la capa oculta
RANURAS = 3          # 0: ceros (la cabeza de siempre); 1 y 2: de trabajo
SAT = 127
B_MAX = 1 << 30
M_MAX = 1 << 15
S_MAX = 40
FORMATO = "cabeza_i8/1"
PESOS_MAX_BYTES = 1 << 20
# nombre -> (forma, dtype), en el orden de la suma de verificacion
PESOS = {
    "V": ((R, HS), np.dtype("i1")),
    "b": ((R,), np.dtype("<i4")),
    "mv": ((R,), np.dtype("<i4")),
    "sv": ((R,), np.dtype("<i4")),
    "U": ((HS, R), np.dtype("i1")),
    "mu": ((HS,), np.dtype("<i4")),
    "su": ((HS,), np.dtype("<i4")),
}


def cero() -> dict[str, np.ndarray]:
    """Los pesos de la ranura 0 (la cabeza de siempre)."""
    return {k: np.zeros(f, d) for k, (f, d) in PESOS.items()}


def validar_pesos(p: dict[str, np.ndarray]) -> None:
    """Claves, formas, tipos y rangos; ValueError con el motivo."""
    if set(p) != set(PESOS):
        raise ValueError(f"pesos: claves {sorted(p)}; van {sorted(PESOS)}")
    for k, (forma, dt) in PESOS.items():
        a = np.asarray(p[k])
        if a.shape != forma or a.dtype != dt:
            raise ValueError(f"pesos: {k} {a.shape} {a.dtype}; va {forma} {dt}")
    for k in ("V", "U"):
        if int(np.asarray(p[k], np.int64).min()) < -SAT:
            raise ValueError(f"pesos: {k} con -128; va de -127 a 127")
    if int(np.abs(np.asarray(p["b"], np.int64)).max()) >= B_MAX:
        raise ValueError(f"pesos: |b| >= 2^30")
    for k in ("mv", "mu"):
        a = np.asarray(p[k], np.int64)
        if a.min() < 0 or a.max() >= M_MAX:
            raise ValueError(f"pesos: {k} fuera de [0, 2^15)")
    for k in ("sv", "su"):
        a = np.asarray(p[k], np.int64)
        if a.min() < 0 or a.max() > S_MAX:
            raise ValueError(f"pesos: {k} fuera de [0, {S_MAX}]")


def _medio(s: np.ndarray) -> np.ndarray:
    s = np.asarray(s, np.int64)
    return np.where(s > 0, np.left_shift(np.int64(1), np.maximum(s - 1, 0)), 0)


def oculta(xq: np.ndarray, p: dict[str, np.ndarray]) -> np.ndarray:
    """z int64 [T, R] en [0, 127] de ``xq`` int8 [T, HS]."""
    x = np.asarray(xq, np.int64)
    a = x @ np.asarray(p["V"], np.int64).T + np.asarray(p["b"], np.int64)
    a = np.maximum(a, 0)
    sv = np.asarray(p["sv"], np.int64)
    z = (a * np.asarray(p["mv"], np.int64) + _medio(sv)) >> sv
    return np.minimum(z, SAT)


def emular(xq: np.ndarray, p: dict[str, np.ndarray]) -> np.ndarray:
    """La cuenta entera de la capa (la referencia del kernel): int8 [T, HS]."""
    x = np.asarray(xq, np.int64)
    z = oculta(xq, p)
    d = z @ np.asarray(p["U"], np.int64).T
    su = np.asarray(p["su"], np.int64)
    e = (d * np.asarray(p["mu"], np.int64) + _medio(su)) >> su
    return np.clip(x + e, -SAT, SAT).astype(np.int8)


def crc32(p: dict[str, np.ndarray]) -> int:
    """crc32 de los bytes de los pesos en el orden de ``PESOS``."""
    c = 0
    for k, (_, dt) in PESOS.items():
        c = zlib.crc32(np.ascontiguousarray(p[k], dt).tobytes(), c)
    return c


def escribir_pesos(ruta: str | pathlib.Path, p: dict[str, np.ndarray],
                   version: int, extra: dict | None = None) -> str:
    """El safetensors (enteros, con ``formato``, ``version`` y ``extra`` en los
    metadatos), a un temporal y renombrado; devuelve su sha256."""
    from safetensors.numpy import save

    validar_pesos(p)
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise ValueError(f"version {version!r}: va un entero >= 1")
    meta = {"formato": FORMATO, "version": str(version),
            "extra": json.dumps(extra or {}, sort_keys=True)}
    datos = save({k: np.ascontiguousarray(p[k], dt) for k, (_, dt) in PESOS.items()},
                 metadata=meta)
    ruta = pathlib.Path(ruta)
    tmp = ruta.with_name(ruta.name + ".tmp")
    tmp.write_bytes(datos)
    tmp.replace(ruta)
    return hashlib.sha256(datos).hexdigest()


def leer_pesos(datos: bytes) -> dict:
    """De los bytes de un safetensors: ``{"pesos", "version", "sha256", "crc32",
    "extra"}``; ValueError con el motivo si no sirve."""
    from safetensors.numpy import load

    if not 0 < len(datos) <= PESOS_MAX_BYTES:
        raise ValueError(f"pesos: {len(datos)} bytes (de 1 a {PESOS_MAX_BYTES})")
    try:
        t = load(datos)
        n = int.from_bytes(datos[:8], "little")
        meta = json.loads(datos[8:8 + n]).get("__metadata__") or {}
    except Exception as e:  # noqa: BLE001 - el motivo va en el rechazo
        raise ValueError(f"pesos: no es un safetensors legible ({type(e).__name__}: "
                         f"{e})") from None
    if meta.get("formato") != FORMATO:
        raise ValueError(f"pesos: formato {meta.get('formato')!r}; va {FORMATO!r}")
    try:
        version = int(meta.get("version", ""))
    except ValueError:
        raise ValueError(f"pesos: version {meta.get('version')!r}") from None
    if version < 1:
        raise ValueError(f"pesos: version {version}; va >= 1")
    p = {k: np.asarray(v) for k, v in t.items()}
    validar_pesos(p)
    return {"pesos": p, "version": version,
            "sha256": hashlib.sha256(datos).hexdigest(), "crc32": crc32(p),
            "extra": json.loads(meta.get("extra") or "{}")}


def pesos_a_orden(p: dict[str, np.ndarray]) -> dict[str, dict]:
    """Como viajan en la orden a los rangos (bytes exactos en base64)."""
    return {k: {"forma": list(np.shape(p[k])), "tipo": dt.str,
                "b64": base64.b64encode(np.ascontiguousarray(p[k], dt).tobytes())
                .decode()} for k, (_, dt) in PESOS.items()}


def pesos_de_orden(d: dict) -> dict[str, np.ndarray]:
    out = {}
    for k, v in d.items():
        a = np.frombuffer(base64.b64decode(v["b64"]), np.dtype(v["tipo"]))
        out[k] = a.reshape([int(x) for x in v["forma"]]).copy()
    validar_pesos(out)
    return out
