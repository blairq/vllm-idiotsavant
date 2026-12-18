# SPDX-License-Identifier: Apache-2.0
"""Formato de la capa int8 de la cabeza del borrador (``VLLM_Q4_VIVO_CABEZA``,
``cabeza_i8.py``): pesos, su archivo y la cuenta entera de referencia.

La capa va entre SK-42bf y SK-56 de la cabeza del DFlash2 del Qwen4: entra ``xq``
int8 [T, HS] (la salida de SK-42bf, con su escala por token ``sx`` que pasa sin
tocar), la posicion especulativa ``j`` (0..P-1) y el token ancla ``ancla`` (el
ultimo token verificado de Qwen4 para ese pedido, o ``NO_HAY`` si no hay), y sale
``xq'`` int8 [T, HS] con la misma escala. Todo en enteros, por fila:

    h_a  = hash_ancla(ancla)                              en [0, N_ANC)
    a_r  = sum_k V[r, k] * xq[k] + b[r] + Ep[j, r] + Ea[h_a, r]   int32 (|a| < 2^31)
    z_r  = min((max(a_r, 0) * mv_r + medio(sv_r)) >> sv_r, 127)
    d_c  = sum_r U[c, r] * z_r                            int32 (|d| < 2^19)
    e_c  = (d_c * mu_c + medio(su_c)) >> su_c             int64, corrimiento aritmetico
    xq'_c = xq_c si e_c == 0 si no min(max(xq_c + e_c, -127), 127)

``medio(s)`` = 2^(s - 1) si s > 0, 0 si s = 0 (redondeo al mas cercano, mitades hacia
arriba). Los productos por el multiplicador van en int64 (``max(a, 0) < 2^31``,
``mv < 2^15``). Con la ranura 0 (todo cero): z = 0, d = 0, e = 0 y ``xq' = xq``
bit a bit.

Rangos (``validar_pesos``): V y U int8 en [-127, 127]; b int32 con |b| < 2^29;
Ep y Ea int32 con |v| < 2^28 (``V@x + b + Ep + Ea`` nunca desborda int32);
mv y mu int32 en [0, 2^15); sv y su int32 en [0, 40].
"""

from __future__ import annotations

import base64
import hashlib
import json
import pathlib
import zlib

import numpy as np

HS = 2048            # el ancho de SK-42bf (lm_head_int8_q4.HS)
R = 128              # unidades de la capa oculta
P_POS = 7            # posiciones especulativas (j = 0..P_POS-1)
BITS_ANC = 10        # tabla hasheada del token ancla (2^10 = 1024 casillas)
N_ANC = 1 << BITS_ANC
NO_HAY = 248320      # id reservado sin token ancla (mismo que tabla_r2_formato)
C1 = np.uint64(0x9E3779B97F4A7C15)
RANURAS = 3          # 0: ceros (la cabeza de siempre); 1 y 2: de trabajo
SAT = 127
B_MAX = 1 << 29
E_MAX = 1 << 28
M_MAX = 1 << 15
S_MAX = 40
FORMATO = "cabeza_i8/2"
PESOS_MAX_BYTES = 4 << 20


def pesos_spec(hs: int = HS) -> dict[str, tuple[tuple[int, ...], np.dtype]]:
    """Mapa nombre -> (forma, dtype) para un ancho ``hs`` (2048 en Qwen4, 5120 en 27B)."""
    hs = int(hs)
    return {
        "V": ((R, hs), np.dtype("i1")),
        "b": ((R,), np.dtype("<i4")),
        "Ep": ((P_POS, R), np.dtype("<i4")),
        "Ea": ((N_ANC, R), np.dtype("<i4")),
        "mv": ((R,), np.dtype("<i4")),
        "sv": ((R,), np.dtype("<i4")),
        "U": ((hs, R), np.dtype("i1")),
        "mu": ((hs,), np.dtype("<i4")),
        "su": ((hs,), np.dtype("<i4")),
    }


# nombre -> (forma, dtype), en el orden de la suma de verificacion (por defecto HS=2048)
PESOS = pesos_spec(HS)


def cero(hs: int = HS) -> dict[str, np.ndarray]:
    """Los pesos de la ranura 0 (la cabeza de siempre)."""
    return {k: np.zeros(f, d) for k, (f, d) in pesos_spec(hs).items()}


def validar_pesos(p: dict[str, np.ndarray], hs: int | None = None) -> None:
    """Claves, formas, tipos y rangos; ValueError con el motivo."""
    if set(p) != set(PESOS):
        raise ValueError(f"pesos: claves {sorted(p)}; van {sorted(PESOS)}")
    if hs is None:
        v = np.asarray(p["V"])
        if v.ndim != 2 or v.shape[0] != R or v.shape[1] <= 0 or v.shape[1] % 64 != 0:
            raise ValueError(f"pesos: V {v.shape}; va ({R}, HS) con HS multiplo de 64")
        hs = int(v.shape[1])
    spec = pesos_spec(hs)
    for k, (forma, dt) in spec.items():
        a = np.asarray(p[k])
        if a.shape != forma or a.dtype != dt:
            raise ValueError(f"pesos: {k} {a.shape} {a.dtype}; va {forma} {dt}")
    for k in ("V", "U"):
        if int(np.asarray(p[k], np.int64).min()) < -SAT:
            raise ValueError(f"pesos: {k} con -128; va de -127 a 127")
    if int(np.abs(np.asarray(p["b"], np.int64)).max()) >= B_MAX:
        raise ValueError(f"pesos: |b| >= {B_MAX}")
    for k in ("Ep", "Ea"):
        if int(np.abs(np.asarray(p[k], np.int64)).max()) >= E_MAX:
            raise ValueError(f"pesos: |{k}| >= {E_MAX}")
    for k in ("mv", "mu"):
        a = np.asarray(p[k], np.int64)
        if a.min() < 0 or a.max() >= M_MAX:
            raise ValueError(f"pesos: {k} fuera de [0, 2^15)")
    for k in ("sv", "su"):
        a = np.asarray(p[k], np.int64)
        if a.min() < 0 or a.max() > S_MAX:
            raise ValueError(f"pesos: {k} fuera de [0, {S_MAX}]")


def hash_ancla(ancla: np.ndarray) -> np.ndarray:
    """Lugar en [0, N_ANC) del token ancla (mismo hash de 64 bits que R2)."""
    a = np.asarray(ancla, np.int64)
    a = np.where(a >= 0, a, NO_HAY)
    with np.errstate(over="ignore"):
        x = a.astype(np.uint64) * C1
    x ^= x >> np.uint64(29)
    return (x >> np.uint64(64 - BITS_ANC)).astype(np.int64)


def _medio(s: np.ndarray) -> np.ndarray:
    s = np.asarray(s, np.int64)
    return np.where(s > 0, np.left_shift(np.int64(1), np.maximum(s - 1, 0)), 0)


def oculta(xq: np.ndarray, p: dict[str, np.ndarray],
           pos_j: np.ndarray | None = None,
           ancla: np.ndarray | None = None) -> np.ndarray:
    """z int64 [T, R] en [0, 127] de ``xq`` int8 [T, HS], posicion ``pos_j`` [T]
    y token ancla ``ancla`` [T] (sin darlos: ``j = t % P_POS``, ``ancla = NO_HAY``)."""
    x = np.asarray(xq, np.int64)
    T = x.shape[0]
    if pos_j is None:
        j = np.arange(T, dtype=np.int64) % P_POS
    else:
        j = np.clip(np.asarray(pos_j, np.int64), 0, P_POS - 1)
    if ancla is None:
        ha = np.full(T, int(hash_ancla(np.array([NO_HAY]))[0]), np.int64)
    else:
        ha = hash_ancla(ancla)
    a = (x @ np.asarray(p["V"], np.int64).T
         + np.asarray(p["b"], np.int64)
         + np.asarray(p["Ep"], np.int64)[j]
         + np.asarray(p["Ea"], np.int64)[ha])
    a = np.maximum(a, 0)
    sv = np.asarray(p["sv"], np.int64)
    z = (a * np.asarray(p["mv"], np.int64) + _medio(sv)) >> sv
    return np.minimum(z, SAT)


def emular(xq: np.ndarray, p: dict[str, np.ndarray],
           pos_j: np.ndarray | None = None,
           ancla: np.ndarray | None = None) -> np.ndarray:
    """La cuenta entera de la capa (la referencia del kernel): int8 [T, HS]."""
    x = np.asarray(xq, np.int64)
    z = oculta(xq, p, pos_j=pos_j, ancla=ancla)
    d = z @ np.asarray(p["U"], np.int64).T
    su = np.asarray(p["su"], np.int64)
    e = (d * np.asarray(p["mu"], np.int64) + _medio(su)) >> su
    return np.where(e == 0, x, np.clip(x + e, -SAT, SAT)).astype(np.int8)


def crc32(p: dict[str, np.ndarray]) -> int:
    """crc32 de los bytes de los pesos en el orden de ``PESOS``."""
    hs = int(np.asarray(p["V"]).shape[1])
    c = 0
    for k, (_, dt) in pesos_spec(hs).items():
        c = zlib.crc32(np.ascontiguousarray(p[k], dt).tobytes(), c)
    return c


def escribir_pesos(ruta: str | pathlib.Path, p: dict[str, np.ndarray],
                   version: int, extra: dict | None = None) -> str:
    """El safetensors (enteros, con ``formato``, ``version`` y ``extra`` en los
    metadatos), a un temporal y renombrado; devuelve su sha256."""
    from safetensors.numpy import save

    validar_pesos(p)
    hs = int(np.asarray(p["V"]).shape[1])
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise ValueError(f"version {version!r}: va un entero >= 1")
    meta = {"formato": FORMATO, "version": str(version),
            "extra": json.dumps(extra or {}, sort_keys=True)}
    datos = save({k: np.ascontiguousarray(p[k], dt)
                  for k, (_, dt) in pesos_spec(hs).items()},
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
    hs = int(np.asarray(p["V"]).shape[1])
    return {k: {"forma": list(np.shape(p[k])), "tipo": dt.str,
                "b64": base64.b64encode(np.ascontiguousarray(p[k], dt).tobytes())
                .decode()} for k, (_, dt) in pesos_spec(hs).items()}


def pesos_de_orden(d: dict) -> dict[str, np.ndarray]:
    out = {}
    for k, v in d.items():
        a = np.frombuffer(base64.b64decode(v["b64"]), np.dtype(v["tipo"]))
        out[k] = a.reshape([int(x) for x in v["forma"]]).copy()
    validar_pesos(out)
    return out
