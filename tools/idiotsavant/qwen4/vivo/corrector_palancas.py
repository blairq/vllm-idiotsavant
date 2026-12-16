"""Cuentas exactas de ``--palancas`` (fuera de linea, sin engine).

Las distribuciones van sobre los 16 candidatos mas un lugar 17 con la masa del Qwen4
fuera de los 16 (1 - sum p); el borrador no propone nunca ese lugar (q = 0 ahi).

``multi_borrador``: aceptacion con 1, 2 y 3 candidatos por muestreo de rechazo
recursivo SIN reposicion. El primero sale de ``q1``; tras cada rechazo el objetivo
pasa al residuo p <- norm(max(p - q, 0)) (no depende de que candidato salio) y la
propuesta siguiente sale de ``base`` sin los candidatos ya sacados, renormalizada.
Si no queda masa para proponer, se emite del residuo. Enumeracion exacta de los
caminos (16 x 16 x 16); con ``emitida`` devuelve tambien la distribucion de lo
emitido (aceptados + residuo final), que tiene que ser p.

``relajada``: aceptar con probabilidad min(1, p / (lam q)) y, si no, emitir del
residuo de siempre norm(max(p - q, 0)); devuelve la aceptacion y la distancia de
variacion total entre lo emitido y p (0 con lam = 1).
"""

from __future__ import annotations

import numpy as np


def con_fuera(p: np.ndarray, q: np.ndarray | None = None) -> np.ndarray:
    """[M, 17] float64: ``p`` con la masa de afuera al final o, con ``q``, ``q`` con
    un 0 al final. Las dos se llevan a suma 1 en float64 (``q`` si suma algo; ``p``
    solo si sus 16 pasan de 1): vienen de exponenciales en float32 y un desvio de
    la suma del orden de 1e-7 rompe identidades exactas como lo emitido = p."""
    p = np.asarray(p, np.float64)
    if q is not None:
        q = _norm(np.asarray(q, np.float64))
        return np.concatenate([q, np.zeros((len(q), 1))], -1)
    p = p / np.maximum(p.sum(-1, keepdims=True), 1.0)
    return np.concatenate([p, np.maximum(1.0 - p.sum(-1, keepdims=True), 0.0)], -1)


def _norm(x: np.ndarray) -> np.ndarray:
    z = x.sum(-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(z > 0, x / np.where(z > 0, z, 1.0), 0.0)


def multi_borrador(p: np.ndarray, q1: np.ndarray, base: np.ndarray, n: int = 3,
                   emitida: bool = False) -> tuple[np.ndarray, np.ndarray | None]:
    """(aceptacion [M, n] con 1..n candidatos, distribucion emitida [M, 17] o None).
    ``p`` [M, 16] (masa de afuera = 1 - sum), ``q1`` y ``base`` [M, 16] que suman 1
    (o 0)."""
    P, Q1, B = con_fuera(p), con_fuera(p, q1), con_fuera(p, base)
    V = P.shape[1]
    ojo = np.eye(V, dtype=bool)
    a1 = np.minimum(P, Q1)
    acc = [a1.sum(-1)]
    e = a1.copy() if emitida else None
    P1 = _norm(np.maximum(P - Q1, 0.0))
    if n == 1:
        if emitida:
            e += (1.0 - acc[0])[:, None] * P1
        return np.stack(acc, -1), e
    w1 = np.maximum(Q1 - P, 0.0)                                   # [M, x1]
    Q2 = _norm(np.where(ojo[None], 0.0, B[:, None, :]))            # [M, x1, v]
    a2 = np.minimum(Q2, P1[:, None, :])
    acc.append(acc[0] + np.einsum("mx,mxv->m", w1, a2))
    if emitida:
        e += np.einsum("mx,mxv->mv", w1, a2)
    P2 = _norm(np.maximum(P1[:, None, :] - Q2, 0.0))               # [M, x1, v]
    if n == 2:
        if emitida:
            R2 = w1 * (1.0 - a2.sum(-1))
            e += np.einsum("mx,mxv->mv", R2, P2)
        return np.stack(acc, -1), e
    w2 = w1[:, :, None] * np.maximum(Q2 - P1[:, None, :], 0.0)     # [M, x1, x2]
    quita = ojo[:, None, :] | ojo[None, :, :]                       # [x1, x2, v]
    Q3 = _norm(np.where(quita[None], 0.0, B[:, None, None, :]))    # [M, x1, x2, v]
    a3 = np.minimum(Q3, P2[:, :, None, :])
    acc.append(acc[1] + np.einsum("mxy,mxyv->m", w2, a3))
    if emitida:
        e += np.einsum("mxy,mxyv->mv", w2, a3)
        R3 = w2 * (1.0 - a3.sum(-1))
        P3 = _norm(np.maximum(P2[:, :, None, :] - Q3, 0.0))
        e += np.einsum("mxy,mxyv->mv", R3, P3)
        # sin masa para proponer el segundo: se emite del primer residuo
        sin2 = w1 * (Q2.sum(-1) == 0)
        e += np.einsum("mx,mxv->mv", sin2, P2)
    return np.stack(acc, -1), e


def relajada(p: np.ndarray, q: np.ndarray, lam: float
             ) -> tuple[np.ndarray, np.ndarray]:
    """(aceptacion [M], variacion total [M]) de aceptar con min(1, p / (lam q))."""
    P, Q = con_fuera(p), con_fuera(p, q)
    a = np.minimum(Q, P / lam)
    A = a.sum(-1)
    e = a + (1.0 - A)[:, None] * _norm(np.maximum(P - Q, 0.0))
    return A, 0.5 * np.abs(e - P).sum(-1)
