"""Sampling profiles of the real serving use (opencode), shared by
``pruebas_q4.py --muestreo opencode`` and the DFlash2 capture and training.

Generic profile names only (no provider names or anything from the owner's
configuration). Values as served on 08-12: top_k 20 always; presence 1.5 in the
profiles that think (``opencode_q4.PRESENCIA_PENSANDO``, DECISIONES 51).
``coder_pp0`` is coder without the presence penalty, a diagnostic for the battery
(the draft does not see the penalty); it is not a capture profile.
"""

from __future__ import annotations

import hashlib

PERFILES_OPENCODE = {
    "coder": {"esfuerzo": "low", "muestreo": {
        "temperature": 0.70, "top_p": 0.95, "top_k": 20, "min_p": 0.06,
        "presence_penalty": 1.5, "repetition_penalty": 1.0}},
    "coder_pp0": {"esfuerzo": "low", "muestreo": {
        "temperature": 0.70, "top_p": 0.95, "top_k": 20, "min_p": 0.06,
        "presence_penalty": 0.0, "repetition_penalty": 1.0}},
    "primary": {"esfuerzo": "high", "muestreo": {
        "temperature": 0.35, "top_p": 0.95, "top_k": 20, "min_p": 0.08,
        "presence_penalty": 1.5, "repetition_penalty": 1.05}},
}

# Profiles a captured DFlash2 request can get (DECISIONES 67).
PERFILES_CAPTURA = ("coder", "primary")

# What has to match between a recorded opencode request and a profile (presence
# is left out: recordings from before DECISIONES 51 carry 0).
_CLAVES = ("temperature", "top_p", "min_p", "repetition_penalty")


def perfil_grabado(muestreo: dict | None) -> str | None:
    """The capture profile whose values match a recorded request's sampling, or
    None (no recording, or a value no profile has, e.g. a T 1.0 experiment)."""
    if not muestreo:
        return None
    for nombre in PERFILES_CAPTURA:
        p = PERFILES_OPENCODE[nombre]["muestreo"]
        if all(k in muestreo and abs(float(muestreo[k]) - p[k]) < 1e-9
               for k in _CLAVES):
            return nombre
    return None


def perfil_repartido(clave: str) -> str:
    """Declared split when there is no recorded profile: half and half between the
    capture profiles, by a hash of the request id (stable across runs)."""
    h = int(hashlib.sha1(clave.encode()).hexdigest()[:8], 16)
    return PERFILES_CAPTURA[h % len(PERFILES_CAPTURA)]


def semilla_de(clave: str, base: int) -> int:
    """Fixed seed per request: ``base`` plus a hash of its id."""
    return base + int(hashlib.sha1(clave.encode()).hexdigest()[:6], 16)
