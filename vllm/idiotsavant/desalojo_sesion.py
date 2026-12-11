# SPDX-License-Identifier: Apache-2.0
"""PN172 — desalojo del prefix cache por rol: un subagente no desplaza al principal.

Solo con el Qwen4: ``planificador_q4.instalar`` llama a ``activar()`` al iniciar el
planificador y cambia la cola libre y el gestor de KV a sus subclases, que llaman a
este módulo. Con el 27B nada se instala ni se llama. Con el Qwen4 se apaga con
``VLLM_ISV_PN172_DESALOJO_SESION=0`` (o ``GENESIS_ENABLE_PN172_DESALOJO_SESION=0``).
Apagado, ``tomar`` es ``popleft_n`` y nada se marca.

Regla: el hilo principal (build / coach / plan) no se desaloja para hacerle lugar
a subagentes (coder, explorer, verifier, utility, vision, art, claude); solo otro
principal puede desplazarlo cuando falta VRAM.

- Al liberar un pedido principal, sus bloques cacheados quedan protegidos por TTL
  segundos. Si despues los libera un subagente (prefijo comun), la marca queda.
- Cuando un subagente pide bloques, se saltean los protegidos (pasan al final de la
  cola LRU). Un principal toma en orden LRU normal. Si no hay otra cosa, el
  subagente toma protegidos igual (nunca se traba).

Rol: con el plugin de sesion (PN169), subagente = tiene padre (``session_parent`` /
``genesis_padre``). Sin plugin, por la etiqueta ``agent`` / ``genesis_agent`` de
``kv_transfer_params`` (o prioridad > 0).
"""
from __future__ import annotations

from vllm.logger import init_logger
import os
import time

log = init_logger(__name__)

_VARIABLES = ("VLLM_ISV_PN172_DESALOJO_SESION", "GENESIS_ENABLE_PN172_DESALOJO_SESION")


def pedido_por_entorno() -> bool:
    """Con el Qwen4, prendido salvo que la variable diga 0 / false / no / off."""
    for var in _VARIABLES:
        val = os.environ.get(var)
        if val is not None:
            return val.strip().lower() not in ("0", "false", "no", "off")
    return True


ACTIVO: bool = False
TTL: float = float(os.environ.get("GENESIS_PN172_TTL_S", "1200"))
SUBAGENTES: set[str] = {
    a.strip().lower()
    for a in os.environ.get(
        "GENESIS_PN172_SUBAGENTES",
        "coder,explorer,verifier,utility,vision,art,claude",
    ).split(",")
    if a.strip()
}

_prot: dict[int, float] = {}          # block_id -> protegido hasta (monotonic)
_estado: dict[str, str | None] = {"libera": None, "pide": None}
_n: dict[str, int] = {"salteados": 0, "forzados": 0}



def activar(prendido: bool) -> None:
    """Lo llama ``planificador_q4.instalar`` una vez, solo con el Qwen4."""
    global ACTIVO
    ACTIVO = bool(prendido)
    _prot.clear()
    _estado.update(libera=None, pide=None)
    if ACTIVO:
        log.info("[PN172] desalojo por rol prendido (TTL %.0f s, subagentes %s)",
                 TTL, ",".join(sorted(SUBAGENTES)))
    else:
        log.info("[PN172] desalojo por rol apagado (%s=0)", _VARIABLES[0])


def rol(request) -> str:
    ktp = getattr(request, "kv_transfer_params", None) or {}
    if "session_id" in ktp:
        return "sub" if ktp.get("session_parent") else "pri"
    if "genesis_sesion" in ktp:
        return "sub" if ktp.get("genesis_padre") else "pri"
    ag = str(ktp.get("agent") or ktp.get("genesis_agent") or "").strip().lower()
    if ag:
        return "sub" if ag in SUBAGENTES else "pri"
    prio = getattr(request, "priority", 0) or 0
    return "sub" if prio > 0 else "pri"


def liberando(request) -> None:
    if ACTIVO:
        _estado["libera"] = None if request is None else rol(request)


def pidiendo(request) -> None:
    if ACTIVO:
        _estado["pide"] = rol(request)


def al_liberar(block) -> None:
    """Un bloque cacheado vuelve a la cola: si lo libera un principal, protegido."""
    if ACTIVO and _estado["libera"] == "pri":
        _prot[block.block_id] = time.monotonic() + TTL


def tomar(q, n: int, popleft_n=None) -> list:
    """popleft_n de la cola libre, salteando protegidos si pide un subagente.

    ``popleft_n``: el de la clase de origen (la subclase de la cola lo pasa)."""
    if not ACTIVO or _estado["pide"] != "sub" or not _prot or n == 0:
        ret = (popleft_n or q.popleft_n)(n)
        if _prot:
            for b in ret:
                _prot.pop(b.block_id, None)
        return ret
    ahora = time.monotonic()
    ret, salteados = [], []
    b = q.fake_free_list_head.next_free_block
    vistos, total = 0, q.num_free_blocks
    while (
        len(ret) < n
        and b is not None
        and b is not q.fake_free_list_tail
        and vistos < total
    ):
        sig = b.next_free_block
        vistos += 1
        if _prot.get(b.block_id, 0.0) > ahora:
            salteados.append(b)
        else:
            _prot.pop(b.block_id, None)
            ret.append(b)
        b = sig
    falta = n - len(ret)
    if falta > 0:
        ret.extend(salteados[:falta])
        _n["forzados"] += falta
        salteados = salteados[falta:]
    for x in ret:
        q.remove(x)
        _prot.pop(x.block_id, None)
    for x in salteados:
        q.remove(x)
        q.append(x)
    _n["salteados"] += len(salteados)
    total_n = _n["salteados"] + _n["forzados"]
    if total_n and total_n % 2000 < len(salteados) + max(falta, 0):
        log.warning(
            "PN172: subagentes salteando bloques del principal: %d salteados, "
            "%d tomados igual (sin lugar)",
            _n["salteados"],
            _n["forzados"],
        )
    return ret


def stats() -> dict[str, int]:
    """Snapshot de contadores para diagnostico y tests."""
    return {
        "protegidos": len(_prot),
        "salteados": _n["salteados"],
        "forzados": _n["forzados"],
    }
