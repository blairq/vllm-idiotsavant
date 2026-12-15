# SPDX-License-Identifier: Apache-2.0
"""Rutas HTTP del borrador vivo (solo con ``VLLM_Q4_VIVO=1``).

Todo el router va con la clave de la API (``api_auth.require_api_key``, como el resto
de las rutas propias: el middleware de vLLM solo cubre ``/v1``); las que cambian el
servidor suman ``require_admin_key``. Cada orden pasa por ``collective_rpc``
(``Worker.vivo_orden``) a los dos rangos, se aplica entre dos pasos y deja una fila
en ``eventos.jsonl`` y una cuenta en ``vllm:q4_vivo_ordenes{tipo}``.

A1:

* ``GET /vivo/estado``: lo del worker (rango 0: tramos, tablas por tramo, pasos,
  captura) mas lo de este proceso (carpeta de la corrida, commit y rama, metricas).
* ``POST /vivo/captura`` ``{"accion": "iniciar"|"parar"|"rotar", "nivel": 1|2,
  "motivo": "..."}``.

A2 suma sus ordenes en ``ORDENES`` (tipo -> validador del cuerpo) y su ruta con
``ruta_orden``: misma clave, mismo registro y misma metrica.
"""

from __future__ import annotations

from collections.abc import Callable

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request

from vllm.idiotsavant.api_auth import require_admin_key, require_api_key
from vllm.idiotsavant.vivo import corrida, metricas
from vllm.logger import init_logger

log = init_logger(__name__)

router = APIRouter(prefix="/vivo", dependencies=[Depends(require_api_key)])
_ADMIN = [Depends(require_admin_key)]


def _validar_captura(cuerpo: dict) -> dict:
    accion = cuerpo.get("accion")
    if accion not in ("iniciar", "parar", "rotar"):
        raise ValueError("accion: va iniciar, parar o rotar")
    orden = {"tipo": "captura", "accion": accion}
    if accion == "iniciar":
        nivel = cuerpo.get("nivel", 1)
        if nivel not in (1, 2):
            raise ValueError("nivel: va 1 o 2")
        orden["nivel"] = nivel
    return orden


# tipo de orden -> validador del cuerpo JSON (devuelve la orden para el worker)
ORDENES: dict[str, Callable[[dict], dict]] = {"captura": _validar_captura}


async def _cuerpo(request: Request) -> dict:
    try:
        cuerpo = await request.json()
    except ValueError:
        raise HTTPException(status_code=400, detail="el cuerpo no es JSON") from None
    if not isinstance(cuerpo, dict):
        raise HTTPException(status_code=400, detail="el cuerpo va como objeto JSON")
    return cuerpo


async def _rpc(request: Request, orden: dict) -> list:
    return await request.app.state.engine_client.collective_rpc(
        "vivo_orden", args=(orden,))


async def mandar(request: Request, tipo: str, cuerpo: dict) -> dict:
    """Valida, manda a los dos rangos, anota el evento y cuenta la orden."""
    try:
        orden = ORDENES[tipo](cuerpo)
    except (ValueError, TypeError, KeyError) as e:
        raise HTTPException(status_code=400, detail=str(e)) from None
    try:
        resultados = await _rpc(request, orden)
    except Exception as e:  # noqa: BLE001 - se devuelve el error, no se cae la API
        corrida.registro_api().evento("api", tipo, None, None,
                                      cuerpo.get("motivo", ""),
                                      {"error": f"{type(e).__name__}: {e}"})
        raise HTTPException(status_code=500,
                            detail=f"{type(e).__name__}: {e}") from None
    r0 = resultados[0] if resultados else {}
    corrida.registro_api().evento("api", tipo, r0.get("antes"), r0.get("despues"),
                                  cuerpo.get("motivo", ""), resultados)
    p = metricas.prom()
    if p is not None:
        p.orden(tipo)
    return {"tipo": tipo, "resultados": resultados}


def ruta_orden(tipo: str, validar: Callable[[dict], dict]) -> None:
    """Para A2: ``POST /vivo/<tipo>`` con el validador dado."""
    ORDENES[tipo] = validar

    async def _ruta(request: Request) -> dict:
        return await mandar(request, tipo, await _cuerpo(request))

    router.add_api_route(f"/{tipo}", _ruta, methods=["POST"], dependencies=_ADMIN)


@router.get("/estado")
async def estado(request: Request) -> dict:
    resultados = await _rpc(request, {"tipo": "estado"})
    codigo, rama = corrida.codigo()
    p = metricas.prom()
    out = dict(resultados[0]) if resultados else {}
    out.update({
        "rangos": resultados,
        "carpeta": str(corrida.carpeta(crear=False)),
        "commit": codigo, "rama": rama,
        "metricas": p.foto() if p is not None else {},
    })
    return out


@router.post("/captura", dependencies=_ADMIN)
async def captura(request: Request) -> dict:
    return await mandar(request, "captura", await _cuerpo(request))


def registrar(app: FastAPI) -> None:
    app.include_router(router)
    log.info("[Q4 VIVO] rutas: %s", ", ".join(sorted(
        f"{','.join(sorted(r.methods))} {r.path}" for r in router.routes)))
