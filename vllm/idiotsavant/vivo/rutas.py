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

A2 (actuadores, misma clave de administrador):

* ``POST /vivo/temperatura`` ``{"tramo"|"tramos", "valores": [P tau]}`` (recorta a
  [0,1; 2,0] y devuelve cuales recorto).
* ``POST /vivo/minp`` ``{"tramo"|"tramos", "valores": [P m]}``: multiplicador del
  min_p del borrador por posicion (recorta a [1; 16]; 1 = el min_p del pedido).
* ``POST /vivo/alfa`` ``{"tramo"|"tramos", "alfa": 0..1, "ranura"?: 0..7}``.
* ``POST /vivo/ranura`` ``{"ranura": 1..7, "version": >=1, "archivo": ruta}``:
  safetensors con A [H, r] y B [r, H] en bf16, r <= 32, norma ``||AB||_2`` hasta
  ``VLLM_Q4_VIVO_TOPE_NORMA``; rechazada si un tramo la usa con alfa > 0.
* ``POST /vivo/neutro``: alfa 0, tau 1, minp 1 y beta 0 en todo (la vuelta atras).
* ``POST /vivo/memoria`` ``{"tramo"|"tramos", "beta"?: [P], "decaimiento"?: [P],
  "forma"?: "plana"|"decae"|"lista", "vida"?: x, "siembra"?: n}``: empujon de la
  memoria corta (``siembra``: ultimas palabras distintas del prompt con las que
  arranca la lista de cada pedido nuevo del grupo vivo, por tramo, 0 sin siembra),
  beta y decaimiento por posicion (beta recorta a [0; 8]; decaimiento, vida media en
  tokens, 0 = plano, recorta a [0; 2048]), forma del peso y vida del puntaje por
  palabra (tokens, 0 = sin memoria de repeticiones) por tramo; solo con
  ``VLLM_Q4_VIVO_MEMORIA_N``; ``"n"``: lugares en uso de la lista, de 16 al tope;
  ``"listas"``: ``compartida`` o ``por_tramo`` (tres listas independientes);
  ``"cruce"``: 0 a 1, beta de las otras listas con listas por tramo;
  ``"alternar"``: K pasos por bloque (0, por defecto, desactivada) y
  ``"alternar_semilla"``: la medicion que alterna el empujon por bloques dentro de
  cada pedido (``vivo/alternar.py``); ``"calibrar"``: 1 prende las cuentas de
  masa de la lista contra lo emitido (``vivo/calibracion.py``; 0, por defecto,
  desactivada); ``"alternar_que"``: beta, corr o pares (lo que se apaga en los
  bloques «sin»); globales, sin ``tramo`` si van solos. Por tramo: ``"corr"`` g >= 0
  (el empujon de las palabras marcadas como correccion es beta * (1 + g); 0 por
  defecto) y ``"beta_pares"`` (empujon de los sucesores del ultimo token en la
  posicion 0; solo con ``VLLM_Q4_VIVO_PARES_N``).
* ``POST /vivo/externo`` ``{"origen", "tramo", "valores"}``: solo metricas y evento.
* ``POST /vivo/control`` ``{"por_ciento": 0..100}`` o ``{"deshacer": true}``: por
  ciento de control de los pedidos que entren desde ahora (en la API; ``neutro`` no
  lo toca).

Todas devuelven ``antes`` y ``despues``; un rechazo es 400 con el motivo.
"""

from __future__ import annotations

import asyncio
import math
import pathlib
import uuid
from collections.abc import Callable

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request

from vllm.idiotsavant.api_auth import require_admin_key, require_api_key
from vllm.idiotsavant.vivo import adaptador, corrida, metricas, opciones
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


def _entero(v, nombre: str, lo: int, hi: int) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
        raise ValueError(f"{nombre} {v!r}: va un entero de {lo} a {hi}")
    return v


def _numero(v, nombre: str) -> float:
    if isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v):
        raise ValueError(f"{nombre} {v!r}: va un numero finito")
    return float(v)


def _tramos(cuerpo: dict) -> list[int]:
    """``tramo`` (0..2 o su nombre) o ``tramos`` (lista de esos)."""
    if ("tramo" in cuerpo) == ("tramos" in cuerpo):
        raise ValueError("va tramo (0 a 2 o el nombre) o tramos (lista), uno de "
                         "los dos")
    ts = cuerpo["tramos"] if "tramos" in cuerpo else [cuerpo["tramo"]]
    if not isinstance(ts, list) or not ts:
        raise ValueError(f"tramos {ts!r}: va una lista no vacia")
    out = []
    for t in ts:
        if isinstance(t, str) and t in opciones.TRAMOS:
            t = opciones.TRAMOS.index(t)
        out.append(_entero(t, "tramo", 0, len(opciones.TRAMOS) - 1))
    if len(set(out)) != len(out):
        raise ValueError(f"tramos {ts!r}: repetidos")
    return out


def _validar_temperatura(cuerpo: dict) -> dict:
    v = cuerpo.get("valores")
    if not isinstance(v, list) or not v:
        raise ValueError("valores: va una lista de tau, una por posicion")
    for x in v:
        if _numero(x, "tau") <= 0:
            raise ValueError(f"tau {x!r}: va > 0")
    return {"tipo": "temperatura", "tramos": _tramos(cuerpo), "valores": v}


def _validar_minp(cuerpo: dict) -> dict:
    v = cuerpo.get("valores")
    if not isinstance(v, list) or not v:
        raise ValueError("valores: va una lista de multiplicadores, uno por posicion")
    for x in v:
        if _numero(x, "minp") <= 0:
            raise ValueError(f"minp {x!r}: va > 0")
    return {"tipo": "minp", "tramos": _tramos(cuerpo), "valores": v}


def _validar_alfa(cuerpo: dict) -> dict:
    a = _numero(cuerpo.get("alfa"), "alfa")
    if not 0.0 <= a <= 1.0:
        raise ValueError(f"alfa {a}: va de 0 a 1")
    orden = {"tipo": "alfa", "tramos": _tramos(cuerpo), "alfa": a}
    if cuerpo.get("ranura") is not None:
        orden["ranura"] = _entero(cuerpo["ranura"], "ranura", 0, opciones.RANURAS - 1)
    return orden


def _validar_ranura(cuerpo: dict) -> dict:
    s = _entero(cuerpo.get("ranura"), "ranura", 1, opciones.RANURAS - 1)
    version = cuerpo.get("version")
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise ValueError(f"version {version!r}: va un entero >= 1")
    # se lee aca tambien: un archivo que no sirve es 400 sin tocar los rangos, y el
    # sha256 viaja con la orden (el worker rechaza si el archivo cambio en el medio)
    capa = adaptador.leer_capa(cuerpo.get("archivo"), opciones.tope_norma())
    return {"tipo": "ranura", "ranura": s, "version": version,
            "archivo": cuerpo["archivo"], "sha256": capa["sha256"]}


def _validar_neutro(cuerpo: dict) -> dict:
    return {"tipo": "neutro"}


_CAMPOS_TRAMO = ("beta", "decaimiento", "forma", "vida", "siembra", "n", "listas",
                 "cruce", "corr", "beta_pares")


def _prueba(x) -> dict | None:
    """``prueba``: {nueva, anterior, filas, margen, superior, pedidos, posiciones,
    contra} (aceptacion esperada de los pesos nuevos y de los en servicio sobre las
    mismas posiciones apartadas, el IC95 de la diferencia, los pedidos y posiciones
    apartados y la version contra la que se comparo). Numeros finitos o ausentes."""
    if x is None:
        return None
    if not isinstance(x, dict):
        raise ValueError("prueba: va un objeto {nueva, anterior, filas, margen, "
                         "superior, pedidos, posiciones, contra}")
    out = {}
    for k in ("nueva", "anterior", "margen", "superior"):
        if x.get(k) is not None:
            out[k] = _numero(x[k], f"prueba.{k}")
    for k in ("filas", "pedidos", "posiciones", "contra"):
        if x.get(k) is not None:
            out[k] = _entero(x[k], f"prueba.{k}", 0, 2 ** 62)
    return out


def _validar_corrector(cuerpo: dict) -> dict:
    """``POST /vivo/corrector`` (capa correctora, ``vivo/corrector.py``):
    ``{"accion": "cargar", "archivo", "usar"?, "prueba"?}`` (el archivo se lee y se
    valida aca; los pesos viajan en la orden y el worker no lee disco),
    ``{"accion": "usar", "ranura": 0..2}``, ``{"accion": "tope", "tope"}`` o
    ``{"accion": "descartado", "version", "prueba"}``."""
    from vllm.idiotsavant.vivo import corrector_formato as cf

    accion = cuerpo.get("accion")
    # las formas del entrenador en vivo (``corrector_vivo.Servidor``), sin accion
    if accion is None and isinstance(cuerpo.get("descartado"), dict):
        d = dict(cuerpo["descartado"])
        cuerpo = {"accion": "descartado", "version": d.pop("version", None),
                  "prueba": d}
        accion = "descartado"
    elif accion is None and "archivo" in cuerpo:
        accion = "cargar"
    elif accion is None and "usar" in cuerpo:
        cuerpo = {"accion": "usar", "ranura": cuerpo["usar"]}
        accion = "usar"
    if accion == "cargar":
        archivo = cuerpo.get("archivo")
        if not isinstance(archivo, str) or not archivo.startswith("/"):
            raise ValueError("archivo: va una ruta absoluta (dentro del contenedor)")
        # solo bajo datos/t/borrador_vivo/ y de tamano acotado
        base = opciones.carpeta_base().parent.resolve()
        ruta = pathlib.Path(archivo).resolve()
        if not ruta.is_relative_to(base):
            raise ValueError(f"archivo: va dentro de {base}")
        try:
            tam = ruta.stat().st_size
            if not 0 < tam <= cf.PESOS_MAX_BYTES:
                raise ValueError(f"archivo: {tam} bytes (de 1 a "
                                 f"{cf.PESOS_MAX_BYTES})")
            datos = ruta.read_bytes()
        except OSError as e:
            raise ValueError(f"archivo: {type(e).__name__}: {e}") from None
        leido = cf.leer_pesos(datos)
        if cuerpo.get("sha256") not in (None, leido["sha256"]):
            raise ValueError("sha256: no es el del archivo")
        if cuerpo.get("version") not in (None, leido["version"]):
            raise ValueError(f"version {cuerpo['version']!r}: el archivo dice "
                             f"{leido['version']}")
        ranura = cuerpo.get("ranura")
        if ranura is not None:
            ranura = _entero(ranura, "ranura", 1, 2)
        return {"tipo": "corrector", "accion": "cargar", "archivo": archivo,
                "ranura": ranura,
                "version": leido["version"], "oculta": leido["oculta"],
                "estado": leido["estado"], "sha256": leido["sha256"],
                "pesos": cf.pesos_a_orden(leido["pesos"]),
                "usar": cuerpo.get("usar") is True,
                "prueba": _prueba(cuerpo.get("prueba"))}
    if accion == "usar":
        return {"tipo": "corrector", "accion": "usar",
                "ranura": _entero(cuerpo.get("ranura"), "ranura", 0, 2)}
    if accion == "tope":
        t = _numero(cuerpo.get("tope"), "tope")
        if not t > 0:
            raise ValueError(f"tope {t}: va > 0")
        return {"tipo": "corrector", "accion": "tope", "tope": t}
    if accion == "descartado":
        return {"tipo": "corrector", "accion": "descartado",
                "version": _entero(cuerpo.get("version"), "version", 0, 2 ** 62),
                "prueba": _prueba(cuerpo.get("prueba"))}
    if accion == "medir":
        # solo para medir el costo de cada parte (senales y MLP en el grafo, tabla
        # de n-gramas, captura liviana y 1 de cada N pasos capturado)
        o = {"tipo": "corrector", "accion": "medir"}
        for k in ("senales", "anotar", "captura"):
            if k in cuerpo:
                if not isinstance(cuerpo[k], bool):
                    raise ValueError(f"{k}: va true o false")
                o[k] = cuerpo[k]
        if "cada" in cuerpo:
            o["cada"] = _entero(cuerpo["cada"], "cada", 1, 10 ** 6)
        return o
    if accion == "volcar":
        # la captura liviana de la capa a disco ya (el panel, antes de bajar);
        # ``esperar`` false (el entrenador en vivo): sin frenar el paso ni esperar
        esperar = cuerpo.get("esperar", True)
        if not isinstance(esperar, bool):
            raise ValueError("esperar: va true o false")
        return {"tipo": "corrector", "accion": "volcar", "esperar": esperar}
    raise ValueError(f"accion {accion!r}: va cargar, usar, tope, descartado, medir "
                     "o volcar")


def _validar_cabeza(cuerpo: dict) -> dict:
    """``POST /vivo/cabeza`` (capa int8 de la cabeza del borrador,
    ``vivo/cabeza_i8.py``): ``{"accion": "cargar", "archivo", "usar"?}`` (el
    archivo, enteros, se lee y se valida aca; los pesos viajan en la orden y el
    worker no lee disco), ``{"accion": "usar", "ranura": 0..2}`` o ``{"accion":
    "descartado", "version", "prueba"}``. ``prueba`` (``_prueba``): la del
    entrenador en vivo de la capa int8, con ``nueva``/``anterior`` = «el token real
    queda primero» en los pedidos apartados."""
    from vllm.idiotsavant.vivo import cabeza_i8_formato as cf

    accion = cuerpo.get("accion")
    if accion == "cargar":
        archivo = cuerpo.get("archivo")
        if not isinstance(archivo, str) or not archivo.startswith("/"):
            raise ValueError("archivo: va una ruta absoluta (dentro del contenedor)")
        base = opciones.carpeta_base().parent.resolve()
        ruta = pathlib.Path(archivo).resolve()
        if not ruta.is_relative_to(base):
            raise ValueError(f"archivo: va dentro de {base}")
        try:
            tam = ruta.stat().st_size
            if not 0 < tam <= cf.PESOS_MAX_BYTES:
                raise ValueError(f"archivo: {tam} bytes (de 1 a "
                                 f"{cf.PESOS_MAX_BYTES})")
            datos = ruta.read_bytes()
        except OSError as e:
            raise ValueError(f"archivo: {type(e).__name__}: {e}") from None
        leido = cf.leer_pesos(datos)
        if cuerpo.get("sha256") not in (None, leido["sha256"]):
            raise ValueError("sha256: no es el del archivo")
        if cuerpo.get("version") not in (None, leido["version"]):
            raise ValueError(f"version {cuerpo['version']!r}: el archivo dice "
                             f"{leido['version']}")
        usar = cuerpo.get("usar", False)
        if not isinstance(usar, bool):
            raise ValueError("usar: va true o false")
        return {"tipo": "cabeza", "accion": "cargar", "archivo": archivo,
                "version": leido["version"], "sha256": leido["sha256"],
                "crc32": leido["crc32"], "pesos": cf.pesos_a_orden(leido["pesos"]),
                "usar": usar, "prueba": _prueba(cuerpo.get("prueba"))}
    if accion == "usar":
        return {"tipo": "cabeza", "accion": "usar",
                "ranura": _entero(cuerpo.get("ranura"), "ranura", 0,
                                  cf.RANURAS - 1)}
    if accion == "descartado":
        # una candidata del entrenador en vivo que no mejoro (solo se cuenta)
        return {"tipo": "cabeza", "accion": "descartado",
                "version": _entero(cuerpo.get("version"), "version", 0, 2 ** 62),
                "prueba": _prueba(cuerpo.get("prueba"))}
    raise ValueError(f"accion {accion!r}: va cargar, usar o descartado")


def _validar_tabla(cuerpo: dict) -> dict:
    """``POST /vivo/tabla`` (tabla R2, ``vivo/tabla_r2.py``): ``{"accion":
    "cargar", "archivo", "usar"?, "prueba"?}`` (el archivo se lee y se valida aca;
    viaja la tabla entera; su disposicion tiene que ser la del engine),
    ``{"accion": "usar", "ranura":
    0..2}`` o ``{"accion": "descartado", "version", "prueba"}``. ``prueba``: la del
    entrenador en vivo de la tabla (aceptacion esperada en los pedidos apartados)."""
    from vllm.idiotsavant.vivo import tabla_r2_formato as tf

    accion = cuerpo.get("accion")
    if accion == "cargar":
        archivo = cuerpo.get("archivo")
        if not isinstance(archivo, str) or not archivo.startswith("/"):
            raise ValueError("archivo: va una ruta absoluta (dentro del contenedor)")
        base = opciones.carpeta_base().parent.resolve()
        ruta = pathlib.Path(archivo).resolve()
        if not ruta.is_relative_to(base):
            raise ValueError(f"archivo: va dentro de {base}")
        d = opciones.tabla_disposicion()
        try:
            tam = ruta.stat().st_size
            if not 0 < tam <= d.max_bytes():
                raise ValueError(f"archivo: {tam} bytes (de 1 a {d.max_bytes()} "
                                 f"con la tabla {d.texto()})")
            datos = ruta.read_bytes()
        except OSError as e:
            raise ValueError(f"archivo: {type(e).__name__}: {e}") from None
        leido = tf.leer(datos)
        if leido["disposicion"] != d:
            raise ValueError(f"archivo: tabla {leido['disposicion'].texto()}; el "
                             f"engine va con {d.texto()}")
        if cuerpo.get("sha256") not in (None, leido["sha256"]):
            raise ValueError("sha256: no es el del archivo")
        if cuerpo.get("version") not in (None, leido["version"]):
            raise ValueError(f"version {cuerpo['version']!r}: el archivo dice "
                             f"{leido['version']}")
        usar = cuerpo.get("usar", False)
        if not isinstance(usar, bool):
            raise ValueError("usar: va true o false")
        return {"tipo": "tabla", "accion": "cargar", "archivo": archivo,
                "version": leido["version"], "sha256": leido["sha256"],
                "crc32": leido["crc32"], "tabla": tf.a_orden(leido["w"], d),
                "usar": usar, "prueba": _prueba(cuerpo.get("prueba"))}
    if accion == "usar":
        return {"tipo": "tabla", "accion": "usar",
                "ranura": _entero(cuerpo.get("ranura"), "ranura", 0,
                                  tf.RANURAS - 1)}
    if accion == "descartado":
        return {"tipo": "tabla", "accion": "descartado",
                "version": _entero(cuerpo.get("version"), "version", 0, 2 ** 62),
                "prueba": _prueba(cuerpo.get("prueba"))}
    raise ValueError(f"accion {accion!r}: va cargar, usar o descartado")


def _validar_memoria(cuerpo: dict) -> dict:
    alt = {}
    for k in ("alternar", "alternar_semilla"):
        if cuerpo.get(k) is not None:
            alt[k] = _entero(cuerpo[k], k, 0, 2 ** 63 - 1)
    if cuerpo.get("alternar_que") is not None:
        if cuerpo["alternar_que"] not in ("beta", "corr", "pares"):
            raise ValueError(f"alternar_que {cuerpo['alternar_que']!r}: va beta, corr "
                             "o pares")
        alt["alternar_que"] = cuerpo["alternar_que"]
    if cuerpo.get("calibrar") is not None:
        alt["calibrar"] = _entero(cuerpo["calibrar"], "calibrar", 0, 1)
    if alt and "tramo" not in cuerpo and "tramos" not in cuerpo:
        orden = {"tipo": "memoria", **alt}
        if any(cuerpo.get(k) is not None for k in _CAMPOS_TRAMO):
            raise ValueError("los campos por tramo van con tramo o tramos")
        return orden
    orden = {"tipo": "memoria", "tramos": _tramos(cuerpo), **alt}
    for k in ("beta", "decaimiento"):
        v = cuerpo.get(k)
        if v is None:
            continue
        if not isinstance(v, list) or not v:
            raise ValueError(f"{k}: va una lista, un valor por posicion")
        for x in v:
            if _numero(x, k) < 0:
                raise ValueError(f"{k} {x!r}: va >= 0")
        orden[k] = v
    if cuerpo.get("forma") is not None:
        if cuerpo["forma"] not in opciones.FORMAS:
            raise ValueError(f"forma {cuerpo['forma']!r}: va una de "
                             f"{list(opciones.FORMAS)}")
        orden["forma"] = cuerpo["forma"]
    if cuerpo.get("vida") is not None:
        if _numero(cuerpo["vida"], "vida") < 0:
            raise ValueError(f"vida {cuerpo['vida']!r}: va >= 0")
        orden["vida"] = cuerpo["vida"]
    if cuerpo.get("siembra") is not None:
        s = cuerpo["siembra"]
        if isinstance(s, bool) or not isinstance(s, int) or s < 0:
            raise ValueError(f"siembra {s!r}: va un entero >= 0")
        orden["siembra"] = s
    if cuerpo.get("n") is not None:
        s = cuerpo["n"]
        if isinstance(s, bool) or not isinstance(s, int) or s < 1:
            raise ValueError(f"n {s!r}: va un entero (de 16 al tope del arranque)")
        orden["n"] = s
    if cuerpo.get("listas") is not None:
        if cuerpo["listas"] not in ("compartida", "por_tramo"):
            raise ValueError(f"listas {cuerpo['listas']!r}: va compartida o "
                             "por_tramo")
        orden["listas"] = cuerpo["listas"]
    for k in ("corr", "beta_pares"):
        if cuerpo.get(k) is not None:
            if _numero(cuerpo[k], k) < 0:
                raise ValueError(f"{k} {cuerpo[k]!r}: va >= 0")
            orden[k] = cuerpo[k]
    if cuerpo.get("cruce") is not None:
        s = cuerpo["cruce"]
        if isinstance(s, bool) or not isinstance(s, int | float) or not (
                0 <= s <= 1):
            raise ValueError(f"cruce {s!r}: va un numero de 0 a 1")
        orden["cruce"] = s
    if len(orden) == 2 + len(alt) and not alt:
        raise ValueError(f"va beta (0 a {opciones.BETA_MAX}) y/o decaimiento "
                         "(tokens de vida media; 0 plano) por posicion, forma "
                         f"({'/'.join(opciones.FORMAS)}), vida (tokens), siembra "
                         "(palabras del prompt), n (lugares en uso), listas "
                         "(compartida/por_tramo) y/o cruce (0 a 1) por tramo")
    return orden


# tipo de orden -> validador del cuerpo JSON (devuelve la orden para el worker)
ORDENES: dict[str, Callable[[dict], dict]] = {
    "captura": _validar_captura, "temperatura": _validar_temperatura,
    "minp": _validar_minp,
    "alfa": _validar_alfa, "ranura": _validar_ranura, "neutro": _validar_neutro,
    "memoria": _validar_memoria, "corrector": _validar_corrector,
    "cabeza": _validar_cabeza, "tabla": _validar_tabla}
# ordenes que cambian las tablas: id, suma de verificacion y deshacer
TABLAS = ("temperatura", "minp", "alfa", "ranura", "neutro", "memoria")
# ``/vivo/externo``: lo ultimo de cada origen y tramo (no va a los rangos)
EXTERNO: dict[str, dict] = {}
_UNA_A_LA_VEZ = asyncio.Lock()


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


def _sumas_iguales(resultados: list) -> str | None:
    """None si todos los rangos aplicaron y quedaron con la misma suma de
    verificacion (espejo del host al dia y ranura 0 en cero); si no, el motivo."""
    if not resultados:
        return "ningun rango respondio"
    sumas = []
    for r in resultados:
        s = r.get("suma")
        if s is None:
            return f"rango {r.get('rango')}: sin suma"
        if not s.get("espejo"):
            return f"rango {r.get('rango')}: la placa no coincide con el host"
        if not s.get("ranura0_cero"):
            return f"rango {r.get('rango')}: la ranura 0 no esta en cero"
        sumas.append((s.get("tablas"), s.get("ranuras"), s.get("corrector")))
    if any(x != sumas[0] for x in sumas[1:]):
        return "las sumas de verificacion de los rangos no coinciden"
    return None


async def mandar(request: Request, tipo: str, cuerpo: dict) -> dict:
    """Valida, manda a los dos rangos, anota el evento y cuenta la orden.

    Las de ``TABLAS``: con un id; si un rango la rechaza se rechaza en todos (400
    con el motivo; los que la aplicaron la deshacen); si las sumas de verificacion
    de los rangos difieren se deshace en todos y es 500."""
    motivo = cuerpo.get("motivo", "")
    reg = corrida.registro_api()
    try:
        orden = ORDENES[tipo](cuerpo)
    except (ValueError, TypeError, KeyError) as e:
        reg.evento("api", tipo, None, None, motivo, {"rechazo": str(e)})
        raise HTTPException(status_code=400, detail=str(e)) from None
    if tipo in TABLAS:
        orden["id"] = uuid.uuid4().hex
    # de a una: ``deshacer`` vuelve atras solo la ultima orden de cada rango
    async with _UNA_A_LA_VEZ:
        return await _mandar(request, tipo, orden, motivo, reg)


async def _corrector_a_cero(request: Request) -> str:
    """Tras un error de la orden ``corrector``: todos los rangos a la ranura 0 (g =
    0, el borrador de siempre) y se verifica que quedaron iguales."""
    try:
        rs = await _rpc(request, {"tipo": "corrector", "accion": "usar",
                                  "ranura": 0})
    except Exception as e:  # noqa: BLE001 - el motivo va en la respuesta
        return f"la vuelta a la ranura 0 fallo ({type(e).__name__}: {e})"
    fotos = [r.get("despues") or {} for r in rs]
    if (rs and all(f.get("usar") == 0 for f in fotos)
            and len({repr(f) for f in fotos}) == 1):
        return "todos los rangos volvieron a la ranura 0"
    return f"la vuelta a la ranura 0 no dejo los rangos iguales: {fotos}"


async def _cabeza_a_cero(request: Request, tipo: str = "cabeza") -> str:
    """Tras un error de la orden ``cabeza`` (o ``tabla``): todos los rangos a la
    ranura 0 (la cabeza de siempre, la fila sin tabla) y se verifica que quedaron
    iguales."""
    try:
        rs = await _rpc(request, {"tipo": tipo, "accion": "usar", "ranura": 0})
    except Exception as e:  # noqa: BLE001 - el motivo va en la respuesta
        return f"la vuelta a la ranura 0 fallo ({type(e).__name__}: {e})"
    fotos = [r.get("despues") or {} for r in rs]
    if (rs and all(f.get("usar") == 0 for f in fotos)
            and len({repr(f) for f in fotos}) == 1):
        return "todos los rangos volvieron a la ranura 0"
    return f"la vuelta a la ranura 0 no dejo los rangos iguales: {fotos}"


async def _a_cero(request: Request, tipo: str) -> str:
    return await (_corrector_a_cero(request) if tipo == "corrector"
                  else _cabeza_a_cero(request, tipo))


async def _mandar(request: Request, tipo: str, orden: dict, motivo: str,
                  reg) -> dict:
    # ``volcar`` solo escribe a disco: si falla, el error y la capa como estaba
    a_cero = (tipo == "corrector" and orden.get("accion") != "volcar") or (
        tipo in ("cabeza", "tabla"))
    try:
        resultados = await _rpc(request, orden)
    except Exception as e:  # noqa: BLE001 - se devuelve el error, no se cae la API
        vuelta = (await _a_cero(request, tipo)) if a_cero else None
        reg.evento("api", tipo, None, None, motivo,
                   {"error": f"{type(e).__name__}: {e}", "vuelta": vuelta})
        raise HTTPException(status_code=500,
                            detail=f"{type(e).__name__}: {e}"
                            + (f"; {vuelta}" if vuelta else "")) from None
    if tipo in TABLAS:
        rechazos = [r["rechazo"] for r in resultados if "rechazo" in r]
        error = None if rechazos else _sumas_iguales(resultados)
        if rechazos or error:
            deshecho = None
            if len(rechazos) < len(resultados):
                deshecho = await _rpc(request, {"tipo": "deshacer", "id": orden["id"]})
            if rechazos:
                reg.evento("api", tipo, None, None, motivo,
                           {"rechazo": rechazos[0], "resultados": resultados,
                            "deshecho": deshecho})
                raise HTTPException(status_code=400, detail=rechazos[0])
            reg.evento("api", tipo, None, None, motivo,
                       {"error": error, "resultados": resultados,
                        "deshecho": deshecho})
            raise HTTPException(status_code=500, detail=f"{error}: deshecha")
    if tipo in ("corrector", "cabeza", "tabla"):
        # la validacion es la misma en los dos rangos: un rechazo es de todos y el
        # estado despues tiene que coincidir (ranura en servicio, version, tope o
        # crc32 de las ranuras)
        rechazos = [r["rechazo"] for r in resultados if "rechazo" in r]
        if rechazos:
            reg.evento("api", tipo, None, None, motivo,
                       {"rechazo": rechazos[0], "resultados": resultados})
            raise HTTPException(status_code=400, detail=rechazos[0])
        if len({repr(r.get("despues")) for r in resultados}) > 1:
            vuelta = (await _a_cero(request, tipo) if a_cero
                      else "volcar: la capa sigue como estaba")
            reg.evento("api", tipo, None, None, motivo,
                       {"error": "rangos distintos", "resultados": resultados,
                        "vuelta": vuelta})
            raise HTTPException(status_code=500,
                                detail=f"{tipo}: los rangos quedaron distintos; "
                                       f"{vuelta}")
    r0 = resultados[0] if resultados else {}
    reg.evento("api", tipo, r0.get("antes"), r0.get("despues"), motivo, resultados)
    p = metricas.prom()
    if p is not None:
        p.orden(tipo)
        if "tablas" in r0:
            p.tablas(r0["tablas"])
    return {"tipo": tipo, "id": orden.get("id"), "resultados": resultados}


async def _externo(request: Request) -> dict:
    """``POST /vivo/externo`` ``{"origen", "tramo", "valores": {...}, "motivo"}``:
    numeros de afuera (entrenador, vigia) para las metricas, el evento y
    ``/vivo/estado``; no toca los rangos."""
    cuerpo = await _cuerpo(request)
    motivo = cuerpo.get("motivo", "")
    try:
        origen = cuerpo.get("origen")
        if not isinstance(origen, str) or not origen or len(origen) > 64:
            raise ValueError(f"origen {origen!r}: va un nombre (entrenador, vigia...)")
        (t,) = _tramos({"tramo": cuerpo.get("tramo")})
        valores = cuerpo.get("valores")
        if not isinstance(valores, dict):
            raise ValueError("valores: va un objeto JSON")
        for k in ("perdida", "pasos", "estado", "vueltas_atras"):
            if valores.get(k) is not None:
                _numero(valores[k], k)
    except ValueError as e:
        corrida.registro_api().evento(origen if isinstance(origen, str) else "api",
                                      "externo", None, None, motivo,
                                      {"rechazo": str(e)})
        raise HTTPException(status_code=400, detail=str(e)) from None
    clave = f"{origen}/{opciones.TRAMOS[t]}"
    antes = EXTERNO.get(clave)
    EXTERNO[clave] = valores
    corrida.registro_api().evento(origen, "externo", antes, valores, motivo,
                                  {"tramo": opciones.TRAMOS[t],
                                   "evento": cuerpo.get("evento")})
    p = metricas.prom()
    if p is not None:
        p.orden("externo")
        p.externo(origen, opciones.TRAMOS[t], valores)
    return {"tipo": "externo", "antes": antes, "despues": valores}


_CONTROL_ANTES: list[int] = []


async def _control(request: Request) -> dict:
    """``POST /vivo/control`` ``{"por_ciento": 0..100, "motivo"}`` o
    ``{"deshacer": true}`` (vuelve al valor de antes de la ultima orden): el por
    ciento de control de los pedidos que entren desde ahora. Vive en la API: cada
    pedido lleva en ``extra_args`` el vigente al entrar (``opciones.CLAVE_CONTROL``)
    y el worker y el planificador deciden su grupo con ese; los que ya estaban no
    cambian de grupo. ``neutro`` no lo toca."""
    cuerpo = await _cuerpo(request)
    motivo = cuerpo.get("motivo", "")
    reg = corrida.registro_api()
    antes = reg.por_ciento
    try:
        if cuerpo.get("deshacer") is True:
            if not _CONTROL_ANTES:
                raise ValueError("deshacer: no hay orden de control para deshacer")
            nuevo = _CONTROL_ANTES[-1]
        else:
            nuevo = _entero(cuerpo.get("por_ciento"), "por_ciento", 0, 100)
    except ValueError as e:
        reg.evento("api", "control", None, None, motivo, {"rechazo": str(e)})
        raise HTTPException(status_code=400, detail=str(e)) from None
    async with _UNA_A_LA_VEZ:
        if cuerpo.get("deshacer") is True:
            _CONTROL_ANTES.pop()
        else:
            _CONTROL_ANTES[:] = [antes]
        reg.por_ciento = nuevo
    reg.evento("api", "control", {"por_ciento": antes}, {"por_ciento": nuevo},
               motivo, {"deshacer": cuerpo.get("deshacer") is True})
    p = metricas.prom()
    if p is not None:
        p.orden("control")
    return {"tipo": "control", "antes": {"por_ciento": antes},
            "despues": {"por_ciento": reg.por_ciento}}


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
    if p is not None and "tau_tramo" in out:
        p.tablas(out)
    out.update({
        "rangos": resultados,
        "rangos_iguales": _sumas_iguales(resultados) is None,
        "externo": dict(EXTERNO),
        "control_por_ciento_api": corrida.registro_api().por_ciento,
        "carpeta": str(corrida.carpeta(crear=False)),
        "commit": codigo, "rama": rama,
        "metricas": p.foto() if p is not None else {},
    })
    return out


@router.post("/captura", dependencies=_ADMIN)
async def captura(request: Request) -> dict:
    return await mandar(request, "captura", await _cuerpo(request))


def _ruta_tablas(tipo: str):
    async def _ruta(request: Request) -> dict:
        return await mandar(request, tipo, await _cuerpo(request))

    return _ruta


for _tipo in TABLAS:
    router.add_api_route(f"/{_tipo}", _ruta_tablas(_tipo), methods=["POST"],
                         dependencies=_ADMIN)
def marca_cero() -> pathlib.Path:
    """La marca de la orden ``cero`` (la capa puesta en cero a pedido), en la raiz
    de la captura del engine (``corrector_vivo``, la misma que ``CapturaLiviana``),
    no donde escribe el entrenador: el entrenador con ``--retomar`` solo la lee."""
    return opciones.raiz_corrector() / "cero.json"


def _escribir_marca_cero(anterior) -> dict:
    """Escribe la marca (temporal + renombre); un fallo no deshace la orden: queda
    en la respuesta."""
    import json
    import os
    import time

    ruta = marca_cero()
    try:
        corrida.crear_carpeta(ruta.parent)
        tmp = ruta.with_name(f".{ruta.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"t": time.time(), "fecha": time.strftime(
            "%Y-%m-%d %H:%M:%S"), "anterior": anterior, "motivo": "orden cero"}))
        corrida.ajustar_dueno(tmp)
        os.replace(tmp, ruta)
    except OSError as e:
        return {"ruta": str(ruta), "ok": False, "error": f"{type(e).__name__}: {e}"}
    return {"ruta": str(ruta), "ok": True}


def validar_cero(cuerpo: dict) -> dict:
    """``{"accion": "cero"}`` (y ``motivo`` opcional, texto): nada mas."""
    if cuerpo.get("accion") != "cero" or not set(cuerpo) <= {"accion", "motivo"}:
        raise ValueError('va {"accion": "cero"} (y "motivo" opcional) y nada mas')
    if not isinstance(cuerpo.get("motivo", ""), str):
        raise ValueError("motivo: va texto")
    return {"accion": "usar", "ranura": 0,
            "motivo": cuerpo.get("motivo") or "orden cero"}


async def _corrector(request: Request) -> dict:
    """``POST /vivo/corrector``: las ordenes de la capa van a los rangos; el informe
    del entrenador en vivo (``{"entrenador": {"nuevas", "cada"}}``, para
    ``vllm:q4_vivo_capa_avance``) queda en la API. ``{"accion": "cero"}`` (la del
    tablero): lo mismo que ``usar`` 0 y ademas la marca ``cero.json``; el ``usar`` 0
    de las herramientas y la vuelta a cero por error no la dejan."""
    cuerpo = await _cuerpo(request)
    if cuerpo.get("accion") == "cero":
        try:
            orden = validar_cero(cuerpo)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from None
        r = await mandar(request, "corrector", orden)
        resultados = r.get("resultados") or [{}]
        antes = (resultados[0].get("antes") or {}).get("version")
        return {**r, "marca": _escribir_marca_cero(antes)}
    if "entrenador" in cuerpo:
        from vllm.idiotsavant.vivo import metricas_memoria

        try:
            return metricas_memoria.informar_entrenador(cuerpo)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from None
    return await mandar(request, "corrector", cuerpo)


router.add_api_route("/corrector", _corrector, methods=["POST"],
                     dependencies=_ADMIN)


async def _cabeza(request: Request) -> dict:
    """``POST /vivo/cabeza``: cargar o usar la capa int8 de la cabeza del borrador
    en los dos rangos (``_validar_cabeza``)."""
    return await mandar(request, "cabeza", await _cuerpo(request))


async def _tabla(request: Request) -> dict:
    """``POST /vivo/tabla``: cargar o usar la tabla R2 en los dos rangos
    (``_validar_tabla``)."""
    return await mandar(request, "tabla", await _cuerpo(request))


router.add_api_route("/cabeza", _cabeza, methods=["POST"], dependencies=_ADMIN)
router.add_api_route("/tabla", _tabla, methods=["POST"], dependencies=_ADMIN)
router.add_api_route("/externo", _externo, methods=["POST"], dependencies=_ADMIN)
router.add_api_route("/control", _control, methods=["POST"], dependencies=_ADMIN)


def registrar(app: FastAPI) -> None:
    app.include_router(router)
    log.info("[Q4 VIVO] rutas: %s", ", ".join(sorted(
        f"{','.join(sorted(r.methods))} {r.path}" for r in router.routes)))
