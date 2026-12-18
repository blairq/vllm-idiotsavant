# SPDX-License-Identifier: Apache-2.0
"""Opciones y constantes del borrador vivo.

Las ``VLLM_Q4_VIVO*`` se declaran en ``vllm/envs.py`` (tipo y lectura) y tienen su
``Llave`` en ``tools/idiotsavant/qwen4/llaves_q4.py`` (fuera de ``CANDIDATA``):

* ``VLLM_Q4_VIVO`` (0/1): interruptor general. Apagado, nada de este paquete se
  instala.
* ``VLLM_Q4_VIVO_DIR``: carpeta base de las corridas (por defecto
  ``<datos>/t/borrador_vivo/corridas``; ``<datos>`` es ``$DATOS`` o la carpeta
  ``datos`` junto al arbol de vllm-idiotsavant).
* ``VLLM_Q4_VIVO_CAPTURA`` (0 no, 1 pasos, 2 pasos + salida del ``fc``): nivel con el
  que arranca la captura; se cambia en marcha con ``POST /vivo/captura``.
* ``VLLM_Q4_VIVO_CONTROL`` (0-100, por defecto 10): por ciento de pedidos del grupo de
  control, elegido por el hash del id del pedido.
* ``VLLM_Q4_VIVO_MEMORIA_N`` (0 o sin definir: apagada; 32-2048: prendida con ese
  tope de palabras): memoria corta del borrador (``memoria.py``); el tamano en uso
  se baja en caliente con la orden ``memoria`` ``n`` (``MEMORIA_N_USO_MIN`` al tope).

Solo depende de la biblioteca estandar y de ``vllm.envs``: lo importan el proceso de
la API, el planificador y los workers.
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import re

# Tramos, en este orden (lista cerrada del contrato).
TRAMOS = ("pensamiento", "respuesta", "herramienta")
PENSAMIENTO, RESPUESTA, HERRAMIENTA = range(3)
# Grupos: 0 vivo, 1 control (siempre alfa = 0 y tau = 1, lo aplica A2).
GRUPOS = ("vivo", "control")
VIVO, CONTROL = range(2)
# Adaptador (A2): ranuras de la tabla (la 0 es el ancla, siempre en cero) y rango.
RANURAS = 8
RANGO = 32
# Temperatura (A2): rango de tau (se recorta al fijarla) y tope por defecto de la
# norma espectral de A @ B de una capa (cambio relativo maximo de h con alfa 1).
TAU_MIN, TAU_MAX = 0.1, 2.0
# Multiplicador del min_p del borrador (A2): rango (se recorta al fijarlo).
MINP_MIN, MINP_MAX = 1.0, 16.0
TOPE_NORMA = 1.0
# Memoria corta (DFlash2-plus etapa 1): tokens de la ventana y rango del empujon
# beta (unidades de logit; se recorta al fijarlo).
MEMORIA_N_MIN, MEMORIA_N_MAX = 32, 2048
MEMORIA_N_USO_MIN = 16
BETA_MIN, BETA_MAX = 0.0, 8.0
# Formas del peso del empujon (por tramo), vida del puntaje por palabra (tokens; 0:
# sin memoria de repeticiones) y tope del puntaje en la forma ``lista``.
FORMAS = ("plana", "decae", "lista")
VIDA_MAX = 65536.0
TOPE_PUNTAJE = 3.0
# Posiciones del borrador en cadena: las del servidor (``num_speculative_tokens``),
# hasta ``POSICIONES_MAX``; cada paso verifica P + 1 filas. Candidatos del selector
# (DFlash2 del Qwen4): fijos.
POSICIONES_MAX = 16
CANDIDATOS = 16

# Tokens del Qwen4 que mueven el tramo.
ESPECIALES = 248044      # desde aca, los tokens agregados del tokenizador
ABRE_PENSAR = 248068     # <think> (lo pone la plantilla en el prompt)
CIERRA_PENSAR = 248069   # </think>
ABRE_HERRAMIENTA = 248058  # <tool_call>
CIERRA_HERRAMIENTA = 248059  # </tool_call>
FIN = 248046             # <|im_end|>

# Fragmentos de la captura: uno cada tantos pasos o tantos segundos.
FRAGMENTO_PASOS = 50_000
FRAGMENTO_SEGUNDOS = 600.0
# Filas en la cola del escritor; llena, se descarta (nunca se frena el servidor).
COLA_MAX = 4096
# Con menos de esto libre en el disco de la corrida, la captura descarta (motivo
# ``disco``) en vez de escribir.
MIN_LIBRE_GB = 50.0
# Version del formato de la corrida (seccion 4 del contrato).
FORMATO = 1

# Nombre de la carpeta de la corrida de este arranque: lo fija el primer proceso que
# la pide (el de la API, antes de lanzar el motor) y lo heredan los hijos. No es una
# opcion: no se declara en envs.py (cambia en cada arranque y moveria la huella de
# torch.compile).
VARIABLE_CORRIDA = "VLLM_Q4_VIVO_CORRIDA"
# Clave en ``SamplingParams.extra_args`` con el indice local del pedido (lo pone la
# API y lo lee el worker; no cambia el muestreo).
CLAVE_PEDIDO = "q4_vivo_pedido"
# Clave en ``extra_args`` con el por ciento de control vigente cuando el pedido entro
# a la API (``/vivo/control`` lo cambia en caliente): el grupo de un pedido se
# decide una vez y todos los procesos lo calculan igual. Sin la clave (pedidos que
# no pasan por ``entrada_chat``), el de ``VLLM_Q4_VIVO_CONTROL``.
CLAVE_CONTROL = "q4_vivo_control"


def activo() -> bool:
    from vllm import envs

    return bool(envs.VLLM_Q4_VIVO)


def nivel_captura() -> int:
    from vllm import envs

    n = int(envs.VLLM_Q4_VIVO_CAPTURA)
    if n not in (0, 1, 2):
        raise ValueError(f"VLLM_Q4_VIVO_CAPTURA={n}: va 0, 1 o 2")
    return n


def por_ciento_control() -> int:
    from vllm import envs

    n = int(envs.VLLM_Q4_VIVO_CONTROL)
    if not 0 <= n <= 100:
        raise ValueError(f"VLLM_Q4_VIVO_CONTROL={n}: va de 0 a 100")
    return n


def memoria() -> int:
    """Tope de palabras de la lista de la memoria corta, o 0 si esta apagada
    (``VLLM_Q4_VIVO_MEMORIA_N``: 0 o sin definir, apagada). Pide ``VLLM_Q4_VIVO``."""
    from vllm import envs

    n = int(envs.VLLM_Q4_VIVO_MEMORIA_N)
    if n == 0:
        return 0
    if not envs.VLLM_Q4_VIVO:
        raise ValueError("VLLM_Q4_VIVO_MEMORIA_N: pide VLLM_Q4_VIVO=1")
    if not MEMORIA_N_MIN <= n <= MEMORIA_N_MAX:
        raise ValueError(f"VLLM_Q4_VIVO_MEMORIA_N={n}: va de {MEMORIA_N_MIN} a "
                         f"{MEMORIA_N_MAX}")
    return n


# Pares (sucesores por token anterior, ``VLLM_Q4_VIVO_PARES_N``): claves de la tabla
# por pedido y sucesores por clave.
PARES_N_MIN, PARES_N_MAX = 256, 65536
PARES_S = 4


def pares() -> int:
    """Claves de la tabla de pares por pedido, o 0 si esta apagada
    (``VLLM_Q4_VIVO_PARES_N``: 0 o sin definir). Pide la memoria corta."""
    from vllm import envs

    n = int(envs.VLLM_Q4_VIVO_PARES_N)
    if n == 0:
        return 0
    if not memoria():
        raise ValueError("VLLM_Q4_VIVO_PARES_N: pide VLLM_Q4_VIVO_MEMORIA_N")
    if not PARES_N_MIN <= n <= PARES_N_MAX or n & (n - 1):
        raise ValueError(f"VLLM_Q4_VIVO_PARES_N={n}: potencia de 2 de "
                         f"{PARES_N_MIN} a {PARES_N_MAX}")
    return n


# Capa correctora (``VLLM_Q4_VIVO_CORRECTOR``): tabla de n-gramas por pedido.
LARGO_N_MIN, LARGO_N_MAX = 4096, 1 << 22


def corrector() -> dict | None:
    """La capa correctora del borrador o None si esta apagada
    (``VLLM_Q4_VIVO_CORRECTOR``): ``{"tope", "largo_n", "disco_gb"}``. Pide la
    memoria corta."""
    from vllm import envs

    if not envs.VLLM_Q4_VIVO_CORRECTOR:
        return None
    if not memoria():
        raise ValueError("VLLM_Q4_VIVO_CORRECTOR: pide VLLM_Q4_VIVO_MEMORIA_N")
    tope = float(envs.VLLM_Q4_VIVO_CORRECTOR_TOPE)
    if not 0 < tope < float("inf"):
        raise ValueError(f"VLLM_Q4_VIVO_CORRECTOR_TOPE={tope}: va un numero > 0")
    n = int(envs.VLLM_Q4_VIVO_LARGO_N)
    if not LARGO_N_MIN <= n <= LARGO_N_MAX or n & (n - 1):
        raise ValueError(f"VLLM_Q4_VIVO_LARGO_N={n}: potencia de 2 de {LARGO_N_MIN} "
                         f"a {LARGO_N_MAX}")
    disco = float(envs.VLLM_Q4_VIVO_CORRECTOR_DISCO_GB)
    if not disco > 0:
        raise ValueError(f"VLLM_Q4_VIVO_CORRECTOR_DISCO_GB={disco}: va > 0")
    oc = int(envs.VLLM_Q4_VIVO_CORRECTOR_OCULTA)
    if not 16 <= oc <= 256 or oc & (oc - 1):
        raise ValueError(f"VLLM_Q4_VIVO_CORRECTOR_OCULTA={oc}: potencia de 2 de 16 "
                         "a 256")
    e = int(envs.VLLM_Q4_VIVO_CORRECTOR_ESTADO)
    if e and (not 8 <= e <= 128 or e & (e - 1)):
        raise ValueError(f"VLLM_Q4_VIVO_CORRECTOR_ESTADO={e}: 0 (apagado) o potencia "
                         "de 2 de 8 a 128")
    return {"tope": tope, "largo_n": n, "disco_gb": disco, "oculta": oc,
            "estado": e}


def copia() -> bool:
    """Los contadores de la copia (``copia.py``, ``VLLM_Q4_VIVO_COPIA``; apagados por
    defecto): solo cuentan, no cambian la propuesta. Piden ``VLLM_Q4_VIVO``."""
    from vllm import envs

    if not envs.VLLM_Q4_VIVO_COPIA:
        return False
    if not envs.VLLM_Q4_VIVO:
        raise ValueError("VLLM_Q4_VIVO_COPIA: pide VLLM_Q4_VIVO=1")
    return True


def cabeza() -> bool:
    """La capa int8 de la cabeza del borrador (``cabeza_i8.py``,
    ``VLLM_Q4_VIVO_CABEZA``; desactivada por defecto). Pide ``VLLM_Q4_VIVO``."""
    from vllm import envs

    if not envs.VLLM_Q4_VIVO_CABEZA:
        return False
    if not envs.VLLM_Q4_VIVO:
        raise ValueError("VLLM_Q4_VIVO_CABEZA: pide VLLM_Q4_VIVO=1")
    return True


def tabla() -> bool:
    """La tabla R2 en el lugar de g de la capa correctora (``tabla_r2.py``,
    ``VLLM_Q4_VIVO_TABLA``; desactivada por defecto). Pide la capa correctora."""
    from vllm import envs

    if not envs.VLLM_Q4_VIVO_TABLA:
        return False
    if not (envs.VLLM_Q4_VIVO and envs.VLLM_Q4_VIVO_CORRECTOR):
        raise ValueError("VLLM_Q4_VIVO_TABLA: pide VLLM_Q4_VIVO=1 y "
                         "VLLM_Q4_VIVO_CORRECTOR")
    return True


def tabla_disposicion():
    """La disposicion de la tabla R2 (``tabla_r2_formato.Disposicion``): una
    compartida de 2^``VLLM_Q4_VIVO_TABLA_BITS`` (10 por defecto) o, con
    ``VLLM_Q4_VIVO_TABLA_SEPARADAS``, las tres del estudio."""
    from vllm import envs
    from vllm.idiotsavant.vivo.tabla_r2_formato import Disposicion

    return Disposicion(not envs.VLLM_Q4_VIVO_TABLA_SEPARADAS,
                       int(envs.VLLM_Q4_VIVO_TABLA_BITS))


def tope_norma() -> float:
    """``VLLM_Q4_VIVO_TOPE_NORMA`` (vacia: ``TOPE_NORMA``): tope de la norma
    espectral de ``A @ B`` de una capa que se carga en una ranura."""
    from vllm import envs

    crudo = envs.VLLM_Q4_VIVO_TOPE_NORMA
    if not crudo:
        return TOPE_NORMA
    x = float(crudo)
    if not x > 0 or x == float("inf"):
        raise ValueError(f"VLLM_Q4_VIVO_TOPE_NORMA={crudo}: va un numero positivo")
    return x


def datos() -> pathlib.Path:
    if os.environ.get("DATOS"):
        return pathlib.Path(os.environ["DATOS"])
    # vllm/idiotsavant/vivo/opciones.py -> raiz del arbol -> ../datos
    return (pathlib.Path(__file__).resolve().parents[3].parent / "datos")


def carpeta_base() -> pathlib.Path:
    from vllm import envs

    if envs.VLLM_Q4_VIVO_DIR:
        return pathlib.Path(envs.VLLM_Q4_VIVO_DIR)
    return datos() / "t" / "borrador_vivo" / "corridas"


def raiz_corrector() -> pathlib.Path:
    """Raiz de la captura liviana de la capa correctora (una carpeta por arranque):
    ``VLLM_Q4_VIVO_CORRECTOR_DIR`` o, sin definir, ``corrector_vivo`` al lado de la
    carpeta base de las corridas (la del engine)."""
    from vllm import envs

    if envs.VLLM_Q4_VIVO_CORRECTOR_DIR:
        return pathlib.Path(envs.VLLM_Q4_VIVO_CORRECTOR_DIR)
    return carpeta_base().parent / "corrector_vivo"


_SUFIJO_INTERNO = re.compile(r"-[0-9a-f]{8}$")


def id_externo(req_id_interno: str) -> str:
    """El id que dio la API, desde el que ve el motor: este le suma ``-`` y 8
    hexadecimales al azar (``InputProcessor.assign_request_id``), salvo con
    ``VLLM_DISABLE_REQUEST_ID_RANDOMIZATION``. Asi el grupo es el mismo en la API y
    en los dos rangos."""
    from vllm import envs

    if envs.VLLM_DISABLE_REQUEST_ID_RANDOMIZATION:
        return req_id_interno
    return _SUFIJO_INTERNO.sub("", req_id_interno, count=1)


def hash_pedido(id_ext: str) -> int:
    """Hash de 63 bits del id externo (blake2b, igual en todos los procesos)."""
    d = hashlib.blake2b(id_ext.encode(), digest_size=8).digest()
    return int.from_bytes(d, "little") >> 1


def grupo(id_ext: str, por_ciento: int) -> int:
    """``CONTROL`` para el ``por_ciento`` de los pedidos, por el hash del id
    externo."""
    return CONTROL if hash_pedido(id_ext) % 100 < por_ciento else VIVO


def por_ciento_del_pedido(extra_args, defecto: int) -> int:
    """El por ciento de control con el que entro el pedido (``CLAVE_CONTROL``) o
    ``defecto``."""
    v = (extra_args or {}).get(CLAVE_CONTROL)
    if isinstance(v, bool) or not isinstance(v, int) or not 0 <= v <= 100:
        return defecto
    return v
