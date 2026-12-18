# SPDX-License-Identifier: Apache-2.0
"""Formato compartido de la capa correctora en vivo del borrador (DFlash2-plus):
la fuente unica de las senales, de la normalizacion, del archivo de pesos y de los
fragmentos de la captura liviana. Lo importan el engine (``corrector.py``) y el
entrenador en vivo (``tools/idiotsavant/qwen4/vivo/``). Solo numpy y safetensors.

La capa, en el envoltorio del Qwen4 antes del recorrido (dentro del grafo):

    s'[j, prev, k] = pares[j, prev, k] + tau_j * T * clip(g(z), -G, G)
    g(z) = w2 . relu(W1 z + b1) + b2,  z = [x (D), tramo uno-caliente (3), j (P)]

``pares`` es la matriz del selector [P, 16, 16] con el empujon de la lista ya
sumado en la cabeza; g va ANTES de las penalizaciones, los filtros y tau (que
siguen en el recorrido). En j = 0 solo la fila del ancla (prev = 0) cuenta.
Con ``w2`` y ``b2`` en cero, g = 0 y el borrador es el de siempre (bit a bit).

Formato 2 (con el estado del DFlash2; ``VLLM_Q4_VIVO_CORRECTOR_ESTADO`` en el
engine): ``z = [x (D), tramo (3), j (P), r_j (E)]`` con ``r_j = relu(A h_j + a)``,
``h_j`` [H] el estado final de la posicion j antes de la cabeza (el ``h5`` de la
captura completa; uno por posicion, el mismo en las 16 x 16 celdas), ``A`` [E, H] y
``a`` [E]. Una capa de formato 1 en un engine con estado es la de formato 2 con
``A``, ``a`` y las columnas de ``r`` de ``W1`` en cero (g igual en bits).

Senales ``x`` por (j, prev, k), en el orden de ``SENALES_VIVO``. Notacion:
``s_sin = pares[j, prev, :] - w`` con w el peso de la lista de cada candidato en j
(beta, forma, decaimiento y factor de cruce; el maximo entre listas), y ``q =
softmax_16(s_sin / (tau_j T))`` (T = 1 si T = 0), sin penalizaciones ni filtros.
``s_sin`` es una aproximacion de «sin empujon», no el puntaje sin empujon: w no
lleva el factor de las correcciones ``(1 + g corr)`` ni el empujon de pares de la
posicion 0, y se resta en las unidades de ``pares`` cuando el empujon se sumo a los
logits de la cabeza antes de la escala y del tope suave (exacto solo con escala 1
y sin tope suave). El contexto de ``largo`` es ``CONTEXTO_LARGO``.
"""

from __future__ import annotations

import hashlib
import json
import pathlib

import numpy as np

K = 16                 # candidatos por posicion
P = 7                  # posiciones del borrador (7 tokens por paso)
NT = 3                 # tramos: pensamiento, respuesta, herramienta
OCULTA = 16            # unidades de la capa oculta por defecto (las de cero())
# version de la definicion de las senales (NORMALIZACION y CONTEXTO_LARGO): unos
# pesos o una captura de otra no se usan. Version 2 (16-12): sin sig_pri ni sig_pri2
# (usaban el puesto entre los 16). Version 3 (16-12): ``largo`` en j >= 2 solo con
# prev (sin el camino por la memoria). Version 4 (17-12): solo las 6 senales con
# peso (fuera las de la lista salvo lq_sin, suc, veces_par, sig_n y sig_hay). Version
# 5 (18-12): las 6 y la copia (``copia``, ``copia_hay``; pide VLLM_Q4_VIVO_COPIA).
# Version 6 (18-12, orden del dueno): las 6 de la 4 (sin la copia: no aportaba en la
# ablacion) y la log p del Qwen4 en la cola del paso anterior (``qw_prev``,
# ``qw_prev_hay``, ``qw_top``; ``qwprev.py``, va con la capa). Desde la 3 cada
# fragmento la anota en ``SENALES_ARCHIVO``; sin el archivo se deduce de la cantidad
# de senales
SENALES_VERSION = 6
D_POR_VERSION = {1: 19, 2: 17, 3: 17, 4: 6, 5: 8, 6: 9}   # senales por candidato
SENALES_ARCHIVO = "senales.txt"
ESTADO_MAX = 128       # E (unidades de r_j) maximo del formato 2
FORMATO_SIN, FORMATO_ESTADO = 1, 2
OCULTA_MAX = 256       # tope del arranque (VLLM_Q4_VIVO_CORRECTOR_OCULTA, 64 por
                       # defecto): una capa de oculta <= la del arranque entra en
                       # una ranura rellenada con ceros (w2 = 0 no aporta)
LARGO_MAX = 8          # largo de coincidencia: tope

SENALES_VIVO = (
    # la q del borrador sin empujon
    "lq_sin",       # 0
    # termino de par del selector
    "par",          # 1
    # coincidencia con todo lo emitido en el pedido
    "largo",        # 2
    # la posicion siguiente si se elige k
    "sig_qmax",     # 3
    "sig_ent",      # 4
    "sig_lse",      # 5
    # la log p del Qwen4 en la cola del paso anterior (``qwprev.py``; tokens
    # literales, ver CONTEXTO_QWPREV)
    "qw_prev",      # 6
    "qw_prev_hay",  # 7
    "qw_top",       # 8
)
D = len(SENALES_VIVO)          # 9
ENTRADA = D + NT + P           # 19: [x, tramo uno-caliente, j uno-caliente]

NORMALIZACION = {
    "lq_sin": "max(log q_k, -30) / 10 (q de s_sin: aproximado, ver arriba)",
    "par": "(pares[j, prev, k] - unario[j, k]) / 10 (en j = 0, el del ancla)",
    "largo": "L / 8: el mayor n <= 8 tal que los n tokens anteriores seguidos de k "
             "ya aparecieron en todo lo emitido del pedido (contexto: "
             "CONTEXTO_LARGO)",
    "sig_qmax": "max de q' = softmax_16(pares[j + 1, k, :] / (tau_{j+1} T)); 0 si "
                "j = P - 1",
    "sig_ent": "entropia de q' / log 16; 0 si j = P - 1",
    "sig_lse": "clip(lse_k - media_k' lse_k', -30, 30) / 10, lse de "
               "pares[j + 1, k, :] / (tau_{j+1} T); 0 si j = P - 1",
    "qw_prev": "max(lp, -30) / 10 con lp la log p del Qwen4 del token k (literal) en "
               "las filas guardadas para j (CONTEXTO_QWPREV: los 16 y el mas probable "
               "de cada fila; en mas de una, la mayor); 0 si no esta",
    "qw_prev_hay": "1 si el token k esta en alguna fila guardada para j; si no 0",
    "qw_top": "1 si k es el token mas probable del Qwen4 (todo el vocabulario) de "
              "alguna fila guardada para j; si no 0",
}

CONTEXTO_QWPREV = ("al final de cada verificacion, en todos los rangos, ``qwprev.py`` "
                   "guarda por ranura, para cada j del paso que viene, la fila i = ns "
                   "+ j de la cadena verificada (mientras i < nb, el largo de la "
                   "cadena): sus 16 candidatos con la log p que les dio el Qwen4 (los "
                   "logits procesados del rechazo) y el token mas probable de todo el "
                   "vocabulario con su log p; n = filas guardadas (0 al entrar un "
                   "pedido y en su primer paso). Con el arbol y la hoja del nodo del "
                   "corte no aceptada, la fila de esa hoja es una segunda fuente para "
                   "j = 0; con la hoja aceptada sirven las filas de la cadena tau + 2 "
                   "+ j (las demas hojas no se usan). Aproximado: la fila i vio el "
                   "token rechazado del paso anterior")

CONTEXTO_LARGO = ("contexto de (j, prev = p), el mas nuevo primero: j = 0, lo emitido "
                  "(hasta 8 tokens); j = 1, p y lo emitido (exacto); j >= 2, solo p "
                  "(un token: L en {0, 1}; sin camino ni historia detras)")

# --- pesos ---------------------------------------------------------------------------
def formas(oculta: int, estado: int = 0, H: int = 0) -> dict[str, tuple[int, ...]]:
    """Formas de los pesos de una capa con ``oculta`` unidades (y, en el formato 2,
    ``estado`` = E unidades de r_j sobre un estado de ``H``)."""
    f = {"W1": (oculta, ENTRADA + estado), "b1": (oculta,), "w2": (oculta,),
         "b2": (1,)}
    if estado:
        f |= {"A": (estado, H), "a": (estado,)}
    return f


PESOS = formas(OCULTA)      # nombres y formas por defecto
PESOS_MAX_BYTES = 4 << 20   # con A [E, H]: 32 x 2048 float32 = 256 KB


def entrada(x: np.ndarray, tramo: np.ndarray, j: np.ndarray,
            r: np.ndarray | None = None) -> np.ndarray:
    """z [..., ENTRADA (+ E)] de las senales ``x`` [..., D], el tramo y la posicion
    (enteros con la forma de ``x[..., 0]``) y, en el formato 2, ``r`` [..., E]
    (``estado_r``, ya repetido en las celdas)."""
    x = np.asarray(x, np.float32)
    t = np.eye(NT, dtype=np.float32)[np.asarray(tramo, np.int64)]
    p = np.eye(P, dtype=np.float32)[np.asarray(j, np.int64)]
    partes = [x, t, p] + ([] if r is None else [np.asarray(r, np.float32)])
    return np.concatenate(partes, -1)


def estado_r(pesos: dict[str, np.ndarray], h: np.ndarray) -> np.ndarray:
    """r = relu(A h + a) (float32): ``h`` [..., H] -> [..., E]."""
    return np.maximum(np.asarray(h, np.float32) @ pesos["A"].T + pesos["a"], 0.0)


def g(pesos: dict[str, np.ndarray], z: np.ndarray) -> np.ndarray:
    """Referencia de g (float32): ``z`` [..., ENTRADA] -> [...]; sin recorte."""
    h = np.maximum(z.astype(np.float32) @ pesos["W1"].T + pesos["b1"], 0.0)
    return h @ pesos["w2"] + pesos["b2"][0]


def cero(semilla: int = 0, escala: float = 0.1,
         oculta: int = OCULTA) -> dict[str, np.ndarray]:
    """Pesos iniciales: la ultima capa en cero (g = 0, el borrador de siempre) y la
    primera al azar chica (para que el entrenamiento pueda moverla)."""
    r = np.random.default_rng(semilla)
    f = formas(oculta)
    return {"W1": (r.standard_normal(f["W1"]) * escala / np.sqrt(ENTRADA))
            .astype(np.float32),
            "b1": np.zeros(f["b1"], np.float32),
            "w2": np.zeros(f["w2"], np.float32),
            "b2": np.zeros(f["b2"], np.float32)}


def oculta_de(pesos: dict[str, np.ndarray]) -> int:
    return int(np.asarray(pesos["W1"]).shape[0])


def estado_de(pesos: dict[str, np.ndarray]) -> tuple[int, int]:
    """(E, H) de unos pesos; (0, 0) en el formato 1."""
    if "A" not in pesos:
        return 0, 0
    a = np.asarray(pesos["A"])
    return (int(a.shape[0]), int(a.shape[1])) if a.ndim == 2 else (-1, -1)


def metadatos(version: int, oculta: int = OCULTA, estado: int = 0,
              H: int = 0) -> dict[str, str]:
    m = {"senales": ",".join(SENALES_VIVO), "contexto": f"tramo{NT},j{P}",
         "senales_version": str(SENALES_VERSION),
         "P": str(P), "oculta": str(int(oculta)), "version": str(int(version)),
         "formato": str(FORMATO_ESTADO if estado else FORMATO_SIN)}
    if estado:
        m |= {"estado": str(int(estado)), "H": str(int(H))}
    return m


def escribir_pesos(ruta: str | pathlib.Path, pesos: dict[str, np.ndarray],
                   version: int) -> str:
    """Escribe el safetensors (float32, con los metadatos) y devuelve su sha256.
    Se escribe a un temporal y se renombra (el engine nunca lee uno a medias)."""
    from safetensors.numpy import save

    validar_pesos(pesos)
    datos = save({k: np.ascontiguousarray(pesos[k], np.float32) for k in pesos},
                 metadata=metadatos(version, oculta_de(pesos), *estado_de(pesos)))
    ruta = pathlib.Path(ruta)
    tmp = ruta.with_name(ruta.name + ".tmp")
    tmp.write_bytes(datos)
    tmp.replace(ruta)
    return hashlib.sha256(datos).hexdigest()


def validar_pesos(pesos: dict[str, np.ndarray], oculta_max: int = OCULTA_MAX,
                  estado_max: int = ESTADO_MAX) -> int:
    """Claves, formas (oculta de 1 a ``oculta_max``; en el formato 2, E de 1 a
    ``estado_max``) y valores finitos; devuelve la oculta."""
    claves = set(PESOS) | ({"A", "a"} if "A" in pesos or "a" in pesos else set())
    if set(pesos) != claves:
        raise ValueError(f"pesos: claves {sorted(pesos)}; van {sorted(claves)}")
    w1 = np.asarray(pesos["W1"])
    if w1.ndim != 2:
        raise ValueError(f"pesos: W1 {w1.shape}; va (oculta, {ENTRADA})")
    h = int(w1.shape[0])
    if not 1 <= h <= oculta_max:
        raise ValueError(f"pesos: oculta {h}; va de 1 a {oculta_max}")
    e, H = estado_de(pesos)
    if "A" in pesos and not (1 <= e <= estado_max and H >= 1):
        raise ValueError(f"pesos: A {np.asarray(pesos['A']).shape}; va (E, H) con E "
                         f"de 1 a {estado_max}")
    for k, forma in formas(h, e, H).items():
        a = np.asarray(pesos[k])
        if a.shape != forma:
            raise ValueError(f"pesos: {k} {a.shape}; va {forma}")
        if not np.isfinite(a).all():
            raise ValueError(f"pesos: {k} con valores no finitos")
    return h


def leer_pesos(datos: bytes, oculta_max: int = OCULTA_MAX) -> dict:
    """De los bytes de un safetensors: ``{"pesos": {..float32..}, "version",
    "oculta", "sha256"}``; ``ValueError`` con el motivo si no sirve (claves, formas,
    tipo, oculta > ``oculta_max``, metadatos distintos de ``metadatos``, valores no
    finitos)."""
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
    for k in t:
        if t[k].dtype != np.float32:
            raise ValueError(f"pesos: {k} en {t[k].dtype}; va float32")
    sv = meta.get("senales_version")
    if sv != str(SENALES_VERSION):
        raise ValueError(f"pesos: version de senales {sv!r}; va {SENALES_VERSION!r} "
                         f"({D} senales: {','.join(SENALES_VIVO)}); una capa de "
                         "otra version no se convierte, se entrena de cero")
    h = validar_pesos(t, oculta_max)
    try:
        version = int(meta.get("version", ""))
    except ValueError:
        raise ValueError("pesos: metadato version ausente o no entero") from None
    e, H = estado_de(t)
    esperado = metadatos(version, h, e, H)
    for k, v in esperado.items():
        if meta.get(k) != v:
            raise ValueError(f"pesos: metadato {k} {meta.get(k)!r}; va {v!r}")
    return {"pesos": {k: np.asarray(t[k], np.float32) for k in t},
            "version": version, "oculta": h, "estado": e, "H": H,
            "formato": FORMATO_ESTADO if e else FORMATO_SIN,
            "sha256": hashlib.sha256(datos).hexdigest()}


# --- captura liviana ------------------------------------------------------------------
# Una fila = una propuesta de un pedido unida con su verificacion (solo el rango 0).
# Version 1: sin ``nb``. Version 2 (16-12): ``nb``, el largo del borrador verificado
# en ese paso (el planificador lo recorta cerca del fin; 0 = paso sin borrador).
CAPTURA_VERSION = 2
_META_CAMPOS = [
    ("t_ns", "<i8"), ("paso", "<i8"), ("pedido", "<i8"), ("tramo", "u1", (P,)),
    ("grupo", "u1"), ("ns", "u1"), ("temp", "<f4"), ("tau", "<f4", (P,)),
    ("ranura", "u1"), ("version", "<i4"), ("rep", "<f4"), ("frec", "<f4"),
    ("pres", "<f4"), ("min_p", "<f4"), ("minp_mult", "<f4", (P,)), ("top_k", "<i4"),
    ("top_p", "<f4"), ("tope", "<f4"),   # tope: el G servido en ese paso
]
META_V1 = np.dtype(_META_CAMPOS)
META = np.dtype(_META_CAMPOS + [("nb", "u1")])
# {archivo: (forma de una fila, dtype)} de un fragmento (ademas de ``meta.npy``)
CAMPOS = {
    "cand": ((P, K), np.dtype("<i4")),        # candidatos
    "idx": ((P,), np.dtype("i1")),            # indice elegido en cada j
    "s": ((P, K), np.dtype("<f4")),           # pares de la fila recorrida, sin g
    "x": ((P, K, D), np.dtype("<f2")),        # senales servidas de esa fila
    "g": ((P, K), np.dtype("<f2")),           # g servida (ya recortada)
    "pen_cuenta": ((P, K), np.dtype("<i2")),  # conteos de las penalizaciones
    "pen_prompt": ((P, K), np.dtype("u1")),   # bit del prompt
    "lp": ((P, K), np.dtype("<f4")),          # log p del Qwen4 en cand (NaN: no)
    "emit": ((P + 1,), np.dtype("<i4")),      # emitidos (-1 de relleno)
}
# Con el arbol del Qwen4 (``VLLM_Q4_ARBOL_FORMA`` con la capa en vivo, DECISIONES
# 84), opcionales: todos o ninguno. ``hoja_*`` van en la posicion j en la que la hoja
# es la alternativa del token de la cadena (su nodo); ``lp_hoja`` (la fila de la
# hoja) en la posicion j + 1: los 16 de j + 1 con anterior = la hoja. Con la hoja
# aceptada (origen BONO) la captura ya puso en ``idx[j]`` la hoja y en ``s``, ``x``,
# ``g`` y ``lp`` de j + 1 su fila, y ``origen[j + 1]`` = BONO: el camino de la fila
# es el emitido. De las de origen FUERA (padre aceptado, hoja no) y SIN_PADRE queda
# solo ``lp_hoja`` (desde el 17-12 sin ``s_hoja``, ``x_hoja`` ni ``g_hoja``: el
# entrenador no las usaba fuera de ``--fuera-de-camino``, que se saco). CIERRE: la
# posicion real de la hoja cierra un grupo de 4 de QSA (``aceptar`` no la acepta; no
# se entrena). SIN_CORRESPONDENCIA: la fila de hoja del
# paso no es la capturada al proponer (token distinto o fuera de los 16): no se usa y
# se cuenta (``[Q4 VIVO ARBOL]``).
HOJA_SIN, HOJA_BONO, HOJA_FUERA, HOJA_SIN_PADRE = 0, 1, 2, 3  # hoja_origen
HOJA_CIERRE, HOJA_SIN_CORRESPONDENCIA = 4, 5
ORIGEN_CADENA, ORIGEN_BONO = 0, 1                             # origen
CAMPOS_ARBOL = {
    "hoja_idx": ((P,), np.dtype("i1")),       # indice de la hoja en cand[j] (-1)
    "hoja_tok": ((P,), np.dtype("<i4")),      # token de la hoja (-1: sin hoja)
    "hoja_origen": ((P,), np.dtype("u1")),    # HOJA_* (SIN: no se verifico)
    # 1: el paso la evaluo (corte en j); 2: la evaluo y era la hoja determinista
    # con un solo candidato (VLLM_Q4_ARBOL_HOJA_UNICA)
    "hoja_eval": ((P,), np.dtype("u1")),
    "origen": ((P,), np.dtype("u1")),         # ORIGEN_* de cada posicion
    "lp_hoja": ((P, K), np.dtype("<f4")),     # log p del Qwen4 de la fila de la hoja
}
# opcional, con el arbol: el indice de la cadena en el nodo j cuando la hoja de j se
# acepto (``idx[j]`` pasa a ser el de la hoja); en las otras posiciones no vale (la
# cadena esta en ``idx``). Lo usa el entrenador para la regla del residuo de la hoja.
CAMPO_IDX_CADENA = "idx_cadena"
IDX_CADENA = ((P,), np.dtype("i1"))
# opcional, solo con el estado (formato 2): h [P, H] en bf16 guardado como sus bits
# int16 (como el ``h5`` de la captura completa; ``h_float32`` lo pasa a float32)
CAMPO_H = "h"
# opcionales, con la capa int8 de la cabeza del borrador (``VLLM_Q4_VIVO_CABEZA``,
# ``cabeza_i8.py``): todos o ninguno. ``xq``/``sx``: la entrada de la capa (la salida
# de SK-42bf, int8 por token y su escala) de cada posicion; ``cab_version``: la
# version de la capa en servicio al proponer. Solo se leen con ``cabeza=True``.
HS_CABEZA = 2048
CAMPOS_CABEZA = {
    "xq": ((P, HS_CABEZA), np.dtype("i1")),
    "sx": ((P,), np.dtype("<f4")),
    "cab_version": ((), np.dtype("<i4")),
}
# Estado oculto del target (opcional; permite entrenar cabeza_i8 sin emular lm_head)
CAMPOS_HTARGET = {
    "htq": ((P, HS_CABEZA), np.dtype("i1")),
    "sht": ((P,), np.dtype("<f4")),
}
FRAGMENTO_FILAS = 2000
DISCO_TOPE_GB = 20.0
PARCIAL = ".parcial"


def bytes_por_fila(H: int = 0, cabeza: bool = False) -> int:
    """Bytes de una fila; con ``H`` > 0, con el campo ``h`` [P, H] (2 bytes); con
    ``cabeza``, con los de ``CAMPOS_CABEZA``."""
    extra = (sum(int(np.prod(f)) * d.itemsize for f, d in CAMPOS_CABEZA.values())
             if cabeza else 0)
    return (META.itemsize + sum(int(np.prod(f)) * d.itemsize
                                for f, d in CAMPOS.values()) + 2 * P * H + extra)


def verificadas(meta: np.ndarray) -> np.ndarray:
    """[n, P] bool: las posiciones verificadas CONTRA UNA PROPUESTA del borrador, j <
    min(ns, nb). La posicion j = nb (todo el borrador aceptado: el token extra del
    Qwen4) no tuvo propuesta verificada y queda afuera; un paso sin borrador (nb =
    0) no tiene ninguna."""
    lim = np.minimum(meta["ns"].astype(np.int64), meta["nb"].astype(np.int64))
    return np.arange(P)[None, :] < np.minimum(lim, P)[:, None]


def h_float32(h: np.ndarray) -> np.ndarray:
    """Los bits bf16 (int16) del campo ``h`` como float32."""
    return (np.asarray(h, np.int16).astype(np.int32) << 16).view(np.float32)


def fragmentos(raiz: str | pathlib.Path) -> list[pathlib.Path]:
    """Los fragmentos cerrados de una raiz (``NNNNNN/``, sin los ``.parcial``), del
    mas viejo al mas nuevo."""
    raiz = pathlib.Path(raiz)
    if not raiz.is_dir():
        return []
    return sorted(d for d in raiz.iterdir()
                  if d.is_dir() and d.name.isdigit() and (d / "meta.npy").exists())


class SenalesDeOtraVersion(ValueError):
    """Un fragmento capturado con otra version de las senales (otro D)."""


def version_de_fragmento(d: str | pathlib.Path, n_senales: int) -> int | None:
    """La version de las senales de un fragmento: la de ``SENALES_ARCHIVO`` o, sin
    el archivo (anteriores a la 3), la de la cantidad de senales (17: la 2; 19: la
    1); None si no se sabe."""
    ruta = pathlib.Path(d) / SENALES_ARCHIVO
    if ruta.exists():
        try:
            return int(ruta.read_text().strip())
        except ValueError:
            return None
    return {19: 1, 17: 2}.get(int(n_senales))


def leer_fragmento(d: str | pathlib.Path,
                   x_otra_version: bool = False,
                   cabeza: bool = False) -> dict[str, np.ndarray]:
    """Los arreglos de un fragmento cerrado (``meta`` y ``CAMPOS``), con las formas
    y tipos comprobados (``x`` de otra version de las senales:
    ``SenalesDeOtraVersion``; con ``x_otra_version``, solo para medir lo que no usa
    las senales, se lee igual). Un ``meta`` de la version 1 (sin ``nb``) se lee con
    ``nb`` = P (lo que se suponia entonces: el chequeo de los 16 NaN sigue de
    defensa). Con ``cabeza``, tambien los de ``CAMPOS_CABEZA`` (ValueError si el
    fragmento no los trae)."""
    d = pathlib.Path(d)
    out = {"meta": np.load(d / "meta.npy")}
    if out["meta"].dtype == META_V1:
        m = np.zeros(len(out["meta"]), META)
        for k in META_V1.names:
            m[k] = out["meta"][k]
        m["nb"] = P
        out["meta"] = m
    elif out["meta"].dtype != META:
        raise ValueError(f"{d}: meta.npy con otro dtype")
    n = len(out["meta"])
    for k, (forma, dt) in CAMPOS.items():
        a = np.load(d / f"{k}.npy")
        if k == "x" and a.ndim == 4:
            ver = version_de_fragmento(d, a.shape[-1])
            if ver != SENALES_VERSION and x_otra_version:
                forma = (*forma[:2], a.shape[-1])
            elif ver != SENALES_VERSION:
                raise SenalesDeOtraVersion(
                    f"{d}: senales de la version {ver if ver else '?'} "
                    f"({a.shape[-1]} por candidato); va la {SENALES_VERSION} "
                    f"({D} senales): no se lee")
        if a.shape != (n, *forma) or a.dtype != dt:
            raise ValueError(f"{d}: {k}.npy {a.shape} {a.dtype}; va {(n, *forma)} "
                             f"{dt}")
        out[k] = a
    if (d / f"{CAMPO_H}.npy").exists():
        a = np.load(d / f"{CAMPO_H}.npy")
        if a.ndim != 3 or a.shape[:2] != (n, P) or a.dtype != np.dtype("<i2"):
            raise ValueError(f"{d}: h.npy {a.shape} {a.dtype}; va {(n, P, 'H')} "
                             "int16")
        out[CAMPO_H] = a
    if cabeza:
        for k, (forma, dt) in CAMPOS_CABEZA.items():
            if not (d / f"{k}.npy").exists():
                raise ValueError(f"{d}: sin {k}.npy (captura sin VLLM_Q4_VIVO_CABEZA)")
            a = np.load(d / f"{k}.npy")
            if k == "xq":
                if a.ndim != 3 or a.shape[:2] != (n, P) or a.shape[2] <= 0 or a.dtype != dt:
                    raise ValueError(f"{d}: xq.npy {a.shape} {a.dtype}; va {(n, P, 'HS')} {dt}")
            elif a.shape != (n, *forma) or a.dtype != dt:
                raise ValueError(f"{d}: {k}.npy {a.shape} {a.dtype}; va "
                                 f"{(n, *forma)} {dt}")
            out[k] = a
        if all((d / f"{k}.npy").exists() for k in CAMPOS_HTARGET):
            for k, (forma, dt) in CAMPOS_HTARGET.items():
                a = np.load(d / f"{k}.npy")
                if k == "htq":
                    if a.ndim != 3 or a.shape[:2] != (n, P) or a.shape[2] <= 0 or a.dtype != dt:
                        raise ValueError(f"{d}: htq.npy {a.shape} {a.dtype}")
                elif a.shape != (n, *forma) or a.dtype != dt:
                    raise ValueError(f"{d}: {k}.npy {a.shape} {a.dtype}")
                out[k] = a
    if all((d / f"{k}.npy").exists() for k in CAMPOS_ARBOL):
        for k, (forma, dt) in CAMPOS_ARBOL.items():
            a = np.load(d / f"{k}.npy")
            if a.shape != (n, *forma) or a.dtype != dt:
                raise ValueError(f"{d}: {k}.npy {a.shape} {a.dtype}; va "
                                 f"{(n, *forma)} {dt}")
            out[k] = a
        if all((d / f"{k}.npy").exists() for k in CAMPOS_HTARGET):
            for k, (forma, dt) in CAMPOS_HTARGET.items():
                a = np.load(d / f"{k}.npy")
                if k == "htq":
                    if a.ndim != 3 or a.shape[:2] != (n, P) or a.shape[2] <= 0 or a.dtype != dt:
                        raise ValueError(f"{d}: htq.npy {a.shape} {a.dtype}")
                elif a.shape != (n, *forma) or a.dtype != dt:
                    raise ValueError(f"{d}: {k}.npy {a.shape} {a.dtype}")
                out[k] = a
        if (d / f"{CAMPO_IDX_CADENA}.npy").exists():
            a = np.load(d / f"{CAMPO_IDX_CADENA}.npy")
            if a.shape != (n, *IDX_CADENA[0]) or a.dtype != IDX_CADENA[1]:
                raise ValueError(f"{d}: {CAMPO_IDX_CADENA}.npy {a.shape} {a.dtype}")
            out[CAMPO_IDX_CADENA] = a
    return out


def escribir_fragmento(raiz: str | pathlib.Path, numero: int,
                       arreglos: dict[str, np.ndarray]) -> pathlib.Path:
    """Escribe un fragmento entero (``NNNNNN.parcial`` y se renombra al final)."""
    raiz = pathlib.Path(raiz)
    tmp = raiz / f"{numero:06d}{PARCIAL}"
    tmp.mkdir(parents=True, exist_ok=False)
    n = len(arreglos["meta"])
    if arreglos["meta"].dtype != META:
        raise ValueError("meta: otro dtype")
    np.save(tmp / "meta.npy", arreglos["meta"])
    (tmp / SENALES_ARCHIVO).write_text(f"{SENALES_VERSION}\n")
    for k, (forma, dt) in CAMPOS.items():
        a = np.ascontiguousarray(arreglos[k])
        if a.shape != (n, *forma) or a.dtype != dt:
            raise ValueError(f"{k}: {a.shape} {a.dtype}; va {(n, *forma)} {dt}")
        np.save(tmp / f"{k}.npy", a)
    if CAMPO_H in arreglos:
        a = np.ascontiguousarray(arreglos[CAMPO_H])
        if a.ndim != 3 or a.shape[:2] != (n, P) or a.dtype != np.dtype("<i2"):
            raise ValueError(f"h: {a.shape} {a.dtype}; va {(n, P, 'H')} int16")
        np.save(tmp / f"{CAMPO_H}.npy", a)
    for grupo in (CAMPOS_CABEZA, CAMPOS_HTARGET, CAMPOS_ARBOL):
        if not all(k in arreglos for k in grupo):
            continue
        for k, (forma, dt) in grupo.items():
            a = np.ascontiguousarray(arreglos[k])
            if k in ("xq", "htq"):
                if a.ndim != 3 or a.shape[:2] != (n, P) or a.shape[2] <= 0 or a.dtype != dt:
                    raise ValueError(f"{k}: {a.shape} {a.dtype}; va {(n, P, 'HS')} {dt}")
            elif a.shape != (n, *forma) or a.dtype != dt:
                raise ValueError(f"{k}: {a.shape} {a.dtype}; va {(n, *forma)} {dt}")
            np.save(tmp / f"{k}.npy", a)
    if all(k in arreglos for k in CAMPOS_ARBOL):
        if CAMPO_IDX_CADENA in arreglos:
            a = np.ascontiguousarray(arreglos[CAMPO_IDX_CADENA])
            if a.shape != (n, *IDX_CADENA[0]) or a.dtype != IDX_CADENA[1]:
                raise ValueError(f"{CAMPO_IDX_CADENA}: {a.shape} {a.dtype}")
            np.save(tmp / f"{CAMPO_IDX_CADENA}.npy", a)
    fin = raiz / f"{numero:06d}"
    tmp.rename(fin)
    return fin


def _tam(d: pathlib.Path) -> int:
    return sum(f.stat().st_size for f in d.iterdir() if f.is_file())


def _borrar(d: pathlib.Path) -> None:
    for f in d.iterdir():
        f.unlink()
    d.rmdir()


def rotar(base: str | pathlib.Path, tope_gb: float = DISCO_TOPE_GB,
          en_curso: str | pathlib.Path | None = None) -> dict[str, int]:
    """Tope de disco de la captura liviana sobre ``base`` (una carpeta por arranque,
    ``base/<arranque>/NNNNNN``): borra los ``.parcial`` huerfanos (de arranques
    anteriores o caidas; ``en_curso``, el que se esta escribiendo, se respeta) y
    despues los fragmentos cerrados mas viejos (por fecha de cierre, de todos los
    arranques) hasta quedar bajo ``tope_gb``. Devuelve los borrados: ``fragmentos``,
    ``bytes``, ``parciales`` y ``bytes_parciales``."""
    base = pathlib.Path(base)
    out = {"fragmentos": 0, "bytes": 0, "parciales": 0, "bytes_parciales": 0}
    if not base.is_dir():
        return out
    actual = pathlib.Path(en_curso).resolve() if en_curso is not None else None
    cerrados = []
    for arr in sorted(d for d in base.iterdir() if d.is_dir()):
        for d in arr.iterdir():
            if not d.is_dir():
                continue
            if d.name.endswith(PARCIAL):
                if actual is not None and d.resolve() == actual:
                    continue
                t = _tam(d)
                _borrar(d)
                out["parciales"] += 1
                out["bytes_parciales"] += t
            elif d.name.isdigit() and (d / "meta.npy").exists():
                cerrados.append(((d / "meta.npy").stat().st_mtime, d))
    cerrados.sort()
    tams = [_tam(d) for _, d in cerrados]
    total, tope = sum(tams), int(tope_gb * (1 << 30))
    for (_, d), t in zip(cerrados, tams, strict=True):
        if total <= tope:
            break
        _borrar(d)
        total -= t
        out["fragmentos"] += 1
        out["bytes"] += t
    # limpiar carpetas de arranques que quedaron vacias
    for arr in sorted(d for d in base.iterdir() if d.is_dir()):
        try:
            if not any(arr.iterdir()):
                arr.rmdir()
        except OSError:
            pass
    return out


def pesos_a_orden(pesos: dict[str, np.ndarray]) -> dict[str, dict]:
    """Los pesos como viajan en la orden a los rangos (float32 exactos en base64)."""
    import base64

    return {k: {"forma": list(np.shape(v)),
                "b64": base64.b64encode(np.ascontiguousarray(v, "<f4").tobytes())
                .decode()} for k, v in pesos.items()}


def pesos_de_orden(d: dict) -> dict[str, np.ndarray]:
    import base64

    out = {}
    for k, v in d.items():
        a = np.frombuffer(base64.b64decode(v["b64"]), "<f4")
        out[k] = a.reshape([int(x) for x in v["forma"]]).copy()
    return out
