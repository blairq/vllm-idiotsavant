# SPDX-License-Identifier: Apache-2.0
"""El arbol reducido del Qwen4 en el model runner v2 (``VLLM_Q4_ARBOL``, desactivada por
defecto). No toca ``arbol_runner.py`` (el del 27B) ni ``opciones.py``: lo instala
``gdn_sk70_q4`` al cargar SK-97, solo con la opcion.

Forma: ``VLLM_Q4_ARBOL_HOJAS`` (los nodos de la cadena de los que cuelga una hoja, en
orden; vacia = la cadena) fijada a mano; ``arbol_q4.forma`` la ajusta por pedido a su
base. O ``VLLM_Q4_ARBOL_FORMA=1`` (etapa B, desactivada por defecto; no va con
``VLLM_Q4_ARBOL_HOJAS``): SK-101 la elige en la placa al proponer, por pedido, entre
``arbol_q4.FORMAS`` (la de mas aceptados esperados con las probabilidades del borrador
y su calibracion, nunca con una hoja en cierre de grupo con la base real del paso
siguiente) y SK-102 la aplica en ``armar`` sin pasar por la CPU. Sin hojas ni forma
elegida solo se instala el armado de los buffers (que deja la cadena): mismos bits y
mismo costo que sin la opcion.

Por paso, antes de armar los metadatos de atencion (``prepare_attn``):

- paso de verificacion uniforme (8 filas por pedido, sin prefill) y elegible (todos
  los pedidos en greedy, sin penalidades ni salida estructurada): se escriben
  ``padre`` (SK-97), ``salto`` (SK-98/SK-99) y ``retro`` (QSA y RoPE) y el token de
  cada hoja (el mejor candidato del borrador en la profundidad de la hoja que no es
  el de la cadena, guardado al proponer);
- cualquier otro paso: si el anterior escribio un arbol, esas filas vuelven a la
  cadena;
- ``camino`` (SK-97) y ``ventana`` (SK-98) de cada pedido: los que dejo la aceptacion
  del paso anterior (por ranura del pedido), y la ranura vuelve a la cadena.

Despues de ``prepare_inputs``: posiciones de RoPE (``rope_state``, mrope de la
candidata) = base + profundidad. Las ranuras de la KV siguen por fila.

Aceptacion (``rejection_sample``, solo en un paso con hojas): recorrido greedy, la
cadena primero y despues las hojas del nodo donde se corto, en orden de fila. Una
hoja aceptada termina el paso: su token, y el bono sale de su fila.

Compactacion (despues de muestrear, antes de proponer): para la hoja aceptada de fila
L y profundidad d, la fila L pasa a la d en los estados ocultos (los que lee el
borrador), la KV int8 de la atencion (516 B por token, con sus escalas) y el anillo
de claves crudas de QSA (con sus posiciones mrope); el GDN y la conv de la PLE la
toman en el paso siguiente por ``camino`` y ``ventana``. La cache comprimida no se
toca: una hoja nunca cierra grupo.
"""

from __future__ import annotations

import os
import time

import numpy as np
import torch

from vllm.idiotsavant import arbol_q4
from vllm.logger import init_logger

log = init_logger(__name__)

HOJAS = tuple(int(x) for x in os.environ.get("VLLM_Q4_ARBOL_HOJAS", "").split(",")
              if x.strip())
# Diagnostico (VLLM_Q4_ARBOL_SIN_ACEPTAR=1, ``--arbol-sin-aceptar``): las hojas se
# calculan y escriben su KV y su anillo, pero ninguna se acepta (la cadena acortada).
SIN_ACEPTAR = os.environ.get("VLLM_Q4_ARBOL_SIN_ACEPTAR", "0") == "1"
# Diagnostico (VLLM_Q4_ARBOL_ESPEJO=1, ``--arbol-espejo``): cada hoja lleva el token
# del nodo de la cadena de su profundidad y, si ese nodo se acepta, se acepta la hoja
# en su lugar (el paso termina ahi; el bono sale de la fila de la hoja).
ESPEJO = os.environ.get("VLLM_Q4_ARBOL_ESPEJO", "0") == "1"
# Forma elegida en la placa (VLLM_Q4_ARBOL_FORMA=1, ``--arbol-forma``) y, aparte, la
# recalibracion de sus tablas cada INFORME pasos con hojas
# (VLLM_Q4_ARBOL_FORMA_RECALIBRAR=1, ``--arbol-forma-recalibrar``): cuenta solo los
# pasos con todos los pedidos de sorteo, desde el arranque o desde el ultimo cambio de
# version de la capa correctora, y la forma usa las tablas medidas solo en esos lotes
# (con algun greedy, las iniciales). Sin recalibrar, f y g quedan en su valor inicial
# (el centro del tramo de p1 y de p2 / (1 - p1)).
FORMA = os.environ.get("VLLM_Q4_ARBOL_FORMA", "0") == "1"
RECALIBRAR = os.environ.get("VLLM_Q4_ARBOL_FORMA_RECALIBRAR", "0") == "1"
CON_HOJAS = bool(HOJAS) or FORMA
# Diagnostico (VLLM_Q4_ARBOL_COINCIDENCIA=1, ``--aceptar-coincidencia``; etapa T1 de
# temperatura): en vez de la verificacion por bloque, cada fila sortea el token del
# modelo con la semilla del pedido y la posicion REAL (fila - retro) y se acepta el
# borrador (nodo de cadena u hoja) si coincide. El texto no depende del borrador:
# cadena y arbol dan los mismos hashes con la misma semilla. Acepta menos que el
# bloque: no es para produccion. Con hojas habilita los pasos con sorteo, con las
# penalidades por rama (``penal_arbol_q4``).
COINCIDENCIA = os.environ.get("VLLM_Q4_ARBOL_COINCIDENCIA", "0") == "1"
# Etapa T2 (VLLM_Q4_ARBOL_RESIDUO=1, ``--arbol-residuo``, desactivada por defecto;
# pide la forma elegida): con temperatura, la cadena por el bloque de upstream y la
# hoja del nodo de corte contra el residuo del bloque (SK-104, ``residuo_sk104_q4``;
# la version de torch, ``residuo_q4.aceptar_residuo``, queda de referencia y para lo
# que SK-104 no resuelve); SK-101 con la regla medible y la hoja sorteada de q'. No va
# con la coincidencia.
RESIDUO = os.environ.get("VLLM_Q4_ARBOL_RESIDUO", "0") == "1"
# VLLM_Q4_ARBOL_HOJA_UNICA=1 (``--arbol-hoja-unica``, desactivada por defecto; pide el
# residuo y los filtros del borrador): donde el filtro deja solo el token de la
# cadena, la hoja es el segundo candidato por el puntaje antes de los filtros, una
# propuesta determinista que SK-104 acepta con r(x2) (``hoja_unica_q4``)
HOJA_UNICA = os.environ.get("VLLM_Q4_ARBOL_HOJA_UNICA", "0") == "1"
# VLLM_Q4_ARBOL_PRESUPUESTO=1 (``--arbol-presupuesto``, desactivada por defecto):
# ``thinking_token_budget`` en los pasos con arbol (``_instalar_presupuesto``: el
# kernel de upstream recibe el camino de cada fila) y esos pasos ya no van por la
# cadena por el presupuesto
PRESUPUESTO = os.environ.get("VLLM_Q4_ARBOL_PRESUPUESTO", "0") == "1"
MIN_MUESTRAS = 32  # propuestas por tramo para recalibrar (si no, el valor inicial)
COLA = 4  # SK-101 ``medible``: desde este paso f es el promedio de la fila de F
T = arbol_q4.T
VEN = arbol_q4.VEN
INFORME = 256  # pasos con hojas entre lineas del contador
# Diagnostico (VLLM_Q4_ARBOL_TIEMPOS=1, ``--arbol-tiempos``): tiempo de CPU y de la
# placa de cada tramo del runner del arbol, en pasos con hojas y en pasos de cadena,
# y el paso entero (entre dos ``armar``). Los eventos se leen cuando terminaron: no
# sincroniza.
TIEMPOS = os.environ.get("VLLM_Q4_ARBOL_TIEMPOS", "0") == "1"
TRAMOS = ("armar", "rope", "aceptar", "compactar", "alternativos", "borrador")
# dentro de ``aceptar`` (el ``sample`` del runner), por paso: ``logits`` (lm_head),
# ``procesar`` (``apply_sampling_params``: copia a fp32, ``penal``, ``temp_minp``,
# ``topk_topp``), ``rechazo`` (el gancho: ``bloque`` de upstream y, con
# ``RESIDUO``, ``residuo``: ``sk104_filas`` y ``sk104_paso``, o en la referencia
# ``res_p``, ``res_dist``, ``res_hoja``, ``bono``) y, con la capa en vivo,
# ``vivo_arbol`` (``arbol_vivo.anotar_paso`` y ``pasos_rechazo``)
SUBTRAMOS = ("logits", "procesar", "penal", "temp_minp", "topk_topp", "rechazo",
             "bloque", "residuo", "sk104_filas", "sk104_paso", "res_p", "res_dist",
             "res_hoja", "bono", "vivo_arbol")
TIPOS = ("cadena", "cadenaT", "arbol", "arbolT")  # T: algun pedido con temperatura
_tie: dict = {"cpu": {}, "gpu": {}, "n": {}, "pend": [], "paso": {}, "npaso": {},
              "t_armar": None, "tipo": None, "arbol": 0, "temp": False,
              "runner": None}


def _tipo() -> str:
    return ("arbol" if E.en_arbol else "cadena") + ("T" if _tie["temp"] else "")


class _Tramo:
    """``with _Tramo("compactar"):`` suma CPU y placa del tramo con ``TIEMPOS``."""

    def __init__(self, nombre: str) -> None:
        self.nombre = nombre
        self.ev = None

    def __enter__(self):
        if TIEMPOS and not torch.cuda.is_current_stream_capturing():
            self.t0 = time.perf_counter()
            self.ev = torch.cuda.Event(enable_timing=True)
            self.ev.record()
        return self

    def __exit__(self, *exc) -> None:
        if self.ev is None:
            return
        fin = torch.cuda.Event(enable_timing=True)
        fin.record()
        clave = (self.nombre, _tipo())
        _tie["cpu"][clave] = _tie["cpu"].get(clave, 0.0) + (
            time.perf_counter() - self.t0) * 1e6
        _tie["n"][clave] = _tie["n"].get(clave, 0) + 1
        _tie["pend"].append((clave, self.ev, fin))


def _tiempos_paso() -> None:
    """Al empezar ``armar``: el paso anterior entero (CPU, de un ``armar`` al otro)."""
    ahora = time.perf_counter()
    if _tie["t_armar"] is not None:
        tipo = _tie["tipo"]
        _tie["paso"][tipo] = _tie["paso"].get(tipo, 0.0) + (ahora - _tie["t_armar"]) * 1e6
        _tie["npaso"][tipo] = _tie["npaso"].get(tipo, 0) + 1
    _tie["t_armar"] = ahora


def _con_temperatura(ib) -> bool:
    r = _tie["runner"]
    if r is None or r.sampler is None:
        return False
    idx = ib.idx_mapping_np[:int(ib.num_reqs)]
    return bool((r.sampler.sampling_states.temperature.np[idx] != 0).any())


def _bloque(*args, **kw):
    with _Tramo("bloque"):
        return _rejection0(*args, **kw)


def _tiempos_linea() -> None:
    pend = []
    for clave, a, b in _tie["pend"]:
        if b.query():
            _tie["gpu"][clave] = _tie["gpu"].get(clave, 0.0) + a.elapsed_time(b) * 1e3
        else:
            pend.append((clave, a, b))
    _tie["pend"] = pend
    cuenta = E.pasos_arbol if CON_HOJAS else E.pasos  # sin hojas: todos los pasos
    if cuenta % INFORME != 1 or _tie["arbol"] == cuenta:
        return
    _tie["arbol"] = cuenta

    def us(d, tipo):
        return " ".join(
            f"{t}={d.get((t, tipo), 0.0) / max(_tie['n'].get((t, tipo), 0), 1):.0f}"
            for t in TRAMOS)

    def sub(d, tipo):
        # por paso: dividido por las llamadas a ``aceptar`` (una por paso)
        n = max(_tie["n"].get(("aceptar", tipo), 0), 1)
        v = {t: d.get((t, tipo), 0.0) / n for t in SUBTRAMOS + ("aceptar",)}
        resto = v["aceptar"] - v["logits"] - v["procesar"] - v["rechazo"]
        return " ".join(f"{t}={v[t]:.0f}" for t in SUBTRAMOS) + f" resto={resto:.0f}"

    np_ = _tie["npaso"]
    partes = []
    for tipo in TIPOS:
        if not np_.get(tipo, 0):
            continue
        partes.append(
            f"{tipo}: pasos {np_[tipo]} paso us "
            f"{_tie['paso'].get(tipo, 0.0) / np_[tipo]:.0f}; cpu us por llamada "
            f"{us(_tie['cpu'], tipo)}; placa us por llamada {us(_tie['gpu'], tipo)}; "
            f"aceptar por paso cpu {sub(_tie['cpu'], tipo)}; placa "
            f"{sub(_tie['gpu'], tipo)}")
    log.warning("[Q4 ARBOL TIEMPOS] %s", " | ".join(partes))


class _E:
    instalado = False
    pasos = 0
    pasos_arbol = 0
    sucias = 0          # filas [0, sucias) con contenido de arbol del paso anterior
    pedidos_sucios = 0
    en_arbol = False    # el paso en curso tiene hojas
    filas = 0
    h_salto = None      # copias fijadas en CPU de lo que se sube por paso
    h_retro = None
    h_padre = None
    h_hojas = None      # [3, filas]: fila del lote, pedido y paso del borrador
    d_hojas = None
    juegos = None       # VUELTAS juegos de copias fijadas, cada uno con el evento
    juego = None        # de su ultima subida; el del paso en curso
    runner = None
    aux = None
    slots = None
    alt = None          # [ranuras, K] candidato alternativo por paso del borrador
    pend_camino = None  # [ranuras, 8] y [ranuras, 9]: lo que lee el paso siguiente
    pend_ventana = None
    pend_sucio = False  # la ultima aceptacion fue en arbol
    cam_sucias = 0      # filas de camino/ventana de la placa con contenido de arbol
    res = None          # (hay hoja, fila L, profundidad d) por pedido del paso
    num = None          # [R] tokens del paso (aceptados y bono), de ``aceptar``
    pares = ()          # [diag pares] (fila hoja, fila gemela) del pedido 0 del paso
    leidos = 0          # [diag espejo] pasos mostrados por ``_leer_placa``
    ptr_gdn = None
    capas_kv = None
    hojas_gpu = None    # [2] int64: hojas aceptadas, pasos con hojas
    h_cont = None
    ev_cont = None
    k100 = None         # SK-100 (la compactacion en un lanzamiento)
    tabla100 = None
    clave100 = None
    z100 = 0
    clave_ptr = None    # punteros de las zonas de SK-100 (la tabla se arma si cambian)
    # forma elegida (FORMA)
    k101 = None
    k102a = None
    k102c = None
    forma = None        # [ranuras] int32: forma elegida por SK-101 para el paso siguiente
    banda = None        # [ranuras, 2K] int32: tramos de p1 y de p2 / (1 - p1) por paso
    tab = None          # tablas de las formas (``arbol_q4.tablas_formas``)
    F = G = F0 = G0 = None  # [K, NB] f32: aceptacion por posicion y tramo
    cnt_forma = None    # contadores de SK-102 (int64) y su copia fijada
    h_forma = None
    h_cal = h_FG = None  # RECALIBRAR: copias fijadas de ``cnt_cal`` y de F, G
    pares_forma = None  # [diag pares] por forma: pares del pedido 0 y bandera
    idx_paso = None     # idx_mapping int32 del paso con arbol en curso
    muestreo = None     # el runner dentro de ``sample_tokens`` (None fuera)
    recalibradas = 0    # veces que se rehicieron f y g (RECALIBRAR)
    sorteo = False      # el paso tiene algun pedido con temperatura > 0 (RESIDUO)

    todo_sorteo = False  # todos los pedidos del paso con temperatura > 0
    cnt_cal = None       # RECALIBRAR: contadores de SK-102 de los pasos de sorteo
    version_cal = None   # RECALIBRAR: version de la capa con que se cuenta
    reinicios = 0        # RECALIBRAR: veces que se reiniciaron por cambio de version

    def __init__(self) -> None:
        self.cadena_por: dict[str, int] = {}  # FORMA: pasos por la cadena, por motivo


E = _E()


def _no_uniforme(ib) -> str | None:
    """Por que el paso no es uniforme (``prefill``: algun pedido con prefill o vacio;
    ``sin_borrador``: algun pedido sin T tokens agendados); None si lo es."""
    R = int(ib.num_reqs)
    if R == 0 or bool(ib.is_prefilling_np[:R].any()):
        return "prefill"
    if not bool((ib.num_scheduled_tokens[:R] == T).all()):
        return "sin_borrador"
    return None


def _uniforme(ib) -> bool:
    return _no_uniforme(ib) is None


def _sorteo_del_lote(ib) -> None:
    """La unica fuente de ``E.sorteo`` / ``E.todo_sorteo`` del paso (algun pedido /
    todos con temperatura > 0): la leen el rechazo (``RESIDUO``) y, en el
    ``propose`` del mismo paso, las tablas de ``_elegir_forma``."""
    r = E.runner if E.runner is not None else E.muestreo
    if r is None:
        E.sorteo = E.todo_sorteo = False
        return
    R = int(ib.num_reqs)
    con_t = r.sampler.sampling_states.temperature.np[ib.idx_mapping_np[:R]] != 0
    E.sorteo, E.todo_sorteo = bool(con_t.any()), bool(con_t.all())


def _no_elegible(ib) -> str | None:
    """Por que el paso va entero por la cadena aunque sea uniforme; None si puede ir
    con hojas. Sin ``RESIDUO`` ni ``COINCIDENCIA``: greedy y sin penalidades (las
    penalidades de upstream cuentan los borradores de las filas anteriores como
    salida, o sea que asumen cadena)."""
    r = E.runner
    if not CON_HOJAS or r is None or E.alt is None:
        return "sin_hojas"
    if ib.has_structured_output_reqs:
        return "gramatica"
    R = int(ib.num_reqs)
    idx = ib.idx_mapping_np[:R]
    sm = r.sampler
    _sorteo_del_lote(ib)
    if COINCIDENCIA or RESIDUO:
        # con sorteo: penalidades por rama (``penal_arbol_q4``) y filtros por fila;
        # fuera lo que cuenta posiciones o tokens con la cadena. ``use_logit_bias``
        # cubre logit_bias, allowed_token_ids y min_tokens con tokens de parada.
        # ``ThinkingBudgetState`` solo tiene ``use_thinking_budget`` con ``enabled``;
        # con ``PRESUPUESTO`` el presupuesto va por camino (``_instalar_presupuesto``)
        if bool(sm.logit_bias_state.use_logit_bias[idx].any()):
            return "logit_bias"
        if bool((sm.bad_words_state.num_bad_words.np[idx] > 0).any()):
            return "bad_words"
        tb = sm.thinking_budget_state
        if not PRESUPUESTO and tb.enabled and bool(tb.use_thinking_budget[idx].any()):
            return "presupuesto"
        return None
    if bool((sm.sampling_states.temperature.np[idx] != 0).any()):
        return "temperatura"
    if bool(np.asarray(sm.penalties_state.use_penalty)[idx].any()):
        return "penalidades"
    return None


def _elegible(ib) -> bool:
    return _no_elegible(ib) is None


def motivo_cadena(ib, a) -> str | None:
    """Por que el paso va entero por la cadena con ``FORMA`` (lo cuenta
    ``E.cadena_por``); None si va con hojas."""
    if E.forma is None:
        return "sin_forma"
    m = _no_uniforme(ib)
    if m is not None:
        return m
    if a.padre.shape[0] < int(ib.num_reqs):
        return "lote_grande"
    return _no_elegible(ib)


VUELTAS = 4  # juegos de copias fijadas en CPU que rotan (uno por paso)


def _staging(a) -> None:
    """Elige el juego de copias fijadas del paso. Rotan ``VUELTAS`` juegos: antes de
    reescribir uno se espera a la subida que lo leyo, que es de ``VUELTAS`` pasos atras
    (ya termino: la espera no frena al planificador adelantado, que con un solo juego
    esperaba en cada paso a la subida del paso anterior)."""
    if E.juegos is None:
        n, p = a.salto.shape[0], a.padre.shape[0]
        E.juegos = [dict(salto=torch.ones(n, dtype=torch.int32, pin_memory=True),
                         retro=torch.zeros(n, dtype=torch.int64, pin_memory=True),
                         padre=torch.zeros(p, T, dtype=torch.int32, pin_memory=True),
                         hojas=torch.zeros(3, n, dtype=torch.int64, pin_memory=True),
                         ev=None) for _ in range(VUELTAS)]
        E.d_hojas = torch.zeros(3, n, dtype=torch.int64, device=a.salto.device)
    j = E.juegos[E.pasos % VUELTAS]
    if j["ev"] is not None:
        j["ev"].synchronize()
        j["ev"] = None
    E.juego = j
    E.h_salto, E.h_retro, E.h_padre, E.h_hojas = (j["salto"], j["retro"], j["padre"],
                                                  j["hojas"])


def _caminos(ib, a, R: int) -> None:
    """``camino`` y ``ventana`` del paso: los que dejo la aceptacion anterior.

    Rastrea los slots sucios individualmente (``E.pend_slots``) para no perder el
    rollback de un pedido que no entro en este paso, y limpia cualquier slot en
    prefill/nuevo para evitar que un slot reutilizado lea ``ventana`` vieja OOB en
    ``sk98_ple_conv.cu``."""
    pend_slots = getattr(E, "pend_slots", None)
    if E.pend_camino is not None and R and (E.pend_sucio or pend_slots):
        sl_np = ib.idx_mapping_np[:R] if getattr(ib, "idx_mapping_np", None) is not None else None
        sl = ib.idx_mapping[:R].long()
        # Si algun pedido entra en prefill (slot reutilizado tras terminar otro pedido),
        # su pend_camino/pend_ventana viejo ya no le pertenece: resetear antes de copiar.
        is_pref = getattr(ib, "is_prefilling_np", None)
        if is_pref is not None and is_pref[:R].any():
            pref_mask = torch.as_tensor(is_pref[:R], device=sl.device, dtype=torch.bool)
            sl_pref = sl[pref_mask]
            if sl_pref.numel():
                E.pend_camino[sl_pref] = a.camino_cadena
                E.pend_ventana[sl_pref] = a.ventana_cadena
        a.camino[:R] = E.pend_camino[sl]
        a.ventana[:R] = E.pend_ventana[sl]
        E.pend_camino[sl] = a.camino_cadena
        E.pend_ventana[sl] = a.ventana_cadena
        if E.cam_sucias > R:
            a.camino[R:E.cam_sucias] = a.camino_cadena
            a.ventana[R:E.cam_sucias] = a.ventana_cadena
        if pend_slots is not None and sl_np is not None:
            for s_i in sl_np:
                pend_slots.discard(int(s_i))
            E.pend_sucio = bool(pend_slots)
        else:
            E.pend_sucio = False
        E.cam_sucias = R
    elif E.cam_sucias:
        a.camino[:E.cam_sucias] = a.camino_cadena
        a.ventana[:E.cam_sucias] = a.ventana_cadena
        E.cam_sucias = 0


def armar(ib, a) -> None:
    """Escribe los buffers del paso en ``a`` (arbol_q4._Placa). Sin sincronizar: lo
    de la CPU sale de arreglos que el runner ya tiene en numpy."""
    R = int(ib.num_reqs)
    E.pasos += 1
    E.en_arbol = False
    if FORMA:
        _caminos(ib, a, R)
        _armar_forma(ib, a, R)
        _cierre_armar(a)
        return
    _staging(a)
    _caminos(ib, a, R)
    if _uniforme(ib) and a.padre.shape[0] >= R:
        n = R * T
        salto, retro, padre = E.h_salto[:n].numpy(), E.h_retro[:n].numpy(), \
            E.h_padre[:R].numpy()
        hojas = E.h_hojas.numpy()
        nh = 0
        pares = []  # [diag pares] (hoja, gemelo) del pedido 0
        hojas_paso = list(HOJAS) if _elegible(ib) else []
        f = np.arange(T)
        for r in range(R):
            # base de la CPU: con el planificador asincrono es la optimista (cuenta
            # aceptados los borradores del paso en vuelo); solo elige la forma, que no
            # depende de la posicion salvo por la regla del grupo, que ``aceptar``
            # vuelve a aplicar con la base real de la placa
            pr = arbol_q4.forma(int(ib.num_computed_tokens_np[r]), hojas_paso)
            prof = arbol_q4.profundidades(pr)
            padre[r] = pr
            salto[r * T:(r + 1) * T] = f - np.asarray(pr)
            retro[r * T:(r + 1) * T] = f - np.asarray(prof)
            for fila in range(T):
                if fila - prof[fila] > 0:  # hoja: el alternativo del paso de su padre
                    hojas[:, nh] = (r * T + fila, r, pr[fila])
                    nh += 1
                    if r == 0:
                        pares.append((fila, pr[fila] + 1))
        if nh or E.sucias:
            m = max(n, E.sucias)
            if m > n:  # filas del paso anterior que este no cubre: a la cadena
                E.h_salto[n:m].fill_(1)
                E.h_retro[n:m].zero_()
            a.salto[:m].copy_(E.h_salto[:m], non_blocking=True)
            a.retro[:m].copy_(E.h_retro[:m], non_blocking=True)
            mp = max(R, E.pedidos_sucios)
            if mp > R:
                E.h_padre[R:mp] = torch.arange(-1, T - 1, dtype=torch.int32)
            a.padre[:mp].copy_(E.h_padre[:mp], non_blocking=True)
            if nh:
                d = E.d_hojas[:, :nh]
                d.copy_(E.h_hojas[:, :nh], non_blocking=True)
                if ESPEJO:  # el token del nodo de la cadena de su profundidad
                    ib.input_ids[d[0]] = ib.input_ids[d[1] * T + d[2] + 1]
                else:
                    alt = E.alt[ib.idx_mapping[d[1]].long(), d[2]]
                    ib.input_ids[d[0]] = alt.to(ib.input_ids.dtype)
            E.juego["ev"] = torch.cuda.Event()
            E.juego["ev"].record()
        E.sucias, E.pedidos_sucios = (n, R) if nh else (0, 0)
        E.en_arbol, E.filas = nh > 0, n
        E.pares = pares
        if nh:
            E.pasos_arbol += 1
    elif E.sucias:  # paso sin arbol despues de uno con arbol: a la cadena
        E.h_salto[:E.sucias].fill_(1)
        E.h_retro[:E.sucias].zero_()
        E.h_padre[:E.pedidos_sucios] = torch.arange(-1, T - 1, dtype=torch.int32)
        a.salto[:E.sucias].copy_(E.h_salto[:E.sucias], non_blocking=True)
        a.retro[:E.sucias].copy_(E.h_retro[:E.sucias], non_blocking=True)
        a.padre[:E.pedidos_sucios].copy_(E.h_padre[:E.pedidos_sucios],
                                         non_blocking=True)
        E.juego["ev"] = torch.cuda.Event()
        E.juego["ev"].record()
        E.sucias = E.pedidos_sucios = 0
    _cierre_armar(a)


def _nombre_forma() -> str:
    return "elegida en la placa (SK-101)" if FORMA else str(list(HOJAS))


def _cierre_armar(a) -> None:
    from vllm.idiotsavant import huellas_q4

    if huellas_q4.PARES:  # [diag pares] cuenta solo en los pasos con hojas
        if FORMA:
            _pares_forma(a.salto.device)
        else:
            huellas_q4.fijar_pares(a.salto.device, E.pares if E.en_arbol else [])
    if E.pasos % 2000 == 0:
        log.warning("[Q4 ARBOL] %d pasos, %d con hojas (forma %s); por la cadena: %s",
                    E.pasos, E.pasos_arbol, _nombre_forma(), texto_cadena_por())


def texto_cadena_por() -> str:
    return ", ".join(f"{k} {v}" for k, v in sorted(E.cadena_por.items())) or "-"


def _kernel(campo: str, archivo: str, entrada: str):
    if getattr(E, campo) is None:
        from vllm.idiotsavant.kernels.ptx_lab import Kernel

        setattr(E, campo, Kernel(archivo, entrada, warps=1))
    return getattr(E, campo)


def _idx32(ib, R: int) -> torch.Tensor:
    idx = ib.idx_mapping[:R]
    return idx if idx.dtype == torch.int32 else idx.int()


def _armar_forma(ib, a, R: int) -> None:
    """``FORMA``: en un paso uniforme y elegible, SK-102 escribe ``padre``, ``salto``,
    ``retro`` y el token de cada hoja de la forma que SK-101 eligio para cada pedido
    (``E.forma`` por ranura, en la placa); las filas de un paso anterior con arbol que
    este no cubre vuelven a la cadena. La CPU solo sabe que el paso es de arbol: la
    forma puede ser la cadena, que ``aceptar`` recorre igual que el muestreo greedy."""
    P = E.pedidos_sucios
    # antes de cualquier salida de ``motivo_cadena``: el ``propose`` de este paso
    # (``_elegir_forma``) lee ``E.todo_sorteo``
    _sorteo_del_lote(ib)
    motivo = motivo_cadena(ib, a)
    arbol = motivo is None
    if not arbol:
        E.cadena_por[motivo] = E.cadena_por.get(motivo, 0) + 1
    if not arbol and not P:
        return
    if arbol and ib.input_ids.dtype != torch.int32:
        raise RuntimeError(f"VLLM_Q4_ARBOL_FORMA: SK-102 pide input_ids int32, no "
                           f"{ib.input_ids.dtype}")
    Ra = R if arbol else 0
    idx = _idx32(ib, R) if arbol else E.forma[:1]
    aplicar_forma(E.forma, idx, Ra, P, E.tab, E.alt, ESPEJO, a.padre, a.salto, a.retro,
                  ib.input_ids)
    if arbol:
        E.sucias, E.pedidos_sucios = R * T, R
        E.en_arbol, E.filas = True, R * T
        E.pasos_arbol += 1
        E.idx_paso = idx
    else:
        E.sucias = E.pedidos_sucios = 0


def _pares_forma(dev) -> None:
    """[diag pares] con ``FORMA``: los pares (hoja, gemelo) del pedido 0 salen de la
    tabla de su forma en la placa."""
    from vllm.idiotsavant import huellas_q4

    if E.pares_forma is None:
        tab = torch.zeros(len(arbol_q4.FORMAS), huellas_q4.NPARES, 2, dtype=torch.int64)
        flag = torch.zeros(len(arbol_q4.FORMAS), dtype=torch.int64)
        for i, h in enumerate(arbol_q4.FORMAS):
            p = arbol_q4.padres_forma(h)
            pares = [(f, p[f] + 1) for f in range(T - len(h), T)][:huellas_q4.NPARES]
            for k, par in enumerate(pares):
                tab[i, k] = torch.tensor(par)
            flag[i] = 1 if pares else 0
        E.pares_forma = (tab.to(dev), flag.to(dev))
    tab, flag = E.pares_forma
    if E.en_arbol:
        t = E.forma[E.idx_paso[:1].long()].long()
        huellas_q4.fijar_pares_de(dev, tab[t][0], flag[t][0])
    else:
        huellas_q4.fijar_pares_de(dev, tab[0], torch.zeros_like(flag[0]))


def rope(out: dict, a) -> None:
    """Posiciones de RoPE de las filas del arbol = base + profundidad."""
    if not E.en_arbol:
        return
    pos = out.get("positions")
    if pos is None:
        raise RuntimeError("VLLM_Q4_ARBOL=1: el modelo no usa rope_state (mrope); "
                           "las posiciones 1D tambien dan las ranuras de la KV y no "
                           "se pueden mover sin separarlas")
    pos[..., :E.filas] -= a.retro[:E.filas].to(pos.dtype)


# ───────────────────────────── aceptacion ─────────────────────────────


_k106: dict = {}


def _kernel_106():
    clave = torch.cuda.current_device()
    k = _k106.get(clave)
    if k is None:
        from vllm.idiotsavant.kernels.ptx_lab import Kernel

        k = _k106[clave] = Kernel("sk106_arbol_aceptar.cu", "sk106_arbol_aceptar", warps=1)
        k.cargar()
    return k


def aceptar(tok: torch.Tensor, objetivo: torch.Tensor, padre: torch.Tensor,
            sin_hojas: bool = False, espejo: bool = False,
            base: torch.Tensor | None = None):
    """Recorrido greedy del arbol reducido, en la placa y sin sincronizar.

    ``tok`` [R, T]: el token de entrada de cada fila (el borrador; la fila 0 es el
    ancla); ``objetivo`` [R, T]: el argmax del target en cada fila; ``padre`` [R, T]:
    la forma (cadena 0..c-1 y hojas al final). Devuelve ``sampled`` [R, T] int64 (los
    aceptados y el bono; el resto en 0), ``num_sampled`` [R] int32 y, por pedido,
    (hay hoja, fila L de la hoja, profundidad d de la hoja). Con ``sin_hojas`` (el
    diagnostico ``SIN_ACEPTAR``) ninguna hoja se acepta: la cadena de ``padre``. Con
    ``espejo`` (``ESPEJO``) la cadena se corta en el padre de la primera hoja que
    coincide colgada de un nodo aceptado, y esa hoja se acepta.

    ``base`` [R]: la posicion REAL de la fila 0 de cada pedido (la de la placa). Una
    hoja cuya posicion real (base + profundidad) cierra un grupo de QSA no se acepta:
    su ranura de la cache comprimida va en -1 y la entrada del grupo es la del nodo de
    la cadena. ``armar`` elige la forma con la base de la CPU, que con el planificador
    asincrono es la optimista (cuenta los borradores del paso en vuelo como aceptados).
    Devuelve ademas cuantas hojas que coincidian se descartaron asi.
    """
    R, t_cols = tok.shape
    if (tok.is_cuda and t_cols <= 16
            and tok.dtype in (torch.int32, torch.int64)
            and objetivo.dtype == torch.int64
            and padre.dtype in (torch.int32, torch.int64)):
        import ctypes

        dev = tok.device
        tc = tok if tok.is_contiguous() else tok.contiguous()
        oc = objetivo if objetivo.is_contiguous() else objetivo.contiguous()
        pc = (padre if (padre.dtype == torch.int32 and padre.is_contiguous())
              else padre.to(torch.int32).contiguous())
        if base is not None:
            b_ptr = ctypes.c_uint64(base.data_ptr())
            b_stride = int(base.stride(0)) if base.dim() > 0 else 1
            b_i64 = 1 if base.dtype == torch.int64 else 0
        else:
            b_ptr = ctypes.c_uint64(0)
            b_stride = 0
            b_i64 = 0
        sampled = torch.empty((R, t_cols), dtype=torch.int64, device=dev)
        num = torch.empty((R,), dtype=torch.int32, device=dev)
        hay = torch.empty((R,), dtype=torch.bool, device=dev)
        L = torch.empty((R,), dtype=torch.int64, device=dev)
        d = torch.empty((R,), dtype=torch.int64, device=dev)
        desc = torch.empty((1,), dtype=torch.int64, device=dev)
        _kernel_106().lanzar(
            (1, 1),
            [tc, oc, pc, b_ptr, b_stride, sampled, num, hay, L, d, desc,
             R, t_cols, arbol_q4.RATIO, int(sin_hojas), int(espejo),
             1 if tc.dtype == torch.int64 else 0, b_i64],
        )
        return sampled, num, (hay, L, d), desc.squeeze(0)

    f = torch.arange(T, device=tok.device)
    padre = padre.long()
    cadena = padre == f - 1  # la fila 0 (padre -1) cuenta como cadena
    coincide = tok == objetivo.gather(1, padre.clamp_min(0))
    k = torch.cumprod((coincide & cadena)[:, 1:].int(), 1).sum(1)  # nodos aceptados
    apta = ~cadena & coincide
    if base is not None:
        cierra = (base.long()[:, None] + padre + 2) % arbol_q4.RATIO == 0
        descartadas = (apta & cierra & (padre == k[:, None])).sum()
        apta = apta & ~cierra
    else:
        descartadas = torch.zeros((), dtype=torch.int64, device=tok.device)
    if espejo:
        antes = apta & (padre < k[:, None])
        k = torch.minimum(k, torch.where(antes, padre, torch.full_like(padre, T))
                          .min(1).values)
    hoja_ok = apta & (padre == k[:, None])
    if sin_hojas:
        hoja_ok = torch.zeros_like(hoja_ok)
    hay = hoja_ok.any(1)
    L = hoja_ok.int().argmax(1)
    d = torch.where(hay, k + 1, torch.zeros_like(k))
    sig = torch.cat([tok[:, 1:], tok.new_zeros(R, 1)], 1).long()
    sampled = torch.where(f < k[:, None], sig, torch.zeros_like(sig))
    tok_l = tok.gather(1, L[:, None]).squeeze(1).long()
    obj_l = objetivo.gather(1, L[:, None]).squeeze(1).long()
    obj_k = objetivo.gather(1, k[:, None]).squeeze(1).long()
    sampled = torch.where(f == k[:, None],
                          torch.where(hay, tok_l, obj_k)[:, None], sampled)
    sampled = torch.where((f == (k + 1)[:, None]) & hay[:, None], obj_l[:, None],
                          sampled)
    num = (k + 1 + hay.long()).to(torch.int32)
    return sampled, num, (hay, L, d), descartadas


def pendientes(hay, L, d):
    """``camino`` [R, 8] y ``ventana`` [R, 9] del paso siguiente (relativa a
    nacc - 1 = d): la cadena, con la fila de la hoja en el ultimo lugar del camino."""
    R = hay.shape[0]
    dev = hay.device
    camino = torch.arange(1, T + 1, dtype=torch.int32, device=dev).repeat(R, 1)
    ventana = torch.arange(VEN, dtype=torch.int32, device=dev).repeat(R, 1)
    i = torch.where(hay, d - 1, torch.zeros_like(d))
    camino.scatter_(1, i[:, None], torch.where(hay, L, torch.ones_like(L))[:, None]
                    .to(torch.int32))
    ventana[:, VEN - 1] = torch.where(hay, VEN - 1 + L - d,
                                      torch.full_like(d, VEN - 1)).to(torch.int32)
    return camino, ventana


_rejection0 = None


def sorteo_modelo(target_logits, expanded_idx_mapping, temperature, seed, pos_real,
                  use_fp64: bool = False) -> torch.Tensor:
    """[filas] el token que sortearia el modelo en cada fila (``COINCIDENCIA``): el
    mismo Gumbel que el muestreo sin borrador (``gumbel_sample`` sobre los logits ya
    procesados, temperatura incluida, clave = semilla del pedido y posicion real de la
    fila); temperatura 0 = argmax."""
    from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample

    return gumbel_sample(target_logits, expanded_idx_mapping, temperature, seed,
                         pos_real, apply_temperature=False, is_drafting=False,
                         use_fp64=use_fp64)


def aceptar_cadena(draft_sampled: torch.Tensor, y: torch.Tensor,
                   cu_num_logits: torch.Tensor, n_max: int):
    """Cadena por coincidencia, con cualquier cantidad de filas por pedido: el
    borrador de la fila i + 1 se acepta si es el sorteo y de la fila i y todos los
    anteriores se aceptaron; despues, el sorteo de la primera fila no aceptada.
    Devuelve ``sampled`` [R, n_max] y ``num`` [R] int32 (como ``rejection_sample``)."""
    R = cu_num_logits.shape[0] - 1
    dev = y.device
    ini = cu_num_logits[:-1].long()
    n = (cu_num_logits[1:] - cu_num_logits[:-1]).long()
    f = torch.arange(n_max, device=dev)
    fila = (ini[:, None] + f).clamp(max=y.shape[0] - 1)
    valida = f < n[:, None]
    yy = y[fila]
    sig = torch.where((f + 1 < n[:, None]),
                      draft_sampled.long()[(fila + 1).clamp(max=y.shape[0] - 1)],
                      torch.full_like(yy, -1))
    coincide = (sig == yy) & valida
    k = torch.cumprod(coincide[:, :-1].int(), 1).sum(1) if n_max > 1 else \
        torch.zeros(R, dtype=torch.int64, device=dev)
    k = torch.minimum(k, n - 1)
    sampled = torch.where(f < k[:, None], sig, torch.zeros_like(sig))
    sampled = torch.where(f == k[:, None], yy.gather(1, k[:, None]), sampled)
    return sampled, (k + 1).to(torch.int32)


def _coincidencia(target_logits, draft_sampled, cu_num_logits, pos, args, kw):
    """``COINCIDENCIA`` en un paso de cadena (sin arbol)."""
    expanded, temperature, seed, pasos = args[0], args[2], args[3], int(args[4])
    y = sorteo_modelo(target_logits, expanded, temperature, seed, pos,
                      kw.get("use_fp64", False))
    sampled, num = aceptar_cadena(draft_sampled, y, cu_num_logits, pasos + 1)
    return sampled.to(draft_sampled.dtype), num


def _rejection_sample(target_logits, draft_logits, draft_sampled, cu_num_logits, pos,
                      idx_mapping, *args, **kw):
    if RESIDUO:
        from vllm.idiotsavant import residuo_sk104_q4

        # la primera vez (calentamiento del engine) compila SK-104, sin efecto
        residuo_sk104_q4.precompilar(target_logits, draft_logits, draft_sampled, pos,
                                     idx_mapping,
                                     arbol_q4.placa(target_logits.device).padre, T,
                                     args, kw, unica=HOJA_UNICA)
    if CON_HOJAS and (COINCIDENCIA or RESIDUO) and E.runner is not None:
        from vllm.idiotsavant import penal_arbol_q4

        # la primera vez (calentamiento del engine) compila las penalidades por rama
        if penal_arbol_q4.precompilar(
                E.runner.sampler.penalties_state, target_logits.shape[1],
                args[0].dtype, draft_sampled.dtype,
                arbol_q4.placa(target_logits.device).padre, T):
            log.info("[Q4 ARBOL] penalidades por rama compiladas en el arranque")
    if not E.en_arbol:
        if COINCIDENCIA:
            return _coincidencia(target_logits, draft_sampled, cu_num_logits, pos,
                                 args, kw)
        return (_bloque if TIEMPOS else _rejection0)(
            target_logits, draft_logits, draft_sampled, cu_num_logits, pos,
            idx_mapping, *args, **kw)
    R = cu_num_logits.shape[0] - 1
    if target_logits.shape[0] != R * T or E.filas != R * T:
        raise RuntimeError(
            f"VLLM_Q4_ARBOL: paso con hojas partido ({target_logits.shape[0]} filas "
            f"de logits, {E.filas} del arbol): la aceptacion de la cadena trataria las "
            "hojas como filas siguientes")
    a = arbol_q4.placa(target_logits.device)
    if RESIDUO and E.sorteo:
        from vllm.idiotsavant import residuo_sk104_q4

        with _Tramo("residuo"):
            sampled, num, E.res, desc = residuo_sk104_q4.aceptar_residuo(
                _bloque if TIEMPOS else _rejection0, target_logits, draft_logits,
                draft_sampled, cu_num_logits, pos, idx_mapping, a.padre, T, args, kw,
                tramo=_Tramo if TIEMPOS else None, unica=HOJA_UNICA)
        if E.hojas_gpu is not None:
            E.hojas_gpu[2] += desc
        E.num = num
        _anotar_vivo(idx_mapping, pos, a.padre, draft_sampled, num, args, True, R,
                     draft_logits if HOJA_UNICA else None)
        return sampled, num
    if COINCIDENCIA:
        # la clave del sorteo de cada fila es su posicion real: base + profundidad
        pos_real = pos - a.retro[:R * T].to(pos.dtype)
        objetivo = sorteo_modelo(target_logits, args[0], args[2], args[3], pos_real,
                                 kw.get("use_fp64", False)).view(R, T)
    else:
        objetivo = target_logits.argmax(-1).view(R, T)
    # pos: la posicion real (1D, por fila) de cada fila de logits; la fila 0 = base
    sampled, num, E.res, desc = aceptar(draft_sampled.view(R, T), objetivo,
                                        a.padre[:R], SIN_ACEPTAR, ESPEJO,
                                        pos.view(R, T)[:, 0])
    if E.hojas_gpu is not None:
        E.hojas_gpu[2] += desc
    E.num = num
    if ESPEJO:
        _espejo_logits(target_logits, E.res, R)
    _anotar_vivo(idx_mapping, pos, a.padre, draft_sampled, num, args, False, R)
    return sampled, num


def _anotar_vivo(idx_mapping, pos, padre, draft_sampled, num, args, residuo: bool,
                 R: int, draft_logits=None) -> None:
    """Con la capa en vivo (``arbol_vivo``): lo del paso para su captura.
    ``draft_logits``: solo con ``HOJA_UNICA`` (marca la hoja determinista)."""
    from vllm.idiotsavant.vivo import arbol_vivo

    if arbol_vivo.ACTIVO:
        with _Tramo("vivo_arbol"):
            arbol_vivo.anotar_paso(idx_mapping, pos, padre[:R], draft_sampled, num,
                                   E.res[0], args[2], residuo, T,
                                   draft_logits=draft_logits)


_GREEDY_LOCAL = os.environ.get("VLLM_Q4_GREEDY_LOCAL", "1") != "0"
_greedy_local_visto = False


def greedy_local_sample(runner, hidden_states: torch.Tensor, input_batch):
    """Camino rapido bit-exact para verificacion greedy de arbol en TP=2:
    calcula logits locales (SK-42bf + SK-56b), hace argmax local por placa e
    intercambia solo (max_val, global_id) (128 B en vez de 4 MB por PCIe).
    Devuelve SamplerOutput o None si el paso necesita logits completos."""
    global _greedy_local_visto
    if (not _GREEDY_LOCAL or not E.en_arbol or E.sorteo or COINCIDENCIA or ESPEJO
            or input_batch.num_reqs == 0 or input_batch.num_draft_tokens == 0
            or runner.rejection_sampler is None or runner.sampler is None):
        return None
    mod = getattr(runner.model, "language_model", runner.model)
    lm_head = getattr(mod, "lm_head", None)
    lp = getattr(mod, "logits_processor", None)
    if (lm_head is None or lp is None or not getattr(lm_head, "q4_int8", None)
            or getattr(lm_head, "tp_size", 1) != 2
            or getattr(lp, "scale", 1.0) != 1.0
            or getattr(lp, "soft_cap", None) is not None):
        return None
    sm = runner.sampler
    if sm.compute_nans:
        return None
    R = int(input_batch.num_reqs)
    if input_batch.logits_indices.shape[0] != R * T or E.filas != R * T:
        return None
    idx = input_batch.idx_mapping_np[:R]
    from vllm.v1.worker.gpu.sample.states import NO_LOGPROBS

    if sm.sampling_states.max_num_logprobs(idx) != NO_LOGPROBS:
        return None
    if bool(np.asarray(sm.penalties_state.use_penalty)[idx].any()):
        return None
    if bool((sm.sampling_states.temperature.np[idx] != 0).any()):
        return None
    if bool(sm.logit_bias_state.use_logit_bias[idx].any()):
        return None
    if bool((sm.bad_words_state.num_bad_words.np[idx] > 0).any()):
        return None
    tb = sm.thinking_budget_state
    if tb.enabled and bool(tb.use_thinking_budget[idx].any()):
        return None
    from vllm.idiotsavant.vivo import control as _vivo_ctrl

    if _vivo_ctrl.ACTIVO:
        ctrl = _vivo_ctrl.actual()
        if ctrl is not None and ctrl.nivel:
            return None

    from vllm.distributed import tensor_model_parallel_all_gather
    from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
    from vllm.v1.worker.gpu.sample.output import SamplerOutput

    sample_hidden_states = hidden_states[input_batch.logits_indices]
    si = lm_head.shard_indices
    valid_cols = si.org_vocab_end_index - si.org_vocab_start_index
    M = R * T

    with _Tramo("logits"):
        local_logits = lm_head.quant_method.apply(lm_head, sample_hidden_states)
        if valid_cols < local_logits.shape[1]:
            local_logits = local_logits[:, :valid_cols]
        local_vals, local_ids = local_logits.max(dim=-1)
        if si.org_vocab_start_index:
            local_ids = local_ids + si.org_vocab_start_index
        # Empaquetar [2 * M] int64 = 128 B (para M=8) en 1 solo all-gather TP=2
        paq = torch.cat([
            local_vals.float().view(torch.int32).to(torch.int64),
            local_ids,
        ], dim=0).unsqueeze(0)  # [1, 2*M]
        todo = tensor_model_parallel_all_gather(paq, dim=0)  # [2, 2*M]
        v0 = todo[0, :M].to(torch.int32).view(torch.float32)
        v1 = todo[1, :M].to(torch.int32).view(torch.float32)
        id0 = todo[0, M:]
        id1 = todo[1, M:]
        # Empate: rango 0 tiene ids menores -> gana rango 0 (bit-exact con argmax)
        objetivo = torch.where(v1 > v0, id1, id0).view(R, T)

    if not _greedy_local_visto:
        _greedy_local_visto = True
        log.info("[Q4 ARBOL] greedy local-argmax activo (sin all-gather de 4 MB, "
                 "%d filas -> %d B)", M, paq.numel() * 8)

    draft_sampled = input_batch.input_ids[input_batch.logits_indices]
    pos = input_batch.positions[input_batch.logits_indices]
    a = arbol_q4.placa(objetivo.device)

    with _Tramo("rechazo"):
        sampled, num, E.res, desc = aceptar(
            draft_sampled.view(R, T), objetivo, a.padre[:R],
            SIN_ACEPTAR, False, pos.view(R, T)[:, 0],
        )
        if E.hojas_gpu is not None:
            E.hojas_gpu[2] += desc
        E.num = num
        _anotar_vivo(
            input_batch.idx_mapping, pos, a.padre, draft_sampled, num,
            (None, None, sm.sampling_states.temperature.gpu), False, R,
        )

    num_sampled, num_rejected = get_num_sampled_and_rejected(
        num,
        input_batch.seq_lens,
        input_batch.cu_num_logits,
        input_batch.idx_mapping,
        sm.req_states.prefill_len.gpu,
    )
    return SamplerOutput(
        sampled_token_ids=sampled,
        logprobs_tensors=None,
        num_nans=None,
        num_sampled=num_sampled,
        num_rejected=num_rejected,
    )


# ─────────────── diagnostico del espejo: la fila hoja contra su nodo ───────────────

RUBROS = ("logits", "argmax", "hidden", "aux", "kv_k", "kv_v", "kv_esc",
          "anillo_clave", "anillo_pos")
_esp: dict = {"pasos": 0, "visto": -1, "cuenta": dict.fromkeys(RUBROS, 0),
              "marcado": set(), "primera": None}


def _bytes(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().reshape(-1).view(torch.uint8)  # tambien 0-dim (argmax)


def _comparar(rubro: str, x: torch.Tensor, y: torch.Tensor, r: int, L: int,
              d: int) -> None:
    """Fila hoja ``x`` contra su nodo gemelo ``y``, bit a bit (sincroniza)."""
    n = int((_bytes(x) != _bytes(y)).sum())
    if not n:
        return
    if rubro not in _esp["marcado"]:
        _esp["marcado"].add(rubro)
        _esp["cuenta"][rubro] += 1
    if _esp["primera"] is None:
        _esp["primera"] = (rubro, E.pasos, r, L, d, n)


def _espejo_paso() -> None:
    if _esp["visto"] != E.pasos:
        _esp["visto"] = E.pasos
        _esp["pasos"] += 1
        _esp["marcado"] = set()


def _espejo_hojas(res):
    hay, L, d = (x.tolist() for x in res)
    return [(r, L[r], d[r]) for r in range(len(hay)) if hay[r]]


def _espejo_logits(logits: torch.Tensor, res, R: int) -> None:
    hojas = _espejo_hojas(res)
    if not hojas:
        return
    _espejo_paso()
    for r, L, d in hojas:
        x, y = logits[r * T + L], logits[r * T + d]
        _comparar("logits", x, y, r, L, d)
        _comparar("argmax", x.argmax(), y.argmax(), r, L, d)


def _espejo_estado(runner, hidden_states, a, slots, res) -> None:
    """Antes de copiar: hidden, aux, KV int8 (K, V, escalas) y anillo (clave y cola
    de posicion) de la fila hoja contra los de su nodo gemelo de la cadena."""
    hojas = _espejo_hojas(res)
    if not hojas:
        return
    _espejo_paso()
    ctx = runner.vllm_config.compilation_config.static_forward_context
    for r, L, d in hojas:
        i, j = r * T + L, r * T + d
        _comparar("hidden", hidden_states[i], hidden_states[j], r, L, d)
        for h in E.aux or ():
            if h is not None and h.shape[0] > max(i, j):
                _comparar("aux", h[i], h[j], r, L, d)
        for nm, kv in _capas_kv(runner):
            sm = slots[nm]
            bs = kv.shape[2]
            if int(sm[i]) < 0 or int(sm[j]) < 0:
                continue
            p = pagina_kv8(kv)
            fi = p[int(sm[i]) // bs, columnas_kv8(bs, sm[i:i + 1] % bs)[0]]
            fj = p[int(sm[j]) // bs, columnas_kv8(bs, sm[j:j + 1] % bs)[0]]
            from vllm.idiotsavant import qsa_kv_int8_q4 as K8

            qd = K8.QD
            _comparar("kv_k", fi[:qd], fj[:qd], r, L, d)
            _comparar("kv_v", fi[qd:2 * qd], fj[qd:2 * qd], r, L, d)
            _comparar("kv_esc", fi[2 * qd:], fj[2 * qd:], r, L, d)
        for nombres, sm in a.anillos.values():
            for nm in nombres:
                capa = ctx[nm]
                kv = capa.kv_cache
                n = kv.shape[1]
                if int(sm[i]) < 0 or int(sm[j]) < 0:
                    continue
                xi = kv[int(sm[i]) // n, int(sm[i]) % n]
                xj = kv[int(sm[j]) // n, int(sm[j]) % n]
                kh = int(capa.key_head_size)
                _comparar("anillo_clave", xi[..., :kh], xj[..., :kh], r, L, d)
                _comparar("anillo_pos", xi[..., kh:], xj[..., kh:], r, L, d)
    if _esp["pasos"] % INFORME == 1:
        _espejo_linea()
        _pares_linea(hidden_states.device)


def _pares_linea(dev) -> None:
    """``[Q4 ARBOL PARES]``: el primer punto por capa (orden de capa y etapa) donde la
    fila hoja difiere de su nodo gemelo, y por etapa cuantas capas difieren."""
    from vllm.idiotsavant import huellas_q4 as H

    if not H.PARES:
        return
    c = H.leer_pares(dev)
    malos = [p for p in sorted(c, key=H.orden) if c[p][0] > 0]
    etapas = {}
    for p, (n, _) in c.items():
        e = p.split(".")[2]
        m, t = etapas.get(e, (0, 0))
        etapas[e] = (m + (n > 0), t + 1)
    # anotaciones de cada punto de la capa 0 (el contador de su anillo): un punto con
    # 0 diferencias y 0 anotaciones no se midio
    anot = {p.split(".")[2]: int(H._anillos[(k, p)][1])
            for (k, p) in H._anillos if k == dev.index and p.startswith("tronco.capa00.")}
    log.warning("[Q4 ARBOL PARES] anotaciones de la capa 0: %s",
                " ".join(f"{e}={anot[e]}" for e in H.ETAPAS_CAPA if e in anot))
    log.warning(
        "[Q4 ARBOL PARES] pasos %d; primera: %s; por etapa: %s", _esp["pasos"],
        f"{malos[0]} pasos {c[malos[0]][0]} elementos {c[malos[0]][1]}" if malos
        else "ninguna",
        " ".join(f"{e}={m}/{t}" for e, (m, t) in
                 sorted(etapas.items(), key=lambda x: H.ETAPAS_CAPA.index(x[0]))))


LEIDOS = 8  # pasos con hojas que ``_leer_placa`` muestra en modo espejo


def _leer_placa(model_state, ib, out) -> None:
    """Diagnostico del espejo, justo antes del forward de un paso con hojas
    (sincroniza): lo que hay en la placa en los buffers que leen SK-97, SK-98 y SK-99
    (los mismos tensores, por los mismos indices) contra lo que ``armar`` quiso
    escribir, y si cada capa GDN tiene los buffers de ``arbol_q4.placa``."""
    E.leidos += 1
    torch.cuda.synchronize()
    a = arbol_q4.placa(ib.idx_mapping.device)
    R, n = int(ib.num_reqs), E.filas
    if E.ptr_gdn is None:
        ptrs = set()
        for m in model_state.model.modules():
            d = getattr(m, "_q4_gdn_placa", None)
            if d is not None and d.get("arbol") is not None:
                ptrs.add((d["arbol"].padre.data_ptr(), d["arbol"].camino.data_ptr()))
        E.ptr_gdn = ptrs
    pos = out.get("positions")
    if FORMA:  # lo que quiso escribir SK-102: la tabla de la forma de cada pedido
        quiso = E.tab["padre"][E.forma[ib.idx_mapping[:R].long()].long()]
    else:
        quiso = E.h_padre[:R]
    log.warning(
        "[Q4 ARBOL LEIDO] paso %d R %d base %s ranura %s | armar padre %s | placa "
        "padre %s salto %s retro %s camino %s ventana %s | posiciones %s | "
        "input_ids %s | capas GDN con estos buffers: %s de %d", E.pasos, R,
        ib.num_computed_tokens_np[:R].tolist(), ib.idx_mapping[:R].tolist(),
        quiso.tolist(), a.padre[:R].tolist(), a.salto[:n].tolist(),
        a.retro[:n].tolist(), a.camino[:R].tolist(), a.ventana[:R].tolist(),
        None if pos is None else pos[..., :n].tolist(), ib.input_ids[:n].tolist(),
        sum(p == (a.padre.data_ptr(), a.camino.data_ptr()) for p in E.ptr_gdn),
        len(E.ptr_gdn))


def _espejo_linea() -> None:
    c = _esp["cuenta"]
    pr = _esp["primera"]
    log.warning("[Q4 ARBOL ESPEJO] pasos %d; %s; primera: %s", _esp["pasos"],
                " ".join(f"{k}={c[k]}" for k in RUBROS),
                "ninguna" if pr is None else
                f"{pr[0]} paso {pr[1]} pedido {pr[2]} L {pr[3]} d {pr[4]} "
                f"bytes {pr[5]}")


def filas_hoja(res, num: torch.Tensor, num_logits: int):
    """``(destino, orden)`` [num_logits] como ``arbol_logprobs.filas_que_generaron``:
    la fila que genero cada token del paso. En cadena es la propia; con una hoja
    aceptada en la fila L a profundidad d, el bono (token d) sale de la fila L."""
    hay, L, d = res
    R = hay.shape[0]
    dev = hay.device
    propia = torch.arange(num_logits, device=dev).view(R, T)
    f = torch.arange(T, device=dev)
    bono = hay[:, None] & (f == d[:, None])
    genero = torch.where(bono, (propia[:, 0] + L)[:, None], propia)
    existe = f < num.long()[:, None]
    destino = torch.where(existe, genero, propia.new_full((), num_logits))
    return destino.reshape(-1), torch.where(existe, genero, propia).reshape(-1)


# ───────────────────────────── compactacion ─────────────────────────────


def copiar_ranuras(kv: torch.Tensor, src: torch.Tensor, dst: torch.Tensor) -> None:
    """Copia el token de la ranura ``src`` a la ``dst`` en un cache paginado
    [bloques, tokens, ...] con cada token contiguo (el anillo de QSA)."""
    n = kv.shape[1]
    kv[dst // n, dst % n] = kv[src // n, src % n]


def columnas_kv8(bs: int, t: torch.Tensor) -> torch.Tensor:
    """[n, 516]: los bytes del token ``t`` (offset en su bloque) en la pagina KV int8
    (FORMATO_KV.md, sk47-v1): K [BS][256] | V [BS][256] | escalas uint16 [BS][2]. La
    vista [bloques, 1, BS, 516] del cache NO es por token: solo da el tamano."""
    from vllm.idiotsavant import qsa_kv_int8_q4 as K8

    qd = K8.QD
    i = torch.arange(qd, device=t.device)
    e = torch.arange(4, device=t.device)
    t = t.long()[:, None]
    return torch.cat([t * qd + i, bs * qd + t * qd + i, 2 * bs * qd + t * 4 + e], 1)


def pagina_kv8(kv: torch.Tensor) -> torch.Tensor:
    """[bloques, 516 BS] bytes de cada pagina de la vista [bloques, 1, BS, 516]."""
    nb, _, bs, b = kv.shape
    return torch.as_strided(kv, (nb, bs * b), (kv.stride(0), 1),
                            kv.storage_offset())


def copiar_kv8(kv: torch.Tensor, src: torch.Tensor, dst: torch.Tensor) -> None:
    """Copia el token de la ranura ``src`` a la ``dst`` en la KV int8: K, V y sus dos
    escalas, cada parte en su zona de la pagina."""
    bs = kv.shape[2]
    p = pagina_kv8(kv)
    p[(dst // bs)[:, None], columnas_kv8(bs, dst % bs)] = \
        p[(src // bs)[:, None], columnas_kv8(bs, src % bs)]


def _capas_kv(runner) -> list[tuple[str, torch.Tensor]]:
    if E.capas_kv is None:
        ctx = runner.vllm_config.compilation_config.static_forward_context
        capas = []
        for nm, capa in ctx.items():
            if not hasattr(capa, "_q4_ek") or getattr(capa, "_q4_es_mtp", False):
                continue
            kv = capa.kv_cache
            kv = kv[0] if isinstance(kv, list | tuple) else kv
            if kv.dtype != torch.int8 or kv.ndim != 4:
                raise RuntimeError(f"VLLM_Q4_ARBOL: la compactacion es para la KV "
                                   f"int8 de la candidata; {nm} es {kv.dtype}")
            capas.append((nm, kv))
        if not capas:
            raise RuntimeError("VLLM_Q4_ARBOL: con hojas pide VLLM_Q4_KV_INT8=1 (la "
                               "compactacion de la KV)")
        E.capas_kv = capas
        log.info("[Q4 ARBOL] compactacion sobre %d capas de atencion KV int8",
                 len(capas))
    return E.capas_kv


def _ranuras(sm: torch.Tensor) -> None:
    if sm.dtype != torch.int64 or sm.stride(-1) != 1:
        raise RuntimeError(f"VLLM_Q4_ARBOL: SK-100 pide ranuras int64 contiguas, no "
                           f"{sm.dtype} {tuple(sm.stride())}")


def zonas_kv8(kv: torch.Tensor, sm: torch.Tensor) -> list[tuple]:
    """Las tres zonas de SK-100 de una capa con KV int8 (vista [bloques, 1, BS, 516]):
    K, V y escalas, cada una en su lugar de la pagina (lo que copia ``copiar_kv8``)."""
    from vllm.idiotsavant import qsa_kv_int8_q4 as K8

    _ranuras(sm)
    bs, qd = kv.shape[2], K8.QD
    b, s, pb = kv.data_ptr(), sm.data_ptr(), kv.stride(0) * kv.element_size()
    return [(b, s, pb, 0, qd, bs, qd), (b, s, pb, bs * qd, qd, bs, qd),
            (b, s, pb, 2 * bs * qd, 4, bs, 4)]


def zona_anillo(kv: torch.Tensor, sm: torch.Tensor) -> tuple:
    """La zona de SK-100 de un cache paginado [bloques, tokens, ...] con cada token
    contiguo (el anillo de QSA; lo que copia ``copiar_ranuras``)."""
    _ranuras(sm)
    e = kv.element_size()
    fila = kv[0, 0]
    if not fila.is_contiguous():
        raise RuntimeError("VLLM_Q4_ARBOL: anillo con el token no contiguo")
    return (kv.data_ptr(), sm.data_ptr(), kv.stride(0) * e, 0, kv.stride(1) * e,
            kv.shape[1], fila.numel() * e)


def zona_filas(h: torch.Tensor) -> tuple:
    """La zona de SK-100 de un tensor por fila [N, ...] (estados ocultos): sin ranuras,
    la fila es la del lote."""
    if not h[0].is_contiguous():
        raise RuntimeError("VLLM_Q4_ARBOL: estado oculto con la fila no contigua")
    e = h.element_size()
    return (h.data_ptr(), 0, 0, 0, h.stride(0) * e, 1 << 40, h[0].numel() * e)


def _k100():
    if E.k100 is None:
        from vllm.idiotsavant.kernels.ptx_lab import Kernel

        E.k100 = Kernel("sk100_arbol_copia.cu", "sk100_arbol_copia", warps=8)
    return E.k100


def copiar_hoja(zonas: list[tuple], res, idx: torch.Tensor, camino: torch.Tensor,
                ventana: torch.Tensor, cnt: torch.Tensor) -> None:
    """SK-100: las copias de la hoja aceptada de cada pedido (fila L -> profundidad d)
    en todas las ``zonas``, el ``camino``/``ventana`` del paso siguiente en la ranura
    ``idx`` de cada pedido y los contadores; sin hoja, nada que copiar. Un lanzamiento,
    sin leer la placa. La tabla de zonas se sube solo cuando cambia algun puntero."""
    hay, L, d = res
    R = hay.shape[0]
    if (hay.dtype, L.dtype, d.dtype, idx.dtype) != (
            torch.bool, torch.int64, torch.int64, torch.int32):
        raise RuntimeError(f"VLLM_Q4_ARBOL: SK-100 con {hay.dtype} {L.dtype} "
                           f"{d.dtype} {idx.dtype}")
    clave = tuple(zonas)
    if clave != E.clave100:
        E.tabla100 = torch.tensor(zonas, dtype=torch.int64).reshape(-1, 7).to(
            hay.device)
        E.clave100 = clave
    E.z100 = len(zonas)
    _lanzar100(res, idx, camino, ventana, cnt)


def _k100c():
    k = getattr(E, "k100c", None)
    if k is None:
        from vllm.idiotsavant.kernels.ptx_lab import Kernel

        k = Kernel("sk100_arbol_copia.cu", "sk100_arbol_copia_cuenta", warps=8)
        E.k100c = k
    return k


def _lanzar100(res, idx, camino, ventana, cnt, cuenta_args=None) -> None:
    hay, L, d = res
    if cuenta_args is None:
        _k100().lanzar((E.z100 + 1, hay.shape[0]), [
            E.tabla100, E.z100, hay, L, d, T, idx, camino, ventana, cnt])
    else:
        import ctypes

        forma, banda, hojas, num, K, NB, S, cnt_forma, cnt_cal = cuenta_args
        if not getattr(E, "visto100c", False):
            E.visto100c = True
            log.info("[Q4 ARBOL] primer paso SK-100 fusionado (copia+cuenta, Z=%d)", E.z100)
        _k100c().lanzar(
            (E.z100 + 1, hay.shape[0]),
            [E.tabla100, E.z100, hay, L, d, T, idx, camino, ventana, cnt,
             forma, banda, hojas, num, K, NB, S, cnt_forma,
             cnt_cal if cnt_cal is not None else ctypes.c_void_p(0)])


def _zonas(runner, hidden_states, a, R: int) -> list[tuple] | None:
    """Las zonas de SK-100 del paso, o None si ningun puntero cambio desde la ultima
    tabla (la clave son los punteros de los estados ocultos, los aux y las ranuras;
    las caches no se mueven despues de reservarse)."""
    filas = [h for h in [hidden_states, *(E.aux or ())]
             if h is not None and h.shape[0] >= R * T]
    slots = E.slots or {}
    capas = _capas_kv(runner)
    clave = (tuple(h.data_ptr() for h in filas),
             tuple(slots[nm].data_ptr() if nm in slots else None for nm, _ in capas),
             tuple((len(n), sm.data_ptr()) for n, sm in a.anillos.values()))
    if clave == E.clave_ptr and E.tabla100 is not None:
        return None
    zonas = [zona_filas(h) for h in filas]
    for nm, kv in capas:
        sm = slots.get(nm)
        if sm is None:
            raise RuntimeError(f"VLLM_Q4_ARBOL: sin slot mapping de {nm}")
        zonas += zonas_kv8(kv, sm)
    ctx = runner.vllm_config.compilation_config.static_forward_context
    for nombres, sm in a.anillos.values():
        zonas += [zona_anillo(ctx[nm].kv_cache, sm) for nm in nombres]
    E.clave_ptr = clave
    return zonas


def compactar(runner, hidden_states: torch.Tensor, ib) -> None:
    hay, L, d = E.res
    E.res = None
    R = hay.shape[0]
    dev = hidden_states.device
    a = arbol_q4.placa(dev)
    if ESPEJO:
        _espejo_estado(runner, hidden_states, a, E.slots or {}, (hay, L, d))
    idx = _idx32(ib, R)
    zonas = _zonas(runner, hidden_states, a, R)
    cuenta_args = None
    if FORMA:
        cnt_cal = E.cnt_cal if (RECALIBRAR and E.todo_sorteo) else None
        cuenta_args = (E.forma, E.banda, E.tab["hojas"], E.num,
                       E.alt.shape[1], arbol_q4.NB, E.tab["hojas"].shape[0],
                       E.cnt_forma, cnt_cal)
    if zonas is not None:
        clave = tuple(zonas)
        if clave != E.clave100:
            E.tabla100 = torch.tensor(zonas, dtype=torch.int64).reshape(-1, 7).to(
                hay.device)
            E.clave100 = clave
        E.z100 = len(zonas)
    _lanzar100((hay, L, d), idx, E.pend_camino, E.pend_ventana, E.hojas_gpu,
               cuenta_args=cuenta_args)
    if not hasattr(E, "pend_slots") or E.pend_slots is None:
        E.pend_slots = set()
    if getattr(ib, "idx_mapping_np", None) is not None:
        for s_i in ib.idx_mapping_np[:R]:
            E.pend_slots.add(int(s_i))
    E.pend_sucio = True
    _informar()


def _informar() -> None:
    """Linea del contador de hojas aceptadas, sin esperar a la placa: copia cada
    INFORME pasos con hojas y la escribe cuando el evento de esa copia termino. Con
    ``FORMA``, tambien las lineas de la forma y de la calibracion y, con
    ``RECALIBRAR``, las tablas f y g rehechas en la placa con los contadores."""
    if E.ev_cont is not None and E.ev_cont.query():
        h, p, c = (int(x) for x in E.h_cont)
        log.warning("[Q4 ARBOL] hojas aceptadas %d en %d pasos con hojas, %d "
                    "descartadas por cerrar grupo de QSA en su posicion real (forma "
                    "%s)", h, p, c, _nombre_forma())
        if FORMA:
            _lineas_forma(c)
        E.ev_cont = None
    if E.ev_cont is None and E.pasos_arbol % INFORME == 1:
        E.h_cont.copy_(E.hojas_gpu, non_blocking=True)
        if FORMA:
            E.h_forma.copy_(E.cnt_forma, non_blocking=True)
            if RECALIBRAR and E.pasos_arbol > 1:
                _recalibrar()
            if RECALIBRAR:
                E.h_cal.copy_(E.cnt_cal, non_blocking=True)
                E.h_FG[0].copy_(E.F, non_blocking=True)
                E.h_FG[1].copy_(E.G, non_blocking=True)
        E.ev_cont = torch.cuda.Event()
        E.ev_cont.record()


def _vistas(c: torch.Tensor, K: int):
    """(f propuestos, f aceptados, g evaluadas, g aceptadas) [K, NB], por forma
    [S, 2] (pedidos-paso, tokens) y hojas [3] de los contadores de SK-102."""
    NB, S = arbol_q4.NB, len(arbol_q4.FORMAS)
    KN = K * NB
    cal = c[:4 * KN].view(4, K, NB)
    return cal[0], cal[1], cal[2], cal[3], c[4 * KN:4 * KN + 2 * S].view(S, 2), \
        c[4 * KN + 2 * S:4 * KN + 2 * S + 3]


def _recalibrar() -> None:
    """f = aceptados / propuestos y g = aceptadas / evaluadas por posicion y tramo, de
    los pasos de sorteo contados desde el arranque o desde el ultimo cambio de version
    de la capa (``E.cnt_cal``), en los tramos con al menos MIN_MUESTRAS; en los demas
    queda el valor vigente (al arrancar, el inicial). En la placa, sin esperar."""
    E.recalibradas += 1
    pf, af, pg, ag, _, _ = _vistas(E.cnt_cal, E.F.shape[0])
    cola_antes = E.F[COLA:].mean(1)
    for tab, p, a in ((E.F, pf, af), (E.G, pg, ag)):
        tab.copy_(torch.where(p >= MIN_MUESTRAS, a.float() / p.clamp_min(1).float(),
                              tab))
    if RESIDUO:
        _cola_conjunta(pf, af, cola_antes)


def _cola_conjunta(pf: torch.Tensor, af: torch.Tensor,
                   cola_antes: torch.Tensor) -> None:
    """RESIDUO (regla ``medible`` de SK-101): desde el paso COLA, f es el promedio
    simple de los NB tramos de la fila, asi que cada fila s >= COLA de ``E.F`` va
    entera a la tasa conjunta de la posicion (aceptados / propuestos de todos los
    tramos). Con menos de MIN_MUESTRAS hereda la de s - 1 (la de COLA, su valor
    vigente): una posicion que deja de recibir muestras (la ultima, que solo las junta
    con la cadena entera) no queda trabada en un valor bajo. Solo ``E.F``."""
    n = pf[COLA:].sum(1)
    tasa = af[COLA:].sum(1).float() / n.clamp_min(1).float()
    previa = cola_antes[0]
    for i in range(n.shape[0]):
        v = torch.where(n[i] >= MIN_MUESTRAS, tasa[i], previa)
        E.F[COLA + i].copy_(v.expand(E.F.shape[1]))
        previa = v


def version_capa() -> int | None:
    """La version de la capa correctora en servicio (None sin capa)."""
    from vllm.idiotsavant.vivo import control as _vc

    v = _vc.actual()
    corr = getattr(v, "corr", None) if v is not None else None
    if corr is None:
        return None
    return int(corr.ranuras[corr.usar]["version"])


def reiniciar_si_cambio(version: int | None) -> bool:
    """RECALIBRAR: con otra version de la capa en servicio, los contadores de la
    calibracion vuelven a cero (las tablas quedan como estan hasta que cada tramo
    junte MIN_MUESTRAS de la version nueva). Los dos rangos cambian de version en el
    mismo paso (la capa tiene que dar el mismo borrador en los dos), asi que
    reinician en el mismo paso y sus tablas siguen iguales. Devuelve si reinicio."""
    if version == E.version_cal:
        return False
    primera = E.version_cal is None
    E.version_cal = version
    if primera or E.cnt_cal is None:
        return False
    E.cnt_cal.zero_()
    E.reinicios += 1
    log.info("[Q4 ARBOL] calibracion de la forma reiniciada: version %s de la capa",
             version)
    return True


def _nombre(h: tuple[int, ...]) -> str:
    return "+".join(map(str, h)) if h else "c"


def _lineas_forma(descartadas: int) -> None:
    c = E.h_forma.clone()
    K = E.F.shape[0]
    pf, af, pg, ag, por_forma, hojas = _vistas(c, K)
    n = [int(x) for x in por_forma[:, 0]]
    t = [int(x) for x in por_forma[:, 1]]
    nombres = [_nombre(h) for h in arbol_q4.FORMAS]
    log.warning(
        "[Q4 ARBOL FORMA] pasos por forma: %s; tok/paso por forma: %s; tok/paso %.3f "
        "en %d pedidos-paso; hojas propuestas %d evaluadas %d aceptadas %d; "
        "descartadas por cierre %d",
        " ".join(f"{nm}={x}" for nm, x in zip(nombres, n)),
        " ".join(f"{nm}={y / max(x, 1):.2f}" for nm, x, y in zip(nombres, n, t)),
        sum(t) / max(sum(n), 1), sum(n), *(int(x) for x in hojas), descartadas)

    def tasas(p, a, eje):
        ps, as_ = p.sum(eje), a.sum(eje)
        return " ".join(f"{i}={int(as_[i])}/{int(ps[i])}"
                        for i in range(ps.shape[0]) if int(ps[i]))

    log.warning(
        "[Q4 ARBOL CALIBRACION] tablas %s; f por posicion (aceptados/propuestos): %s; "
        "g por posicion (aceptadas/evaluadas): %s; f por tramo de p1: %s; g por tramo "
        "de p2/(1-p1): %s",
        f"recalibradas {E.recalibradas} veces en {E.pasos_arbol} pasos con arbol "
        f"(solo pasos de sorteo; reiniciadas {E.reinicios} veces por cambio de la "
        f"capa, version {E.version_cal})"
        if RECALIBRAR else "iniciales",
        tasas(pf, af, 1), tasas(pg, ag, 1), tasas(pf, af, 0), tasas(pg, ag, 0))
    if RECALIBRAR:
        # lo que SK-101 usa en los lotes de sorteo: las tablas vigentes (tramo de
        # arriba por posicion) y las muestras de la calibracion (pasos de sorteo
        # desde el arranque o el ultimo cambio de version)
        cf, _, cg, _, _, _ = _vistas(E.h_cal.clone(), K)
        FG = E.h_FG.clone()
        # con RESIDUO, desde COLA lo que lee SK-101: el promedio de la fila
        f_vig = [float(FG[0, j].mean() if RESIDUO and j >= COLA else FG[0, j, -1])
                 for j in range(K)]
        log.warning(
            "[Q4 ARBOL CALIBRACION] vigentes: f tramo de arriba por posicion (con *, "
            "el promedio de la fila, que es lo que lee SK-101) %s; g "
            "tramo de arriba por posicion %s; muestras de la calibracion f "
            "(propuestos) %s, g (evaluadas) %s",
            " ".join(f"{j}={v:.3f}" + ("*" if RESIDUO and j >= COLA else "")
                     for j, v in enumerate(f_vig)),
            " ".join(f"{j}={float(FG[1, j, -1]):.3f}" for j in range(K)),
            " ".join(f"{j}={int(x)}" for j, x in enumerate(cf.sum(1))),
            " ".join(f"{j}={int(x)}" for j, x in enumerate(cg.sum(1))))


# ───────────────────────────── borrador ─────────────────────────────


def alternativos(puntajes: torch.Tensor, candidatos: torch.Tensor,
                 elegidos: torch.Tensor) -> torch.Tensor:
    """[R, K]: por paso del borrador, el candidato de mayor puntaje que no es el
    elegido (el hermano natural de la fila de la cadena). Con un solo candidato, el
    elegido (la hoja nunca se acepta: la cadena va primero)."""
    p = puntajes.masked_fill(candidatos == elegidos[..., None], float("-inf"))
    j = p.argmax(-1, keepdim=True)
    alt = candidatos.gather(-1, j).squeeze(-1)
    return torch.where(torch.isinf(p.gather(-1, j).squeeze(-1)), elegidos, alt)


def _guardar_alternativos(spec, ib, draft) -> None:
    if torch.cuda.is_current_stream_capturing():
        return
    R = int(ib.num_reqs)
    if E.alt is None:
        n, K = spec.max_num_reqs, spec.num_speculative_steps
        dev = draft.device
        E.alt = torch.zeros(n, K, dtype=torch.int64, device=dev)
        E.pend_camino = torch.arange(1, T + 1, dtype=torch.int32,
                                     device=dev).repeat(n, 1)
        E.pend_ventana = torch.arange(VEN, dtype=torch.int32, device=dev).repeat(n, 1)
        E.hojas_gpu = torch.zeros(3, dtype=torch.int64, device=dev)
        E.h_cont = torch.zeros(3, dtype=torch.int64, pin_memory=True)
        if spec.draft_logits is None:
            raise RuntimeError("VLLM_Q4_ARBOL_HOJAS: las hojas salen de los candidatos "
                               "que guarda el borrador probabilistico "
                               "(draft_sample_method='probabilistic')")
        if FORMA:
            _preparar_forma(spec, n, K, dev)
    if R == 0:
        return
    if FORMA:
        _elegir_forma(spec, ib, draft, R)
        return
    sl = ib.idx_mapping[:R].long()
    E.alt[sl] = alternativos(spec._selector_scores[:R],
                             spec._cached_candidate_ids[sl], draft[:R].long())


def _preparar_forma(spec, n: int, K: int, dev) -> None:
    if K != T - 1 or K > 32:
        raise RuntimeError(f"VLLM_Q4_ARBOL_FORMA: {K} pasos del borrador; las formas "
                           f"son de {T} filas")
    NB = arbol_q4.NB
    E.forma = torch.zeros(n, dtype=torch.int32, device=dev)
    E.banda = torch.zeros(n, 2 * K, dtype=torch.int32, device=dev)
    E.tab = arbol_q4.tablas_formas(dev)
    centro = (torch.arange(NB, dtype=torch.float32, device=dev) + 0.5) / NB
    E.F0 = centro.repeat(K, 1).contiguous()
    E.G0 = E.F0.clone()
    E.F, E.G = E.F0.clone(), E.G0.clone()
    if HOJA_UNICA:
        from vllm.idiotsavant import hoja_unica_q4

        # el tramo 0 de g es el de un solo candidato vivo (ver ``G_TRAMO0``); solo en
        # la tabla de los lotes de sorteo (la recalibracion lo reemplaza al juntar
        # muestras): ``E.G0``, la de un lote con algun greedy, queda como siempre
        E.G[:, 0] = hoja_unica_q4.G_TRAMO0
    m = 4 * K * NB + 2 * len(arbol_q4.FORMAS) + 3
    E.cnt_forma = torch.zeros(m, dtype=torch.int64, device=dev)
    if RECALIBRAR:
        E.cnt_cal = torch.zeros(m, dtype=torch.int64, device=dev)
        # copias fijadas para la linea de la calibracion (sin esperar a la placa):
        # los contadores de los pasos de sorteo y las tablas vigentes f y g
        E.h_cal = torch.zeros(m, dtype=torch.int64, pin_memory=True)
        E.h_FG = torch.zeros((2, *E.F.shape), dtype=torch.float32, pin_memory=True)
    E.h_forma = torch.zeros(m, dtype=torch.int64, pin_memory=True)


def _tablas_del_lote() -> tuple[torch.Tensor, torch.Tensor]:
    """(F, G) de SK-101 en este paso: las medidas (``E.F``/``E.G``) solo con
    RECALIBRAR y en un lote todo de sorteo (con algun greedy, las iniciales: lo que
    se mide es la aceptacion con temperatura); sin RECALIBRAR, siempre las iniciales
    (``E.F0``/``E.G0``), tambien con RESIDUO (DECISIONES 88: una cola constante
    medida, descartada). La misma fuente que la recalibracion (``_sorteo_del_lote``
    de este paso)."""
    if RECALIBRAR and E.todo_sorteo:
        return E.F, E.G
    return E.F0, E.G0


def _elegir_forma(spec, ib, draft, R: int) -> None:
    """SK-101: alternativos, tramos y forma del paso siguiente de cada pedido, con la
    base real (``num_computed_tokens`` de la placa, ya con este paso). Solo en el
    ``propose`` de un ``sample_tokens`` (el runner de ese paso): en el calentamiento y
    en las corridas de relleno no se elige y la ranura queda con lo que tenia (al
    reservar, la cadena)."""
    runner = E.muestreo
    if runner is None:
        return
    sc, cand = spec._selector_scores, spec._cached_candidate_ids
    if (sc.dtype, cand.dtype, draft.dtype) != (torch.float32, torch.int64,
                                               torch.int64) or draft.stride(0) != \
            draft.shape[1] or not sc.is_contiguous() or not cand.is_contiguous():
        raise RuntimeError("VLLM_Q4_ARBOL_FORMA: SK-101 con puntajes, candidatos o "
                           "borrador en otro formato")
    ncomp = runner.req_states.num_computed_tokens.gpu
    if ncomp.dtype != torch.int32:
        raise RuntimeError(f"VLLM_Q4_ARBOL_FORMA: num_computed_tokens {ncomp.dtype}")
    # p1/p2 de softmax(puntaje / T) del pedido (T = 0: softmax(puntaje), greedy)
    temp = runner.sampler.sampling_states.temperature.gpu
    if temp.dtype != torch.float32:
        raise RuntimeError(f"VLLM_Q4_ARBOL_FORMA: temperatura {temp.dtype}")
    idx = _idx32(ib, R)
    if RECALIBRAR:
        reiniciar_si_cambio(version_capa())
    F, G = _tablas_del_lote()
    elegir_forma(sc, cand, draft, idx, ncomp, temp, F, G,
                 E.tab["hojas"], E.alt, E.forma, E.banda, medible=RESIDUO)
    if RESIDUO:
        from vllm.idiotsavant import residuo_q4

        residuo_q4.sortear_hojas(sc, cand, draft, idx, ncomp, temp,
                                 runner.sampler.sampling_states.seeds.gpu, E.alt)
        if HOJA_UNICA:
            from vllm.idiotsavant import hoja_unica_q4

            hoja_unica_q4.corregir(sc, cand, draft, idx, temp,
                                   hoja_unica_q4.alt2(sc.device), E.alt)


def elegir_forma(sc, cand, draft, idx, ncomp, temp, F, G, hojas, alt, forma,
                 banda, medible: bool = False) -> None:
    """SK-101 sobre los R = len(idx) pedidos (ver la cabecera del .cu); ``temp``
    [max_reqs] fp32 la temperatura por ranura; ``medible``: la regla de T2 en los
    pedidos con temperatura."""
    K = alt.shape[1]
    _kernel("k101", "sk101_arbol_forma.cu", "sk101_arbol_forma").lanzar(
        (idx.shape[0], 1), [sc, cand, draft, idx, ncomp, temp, F, G, hojas,
                            hojas.shape[0], K, sc.shape[2], F.shape[1], int(medible),
                            alt, forma, banda])


def aplicar_forma(forma, idx, R: int, P: int, tab, alt, espejo: bool, padre, salto,
                  retro, input_ids) -> None:
    """SK-102 (aplicar) sobre max(R, P) pedidos (ver la cabecera del .cu)."""
    _kernel("k102a", "sk102_arbol_aplicar.cu", "sk102_arbol_aplicar").lanzar(
        (max(R, P), 1), [forma, idx, R, T, tab["padre"], tab["salto"], tab["retro"], alt,
                       alt.shape[1], int(espejo), padre, salto, retro, input_ids])


def contar_forma(forma, idx, banda, hojas, num, hay, d, K: int, NB: int,
                 cnt) -> None:
    """SK-102 (cuenta) sobre los R = len(idx) pedidos (ver la cabecera del .cu)."""
    R = idx.shape[0]
    _kernel("k102c", "sk102_arbol_aplicar.cu", "sk102_arbol_cuenta").lanzar(
        ((R + 31) // 32, 1), [forma, idx, R, banda, hojas, num, hay, d, K, NB,
                            hojas.shape[0], cnt])


# ───────────────────────────── instalacion ─────────────────────────────


def instalar() -> None:
    if not arbol_q4.ACTIVO or E.instalado:
        return
    from vllm.v1.worker.gpu.model_states import mamba_hybrid as mh

    msc = mh.MambaHybridModelState
    attn0, inp0 = msc.prepare_attn, msc.prepare_inputs

    def prepare_attn(self, input_batch, *args, **kw):
        if kw.get("for_capture", False):
            # Evitar que rope() en dummy_run vea E.en_arbol=True de un paso real anterior
            E.en_arbol = False
        else:
            if TIEMPOS:
                _tiempos_paso()
                _tie["temp"] = _con_temperatura(input_batch)
            with _Tramo("armar"):
                armar(input_batch, arbol_q4.placa(input_batch.idx_mapping.device))
            if TIEMPOS:
                _tie["tipo"] = _tipo()
                _tiempos_linea()
        return attn0(self, input_batch, *args, **kw)

    def prepare_inputs(self, input_batch, req_states):
        out = inp0(self, input_batch, req_states)
        with _Tramo("rope"):
            rope(out, arbol_q4.placa(input_batch.idx_mapping.device))
        if ESPEJO and E.en_arbol and E.leidos < LEIDOS:
            _leer_placa(self, input_batch, out)
        return out

    if FORMA and HOJAS:
        raise ValueError("VLLM_Q4_ARBOL_FORMA=1 no va con VLLM_Q4_ARBOL_HOJAS (la "
                         "forma la elige SK-101)")
    if RECALIBRAR and not FORMA:
        raise ValueError("VLLM_Q4_ARBOL_FORMA_RECALIBRAR=1 pide VLLM_Q4_ARBOL_FORMA=1")
    from vllm.idiotsavant.vivo import control as _vivo

    if COINCIDENCIA and _vivo.ACTIVO:
        raise ValueError("VLLM_Q4_ARBOL_COINCIDENCIA=1 (diagnostico) no va con "
                         "VLLM_Q4_VIVO: el rechazo por coincidencia no llena los "
                         "buffers de la capa en vivo")
    if HOJAS and _vivo.ACTIVO:
        raise ValueError(
            "VLLM_Q4_ARBOL_HOJAS no va con VLLM_Q4_VIVO: la captura liviana de la "
            "capa en vivo con el arbol (arbol_vivo) es la de VLLM_Q4_ARBOL_FORMA "
            "(las hojas que elige SK-101)")
    if FORMA and _vivo.ACTIVO:
        from vllm.idiotsavant.vivo import opciones as _opc

        if _opc.nivel_captura() != 0:
            raise ValueError(
                f"VLLM_Q4_VIVO_CAPTURA={_opc.nivel_captura()} no va con "
                "VLLM_Q4_ARBOL_FORMA: la captura completa (la union de propuesta y "
                "verificacion) supone la cadena; con el arbol va la captura liviana "
                "de la capa (VLLM_Q4_VIVO_CAPTURA=0)")
    if RESIDUO and not FORMA:
        raise ValueError("VLLM_Q4_ARBOL_RESIDUO=1 pide VLLM_Q4_ARBOL_FORMA=1")
    if RESIDUO and COINCIDENCIA:
        raise ValueError("VLLM_Q4_ARBOL_RESIDUO=1 no va con VLLM_Q4_ARBOL_COINCIDENCIA"
                         "=1 (son dos aceptaciones distintas)")
    if HOJA_UNICA and not RESIDUO:
        raise ValueError("VLLM_Q4_ARBOL_HOJA_UNICA=1 pide VLLM_Q4_ARBOL_RESIDUO=1")
    if HOJA_UNICA and not RECALIBRAR:
        raise ValueError(
            "VLLM_Q4_ARBOL_HOJA_UNICA=1 pide VLLM_Q4_ARBOL_FORMA_RECALIBRAR=1: sin "
            "ella el tramo alto de f queda en el inicial (0,975) y SK-101 no cuelga "
            "nunca la hoja en un nodo con un solo candidato")
    if PRESUPUESTO and not FORMA:
        raise ValueError("VLLM_Q4_ARBOL_PRESUPUESTO=1 pide VLLM_Q4_ARBOL_FORMA=1")
    msc.prepare_attn, msc.prepare_inputs = prepare_attn, prepare_inputs
    if CON_HOJAS:
        _instalar_hojas()
    elif TIEMPOS:
        _instalar_tiempos_cadena()
    if COINCIDENCIA or RESIDUO:
        _instalar_coincidencia()
    if PRESUPUESTO:
        _instalar_presupuesto()
    if TIEMPOS:
        _instalar_tiempos_muestreo()
    E.instalado = True
    coinc = (" aceptacion por coincidencia (diagnostico)" if COINCIDENCIA else
             " hoja contra el residuo del bloque con temperatura"
             + (" y hoja determinista con un solo candidato" if HOJA_UNICA else "")
             if RESIDUO else "")
    log.info("[Q4 ARBOL] instalado en el runner v2: forma con hojas de %s",
             f"{_nombre_forma()}"
             f"{' recalibrada cada %d pasos' % INFORME if RECALIBRAR else ''}"
             f"{' sin aceptar (diagnostico)' if SIN_ACEPTAR else ''}"
             f"{' espejo (diagnostico)' if ESPEJO else ''}{coinc}"
             f"{' y presupuesto de pensamiento por camino' if PRESUPUESTO else ''}"
             if CON_HOJAS else f"ninguna (la cadena){coinc}")


def _instalar_coincidencia() -> None:
    """``COINCIDENCIA`` o ``RESIDUO``: el gancho del rechazo tambien en los pasos de
    cadena (sin hojas no lo puso ``_instalar_hojas``; con ``RESIDUO`` la cadena sigue
    por upstream) y, con hojas, las penalidades por rama en los pasos con arbol."""
    global _rejection0
    from vllm.v1.worker.gpu.sample import penalties as pn
    from vllm.v1.worker.gpu.spec_decode import rejection_sampler as rs

    if _rejection0 is None:
        _rejection0 = rs.rejection_sample
        rs.rejection_sample = _rejection_sample
    if not CON_HOJAS:
        return
    pen0 = pn.PenaltiesState.apply_penalties

    def apply_penalties(self, logits, expanded_idx_mapping, idx_mapping_np,
                        input_ids, expanded_local_pos):
        if not (E.en_arbol and logits.shape[0] == E.filas):
            return pen0(self, logits, expanded_idx_mapping, idx_mapping_np, input_ids,
                        expanded_local_pos)
        if not np.any(self.use_penalty[idx_mapping_np]):
            return None
        from vllm.idiotsavant import penal_arbol_q4

        a = arbol_q4.placa(logits.device)
        penal_arbol_q4.penalidades_arbol(
            logits, expanded_idx_mapping, input_ids, a.padre, T,
            self.repetition_penalty.gpu, self.frequency_penalty.gpu,
            self.presence_penalty.gpu, self.prompt_bin_mask, self.output_bin_counts)
        return None

    pn.PenaltiesState.apply_penalties = apply_penalties


def caminos_presupuesto(tokens: torch.Tensor, padre: torch.Tensor):
    """El camino ancla -> fila de cada fila, para el kernel del presupuesto con
    ``path_len = T``: ``(caminos [R*T, T] int32, profundidad [R*T] int32)``. En las
    formas del Qwen4 (``arbol_q4.padres_forma``) cada hoja cuelga de la cadena: los
    ancestros de una fila de profundidad d = padre + 1 son las filas 0..d-1. Lo mismo
    que ``arbol_borrador.caminos_de_tokens`` con ``bits_ancestros(padre)``."""
    R, n = tokens.shape
    prof = (padre[:, :n] + 1).to(torch.int32)
    k = torch.arange(n, device=tokens.device)
    p = prof[:, :, None]
    tok = tokens.to(torch.int32)
    caminos = torch.where(k < p, tok[:, None, :], 0)
    caminos = torch.where(k == p, tok[:, :, None], caminos)
    return caminos.reshape(R * n, n).contiguous(), prof.reshape(-1)


def _instalar_presupuesto() -> None:
    """``PRESUPUESTO``: ``thinking_budget.apply_thinking_budget`` (upstream) toma la
    posicion local de la fila como profundidad y las filas anteriores como su prefijo
    (supone cadena). En un paso con arbol de T filas por pedido, cada fila recibe su
    camino y su profundidad; en cualquier otro paso, upstream sin cambios."""
    from vllm.v1.worker.gpu.sample import thinking_budget as tb

    aplicar0 = tb.apply_thinking_budget

    def apply_thinking_budget(logits, req_ids, expanded_idx_mapping, budget,
                              all_token_ids, total_len, input_ids, expanded_local_pos,
                              *args, **kw):
        R = req_ids.shape[0]
        if PRESUPUESTO and E.en_arbol and logits.shape[0] == E.filas == R * T:
            padre = arbol_q4.placa(logits.device).padre[:R]
            input_ids, expanded_local_pos = caminos_presupuesto(
                input_ids.view(R, T), padre)
            kw["path_len"] = T
        return aplicar0(logits, req_ids, expanded_idx_mapping, budget, all_token_ids,
                        total_len, input_ids, expanded_local_pos, *args, **kw)

    tb.apply_thinking_budget = apply_thinking_budget


def _instalar_tiempos_muestreo() -> None:
    """``--arbol-tiempos``: los subtramos de ``aceptar`` (``SUBTRAMOS``), envolviendo lo
    que ya este puesto (va despues de los demas ganchos). Solo mide."""
    from vllm.v1.worker.gpu import model_runner as mr
    from vllm.v1.worker.gpu.sample import penalties as pn
    from vllm.v1.worker.gpu.sample import sampler as smp
    from vllm.v1.worker.gpu.sample import states as sst
    from vllm.v1.worker.gpu.spec_decode import rejection_sampler as rs

    def medir(nombre, f):
        def g(*args, **kw):
            with _Tramo(nombre):
                return f(*args, **kw)
        return g

    smp.Sampler.apply_sampling_params = medir(
        "procesar", smp.Sampler.apply_sampling_params)
    pn.PenaltiesState.apply_penalties = medir(
        "penal", pn.PenaltiesState.apply_penalties)
    ss = sst.SamplingStates
    ss.apply_temperature = medir("temp_minp", ss.apply_temperature)
    ss.apply_min_p = medir("temp_minp", ss.apply_min_p)
    ss.apply_top_k_top_p = medir("topk_topp", ss.apply_top_k_top_p)
    if _rejection0 is None:  # sin gancho propio: el de upstream es el bloque
        rs.rejection_sample = medir("bloque", rs.rejection_sample)
    rs.rejection_sample = medir("rechazo", rs.rejection_sample)

    cls = mr.GPUModelRunner
    sample0 = cls.sample

    def sample(self, hidden_states, input_batch, grammar_output):
        if _tie["runner"] is None:
            _tie["runner"] = self
            self.model.compute_logits = medir("logits", self.model.compute_logits)
        return sample0(self, hidden_states, input_batch, grammar_output)

    cls.sample = sample


def _instalar_tiempos_cadena() -> None:
    """``--arbol-tiempos`` sin hojas: los tramos del muestreo y del borrador de la
    cadena (la base contra la que se miden los del arbol), sin cambiar nada mas."""
    from vllm.v1.worker.gpu import model_runner as mr
    from vllm.v1.worker.gpu.spec_decode.dflash2 import speculator as d2

    cls = mr.GPUModelRunner
    sample0 = cls.sample
    propose0 = d2.DFlash2Speculator.propose

    def sample(self, hidden_states, input_batch, grammar_output):
        with _Tramo("aceptar"):
            return sample0(self, hidden_states, input_batch, grammar_output)

    def propose(self, input_batch, *args, **kw):
        with _Tramo("borrador"):
            return propose0(self, input_batch, *args, **kw)

    cls.sample, d2.DFlash2Speculator.propose = sample, propose


def _instalar_hojas() -> None:
    global _rejection0
    from vllm.v1.worker.gpu import model_runner as mr
    from vllm.v1.worker.gpu.spec_decode import rejection_sampler as rs
    from vllm.v1.worker.gpu.spec_decode.dflash2 import speculator as d2

    _rejection0 = rs.rejection_sample
    rs.rejection_sample = _rejection_sample

    # logprobs: el bono tras una hoja aceptada sale de la fila de la hoja (el modulo
    # del 27B no cambia; su funcion sigue para todo lo que no es un paso con hojas)
    from vllm.idiotsavant import arbol_logprobs as alp

    filas0 = alp.filas_que_generaron

    def filas_que_generaron(num_logits, num_reqs):
        if E.en_arbol and E.res is not None and num_logits == num_reqs * T \
                and E.res[0].shape[0] == num_reqs:
            return filas_hoja(E.res, E.num, num_logits)
        return filas0(num_logits, num_reqs)

    alp.filas_que_generaron = filas_que_generaron

    cls = mr.GPUModelRunner
    sample0, tokens0 = cls.sample, cls.sample_tokens

    def sample_tokens(self, grammar_output):
        st = self.execute_model_state
        if st is not None:
            E.aux, E.slots = st.aux_hidden_states, st.slot_mappings_by_layer
        E.muestreo = self  # el propose de este paso es el de un paso de verdad
        try:
            return tokens0(self, grammar_output)
        finally:
            E.aux = E.slots = E.muestreo = None

    def sample(self, hidden_states, input_batch, grammar_output):
        E.runner = self
        with _Tramo("aceptar"):
            out = sample0(self, hidden_states, input_batch, grammar_output)
        if E.res is not None:
            with _Tramo("compactar"):
                compactar(self, hidden_states, input_batch)
        return out

    cls.sample, cls.sample_tokens = sample, sample_tokens

    spc = d2.DFlash2Speculator
    propose0 = spc.propose

    def propose(self, input_batch, *args, **kw):
        with _Tramo("borrador"):
            draft = propose0(self, input_batch, *args, **kw)
        with _Tramo("alternativos"):
            _guardar_alternativos(self, input_batch, draft)
        return draft

    spc.propose = propose
