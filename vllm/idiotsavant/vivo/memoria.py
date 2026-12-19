# SPDX-License-Identifier: Apache-2.0
"""Memoria corta del borrador (DFlash2-plus etapa 1, ``VLLM_Q4_VIVO_MEMORIA_N``).

Ventana por pedido de hasta N palabras DISTINTAS de lo emitido (y, con ``siembra``,
de las ultimas del prompt), en la placa, en los dos rangos, indexada por la ranura del
pedido (``[max_num_reqs + 1, N]``; la ultima ranura es de descarte). Cada lugar
guarda:

* ``ids`` int32: la palabra (-1 vacio);
* ``ult`` int32: el indice (dentro de lo generado) de su ultima aparicion; las del
  prompt van en negativo (-1 el ultimo token del prompt); ``VACIO`` en los vacios;
* ``punt`` float32: su puntaje al aparecer por ultima vez: al emitirse,
  ``punt <- punt * 2^(-d / vida) + 1`` (d: tokens desde la aparicion anterior; vida 0:
  1, sin memoria de repeticiones). La primera vez, 1;

y ``largo`` int64 los tokens emitidos. Una palabra nueva con la ventana llena entra
en lugar de la de menor puntaje decaido (``punt * 2^(-d / vida)``; con vida 0 todos
valen 1) y, a igual puntaje, de la menos reciente. La actualiza ``anotar`` desde
``Vivo.verificado`` (un kernel por paso, sin sincronizar) antes de ``armar``/
``propose`` del mismo paso; ``reiniciar`` la vacia al entrar el pedido (si vuelve de
un desalojo, la llena con las ultimas N palabras distintas de lo generado, puntaje 1)
y, con ``siembra`` S > 0 en el tramo con el que entra el pedido (solo grupo vivo),
agrega las ultimas S palabras distintas del prompt que no esten ya (del final hacia
atras, sin los tokens agregados del tokenizador, ids >= ``opciones.ESPECIALES``),
puntaje 1, mas viejas que todo lo emitido; en total no pasa de N. Una vez por pedido,
en el host, fuera del camino de cada paso.

Lista: ``caidas`` [ranura] cuenta los desalojos (palabra nueva con la ventana llena);
al reiniciar una ranura, lo del pedido que la ocupaba (palabras en la lista, si
estaba llena, caidas y sembradas) se suma por grupo en ``lista`` (en la placa, sin
sincronizar); ``resumen`` lo da junto con los pedidos que todavia ocupan ranura.

Empujon en la cabeza del borrador (``top_k``, en lugar de
``LogitsProcessor.get_top_k_tokens`` desde ``vocab_borrador.top_k``): en la fila de
la posicion j de un pedido, a cada palabra de su ventana se le suma, sobre el logit
bf16 de la cabeza y ANTES de elegir los 16 candidatos, w segun la forma del tramo
(d: distancia a la ultima aparicion, 0 si es el ultimo token emitido):

* ``plana``: beta;
* ``decae``: beta * 2^(-d / decaimiento) (decaimiento 0: beta);
* ``lista``: beta * min(punt * 2^(-d / vida), 3) / 3.

beta y decaimiento van por tramo y posicion; forma y vida, por tramo. Cada rango suma
sobre su parte del vocabulario y elige sus 16; el all-gather y el top-16 final son los
de siempre, asi que los dos rangos eligen los mismos 16. Los valores que salen traen w:
son los ``unary_logits`` del selector, el recorrido sortea de ellos y
``_cache_draft_logits`` los escribe en ``draft_logits``, que lee el rechazo. Con beta 0
la fila no se toca (salida temprana del kernel): los mismos bits. w queda redondeado
al paso de bf16 del logit (0,0625 entre 8 y 16, 0,125 entre 16 y 32).

Tablas como la de tau (filas de control en 0: sin empujon), espejo en el host,
copiadas por pedido en ``armar``.

La cabeza registra por pedido y posicion los 16 candidatos y sus valores (sin escala ni
tope suave). ``anotar`` cuenta, por grupo, tramo, posicion y clase (``aceptada``: el
token del borrador que paso; ``rechazo``: el ultimo emitido, sorteado por el rechazo),
en las posiciones con borrador y token emitido: ``emitidas``, en la ventana
(``en_ventana``), entre los 16 (``en_16``), entre los 16 con w > 0 (``con_beta``) y
``por_beta``: ademas su valor sin w queda debajo del 16.o valor CON empujon. Es una
cota superior de los que entraron por el empujon (el 16.o sin empujon nunca es mayor
que el 16.o con empujon); todo en unidades del logit, antes de la escala.

``mem_beta`` de la captura (el w de cada candidato) se calcula en ``propuesto``, solo
con la captura prendida.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Sequence

import numpy as np
import torch

from vllm.idiotsavant.vivo import alternar, calibracion, opciones, tramo
from vllm.logger import init_logger

log = init_logger(__name__)

NT = len(opciones.TRAMOS)
NG = len(opciones.GRUPOS)
K = opciones.CANDIDATOS
CLASES = ("aceptada", "rechazo")
# borrador_empujado: la palabra del borrador en esa posicion tenia empujon; en
# ``aceptada``, la aceptada; en ``rechazo``, la rechazada (el costo del empujon)
# marcado_corr: la emitida estaba en la lista marcada como correccion (solo con
# ``corr`` > 0 en algun tramo: con todo en 0 no se llevan las marcas)
# borrador: la palabra del borrador en la posicion (aceptada en la clase aceptada,
# rechazada en la de rechazo); borrador_por_beta: esa palabra estaba entre los 16
# SOLO por el empujon de la lista; fuera_16: la emitida estaba en la lista pero no
# entre los 16; borrador_marcado_corr: la palabra del borrador estaba en la lista
# marcada como correccion y empujada (solo con ``corr`` > 0)
CUENTAS = ("emitidas", "en_ventana", "en_16", "con_beta", "por_beta",
           "borrador_empujado", "marcado_corr", "borrador", "borrador_por_beta",
           "fuera_16", "borrador_marcado_corr")
# pares, en la posicion 0: emitidas, la emitida era sucesor guardado del anterior,
# con empujon de pares entre los 16, entro a los 16 por ese empujon, y la palabra
# del borrador tenia empujon de pares (aceptada o rechazada, segun la clase)
CUENTAS_PARES = ("emitidas", "sucesor", "con_pares", "por_pares", "borrador_pares",
                 "borrador", "borrador_por_pares", "fuera_16")
CORR_MAX = 8.0
# pedidos con su lista en ``resumen`` (los ultimos, por id externo)
PEDIDOS_MAX = 256
BETA_MIN, BETA_MAX = opciones.BETA_MIN, opciones.BETA_MAX
DEC_MIN, DEC_MAX = 0.0, float(opciones.MEMORIA_N_MAX)
FORMAS = opciones.FORMAS
DECAE = FORMAS.index("decae")
TOPE = opciones.TOPE_PUNTAJE
# ``ult`` de un lugar vacio (mas viejo que cualquier palabra del prompt)
VACIO = -(2 ** 31) + 1
# lista al reiniciar una ranura, por grupo: pedidos, palabras, llenas, caidas,
# sembradas
LISTA = ("pedidos", "palabras", "llenas", "caidas", "sembradas")
# lo mismo por tramo (palabras y llenas: las de la lista del tramo, con listas por
# tramo; caidas: por emisiones del tramo)
LISTA_TRAMO = ("palabras", "llenas", "caidas")
# ``compartida``: una lista (bloque 0); ``por_tramo``: tres listas independientes,
# una por tramo (bloque = tramo), cada una sin repetidos, con su cupo n y su
# desalojo; una palabra puede estar en las tres
LISTAS = ("compartida", "por_tramo")
# campos de la orden ``memoria`` por posicion: rango
CAMPOS = {"beta": (BETA_MIN, BETA_MAX), "decaimiento": (DEC_MIN, DEC_MAX)}
# campos de la orden ``memoria`` por tramo (un numero): rango
POR_TRAMO = {"corr": (0.0, CORR_MAX), "beta_pares": (BETA_MIN, BETA_MAX)}

_instalada = False
_primera = True


def validar(valores, posiciones: int, nombre: str = "beta") -> list[float]:
    """Lista de P floats finitos y >= 0 (``ValueError`` si no)."""
    if not isinstance(valores, list | tuple):
        raise ValueError(f"{nombre}: va una lista de numeros, uno por posicion")
    if len(valores) != posiciones:
        raise ValueError(f"{nombre}: van {posiciones} (posiciones del borrador), "
                         f"vinieron {len(valores)}")
    lo, hi = CAMPOS[nombre]
    out = []
    for x in valores:
        if isinstance(x, bool) or not isinstance(x, int | float):
            raise ValueError(f"{nombre}: {x!r} no es un numero")
        x = float(x)
        if not math.isfinite(x) or x < 0:
            raise ValueError(f"{nombre}: {x!r} (van finitos y >= 0; se recorta a "
                             f"[{lo:g}, {hi:g}])")
        out.append(x)
    return out


def recortar(valores: list[float], nombre: str = "beta"
             ) -> tuple[np.ndarray, list[int]]:
    lo, hi = CAMPOS[nombre]
    v = np.asarray(valores, np.float32)
    r = np.clip(v, np.float32(lo), np.float32(hi)).astype(np.float32)
    return r, [j for j in range(len(v)) if r[j] != v[j]]


def leer_orden(o: dict, posiciones: int,
               tope: int = opciones.MEMORIA_N_MAX) -> tuple[dict, dict]:
    """De la orden ``memoria``: (valores nuevos por campo, lo recortado por campo).
    ``beta``/``decaimiento`` por posicion, ``forma`` (``FORMAS``), ``vida`` (tokens,
    recorta a [0, ``VIDA_MAX``]), ``siembra`` y ``n`` (lugares en uso, de
    ``MEMORIA_N_USO_MIN`` a ``tope``, fuera de rango rechazada) por tramo.
    ``ValueError`` si no hay ninguno o uno esta mal."""
    nuevos: dict = {}
    recortados: dict = {}
    for k in CAMPOS:
        if o.get(k) is not None:
            nuevos[k], recortados[k] = recortar(validar(o[k], posiciones, k), k)
    if o.get("forma") is not None:
        if o["forma"] not in FORMAS:
            raise ValueError(f"forma {o['forma']!r}: va una de {list(FORMAS)}")
        nuevos["forma"] = np.int32(FORMAS.index(o["forma"]))
        recortados["forma"] = []
    if o.get("vida") is not None:
        x = o["vida"]
        if isinstance(x, bool) or not isinstance(x, int | float) or not (
                math.isfinite(float(x)) and x >= 0):
            raise ValueError(f"vida {x!r}: va un numero finito >= 0 (tokens; 0 sin "
                             "memoria de repeticiones)")
        v = np.float32(min(float(x), opciones.VIDA_MAX))
        nuevos["vida"], recortados["vida"] = v, ([] if v == x else [0])
    if o.get("siembra") is not None:
        x = o["siembra"]
        if isinstance(x, bool) or not isinstance(x, int) or x < 0:
            raise ValueError(f"siembra {x!r}: va un entero >= 0 (palabras del final "
                             "del prompt; 0 sin siembra)")
        v = np.int32(min(x, opciones.MEMORIA_N_MAX))
        nuevos["siembra"], recortados["siembra"] = v, ([] if v == x else [0])
    if o.get("n") is not None:
        x = o["n"]
        lo = opciones.MEMORIA_N_USO_MIN
        if isinstance(x, bool) or not isinstance(x, int) or not lo <= x <= tope:
            raise ValueError(f"n {x!r}: va un entero de {lo} a {tope} (el tope del "
                             "arranque, VLLM_Q4_VIVO_MEMORIA_N)")
        nuevos["n"], recortados["n"] = np.int32(x), []
    for k, (lo_, hi_) in POR_TRAMO.items():
        if o.get(k) is None:
            continue
        x = o[k]
        if isinstance(x, bool) or not isinstance(x, int | float) or not (
                math.isfinite(float(x)) and x >= 0):
            raise ValueError(f"{k} {x!r}: va un numero finito >= 0 (recorta a "
                             f"[{lo_:g}, {hi_:g}])")
        v = np.float32(min(max(float(x), lo_), hi_))
        nuevos[k], recortados[k] = v, ([] if v == x else [0])
    if o.get("listas") is not None:
        if o["listas"] not in LISTAS:
            raise ValueError(f"listas {o['listas']!r}: va una de {list(LISTAS)}")
        nuevos["listas"] = np.int32(LISTAS.index(o["listas"]))
        recortados["listas"] = []
    if o.get("cruce") is not None:
        x = o["cruce"]
        if isinstance(x, bool) or not isinstance(x, int | float) or not (
                math.isfinite(float(x)) and 0 <= x <= 1):
            raise ValueError(f"cruce {x!r}: va un numero de 0 a 1 (beta de las "
                             "palabras de las otras listas, con listas por tramo)")
        nuevos["cruce"], recortados["cruce"] = np.float32(x), []
    if not nuevos and not alternar.leer(o) and not calibracion.leer(o):
        raise ValueError("memoria: va beta y/o decaimiento (por posicion), forma, "
                         "vida, siembra, n, listas y/o cruce (por tramo), o "
                         "alternar/alternar_semilla/calibrar")
    return nuevos, recortados


def peso(beta, dec, forma, vida, punt, d):
    """w (torch; lo mismo que ``memoria_kernels._peso``)."""
    caida = torch.where(dec > 0, torch.exp2(-d / dec.clamp(min=1e-6)), 1.0)
    s = punt * torch.where(vida > 0, torch.exp2(-d / vida.clamp(min=1e-6)), 1.0)
    lista = s.clamp(max=TOPE) / TOPE
    return beta * torch.where(forma == 0, 1.0, torch.where(forma == 1, caida, lista))


def _np2(x: int) -> int:
    return 1 << max(0, int(x) - 1).bit_length()


class Memoria:
    def __init__(self, max_num_reqs: int, posiciones: int, n: int,
                 device: torch.device, pares: int = 0) -> None:
        if not opciones.MEMORIA_N_MIN <= n <= opciones.MEMORIA_N_MAX:
            raise ValueError(f"memoria: N={n} va de {opciones.MEMORIA_N_MIN} a "
                             f"{opciones.MEMORIA_N_MAX}")
        filas = max_num_reqs + 1
        self.N = n
        self.P = P = posiciones
        self.descarte = max_num_reqs
        dev = device
        # tres bloques de N por ranura (``LISTAS``); ``ids``/``ult``/``punt`` son el
        # bloque 0 (la lista compartida)
        self.ids3 = torch.full((filas, NT, n), -1, dtype=torch.int32, device=dev)
        self.ult3 = torch.full_like(self.ids3, VACIO)
        self.punt3 = torch.zeros(filas, NT, n, dtype=torch.float32, device=dev)
        self.ids, self.ult, self.punt = (self.ids3[:, 0], self.ult3[:, 0],
                                         self.punt3[:, 0])
        # desalojos por tramo de la emision que los causo
        self.caidas = torch.zeros(filas, NT, dtype=torch.int64, device=dev)
        self.lista = torch.zeros(NG, len(LISTA), dtype=torch.int64, device=dev)
        self.lista_tramo = torch.zeros(NG, NT, len(LISTA_TRAMO), dtype=torch.int64,
                                       device=dev)
        # listas (por tramo de entrada; por ranura, la del pedido), cruce (por
        # tramo de la propuesta, via ``armar``) y tramo de la propuesta
        self.tabla_listas = torch.zeros(2 * NT, dtype=torch.int32, device=dev)
        self.listas = np.zeros(NT, np.int32)
        self.modo_req = torch.zeros(filas, dtype=torch.int32, device=dev)
        self.tabla_cruce = torch.zeros(2 * NT, dtype=torch.float32, device=dev)
        self.cruce = np.zeros(NT, np.float32)
        self.cruce_req = torch.zeros(filas, dtype=torch.float32, device=dev)
        self.tramo_m = torch.zeros(filas, dtype=torch.int32, device=dev)
        # grupo y sembradas del pedido que ocupa cada ranura (-1: libre)
        self._grupo_ranura = np.full(filas, -1, np.int64)
        self._sembradas = np.zeros(filas, np.int64)
        # id externo del pedido de cada ranura y la lista de los ultimos
        # ``PEDIDOS_MAX`` pedidos por id (``resumen``)
        self._pedido_ranura: list[str | None] = [None] * filas
        self.pedidos: OrderedDict[str, dict] = OrderedDict()
        self.tabla_siembra = torch.zeros(2 * NT, dtype=torch.int32, device=dev)
        self.siembra = np.zeros(NT, np.int32)
        # lugares en uso (orden ``n``, por tramo de entrada; por defecto el tope) y
        # los del pedido de cada ranura
        self.tabla_n = torch.zeros(2 * NT, dtype=torch.int32, device=dev)
        self.n_uso = np.full(NT, n, np.int32)
        # lugares en uso de cada lista del pedido de cada ranura (compartida: la 0)
        self.n_req = torch.full((filas, NT), n, dtype=torch.int32, device=dev)
        self.largo = torch.zeros(filas, dtype=torch.int64, device=dev)
        self.tabla_beta = torch.zeros(2 * NT, P, dtype=torch.float32, device=dev)
        self.tabla_dec = torch.zeros_like(self.tabla_beta)
        self.tabla_forma = torch.zeros(2 * NT, dtype=torch.int32, device=dev)
        self.tabla_vida = torch.zeros(2 * NT, dtype=torch.float32, device=dev)
        self.beta = np.zeros((NT, P), np.float32)
        self.dec = np.zeros((NT, P), np.float32)
        self.forma = np.full(NT, DECAE, np.int32)
        self.vida = np.zeros(NT, np.float32)
        self.beta_req = torch.zeros(filas, P, dtype=torch.float32, device=dev)
        self.dec_req = torch.zeros_like(self.beta_req)
        self.forma_req = torch.zeros(filas, dtype=torch.int32, device=dev)
        self.vida_req = torch.zeros(filas, dtype=torch.float32, device=dev)
        # lo que eligio la cabeza en la ultima propuesta de cada pedido (valores sin
        # escala ni tope suave)
        self.cand_req = torch.full((filas, P, K), -1, dtype=torch.int32, device=dev)
        self.val_req = torch.zeros(filas, P, K, dtype=torch.float32, device=dev)
        # sin la propuesta del borrador (``anotar`` sin ``borradores``)
        self._sin_borrador = torch.full((filas, P), -1, dtype=torch.int64,
                                        device=dev)
        self.cuentas = torch.zeros((NG, NT, P, len(CLASES), len(CUENTAS)),
                                   dtype=torch.int64, device=dev)
        # posicion de cada fila de la cabeza (filas = pedidos x P, por pedido)
        self._j = torch.arange(max_num_reqs * P, dtype=torch.int64, device=dev) % P
        self._bloque_n = _np2(n)
        self._bloque_p = _np2(P)
        # kernels de Triton en la placa; en la CPU la referencia en torch (la prueba
        # de CPU los prende para correrlos en el interprete de Triton)
        self.kernels = dev.type == "cuda"
        # correcciones: marca por lugar de la lista, g por tramo (``corr``)
        self.corr3 = torch.zeros(filas, NT, n, dtype=torch.int8, device=dev)
        # capa correctora (``corrector.py``): apariciones por lugar desde que entro
        # y las marcas de correccion llevadas siempre (aunque g sea 0)
        self.veces3 = torch.zeros(filas, NT, n, dtype=torch.int32, device=dev)
        self.para_corrector = False
        self.tabla_corr = torch.zeros(2 * NT, dtype=torch.float32, device=dev)
        self.corr = np.zeros(NT, np.float32)
        self.corr_req = torch.zeros(filas, dtype=torch.float32, device=dev)
        self._corr_on = False
        # pares (``VLLM_Q4_VIVO_PARES_N``): tabla por ranura, beta por tramo
        self.NK = int(pares)
        self.S = opciones.PARES_S
        nk = max(self.NK, 1)
        self.pkey = torch.full((filas, nk), -1, dtype=torch.int32, device=dev)
        self.psuc = torch.full((filas, nk, self.S), -1, dtype=torch.int32,
                               device=dev)
        self.pult = torch.zeros(filas, nk, self.S, dtype=torch.int32, device=dev)
        self.prev_req = torch.full((filas,), -1, dtype=torch.int32, device=dev)
        self.tabla_bp = torch.zeros(2 * NT, dtype=torch.float32, device=dev)
        self.beta_pares = np.zeros(NT, np.float32)
        self.bp_req = torch.zeros(filas, dtype=torch.float32, device=dev)
        self._bp_on = False
        self.cuentas_pares = torch.zeros((NG, 2, NT, 2, len(CUENTAS_PARES)),
                                         dtype=torch.int64, device=dev)
        # cuentas por brazo de ``alternar`` (grupo vivo): [brazo, tramo, clase]
        self.cuentas_brazo = torch.zeros((2, NT, 2, len(CUENTAS)),
                                         dtype=torch.int64, device=dev)
        # medicion alternando el empujon por bloques (``alternar.py``)
        self.alt = alternar.Alternar(filas, P, dev)
        # masa de la lista en el borrador contra lo emitido (``calibracion.py``)
        self.cal = calibracion.Calibracion(filas, P, dev)
        self.subir()

    # --- ventana ---------------------------------------------------------------------
    def siembra_de(self, grupo: int, tramo_: int) -> int:
        """Palabras del prompt a sembrar para un pedido que entra (control: 0)."""
        if grupo != opciones.VIVO:
            return 0
        return int(min(self.siembra[min(max(tramo_, 0), NT - 1)], self.N))

    def n_de(self, tramo_: int, listas: int = 0) -> list[int]:
        """Lugares en uso de cada lista para un pedido que entra en ``tramo_`` (los
        dos grupos): compartida, el ``n`` del tramo de entrada; por tramo, el ``n``
        de cada tramo en su lista."""
        n = np.minimum(self.n_uso, self.N)
        if listas == 1:
            return [int(x) for x in n]
        return [int(n[min(max(tramo_, 0), NT - 1)])] * NT

    def listas_de(self, tramo_: int) -> int:
        """0 compartida, 1 por tramo, para un pedido que entra en ``tramo_``."""
        return int(self.listas[min(max(tramo_, 0), NT - 1)])

    def _lista_ranura(self, r: int) -> tuple[torch.Tensor, torch.Tensor]:
        """(palabras, llenas, caidas; [NT, ``LISTA_TRAMO``]) de la ranura ``r`` (en
        la placa). Compartida: palabras y llena de su lista, por tramo solo las
        caidas; por tramo: lo de cada lista y llena si alguna esta en su cupo."""
        por_b = (self.ids3[r] >= 0).sum(1)
        n_r = self.n_req[r].to(por_b.dtype)              # [NT]
        por_tramo = self.modo_req[r] == 1
        llenas_t = ((por_b == n_r) & por_tramo).to(por_b.dtype)
        n_r = n_r[0]
        palabras_t = torch.where(por_tramo, por_b, torch.zeros_like(por_b))
        llena = torch.where(por_tramo, llenas_t.sum() > 0,
                            por_b[0] == n_r).to(por_b.dtype)
        tramo_ = torch.stack([palabras_t, llenas_t, self.caidas[r]], dim=1)
        return torch.stack([por_b.sum(), llena, self.caidas[r].sum()]), tramo_

    def _cerrar_ranura(self, r: int) -> None:
        """Suma a ``lista`` lo del pedido que ocupaba la ranura (en la placa)."""
        g = int(self._grupo_ranura[r])
        if g < 0:
            return
        tot, por_t = self._lista_ranura(r)
        uno = torch.ones_like(tot[0])
        self.lista[g] += torch.stack([uno, tot[0], tot[1], tot[2],
                                      uno * int(self._sembradas[r])])
        self.lista_tramo[g] += por_t
        pedido = self._pedido_ranura[r]
        if pedido is not None and pedido in self.pedidos:
            # un tramo (segmento) del pedido: hasta el fin o hasta un desalojo; en
            # la placa, se lee en ``resumen``
            self.pedidos[pedido]["tramos"].append(
                (self._segmento(r, tot, por_t), int(self._sembradas[r])))
            alt = self.alt.cerrar(r)
            if alt is not None:
                self.pedidos[pedido].setdefault("alt", []).append(alt)
        self._grupo_ranura[r] = -1
        self._pedido_ranura[r] = None

    def _segmento(self, r: int, tot: torch.Tensor,
                  por_t: torch.Tensor) -> torch.Tensor:
        """[palabras, llena, caidas, (palabras, llenas, caidas) por tramo,
        especiales en las listas] de la ranura ``r`` (en la placa)."""
        esp = (self.ids3[r] >= opciones.ESPECIALES).sum().reshape(1)
        return torch.cat([tot, por_t.reshape(-1), esp.to(tot.dtype)])

    def cerrar(self, r: int, pedido: str) -> None:
        """El pedido ``pedido`` dejo la ranura ``r`` (termino o se desalojo): se
        cierra su lista si la ranura sigue siendo suya (si no, ya la cerro el
        pedido que entro despues)."""
        if self._pedido_ranura[r] == pedido:
            self._cerrar_ranura(r)

    def reiniciar(self, r: int, generados: Sequence[int] = (),
                  prompt: Sequence[int] = (), siembra: int = 0,
                  grupo: int = -1, n: int | Sequence[int] | None = None,
                  listas: int = 0, tramo_: int = opciones.RESPUESTA,
                  pedido: str | None = None) -> None:
        """Ranura ``r`` vacia; ``generados``: lo ya emitido si vuelve de un desalojo
        (quedan las ultimas n palabras distintas de cada lista, sin especiales,
        puntaje 1); ``siembra``: ademas las ultimas palabras distintas de ``prompt``
        (ver arriba). ``grupo``: el del pedido que entra (para ``lista``; -1 no lo
        cuenta). ``n``: lugares en uso (None: el tope N; un entero para todas las
        listas o uno por lista). ``listas``: 0 compartida, 1 por tramo; con listas
        por tramo lo emitido va a la lista del tramo en que salio y la siembra a la
        del tramo de entrada ``tramo_``. ``pedido``: id externo, para la lista por
        pedido de ``resumen`` (un pedido nuevo con el mismo id la empieza de nuevo;
        la vuelta de un desalojo le suma un tramo)."""
        self._cerrar_ranura(r)
        ns = ([self.N] * NT if n is None else [int(n)] * NT if isinstance(n, int)
              else [int(x) for x in n])
        ns = [max(1, min(x, self.N)) for x in ns]
        self.ids3[r] = -1
        self.ult3[r] = VACIO
        self.punt3[r] = 0.0
        self.cand_req[r] = -1
        self.corr3[r] = 0
        self.veces3[r] = 0
        if self.NK:
            self.pkey[r] = -1
            self.psuc[r] = -1
            self.pult[r] = 0
            ult = (list(generados)[-1:] or list(prompt)[-1:] or [-1])[0]
            self.prev_req[r] = int(ult)
        self.caidas[r] = 0
        self.n_req[r] = torch.tensor(ns, dtype=torch.int32)
        self.modo_req[r] = int(listas)
        b = min(max(int(tramo_), 0), NT - 1) if listas == 1 else 0
        gen = list(generados)
        self.largo[r] = len(gen)
        # lo ya emitido (vuelta de un desalojo), sin especiales: con listas por
        # tramo cada palabra a la lista del tramo en que salio (las transiciones de
        # ``tramo`` desde el estado del prompt)
        por_b: list[dict[int, int]] = [{} for _ in range(NT)]
        tr_gen = [b] * len(gen)
        if listas == 1 and gen:
            tt = tramo.inicial(prompt)
            for i, x in enumerate(gen):
                tr_gen[i] = tt
                tt = tramo.DESTINO.get(int(x), tt)
        for i in range(len(gen) - 1, -1, -1):
            x, bb = int(gen[i]), tr_gen[i]
            if x >= opciones.ESPECIALES or x < 0 or len(por_b[bb]) == ns[bb]:
                continue
            por_b[bb].setdefault(x, i)
        ultima = por_b[b]
        n_r = ns[b]
        sembradas = 0
        if siembra > 0:
            n_p = len(prompt)
            for i in range(n_p - 1, -1, -1):
                if sembradas == siembra or len(ultima) == n_r:
                    break
                t = int(prompt[i])
                if t >= opciones.ESPECIALES or t < 0 or t in ultima:
                    continue
                ultima[t] = i - n_p
                sembradas += 1
        self._grupo_ranura[r] = grupo
        self._sembradas[r] = sembradas
        self._pedido_ranura[r] = pedido
        if pedido is not None and grupo >= 0:
            reg = self.pedidos.pop(pedido, None)
            if reg is None or not gen:
                reg = {"grupo": grupo, "tramos": []}
            self.pedidos[pedido] = reg
            while len(self.pedidos) > PEDIDOS_MAX:
                self.pedidos.popitem(last=False)
        self.alt.reiniciar(r, pedido)
        dev = self.ids.device
        for bb, ult_b in enumerate(por_b):
            if not ult_b:
                continue
            orden = sorted(ult_b.items(), key=lambda x: x[1])
            k = len(orden)
            self.ids3[r, bb, :k] = torch.tensor([x[0] for x in orden],
                                                dtype=torch.int32, device=dev)
            self.ult3[r, bb, :k] = torch.tensor([x[1] for x in orden],
                                                dtype=torch.int32, device=dev)
            self.punt3[r, bb, :k] = 1.0
            self.veces3[r, bb, :k] = 1

    def anotar(self, idx_mapping: torch.Tensor, muestreados: torch.Tensor,
               num_muestreados: torch.Tensor, grupo_req: torch.Tensor,
               tramo_req: torch.Tensor,
               borradores: torch.Tensor | None = None) -> None:
        """Despues de verificar (los dos rangos, sin sincronizar): cuenta lo que
        eligio la cabeza en la propuesta anterior y lo que propuso el borrador
        (``borradores`` [ranuras, >= P], la propuesta verificada de cada ranura;
        None: sin ``borrador_empujado``) contra lo emitido y pasa lo emitido a la
        ventana (sin los tokens especiales; con listas por tramo, cada palabra a la
        lista de su tramo). ``tramo_req`` es el de ANTES de este paso. Las filas
        sin pedido (-1) no tocan nada."""
        n = idx_mapping.shape[0]
        if n == 0:
            return
        if borradores is None:
            borradores = self._sin_borrador
        if not self.kernels:
            self._anotar_ref(idx_mapping, muestreados, num_muestreados, grupo_req,
                             tramo_req, borradores)
            return
        from vllm.idiotsavant.vivo.memoria_kernels import anotar_kernel

        smp = muestreados[:n]
        if smp.stride(1) != 1:
            smp = smp.contiguous()
        anotar_kernel[(n,)](
            idx_mapping, smp, smp.stride(0), num_muestreados, grupo_req, tramo_req,
            borradores, borradores.stride(0), self.cand_req, self.val_req,
            self.beta_req, self.dec_req, self.forma_req, self.vida_req, self.ids3,
            self.ult3, self.punt3, self.largo, self.cuentas, self.caidas, self.n_req,
            self.modo_req, self.cruce_req, self.corr3, self.corr_req,
            self.alt.brazo_req, self.cuentas_brazo, self.bp_req, self.prev_req,
            self.pkey, self.psuc, self.pult, self.cuentas_pares, self.veces3,
            min(smp.shape[1], self.P), self.P, self.N, max(self.NK, 1), NG, NT=NT,
            NC=len(CUENTAS), NCP=len(CUENTAS_PARES), ESPECIALES=opciones.ESPECIALES,
            ABRE_PENSAR=opciones.ABRE_PENSAR, CIERRA_PENSAR=opciones.CIERRA_PENSAR,
            ABRE_HERR=opciones.ABRE_HERRAMIENTA,
            CIERRA_HERR=opciones.CIERRA_HERRAMIENTA, TOPE=TOPE, K=K,
            BLOCK_N=self._bloque_n, BLOCK_P=self._bloque_p, CORR=self._marcas,
            ALT=self.alt.activa, PARES=self.NK > 0, S=self.S,
            VECES=self.para_corrector, num_warps=4)

    @property
    def _marcas(self) -> bool:
        """Se llevan las marcas de correccion: con ``corr`` > 0 en algun tramo o con
        la capa correctora (que las usa como senal)."""
        return self._corr_on or self.para_corrector

    def _anotar_ref(self, idx_mapping, muestreados, num_muestreados, grupo_req,
                    tramo_req, borradores) -> None:
        """``anotar_kernel`` en torch (CPU), fila por fila."""
        n = idx_mapping.shape[0]
        idx = idx_mapping[:n].tolist()
        smp = muestreados[:n].tolist()
        nss = num_muestreados[:n].tolist()
        c = len(smp[0]) if smp else 0
        corr_on, alt_on, pares_on = self._marcas, self.alt.activa, self.NK > 0
        veces_on = self.para_corrector
        for i, r in enumerate(idx):
            if r < 0:
                continue
            ns = int(nss[i])
            largo = int(self.largo[r])
            forma, vida = self.forma_req[r], self.vida_req[r]
            gc = self.corr_req[r]
            g = min(max(int(grupo_req[r]), 0), NG - 1)
            t = min(max(int(tramo_req[r]), 0), NT - 1)
            brazo = int(self.alt.brazo_req[r]) if alt_on else 1
            modo = int(self.modo_req[r])
            cruce = float(self.cruce_req[r])
            hay = int(self.cand_req[r, 0, 0]) >= 0
            prev0 = int(self.prev_req[r])
            factor = ([1.0 if bb == t else cruce for bb in range(NT)] if modo == 1
                      else [1.0] + [0.0] * (NT - 1))
            d3 = (largo - 1 - self.ult3[r].to(torch.int64)).float()
            for j in range(min(c, self.P)):
                e = int(smp[i][j])
                if not (j < ns and int(self.cand_req[r, j, 0]) >= 0):
                    continue
                dft = int(borradores[r, j])
                # en float32, como el kernel
                en_ven = False
                marca = 0
                marca_d = 0
                w_e = torch.zeros((), dtype=torch.float32)
                w_d = torch.zeros((), dtype=torch.float32)
                for bb in range(NT):
                    if factor[bb] <= 0:
                        continue
                    f = torch.tensor(factor[bb], dtype=torch.float32)
                    w = peso(self.beta_req[r, j], self.dec_req[r, j], forma, vida,
                             self.punt3[r, bb], d3[bb])
                    w = w * (1.0 + gc * self.corr3[r, bb].float())
                    hit = self.ids3[r, bb] == e
                    en_ven = en_ven or bool(hit.any())
                    if hit.any():
                        marca = max(marca, int(self.corr3[r, bb][hit].max()))
                    hd_ = (self.ids3[r, bb] == dft) & (w * f > 0)
                    if hd_.any():
                        marca_d = max(marca_d, int(self.corr3[r, bb][hd_].max()))
                    w_e = torch.maximum(w_e, torch.where(hit, w, 0.0).max() * f)
                    hd = self.ids3[r, bb] == dft
                    w_d = torch.maximum(w_d, torch.where(hd, w, 0.0).max() * f)
                eq = self.cand_req[r, j] == e
                v_e = torch.where(eq, self.val_req[r, j], 0.0).sum()
                v16 = self.val_req[r, j, K - 1]
                en16 = bool(eq.any())
                con_beta = en16 and bool(w_e > 0)
                por_beta = con_beta and bool(v_e - w_e < v16)
                clase = int(j >= ns - 1)
                emp = dft >= 0 and w_d > 0 and (dft == e) == (clase == 0)
                prop = dft >= 0 and (dft == e) == (clase == 0)
                eqd = self.cand_req[r, j] == dft
                v_d = torch.where(eqd, self.val_req[r, j], 0.0).sum()
                prop_pb = (prop and bool(eqd.any()) and bool(w_d > 0)
                           and bool(v_d - w_d < v16))
                fila_c = torch.tensor(
                    [1, int(en_ven), int(en16), int(con_beta), int(por_beta),
                     int(emp), int(en_ven and marca > 0), int(prop), int(prop_pb),
                     int(en_ven and not en16),
                     int(prop and bool(w_d > 0) and marca_d > 0)])
                self.cuentas[g, t, j, clase] += fila_c
                if alt_on and g == 0:
                    self.cuentas_brazo[brazo, t, clase] += fila_c
                if pares_on and j == 0:
                    suc = self.sucesores(torch.tensor([r]))[0].tolist()
                    bp = float(self.bp_req[r])
                    es_suc = e in suc and e >= 0
                    con_p = en16 and es_suc and bp > 0
                    por_p = con_p and bool(v_e - bp < v16)
                    borr_p = (dft >= 0 and dft in suc and bp > 0
                              and (dft == e) == (clase == 0))
                    borr_pp = (borr_p and bool(eqd.any())
                               and bool(v_d - bp < v16))
                    self.cuentas_pares[g, brazo, t, clase] += torch.tensor(
                        [1, int(es_suc), int(con_p), int(por_p), int(borr_p),
                         int(prop), int(borr_pp), int(es_suc and not en16)])
            self.cand_req[r, :, 0] = -1
            tt = t
            b = t if modo == 1 else 0
            wid, wult, wpunt = (self.ids3[r, b].clone(), self.ult3[r, b].clone(),
                                self.punt3[r, b].clone())
            wcor = self.corr3[r, b].clone()
            wvec = self.veces3[r, b].clone()
            caidas = 0
            en_uso = torch.arange(self.N, device=wid.device) < int(self.n_req[r, b])
            prev = prev0
            for j in range(ns):
                tok, gi = int(smp[i][j]), largo + j
                nt_ = tramo.DESTINO.get(tok, tt)
                if nt_ != tt:
                    self.caidas[r, tt] += caidas
                    caidas = 0
                    nb = nt_ if modo == 1 else 0
                    if nb != b:
                        self.ids3[r, b], self.ult3[r, b], self.punt3[r, b] = (
                            wid, wult, wpunt)
                        if corr_on:
                            self.corr3[r, b] = wcor
                        if veces_on:
                            self.veces3[r, b] = wvec
                        b = nb
                        wid, wult, wpunt = (self.ids3[r, b].clone(),
                                            self.ult3[r, b].clone(),
                                            self.punt3[r, b].clone())
                        wcor = self.corr3[r, b].clone()
                        wvec = self.veces3[r, b].clone()
                        en_uso = (torch.arange(self.N, device=wid.device)
                                  < int(self.n_req[r, b]))
                    tt = nt_
                if pares_on:
                    if 0 <= prev < opciones.ESPECIALES and tok < opciones.ESPECIALES:
                        self._anotar_par_ref(r, prev, tok, gi)
                    prev = tok
                if tok >= opciones.ESPECIALES:
                    continue
                es_corr = hay and j == ns - 1 and j < self.P
                es_acept = hay and j < ns - 1
                hit = wid == tok
                if hit.any():
                    s = int(hit.nonzero()[0])
                    dd = torch.tensor(float(gi - int(wult[s])))
                    wpunt[s] = (wpunt[s] * torch.exp2(-dd / vida.clamp(min=1e-6))
                                if vida > 0 else 0.0) + 1.0
                    if es_corr:
                        wcor[s] = 1
                    elif es_acept:
                        wcor[s] = 0
                    wvec[s] += 1
                else:
                    dv = (gi - 1 - wult.to(torch.int64)).float()
                    dec_ = (wpunt * torch.exp2(-dv / vida.clamp(min=1e-6))
                            if vida > 0 else torch.ones_like(wpunt))
                    clave = torch.where(wid < 0, -1.0, dec_)
                    clave = torch.where(en_uso, clave, float("inf"))
                    reciente = torch.where(en_uso & (clave == clave.min()),
                                           wult.to(torch.int64), 2 ** 31 - 1)
                    s = int(torch.argmin(reciente))
                    if int(wid[s]) >= 0:
                        caidas += 1
                    wid[s] = tok
                    wpunt[s] = 1.0
                    wcor[s] = int(es_corr)
                    wvec[s] = 1
                wult[s] = gi
            self.ids3[r, b], self.ult3[r, b], self.punt3[r, b] = wid, wult, wpunt
            if corr_on:
                self.corr3[r, b] = wcor
            if veces_on:
                self.veces3[r, b] = wvec
            if pares_on:
                self.prev_req[r] = prev
            self.largo[r] = largo + ns
            self.caidas[r, tt] += caidas

    def _anotar_par_ref(self, r: int, prev: int, tok: int, gi: int) -> None:
        """``tok`` como sucesor de ``prev`` en la tabla de pares de la ranura ``r``
        (dispersion directa: otra clave en el lugar lo vacia; lleno, sale el menos
        reciente)."""
        h = ((prev * 2654435761) % 4294967296) & (self.NK - 1)
        if int(self.pkey[r, h]) != prev:
            self.pkey[r, h] = prev
            self.psuc[r, h] = -1
            self.pult[r, h] = 0
        suc, pu = self.psuc[r, h], self.pult[r, h]
        hs = (suc == tok).nonzero()
        if len(hs):
            s = int(hs[0])
        else:
            s = int(torch.argmin(torch.where(suc < 0, -1, pu)))
        suc[s] = tok
        pu[s] = gi

    def ventana(self, r: int, b: int = 0
                ) -> tuple[list[int], list[int], list[float]]:
        """(ids, ultima aparicion, puntaje) de la lista ``b`` (0: la compartida) de
        la ranura ``r``, de la menos reciente a la mas reciente (sincroniza)."""
        ids, ult = self.ids3[r, b].cpu().numpy(), self.ult3[r, b].cpu().numpy()
        punt = self.punt3[r, b].cpu().numpy()
        orden = np.argsort(np.where(ids >= 0, ult, np.iinfo(np.int32).max),
                           kind="stable")
        orden = orden[ids[orden] >= 0]
        return ids[orden].tolist(), ult[orden].tolist(), punt[orden].tolist()

    # --- empujon en la cabeza --------------------------------------------------------
    def pesos(self, req_state: torch.Tensor):
        """Por fila de la cabeza (``req_state`` [M], -1 relleno): (fila de pedido,
        posicion, ids de las tres listas [M, 3N] int64, w [M, 3N] float32; 0 en
        vacias, relleno y control). Una palabra puede repetirse entre listas: vale
        el maximo (``empujar``). Referencia en torch del kernel ``empujar``."""
        m = req_state.shape[0]
        real = req_state >= 0
        fila = torch.where(real, req_state.to(torch.int64), self.descarte)
        j = self._j[:m]
        ids = self.ids3[fila].to(torch.int64)                      # [M, NT, N]
        d = (self.largo[fila][:, None, None] - 1
             - self.ult3[fila].to(torch.int64)).float()
        w = peso(self.beta_req[fila, j][:, None, None],
                 self.dec_req[fila, j][:, None, None],
                 self.forma_req[fila][:, None, None],
                 self.vida_req[fila][:, None, None], self.punt3[fila], d)
        w = w * (1.0 + self.corr_req[fila][:, None, None]
                 * self.corr3[fila].float())
        w = w * self._factor_bloques(fila)[:, :, None]
        w = torch.where((ids >= 0) & real[:, None, None], w, 0.0)
        return fila, j, ids.reshape(m, -1), w.reshape(m, -1)

    def _factor_bloques(self, fila: torch.Tensor) -> torch.Tensor:
        """[n, NT] factor de beta de cada lista: compartida, 1 en la lista 0; por
        tramo, 1 en la del tramo de la propuesta y ``cruce`` en las otras."""
        b = torch.arange(NT, device=fila.device)[None, :]
        tm = self.tramo_m[fila].to(torch.int64)[:, None]
        cr = self.cruce_req[fila][:, None]
        por_tramo = torch.where(b == tm, 1.0, cr)
        compartida = (b == 0).float()
        return torch.where(self.modo_req[fila][:, None] == 1, por_tramo, compartida)

    def empujar(self, logits: torch.Tensor, req_state: torch.Tensor, ini: int,
                fin: int, id_a_col: torch.Tensor | None = None) -> None:
        """``logits`` [M, columnas de este rango] += w en las palabras de la ventana
        de esta parte del vocabulario (en el lugar; beta 0: no se toca la fila)."""
        m = logits.shape[0]
        if m == 0:
            return
        if not self.kernels:
            _, _, ids, w = self.pesos(req_state[:m])
            if id_a_col is not None:
                ok_id = (ids >= 0) & (ids < id_a_col.numel())
                loc = id_a_col[torch.where(ok_id, ids, 0)].to(torch.int64)
                ok = ok_id & (w > 0) & (loc >= 0)
            else:
                loc = ids - ini
                ok = (w > 0) & (loc >= 0) & (loc < fin - ini)
            loc = torch.where(ok, loc, 0)
            orig = logits.gather(1, loc)
            nuevo = (orig.float() + w).to(logits.dtype)
            logits.scatter_reduce_(1, loc, torch.where(ok, nuevo, orig), "amax",
                                   include_self=True)
            if self.NK and id_a_col is None:
                self._empujar_pares_ref(logits, req_state[:m], ini, fin)
            return
        from vllm.idiotsavant.vivo.memoria_kernels import empujar_kernel

        if logits.stride(1) != 1:
            raise RuntimeError("memoria: los logits de la cabeza van contiguos")
        usa_mapa = id_a_col is not None
        mapa_ptr = id_a_col if usa_mapa else req_state
        vocab_tot = int(id_a_col.numel()) if usa_mapa else 0
        empujar_kernel[(m,)](
            logits, logits.stride(0), req_state, self.beta_req, self.dec_req,
            self.forma_req, self.vida_req, self.ids3, self.ult3, self.punt3,
            self.largo, self.modo_req, self.cruce_req, self.tramo_m, self.corr3,
            self.corr_req, self.bp_req, self.prev_req, self.pkey, self.psuc,
            ini, fin, mapa_ptr, vocab_tot, self.P, self.N, max(self.NK, 1), NT=NT,
            TOPE=TOPE, BLOCK_N=self._bloque_n, PARES=self.NK > 0, S=self.S,
            USA_MAPA=usa_mapa, num_warps=4)

    def sucesores(self, fila: torch.Tensor) -> torch.Tensor:
        """[n, S] sucesores guardados del ultimo token emitido de cada ranura (-1
        sin clave o vacio)."""
        prev = self.prev_req[fila].to(torch.int64)
        h = ((prev.clamp(min=0) * 2654435761) % 4294967296) & (self.NK - 1)
        key = self.pkey[fila, h].to(torch.int64)
        suc = self.psuc[fila, h].to(torch.int64)
        vale = (prev >= 0) & (prev < opciones.ESPECIALES) & (key == prev)
        return torch.where(vale[:, None], suc, -1)

    def _empujar_pares_ref(self, logits: torch.Tensor, req_state: torch.Tensor,
                           ini: int, fin: int) -> None:
        """Referencia en torch del empujon de pares (posicion 0, despues de la
        lista, sumado)."""
        m = logits.shape[0]
        real = req_state >= 0
        fila = torch.where(real, req_state.to(torch.int64), self.descarte)
        bp = self.bp_req[fila]
        filas = real & (bp > 0) & (self._j[:m] == 0)
        suc = self.sucesores(fila)
        loc = suc - ini
        ok = filas[:, None] & (suc >= 0) & (loc >= 0) & (loc < fin - ini)
        loc = torch.where(ok, loc, 0)
        orig = logits.gather(1, loc)
        nuevo = (orig.float() + bp[:, None]).to(logits.dtype)
        f_, c_ = ok.nonzero(as_tuple=True)
        logits[f_, loc[f_, c_]] = nuevo[f_, c_]

    def registrar(self, req_state: torch.Tensor, cand: torch.Tensor,
                  valores: torch.Tensor) -> None:
        """Los 16 candidatos [M, K] y sus valores (sin escala) en la fila del
        pedido."""
        m = cand.shape[0]
        if m == 0:
            return
        if not self.kernels:
            rs = req_state[:m].to(torch.int64)
            real = rs >= 0
            fila, j = rs[real], self._j[:m][real]
            self.cand_req.index_put_((fila, j), cand[real].to(torch.int32))
            self.val_req.index_put_((fila, j), valores[real].float())
            return
        from vllm.idiotsavant.vivo.memoria_kernels import registrar_kernel

        registrar_kernel[(m,)](req_state, cand.contiguous(), valores.contiguous(),
                               self.cand_req, self.val_req, self.P, K=K,
                               num_warps=1)

    def pesos_candidatos(self, fila: torch.Tensor, cand: torch.Tensor
                         ) -> torch.Tensor:
        """w de cada candidato [n, P, K] (``mem_beta`` de la captura; fuera del
        grafo, solo con la captura): ``fila`` [n] ranuras, ``cand`` [n, P, K]."""
        n = fila.shape[0]
        ids = self.ids3[fila].reshape(n, -1).to(torch.int64)
        d = (self.largo[fila][:, None] - 1
             - self.ult3[fila].reshape(n, -1).to(torch.int64)).float()
        fac = self._factor_bloques(fila).repeat_interleave(self.N, dim=1)
        # correcciones: w * (1 + g) en las marcadas (g 0: sin cambio)
        fac = fac * (1.0 + self.corr_req[fila][:, None]
                     * self.corr3[fila].reshape(n, -1).float())
        punt = self.punt3[fila].reshape(n, -1)
        out = torch.zeros(n, self.P, K, dtype=torch.float32, device=fila.device)
        for j in range(self.P):
            w = peso(self.beta_req[fila, j][:, None], self.dec_req[fila, j][:, None],
                     self.forma_req[fila][:, None], self.vida_req[fila][:, None],
                     punt, d) * fac
            w = torch.where(ids >= 0, w, 0.0)
            igual = cand[:, j, :, None].to(torch.int64) == ids[:, None, :]
            out[:, j] = torch.where(igual, w[:, None, :], 0.0).amax(-1)
        return out

    # --- tablas ----------------------------------------------------------------------
    def armar(self, fila: torch.Tensor) -> None:
        torch.index_select(self.tabla_beta, 0, fila, out=self.beta_req)
        torch.index_select(self.tabla_dec, 0, fila, out=self.dec_req)
        torch.index_select(self.tabla_forma, 0, fila, out=self.forma_req)
        torch.index_select(self.tabla_vida, 0, fila, out=self.vida_req)
        torch.index_select(self.tabla_cruce, 0, fila, out=self.cruce_req)
        torch.remainder(fila, NT, out=self.tramo_m)
        # correcciones y pares: solo con algun valor > 0 (si no, quedan en 0)
        if self._corr_on:
            torch.index_select(self.tabla_corr, 0, fila, out=self.corr_req)
        if self._bp_on:
            torch.index_select(self.tabla_bp, 0, fila, out=self.bp_req)
        if self.alt.activa:
            self.alt.armar(self)

    def host(self) -> dict[str, np.ndarray]:
        return {"beta": self.beta, "decaimiento": self.dec, "forma": self.forma,
                "vida": self.vida, "siembra": self.siembra, "n": self.n_uso,
                "listas": self.listas, "cruce": self.cruce, "corr": self.corr,
                "beta_pares": self.beta_pares}

    def guardar(self) -> tuple:
        return tuple(v.copy() for v in (*self.host().values(), self.alt.host,
                                        self.cal.host))

    def restaurar(self, g: tuple) -> None:
        for v, copia in zip((*self.host().values(), self.alt.host, self.cal.host), g,
                            strict=True):
            v[...] = copia

    def neutro(self) -> None:
        self.beta[:] = 0.0
        self.dec[:] = 0.0
        self.forma[:] = DECAE
        self.vida[:] = 0.0
        self.siembra[:] = 0
        self.n_uso[:] = self.N
        self.listas[:] = 0
        self.cruce[:] = 0.0
        self.corr[:] = 0.0
        self.beta_pares[:] = 0.0
        self.alt.neutro()
        self.cal.neutro()

    def subir(self) -> None:
        self.tabla_beta[:NT].copy_(torch.from_numpy(self.beta))
        self.tabla_dec[:NT].copy_(torch.from_numpy(self.dec))
        self.tabla_forma[:NT].copy_(torch.from_numpy(self.forma))
        self.tabla_vida[:NT].copy_(torch.from_numpy(self.vida))
        # siembra: solo para la suma y el espejo (se usa en el host, en reiniciar)
        self.tabla_siembra[:NT].copy_(torch.from_numpy(self.siembra))
        self.tabla_n[:NT].copy_(torch.from_numpy(self.n_uso))
        self.tabla_listas[:NT].copy_(torch.from_numpy(self.listas))
        self.tabla_cruce[:NT].copy_(torch.from_numpy(self.cruce))
        self.tabla_corr[:NT].copy_(torch.from_numpy(self.corr))
        self.tabla_bp[:NT].copy_(torch.from_numpy(self.beta_pares))
        corr_on = bool(self.corr.any())
        if corr_on != self._corr_on:
            # al prender, las marcas de antes no valen (no se llevaban, salvo con
            # la capa correctora, que las lleva siempre); al apagar, g 0
            if not self.para_corrector:
                self.corr3.zero_()
            self.corr_req.zero_()
            self._corr_on = corr_on
        bp_on = bool(self.beta_pares.any())
        if bp_on != self._bp_on:
            self.bp_req.zero_()
            self._bp_on = bp_on
        if self.alt.subir(self._pedido_ranura):
            self.cuentas_brazo.zero_()
        self.cal.subir()

    def espejo_ok(self) -> bool:
        ok = True
        for tabla, host in zip(self.tablas(), self.host().values()):
            t = tabla.cpu()
            ok = ok and torch.equal(t[:NT], torch.from_numpy(host)) and torch.equal(
                t[NT:], torch.zeros_like(t[NT:]))
        return bool(ok)

    @staticmethod
    def _foto(beta, dec, forma, vida, siembra, n, listas, cruce, corr,
              beta_pares) -> dict:
        return {"beta_tramo": [[float(x) for x in f] for f in beta],
                "decaimiento_tramo": [[float(x) for x in f] for f in dec],
                "forma_tramo": [FORMAS[int(x)] for x in forma],
                "vida_tramo": [float(x) for x in vida],
                "siembra_tramo": [int(x) for x in siembra],
                "n_tramo": [int(x) for x in n],
                "listas_tramo": [LISTAS[int(x)] for x in listas],
                "cruce_tramo": [float(x) for x in cruce],
                "corr_tramo": [float(x) for x in corr],
                "beta_pares_tramo": [float(x) for x in beta_pares]}

    def foto(self) -> dict:
        return {**self._foto(self.beta, self.dec, self.forma, self.vida,
                             self.siembra, self.n_uso, self.listas, self.cruce,
                             self.corr, self.beta_pares),
                "pares_n": self.NK, **self.alt.foto(), **self.cal.foto()}

    def foto_neutra(self) -> dict:
        return {**self._foto(np.zeros_like(self.beta), np.zeros_like(self.dec),
                             np.full_like(self.forma, DECAE),
                             np.zeros_like(self.vida), np.zeros_like(self.siembra),
                             np.full_like(self.n_uso, self.N),
                             np.zeros_like(self.listas), np.zeros_like(self.cruce),
                             np.zeros_like(self.corr), np.zeros_like(self.beta_pares)),
                "pares_n": self.NK, **self.alt.foto_neutra(), "calibrar": 0}

    def tablas(self) -> tuple[torch.Tensor, ...]:
        return (self.tabla_beta, self.tabla_dec, self.tabla_forma, self.tabla_vida,
                self.tabla_siembra, self.tabla_n, self.tabla_listas,
                self.tabla_cruce, self.tabla_corr, self.tabla_bp)

    def resumen(self) -> dict:
        """Cuentas por grupo y tramo (sumadas las posiciones) y por posicion
        (sincroniza); los nombres son ``clase_cuenta``."""
        c = self.cuentas.cpu().numpy()
        out: dict = {"N": self.N,
                     "cuentas": [f"{a}_{b}" for a in CLASES for b in CUENTAS]}
        for gi, gn in enumerate(opciones.GRUPOS):
            for ti, tn in enumerate(opciones.TRAMOS):
                pp = c[gi, ti].reshape(self.P, -1)
                tot = [int(x) for x in pp.sum(0)]
                out[f"{gn}/{tn}"] = {
                    "total": tot,
                    "por_posicion": [[int(x) for x in f] for f in pp],
                    # lo mismo por nombre (``clase_cuenta``), sin depender del orden
                    "por_nombre": dict(zip(out["cuentas"], tot, strict=True))}
        # lista: pedidos ya cerrados (sumados al reiniciar su ranura) y los que
        # todavia ocupan ranura
        cerrados = self.lista.cpu().numpy()
        cerrados_t = self.lista_tramo.cpu().numpy()
        out["lista"] = {"campos": list(LISTA), "campos_tramo": list(LISTA_TRAMO)}
        for gi, gn in enumerate(opciones.GRUPOS):
            sel = np.flatnonzero(self._grupo_ranura == gi)
            abiertos = np.zeros(len(LISTA), np.int64)
            abiertos_t = np.zeros((NT, len(LISTA_TRAMO)), np.int64)
            for r in sel:
                tot, por_t = self._lista_ranura(int(r))
                tot = tot.cpu().numpy()
                abiertos += [1, tot[0], tot[1], tot[2], self._sembradas[r]]
                abiertos_t += por_t.cpu().numpy()
            out["lista"][gn] = {
                "cerrados": [int(x) for x in cerrados[gi]],
                "abiertos": [int(x) for x in abiertos],
                "por_tramo": {tn: {"cerrados": [int(x) for x in cerrados_t[gi, ti]],
                                   "abiertos": [int(x) for x in abiertos_t[ti]]}
                              for ti, tn in enumerate(opciones.TRAMOS)}}
        out["lista"]["pedidos"] = self._lista_pedidos()
        ranura = {p: r for r, p in enumerate(self._pedido_ranura) if p is not None}
        out["alternar"] = self.alt.resumen(self.pedidos, ranura)
        # las cuentas de arriba por brazo (grupo vivo; solo con alternar activa)
        cb = self.cuentas_brazo.cpu().numpy()
        out["alternar"]["cuentas_memoria"] = {
            tn: {bn: [[int(x) for x in cb[bi, ti, ci]] for ci in range(len(CLASES))]
                 for bi, bn in enumerate(alternar.BRAZOS)}
            for ti, tn in enumerate(opciones.TRAMOS)}
        out["calibracion"] = self.cal.resumen()
        # pares (posicion 0): por grupo y tramo, por brazo ("con" sin alternar) y
        # clase
        cp = self.cuentas_pares.cpu().numpy()
        out["pares"] = {"N": self.NK, "S": self.S,
                        "cuentas": list(CUENTAS_PARES), "clases": list(CLASES)}
        for gi, gn in enumerate(opciones.GRUPOS):
            for ti, tn in enumerate(opciones.TRAMOS):
                out["pares"][f"{gn}/{tn}"] = {
                    bn: [[int(x) for x in cp[gi, bi, ti, ci]]
                         for ci in range(len(CLASES))]
                    for bi, bn in enumerate(alternar.BRAZOS)}
                # por nombre (``clase_cuenta``), sumados los brazos
                out["pares"][f"{gn}/{tn}"]["por_nombre"] = {
                    f"{cn}_{n}": int(cp[gi, :, ti, ci, k].sum())
                    for ci, cn in enumerate(CLASES)
                    for k, n in enumerate(CUENTAS_PARES)}
        return out

    def _lista_pedidos(self) -> dict:
        """La lista de cada uno de los ultimos pedidos, por id externo (sincroniza):
        palabras y llenas al cerrar (las del ultimo tramo del pedido: hasta el fin
        o, si sigue en curso, ahora), caidas y sembradas sumadas sobre sus tramos
        (``segmentos``: 1 + vueltas de desalojo); ``abierto``: todavia ocupa
        ranura."""
        ranura = {p: r for r, p in enumerate(self._pedido_ranura) if p is not None}
        # Batchear en una sola transferencia GPU->CPU todos los segmentos cerrados
        # que todavia estan en GPU (los segmentos cerrados son inmutables).
        pend_refs = []
        pend_t = []
        for reg in self.pedidos.values():
            tr = reg["tramos"]
            for i, (x, s) in enumerate(tr):
                if isinstance(x, torch.Tensor):
                    pend_refs.append((tr, i, s))
                    pend_t.append(x)
        if pend_t:
            vals = torch.stack(pend_t).cpu().tolist()
            for (tr, i, s), v in zip(pend_refs, vals):
                tr[i] = (v, s)
        out = {}
        for pedido, reg in self.pedidos.items():
            segs = list(reg["tramos"])
            if pedido in ranura:
                r = ranura[pedido]
                tot, por_t = self._lista_ranura(r)
                segs.append((self._segmento(r, tot, por_t).cpu().tolist(),
                             int(self._sembradas[r])))
            if not segs:
                continue
            ult = segs[-1][0]
            caidas = [sum(x[0][2 + 3 * k] for x in segs) for k in range(NT + 1)]
            out[pedido] = {
                "grupo": opciones.GRUPOS[reg["grupo"]],
                "abierto": pedido in ranura, "segmentos": len(segs),
                "palabras": ult[0], "llenas": ult[1], "caidas": caidas[0],
                "sembradas": sum(s for _, s in segs),
                "especiales": max(x[0][-1] for x in segs),
                "por_tramo": {tn: {"palabras": ult[3 + 3 * ti],
                                   "llenas": ult[4 + 3 * ti],
                                   "caidas": caidas[ti + 1]}
                              for ti, tn in enumerate(opciones.TRAMOS)}}
        return out


# --- la cabeza del borrador ----------------------------------------------------------


def instalada() -> bool:
    return _instalada


def instalar(spec) -> None:
    """Desde ``control.preparar_borrador`` (antes de grabar grafos): la cabeza del
    borrador pasa por ``top_k``."""
    global _instalada
    from vllm.idiotsavant import vocab_borrador

    def empuje(proc, lm_head, h, k):
        return top_k(spec, proc, lm_head, h, k)

    vocab_borrador.EMPUJE = empuje
    _instalada = True
    log.info("[Q4 VIVO] memoria corta: N=%d palabras distintas, empujon en la cabeza "
             "del borrador antes de los %d candidatos (formas %s); se suma sobre el "
             "logit bf16 (paso efectivo de beta 0,0625 con logits entre 8 y 16, 0,125 "
             "entre 16 y 32)", opciones.memoria(), K, "/".join(FORMAS))


def _memoria() -> Memoria:
    from vllm.idiotsavant.vivo import control

    v = control.actual()
    if v is None or v.mem is None:
        raise RuntimeError("VLLM_Q4_VIVO_MEMORIA_N: la cabeza del borrador corre antes "
                           "de que exista la memoria corta")
    return v.mem


def parte_local(mem: Memoria, req_state: torch.Tensor, proc, lm_head,
                h: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Lo de este rango: logits de su parte con el empujon y su top-k (valores bf16,
    ids globales int64)."""
    from vllm.model_executor.layers.logits_processor import _topk

    pn159_w = getattr(lm_head, "pn159_w", None)
    if pn159_w is not None:
        if getattr(lm_head, "capa_q4", None) is not None:
            logits = proc._apply_head(lm_head, h, None)
        else:
            from vllm.idiotsavant import vocab_borrador
            logits = vocab_borrador._logits(lm_head, h)
        pn159_ids = lm_head.pn159_ids
        mem.empujar(logits, req_state, 0, pn159_ids.numel(),
                    id_a_col=lm_head.pn159_id_a_sub)
        valores, idx = _topk(logits, k)
        return valores, pn159_ids[idx.to(torch.int64)]

    sub_ids = getattr(lm_head, "q4i8_sub_ids", None)
    if sub_ids is not None:
        if getattr(lm_head, "capa_q4", None) is not None:
            logits = proc._apply_head(lm_head, h, None)
        else:
            forma = h.shape
            logits = torch.ops.idiotsavant.q4_lm_head_i8(
                h.reshape(-1, forma[-1]), lm_head.q4i8_sub_q, lm_head.q4i8_sub_s,
                lm_head.q4i8_signos, lm_head.q4i8_gscale).reshape(*forma[:-1], -1)
        mem.empujar(logits, req_state, 0, sub_ids.numel(), id_a_col=lm_head.q4i8_id_a_sub)
        valores, idx = _topk(logits, k)
        return valores, sub_ids[idx.to(torch.int64)]

    logits = proc._apply_head(lm_head, h, None)
    si = lm_head.shard_indices
    if si.num_org_vocab_padding > 0:
        logits[..., -si.num_org_vocab_padding:] = -float("inf")
    mem.empujar(logits, req_state, si.org_vocab_start_index, si.org_vocab_end_index)
    valores, idx = _topk(logits, k)
    return valores, idx.to(torch.int64) + si.org_vocab_start_index


def fusionar(mem: Memoria, req_state: torch.Tensor, valores: torch.Tensor,
             ids: torch.Tensor, proc, k: int):
    """``valores``/``ids``: lo de todos los rangos juntado en la ultima dimension (o
    lo de este rango si hay uno). Top-k final como ``get_top_k_tokens``, registro,
    escala y tope suave."""
    from vllm.model_executor.layers.logits_processor import _topk

    if valores.shape[-1] > k:
        valores, sel = _topk(valores, k)
        ids = ids.gather(-1, sel)
    mem.registrar(req_state, ids, valores)
    valores = valores.float()
    if proc.scale != 1.0:
        valores = valores * proc.scale
    if proc.soft_cap is not None:
        valores = torch.tanh(valores / proc.soft_cap) * proc.soft_cap
    return ids, valores


def top_k(spec, proc, lm_head, h: torch.Tensor, k: int):
    """Mismo contrato que ``proc.get_top_k_tokens(lm_head, h, k)`` (ids globales
    int64 y valores fp32), con el empujon de la memoria."""
    global _primera
    if k != K:
        raise RuntimeError(f"VLLM_Q4_VIVO_MEMORIA_N: {k} candidatos (van {K})")
    mem = _memoria()
    if _primera:
        _primera = False
        si = lm_head.shard_indices
        log.info("[Q4 VIVO] memoria corta: cabeza del borrador %s (%s), vocabulario "
                 "%d-%d de este rango, tp %d", type(lm_head).__name__,
                 type(lm_head.quant_method).__name__, si.org_vocab_start_index,
                 si.org_vocab_end_index, lm_head.tp_size)
    rs = spec.sample_idx_mapping
    valores, ids = parte_local(mem, rs, proc, lm_head, h, k)
    if lm_head.tp_size > 1:
        from vllm.distributed import tensor_model_parallel_all_gather as juntar

        valores, ids = juntar(valores, dim=-1), juntar(ids, dim=-1)
    return fusionar(mem, rs, valores, ids, proc, k)
