"""Corrector de candidatos del borrador (DFlash2-plus, etapa 2): entrenamiento y
evaluacion en pedidos no vistos, sobre el conjunto de ``corrector_datos.py``.

Modelo
------
Para cada uno de los 16 candidatos de una posicion, una correccion a su puntaje:

    logit_k = (s_sin_k + beta[tramo] * en_lista_k) / (tau T) + g(x_k, tramo, j)

``beta`` es el empujon de hoy (por opcion, 1/1/2 por defecto; ``--inicios`` elige
la base de cada entrenado: ``cero``, ``beta`` o ``beta_T``, este ultimo con el
empujon multiplicado por la T de la fila, parejo en log q) y queda FIJO; ``g`` es
lo aprendido, con los pesos finales en cero al
empezar: sin entrenar, el corrector da exactamente el empujon fijo (fila
``inicial``, tiene que coincidir con ``beta``). Dos formas de ``g``:

* ``lineal``: ``g = sum_f W[c, f] x_f``, ``c = tramo * P + j`` (21 contextos con P =
  7). Es la generalizacion directa de beta: ``W[c, en_lista]`` es un beta por tramo
  y posicion.
* ``mlp``: una capa oculta chica (``--oculta``, 16) sobre [x, tramo en uno-caliente,
  j en uno-caliente], ReLU, y un vector de salida (en cero al empezar). Con
  ``--ocultas 16,64,256,64-64`` se entrenan varios tamanos (``64-64``: dos capas
  ocultas); los distintos de 16 llevan el sufijo ``_oN`` (``_o64x64``) y se comparan
  contra la de 16 del mismo modelo, perdida, base y senales.

Lo aprendido va DESPUES de dividir por tau T (en unidades de log q), el empujon
antes (como el servido): con lo aprendido antes de T su efecto cambiaba con T y,
entrenado a T = 1 (pedidos de la noche) y evaluado a T 0,3-0,7 (Pagoda), daba
vuelta el orden del borrador (corrida e1 del 16-12). Softmax sobre los 16 = la q
del borrador. Aparte, «ninguno de los 16»: ``P(ninguno) =
sigmoid(b0[c] + u . r)`` con ``r`` senales de la fila; ``b0`` arranca en la tasa de
ninguno del entrenamiento por contexto y ``u`` en 0. Perdida: entropia cruzada
contra la etiqueta (el token que emitio el Qwen4): ``-log(1 - P(ninguno)) - log
q(y)`` si y esta entre los 16, ``-log P(ninguno)`` si no. El token emitido en un
lugar con prefijo verdadero es una muestra de p (el rechazo no cambia la
distribucion): bajar esta perdida acerca q a p, que es lo que sube la aceptacion.
«Ninguno» no cambia el orden de los 16 (solo se usa para no forzar masa sobre
ellos y, mas adelante, para decidir cuantas posiciones proponer).

``--perdidas`` (se entrena cada una): ``ce`` la de arriba; ``acept`` menos la
aceptacion esperada por posicion, sum_k min(p_k, q_k), con p la registrada del
Qwen4 sobre los 16 (``obj_cand_lp``) y q SIN filtros (derivable; se evalua con
filtros); ``mezcla`` = ``acept + lambda * ce`` (``--lambda-ce``); ``kl``:
KL(p || q) de 17 clases contra la p completa registrada (los 16 y la masa fuera
como «ninguno»; q17 = ((1 - P(ninguno)) q_16, P(ninguno))); ``valor``: regresion
por candidato de log p con log q17 (error cuadratico, los dos recortados en -12).
``kl`` y ``valor`` usan solo las filas con los 16 registrados. La entropia
cruzada castiga fuerte el error confiado y aplana q; la aceptacion no.
``pasos``: maximizar los tokens por paso de la ecuacion 1 + sum_k prod_{j<=k} a_j:
la aceptacion de ``acept`` pesada por w_j(tramo) = 1 + sum_{k>j} prod a_i
(``valor_posiciones``, con las a_j reales del entrenamiento); las posiciones ya
verificadas son las alcanzadas, asi que la probabilidad de llegar va en los datos.
``--por-posicion-perdidas`` agrega la variante ``_p0``: una capa solo para j = 0
y otra para el resto. Filas ``TERMINOS`` por dominio, tramo y posicion: a_j real,
c_j, m_j = a_j / c_j, z_j, w_j, rechazos por puesto del correcto y «proponer el
primero». Por grupo de posiciones (0, 1-2, 3-6), la diferencia de la aceptacion
por propuesta contra cada referencia.
``cuantilN`` (p. ej. ``cuantil0.5``): perdida pinball de nivel N entre p_i y q_i por
candidato. ``--llenar MODELO``: dos capas por separado, ``pi`` (p_i > 0, entropia
cruzada binaria) y ``v`` (log p_i donde p_i > 0), y q por la regla de llenar
(``llenar``: ordenar por pi y dar v hasta completar 1) y su forma suave; filas
COTA (con la p real, la regla tiene que dar c), PI y V. Filas ``P QWEN``: que tan
casi determinista es la p del Qwen4 por dominio, tramo y posicion. Nota: ``acept``
ya maximiza la aceptacion esperada sum min(p, q) sobre los datos, que es el
mismo objetivo; ``llenar`` y ``cuantil`` son otras formas de llegar a esa q.
``--rechazos solo,3,10`` agrega entrenados (``--rechazos-modelos``, perdida
``--rechazos-perdida``) solo con los rechazos recuperables o con ese peso en
ellos; filas ``GANADOS`` cuentan, contra ``sin`` y contra su base, cuantos
rechazos recuperables pasan a tener el correcto primero y cuantas aceptadas lo
dejan de tener. Filas ``VALOR``: correlacion y error entre q17 y la p registrada
por candidato; ``P REGISTRADA``: fraccion de posiciones con los 16 registrados.

Senales por candidato (``SENALES``, en este orden; normalizacion fija, sin
estadisticas de los datos):

==========  ===============================================================
lq_sin      max(log softmax_16(s_sin / (tau T)), -30) / 10
puesto      puesto por s_sin entre los 16 (0 el mayor) / 15
en_lista    1 si esta en la lista del pedido
veces       log2(1 + veces) / 4, 0 afuera
lejania     log2(1 + d) / 11 (d: tokens desde su ultima aparicion al ancla), 0
            afuera
qwen        1 si la ultima vez la emitio el Qwen4 por su cuenta, 0 afuera
suc         1 si siguio al token anterior la ultima vez
lista_lq    en_lista * lq_sin
lista_masa  en_lista * masa (masa: probabilidad que el borrador SIN empujon da a
            la lista en ese paso, sum_k q_k en_lista_k sobre los 16)
lista_lmasa en_lista * max(log(masa), -10) / 10 (con masa < 10 % la lista acierta
            de 5 a 7 veces mas de lo que el borrador cree: medicion del 16-12)
==========  ===============================================================

Senales de la fila para «ninguno» (``SENALES_FILA``): q_max y entropia/log 16 de
softmax_16(s_sin/(tau T)), fraccion de los 16 en la lista, masa de esa q en la lista.

En el engine (especificacion; nada de esto esta hecho)
------------------------------------------------------
Por paso y por pedido con borrador (P = 7 posiciones, 16 candidatos):

1. Fuera del recorrido, despues de ``compute_candidates`` (los 16, elegidos con el
   empujon de entrada de hoy: el corrector se entreno sobre esos 16) y antes de
   ``_walk_q4_kernel``: buscar cada candidato [n, P, 16] en la lista de su ranura
   (N lugares: ``ids3``, ``ult3``; hacen falta dos campos nuevos por lugar, ``veces``
   y ``qwen``, mas ``sig``, el token que siguio a cada palabra): en_lista, veces,
   lejania, qwen. 7 x 16 x N comparaciones por pedido (57 mil con N = 512), un
   kernel como ``pesos_candidatos``. Tambien ``sig`` de cada candidato [n, P, 16] y
   el del ancla.
2. Dentro del recorrido (``_walk_q4_kernel``), en la posicion j, con el anterior
   elegido p: ``s = pen(pares[j, p, :])`` como hoy; ``lq_sin`` y ``puesto`` de s
   (16 valores: un max, un lse y un orden por fila); ``suc = cand[j, :] ==
   sig[j - 1, p]`` (``sig_ancla`` en j = 0); ``masa`` = sum de softmax(s) en la
   lista (una suma por fila); ``x`` [16, 10]; ``s' = s + beta[t] * en + tau T g(x)``:
   lineal, 10 multiplicaciones por candidato con ``W[c]``; mlp, [16, 20] x [20,
   16] + ReLU + [16] por posicion. ``s + delta`` sigue a los filtros, tau
   y el sorteo, y es lo que se guarda en ``realized_scores`` (la q del rechazo
   exacta). Se suma DESPUES de las penalizaciones (asi se entreno; el empujon de hoy
   va antes, en el logit). En el lineal todo menos ``suc`` (por pares) y el termino
   ``lq_sin`` (corrimiento por fila: no cambia la softmax salvo escala) se puede
   sumar a ``pares`` antes del recorrido, sin tocar el kernel, con el error de
   sumarlo antes de la repeticion multiplicativa (x 1/1,05 en las palabras
   penalizadas).
3. Pesos: lineal ``W`` [21, 10] = 210 floats; mlp ``l1`` [16, 20] + 16 + ``w2``
   [16] = 352 floats; «ninguno»: ``b0`` [21] + ``u`` [4]. Menos de 2 KB, en tablas de
   direccion fija como ``tabla_beta`` (cambiables en caliente con una orden).

Evaluacion (en pedidos no vistos; particion por PEDIDO via capturas)
--------------------------------------------------------------------
Variantes: ``sin`` (delta 0), ``beta`` (empujon fijo ``--beta``), ``beta_T`` (el
mismo multiplicado por la T de la fila), ``beta_tauT`` (por tau T: igual a beta en
log q en todas las filas; tambien como base de los entrenados), ``servido`` (s_sin + el
empujon servido ya penalizado: lo que sorteo el servidor, solo capturas con
memoria) y los entrenados ``MODELO_PERDIDA_BASE``. Con ``--apilada MODELO``,
el corrector apilado (``apilada1_acept_BASE`` y, con una vuelta mas,
``apilada2_acept_BASE``; ver ``apilada``). Las filas ``inicial - beta``,
``inicial - beta_T`` e ``inicial - beta_tauT`` (el corrector sin entrenar contra
su base) tienen que dar 0.
Particiones: por captura (Pagoda -> resto y al reves) y, salvo
``--sin-mitades``, mitad de los pedidos -> la otra mitad dentro de Pagoda y dentro
del resto (separa lo que es la capa del cambio de dominio). Por variante y tramo:

* ``nll16``: -log q(y) en las posiciones con y entre los 16 (sin filtros: la
  perdida del entrenamiento); ``nll17`` con «ninguno» (las bases usan la tasa de
  ninguno del entrenamiento por contexto);
* calibracion de la lista: masa media de q en candidatos de la lista contra la
  frecuencia real de y en la lista (y entre los 16), y error de calibracion por 10
  tramos de la masa;
* ``acept0``: aceptacion esperada del primer token, sum_k min(p_k, q_k), con p
  registrada (``obj_cand_lp``) y q con los filtros del servidor
  (``borrador.filtrar``);
* ``el_juez``: aceptados por paso esperados con la regla ``block`` sobre el texto
  emitido (como ``texto.evaluar``): P(L >= i) = min(1, min_k prod_{m<=k}
  q(x*_m)/p(x*_m)), en las filas de paso con el texto completo.

* ``acept_prop``: aceptacion esperada por propuesta, sum_k min(p_k, q_k) con q
  filtrada, en todas las posiciones verificadas.

Diferencias apareadas (nll16, acept0, acept_prop, el_juez) contra ``sin``,
``beta`` y ``beta_T`` con IC95 agrupado por pedido
(``reproducir.dif_pareada``). Curva (``--curva``): la nll16 en los pedidos no
vistos segun la fraccion de pedidos de entrenamiento y los pasos de optimizacion,
partiendo de cero y partiendo del empujon.

Salida: ``CONJUNTO_DIR/entrenos/NOMBRE/``: ``informe.json``, por particion y modelo
``PARTICION_MODELO.safetensors`` y ``.json`` (senales, orden, normalizacion,
contextos, beta, forma). Filas ``fila corrector ...``.
"""

from __future__ import annotations

import argparse
import itertools
import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from vivo import borrador as B  # noqa: E402
from vivo.leer import TRAMOS  # noqa: E402

K = 16
NINGUNO = K
NT = len(TRAMOS)
SENALES = ("lq_sin", "puesto", "en_lista", "veces", "lejania", "qwen", "suc",
           "lista_lq", "lista_masa", "lista_lmasa")
SENALES_FILA = ("q_max", "entropia", "frac_lista", "masa_lista")
NORMALIZACION = {
    "lq_sin": "max(log_softmax_16(s_sin / (tau * T)), -30) / 10",
    "puesto": "puesto por s_sin (0 = mayor; empates por indice) / 15",
    "en_lista": "1 si esta en la lista",
    "veces": "log2(1 + veces) / 4 * en_lista",
    "lejania": "log2(1 + d) / 11 * en_lista",
    "qwen": "qwen * en_lista",
    "suc": "1 si siguio al token anterior la ultima vez",
    "lista_lq": "en_lista * lq_sin",
    "lista_masa": "en_lista * masa; masa = sum_k softmax_16(s_sin / (tau * T))_k "
                  "* en_lista_k",
    "lista_lmasa": "en_lista * max(log(masa), -10) / 10",
    "q_max": "max_k softmax_16(s_sin / (tau * T))",
    "entropia": "entropia de esa q / log(16)",
    "frac_lista": "candidatos en la lista / 16",
    "masa_lista": "sum_k q_k * en_lista_k",
}
BETA = (1.0, 1.0, 2.0)
FORMATO = 1


def _fila(texto: str) -> None:
    print(f"fila corrector {texto}", flush=True)


def _log_softmax(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float64)
    mx = x.max(-1, keepdims=True)
    return x - mx - np.log(np.exp(x - mx).sum(-1, keepdims=True))


def senales(d: dict, sel: np.ndarray) -> dict[str, np.ndarray]:
    """Senales normalizadas de las filas ``sel``: ``X`` [m, 16, F], ``R`` [m, 4],
    ``en`` [m, 16], ``s`` [m, 16], ``esc`` [m] (tau T), ``ctx``, ``tramo``, ``j``."""
    s = d["s_sin"][sel].astype(np.float32)
    esc = (d["tau"][sel] * d["temp"][sel]).astype(np.float32)
    lq = _log_softmax(s / esc[:, None])
    lqn = (np.maximum(lq, -30.0) / 10.0).astype(np.float32)
    orden = np.argsort(-s, -1, kind="stable")
    puesto = np.empty_like(orden)
    np.put_along_axis(puesto, orden, np.arange(K)[None].repeat(len(s), 0), -1)
    en = d["en_lista"][sel].astype(np.float32)
    veces = np.log2(1.0 + d["veces"][sel].astype(np.float32)) / 4.0 * en
    lej = np.log2(1.0 + np.maximum(d["d"][sel], 0).astype(np.float32)) / 11.0 * en
    q = np.exp(lq)
    masa = (q * en).sum(-1, keepdims=True)
    with np.errstate(divide="ignore"):
        lmasa = np.maximum(np.log(masa), -10.0) / 10.0
    X = np.stack([lqn, puesto.astype(np.float32) / 15.0, en, veces, lej,
                  d["qwen"][sel].astype(np.float32) * en,
                  d["suc"][sel].astype(np.float32), en * lqn, en * masa,
                  en * lmasa], -1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -(np.where(q > 0, q * lq, 0.0)).sum(-1) / np.log(K)
    R = np.stack([q.max(-1), ent, en.mean(-1), (q * en).sum(-1)], -1)
    tr = d["tramo"][sel].astype(np.int64)
    j = d["j"][sel].astype(np.int64)
    P = int(d["_P"])
    if "cand_lp" in d:
        clp, cand = d["cand_lp"][sel], d["cand"][sel]
        p = p_registrada(clp, cand).astype(np.float32)
        # registrada = no NaN; -inf es p = 0 registrada (filtrada por el top-k,
        # top-p o min-p del Qwen4)
        pm = (_primera(cand) & ~np.isnan(clp)).astype(np.float32)
        pfull = (~np.isnan(clp)).all(-1)
    else:
        p = pm = np.zeros_like(s)
        pfull = np.zeros(len(s), bool)
    return {"X": X.astype(np.float32), "R": R.astype(np.float32), "en": en,
            "s": s, "esc": esc, "tramo": tr, "j": j, "ctx": tr * P + j,
            "puesto": puesto, "temp": d["temp"][sel].astype(np.float32), "p": p,
            "pm": pm, "pfull": pfull}


def _primera(cand: np.ndarray) -> np.ndarray:
    """Primera aparicion de cada id entre los 16."""
    primera = np.ones(cand.shape, bool)
    for k in range(1, K):
        primera[:, k] = ~(cand[:, :k] == cand[:, k:k + 1]).any(-1)
    return primera


def p_registrada(clp: np.ndarray, cand: np.ndarray) -> np.ndarray:
    """p del Qwen4 sobre los 16 (``obj_cand_lp``: log p procesada, -inf donde el
    filtro del Qwen4 lo saco, NaN sin registrar), en la primera aparicion de cada
    id (los repetidos, los filtrados y los sin registrar en 0)."""
    primera = _primera(cand)
    with np.errstate(invalid="ignore"):
        return np.where(primera & np.isfinite(clp), np.exp(clp), 0.0)


# --- modelo ----------------------------------------------------------------------


def _modulo():
    import torch
    from torch import nn

    class Corrector(nn.Module):
        def __init__(self, tipo: str, P: int, beta, oculta: int = 16,
                     por_t=False, extra: int = 0) -> None:
            super().__init__()
            # escala del empujon fijo: "" (beta), "T" (beta T) o "tauT" (beta tau T)
            por_t = {True: "T", False: ""}.get(por_t, por_t)
            if por_t not in ("", "T", "tauT"):
                raise ValueError(f"escala {por_t}?")
            capas = (oculta,) if isinstance(oculta, int) else tuple(oculta)
            self.tipo, self.P, self.por_t = tipo, P, por_t
            self.oculta = capas[0] if len(capas) == 1 else list(capas)
            self.extra = extra
            F, C = len(SENALES) + extra, NT * P
            self.register_buffer("beta", torch.tensor(beta, dtype=torch.float32))
            if tipo == "lineal":
                self.W = nn.Parameter(torch.zeros(C, F))
            elif tipo == "mlp":
                self.l1 = nn.Linear(F + NT + P, capas[0])
                self.l_mas = nn.ModuleList(nn.Linear(a_, b_) for a_, b_ in
                                           zip(capas[:-1], capas[1:]))
                self.w2 = nn.Parameter(torch.zeros(capas[-1]))
            else:
                raise ValueError(f"modelo {tipo}?")
            self.b0 = nn.Parameter(torch.zeros(C))
            self.u = nn.Parameter(torch.zeros(len(SENALES_FILA)))

        def aprendido(self, X, ctx, tramo, j):
            """g(x) en unidades de log q (despues de dividir por tau T)."""
            if self.tipo == "lineal":
                return (X * self.W[ctx][:, None, :]).sum(-1)
            oh = torch.cat([nn.functional.one_hot(tramo, NT),
                            nn.functional.one_hot(j, self.P)], -1).to(X.dtype)
            inp = torch.cat([X, oh[:, None, :].expand(-1, X.shape[1], -1)], -1)
            h = torch.relu(self.l1(inp))
            for capa in self.l_mas:
                h = torch.relu(capa(h))
            return h @ self.w2

        def forward(self, b):
            """(delta en unidades del puntaje: s + delta, dividido por tau T, da el
            logit; logits [m, 16]; g de «ninguno»). El empujon fijo va en unidades
            del puntaje (como el servido, antes de dividir por T); lo aprendido va
            DESPUES de dividir por tau T: sus senales (lq_sin, masa) ya estan en
            esa escala, y sumado antes su efecto cambiaria con T (con lo aprendido
            a T = 1, en pedidos a T = 0,3 el termino de lq_sin daba vuelta el orden
            del borrador). Con ``por_t`` "T" el empujon fijo va multiplicado por la T
            de la fila (en log q: beta / tau); con "tauT", por tau T (en log q:
            beta, parejo en todas las filas)."""
            esc = b["esc"][:, None]
            base = self.beta[b["tramo"]][:, None] * b["en"]
            if self.por_t == "T":
                base = base * b["temp"][:, None]
            elif self.por_t == "tauT":
                base = base * esc
            ap = self.aprendido(b["X"], b["ctx"], b["tramo"], b["j"])
            lg = (b["s"] + base) / esc + ap
            g = self.b0[b["ctx"]] + b["R"] @ self.u
            return base + ap * esc, lg, g

    return Corrector


PERDIDAS = ("ce", "acept", "mezcla", "kl", "valor", "pasos")
# grupos de posiciones para separar la ganancia
GRUPOS_POS = {"0": (0, 0), "1-2": (1, 2), "3-6": (3, 6)}
PISO_LOG = -12.0
# escala del empujon fijo por base: beta, beta T o beta tau T (parejo en log q)
ESCALA = {"cero": "", "beta": "", "beta_T": "T", "beta_tauT": "tauT"}


def perdida(lg, g, y, p=None, tipo: str = "ce", lam: float = 0.1, peso=None,
            pm=None, pfull=None):
    """``ce``: entropia cruzada contra el emitido (con «ninguno»). ``acept``: menos
    la aceptacion esperada del token, sum_k min(p_k, q_k) con p la registrada del
    Qwen4 sobre los 16 y q = softmax(lg) SIN filtros (derivable); solo filas con p
    registrada; la masa de p fuera de los 16 no se puede ganar y no entra.
    ``mezcla``: ``acept + lam * ce``. ``peso``: peso por fila (promedio pesado)."""
    import torch

    if peso is None:
        peso = torch.ones(len(y), dtype=lg.dtype, device=lg.device)

    def ce():
        dentro = y < NINGUNO
        ls = torch.log_softmax(lg, -1)
        ly = ls.gather(1, torch.clamp(y, max=K - 1)[:, None])[:, 0]
        nll = torch.where(dentro, -ly - torch.nn.functional.logsigmoid(-g),
                          -torch.nn.functional.logsigmoid(g))
        return (nll * peso).sum() / peso.sum().clamp(min=1e-6)

    if tipo == "ce":
        return ce()
    if tipo in ("kl", "valor"):
        # q de 17 clases: (1 - P(ninguno)) q_16 y P(ninguno); solo filas con la p
        # de los 16 registrada completa
        lq17 = torch.log_softmax(lg, -1) + torch.nn.functional.logsigmoid(-g)[:, None]
        wf = pfull.to(lg.dtype) * peso
        if tipo == "kl":
            fuera = (1.0 - p.sum(-1)).clamp(min=0.0)
            xe = -(p * lq17).sum(-1) - fuera * torch.nn.functional.logsigmoid(g)
            return (xe * wf).sum() / wf.sum().clamp(min=1e-6)
        obj = torch.log(p.clamp(min=1e-30)).clamp(min=PISO_LOG)
        err = (lq17.clamp(min=PISO_LOG) - obj) ** 2 * pm
        return (err.sum(-1) * wf).sum() / (pm.sum(-1) * wf).sum().clamp(min=1e-6)
    if tipo in ("pi", "v"):
        # por candidato sobre log q_16 (log_softmax del puntaje corregido): ``pi``
        # entropia cruzada binaria de p > 0 con logit log q_i + g (g, la salida de
        # fila, da el corrimiento); ``v`` error cuadratico de log p donde p > 0
        # (recortados en PISO_LOG); candidatos registrados (primera aparicion)
        z = torch.log_softmax(lg, -1)
        if tipo == "pi":
            z = z + g[:, None]
        m = pm * peso[:, None]
        if tipo == "pi":
            obj = (p > 0).to(lg.dtype)
            err = torch.nn.functional.binary_cross_entropy_with_logits(
                z, obj, reduction="none")
        else:
            m = m * (p > 0).to(lg.dtype)
            err = (z.clamp(min=PISO_LOG)
                   - torch.log(p.clamp(min=1e-30)).clamp(min=PISO_LOG)) ** 2
        return (err * m).sum() / m.sum().clamp(min=1e-6)
    q = torch.softmax(lg, -1)
    if tipo.startswith("cuantil"):
        # perdida pinball del nivel dado entre p_i y q_i por candidato registrado
        nivel = float(tipo[len("cuantil"):])
        dif = p - q
        err = torch.maximum(nivel * dif, (nivel - 1.0) * dif)
        m = pm * peso[:, None]
        return (err * m).sum() / m.sum().clamp(min=1e-6)
    w = (p.sum(-1) > 0).to(q.dtype) * peso
    a = (torch.minimum(p, q).sum(-1) * w).sum() / w.sum().clamp(min=1e-6)
    if tipo in ("acept", "pasos"):
        return -a
    if tipo == "mezcla":
        return -a + lam * ce()
    raise ValueError(f"perdida {tipo}?")


def _tensores(S: dict, y: np.ndarray, disp: str) -> dict:
    import torch

    t = {k: torch.from_numpy(np.ascontiguousarray(S[k])).to(disp)
         for k in ("X", "R", "en", "s", "esc", "ctx", "tramo", "j", "temp", "p", "pm",
                   "pfull")}
    t["y"] = torch.from_numpy(y.astype(np.int64)).to(disp)
    return t


def _tomar(t: dict, idx) -> dict:
    return {k: v[idx] for k, v in t.items()}


def tasa_ninguno(y: np.ndarray, ctx: np.ndarray, C: int) -> np.ndarray:
    """Tasa de «ninguno» por contexto (con 1 de cada lado), en log-odds."""
    n = np.bincount(ctx, minlength=C).astype(np.float64)
    k = np.bincount(ctx, (y == NINGUNO).astype(np.float64), minlength=C)
    p = (k + 1.0) / (n + 2.0)
    return np.log(p / (1 - p)).astype(np.float32)


def crear(tipo: str, P: int, beta, oculta: int, b0: np.ndarray, semilla: int,
          disp: str, por_t=False, extra: int = 0):
    import torch

    torch.manual_seed(semilla)
    m = _modulo()(tipo, P, beta, oculta, por_t, extra)
    with torch.no_grad():
        m.b0.copy_(torch.from_numpy(b0))
    return m.to(disp)


def entrenar(modelo, T: dict, pasos: int, lote: int, lr: float, semilla: int,
             puntos=(), al_punto=None, tipo: str = "ce",
             lam: float = 0.1) -> list[float]:
    """Adam con lotes al azar (con reposicion) de las filas de ``T``; en cada paso
    de ``puntos`` llama ``al_punto(paso)``. Devuelve la perdida por cada 100 pasos."""
    import torch

    g = torch.Generator(device="cpu").manual_seed(semilla)
    opt = torch.optim.Adam(modelo.parameters(), lr=lr)
    n = len(T["y"])
    hist, acum = [], 0.0
    puntos = set(int(p) for p in puntos)
    if 0 in puntos and al_punto:
        al_punto(0)
    for paso in range(1, pasos + 1):
        idx = torch.randint(0, n, (min(lote, n),), generator=g).to(T["y"].device)
        b = _tomar(T, idx)
        _, lg, gg = modelo(b)
        loss = perdida(lg, gg, b["y"], b["p"], tipo, lam, b.get("peso"), b["pm"],
                       b["pfull"])
        opt.zero_grad()
        loss.backward()
        opt.step()
        acum += float(loss.detach())
        if paso % 100 == 0:
            hist.append(acum / 100)
            acum = 0.0
        if paso in puntos and al_punto:
            al_punto(paso)
    return hist


def predecir(modelo, T: dict, trozo: int = 65536):
    """(delta [m, 16], P(ninguno) [m]) en numpy."""
    import torch

    dls, gs = [], []
    with torch.no_grad():
        for i in range(0, len(T["y"]), trozo):
            dl, _, g = modelo(_tomar(T, slice(i, i + trozo)))
            dls.append(dl.float().cpu().numpy())
            gs.append(torch.sigmoid(g).float().cpu().numpy())
    return np.concatenate(dls), np.concatenate(gs)


# --- evaluacion ------------------------------------------------------------------


def _nll16(sp, esc, y):
    dentro = y < NINGUNO
    ls = _log_softmax(sp / esc[:, None])
    out = np.full(len(y), np.nan)
    out[dentro] = -ls[np.flatnonzero(dentro), y[dentro]]
    return out


def _q_filtrada(sp, d, sel):
    """log q con los filtros del servidor sobre s' (antes de tau), como el
    recorrido: filtrar(s) / tau, softmax con T."""
    s = B.filtrar(sp, d["temp"][sel], d["top_k"][sel], d["top_p"][sel],
                  d["min_p"][sel])
    x = s / d["tau"][sel][:, None] / d["temp"][sel][:, None]
    return B.log_softmax(x)


def acept0(lq, clp, cand) -> np.ndarray:
    """sum_k min(p_k, q_k) (p en la primera aparicion de cada id)."""
    p = p_registrada(clp, cand)
    q = np.exp(lq)
    return np.minimum(p, q).sum(-1)


def juez_block(fila, j, lqx, logp_x, y, n_prop):
    """E[L] por fila de paso con la regla ``block`` sobre el texto emitido; solo
    filas completas (posiciones 0..L seguidas que llegan a n_prop - 1 o cortan con
    x* fuera de los 16) y con p del emitido. Devuelve (filas, E[L]), filas en orden
    creciente."""
    uf, inv = np.unique(fila, return_inverse=True)
    P = int(j.max()) + 1 if len(j) else 1
    lr = np.where(np.isfinite(lqx), lqx - logp_x, -np.inf)
    M = np.full((len(uf), P), np.nan)
    M[inv, j] = lr
    hay = np.zeros((len(uf), P), bool)
    hay[inv, j] = True
    largo = hay.sum(1)
    seguidas = hay.cumsum(1)[np.arange(len(uf)), np.maximum(largo - 1, 0)] == largo
    seguidas &= hay[:, 0] & (hay.cumprod(1).sum(1) == largo)
    ult = np.zeros(len(uf), np.int64)
    np.maximum.at(ult, inv, j)
    yl = np.full(len(uf), -1, np.int64)
    np_ = np.zeros(len(uf), np.int64)
    sel_u = j == ult[inv]
    yl[inv[sel_u]] = y[sel_u]
    np_[inv] = n_prop
    pnan = np.zeros(len(uf), bool)
    np.logical_or.at(pnan, inv, np.isnan(logp_x))
    ok = seguidas & ((ult == np_ - 1) | (yl == NINGUNO)) & ~pnan
    with np.errstate(invalid="ignore"):
        c = np.cumsum(np.where(hay, M, 0.0), 1)
        r = np.exp(np.minimum(np.minimum.accumulate(c, 1), 0.0))
    el = np.where(hay, r, 0.0).sum(1)
    return uf[ok], el[ok]


def _ece(masa, real, bins=10) -> float:
    b = np.minimum((masa * bins).astype(np.int64), bins - 1)
    tot = 0.0
    for i in range(bins):
        s = b == i
        if s.any():
            tot += s.sum() * abs(masa[s].mean() - real[s].mean())
    return float(tot / max(len(masa), 1))


def metricas(d: dict, sel: np.ndarray, S: dict, sp: np.ndarray, pn: np.ndarray
             ) -> dict:
    """Por posicion y por fila de paso, para una variante (``sp`` puntajes antes de
    tau, ``pn`` P(ninguno))."""
    y = d["y"][sel].astype(np.int64)
    dentro = y < NINGUNO
    nll16 = _nll16(sp, S["esc"], y)
    ls = _log_softmax(sp / S["esc"][:, None])
    with np.errstate(divide="ignore"):
        nll17 = np.where(dentro, nll16 - np.log1p(-pn), -np.log(pn))
    q = np.exp(ls)
    masa = (q * S["en"]).sum(-1)
    real = np.zeros(len(y))
    real[dentro] = S["en"][np.flatnonzero(dentro), y[dentro]]
    lqf = _q_filtrada(sp, d, sel)
    yy = np.clip(y, 0, K - 1)
    lqx = np.where(dentro, lqf[np.arange(len(y)), yy], -np.inf)
    a0 = np.full(len(y), np.nan)
    s0 = (S["j"] == 0) & d["verificada"][sel] & np.isfinite(d["cand_lp"][sel]).any(-1)
    a0[s0] = acept0(lqf[s0], d["cand_lp"][sel][s0], d["cand"][sel][s0])
    fl, el = juez_block(d["fila"][sel], S["j"], lqx, d["logp_x"][sel].astype(
        np.float64), y, d["n_prop"][sel].astype(np.int64))
    # tasas directas: aceptacion por token min(1, p/q) de lo propuesto, segun venga
    # de la lista (empujado) o no, con la q filtrada y p registrada (verificadas)
    qf = np.exp(lqf)
    clp = d["cand_lp"][sel]
    vp = d["verificada"][sel] & np.isfinite(clp).any(-1)
    p_ = np.where(np.isfinite(clp), np.exp(clp), 0.0)
    acc = np.minimum(qf, p_)
    en = S["en"] > 0
    emp = {"num_emp": np.where(vp, (acc * en).sum(-1), np.nan),
           "den_emp": np.where(vp, (qf * en).sum(-1), np.nan),
           "num_no": np.where(vp, (acc * ~en).sum(-1), np.nan),
           "den_no": np.where(vp, (qf * ~en).sum(-1), np.nan)}
    # correcto en la lista y en puestos bajos (9 a 16) de los 16 sin empujon
    bajo = dentro & (S["puesto"][np.arange(len(y)), yy] >= 8) & \
        en[np.arange(len(y)), yy]
    # puesto (0..15) del correcto por el puntaje de esta variante; 16 = fuera
    ii = np.arange(len(y))
    sy = sp[ii, yy]
    mayores = (sp > sy[:, None]).sum(-1) + ((sp == sy[:, None])
                                           & (np.arange(K)[None] < yy[:, None])).sum(-1)
    puesto_y = np.where(dentro, mayores, NINGUNO)
    acept_prop = np.where(vp, acc.sum(-1), np.nan)
    q_bajo = np.where(bajo, q[np.arange(len(y)), yy], np.nan)
    qf_bajo = np.where(bajo, qf[np.arange(len(y)), yy], np.nan)
    fs = d["fila"][sel]
    o = np.argsort(fs, kind="stable")
    ped_juez = d["pedido"][sel][o][np.searchsorted(fs[o], fl)]
    return {"nll16": nll16, "nll17": nll17, "masa_lista": np.where(dentro, masa,
                                                                    np.nan),
            "real_lista": np.where(dentro, real, np.nan), "acept0": a0,
            "fila_juez": fl, "el_juez": el, "ped_juez": ped_juez,
            "q_bajo": q_bajo, "qf_bajo": qf_bajo, "puesto_y": puesto_y,
            "acept_prop": acept_prop, **emp}


def resumen_variante(d, sel, S, M: dict, ref: dict | None, nombre_ref: str) -> dict:
    from vivo.reproducir import dif_pareada

    ped = d["pedido"][sel]
    ver = d["verificada"][sel]
    out = {}
    for t, tn in enumerate([*TRAMOS, "todos"]):
        st = (S["tramo"] == t) if tn != "todos" else np.ones(len(ped), bool)
        sv = st & ver
        x: dict = {"posiciones": int(sv.sum())}
        de, dn = np.nansum(M["den_emp"][sv]), np.nansum(M["den_no"][sv])
        ap_ = M["acept_prop"][sv]
        x["tasas"] = {
            "acept_por_propuesta": float(np.nanmean(ap_)) if np.isfinite(ap_).any()
            else None,
            "posiciones_con_p": int(np.isfinite(M["den_emp"][sv]).sum()),
            "propuestas_empujadas": float(de) if de else 0.0,
            "propuestas_no_empujadas": float(dn) if dn else 0.0,
            "acierto_empujadas": float(np.nansum(M["num_emp"][sv]) / de) if de
            else None,
            "acierto_no_empujadas": float(np.nansum(M["num_no"][sv]) / dn) if dn
            else None,
            "bajos_en_lista_n": int(np.isfinite(M["q_bajo"][sv]).sum()),
            "bajos_q": float(np.nanmean(M["q_bajo"][sv]))
            if np.isfinite(M["q_bajo"][sv]).any() else None,
            "bajos_q_filtrada": float(np.nanmean(M["qf_bajo"][sv]))
            if np.isfinite(M["qf_bajo"][sv]).any() else None}
        for k in ("nll16", "nll17", "acept0"):
            v = M[k][sv]
            x[k] = float(np.nanmean(v)) if np.isfinite(v).any() else None
        mm, rr = M["masa_lista"][sv], M["real_lista"][sv]
        ok = np.isfinite(mm)
        x["lista_q"] = float(mm[ok].mean()) if ok.any() else None
        x["lista_real"] = float(rr[ok].mean()) if ok.any() else None
        x["lista_ece"] = _ece(mm[ok], rr[ok]) if ok.any() else None
        fsel = np.isin(M["fila_juez"], d["fila"][sel][st])
        x["el_juez"] = float(M["el_juez"][fsel].mean()) if fsel.any() else None
        x["filas_juez"] = int(fsel.sum())
        if ref is not None:
            for k in ("nll16", "acept0", "acept_prop"):
                x[f"{k}_menos_{nombre_ref}"] = dif_pareada(M[k][sv], ref[k][sv],
                                                           ped[sv])
            if tn == "todos":
                # ganancia por grupo de posiciones (aceptacion por propuesta)
                for g, (lo, hi) in GRUPOS_POS.items():
                    sg = sv & (S["j"] >= lo) & (S["j"] <= hi)
                    x[f"acept_prop_pos{g}_menos_{nombre_ref}"] = dif_pareada(
                        M["acept_prop"][sg], ref["acept_prop"][sg], ped[sg])
            x[f"el_juez_menos_{nombre_ref}"] = dif_pareada(
                M["el_juez"][fsel], ref["el_juez"][fsel],
                M["ped_juez"][fsel]) if fsel.any() else None
        out[tn] = x
    return out


def _juez(d, sel, S, sp) -> tuple[float | None, int]:
    M = metricas(d, sel, S, sp, np.full(len(sel), 0.5, np.float32))
    n = len(M["el_juez"])
    return (float(M["el_juez"].mean()) if n else None), n


def juez_entrenamiento_prep(a, d, se, todas, beta, Xa=None, ques=()) -> dict:
    """Pedidos fijos del entrenamiento (``--juez-entrenamiento``) y el juez de las
    bases fijas en ellos. El juez necesita el paso entero: se toman TODAS las filas
    validas de esos pedidos (``todas``), no solo las verificadas con que se entrena
    (cortadas en el rechazo, solo quedaban los pasos aceptados enteros o cortados
    con «ninguno», y el juez daba una muestra sesgada). ``ques``: las versiones de
    senales extra (``--anterior-versiones``) para armar sus entradas."""
    peds = np.unique(d["pedido"][se])
    rng = np.random.default_rng(a.semilla + 1)
    tom = rng.choice(peds, min(len(peds), a.juez_entrenamiento), replace=False)
    sel = np.flatnonzero(todas & np.isin(d["pedido"], tom))
    S = senales(d, sel)
    T0 = _tensores(S, d["y"][sel], a.dispositivo)
    T = {"": T0}
    for que in ques:
        T["_" + que.replace("+", "_")] = _con_extra(T0, _extra_anterior(d, Xa, sel,
                                                                        que))
    bt = np.asarray(beta, np.float32)[S["tramo"]][:, None] * S["en"]
    tv = d["temp"][sel].astype(np.float32)[:, None]
    bases = {"beta": S["s"] + bt, "beta_T": S["s"] + bt * tv,
             "beta_tauT": S["s"] + bt * S["esc"][:, None]}
    return {"sel": sel, "S": S, "T": T, "pedidos": int(len(tom)),
            "base": {k: _juez(d, sel, S, sp)[0] for k, sp in bases.items()}}


def juez_entrenamiento_de(d, jz: dict, mod, suf: str) -> dict:
    dl, _ = predecir(mod, jz["T"][suf])
    j_, n = _juez(d, jz["sel"], jz["S"], jz["S"]["s"] + dl)
    return {"juez": j_, "filas": n}


def filas_sobreajuste(rep: dict, jz: dict, nom_p: str) -> None:
    """Ganancia del juez sobre la base fija en entrenamiento y en no vistos."""
    for nom, x in rep["sobreajuste"].items():
        b = base_de(nom)
        te = rep["variantes"].get(nom, {}).get("todos", {})
        teb = rep["variantes"].get(b, {}).get("todos", {})
        tr, trb = x["juez"], jz["base"].get(b)
        x["juez_base"] = trb
        x["ganancia_entrenamiento"] = (tr - trb) if None not in (tr, trb) else None
        x["juez_no_vistos"] = te.get("el_juez")
        x["ganancia_no_vistos"] = (te["el_juez"] - teb["el_juez"]) if None not in (
            te.get("el_juez"), teb.get("el_juez")) else None
        g1, g2 = x["ganancia_entrenamiento"], x["ganancia_no_vistos"]
        _fila(f"{nom_p} SOBREAJUSTE {nom}: juez entrenamiento {_fmt(tr)} (base "
              f"{_fmt(trb)}, ganancia {_fmt(g1)}; {x['filas']} filas de "
              f"{jz['pedidos']} pedidos) no vistos {_fmt(te.get('el_juez'))} (base "
              f"{_fmt(teb.get('el_juez'))}, ganancia {_fmt(g2)}; "
              f"{te.get('filas_juez')} filas)")


def puestos(d, sv, S, Ms: dict, nom_p: str) -> dict:
    """Conteos crudos del puesto del correcto (1 a 16 y «fuera») por tramo, en las
    posiciones verificadas, separados en aceptadas (j < n_acept) y rechazos (j =
    n_acept): por el borrador sin empujon y por cada variante."""
    j = S["j"]
    na = d["n_acept"][sv].astype(np.int64)
    ver = d["verificada"][sv] & (j < d["n_prop"][sv])
    out: dict = {}
    for t, tn in enumerate([*TRAMOS, "todos"]):
        st = ver & ((S["tramo"] == t) if tn != "todos" else True)
        for clase, m in (("aceptadas", j < na), ("rechazos", j == na)):
            sc = st & m
            for k, M in Ms.items():
                c = np.bincount(M["puesto_y"][sc], minlength=K + 1).tolist()
                out[f"{tn}/{clase}/{k}"] = c
                _fila(f"{nom_p} PUESTOS {tn} {clase} {k} (n {int(sc.sum())}): "
                      f"1-16 {' '.join(str(x) for x in c[:K])} | fuera {c[K]}")
    return out


def prediccion_valor(d, sv, S, variantes: dict, nom_p: str,
                     por_j: bool = False) -> dict:
    """Que tan bien predice cada variante el valor del Qwen4 por candidato: q de 17
    clases ((1 - P(ninguno)) softmax_16) contra la p registrada, en las filas con
    los 16 registrados (primera aparicion de cada id). Por tramo: correlacion en p,
    correlacion en log (recortado en PISO_LOG), error medio |q - p| y |log q - log
    p|."""
    ok = S["pfull"][:, None] & (S["pm"] > 0)
    p = S["p"].astype(np.float64)
    lp = np.maximum(np.log(np.maximum(p, 1e-300)), PISO_LOG)
    out: dict = {}
    for k, (sp, pn) in variantes.items():
        if k in ("beta", "servido"):
            continue
        lq = _log_softmax(sp / S["esc"][:, None]) + np.log1p(-pn)[:, None]
        lq = np.maximum(lq, PISO_LOG)
        q = np.exp(lq)
        grupos = [(tn, (S["tramo"] == t)[:, None]) for t, tn in enumerate(TRAMOS)]
        grupos.append(("todos", True))
        if por_j:
            grupos += [(f"todos j{i}", (S["j"] == i)[:, None])
                       for i in range(int(S["j"].max()) + 1)]
        for tn, g in grupos:
            st = ok & g
            if not st.any():
                continue
            a, b, la, lb = q[st], p[st], lq[st], lp[st]
            x = {"candidatos": int(st.sum()),
                 "corr_p": float(np.corrcoef(a, b)[0, 1]),
                 "corr_log": float(np.corrcoef(la, lb)[0, 1]),
                 "err_p": float(np.abs(a - b).mean()),
                 "err_log": float(np.abs(la - lb).mean())}
            out[f"{k}/{tn}"] = x
            _fila(f"{nom_p} VALOR {k} {tn}: {x['candidatos']} candidatos; corr p "
                  f"{x['corr_p']:.4f}, corr log {x['corr_log']:.4f}; error medio "
                  f"|q-p| {x['err_p']:.4f}, |log q - log p| {x['err_log']:.3f}")
    return out


def _salida_capa(mod, T):
    """(log q_16, entropia / log 16, q maxima) de una capa sobre ``T``."""
    dl, _ = predecir(mod, T)
    s, esc = T["s"].cpu().numpy(), T["esc"].cpu().numpy()
    lq = _log_softmax((s + dl) / esc[:, None])
    q = np.exp(lq)
    return lq, -(q * lq).sum(-1) / np.log(K), q.max(-1)


def _rasgos(salidas, dif: bool) -> np.ndarray:
    """Senales nuevas [m, 16, e] desde salidas de capas: por candidato su log q
    (recortado y / 10, como lq_sin) y, con ``dif``, la diferencia de las dos; por
    posicion la entropia y el maximo de cada una (repetidos en los 16)."""
    cols = [np.maximum(lq, -30.0) / 10.0 for lq, _, _ in salidas]
    if dif:
        cols.append(cols[0] - cols[1])
    for _, ent, mx in salidas:
        cols += [np.repeat(ent[:, None], K, 1), np.repeat(mx[:, None], K, 1)]
    return np.stack(cols, -1).astype(np.float32)


def _con_extra(T: dict, Xe: np.ndarray | None) -> dict:
    import torch

    if Xe is None:
        return T
    t = dict(T)
    t["X"] = torch.cat([T["X"], torch.from_numpy(Xe).to(T["X"].device)], -1)
    return t


def apilada(a, d, se, Te, Tv, Sv, b0, P, beta, ini_, nom_p, variantes) -> dict:
    """Corrector apilado. Etapa 1: dos capas sobre las mismas senales, una
    entrenada a predecir la p del Qwen4 (``--apilada-prediccion``, ``kl`` por
    defecto) y otra a aceptar (``acept``), con la primera mitad de los pedidos de
    entrenamiento. Etapa 2: una capa con las senales mas las salidas de las dos
    (por candidato los dos log q y su diferencia; por posicion entropia y maximo de
    cada una), entrenada a aceptar con la otra mitad (salidas de la etapa 1 fuera
    de muestra). Segunda vuelta: las dos de la etapa 1 de nuevo (mitad 1) con la
    salida de la etapa 2 como senal mas (log q, entropia, maximo; en la mitad 1 la
    etapa 2 esta fuera de muestra), y otra etapa 2 (mitad 2) sobre ellas. La salida
    de la etapa 2 que entra en la mitad 2 de la segunda vuelta es en muestra.
    Agrega ``apilada1_acept_BASE`` y ``apilada2_acept_BASE`` a ``variantes``."""
    import torch

    rng = np.random.default_rng(a.semilla + 1)
    peds = rng.permutation(np.unique(d["pedido"][se]))
    m1 = np.isin(d["pedido"][se], peds[:len(peds) // 2])
    dev = Te["y"].device
    T1 = _tomar(Te, torch.from_numpy(np.flatnonzero(m1)).to(dev))
    T2 = _tomar(Te, torch.from_numpy(np.flatnonzero(~m1)).to(dev))
    bb = [0.0] * NT if ini_ == "cero" else beta
    t0 = time.time()

    def capa(per, T, extra):
        mod = crear(a.apilada, P, bb, a.oculta, b0, a.semilla, a.dispositivo,
                    ESCALA[ini_], extra)
        entrenar(mod, T, a.pasos, a.lote, a.lr, a.semilla, tipo=per,
                 lam=a.lambda_ce)
        return mod

    def de_ab(A, B, T, ce=None):
        T_ = _con_extra(T, ce)
        return _rasgos([_salida_capa(A, T_), _salida_capa(B, T_)], True)

    pred = a.apilada_prediccion
    A = capa(pred, T1, 0)
    B = capa("acept", T1, 0)
    F2, Fv = de_ab(A, B, T2), de_ab(A, B, Tv)
    Cm = capa("acept", _con_extra(T2, F2), F2.shape[-1])
    dl, pn = predecir(Cm, _con_extra(Tv, Fv))
    n1 = f"apilada1_acept_{ini_}"
    variantes[n1] = (Sv["s"] + dl, pn)
    # segunda vuelta
    F1 = de_ab(A, B, T1)
    c1 = _rasgos([_salida_capa(Cm, _con_extra(T1, F1))], False)
    c2 = _rasgos([_salida_capa(Cm, _con_extra(T2, F2))], False)
    cv = _rasgos([_salida_capa(Cm, _con_extra(Tv, Fv))], False)
    A2 = capa(pred, _con_extra(T1, c1), c1.shape[-1])
    B2 = capa("acept", _con_extra(T1, c1), c1.shape[-1])
    F2b, Fvb = de_ab(A2, B2, T2, c2), de_ab(A2, B2, Tv, cv)
    C2 = capa("acept", _con_extra(T2, F2b), F2b.shape[-1])
    dl, pn = predecir(C2, _con_extra(Tv, Fvb))
    n2 = f"apilada2_acept_{ini_}"
    variantes[n2] = (Sv["s"] + dl, pn)
    seg = time.time() - t0
    _fila(f"{nom_p} apilada ({a.apilada}, prediccion {pred}, base {ini_}): 6 capas "
          f"de {a.pasos} pasos en {seg:.0f} s; mitades de entrenamiento "
          f"{int(m1.sum())} y {int((~m1).sum())} posiciones")
    return {"modelo": a.apilada, "prediccion": pred, "base": ini_,
            "mitad1": int(m1.sum()), "mitad2": int((~m1).sum()), "segundos": seg}


def valor_posiciones(a: np.ndarray) -> np.ndarray:
    """Con la ecuacion tokens por paso = 1 + sum_k prod_{j<=k} a_j: lo que vale
    subir a_j en una posicion ya alcanzada, w_j = 1 + sum_{k>j} prod_{j<i<=k} a_i
    (la probabilidad de llegar ya esta en las posiciones verificadas)."""
    P = len(a)
    w = np.ones(P)
    for j in range(P):
        acum = 1.0
        for k in range(j + 1, P):
            acum *= a[k]
            w[j] += acum
    return w


def tasas_pos(d, sel, P: int) -> tuple[np.ndarray, np.ndarray]:
    """a_j real (aceptadas / verificadas dentro de lo propuesto) y su n, [NT, P]."""
    j = d["j"][sel].astype(np.int64)
    t = d["tramo"][sel].astype(np.int64)
    ver = d["verificada"][sel] & (j < d["n_prop"][sel])
    acc = ver & (j < d["n_acept"][sel])
    n = np.zeros((NT, P))
    k = np.zeros((NT, P))
    np.add.at(n, (t[ver], j[ver]), 1)
    np.add.at(k, (t[acc], j[acc]), 1)
    return k / np.maximum(n, 1), n


def tabla_valor(d, sel, P: int) -> np.ndarray:
    """w_j por tramo [NT, P] con las a_j reales de ``sel``."""
    a, _ = tasas_pos(d, sel, P)
    return np.stack([valor_posiciones(a[t]) for t in range(NT)])


def terminos(d, caps, validas, P: int) -> dict:
    """Los terminos de la ecuacion por dominio (Pagoda / resto), tramo y posicion,
    con crudos: a_j real, c_j (masa de la p registrada dentro de los 16), m_j =
    a_j / c_j, z_j (fraccion con las 16 p en cero), w_j (valor de la posicion),
    los rechazos por puesto del correcto en el orden servido (1, 2-8, 9-16, fuera)
    y «proponer siempre el primero» del orden servido: P(emitido = primero) y la p
    media que el Qwen4 le da a ese primero (lo que aceptaria por token)."""
    out: dict = {}
    for dom, m in ((caps[0], d["captura"] == 0), ("resto", d["captura"] != 0)):
        sel = np.flatnonzero(m & validas)
        a, n = tasas_pos(d, sel, P)
        w = np.stack([valor_posiciones(a[t]) for t in range(NT)])
        j = d["j"][sel].astype(np.int64)
        t = d["tramo"][sel].astype(np.int64)
        ver = d["verificada"][sel] & (j < d["n_prop"][sel])
        rech = ver & (j == d["n_acept"][sel])
        p = p_registrada(d["cand_lp"][sel], d["cand"][sel])
        c = p.sum(-1)
        y = d["y"][sel].astype(np.int64)
        sp = d["s_sin"][sel].astype(np.float32) + d["emp_serv"][sel]
        top = sp.argmax(-1)
        yy = np.clip(y, 0, K - 1)
        sy = sp[np.arange(len(y)), yy]
        puesto = (sp > sy[:, None]).sum(-1) + ((sp == sy[:, None])
                                               & (np.arange(K)[None] < yy[:, None])
                                               ).sum(-1)
        puesto = np.where(y < NINGUNO, puesto, NINGUNO)
        p_top = p[np.arange(len(y)), top]
        for it, tn in enumerate(TRAMOS):
            filas = []
            for jj in range(P):
                s_ = ver & (t == it) & (j == jj)
                if not s_.any():
                    continue
                r_ = rech & (t == it) & (j == jj)
                pr = puesto[r_]
                x = {"n": int(n[it, jj]),
                     "aceptadas": int(round(a[it, jj] * n[it, jj])),
                     "a": float(a[it, jj]), "c": float(c[s_].mean()),
                     "z": float((c[s_] == 0).mean()), "w": float(w[it, jj]),
                     "rechazos": int(r_.sum()),
                     "rech_1": int((pr == 0).sum()),
                     "rech_2_8": int(((pr >= 1) & (pr <= 7)).sum()),
                     "rech_9_16": int(((pr >= 8) & (pr <= 15)).sum()),
                     "rech_fuera": int((pr == NINGUNO).sum()),
                     "emitido_primero": float((y[s_] == top[s_]).mean()),
                     "p_primero": float(p_top[s_].mean())}
                x["m"] = x["a"] / x["c"] if x["c"] > 0 else None
                filas.append(x)
                out[f"{dom}/{tn}/{jj}"] = x
                _fila(f"TERMINOS {dom} {tn} j{jj}: n {x['n']} aceptadas "
                      f"{x['aceptadas']} a {x['a']:.4f}; c {x['c']:.4f} m "
                      f"{_fmt(x['m'])} z {x['z']:.4f}; w {x['w']:.3f}; rechazos "
                      f"{x['rechazos']}: correcto 1o {x['rech_1']}, 2-8 "
                      f"{x['rech_2_8']}, 9-16 {x['rech_9_16']}, fuera "
                      f"{x['rech_fuera']}; proponer el primero: emitido = primero "
                      f"{x['emitido_primero']:.4f}, p del primero "
                      f"{x['p_primero']:.4f}")
            if filas:
                av = [f["a"] for f in filas]
                e = 1.0 + sum(np.prod(av[:k + 1]) for k in range(len(av)))
                out[f"{dom}/{tn}/tokens_por_paso"] = float(e)
                _fila(f"TERMINOS {dom} {tn}: tokens por paso con las a_j reales "
                      f"1 + sum prod = {e:.3f}")
    return out


def llenar(pi: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Regla de llenar: con p_i = 0 (prob. 1 - pi_i) o p_i = v_i (prob. pi_i),
    E[sum min(p_i, q_i)] = sum pi_i min(v_i, q_i) se maximiza ordenando por pi y
    dando a cada uno q_i = v_i hasta completar 1 (el ultimo, lo que quede). Si
    sum v < 1, lo que sobra va al de mayor pi. [m, 16] -> q [m, 16]."""
    orden = np.argsort(-pi, -1, kind="stable")
    vs = np.take_along_axis(np.maximum(v, 0.0), orden, -1)
    antes = np.cumsum(vs, -1) - vs
    qs = np.clip(np.minimum(vs, 1.0 - antes), 0.0, None)
    qs[:, 0] += np.maximum(1.0 - qs.sum(-1), 0.0)
    q = np.empty_like(qs)
    np.put_along_axis(q, orden, qs, -1)
    return q


def p_qwen(d, caps, validas, P: int) -> dict:
    """Que tan «casi determinista» es la p del Qwen4 (con sus filtros) sobre los 16,
    por dominio, tramo y posicion: candidatos con p > 0, p maxima, entropia de p
    renormalizada en los 16 (nats), fraccion con p maxima >= 0,9 y >= 0,99 y con un
    solo candidato con p > 0."""
    out: dict = {}
    for dom, m in ((caps[0], d["captura"] == 0), ("resto", d["captura"] != 0)):
        sel = np.flatnonzero(m & validas)
        j = d["j"][sel].astype(np.int64)
        t = d["tramo"][sel].astype(np.int64)
        ver = d["verificada"][sel] & (j < d["n_prop"][sel])
        p = p_registrada(d["cand_lp"][sel], d["cand"][sel])
        cnt = (p > 0).sum(-1)
        mx = p.max(-1)
        c = p.sum(-1)
        pn = p / np.maximum(c, 1e-30)[:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            ent = -np.where(pn > 0, pn * np.log(pn), 0.0).sum(-1)
        for it, tn in enumerate(TRAMOS):
            for jj in range(P):
                s_ = ver & (t == it) & (j == jj)
                if not s_.any():
                    continue
                x = {"n": int(s_.sum()), "con_p": float(cnt[s_].mean()),
                     "uno_solo": float((cnt[s_] == 1).mean()),
                     "p_max": float(mx[s_].mean()),
                     "entropia": float(ent[s_ & (c > 0)].mean()),
                     "max_09": float((mx[s_] >= 0.9).mean()),
                     "max_099": float((mx[s_] >= 0.99).mean())}
                out[f"{dom}/{tn}/{jj}"] = x
                _fila(f"P QWEN {dom} {tn} j{jj}: n {x['n']}; con p > 0 "
                      f"{x['con_p']:.2f} (uno solo {x['uno_solo']:.4f}); p max "
                      f"{x['p_max']:.4f}; entropia {x['entropia']:.3f}; p max >= 0,9 "
                      f"{x['max_09']:.4f}, >= 0,99 {x['max_099']:.4f}")
    return out


def variantes_llenar(a, Te, Tv, Sv, b0, P, beta, ini_, nom_p, variantes,
                     pn_base) -> dict:
    """Sin explicar (e7, 16-12): la regla dura baja el juez de 1,89 a 0,49 en
    Pagoda -> noche (primero acertado 0,70 -> 0,33); no se sigue.

    Entrena por separado pi (¿p_i > 0?) y v (p_i si p_i > 0) con el modelo
    ``--llenar`` y arma q por la regla de llenar (``llenar``) y su forma suave q_i
    prop. v_i sigmoid((pi_i - 0,5) / 0,1). La q va a las metricas como puntaje
    log(q) tau T, asi que pasa por los filtros del servidor como cualquier otra.
    Filas COTA (con la p real: a maxima = c y la de llenar con pi y v perfectos),
    PI (acierto y calibracion) y V (error de log v)."""
    bb = [0.0] * NT if ini_ == "cero" else beta
    esc = Sv["esc"][:, None]
    mods = {}
    for per in ("pi", "v"):
        mod = crear(a.llenar, P, bb, a.oculta, b0, a.semilla, a.dispositivo,
                    ESCALA[ini_])
        entrenar(mod, Te, a.pasos, a.lote, a.lr, a.semilla, tipo=per)
        mods[per] = predecir(mod, Tv)
    dl, pn = mods["pi"]
    with np.errstate(divide="ignore"):
        zpi = _log_softmax((Sv["s"] + dl) / esc) + np.log(pn / (1 - pn))[:, None]
    pi = 1.0 / (1.0 + np.exp(-zpi))
    v = np.exp(_log_softmax((Sv["s"] + mods["v"][0]) / esc))
    out: dict = {}
    for nom, q in (("llenar", llenar(pi, v)),
                   ("llenar_suave", v / (1.0 + np.exp(-(pi - 0.5) / 0.1)))):
        q = q / np.maximum(q.sum(-1, keepdims=True), 1e-30)
        variantes[f"{a.llenar}_{nom}_{ini_}"] = (
            np.log(np.maximum(q, 1e-12)) * esc, pn_base)
    p = Sv["p"].astype(np.float64)
    ok = Sv["pfull"][:, None] & (Sv["pm"] > 0)
    q_perf = llenar((p > 0).astype(np.float64), p)
    a_perf = np.minimum(p, q_perf).sum(-1)
    q_sin = np.exp(_log_softmax(Sv["s"] / esc))
    for t, tn in enumerate([*TRAMOS, "todos"]):
        st = Sv["pfull"] & ((Sv["tramo"] == t) if tn != "todos" else True)
        if not st.any():
            continue
        c = p[st].sum(-1)
        x = {"c": float(c.mean()), "llenar_perfecto": float(a_perf[st].mean()),
             "dif_max": float(np.abs(a_perf[st] - c).max())}
        so = ok & st[:, None]
        obj = p[so] > 0
        pr = pi[so]
        x["pi_acierto"] = float(((pr > 0.5) == obj).mean())
        x["pi_base"] = float(obj.mean())
        x["pi_ece"] = _ece(pr, obj.astype(np.float64))
        sv_ = so & (p > 0)
        lp = np.maximum(np.log(np.maximum(p[sv_], 1e-300)), PISO_LOG)
        x["v_err_log"] = float(np.abs(np.maximum(np.log(np.maximum(v[sv_], 1e-300)),
                                                 PISO_LOG) - lp).mean())
        x["sin_err_log"] = float(np.abs(np.maximum(np.log(np.maximum(
            q_sin[sv_], 1e-300)), PISO_LOG) - lp).mean())
        out[tn] = x
        _fila(f"{nom_p} COTA {tn}: a maxima con la p real (c) {x['c']:.4f}; llenar "
              f"con pi y v perfectos {x['llenar_perfecto']:.4f} (max |dif| "
              f"{x['dif_max']:.2g})")
        _fila(f"{nom_p} PI {tn}: acierto {x['pi_acierto']:.4f} (fraccion con p > 0 "
              f"{x['pi_base']:.4f}); calibracion ece {x['pi_ece']:.4f}; V {tn}: "
              f"|log v - log p| {x['v_err_log']:.3f} (borrador sin empujon "
              f"{x['sin_err_log']:.3f})")
    return out


def base_de(nombre: str) -> str | None:
    """Base fija de un entrenado por su nombre (MODELO_PERDIDA[_MAS]_BASE[_SUFIJO]):
    la clave mas larga de ESCALA que aparece como _BASE al final o seguida de _."""
    hay = [b for b in ESCALA if nombre.endswith("_" + b) or f"_{b}_" in nombre]
    return max(hay, key=len) if hay else None


SENALES_ANTERIOR = ("lq_elegido_ant", "q_max_ant", "entropia_ant", "lista_ant",
                    "suc_ant", "lq_acumulada", "prefijo_real")


def senales_anterior(d: dict) -> np.ndarray:
    """Confianza del borrador sin empujon en la posicion anterior, por fila [N, 7]:
    log q del candidato que el recorrido ELIGIO en j - 1 (``prop``, lo propuesto,
    nunca la etiqueta) / 10, q maxima y entropia / log 16 de esa q, si el elegido
    estaba en la lista y si era sucesor, la suma de log q de los elegidos de 0 a
    j - 1 / 10 (recortados en -3) y «prefijo real» (1 en j = 0, con las demas en 0).
    q = softmax_16(s_sin / (tau T)) de la fila j - 1 del mismo paso. Si falta la
    fila anterior o lo propuesto en ella, todo en 0."""
    n = len(d["j"])
    esc = (d["tau"] * d["temp"]).astype(np.float64)
    ls = _log_softmax(d["s_sin"].astype(np.float64) / esc[:, None])
    q = np.exp(ls)
    prop = d["prop"].astype(np.int64)
    ok = prop >= 0
    ii = np.arange(n)
    pi = np.maximum(prop, 0)
    lqc = np.where(ok, ls[ii, pi], np.nan)
    qmax = q.max(-1)
    ent = -(q * ls).sum(-1) / np.log(K)
    enc = d["en_lista"][ii, pi].astype(np.float64)
    suc = d["suc"][ii, pi].astype(np.float64)
    j = d["j"].astype(np.int64)
    clave = d["fila"].astype(np.int64) * 8 + j
    orden = np.argsort(clave, kind="stable")
    pos = np.searchsorted(clave[orden], clave - 1)
    pos = np.minimum(pos, n - 1)
    ant = np.where((j > 0) & (clave[orden][pos] == clave - 1), orden[pos], -1)
    hay = (ant >= 0) & ok[np.maximum(ant, 0)]
    a_ = np.maximum(ant, 0)
    acum = np.full(n, np.nan)
    acum[j == 0] = 0.0
    for jj in range(1, int(j.max()) + 1):
        s_ = (j == jj) & hay
        acum[s_] = acum[a_[s_]] + lqc[a_[s_]]
    X = np.zeros((n, len(SENALES_ANTERIOR)), np.float32)
    X[:, 0] = np.where(hay, np.maximum(lqc[a_], -30.0) / 10.0, 0.0)
    X[:, 1] = np.where(hay, qmax[a_], 0.0)
    X[:, 2] = np.where(hay, ent[a_], 0.0)
    X[:, 3] = np.where(hay, enc[a_], 0.0)
    X[:, 4] = np.where(hay, suc[a_], 0.0)
    X[:, 5] = np.where(hay & np.isfinite(acum), np.maximum(acum, -30.0) / 10.0, 0.0)
    X[:, 6] = (j == 0).astype(np.float32)
    return X


BLOQUES_EXTRA = ("conf", "par", "largo", "largov", "sig")


def _extra_anterior(d: dict, Xa: np.ndarray, sel: np.ndarray,
                    que: str = "ant") -> np.ndarray:
    """[n, 16, F] de senales extra por candidato. ``que``: bloques unidos con «+»
    (o "ant" = conf+par):

    * conf: SENALES_ANTERIOR (confianza de j - 1) repetidas por candidato;
    * par: pares[j, prev, k] - unario[j, k] del selector / 10 (NaN en 0);
    * largo: largo de coincidencia L(k) / 8 (todo el pedido) y log(1 + veces que se
      vio el par (anterior, k)) / 5;
    * largov: L(k) / 8 con ventana 1024;
    * sig: la posicion siguiente si se elige k (solo lo del borrador): q maxima,
      entropia / log 16 y log-suma centrada / 10 de pares[j + 1, k, :], cuantos de
      los 16 de j + 1 ya vinieron despues de k / 16, si el primero de esa fila ya
      vino despues de k y despues de (anterior, k), y si hay posicion siguiente.
    """
    partes = {"ant": ("conf", "par")}.get(que, tuple(que.split("+")))
    cols = []
    for b in partes:
        if b not in BLOQUES_EXTRA:
            raise SystemExit(f"--anterior-versiones: bloque {b}?")
        if b == "conf":
            cols.append(np.repeat(Xa[sel][:, None, :], K, 1))
            continue
        if b == "par":
            if "par" not in d or not np.isfinite(d["par"]).any():
                continue
            cols.append(np.nan_to_num(d["par"][sel].astype(np.float32))[..., None]
                        / 10.0)
            continue
        falta = {"largo": "veces_par", "largov": "largo_v", "sig": "sig_qmax"}[b]
        if falta not in d:
            raise SystemExit(f"el conjunto no trae {falta}: rearmarlo para «{b}»")
        if b == "largo":
            cols.append(np.stack([
                d["largo"][sel].astype(np.float32) / 8.0,
                np.log1p(d["veces_par"][sel].astype(np.float32)) / 5.0], -1))
        elif b == "largov":
            cols.append(d["largo_v"][sel].astype(np.float32)[..., None] / 8.0)
        else:
            hay = np.repeat(d["sig_hay"][sel].astype(np.float32)[:, None], K, 1)
            cols.append(np.stack([
                d["sig_qmax"][sel], d["sig_ent"][sel],
                np.clip(d["sig_lse"][sel], -30, 30) / 10.0,
                d["sig_n"][sel].astype(np.float32) / 16.0,
                d["sig_pri"][sel].astype(np.float32),
                d["sig_pri2"][sel].astype(np.float32), hay], -1).astype(np.float32))
    if not cols:
        return np.zeros((len(sel), K, 0), np.float32)
    return np.concatenate(cols, -1).astype(np.float32)


def sucesor_emitidas(d, caps, validas, P) -> dict:
    """Por dominio y j: de las posiciones verificadas con el correcto entre los 16,
    cuantas tenian al correcto marcado como «sucesor» guardado (crudos)."""
    out: dict = {}
    y = d["y"].astype(np.int64)
    hay = y != NINGUNO
    es = np.zeros(len(y), bool)
    es[hay] = d["suc"][hay.nonzero()[0], y[hay]]
    alguno = d["suc"].any(-1)
    for dom, m in ((caps[0], d["captura"] == 0), ("resto", d["captura"] != 0)):
        base = m & validas & d["verificada"] & hay
        partes = []
        for j in range(P):
            s_ = base & (d["j"] == j)
            n, k, g = int(s_.sum()), int(es[s_].sum()), int(alguno[s_].sum())
            out[f"{dom}/j{j}"] = {"n": n, "correcto_sucesor": k, "hay_sucesor": g}
            partes.append(f"j{j} {k}/{n} = {k / max(n, 1):.4f} (algun sucesor {g})")
        _fila(f"SUCESOR {dom}: el correcto era el sucesor guardado; " +
              "; ".join(partes))
    return out


def primero(d, sv, S, variantes: dict, nom_p: str, P: int) -> dict:
    """Proponer siempre el primero de cada variante (q = 1 en su argmax), en las
    posiciones verificadas con los 16 p registrados: exactitud (su argmax es el de
    mayor p del Qwen4, entre las que tienen algun p > 0) y aceptacion p[argmax],
    por tramo y j. ``cota``: proponer el de mayor p."""
    ok = d["verificada"][sv] & S["pfull"]
    p = S["p"].astype(np.float64)
    hay = p.max(-1) > 0
    ap = p.argmax(-1)
    filas = {"cota": None, **{k: sp for k, (sp, _) in variantes.items()
                               if k not in ("beta", "servido")}}
    out: dict = {}
    ii = np.arange(len(p))
    for k, sp in filas.items():
        am = ap if sp is None else sp.argmax(-1)
        exacto = am == ap
        acept = p[ii, am]
        for t, tn in enumerate([*TRAMOS, "todos"]):
            st = ok & ((S["tramo"] == t) if tn != "todos" else True)
            partes, x = [], {}
            for j in [None, *range(P)]:
                s_ = st if j is None else st & (S["j"] == j)
                se = s_ & hay
                n, ne = int(s_.sum()), int(se.sum())
                if not n:
                    continue
                e_ = float(exacto[se].mean()) if ne else float("nan")
                a_ = float(acept[s_].mean())
                x["todas" if j is None else f"j{j}"] = {
                    "n": n, "n_con_p": ne, "exactitud": e_, "aceptacion": a_}
                partes.append(("todas" if j is None else f"j{j}")
                              + f" {e_:.4f}/{a_:.4f}")
            out[f"{k}/{tn}"] = x
            if partes:
                _fila(f"{nom_p} PRIMERO {k} {tn} (exactitud del primero / "
                      f"aceptacion proponiendo solo el primero; n "
                      f"{x.get('todas', {}).get('n', 0)}): " + "; ".join(partes))
    return out


def tercil_anterior(d, caps, validas, Xa) -> dict:
    """Aceptacion real en j >= 1 segun el tercil de log q del elegido en j - 1
    (terciles por dominio y tramo), con crudos."""
    out: dict = {}
    for dom, m in ((caps[0], d["captura"] == 0), ("resto", d["captura"] != 0)):
        j = d["j"]
        ver = m & validas & d["verificada"] & (j < d["n_prop"]) & (j >= 1) \
            & (Xa[:, 6] == 0) & (Xa[:, 1] > 0)
        acc = j < d["n_acept"]
        for it, tn in enumerate(TRAMOS):
            s_ = ver & (d["tramo"] == it)
            if not s_.any():
                continue
            v = Xa[s_, 0]
            c1, c2 = np.quantile(v, [1 / 3, 2 / 3])
            grupos = (v <= c1, (v > c1) & (v <= c2), v > c2)
            filas = []
            for g, nombre in zip(grupos, ("bajo", "medio", "alto")):
                n = int(g.sum())
                k = int(acc[s_][g].sum())
                filas.append((nombre, n, k))
                out[f"{dom}/{tn}/{nombre}"] = {"n": n, "aceptadas": k,
                                               "a": k / max(n, 1)}
            _fila(f"TERCIL ANTERIOR {dom} {tn} (log q del elegido en j-1, cortes "
                  f"{c1 * 10:.2f} y {c2 * 10:.2f}): " + "; ".join(
                      f"{nm} {k}/{n} = {k / max(n, 1):.4f}" for nm, n, k in filas))
    return out


def refs_capas(nombre: str, variantes) -> list[str]:
    """Comparaciones extra de una variante con capas por posicion o senales de la
    posicion anterior: la misma sin _ant y sin _cad; la capa unica del mismo modelo
    y perdida (con y sin _ant); _p0 y _p012; el lineal con la misma perdida."""
    out = []
    raiz = nombre
    for cola in ("_ant", "_conf", "_par", "_cad"):
        if raiz.endswith(cola):
            raiz = raiz[:-len(cola)]
            out.append(nombre.replace(cola, "", 1))
            if cola in ("_conf", "_par"):
                out.append(nombre.replace(cola, "_ant", 1))
    partes = raiz.rsplit("_", 1)
    if len(partes) == 2 and partes[1][:1] == "p" and partes[1][1:2].isdigit():
        unica = partes[0]
        resto = unica.split("_", 1)[1]
        out += [unica, f"{unica}_p0", f"{unica}_p012", f"lineal_{resto}"]
        if nombre.endswith("_ant"):
            out.append(unica + "_ant")
    # bloques de senales extra (p. ej. _par_largo_sig): contra la base y contra _par
    b = base_de(nombre)
    if b:
        i = nombre.rfind(f"_{b}") + len(b) + 1
        cola = nombre[i:].strip("_").split("_")
        if len(cola) > 1 and all(c in BLOQUES_EXTRA for c in cola):
            out += [nombre[:i], nombre[:i] + "_par"]
    return [r for r in dict.fromkeys(out) if r != nombre and r in variantes]


def recuperables(d, sel, j) -> np.ndarray:
    """Rechazos recuperables: la posicion del rechazo (j = n_acept, dentro de lo
    propuesto, verificada) con el correcto entre los 16."""
    return (d["verificada"][sel] & (j == d["n_acept"][sel]) & (j < d["n_prop"][sel])
            & (d["y"][sel] < NINGUNO))


def ganados_perdidos(d, sv, S, Ms: dict, nom_p: str) -> dict:
    """Por entrenado, contra ``sin`` y contra su base: en los rechazos recuperables,
    cuantos pasan a tener el correcto primero (por el puntaje); en las aceptadas,
    cuantas dejan de tenerlo primero. Conteos crudos por tramo."""
    j = S["j"]
    rec = recuperables(d, sv, j)
    acc = d["verificada"][sv] & (j < d["n_acept"][sv]) & (j < d["n_prop"][sv]) \
        & (d["y"][sv] < NINGUNO)
    out: dict = {}
    for k, M in Ms.items():
        if k in ("sin", "beta", "beta_T", "beta_tauT", "servido"):
            continue
        base = base_de(k)
        refs = ["sin"] + ([base] if base not in (None, "cero") else [])
        for rn in refs:
            v1, r1 = M["puesto_y"] == 0, Ms[rn]["puesto_y"] == 0
            for t, tn in enumerate([*TRAMOS, "todos"]):
                st = (S["tramo"] == t) if tn != "todos" else np.ones(len(j), bool)
                a_, c_ = rec & st, acc & st
                x = {"rechazos_n": int(a_.sum()),
                     "rech_primero_ref": int((a_ & r1).sum()),
                     "rech_primero": int((a_ & v1).sum()),
                     "rech_ganan": int((a_ & ~r1 & v1).sum()),
                     "rech_pierden": int((a_ & r1 & ~v1).sum()),
                     "acept_n": int(c_.sum()),
                     "acept_primero_ref": int((c_ & r1).sum()),
                     "acept_primero": int((c_ & v1).sum()),
                     "acept_pierden": int((c_ & r1 & ~v1).sum()),
                     "acept_ganan": int((c_ & ~r1 & v1).sum())}
                x["neto"] = (x["rech_ganan"] - x["rech_pierden"]
                             + x["acept_ganan"] - x["acept_pierden"])
                out[f"{k}/{rn}/{tn}"] = x
                _fila(f"{nom_p} GANADOS {k} contra {rn} {tn}: rechazos "
                      f"recuperables n {x['rechazos_n']}, correcto primero "
                      f"{x['rech_primero_ref']} -> {x['rech_primero']} (pasan a "
                      f"primero {x['rech_ganan']}, dejan {x['rech_pierden']}); "
                      f"aceptadas n {x['acept_n']}, primero {x['acept_primero_ref']}"
                      f" -> {x['acept_primero']} (dejan de tenerlo "
                      f"{x['acept_pierden']}, lo ganan {x['acept_ganan']}); neto "
                      f"{x['neto']:+d}")
    return out


def pesos_lineal(mod, P: int, beta_base, nom_p: str, imprimir: bool = True
                 ) -> dict:
    """Pesos del lineal por senal, tramo y posicion (en unidades del logit; el de
    en_lista con la base fija sumada), y la cabeza de «ninguno». La fila impresa
    lleva el promedio y el rango sobre las posiciones."""
    W = mod.W.detach().cpu().numpy()
    out: dict = {}
    for f, nom in enumerate(SENALES):
        fil = {}
        for t, tn in enumerate(TRAMOS):
            v = W[t * P:(t + 1) * P, f] + (beta_base[t] if nom == "en_lista" else 0.0)
            fil[tn] = [round(float(x), 4) for x in v]
        out[nom] = fil
        if imprimir:
            _fila(f"{nom_p} PESOS {nom}"
                  + (" (con la base)" if nom == "en_lista" else "") + ": "
                  + "; ".join(f"{tn} {np.mean(v):+.3f} [{min(v):+.3f},{max(v):+.3f}]"
                              for tn, v in fil.items()))
    u = mod.u.detach().cpu().numpy()
    out["ninguno_u"] = dict(zip(SENALES_FILA, (float(x) for x in u)))
    return out


def real_servido(d, sv, S) -> dict:
    """Lo que paso de verdad en lo servido (sin modelo): aceptacion real de lo que el
    borrador propuso, segun lo propuesto tuviera empujon servido o estuviera en la
    lista reconstruida, por tramo, con su n."""
    prop = d["prop"][sv].astype(np.int64)
    j, na = S["j"], d["n_acept"][sv].astype(np.int64)
    ok = d["verificada"][sv] & (prop >= 0) & (j < d["n_prop"][sv])
    acept = j < na
    ii = np.arange(len(prop))
    pi = np.maximum(prop, 0)
    emp = d["emp_serv"][sv][ii, pi] > 0
    enl = S["en"][ii, pi] > 0
    out = {}
    for t, tn in enumerate([*TRAMOS, "todos"]):
        st = ok & ((S["tramo"] == t) if tn != "todos" else True)
        x = {}
        x["todas"] = {"n": int(st.sum()), "aceptadas": int(acept[st].sum()),
                      "acierto": float(acept[st].mean()) if st.any() else None}
        s0 = st & (j == 0)
        sucp = S["X"][ii, pi, SENALES.index("suc")] > 0
        for nom, m in (("empujon_servido", emp), ("en_lista", enl),
                       ("sucesor_pos0", sucp)):
            if nom == "sucesor_pos0":
                a, b = s0 & m, s0 & ~m
                x[nom] = {"si_n": int(a.sum()), "si_acierto": float(acept[a].mean())
                          if a.any() else None, "no_n": int(b.sum()),
                          "no_acierto": float(acept[b].mean()) if b.any() else None}
                continue
            a, b = st & m, st & ~m
            x[nom] = {"si_n": int(a.sum()), "si_acierto": float(acept[a].mean())
                      if a.any() else None, "no_n": int(b.sum()),
                      "no_acierto": float(acept[b].mean()) if b.any() else None}
        out[tn] = x
        _fila(f"TASAS real servido {tn}: aceptacion por propuesta "
              f"{_fmt(x['todas']['acierto'])} ({x['todas']['aceptadas']} de "
              f"{x['todas']['n']}); sucesor en posicion 0 "
              f"{_fmt(x['sucesor_pos0']['si_acierto'])} (n "
              f"{x['sucesor_pos0']['si_n']}) contra los demas "
              f"{_fmt(x['sucesor_pos0']['no_acierto'])} (n "
              f"{x['sucesor_pos0']['no_n']})")
        _fila(f"TASAS real servido {tn}: propuestas con empujon servido "
              f"{_fmt(x['empujon_servido']['si_acierto'])} (n "
              f"{x['empujon_servido']['si_n']}) contra sin "
              f"{_fmt(x['empujon_servido']['no_acierto'])} (n "
              f"{x['empujon_servido']['no_n']}); en la lista reconstruida "
              f"{_fmt(x['en_lista']['si_acierto'])} (n {x['en_lista']['si_n']}) "
              f"contra afuera {_fmt(x['en_lista']['no_acierto'])} (n "
              f"{x['en_lista']['no_n']})")
    return out


def _fd(x) -> str:
    if not x or not x.get("n"):
        return "-"
    lo, hi = x["ic95"]
    return f"{x['dif']:+.4f} [{lo:+.4f},{hi:+.4f}]" + ("*" if lo > 0 or hi < 0
                                                       else "")


def _fmt(v) -> str:
    return "-" if v is None else f"{v:.4f}"


def guardar(modelo, ruta: pathlib.Path, extra: dict) -> None:
    from safetensors.torch import save_file

    t = {k: v.detach().float().cpu().contiguous()
         for k, v in modelo.state_dict().items()}
    save_file(t, str(ruta.with_suffix(".safetensors")))
    desc = {
        "formato": FORMATO, "tipo": modelo.tipo, "P": modelo.P,
        "oculta": modelo.oculta if modelo.tipo == "mlp" else None,
        "senales": list(SENALES), "senales_fila": list(SENALES_FILA),
        "normalizacion": NORMALIZACION, "tramos": list(TRAMOS),
        "contexto": "c = tramo * P + j", "beta_fijo": modelo.beta.tolist(),
        "beta_por": modelo.por_t or "1",
        "logit": "(s_sin + beta[tramo] * " + {"": "", "T": "T * ", "tauT":
                                              "tau * T * "}[modelo.por_t]
                 + "en_lista) / (tau * T) + g(x)",
        "senales_extra": modelo.extra,
        "g": ("sum_f W[c, f] x_f" if modelo.tipo == "lineal" else
              "relu(l1([x, onehot(tramo), onehot(j)])) @ w2"),
        "puntaje": "en el recorrido: s + beta * beta_por * en + tau * T * g(x), "
                   "con s penalizado, antes de filtros y tau",
        "ninguno": "sigmoid(b0[c] + u . senales_fila)",
        "tensores": {k: list(v.shape) for k, v in t.items()}, **extra}
    ruta.with_suffix(".json").write_text(json.dumps(desc, indent=1,
                                                    ensure_ascii=False))


def particiones(a, caps: list[str], d: dict) -> list[tuple[str, np.ndarray,
                                                           np.ndarray]]:
    """(nombre, entrenar, evaluar) por posicion; por captura (pedidos distintos)."""
    def ids(txt):
        out = []
        for x in txt.split(","):
            out.append(caps.index(x) if x in caps else int(x))
        return np.asarray(out)

    c = d["captura"]
    if a.entrenar:
        e, v = ids(a.entrenar), ids(a.evaluar)
        if set(e) & set(v):
            raise SystemExit("entrenar y evaluar comparten capturas")
        return [("dada", np.isin(c, e), np.isin(c, v))]
    p0 = c == 0
    out = [(f"{caps[0]}_a_resto", p0, ~p0), (f"resto_a_{caps[0]}", ~p0, p0)]
    if a.mitades:
        # dentro de un mismo dominio: mitad de los pedidos -> la otra mitad
        rng = np.random.default_rng(a.semilla)
        for nom, m in ((f"{caps[0]}_mitades", p0), ("resto_mitades", ~p0)):
            peds = rng.permutation(np.unique(d["pedido"][m]))
            e = m & np.isin(d["pedido"], peds[:len(peds) // 2])
            out.append((nom, e, m & ~e))
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("conjunto", help="conjunto.npz de corrector_datos")
    ap.add_argument("--nombre", default="corrector")
    ap.add_argument("--dispositivo", default="cpu", choices=("cpu", "cuda"))
    ap.add_argument("--modelos", default="lineal,mlp")
    ap.add_argument("--beta", default=",".join(str(x) for x in BETA),
                    help="empujon fijo por tramo (pensamiento,respuesta,herramienta)")
    ap.add_argument("--inicios", default="cero,beta_T",
                    help="bases fijas de los entrenados, de 'cero', 'beta' (el "
                         "empujon --beta), 'beta_T' (el empujon por la T de la fila) y "
                         "'beta_tauT' (por tau T: beta en log q)")
    ap.add_argument("--perdidas", default="ce,acept",
                    help=f"perdidas a entrenar, de {', '.join(PERDIDAS)}")
    ap.add_argument("--lambda-ce", type=float, default=0.1,
                    help="peso de la entropia cruzada en la perdida 'mezcla'")
    ap.add_argument("--rechazos", default="1",
                    help="por cada valor, entrenar con los rechazos recuperables: "
                         "'solo' (solo ellos) o un peso (3, 10) en esas filas; "
                         "'1' = normal")
    ap.add_argument("--rechazos-modelos", default="lineal",
                    help="modelos que se entrenan con --rechazos")
    ap.add_argument("--rechazos-perdida", default="acept", choices=PERDIDAS)
    ap.add_argument("--por-posicion-perdidas", default="",
                    help="perdidas con capa propia para la posicion 0 y otra para "
                         "el resto (variante _p0), p. ej. 'pasos'")
    ap.add_argument("--por-posicion-cortes", default="0",
                    help="posiciones con capa propia, separadas por coma; varias "
                         "particiones con / (p. ej. '0/0,1,2'); el resto comparte "
                         "una; con :b al final el resto va con la base fija y con :u "
                         "con la capa unica (p. ej. '1,2:bu' da _p12b y _p12u); "
                         "con todas las posiciones la variante se llama _p0a6")
    ap.add_argument("--por-posicion-cadena", default="no",
                    help="'no', 'si' o 'no,si': con si, cada capa "
                         "arranca de la anterior ya entrenada (sufijo _cad)")
    ap.add_argument("--por-posicion-modelos", default="mlp")
    ap.add_argument("--anterior", action="store_true",
                    help="agrega variantes _ant con las senales de confianza de la "
                         "posicion anterior (SENALES_ANTERIOR) y la fila "
                         "TERCIL ANTERIOR")
    ap.add_argument("--anterior-modelos", default="mlp")
    ap.add_argument("--anterior-versiones", default="ant",
                    help="con --anterior: ant (confianza de j - 1 y par), conf (solo "
                         "la confianza, _conf), par (solo el termino de par, _par)")
    ap.add_argument("--anterior-cortes", default="0,1,2",
                    help="cortes de --por-posicion-cortes que tambien van con _ant")
    ap.add_argument("--por-j", action="store_true",
                    help="diferencias y error de valor tambien por cada posicion j")
    ap.add_argument("--con-orden", action="store_true",
                    help="imprime al final las filas GANADOS y PUESTOS")
    ap.add_argument("--solo-particiones", default="",
                    help="indices de las particiones a correr (p. ej. '0,1')")
    ap.add_argument("--sin-terminos", action="store_true",
                    help="sin las filas TERMINOS y P QWEN (ahorra tiempo)")
    ap.add_argument("--llenar", default="", choices=("", "lineal", "mlp"),
                    help="variantes llenar y llenar_suave con ese modelo para pi y v"
                         " (vacio: no)")
    ap.add_argument("--apilada", default="", choices=("", "lineal", "mlp"),
                    help="corrector apilado de dos etapas y dos vueltas con ese modelo"
                         " (vacio: no)")
    ap.add_argument("--apilada-inicio", default="",
                    help="base de la apilada (por defecto la primera de --inicios)")
    ap.add_argument("--apilada-prediccion", default="kl", choices=("kl", "ce"),
                    help="perdida de la capa que predice")
    ap.add_argument("--sin-mitades", dest="mitades", action="store_false",
                    help="sin las particiones mitad -> mitad dentro de cada dominio")
    ap.add_argument("--entrenar", default=None, help="capturas (nombre o indice)")
    ap.add_argument("--evaluar", default=None)
    ap.add_argument("--con-texto", action="store_true",
                    help="entrenar tambien con las posiciones mas alla del rechazo")
    ap.add_argument("--incluir-inexactos", action="store_true")
    ap.add_argument("--pasos", type=int, default=500)
    ap.add_argument("--lote", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--oculta", type=int, default=16)
    ap.add_argument("--ocultas", default="",
                    help="tamanos del mlp a entrenar, p. ej. 16,64,256,64-64 (64-64: "
                         "dos capas ocultas); los distintos de --oculta llevan _oN y "
                         "se comparan contra el de --oculta")
    ap.add_argument("--sin-base-sola", action="store_true",
                    help="con --anterior, no entrena la version sin senales extra")
    ap.add_argument("--juez-entrenamiento", type=int, default=0,
                    help="N pedidos fijos del entrenamiento donde se mide tambien el "
                         "juez (sobreajuste: juez en entrenamiento contra no vistos)")
    ap.add_argument("--fraccion-pedidos", type=float, default=1.0,
                    help="entrena con esta fraccion de los pedidos de entrenamiento "
                         "(subconjuntos anidados por la semilla)")
    ap.add_argument("--curva", default="",
                    help="fracciones de pedidos de entrenamiento ('' sin curva)")
    ap.add_argument("--curva-puntos", default="0,300,1000")
    ap.add_argument("--curva-modelo", default="lineal")
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--hilos", type=int, default=None)
    a = ap.parse_args(argv)
    if a.entrenar is not None and a.evaluar is None:
        raise SystemExit("--entrenar pide --evaluar")
    import torch

    if a.hilos:
        torch.set_num_threads(a.hilos)
    if a.dispositivo == "cuda" and not torch.cuda.is_available():
        raise SystemExit("sin cuda")
    t0 = time.time()
    ruta = pathlib.Path(a.conjunto)
    caps = json.loads((ruta.parent / "resumen.json").read_text())["capturas"]
    d = dict(np.load(ruta))
    d["_P"] = int(d["j"].max()) + 1
    P = d["_P"]
    C = NT * P
    beta = [float(x) for x in a.beta.split(",")]
    if len(beta) != NT:
        raise SystemExit(f"--beta: van {NT} valores")
    inicios = [x for x in a.inicios.split(",") if x]
    perdidas = [x for x in a.perdidas.split(",") if x]
    for x in inicios:
        if x not in ESCALA:
            raise SystemExit(f"--inicios: {x}?")
    for x in perdidas:
        if x not in PERDIDAS and not x.startswith("cuantil"):
            raise SystemExit(f"--perdidas: {x}?")
    sal = ruta.parent / "entrenos" / a.nombre
    sal.mkdir(parents=True, exist_ok=True)
    informe: dict = {"conjunto": str(ruta), "capturas": caps, "args": vars(a),
                     "P": P, "particiones": {}}
    validas = np.ones(len(d["y"]), bool) if a.incluir_inexactos else d["exacto"]
    # la lista reconstruida contra el empujon servido (capturas con memoria)
    con_mem = (d["emp_serv"] != 0).any(-1)
    if con_mem.any():
        caps_mem = np.unique(d["captura"][con_mem])
        s_ = np.isin(d["captura"], caps_mem) & d["verificada"]
        e, w = d["en_lista"][s_], d["emp_serv"][s_] > 0
        informe["lista_contra_servida"] = {
            "candidatos": int(e.size), "en_las_dos": float((e & w).mean()),
            "solo_reconstruida": float((e & ~w).mean()),
            "solo_servida": float((~e & w).mean())}
        _fila(f"lista reconstruida contra empujon servido: "
              f"{informe['lista_contra_servida']}")
    informe["temperaturas"] = {}
    for ic, cap in enumerate(caps):
        for it, tn in enumerate(TRAMOS):
            m = (d["captura"] == ic) & (d["tramo"] == it)
            if not m.any():
                continue
            vals, n = np.unique(np.round(d["temp"][m], 3), return_counts=True)
            taus = np.unique(np.round(d["tau"][m], 3))
            informe["temperaturas"][f"{cap}/{tn}"] = {
                "temp": {f"{v:g}": int(c) for v, c in zip(vals, n)},
                "tau": [float(x) for x in taus]}
            _fila(f"TEMPERATURA {cap} {tn}: " + ", ".join(
                f"T {v:g} n {c}" for v, c in zip(vals, n))
                + f"; tau {', '.join(f'{x:g}' for x in taus)}")
    # p del Qwen4 registrada: en que fraccion de las posiciones verificadas estan
    # los 16 completos
    informe["p_registrada"] = {}
    fin = ~np.isnan(d["cand_lp"])
    for ic, cap in enumerate(caps):
        for it, tn in enumerate(TRAMOS):
            m = (d["captura"] == ic) & (d["tramo"] == it) & d["verificada"]
            if not m.any():
                continue
            x = {"n": int(m.sum()), "completa": float(fin[m].all(-1).mean()),
                 "alguna": float(fin[m].any(-1).mean())}
            informe["p_registrada"][f"{cap}/{tn}"] = x
            _fila(f"P REGISTRADA {cap} {tn}: {x['n']} verificadas; los 16 "
                  f"completos {x['completa']:.4f}, alguno {x['alguna']:.4f}")
    if not a.sin_terminos:
        informe["terminos"] = terminos(d, caps, validas, P)
        informe["p_qwen"] = p_qwen(d, caps, validas, P)
    Xa = None
    if a.anterior:
        Xa = senales_anterior(d)
        informe["tercil_anterior"] = tercil_anterior(d, caps, validas, Xa)
        informe["sucesor"] = sucesor_emitidas(d, caps, validas, P)
    if a.por_j:
        GRUPOS_POS.update({f"j{i}": (i, i) for i in range(P)})
    elegidas = {int(x) for x in a.solo_particiones.split(",") if x}
    for ip, (nom_p, m_e, m_v) in enumerate(particiones(a, caps, d)):
        if elegidas and ip not in elegidas:
            continue
        todas_e = m_e & validas
        m_e = m_e & validas & (d["verificada"] | a.con_texto)
        m_v = m_v & validas
        se, sv = np.flatnonzero(m_e), np.flatnonzero(m_v)
        if a.fraccion_pedidos < 1 and len(se):
            # subconjuntos anidados: la misma permutacion para toda fraccion
            peds = np.random.default_rng(a.semilla).permutation(
                np.unique(d["pedido"][se]))
            tom = peds[:max(1, int(round(a.fraccion_pedidos * len(peds))))]
            se = se[np.isin(d["pedido"][se], tom)]
        if not len(se) or not len(sv):
            _fila(f"{nom_p}: sin filas (entrenar {len(se)}, evaluar {len(sv)})")
            continue
        Se, Sv = senales(d, se), senales(d, sv)
        b0 = tasa_ninguno(d["y"][se].astype(np.int64), Se["ctx"], C)
        Te = _tensores(Se, d["y"][se], a.dispositivo)
        Tv = _tensores(Sv, d["y"][sv], a.dispositivo)
        pe, pv = len(np.unique(d["pedido"][se])), len(np.unique(d["pedido"][sv]))
        _fila(f"{nom_p}: entrenar {len(se)} posiciones ({pe} pedidos), evaluar "
              f"{len(sv)} ({pv} pedidos)")
        rep: dict = {"entrenar": int(len(se)), "evaluar": int(len(sv))}
        pn_base = 1.0 / (1.0 + np.exp(-b0[Sv["ctx"]]))
        en_v = Sv["en"]
        bt = np.asarray(beta, np.float32)[Sv["tramo"]][:, None]
        variantes = {"sin": (Sv["s"], pn_base), "beta": (Sv["s"] + bt * en_v, pn_base)}
        # beta por T: el empujon parejo en log q (beta / tau), no beta / (tau T)
        tv = d["temp"][sv].astype(np.float32)[:, None]
        variantes["beta_T"] = (Sv["s"] + bt * tv * en_v, pn_base)
        # beta por tau T: el empujon igual a beta en log q en todas las filas
        variantes["beta_tauT"] = (Sv["s"] + bt * Sv["esc"][:, None] * en_v, pn_base)
        if (d["emp_serv"][sv] != 0).any():
            variantes["servido"] = (Sv["s"] + d["emp_serv"][sv], pn_base)
        # sin entrenar, el corrector tiene que dar exactamente su base fija
        rep["inicial_menos_base_max"] = {}
        for ib in ("beta", "beta_T", "beta_tauT"):
            pt = ESCALA[ib]
            ini = crear("lineal", P, beta, a.oculta, b0, a.semilla, a.dispositivo,
                        pt)
            dl0, _ = predecir(ini, Tv)
            dif0 = float(np.abs(Sv["s"] + dl0 - variantes[ib][0]).max())
            _fila(f"{nom_p}: inicial - {ib}, max |diferencia| {dif0:.3g} "
                  + ("ok" if dif0 < 1e-5 else "MAL"))
            rep["inicial_menos_base_max"][ib] = dif0
        rep["lineal_pesos"] = {}
        entrenados = []
        # rechazos recuperables del entrenamiento: el correcto estaba entre los 16
        rec_e = torch.from_numpy(recuperables(d, se, Se["j"])).to(a.dispositivo)
        # valor de cada posicion (ecuacion de tokens por paso) con las a_j reales del
        # entrenamiento, para la perdida «pasos»
        wpos = tabla_valor(d, se, P)
        wpos_t = torch.from_numpy(wpos.astype(np.float32)).to(a.dispositivo)
        rep["valor_posicion"] = {tn: [float(x) for x in wpos[it]]
                                 for it, tn in enumerate(TRAMOS)}
        _fila(f"{nom_p} valor por posicion (entrenamiento): " + "; ".join(
            f"{tn} " + " ".join(f"{x:.2f}" for x in wpos[it])
            for it, tn in enumerate(TRAMOS)))
        configs = [(t_, p_, i_, "1") for t_ in a.modelos.split(",") if t_
                   for p_ in perdidas for i_ in inicios]
        configs += [(t_, a.rechazos_perdida, i_, r_)
                    for t_ in a.rechazos_modelos.split(",") if t_
                    for i_ in inicios for r_ in a.rechazos.split(",")
                    if r_ and r_ != "1"]
        versiones = [("", Te, Tv, 0)]
        for que in (a.anterior_versiones.split(",") if a.anterior else []):
            xe = _extra_anterior(d, Xa, se, que)
            xv = _extra_anterior(d, Xa, sv, que)
            if not xe.shape[-1]:
                _fila(f"{nom_p} _{que}: sin senales")
                continue
            versiones.append(("_" + que.replace("+", "_"), _con_extra(Te, xe),
                              _con_extra(Tv, xv), xe.shape[-1]))
        if a.anterior and a.sin_base_sola:
            versiones = [v for v in versiones if v[0]]
        ocultas = [(x, tuple(int(c) for c in x.split("-")))
                   for x in (a.ocultas or str(a.oculta)).split(",") if x]
        # juez en pedidos fijos del entrenamiento (sobreajuste)
        jz = None
        if a.juez_entrenamiento:
            jz = juez_entrenamiento_prep(
                a, d, se, todas_e, beta, Xa,
                [q for q in a.anterior_versiones.split(",") if q] if a.anterior
                else [])
            rep["sobreajuste"] = {}
        ref16: dict = {}
        for (suf, Teu, Tvu, ext), (tipo, per, ini_, rch), (otxt, oc) in \
                itertools.product(versiones, configs, ocultas):
            if suf and (rch != "1" or tipo not in a.anterior_modelos.split(",")):
                continue
            if tipo != "mlp" and otxt != ocultas[0][0]:
                continue
            suf_o = ("" if tipo != "mlp" or otxt == str(a.oculta)
                     else "_o" + otxt.replace("-", "x"))
            nom = f"{tipo}_{per}_{ini_}" + ("" if rch == "1" else
                                            f"_r{rch}") + suf + suf_o
            if len(ocultas) > 1:
                ref16[nom] = f"mlp_{per}_{ini_}" + suf
            if rch == "solo":
                Tt = _tomar(Teu, rec_e.nonzero()[:, 0])
            else:
                Tt = dict(Teu)
                Tt["peso"] = 1.0 + (float(rch) - 1.0) * rec_e.float()
            if per == "pasos":
                Tt = dict(Tt)
                Tt["peso"] = Tt.get("peso", 1.0) * wpos_t[Tt["tramo"], Tt["j"]]
            bb = [0.0] * NT if ini_ == "cero" else beta
            mod = crear(tipo, P, bb, oc, b0, a.semilla, a.dispositivo,
                        ESCALA[ini_], ext)
            t1 = time.time()
            hist = entrenar(mod, Tt, a.pasos, a.lote, a.lr, a.semilla,
                            tipo=per, lam=a.lambda_ce)
            dl, pn = predecir(mod, Tvu)
            variantes[nom] = (Sv["s"] + dl, pn)
            if jz is not None:
                rep["sobreajuste"][nom] = juez_entrenamiento_de(d, jz, mod, suf)
            entrenados.append(nom)
            guardar(mod, sal / f"{nom_p}_{nom}", {
                "particion": nom_p, "inicio": ini_, "perdida": per,
                "lambda_ce": a.lambda_ce, "pasos": a.pasos, "lote": a.lote,
                "lr": a.lr, "conjunto": str(ruta),
                "perdida_cada_100": hist})
            _fila(f"{nom_p} {nom}: {a.pasos} pasos en "
                  f"{time.time() - t1:.0f} s; perdida "
                  f"{hist[0] if hist else '-'} -> "
                  f"{hist[-1] if hist else '-'}")
            if tipo == "lineal":
                # en_lista con la base sumada: en log q es exacto con
                # beta_T y tau = 1 (beta * T / (tau T)); con beta, solo
                # a tau T = 1
                rep["lineal_pesos"][nom] = pesos_lineal(
                    mod, P, bb, f"{nom_p} {nom}",
                    imprimir=per == "acept" and rch == "1")
        # capas propias por posicion (``--por-posicion-cortes``): ver ayuda
        je = Te["j"]
        for tipo in [x for x in a.por_posicion_modelos.split(",") if x]:
            for per in [x for x in a.por_posicion_perdidas.split(",") if x]:
                for corte, (suf, Teu, Tvu, ext), cad in itertools.product(
                        [c for c in a.por_posicion_cortes.split("/") if c],
                        versiones,
                        [c == "si" for c in a.por_posicion_cadena.split(",")]):
                    if suf and (corte not in a.anterior_cortes.split("/")
                                or tipo not in a.anterior_modelos.split(",")):
                        continue
                    pos_txt, _, restos = corte.partition(":")
                    cs = sorted(int(x) for x in pos_txt.split(","))
                    resto = [i for i in range(P) if i not in cs]
                    grupos = [(c, c) for c in cs]
                    if not restos and resto:
                        grupos.append((resto[0], resto[-1]))
                    pn_ = ("p0a6" if cs == list(range(P))
                           else "p" + "".join(map(str, cs)))
                    for ini_ in inicios:
                        bb = [0.0] * NT if ini_ == "cero" else beta
                        t1 = time.time()
                        dl = np.zeros_like(Sv["s"])
                        pn = np.zeros(len(Sv["s"]), np.float32)
                        cuantas = []
                        previo = None
                        for lo, hi in grupos:
                            parte = (je >= lo) & (je <= hi)
                            cuantas.append(int(parte.sum()))
                            Tt = _tomar(Teu, parte.nonzero()[:, 0])
                            if per == "pasos":
                                Tt["peso"] = wpos_t[Tt["tramo"], Tt["j"]]
                            mod = crear(tipo, P, bb, a.oculta, b0, a.semilla,
                                        a.dispositivo, ESCALA[ini_], ext)
                            if cad and previo is not None:
                                # en cadena: la capa de j arranca de la anterior
                                mod.load_state_dict(previo)
                            if len(Tt["y"]):
                                entrenar(mod, Tt, a.pasos, a.lote, a.lr, a.semilla,
                                         tipo=per, lam=a.lambda_ce)
                            previo = {kk: vv.detach().clone()
                                      for kk, vv in mod.state_dict().items()}
                            d_, p_ = predecir(mod, Tvu)
                            v_ = (Sv["j"] >= lo) & (Sv["j"] <= hi)
                            dl[v_], pn[v_] = d_[v_], p_[v_]
                        nom0 = f"{tipo}_{per}_{ini_}_{pn_}"
                        cola = ("_cad" if cad else "") + suf
                        unica = f"{tipo}_{per}_{ini_}" + suf
                        r_ = np.isin(Sv["j"], resto)
                        salidas = {}
                        if not restos:
                            salidas[nom0 + cola] = (Sv["s"] + dl, pn)
                        for r in restos:
                            # resto de las posiciones: b = base fija, u = la capa
                            # unica del mismo modelo, perdida y senales
                            ref = ini_ if r == "b" else unica
                            if ref not in variantes:
                                _fila(f"{nom_p} {nom0}{r}{cola}: falta {ref}")
                                continue
                            sp_r, pn_r = variantes[ref]
                            salidas[nom0 + r + cola] = (
                                np.where(r_[:, None], sp_r, Sv["s"] + dl),
                                np.where(r_, pn_r, pn))
                        variantes.update(salidas)
                        txt_c = ", ".join(
                            f"j {lo}" + (f"-{hi}" if hi > lo else "") + f" {n}"
                            for (lo, hi), n in zip(grupos, cuantas))
                        for nom in salidas:
                            rep.setdefault("por_posicion", {})[nom] = {
                                f"{lo}-{hi}": n
                                for (lo, hi), n in zip(grupos, cuantas)}
                            _fila(f"{nom_p} {nom}: {len(grupos)} capas de {a.pasos} "
                                  f"pasos en {time.time() - t1:.0f} s; posiciones "
                                  f"de entrenamiento por capa {txt_c}")
        if a.llenar:
            rep["llenar"] = variantes_llenar(a, Te, Tv, Sv, b0, P, beta, inicios[0],
                                             nom_p, variantes, pn_base)
        if a.apilada:
            ini_ = a.apilada_inicio or inicios[0]
            rep["apilada"] = apilada(a, d, se, Te, Tv, Sv, b0, P, beta, ini_, nom_p,
                                     variantes)
        Ms = {k: metricas(d, sv, Sv, sp, pn) for k, (sp, pn) in variantes.items()}
        rep["variantes"] = {}
        if "prop" in d:
            rep["real_servido"] = real_servido(d, sv, Sv)
        refs = {"sin": (), "beta": ("sin",), "beta_T": ("sin", "beta"),
                "beta_tauT": ("sin", "beta"), "servido": ("sin",)}
        for k in variantes:
            if k.startswith("apilada2_"):
                refs[k] = ("sin", "beta", "beta_T", "beta_tauT",
                           "apilada1_" + k[len("apilada2_"):])
            elif k not in refs and "_acept_" not in k:
                # contra el modelo acept del mismo tipo y base, si esta
                base = base_de(k)
                ra = f"{k.split('_', 1)[0]}_acept_{base}"
                if base and ra in variantes:
                    refs[k] = ("sin", "beta", "beta_T", "beta_tauT", ra)
        for k, r16 in ref16.items():
            if r16 != k and r16 in variantes:
                refs[k] = (*refs.get(k, ("sin", "beta", "beta_T", "beta_tauT")),
                           r16)
        for k in variantes:
            extra = refs_capas(k, variantes)
            if extra:
                refs[k] = tuple(dict.fromkeys(
                    (*refs.get(k, ("sin", "beta", "beta_T", "beta_tauT")),
                     *extra)))
        for k, M in Ms.items():
            r = None
            for rn in refs.get(k, ("sin", "beta", "beta_T", "beta_tauT")):
                rr = resumen_variante(d, sv, Sv, M, Ms[rn], rn)
                if r is None:
                    r = rr
                    continue
                for tn in r:
                    r[tn].update({kk: vv for kk, vv in rr[tn].items()
                                  if kk.endswith(f"_menos_{rn}")})
            if r is None:
                r = resumen_variante(d, sv, Sv, M, None, "sin")
            rep["variantes"][k] = r
        if jz is not None:
            filas_sobreajuste(rep, jz, nom_p)
        rep["valor"] = prediccion_valor(d, sv, Sv, variantes, nom_p, a.por_j)
        rep["primero"] = primero(d, sv, Sv, variantes, nom_p, P)
        for k, r in rep["variantes"].items():
            for tn, x in r.items():
                _fila(f"{nom_p} {k} {tn}: {x['posiciones']} pos; nll16 "
                      f"{_fmt(x['nll16'])} nll17 {_fmt(x['nll17'])}; lista q "
                      f"{_fmt(x['lista_q'])} real {_fmt(x['lista_real'])} ece "
                      f"{_fmt(x['lista_ece'])}; acept0 {_fmt(x['acept0'])}; juez "
                      f"{_fmt(x['el_juez'])} ({x['filas_juez']} filas)"
                      + "".join(f"; {kk.replace('_menos_', '-')} {_fd(vv)}"
                                for kk, vv in x.items() if "_menos_" in kk))
        for k, r in rep["variantes"].items():
            for tn, x in r.items():
                t_ = x["tasas"]
                _fila(f"{nom_p} TASAS {k} {tn}: aceptacion por propuesta esperada "
                      f"{_fmt(t_['acept_por_propuesta'])} (n "
                      f"{t_['posiciones_con_p']}); aciertos por token de lo propuesto, "
                      f"empujadas {_fmt(t_['acierto_empujadas'])} (n "
                      f"{t_['propuestas_empujadas']:.0f}) contra no empujadas "
                      f"{_fmt(t_['acierto_no_empujadas'])} (n "
                      f"{t_['propuestas_no_empujadas']:.0f}) en "
                      f"{t_['posiciones_con_p']} posiciones; correcto en la lista y en "
                      f"puestos 9-16: q {_fmt(t_['bajos_q'])}, q filtrada "
                      f"{_fmt(t_['bajos_q_filtrada'])} (n {t_['bajos_en_lista_n']})")
        if a.con_orden:
            rep["ganados"] = ganados_perdidos(d, sv, Sv, Ms, nom_p)
            rep["puestos"] = puestos(d, sv, Sv, {
                k: M for k, M in Ms.items()
                if k in ("sin", "beta", "beta_T", "beta_tauT")
                or "_acept_" in k}, nom_p)
        if a.curva:
            rep["curva"] = curva(a, d, se, Se, Tv, sv, b0, P, beta, nom_p)
        informe["particiones"][nom_p] = rep
    informe["segundos"] = time.time() - t0
    (sal / "informe.json").write_text(json.dumps(informe, indent=1,
                                                 ensure_ascii=False, default=float))
    _fila(f"salida {sal} ({informe['segundos']:.0f} s)")


def curva(a, d, se, Se, Tv, sv, b0, P, beta, nom_p) -> dict:
    """nll16 en los pedidos no vistos por fraccion de pedidos de entrenamiento y
    pasos, partiendo de cero y del empujon (subconjuntos anidados, misma semilla)."""
    import torch

    fr = [float(x) for x in a.curva.split(",") if x]
    pts = sorted({int(x) for x in a.curva_puntos.split(",") if x} | {0})
    pasos = max(pts)
    peds = np.unique(d["pedido"][se])
    rng = np.random.default_rng(a.semilla)
    orden = rng.permutation(peds)
    yv = d["y"][sv].astype(np.int64)
    dentro = yv < NINGUNO
    ver = d["verificada"][sv]
    out: dict = {}
    for f in fr:
        tom = orden[:max(1, int(round(f * len(peds))))]
        sub = np.isin(d["pedido"][se], tom)
        Ts = _tensores({k: v[sub] for k, v in Se.items()}, d["y"][se][sub],
                       a.dispositivo)
        # nll de entrenamiento: hasta 100 mil posiciones fijas del mismo subconjunto
        im = np.flatnonzero(sub)
        im = np.sort(rng.choice(im, min(len(im), 100_000), replace=False))
        ym = d["y"][se][im].astype(np.int64)
        Tm = _tensores({k: v[im] for k, v in Se.items()}, ym, a.dispositivo)
        for inicio, bb in (("cero", [0.0] * NT), ("beta", beta)):
            mod = crear(a.curva_modelo, P, bb, a.oculta, b0, a.semilla, a.dispositivo)
            vals: dict = {}

            vals_e: dict = {}

            def al_punto(p, mod=mod, vals=vals, vals_e=vals_e, Tm=Tm, ym=ym):
                dl, _ = predecir(mod, Tv)
                n = _nll16(Tv["s"].cpu().numpy() + dl, Tv["esc"].cpu().numpy(), yv)
                vals[p] = float(np.nanmean(n[dentro & ver]))
                dle, _ = predecir(mod, Tm)
                ne = _nll16(Tm["s"].cpu().numpy() + dle, Tm["esc"].cpu().numpy(), ym)
                vals_e[p] = float(np.nanmean(ne))

            entrenar(mod, Ts, pasos, a.lote, a.lr, a.semilla, pts, al_punto)
            clave = f"{f:g}/{inicio}"
            out[clave] = {"pedidos": int(len(tom)), "posiciones": int(sub.sum()),
                          "nll16_por_paso": vals, "nll16_entrenamiento": vals_e}
            _fila(f"{nom_p} curva fraccion {f:g} desde {inicio}: {len(tom)} pedidos, "
                  f"{int(sub.sum())} pos; nll16 no vistos " + ", ".join(
                      f"paso {p} {v:.4f}" for p, v in vals.items())
                  + "; entrenamiento " + ", ".join(
                      f"paso {p} {v:.4f}" for p, v in vals_e.items()))
        del Ts, Tm
        if a.dispositivo == "cuda":
            torch.cuda.empty_cache()
    return out


if __name__ == "__main__":
    main()
