"""Senales candidatas nuevas de la capa correctora, desde la captura (fuera de linea).

Por (posicion verificada, candidato k), de forma causal: solo con las filas
ANTERIORES del mismo pedido (por paso del engine; ni la fila misma, ni el futuro, ni
otros pedidos) y sin usar el puesto entre los 16. ``prev`` es el token anterior a
la posicion en el texto emitido (j >= 1: lo emitido en j - 1 del mismo paso; j = 0:
el ultimo emitido de la fila anterior del pedido, si la cadena de pasos no tiene
hueco; si no, sin prev).

* N1, clave (prev, k), sobre las posiciones verificadas anteriores del pedido con
  ese prev y k entre los 16: media de p, media de p - q0 y log(1 + veces).
* N2, lo mismo con clave k sola.
* N3, rechazos: veces que el recorrido propuso k (el token elegido en j) y se
  rechazo (j = ns - 1 con ns <= nb) y veces que se acepto; con el mismo prev y con
  cualquiera (log(1 + veces)).
* N4, reemplazo: en un rechazo tras prev, el token que emitio el Qwen4 en su lugar;
  indicador de que k fue ese reemplazo antes con el mismo prev y log(1 + veces).
* N5, la cola del paso anterior del pedido (pasos seguidos): la p del Qwen4 en la
  posicion descartada del mismo lugar del texto (ns_anterior + j) para el mismo k,
  si k estaba entre sus 16 y la log p no es NaN (-inf: p 0); e indicador de
  presencia.

El orden de las columnas es ``NUEVAS``; ``GRUPOS_N`` las agrupa.
"""

from __future__ import annotations

import numpy as np

NUEVAS = ("n1_p", "n1_pq", "n1_n", "n2_p", "n2_pq", "n2_n",
          "n3_rech_prev", "n3_acep_prev", "n3_rech", "n3_acep",
          "n4_si", "n4_n", "n5_p", "n5_si")
GRUPOS_N = {"N1": (0, 1, 2), "N2": (3, 4, 5), "N3": (6, 7, 8, 9), "N4": (10, 11),
            "N5": (12, 13)}
# una senal activa: alguna columna de conteo o indicador del grupo distinta de 0
ACTIVA_N = {"N1": (2,), "N2": (5,), "N3": (6, 7, 8, 9), "N4": (10,), "N5": (13,)}


def senales_nuevas(d: dict, fila: np.ndarray, j: np.ndarray, p: np.ndarray,
                   q0: np.ndarray, grupo_vivo: int = 0) -> np.ndarray:
    """[M, 16, len(NUEVAS)] float32 para las posiciones (``fila``, ``j``) de ``d``
    (los arreglos de ``juntar``: ``meta``, ``cand``, ``idx``, ``emit``, ``lp``,
    ``orden``), con su p y q0 [M, 16] (la p de las posiciones, 0 en los ids
    repetidos)."""
    m = d["meta"]
    P_ = d["cand"].shape[1]
    K_ = d["cand"].shape[2]
    M = len(fila)
    out = np.zeros((M, K_, len(NUEVAS)), np.float32)
    if not M:
        return out
    ns = m["ns"].astype(np.int64)
    nb = np.minimum(m["nb"].astype(np.int64), P_)
    cand = d["cand"].astype(np.int64)
    idx = d["idx"].astype(np.int64)
    eleg = np.where(idx >= 0, np.take_along_axis(cand, np.maximum(idx, 0)[..., None],
                                                 2)[..., 0], -1)
    emit = d["emit"].astype(np.int64)
    lp = d["lp"]
    # las posiciones de cada fila
    por_fila: dict[int, list[int]] = {}
    for i, f in enumerate(np.asarray(fila).tolist()):
        por_fila.setdefault(f, []).append(i)
    jpos = np.asarray(j, np.int64)
    vivas = (m["grupo"] == grupo_vivo) & (m["pedido"] >= 0)
    for ped in np.unique(m["pedido"][vivas]):
        filas = np.flatnonzero(vivas & (m["pedido"] == ped))
        filas = filas[np.lexsort((d["orden"][filas], m["paso"][filas]))]
        s1: dict = {}      # (prev, k) -> [suma p, suma p - q0, veces]
        s2: dict = {}      # k -> idem
        rp: dict = {}      # (prev, k) -> [rechazos, aceptados]
        rk: dict = {}      # k -> idem
        rem: dict = {}     # (prev, k) -> veces que k fue el reemplazo tras prev
        ultimo = None      # el ultimo token emitido por la fila anterior
        anterior = -1      # la fila anterior del pedido
        for f in filas.tolist():
            seguida = anterior >= 0 and m["paso"][f] == m["paso"][anterior] + 1
            lim = int(min(ns[f], nb[f]))

            def prev_de(jj: int, f=f, ultimo=ultimo, seguida=seguida) -> int | None:
                if jj >= 1:
                    return int(emit[f, jj - 1])
                return ultimo if seguida else None

            # 1) las senales de las posiciones de esta fila, con lo anterior
            for i in por_fila.get(f, ()):
                jj = int(jpos[i])
                pv = prev_de(jj)
                fila_cola = (anterior if seguida and ns[anterior] + jj
                             < nb[anterior] else -1)
                for c in range(K_):
                    k = int(cand[f, jj, c])
                    o = out[i, c]
                    if pv is not None:
                        v = s1.get((pv, k))
                        if v:
                            o[0], o[1], o[2] = v[0] / v[2], v[1] / v[2], np.log1p(v[2])
                        v = rp.get((pv, k))
                        if v:
                            o[6], o[7] = np.log1p(v[0]), np.log1p(v[1])
                        v = rem.get((pv, k))
                        if v:
                            o[10], o[11] = 1.0, np.log1p(v)
                    v = s2.get(k)
                    if v:
                        o[3], o[4], o[5] = v[0] / v[2], v[1] / v[2], np.log1p(v[2])
                    v = rk.get(k)
                    if v:
                        o[8], o[9] = np.log1p(v[0]), np.log1p(v[1])
                    if fila_cola >= 0:
                        jt = int(ns[fila_cola]) + jj
                        hit = np.flatnonzero(cand[fila_cola, jt] == k)
                        if len(hit):
                            lv = float(lp[fila_cola, jt, hit[0]])
                            if not np.isnan(lv):
                                o[12], o[13] = np.exp(lv), 1.0
            # 2) lo de esta fila entra a lo acumulado (para las filas siguientes)
            for i in por_fila.get(f, ()):
                jj = int(jpos[i])
                pv = prev_de(jj)
                vistos = set()
                for c in range(K_):
                    k = int(cand[f, jj, c])
                    if k in vistos:
                        continue
                    vistos.add(k)
                    pp, dq = float(p[i, c]), float(p[i, c] - q0[i, c])
                    for dic, key in ((s1, (pv, k)), (s2, k)):
                        if dic is s1 and pv is None:
                            continue
                        v = dic.setdefault(key, [0.0, 0.0, 0])
                        v[0] += pp
                        v[1] += dq
                        v[2] += 1
            for jj in range(lim):
                tok = int(eleg[f, jj])
                if tok < 0:
                    continue
                pv = prev_de(jj)
                rech = jj == ns[f] - 1 and ns[f] <= nb[f]
                for dic, key in ((rp, (pv, tok)), (rk, tok)):
                    if dic is rp and pv is None:
                        continue
                    v = dic.setdefault(key, [0, 0])
                    v[0 if rech else 1] += 1
                if rech and pv is not None:
                    key = (pv, int(emit[f, jj]))
                    rem[key] = rem.get(key, 0) + 1
            if ns[f] > 0:
                ultimo = int(emit[f, ns[f] - 1])
            anterior = f
    return out
