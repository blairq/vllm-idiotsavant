"""Exactitud de la verificacion: cada fila verificada contra un paso de una fila.

    .venv/bin/python tools/idiotsavant/qwen4_looped/verif_exacta_q4.py dflash \\
        [llaves] --fondo

Dos arranques, en este orden (se avisan en el panel):

A. ``servir_q4.sh dflash`` con ``VLLM_Q4_VERIF_VOLCAR`` (vllm/idiotsavant/
   verif_volcado_q4.py): el runner V2 vuelca, por paso de verificacion, posicion, token,
   ``padre`` y el top-64 de logprobs de TODAS las filas (las rechazadas tambien), antes
   del rejection sampler. Se generan ``--tokens`` (96) tokens greedy por ventana, de a
   un pedido; los archivos nuevos despues de cada pedido son de esa ventana.
B. ``servir_q4.sh base`` con las mismas llaves y ``--enable-trace-replay``: por cada
   hoja de cada paso, un pedido con prompt = la secuencia hasta la raiz del paso y el
   camino de la hoja forzado (``pedido_decode`` de pruebas_q4.py): cada fila del camino
   es un paso de decode de una fila, y su top-20 es la referencia de esa fila.

Lista y arbol con la misma cuenta: el camino de una fila son sus ancestros por ``padre``
(en lista, las filas anteriores). La raiz del paso tiene que ser el ultimo aceptado
(``tok`` = secuencia[pos]) y cada fila tiene que estar a profundidad pos - pos(raiz).

Filas del panel: ``ventanas`` (largo de cada prompt; al menos una pasa las 2.051
posiciones del indexador), ``volcado`` (pasos, filas por paso, un pedido por paso, los
dos rangos), ``eco referencia`` (generados = forzados), ``decode uno por vez`` (de
``vllm:iteration_tokens_total``), ``verif ventana N`` y ``verif resumen`` (aceptadas y
rechazadas aparte): KL(ref || verif) sobre el top-20 de la referencia
(``kl_servido_q4.kl_recortada``) y top-1 igual. ok si la KL media <= 1e-3, ninguna fila
> 0,05 y el top-1 coincide en >= 99,5 % de las filas (tolerancia propuesta, sin medir el
ruido: T filas y una fila usan distinto P en sk46 y otro orden de suma). Resultado por
fila en ``datos/t/verif/verif_CONFIG.npz``.

``--solo-vara --largos L,... --filas N --vara D,...``: solo el arranque B (con la
receta de ``--candidata`` revisada ahi); por largo, N tokens greedy y la fila
``vara largo L (D=...)``: la referencia (prefill hasta L) contra los ultimos D tokens
del prompt por decode de una fila (``por_largos``).
"""

from __future__ import annotations

import argparse
import os
import pathlib
import shutil
import sys
import time
import urllib.error

# El vllm es el del arbol desde el que se lanza (el .venv instala el principal):
# llaves_q4.revisar_vllm lo comprueba en la fila vllm.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

import candado_gpu
import kl_servido_q4
import llaves_q4
import numpy as np
from panel_q4 import Panel, al_fondo, bajar, para_archivo
from pruebas_q4 import (
    Servidor,
    levantar,
    pasos_por_tamano,
    pedido_decode,
    prompt_ids,
    ultimo_error,
)

VENTANAS = (("prosa", 1), ("codigo", 1), ("prosa", 2), ("codigo", 2))


def propias_del_arranque(arranque: str, carpeta: pathlib.Path) -> dict[str, str]:
    """Las variables de diagnostico que esta herramienta pone sola en el arranque "A"
    (el volcado de la verificacion) o "B" (ninguna: ``--enable-trace-replay`` es un
    argumento de vLLM, no una VLLM_Q4_*). Con ``--candidata`` la receta las cuenta como
    pedidas con ese valor exacto (``llaves_q4.revisar``, ``propias``)."""
    if arranque == "A":
        return {"VLLM_Q4_VERIF_VOLCAR": str(carpeta)}
    if arranque == "B":
        return {}
    raise ValueError(f"arranque {arranque!r}: A o B")
PRESUPUESTO_INDEXADOR = 2051
LARGO_MAXIMO = 131072                        # --max-model-len de servir_q4.sh
# Para la fila del plan de --largos, sin medir a largo: prefill de 10k a 8.614 tok/s
# (DECISIONES 26), mas lento a 120k; decode de base a 157 tok/s con contexto corto.
PREFILL_TOK_S, DECODE_PASOS_S = 5000, 100
TOKENS = 96
MINIMO_GENERADOS = 32
K = 20
KL_MEDIA, KL_MAX, TOP1 = 1e-3, 0.05, 0.995


class VolcadoMal(ValueError):
    pass


# --- lo que se puede probar sin la placa --------------------------------------------


def leer_volcado(rutas: list[pathlib.Path]) -> list[dict]:
    """Los pasos de un rango, en orden; corta si un paso trae mas de un pedido."""
    pasos = []
    for r in sorted(rutas):
        z = np.load(r)
        if len(z["req_ids"]) != 1:
            raise VolcadoMal(f"{r.name}: {len(z['req_ids'])} pedidos en el paso (uno)")
        pasos.append({c: z[c] for c in ("pos", "tok", "padre", "top_ids", "top_lp")})
        pasos[-1]["req"] = str(z["req_ids"][0])
    return pasos


def repartir(tandas: list[list[dict]]) -> list[list[dict]]:
    """Los pasos por pedido. ``tandas`` [w] son los pasos que aparecieron mientras
    corria la ventana w; con el planificador asincrono el ultimo paso de una ventana
    puede
    escribirse despues de que su respuesta volvio y caer en la tanda siguiente (la
    ventana 3 del 08-12: «la raiz (pos 1393) no es el ultimo aceptado», 1393 > 1296 +
    96). El pedido de la ventana w es el mas frecuente de su tanda; cada paso va a la
    ventana de su pedido."""
    from collections import Counter

    reqs = []
    for w, t in enumerate(tandas):
        if not t:
            raise VolcadoMal(f"ventana {w + 1}: sin pasos volcados")
        reqs.append(Counter(p["req"] for p in t).most_common(1)[0][0])
    if len(set(reqs)) != len(reqs):
        raise VolcadoMal(f"dos ventanas con el mismo pedido: {reqs}")
    out: list[list[dict]] = [[] for _ in tandas]
    for t in tandas:
        for p in t:
            if p["req"] not in reqs:
                raise VolcadoMal(f"paso de un pedido que no es de ninguna ventana: "
                                 f"{p['req']}")
            out[reqs.index(p["req"])].append(p)
    return out


def camino(padre: np.ndarray, i: int) -> list[int]:
    c = [i]
    while padre[c[-1]] >= 0:
        if len(c) > len(padre):
            raise VolcadoMal("padre con un ciclo")
        c.append(int(padre[c[-1]]))
    return c[::-1]


def armar_filas(pasos: list[dict], secuencia: list[int]) -> list[dict]:
    """Una entrada por fila verificada: su camino (tokens desde la raiz), p0 (posicion
    de la raiz), si quedo en la secuencia (aceptada) y su top del volcado."""
    filas = []
    p0_antes = acept_antes = None
    for n, p in enumerate(pasos):
        padre = p["padre"]
        raices = np.flatnonzero(padre < 0)
        if len(raices) != 1:
            raise VolcadoMal(f"paso {n}: {len(raices)} raices")
        p0 = int(p["pos"][raices[0]])
        if p0 >= len(secuencia):
            continue          # de sobra: despues del ultimo token devuelto (``sobra``)
        if int(p["tok"][raices[0]]) != secuencia[p0]:
            raise VolcadoMal(f"paso {n}: la raiz (pos {p0}) no es el ultimo aceptado")
        # avance desde el paso volcado anterior; los pasos sin borradores no se vuelcan:
        # avance > aceptadas del anterior = hubo pasos de una fila en el medio
        avance = 0 if p0_antes is None else p0 - p0_antes
        sin_borr = 0 if p0_antes is None else avance - acept_antes
        cuantas = 0
        for i in range(len(padre)):
            c = camino(padre, i)
            if c[0] != raices[0] or int(p["pos"][i]) != p0 + len(c) - 1:
                raise VolcadoMal(f"paso {n} fila {i}: posicion {int(p['pos'][i])} "
                                 f"a profundidad {len(c) - 1} de {p0}")
            toks = [int(p["tok"][j]) for j in c]
            acept = secuencia[p0:p0 + len(toks)] == toks
            cuantas += int(acept)
            filas.append({
                "paso": n, "fila": i, "p0": p0, "camino": c, "toks": toks,
                "aceptada": acept, "avance": avance, "sin_borrador": sin_borr,
                "filas_paso": len(padre),
                "top_ids": p["top_ids"][i], "top_lp": p["top_lp"][i]})
        p0_antes, acept_antes = p0, cuantas
    return filas


def sobra(pasos: list[dict], secuencia: list[int]) -> int:
    """Pasos volcados despues del ultimo token devuelto (el planificador ya habia
    lanzado el paso siguiente): no tienen referencia y no se puntuan."""
    return sum(int(p["pos"][np.flatnonzero(p["padre"] < 0)[0]]) >= len(secuencia)
               for p in pasos)


def pedidos_referencia(filas: list[dict], secuencia: list[int]) -> list[dict]:
    """Un pedido por hoja: prompt = secuencia[:p0], forzado = el camino de la hoja y un
    token de relleno (el top del ultimo paso es el de la hoja). ``filas`` [j] = indice
    en ``filas`` de la fila que da el paso j + 1 del pedido (el 0 es el prefill)."""
    por_paso: dict[int, list[int]] = {}
    for k, f in enumerate(filas):
        por_paso.setdefault(f["paso"], []).append(k)
    out, cubiertas = [], set()
    for idx in por_paso.values():
        prefijos = {tuple(filas[k]["camino"][:m]) for k in idx
                    for m in range(1, len(filas[k]["camino"]))}
        por_camino = {tuple(filas[k]["camino"]): k for k in idx}
        for k in idx:
            c = tuple(filas[k]["camino"])
            if c in prefijos:
                continue                                  # no es hoja
            f = filas[k]
            ids = secuencia[:f["p0"]] + f["toks"] + [f["toks"][-1]]
            mapa = [por_camino[c[:m]] for m in range(1, len(c) + 1)]
            cubiertas.update(mapa)
            out.append({"ids": ids, "P": f["p0"], "filas": mapa})
    if len(cubiertas) != len(filas):
        raise VolcadoMal(f"{len(filas) - len(cubiertas)} filas sin pedido")
    return out


def referencia_de(pedidos: list[dict], respuestas: list[dict], n_filas: int,
                  k: int = K) -> tuple[np.ndarray, np.ndarray, int]:
    """(top_ids [n, k], top_lp [n, k], ecos bien) de las respuestas de los pedidos."""
    ref_ids = np.full((n_filas, k), -1, np.int32)
    ref_lp = np.zeros((n_filas, k), np.float32)
    bien = 0
    for p, c in zip(pedidos, respuestas):
        arr, gen = kl_servido_q4.de_decodificado(c, p["ids"], p["P"], k)
        if gen != p["ids"][p["P"]:]:
            continue
        bien += 1
        d = p.get("desp", 0)
        for j, fila in enumerate(p["filas"]):
            ref_ids[fila] = arr["top_ids"][j + 1 + d]
            ref_lp[fila] = arr["top_lp"][j + 1 + d]
    return ref_ids, ref_lp, bien


def pedidos_vara(pedidos: list[dict], d: int) -> list[dict]:
    """Los mismos pedidos con la historia de los ultimos ``d`` tokens antes de la raiz
    por decode de una fila en vez de por prefill (``desp`` = cuantos se corrieron): la
    vara de una fila contra una fila por otro camino."""
    out = []
    for p in pedidos:
        P2 = max(1, p["P"] - d)
        out.append({**p, "P": P2, "desp": p["P"] - P2})
    return out


def varas_de(vara) -> list[int]:
    """``--vara``: un entero (0 = sin vara) o una lista de D."""
    if isinstance(vara, int):
        return [vara] if vara else []
    return list(vara or [])


def enteros(texto: str) -> list[int]:
    """``8,2048`` -> [8, 2048] (``--vara`` y ``--largos``); cada uno > 0."""
    out = [int(t) for t in texto.split(",") if t.strip()]
    if not out or min(out) <= 0:
        raise argparse.ArgumentTypeError(f"{texto!r}: enteros > 0 separados por coma")
    return out


def _comun(a: list[int], b: list[int]) -> int:
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n


def ventana_de_largo(tk, largo: int, documento: str, pedido: str) -> list[int]:
    """``prompt_ids`` de exactamente ``largo`` tokens: el documento repetido y cortado
    por ids, con la plantilla de la cabeza y el pedido (y la plantilla del final)
    enteros. La cabeza y la cola son lo que comparte con el prompt sin documento."""
    cola_txt = "\n---\n\n" + pedido
    vacio = prompt_ids(tk, cola_txt)
    por_copia = max(1, len(prompt_ids(tk, documento + cola_txt)) - len(vacio))
    copias = largo // por_copia + 2
    lleno = prompt_ids(tk, "\n\n".join([documento] * copias) + cola_txt)
    h = _comun(lleno, vacio)
    t = min(_comun(lleno[::-1], vacio[::-1]), len(vacio) - h)
    medio = lleno[h:len(lleno) - t]
    falta = largo - h - t
    if not 0 < falta <= len(medio):
        raise ValueError(f"largo {largo}: cabeza {h} y cola {t} tokens, documento "
                         f"{len(medio)}")
    return lleno[:h] + medio[:falta] + lleno[len(lleno) - t:]


def costo_largos(largos: list[int], filas: int, varas: list[int]) -> tuple[int, int]:
    """(tokens de prefill, pasos de decode) de ``por_largos``: por largo, la
    generacion y la referencia (prefill de L) y cada vara con D < L (prefill de
    L - D)."""
    pref = dec = 0
    for L in largos:
        ds = [d for d in varas if d < L]
        pref += 2 * L + sum(L - d for d in ds)
        dec += 2 * filas + 1 + sum(d + filas + 1 for d in ds)
    return pref, dec


def comparar(ref_ids, ref_lp, ids2, lp2) -> tuple[np.ndarray, np.ndarray]:
    """KL(ref || otra referencia de top-k) por fila y top-1 igual."""
    otro = {"top_ids": ids2, "top_lp": lp2, "lp_real": lp2[:, 0].copy(),
            "piso": lp2[:, -1].copy()}
    kl, _ = kl_servido_q4.kl_recortada(ref_ids, ref_lp, otro, ids2[:, 0])
    return kl, ref_ids[:, 0] == ids2[:, 0]


def puntuar(filas: list[dict], ref_ids: np.ndarray, ref_lp: np.ndarray) -> dict:
    """KL(ref || verif) por fila sobre el top-k de la referencia y top-1 igual."""
    top_ids = np.stack([f["top_ids"] for f in filas]).astype(np.int32)
    top_lp = np.stack([f["top_lp"] for f in filas]).astype(np.float32)
    otro = {"top_ids": top_ids, "top_lp": top_lp, "lp_real": top_lp[:, 0].copy(),
            "piso": top_lp[:, -1].copy()}
    kl, cob = kl_servido_q4.kl_recortada(ref_ids, ref_lp, otro, top_ids[:, 0])
    return {"kl": kl, "cobertura": cob, "top1": ref_ids[:, 0] == top_ids[:, 0],
            "aceptada": np.array([f["aceptada"] for f in filas]),
            **{c: np.array([f.get(c, 0) for f in filas], np.int32)
               for c in ("paso", "fila", "p0", "avance", "sin_borrador", "filas_paso")},
            "prof": np.array([len(f["camino"]) - 1 for f in filas], np.int32),
            "ref_ids": ref_ids, "ref_lp": ref_lp, "ver_ids": top_ids,
            "ver_lp": top_lp}


def fila_panel(nombre: str, m: dict, sel: np.ndarray | None = None,
               aviso: bool = False) -> tuple[bool, str]:
    """El criterio absoluto (``KL_MEDIA``, ``KL_MAX``, ``TOP1``: tolerancia propuesta,
    sin calibrar). ``aviso``: lo que no lo cumple sale ``AVISO``, no ``MAL`` (con
    ``--vara`` el veredicto es ``veredicto_vara``)."""
    sel = np.ones(len(m["kl"]), bool) if sel is None else sel
    kl, top1, acc = m["kl"][sel], m["top1"][sel], m["aceptada"][sel]
    if len(kl) == 0:
        return False, f"{nombre} MAL sin filas"
    ok = (float(kl.mean()) <= KL_MEDIA and float(kl.max()) <= KL_MAX
          and float(top1.mean()) >= TOP1)
    nota = "ok " if ok else ("AVISO" if aviso else "MAL")

    def parte(s, que):
        if not s.any():
            return f"{que} 0"
        return (f"{que} {int(s.sum())}: KL media {kl[s].mean():.2e} max "
                f"{kl[s].max():.2e}, top-1 {100 * top1[s].mean():.1f} %")

    return ok, (f"{nombre} {nota} {len(kl)} filas; "
                f"{parte(acc, 'aceptadas')}; {parte(~acc, 'rechazadas')}; cobertura "
                f"min {m['cobertura'][sel].min():.3f}")


# Veredicto con --vara (DECISIONES fila 48). Corrida del 08-12 (candidata, --vara 8),
# en las 382 aceptadas: verif 2,21e-2 y vara 1,67e-2 (x1,32), top-1 96,6 % los dos.
# La diferencia (5,4e-3) es una sola fila de cola: hay filas de 1,9-2,0 nats en los dos
# lados y cada una suma ~5e-3 a la media de 382. x2 deja ~1,1e-2 de holgura sobre lo
# medido, unas 2 filas de cola de mas; un defecto como un estado mal retrocedido da
# ordenes de magnitud, no eso. Top-1: con p ~0,96 y n ~380 el error estandar de cada
# parte es ~1 punto, el de la diferencia ~1,4: 3 puntos son ~2 sigmas.
MARGEN_KL, MARGEN_TOP1 = 2.0, 0.03


def veredicto_vara(todo: dict) -> tuple[bool, str]:
    """La verificacion contra la vara, en las mismas filas aceptadas: ok si la KL
    media no pasa ``MARGEN_KL`` veces la de la vara y el top-1 igual no queda mas de
    ``MARGEN_TOP1`` por debajo del de la vara."""
    acc = todo["aceptada"]
    if not acc.any():
        return False, "verif contra vara MAL sin filas aceptadas"
    k, t = float(todo["kl"][acc].mean()), float(todo["top1"][acc].mean())
    kv, tv = float(todo["kl_vara"][acc].mean()), float(todo["top1_vara"][acc].mean())
    ok = k <= MARGEN_KL * kv and t >= tv - MARGEN_TOP1
    return ok, (f"verif contra vara {'ok ' if ok else 'MAL'} aceptadas {int(acc.sum())}:"
                f" KL media {k:.2e} (vara {kv:.2e}, tope x{MARGEN_KL}), top-1 "
                f"{100 * t:.1f} % (vara {100 * tv:.1f} %, tope -"
                f"{100 * MARGEN_TOP1:.0f} puntos)")


def veredicto(todo: dict) -> tuple[bool, list[str]]:
    """Con la vara en ``todo``, el relativo (el absoluto queda como AVISO); sin ella,
    el absoluto, con la advertencia de que es una tolerancia sin calibrar."""
    if "kl_vara" in todo:
        ok, fila = veredicto_vara(todo)
        return ok, [fila_panel("verif resumen", todo, aviso=True)[1], fila]
    ok, fila = fila_panel("verif resumen", todo)
    return ok, [fila, "verif tolerancia AVISO absoluta y sin calibrar (KL media <= "
                f"{KL_MEDIA:g}, max <= {KL_MAX:g}, top-1 >= {100 * TOP1:g} %); con "
                "--vara el veredicto es contra la vara de una fila (DECISIONES 48)"]


# --- los dos arranques ----------------------------------------------------------------


def generar_con_volcado(s, panel: Panel, ventanas: list[list[int]], carpeta,
                        tokens: int, limite_s: float) -> list[dict]:
    """Arranque A: una generacion greedy por ventana; sus pasos volcados."""
    gen, tandas = [], []
    for w, ids in enumerate(ventanas):
        antes = set(carpeta.glob("r0_*.npz"))
        gen.append(s.generar(f"ventana {w + 1}", ids, tokens,
                             time.perf_counter() + limite_s))
        tandas.append(leer_volcado(sorted(set(carpeta.glob("r0_*.npz")) - antes)))
    n0 = len(list(carpeta.glob("r0_*.npz")))
    n1 = len(list(carpeta.glob("r1_*.npz")))
    out = []
    for w, (ids, r, pasos) in enumerate(zip(ventanas, gen, repartir(tandas))):
        secuencia = list(ids) + list(r["ids"])
        filas_paso = [len(p["pos"]) for p in pasos]
        de_sobra = sobra(pasos, secuencia)
        bien = (r["generados"] >= MINIMO_GENERADOS and len(pasos) > de_sobra
                and n1 in (0, n0))
        panel.anotar(
            f"volcado ventana {w + 1} {'ok ' if bien else 'MAL'} {len(ids)} de prompt, "
            f"{r['generados']} generados (min {MINIMO_GENERADOS}), {len(pasos)} pasos "
            f"de verificacion ({de_sobra} de sobra, despues del ultimo token, sin "
            f"puntuar), filas por paso {min(filas_paso, default=0)}.."
            f"{max(filas_paso, default=0)}, rango 1: {n1} de {n0} archivos")
        if not bien:
            raise SystemExit(f"volcado de la ventana {w + 1} MAL")
        out.append({"secuencia": secuencia, "pasos": pasos})
    return out


def juntar(res: list[dict]) -> dict:
    """Los resultados de las ventanas en uno, con la columna ``ventana``."""
    todo = {c: np.concatenate([m[c] for m in res]) for c in res[0]}
    todo["ventana"] = np.concatenate([np.full(len(m["kl"]), w)
                                      for w, m in enumerate(res)])
    return todo


def _kl_texto(kl: np.ndarray, top1: np.ndarray) -> str:
    return (f"KL media {kl.mean():.2e} mediana {np.median(kl):.2e} max "
            f"{kl.max():.2e}, top-1 {100 * top1.mean():.1f} %")


def _resumen(kl: np.ndarray, top1: np.ndarray) -> str:
    if len(kl) == 0:
        return "0"
    return f"{len(kl)}: {_kl_texto(kl, top1)}"


def analizar(todo: dict) -> list[str]:
    """Filas para separar estado mal retrocedido (crece con la ventana, depende de lo
    aceptado antes) de una pieza que con T filas calcula distinto (depende de la fila
    dentro del paso, no de la historia): por fila 0..T-1; la fila 0 (la raiz, el mismo
    token que daria un decode de una fila) segun el avance del paso anterior y si hubo
    pasos sin borradores en el medio; por cuarto de la ventana (orden de los pasos)."""
    kl, t1 = todo["kl"], todo["top1"]
    filas = []
    for j in range(int(todo["fila"].max()) + 1):
        s = todo["fila"] == j
        filas.append(f"por fila {j}: {_resumen(kl[s], t1[s])}")
    r0 = todo["fila"] == 0
    for a in sorted(set(todo["avance"][r0].tolist())):
        s = r0 & (todo["avance"] == a)
        nombre = "primer paso" if a == 0 else f"avance {a}"
        filas.append(f"fila 0 tras {nombre}: {_resumen(kl[s], t1[s])}")
    s = r0 & (todo["sin_borrador"] > 0)
    filas.append(f"fila 0 tras pasos sin borradores: {_resumen(kl[s], t1[s])}")
    for w in sorted(set(todo["ventana"].tolist())):
        sw = todo["ventana"] == w
        pasos = todo["paso"][sw]
        cortes = np.quantile(pasos, [0.25, 0.5, 0.75]) if len(pasos) else []
        cuarto = np.searchsorted(cortes, todo["paso"], side="right")
        partes = []
        for q in range(4):
            s = sw & (cuarto == q)
            partes.append(f"{kl[s].mean():.1e}/{100 * t1[s].mean():.0f}%"
                          if s.any() else "-")
        filas.append(f"ventana {w + 1} por cuarto (KL media/top-1, todas las filas): "
                     + " | ".join(partes))
    if "ref_lp" in todo:   # el ruido de redondeo pega donde la referencia duda
        margen = todo["ref_lp"][:, 0] - todo["ref_lp"][:, 1]
        for a, b in ((0, 0.1), (0.1, 0.5), (0.5, 1.0), (1.0, 3.0), (3.0, np.inf)):
            s = (margen >= a) & (margen < b)
            filas.append(f"por margen top-1 de la referencia {a}..{b} nats: "
                         f"{_resumen(kl[s], t1[s])}")
    if "kl_vara" in todo:
        kv, tv = todo["kl_vara"], todo["top1_vara"]
        filas.append(f"vara resumen (una fila contra una fila): {_resumen(kv, tv)}")
        for j in range(int(todo["fila"].max()) + 1):
            s = todo["fila"] == j
            filas.append(f"vara por fila {j}: {_resumen(kv[s], tv[s])}")
    return filas


def referencias(s, panel: Panel, capturas: list[dict], limite_s: float,
                guardar=None, vara: int | list[int] = 0) -> list[dict]:
    """Arranque B: los pedidos de una fila por camino; el puntaje por ventana.
    ``guardar(resultados)`` se llama tras cada ventana (lo hecho queda en disco).
    ``vara`` D > 0 (o una lista de D): ademas, los mismos pedidos con los ultimos D
    tokens de la historia por decode (``pedidos_vara``) y la KL entre las dos
    referencias de una fila (``kl_vara``, ``top1_vara`` con la primera D; con mas de
    una, tambien ``kl_vara_D``, ``top1_vara_D``): cuanto difiere una fila de si misma
    por otro camino, la vara contra la que se lee la de la verificacion."""
    varas = varas_de(vara)
    antes = pasos_por_tamano(s.texto_metricas())
    resultados, n_pedidos, forzados = [], 0, 0

    def correr(pedidos, w, que):
        resp = []
        for j, p in enumerate(pedidos):
            panel.prueba = f"{que} ventana {w + 1}: pedido {j + 1}/{len(pedidos)}"
            cuerpo = pedido_decode(p["ids"], p["P"], K)
            r = con_motivo(panel, f"{panel.prueba}: prompt {p['P']} tokens, "
                           f"{len(p['ids']) - p['P']} forzados",
                           s._post, "/v1/completions", cuerpo, limite_s)
            resp.append(r["choices"][0])
        return resp

    for w, cap in enumerate(capturas):
        filas = armar_filas(cap["pasos"], cap["secuencia"])
        pedidos = pedidos_referencia(filas, cap["secuencia"])
        tandas = [("referencia", pedidos)]
        for d in varas:
            tandas.append(("vara" if len(varas) == 1 else f"vara D={d}",
                           pedidos_vara(pedidos, d)))
        refs = []
        for que, ps in tandas:
            ref_ids, ref_lp, bien = referencia_de(ps, correr(ps, w, que), len(filas))
            n_pedidos += len(ps)
            forzados += sum(len(p["ids"]) - p["P"] for p in ps)
            panel.anotar(f"eco {que} ventana {w + 1} "
                         f"{'ok ' if bien == len(ps) else 'MAL'} {bien}/{len(ps)}"
                         f" pedidos con generados = forzados, {len(filas)} filas")
            if bien != len(ps):
                raise SystemExit(f"{que} de la ventana {w + 1}: eco distinto")
            refs.append((ref_ids, ref_lp))
        (ref_ids, ref_lp), *otra = refs
        m = puntuar(filas, ref_ids, ref_lp)
        panel.anotar(fila_panel(f"verif ventana {w + 1}", m, aviso=bool(varas))[1])
        for n, (d, o) in enumerate(zip(varas, otra)):
            kl, t1 = comparar(ref_ids, ref_lp, *o)
            if n == 0:
                m["kl_vara"], m["top1_vara"] = kl, t1
            if len(varas) > 1:
                m[f"kl_vara_{d}"], m[f"top1_vara_{d}"] = kl, t1
            panel.anotar(f"vara ventana {w + 1} (una fila con {d} tokens de historia"
                         f" por decode, contra la referencia): {_resumen(kl, t1)}")
        resultados.append(m)
        if guardar is not None:
            guardar(resultados)
    despues = pasos_por_tamano(s.texto_metricas())
    uno, total = despues[0] - antes[0], despues[1] - antes[1]
    bien = total == forzados and uno >= forzados - n_pedidos
    panel.anotar(f"decode uno por vez {'ok ' if bien else 'MAL'} {total:.0f} pasos "
                 f"(esperados {forzados}: uno por token forzado), {uno:.0f} de 1 token "
                 f"(min {forzados - n_pedidos})")
    return resultados


def con_motivo(panel: Panel, que: str, fn, *args):
    """``fn(*args)``; ante un error HTTP, la fila ``http MAL`` con ``que`` (el pedido
    y sus largos) y el cuerpo de la respuesta, donde vLLM dice el motivo (08-12: un
    400 sin motivo en la fila ni en el registro del servidor)."""
    try:
        return fn(*args)
    except urllib.error.HTTPError as e:
        cuerpo = e.read().decode(errors="replace").strip().replace("\n", " ")
        panel.anotar(f"http MAL {que}: HTTP {e.code}: {cuerpo[:600] or '(vacio)'}")
        raise PedidoMal(f"{que}: HTTP {e.code} (motivo en la fila http)") from e


class PedidoMal(SystemExit):
    """Un pedido de la vara que fallo (HTTP o eco): ``por_largos`` anota y sigue."""


def _un_largo(s, panel: Panel, ids: list[int], filas: int, varas: list[int],
              limite_s: float) -> tuple[dict, int, int, int]:
    """(resultado, pasos de 1 token esperados, combinaciones que fallaron, salteadas)
    de un largo. Si falla la generacion o la referencia, PedidoMal (todo el largo)."""
    L = len(ids)
    r = con_motivo(panel, f"generar largo {L}: prompt {L} tokens, max_tokens "
                   f"{filas}", s.generar, f"largo {L}", ids, filas,
                   time.perf_counter() + limite_s)
    gen = [int(t) for t in r["ids"]][:filas]
    if len(gen) < 2:
        raise PedidoMal(f"{len(gen)} tokens generados (min 2)")
    unos = len(gen) - 1
    ref = {"ids": list(ids) + gen + [gen[-1]], "P": L, "filas": list(range(len(gen)))}

    def pedir(d, p):
        que = f"largo {L} " + (f"vara D={d}" if d else "referencia")
        panel.prueba = que
        cuerpo = pedido_decode(p["ids"], p["P"], K)
        c = con_motivo(panel, f"{que}: prompt {p['P']} tokens, "
                       f"{len(p['ids']) - p['P']} forzados", s._post,
                       "/v1/completions", cuerpo, limite_s)["choices"][0]
        ref_ids, ref_lp, bien = referencia_de([p], [c], len(gen))
        if not bien:
            raise PedidoMal(f"{que}: eco distinto (generados != forzados)")
        return ref_ids, ref_lp, len(p["ids"]) - p["P"] - 1

    base_ids, base_lp, n = pedir(0, ref)
    unos += n
    m, fallas, salteadas, ecos = {"largo": np.int64(L)}, 0, 0, 1
    for d in varas:
        if d >= L:
            salteadas += 1
            panel.anotar(f"vara largo {L} (D={d}) AVISO salteada: D >= L (el prompt "
                         "entero por decode desde 1 token; 08-12: nan en los "
                         "logprobs)")
            continue
        try:
            ids2, lp2, n = pedir(d, pedidos_vara([ref], d)[0])
        except PedidoMal as e:
            fallas += 1
            panel.anotar(f"vara largo {L} (D={d}) MAL {e}")
            continue
        unos, ecos = unos + n, ecos + 1
        kl, t1 = comparar(base_ids, base_lp, ids2, lp2)
        m[f"kl_{d}"], m[f"top1_{d}"] = kl, t1
        panel.anotar(f"vara largo {L} (D={d}): {len(kl)} filas, {_kl_texto(kl, t1)}")
    panel.anotar(f"eco largo {L} ok {ecos}/{ecos} pedidos con generados = forzados, "
                 f"{len(gen)} filas")
    return m, unos, fallas, salteadas


def por_largos(s, panel: Panel, ventanas: list[list[int]], filas: int,
               varas: list[int], limite_s: float, guardar=None) -> list[dict]:
    """``--solo-vara``, solo el arranque B. Por ventana de largo L: ``filas`` tokens
    greedy y un pedido de referencia (prefill hasta L, las filas por decode de una
    fila); por cada D < L, el mismo pedido con los ultimos D tokens del prompt tambien
    por decode (``pedidos_vara``). KL y top-1 por fila entre los dos, en la fila
    ``vara largo L (D=...)``. D >= L se saltea con AVISO; un largo o una D que falla
    deja su fila MAL y sigue con los demas; al final, ``vara resumen`` (MAL y corta si
    hubo alguna falla)."""
    antes = pasos_por_tamano(s.texto_metricas())
    resultados, unos, fallas, salteadas = [], 0, 0, 0
    for ids in ventanas:
        try:
            m, n, f, sal = _un_largo(s, panel, ids, filas, varas, limite_s)
        except PedidoMal as e:
            fallas += len(varas)
            panel.anotar(f"vara largo {len(ids)} MAL sin referencia: {e}")
            continue
        unos, fallas, salteadas = unos + n, fallas + f, salteadas + sal
        resultados.append(m)
        if guardar is not None:
            guardar(resultados)
    despues = pasos_por_tamano(s.texto_metricas())
    uno, total = despues[0] - antes[0], despues[1] - antes[1]
    bien = uno >= unos
    panel.anotar(f"decode uno por vez {'ok ' if bien else 'MAL'} {uno:.0f} pasos de 1 "
                 f"token (min {unos}: uno por token generado o forzado despues del "
                 f"primero), {total:.0f} pasos en total (los prefills van en trozos)")
    medidas = sum(k.startswith("kl_") for m in resultados for k in m)
    ok = bien and not fallas and medidas > 0
    panel.anotar(f"vara resumen {'ok ' if ok else 'MAL'} {medidas} combinaciones "
                 f"medidas, {fallas} fallaron, {salteadas} salteadas (D >= L)")
    if not ok:
        raise SystemExit("vara por largo MAL (ver las filas vara largo y http)")
    return resultados


def guardar_largos(salida: pathlib.Path):
    """``guardar`` de ``por_largos``: un npz con ``kl_D_largoL``, ``top1_D_largoL``."""
    return lambda res: np.savez(salida, **{f"{k}_largo{int(m['largo'])}": v
                                           for m in res for k, v in m.items()
                                           if k != "largo"})


def parser() -> argparse.ArgumentParser:
    """Los argumentos de verif_exacta_q4.py (la prueba del comando exacto los usa)."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("modo", help="dflash (el unico con verificacion por ahora)")
    ap.add_argument("--url", default="http://localhost:8010")
    ap.add_argument("--carga", type=float, default=420, help="tope para levantar (s)")
    ap.add_argument("--tokens", type=int, default=TOKENS)
    ap.add_argument("--vara", type=enteros, default=[], metavar="D[,D...]",
                    help="ademas, cada referencia con los ultimos D tokens de la "
                    "historia por decode de una fila: la KL entre las dos es la vara "
                    "de redondeo de una fila contra una fila (un pedido mas por D; "
                    "con varias, el veredicto usa la primera)")
    ap.add_argument("--solo-vara", action="store_true",
                    help="sin el arranque A: solo la vara, por ventana o por --largos "
                    "(pide --vara)")
    ap.add_argument("--largos", type=enteros, default=[], metavar="L[,L...]",
                    help="con --solo-vara: una ventana de L tokens por largo (el "
                    f"documento repetido y cortado; L + filas < {LARGO_MAXIMO})")
    ap.add_argument("--filas", type=int, default=16,
                    help="con --solo-vara: tokens greedy (filas puntuadas) por ventana")
    ap.add_argument("--fondo", action="store_true", help="correr desprendido y volver")
    ap.add_argument("--es", action="store_true",
                    help="ventanas en castellano (sin esto, en ingles: DECISIONES 42)")
    ap.add_argument("--esfuerzo", choices=("low", "high"),
                    help="reasoning_effort de la plantilla en las ventanas (por "
                    "defecto high: DECISIONES 42)")
    llaves_q4.agregar(ap, con_borrador=True)
    return ap


def validar_vara(a: argparse.Namespace) -> str:
    """Corta si ``--solo-vara``, ``--largos``, ``--filas`` y ``--vara`` no van juntos;
    devuelve lo que agregan al nombre de la configuracion."""
    if a.largos and not a.solo_vara:
        raise SystemExit("verif_exacta_q4: --largos va con --solo-vara")
    if a.solo_vara and not a.vara:
        raise SystemExit("verif_exacta_q4: --solo-vara pide --vara D[,D...]")
    if a.solo_vara and a.filas < 2:
        raise SystemExit("verif_exacta_q4: --filas >= 2")
    if a.largos and max(a.largos) + a.filas + 1 > LARGO_MAXIMO:
        raise SystemExit(f"verif_exacta_q4: largo {max(a.largos)} + {a.filas} filas "
                         f"pasa las {LARGO_MAXIMO} posiciones")
    nombre = f"+vara{'-'.join(map(str, a.vara))}" if a.vara else ""
    if a.solo_vara:
        nombre += f"+solo{a.filas}"
    if a.largos:
        nombre += f"+largos{'-'.join(map(str, a.largos))}"
    return nombre


def fila_ventanas(largos: list[int], tokens: int,
                  pedidos: list[int]) -> tuple[bool, str]:
    """(corta, fila ``ventanas``). Con las ventanas fijas alguna tiene que pasar las
    ``PRESUPUESTO_INDEXADOR`` posiciones (si no, corta). Con ``--largos`` (``pedidos``)
    los largos los elige quien lanza: corta solo si no salieron los pedidos; no pasar
    el indexador es ``AVISO`` (08-12: ``--largos 2000`` corto por esto)."""
    pasa = max(largos) + tokens > PRESUPUESTO_INDEXADOR + 64
    texto = (f"prompts {largos} tokens (alguno pasa las {PRESUPUESTO_INDEXADOR} "
             f"posiciones del indexador")
    if not pedidos:
        return not pasa, f"ventanas     {'ok ' if pasa else 'MAL'} {texto})"
    if largos != pedidos:
        return True, f"ventanas     MAL {texto}; pedidos {pedidos})"
    nota = "ok " if pasa else "AVISO"
    return False, f"ventanas     {nota} {texto}; los de --largos, sin exigirlo)"


def modo_solo_vara(a: argparse.Namespace) -> list[str]:
    """Con ``--solo-vara`` solo se levanta ``base``: la herramienta pasa a modo base
    antes de ``aplicar_candidata`` (``candidata_para("base")``, como ``pruebas_q4.py
    base --candidata``: las llaves de un solo modo de dflash ni se exportan ni se
    esperan; 08-12: «llave meta sin espera MAL … dispositivos ninguno»). ``--tap-hc`` y
    ``--borrador`` son del arranque A: se dejan; devuelve los que se dejaron."""
    if not a.solo_vara:
        return []
    a.modo = "base"
    dejadas = [o for o, d in (("--tap-hc", "tap_hc"), ("--borrador", "borrador"))
               if getattr(a, d, None)]
    for d in ("tap_hc", "borrador"):
        if hasattr(a, d):
            setattr(a, d, None)
    return dejadas


def main() -> None:
    ap = parser()
    a = ap.parse_args()
    if a.modo != "dflash":
        raise SystemExit("verif_exacta_q4: el modo es dflash")
    dejadas = modo_solo_vara(a)
    datos = candado_gpu.datos()
    llaves_q4.aplicar_candidata(a, datos)
    llaves_q4.validar(a, False, datos)
    config = llaves_q4.configuracion(a) + validar_vara(a)
    trabajo = datos / "t" / "verif"
    trabajo.mkdir(parents=True, exist_ok=True)
    avance = trabajo / f"avance_{para_archivo(config)}.log"
    if a.fondo:
        candado_gpu.antes_del_fondo(cola=True)
    al_fondo(avance)
    panel = Panel(f"verif-{config}", avance)
    if a.solo_vara:
        panel.anotar(f"solo vara    modo base, candidata de base; sin el arranque A no "
                     f"se usan: {', '.join(dejadas) or '-'}")
    llaves_q4.revisar_codigo(panel, a.exigir_limpio)
    llaves_q4.revisar_vllm(panel)
    if candado_gpu.tomar_en_panel(panel, f"verif_exacta_q4 {config}",
                                  candado_gpu.espera_de_cola()):
        llaves_q4.revisar_codigo(panel, a.exigir_limpio)
    llaves_q4.prender(a, ya_arriba=False, datos=datos)
    import pruebas_q4

    borrador = pruebas_q4.borrador_pedido(a, datos)  # como en pruebas_q4.py
    if borrador is not None:
        os.environ["BORRADOR"] = str(borrador)
        panel.anotar(f"borrador     {borrador} (tap_hc={a.tap_hc or 'el del config'})")
    panel.etapa("cargando el tokenizer", None)
    from transformers import AutoTokenizer

    tk = AutoTokenizer.from_pretrained(datos / "q4-tok-oficial", trust_remote_code=True)
    # En ingles (DECISIONES fila 42), salvo --es; con el reasoning_effort de --esfuerzo.
    pruebas_q4.usar_textos(pruebas_q4.idioma(a))
    pruebas_q4.ESFUERZO = pruebas_q4.esfuerzo(a)
    if a.largos:
        ventanas = [ventana_de_largo(tk, L, pruebas_q4.DOCUMENTO,
                                     pruebas_q4.PEDIDOS["prosa"]) for L in a.largos]
    else:
        ventanas = [prompt_ids(tk, "\n\n".join([pruebas_q4.DOCUMENTO] * c)
                               + "\n---\n\n" + pruebas_q4.PEDIDOS[n])
                    for n, c in VENTANAS]
    panel.anotar(f"textos       {pruebas_q4.idioma(a)}, reasoning_effort "
                 f"{pruebas_q4.ESFUERZO}")
    largos = [len(v) for v in ventanas]
    corta, fila = fila_ventanas(largos, a.filas if a.solo_vara else a.tokens,
                                a.largos)
    panel.anotar(fila)
    if corta:
        panel.cerrar()
        raise SystemExit(f"ventanas: {fila}")
    if a.solo_vara:
        pref, dec = costo_largos(largos, a.filas, a.vara)
        minutos = (pref / PREFILL_TOK_S + dec / DECODE_PASOS_S) / 60
        panel.anotar(f"plan vara    {len(largos)} ventanas x D {a.vara}, {a.filas} "
                     f"filas: {pref} tokens de prefill, {dec} pasos de decode; "
                     f"~{minutos:.0f} min sin el arranque (a {PREFILL_TOK_S} tok/s y "
                     f"{DECODE_PASOS_S} pasos/s, sin medir a largo)")
    s = Servidor(a.url, panel)
    if s.arriba():
        raise SystemExit(f"ya hay un servidor en {a.url}: bajarlo antes")
    llaves_q4.revisar_ram(panel)
    carpeta = trabajo / f"volcado_{para_archivo(config)}"
    shutil.rmtree(carpeta, ignore_errors=True)
    proc = None
    registro = trabajo / f"servidor_{para_archivo(config)}_A.log"
    try:
        if a.solo_vara:
            panel.anotar("arranque B solo: base por trace replay, sin la verificacion")
            registro = trabajo / f"servidor_{para_archivo(config)}_B.log"
            proc = levantar("base", registro, s, a.carga, ("--enable-trace-replay",))
            # sin el arranque A, la receta se revisa aca, como en pruebas_q4.py base
            llaves_q4.revisar(a, vars(pruebas_q4), registro, panel, datos,
                              propias_del_arranque("B", carpeta))
            panel.etapa("vara por largo", 3600)
            salida = trabajo / f"verif_{para_archivo(config)}.npz"
            por_largos(s, panel, ventanas, a.filas, a.vara, 900, guardar_largos(salida))
            panel.anotar(f"resultado por fila en {salida}")
            return
        panel.anotar("arranque A de 2: dflash con el volcado de la verificacion")
        propias = propias_del_arranque("A", carpeta)
        os.environ.update(propias)
        proc = levantar("dflash", registro, s, a.carga)
        llaves_q4.revisar(a, vars(pruebas_q4), registro, panel, datos, propias)
        if borrador is not None and a.tap_hc:
            pruebas_q4.revisar_tap_hc(registro, panel, a.tap_hc, borrador)
        panel.etapa("generando con volcado", 600)
        capturas = generar_con_volcado(s, panel, ventanas, carpeta, a.tokens, 300)
        panel.etapa("bajando vLLM", 60)
        bajar(proc)
        proc = None
        del os.environ["VLLM_Q4_VERIF_VOLCAR"]

        panel.anotar("arranque B de 2: base, pasos de una fila por trace replay")
        registro = trabajo / f"servidor_{para_archivo(config)}_B.log"
        proc = levantar("base", registro, s, a.carga, ("--enable-trace-replay",))
        panel.etapa("referencia de una fila", 1200)
        salida = trabajo / f"verif_{para_archivo(config)}.npz"
        res = referencias(s, panel, capturas, 300,
                          lambda r: np.savez(salida, **juntar(r)), a.vara)
        todo = juntar(res)
        ok, filas_v = veredicto(todo)
        for f in filas_v:
            panel.anotar(f)
        for f in analizar(todo):
            panel.anotar(f"verif {f}")
        panel.anotar(f"resultado por fila en {salida}")
        if not ok:
            raise SystemExit("verif resumen MAL")
    except BaseException as e:
        motivo = (str(e).strip().splitlines() or [type(e).__name__])[0]
        panel.anotar(f"fallo        MAL {motivo[:120]} | servidor: "
                     f"{ultimo_error(registro)}")
        raise
    finally:
        os.environ.pop("VLLM_Q4_VERIF_VOLCAR", None)
        if proc is not None:
            panel.etapa("bajando vLLM", 60)
            bajar(proc)
        panel.cerrar()


if __name__ == "__main__":
    import panel_q4

    panel_q4.principal(main)
