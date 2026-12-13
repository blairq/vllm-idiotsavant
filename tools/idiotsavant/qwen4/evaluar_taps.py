#!/usr/bin/env python3
"""Puerta G4: que senal del target es el tap del borrador DFlash2 (plan 5.1c).

Para cada candidato a tap corre el borrador de referencia (borrador_ref.py) sobre
volcados del target y mide cuanto de lo que propone es lo que el target elige en
greedy. El candidato que llega a un largo aceptado de ~3 o mas es el tap.

Contrato de entrada: un safetensors por secuencia, ``taps_<i>.safetensors``, con

    tokens           int64   [n]           la secuencia
    siguiente        int64   [n]           el token greedy del target tras cada posicion
    tap.<candidato>  float16 [n, 5, 2048]  la senal candidata en las capas del target
                                           de dflash_config.target_layer_ids, en orden

Que se mide. Un bloque es lo que el servidor le pide al borrador en un paso: el ancla
(el token real de la posicion a), K mascaras en a+1..a+K y, de contexto, los taps de
las posiciones 0..a-1. La mascara de a+j propone el token de a+j y se compara con
``siguiente[a+j-1]``. Eso es lo que el target verificaria solo si la secuencia sigue
su propio camino greedy entre a+1 y a+K-1 (``tokens[t+1] == siguiente[t]``), asi que
solo se usan las anclas donde pasa ("exactas"). En un volcado generado por el target
en greedy son todas las de la parte generada. En uno de texto ajeno con el target
forzado (los de taps.py) quedan las de los tramos que el target ya predecia bien: son
menos, se informa cuantas, y el AL sale mas alto que el que se veria sirviendo. Alcanza
para comparar candidatos, no para citar el numero. ``--mascaras 1`` mide la primera
posicion en todas las anclas, sin ese sesgo (con capas causales las primeras
posiciones no dependen de cuantas mascaras siguen).

Por posicion j = 1..K, sobre los bloques medidos:

    acierto_*    la propuesta j es la del target
    cadena_*     lo son todas hasta la j: la j se acepta
    recall_topk  el token del target esta entre los candidatos de la posicion j

``unario`` es el mejor logit de cada posicion; ``selector`` es el recorrido goloso de
la tabla del selector, lo que el servidor propone con temperatura 0.

Largo aceptado (AL), como lo define la ficha del ejemplo: tokens de salida sobre
pasos de verificacion, contando el token de regalo. Es la media de aceptados + 1
sobre un conjunto de anclas:

    caminata  las que pisaria el servidor: de cada ancla salta aceptados + 1
    denso     todas las exactas (el ``largo_greedy`` de entrenar.py)

El veredicto sale del AL de la caminata con el selector.

Salida: ``<candidato>.tsv`` con una fila por conjunto y posicion, ``resumen.tsv`` con
una fila por candidato y una linea de veredicto por candidato en la salida estandar.
Sale con 0 si algun candidato pasa.

Uso:

    python evaluar_taps.py --borrador DIR --target DIR --taps DIR --salida DIR
"""

from __future__ import annotations

import argparse
import bisect
import glob
import os
import re
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from borrador_ref import cargar_borrador, cargar_target  # noqa: E402

PATRON = re.compile(r"taps_(\d+)\.safetensors$")
COLUMNAS = (
    "acierto_unario",
    "acierto_selector",
    "recall_topk",
    "cadena_unario",
    "cadena_selector",
)
DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}


def listar(carpeta):
    """Los ``taps_<i>.safetensors`` de la carpeta, por i."""
    hallados = []
    for ruta in glob.glob(os.path.join(carpeta, "taps_*.safetensors")):
        m = PATRON.search(ruta)
        if m:
            hallados.append((int(m.group(1)), ruta))
    return [ruta for _, ruta in sorted(hallados)]


def leer_ids(ruta, n_taps, ancho, vocab):
    """Valida el contrato de un volcado: (tokens, siguiente, candidatos que trae)."""
    from safetensors import safe_open

    with safe_open(ruta, "pt", device="cpu") as f:
        claves = set(f.keys())
        faltan = {"tokens", "siguiente"} - claves
        if faltan:
            raise ValueError(f"{ruta}: faltan {sorted(faltan)}")
        tokens, siguiente = f.get_tensor("tokens"), f.get_tensor("siguiente")
        n = tokens.numel()
        for nombre, t in (("tokens", tokens), ("siguiente", siguiente)):
            if t.dtype != torch.int64 or t.shape != (n,):
                raise ValueError(
                    f"{ruta}: {nombre} tiene que ser int64 [{n}] y es "
                    f"{t.dtype} {list(t.shape)}"
                )
            if n and not 0 <= int(t.min()) <= int(t.max()) < vocab:
                raise ValueError(f"{ruta}: {nombre} trae ids fuera de [0, {vocab})")
        candidatos = sorted(k[4:] for k in claves if k.startswith("tap."))
        for cand in candidatos:
            sl = f.get_slice("tap." + cand)
            forma, tipo = list(sl.get_shape()), sl.get_dtype()
            if forma != [n, n_taps, ancho] or tipo != "F16":
                raise ValueError(
                    f"{ruta}: tap.{cand} tiene que ser float16 [{n}, {n_taps}, "
                    f"{ancho}] y es {tipo} {forma}"
                )
    return tokens, siguiente, candidatos


def capas_del_volcado(ruta):
    """Las capas del target que declara el volcado en sus metadatos, o None."""
    from safetensors import safe_open

    with safe_open(ruta, "pt", device="cpu") as f:
        return (f.metadata() or {}).get("capas")


def leer_tap(ruta, candidato):
    from safetensors import safe_open

    with safe_open(ruta, "pt", device="cpu") as f:
        return f.get_tensor("tap." + candidato)


def anclas_exactas(tokens, siguiente, K, min_contexto=1):
    """Posiciones a con el bloque entero y la secuencia en el camino greedy del target
    entre a+1 y a+K-1: ahi ``siguiente[a+j-1]`` es lo que el target verificaria."""
    n = tokens.numel()
    if n - K < min_contexto:
        return torch.empty(0, dtype=torch.long)
    # sigue[t]: cuantos t' < t cumplen tokens[t'+1] == siguiente[t']
    sigue = torch.zeros(n, dtype=torch.long)
    sigue[1:] = (tokens[1:] == siguiente[:-1]).long().cumsum(0)
    a = torch.arange(min_contexto, n - K + 1)
    return a[sigue[a + K - 1] - sigue[a] == K - 1]


def forma_tap(m):
    """(capas del target, ancho de cada una) que espera el fc del borrador."""
    n_taps = len(m.c["dflash_config"]["target_layer_ids"])
    return n_taps, m.fc.in_features // n_taps


def alcance(m):
    """Posiciones de contexto que alcanza a leer el ancla; None si una capa lee todo."""
    ventanas = [capa.ventana for capa in m.layers]
    return None if None in ventanas else max(ventanas) - 1


@torch.no_grad()
def proponer_en(m, taps, tokens, anclas, K, lote):
    """Lo que el borrador propone en cada ancla.

    Devuelve (unario [N, K], selector [N, K], candidatos [N, K, k]) en cpu.
    """
    dev = m.norm.device
    n = tokens.numel()
    pos = torch.arange(n, device=dev)
    tokens = tokens.to(dev)
    kv = m.kv_contexto(m.proyectar(taps.to(dev)), pos)
    lejos = alcance(m)
    desp = torch.arange(K + 1, device=dev)
    unario, selector, cand = [], [], []
    for i in range(0, anclas.numel(), lote):
        a = anclas[i : i + lote].to(dev)
        ancho = int(a.max()) if lejos is None else min(int(a.max()), lejos)
        idx = a[:, None] - ancho + torch.arange(ancho, device=dev)
        idx = idx.masked_fill(idx < 0, -1)
        b_pos = a[:, None] + desp
        b_ids = torch.full_like(b_pos, m.mask_id)
        b_ids[:, 0] = tokens[a]
        h = m(b_ids, b_pos, None, pos, idx, kv=kv)
        p = m.proponer(h[:, 1:], b_ids[:, 0])
        unario.append(p.cand[:, :, 0].cpu())
        selector.append(p.camino.cpu())
        cand.append(p.cand.cpu())
    return torch.cat(unario), torch.cat(selector), torch.cat(cand)


def medir(unario, selector, cand, etiquetas):
    """Por bloque y posicion [N, K]: aciertos, cadenas y recall contra el target."""
    r = {
        "acierto_unario": unario == etiquetas,
        "acierto_selector": selector == etiquetas,
        "recall_topk": (cand == etiquetas[..., None]).any(-1),
    }
    r["cadena_unario"] = r["acierto_unario"].long().cumprod(1).bool()
    r["cadena_selector"] = r["acierto_selector"].long().cumprod(1).bool()
    return r


def caminar(anclas, aceptados):
    """Indices de las anclas que pisa el servidor: de cada una salta aceptados + 1."""
    posiciones, largo = anclas.tolist(), aceptados.tolist()
    pisadas, i = [], 0
    while i < len(posiciones):
        pisadas.append(i)
        i = bisect.bisect_left(posiciones, posiciones[i] + largo[i] + 1, i + 1)
    return torch.tensor(pisadas, dtype=torch.long)


class Cuenta:
    """Sumas por posicion sobre un conjunto de bloques."""

    def __init__(self, K):
        self.bloques = 0
        self.suma = {col: torch.zeros(K, dtype=torch.long) for col in COLUMNAS}

    def sumar(self, r, cuales=None):
        for col in COLUMNAS:
            x = r[col] if cuales is None else r[col][cuales]
            self.suma[col] += x.long().sum(0)
        self.bloques += len(r[COLUMNAS[0]]) if cuales is None else len(cuales)

    def tasa(self, col):
        return (self.suma[col].double() / max(self.bloques, 1)).tolist()

    def al(self, col):
        """Media de aceptados + 1: tokens de salida por paso de verificacion."""
        if not self.bloques:
            return float("nan")
        return 1.0 + float(self.suma[col].sum()) / self.bloques


def evaluar(m, rutas, candidato, K, lote=16, min_contexto=1, max_anclas=None):
    """Mide un candidato sobre todos los volcados.

    Devuelve un dict con las cuentas ``denso``, ``caminata`` (las anclas de la
    caminata del selector) y ``caminata_unario`` (las de la caminata del unario), y
    cuantas anclas habia y cuantas eran exactas.
    """
    n_taps, ancho = forma_tap(m)
    vocab = m.c["vocab_size"]
    r = {nombre: Cuenta(K) for nombre in ("denso", "caminata", "caminata_unario")}
    r.update(secuencias=0, anclas=0, exactas=0)
    for ruta in rutas:
        tokens, siguiente, hay = leer_ids(ruta, n_taps, ancho, vocab)
        if candidato not in hay:
            raise ValueError(f"{ruta}: no trae tap.{candidato} (trae {hay})")
        exactas = anclas_exactas(tokens, siguiente, K, min_contexto)
        r["secuencias"] += 1
        r["anclas"] += max(tokens.numel() - K - min_contexto + 1, 0)
        r["exactas"] += exactas.numel()
        if max_anclas is not None:
            exactas = exactas[:max_anclas]
        if not exactas.numel():
            continue
        propuesto = proponer_en(m, leer_tap(ruta, candidato), tokens, exactas, K, lote)
        etiquetas = siguiente[exactas[:, None] + torch.arange(K)]
        bloque = medir(*propuesto, etiquetas)
        r["denso"].sumar(bloque)
        pisadas = caminar(exactas, bloque["cadena_selector"].sum(1))
        r["caminata"].sumar(bloque, pisadas)
        pisadas = caminar(exactas, bloque["cadena_unario"].sum(1))
        r["caminata_unario"].sumar(bloque, pisadas)
    return r


def veredicto(r, umbral, min_bloques):
    if r["caminata"].bloques < min_bloques:
        return "SIN DATOS"
    return "PASA" if r["caminata"].al("cadena_selector") >= umbral else "NO PASA"


def escribir_tsv(ruta, r, K):
    with open(ruta, "w") as f:
        f.write("\t".join(("conjunto", "posicion", "bloques", *COLUMNAS)) + "\n")
        for conjunto in ("caminata", "denso"):
            cuenta = r[conjunto]
            tasas = [cuenta.tasa(col) for col in COLUMNAS]
            for j in range(K):
                fila = [conjunto, str(j + 1), str(cuenta.bloques)]
                fila += [f"{t[j]:.6f}" for t in tasas]
                f.write("\t".join(fila) + "\n")


RESUMEN = (
    "candidato",
    "secuencias",
    "anclas",
    "exactas",
    "pasos_caminata",
    "al_caminata",
    "al_caminata_unario",
    "al_denso",
    "al_denso_unario",
    "veredicto",
)


def fila_resumen(candidato, r, umbral, min_bloques):
    return (
        candidato,
        str(r["secuencias"]),
        str(r["anclas"]),
        str(r["exactas"]),
        str(r["caminata"].bloques),
        f"{r['caminata'].al('cadena_selector'):.4f}",
        f"{r['caminata_unario'].al('cadena_unario'):.4f}",
        f"{r['denso'].al('cadena_selector'):.4f}",
        f"{r['denso'].al('cadena_unario'):.4f}",
        veredicto(r, umbral, min_bloques),
    )


def linea(candidato, r, umbral, min_bloques):
    v = veredicto(r, umbral, min_bloques)
    return (
        f"{candidato}: AL {r['caminata'].al('cadena_selector'):.3f} en "
        f"{r['caminata'].bloques} pasos (unario "
        f"{r['caminata_unario'].al('cadena_unario'):.3f}; denso "
        f"{r['denso'].al('cadena_selector'):.3f} en {r['denso'].bloques} anclas; "
        f"exactas {r['exactas']} de {r['anclas']}) -> {v} (umbral {umbral:g})"
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--borrador", required=True, help="carpeta del borrador")
    ap.add_argument("--target", required=True, help="safetensors del target")
    ap.add_argument("--taps", required=True, help="carpeta con taps_<i>.safetensors")
    ap.add_argument("--salida", required=True, help="carpeta para los TSV")
    ap.add_argument("--candidatos", help="separados por coma; todos si falta")
    ap.add_argument("--mascaras", type=int, help="K; block_size - 1 si falta")
    ap.add_argument("--umbral", type=float, default=3.0, help="AL para pasar")
    ap.add_argument("--min-bloques", type=int, default=100)
    ap.add_argument("--min-contexto", type=int, default=1)
    ap.add_argument("--max-anclas", type=int, help="por secuencia")
    ap.add_argument("--lote", type=int, default=16)
    ap.add_argument("--dispositivo")
    ap.add_argument("--dtype", choices=sorted(DTYPES))
    ap.add_argument("--clave-embed")
    ap.add_argument("--clave-lm-head")
    a = ap.parse_args(argv)

    dtype = DTYPES[a.dtype] if a.dtype else None
    m, c, _ = cargar_borrador(a.borrador, dtype=dtype, device=a.dispositivo)
    dev, dtype = m.norm.device, m.norm.dtype
    m.embed, m.lm_head = cargar_target(
        a.target, dev, dtype, a.clave_embed, a.clave_lm_head
    )
    forma = (c["vocab_size"], c["hidden_size"])
    for nombre, w in (("embedding", m.embed), ("lm_head", m.lm_head)):
        if tuple(w.shape) != forma:
            raise ValueError(f"el {nombre} del target es {list(w.shape)}, no {forma}")
    K = a.mascaras
    if K is None:
        bloque = c["dflash_config"].get("block_size", c.get("block_size"))
        if bloque is None:
            raise ValueError("el config no trae block_size: hace falta --mascaras")
        K = bloque - 1

    rutas = listar(a.taps)
    if not rutas:
        raise FileNotFoundError(f"no hay taps_<i>.safetensors en {a.taps}")
    candidatos = leer_ids(rutas[0], *forma_tap(m), c["vocab_size"])[2]
    if a.candidatos:
        candidatos = a.candidatos.split(",")
    if not candidatos:
        raise ValueError(f"{rutas[0]} no trae ningun tap.<candidato>")

    print(
        f"{len(rutas)} volcados de las capas {capas_del_volcado(rutas[0])}; el "
        f"borrador espera {c['dflash_config']['target_layer_ids']}; K = {K}",
        flush=True,
    )
    os.makedirs(a.salida, exist_ok=True)
    filas, pasa = [], False
    for candidato in candidatos:
        r = evaluar(m, rutas, candidato, K, a.lote, a.min_contexto, a.max_anclas)
        escribir_tsv(os.path.join(a.salida, candidato + ".tsv"), r, K)
        filas.append(fila_resumen(candidato, r, a.umbral, a.min_bloques))
        pasa = pasa or filas[-1][-1] == "PASA"
        print(linea(candidato, r, a.umbral, a.min_bloques), flush=True)
    with open(os.path.join(a.salida, "resumen.tsv"), "w") as f:
        f.write("\t".join(RESUMEN) + "\n")
        f.writelines("\t".join(fila) + "\n" for fila in filas)
    print(orden(filas), flush=True)
    return 0 if pasa else 1


def orden(filas) -> str:
    """Los candidatos de mayor a menor AL de la caminata con el selector (lo que el
    servidor acepta en greedy): el primero es la toma que mas acierta."""
    i = RESUMEN.index("al_caminata")
    puestos = sorted(
        filas, key=lambda f: -float(f[i]) if f[i] != "nan" else float("inf")
    )
    return "orden: " + ", ".join(f"{f[0]} {f[i]}" for f in puestos)


if __name__ == "__main__":
    sys.exit(main())
