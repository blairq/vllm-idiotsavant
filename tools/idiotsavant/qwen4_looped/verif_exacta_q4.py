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
"""

from __future__ import annotations

import argparse
import os
import pathlib
import shutil
import sys
import time

# El vllm es el del arbol desde el que se lanza (el .venv instala el principal):
# llaves_q4.revisar_vllm lo comprueba en la fila vllm.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

import candado_gpu
import kl_servido_q4
import llaves_q4
import numpy as np
from panel_q4 import Panel, al_fondo, bajar
from pruebas_q4 import (
    Servidor,
    levantar,
    pasos_por_tamano,
    pedido_decode,
    prompt_ids,
    ultimo_error,
)

VENTANAS = (("prosa", 1), ("codigo", 1), ("prosa", 2), ("codigo", 2))
PRESUPUESTO_INDEXADOR = 2051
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
    return pasos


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
    for n, p in enumerate(pasos):
        padre = p["padre"]
        raices = np.flatnonzero(padre < 0)
        if len(raices) != 1:
            raise VolcadoMal(f"paso {n}: {len(raices)} raices")
        p0 = int(p["pos"][raices[0]])
        if p0 >= len(secuencia) or int(p["tok"][raices[0]]) != secuencia[p0]:
            raise VolcadoMal(f"paso {n}: la raiz (pos {p0}) no es el ultimo aceptado")
        for i in range(len(padre)):
            c = camino(padre, i)
            if c[0] != raices[0] or int(p["pos"][i]) != p0 + len(c) - 1:
                raise VolcadoMal(f"paso {n} fila {i}: posicion {int(p['pos'][i])} "
                                 f"a profundidad {len(c) - 1} de {p0}")
            toks = [int(p["tok"][j]) for j in c]
            filas.append({
                "paso": n, "fila": i, "p0": p0, "camino": c, "toks": toks,
                "aceptada": secuencia[p0:p0 + len(toks)] == toks,
                "top_ids": p["top_ids"][i], "top_lp": p["top_lp"][i]})
    return filas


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
        for j, fila in enumerate(p["filas"]):
            ref_ids[fila] = arr["top_ids"][j + 1]
            ref_lp[fila] = arr["top_lp"][j + 1]
    return ref_ids, ref_lp, bien


def puntuar(filas: list[dict], ref_ids: np.ndarray, ref_lp: np.ndarray) -> dict:
    """KL(ref || verif) por fila sobre el top-k de la referencia y top-1 igual."""
    top_ids = np.stack([f["top_ids"] for f in filas]).astype(np.int32)
    top_lp = np.stack([f["top_lp"] for f in filas]).astype(np.float32)
    otro = {"top_ids": top_ids, "top_lp": top_lp, "lp_real": top_lp[:, 0].copy(),
            "piso": top_lp[:, -1].copy()}
    kl, cob = kl_servido_q4.kl_recortada(ref_ids, ref_lp, otro, top_ids[:, 0])
    return {"kl": kl, "cobertura": cob, "top1": ref_ids[:, 0] == top_ids[:, 0],
            "aceptada": np.array([f["aceptada"] for f in filas])}


def fila_panel(nombre: str, m: dict, sel: np.ndarray | None = None) -> tuple[bool, str]:
    sel = np.ones(len(m["kl"]), bool) if sel is None else sel
    kl, top1, acc = m["kl"][sel], m["top1"][sel], m["aceptada"][sel]
    if len(kl) == 0:
        return False, f"{nombre} MAL sin filas"
    ok = (float(kl.mean()) <= KL_MEDIA and float(kl.max()) <= KL_MAX
          and float(top1.mean()) >= TOP1)

    def parte(s, que):
        if not s.any():
            return f"{que} 0"
        return (f"{que} {int(s.sum())}: KL media {kl[s].mean():.2e} max "
                f"{kl[s].max():.2e}, top-1 {100 * top1[s].mean():.1f} %")

    return ok, (f"{nombre} {'ok ' if ok else 'MAL'} {len(kl)} filas; "
                f"{parte(acc, 'aceptadas')}; {parte(~acc, 'rechazadas')}; cobertura "
                f"min {m['cobertura'][sel].min():.3f}")


# --- los dos arranques ----------------------------------------------------------------


def generar_con_volcado(s, panel: Panel, ventanas: list[list[int]], carpeta,
                        tokens: int, limite_s: float) -> list[dict]:
    """Arranque A: una generacion greedy por ventana; sus pasos volcados."""
    out = []
    for w, ids in enumerate(ventanas):
        antes = set(carpeta.glob("r*_*.npz"))
        r = s.generar(f"ventana {w + 1}", ids, tokens, time.perf_counter() + limite_s)
        nuevos = sorted(set(carpeta.glob("r*_*.npz")) - antes)
        r0 = [x for x in nuevos if x.name.startswith("r0_")]
        r1 = [x for x in nuevos if x.name.startswith("r1_")]
        pasos = leer_volcado(r0)
        filas_paso = [len(p["pos"]) for p in pasos]
        bien = (r["generados"] >= MINIMO_GENERADOS and pasos
                and len(r1) in (0, len(r0)))
        panel.anotar(
            f"volcado ventana {w + 1} {'ok ' if bien else 'MAL'} {len(ids)} de prompt, "
            f"{r['generados']} generados (min {MINIMO_GENERADOS}), {len(pasos)} pasos "
            f"de verificacion, filas por paso {min(filas_paso, default=0)}.."
            f"{max(filas_paso, default=0)}, rango 1: {len(r1)} archivos")
        if not bien:
            raise SystemExit(f"volcado de la ventana {w + 1} MAL")
        out.append({"secuencia": list(ids) + list(r["ids"]), "pasos": pasos})
    return out


def referencias(s, panel: Panel, capturas: list[dict], limite_s: float) -> list[dict]:
    """Arranque B: los pedidos de una fila por camino; el puntaje por ventana."""
    antes = pasos_por_tamano(s.texto_metricas())
    resultados, n_pedidos, forzados = [], 0, 0
    for w, cap in enumerate(capturas):
        filas = armar_filas(cap["pasos"], cap["secuencia"])
        pedidos = pedidos_referencia(filas, cap["secuencia"])
        resp = []
        for j, p in enumerate(pedidos):
            panel.prueba = f"referencia ventana {w + 1}: pedido {j + 1}/{len(pedidos)}"
            r = s._post("/v1/completions", pedido_decode(p["ids"], p["P"], K),
                        limite_s)
            resp.append(r["choices"][0])
        ref_ids, ref_lp, bien = referencia_de(pedidos, resp, len(filas))
        n_pedidos += len(pedidos)
        forzados += sum(len(p["ids"]) - p["P"] for p in pedidos)
        panel.anotar(f"eco referencia ventana {w + 1} "
                     f"{'ok ' if bien == len(pedidos) else 'MAL'} {bien}/{len(pedidos)}"
                     f" pedidos con generados = forzados, {len(filas)} filas")
        if bien != len(pedidos):
            raise SystemExit(f"referencia de la ventana {w + 1}: eco distinto")
        m = puntuar(filas, ref_ids, ref_lp)
        panel.anotar(fila_panel(f"verif ventana {w + 1}", m)[1])
        resultados.append(m)
    despues = pasos_por_tamano(s.texto_metricas())
    uno, total = despues[0] - antes[0], despues[1] - antes[1]
    bien = total == forzados and uno >= forzados - n_pedidos
    panel.anotar(f"decode uno por vez {'ok ' if bien else 'MAL'} {total:.0f} pasos "
                 f"(esperados {forzados}: uno por token forzado), {uno:.0f} de 1 token "
                 f"(min {forzados - n_pedidos})")
    return resultados


def parser() -> argparse.ArgumentParser:
    """Los argumentos de verif_exacta_q4.py (la prueba del comando exacto los usa)."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("modo", help="dflash (el unico con verificacion por ahora)")
    ap.add_argument("--url", default="http://localhost:8010")
    ap.add_argument("--carga", type=float, default=420, help="tope para levantar (s)")
    ap.add_argument("--tokens", type=int, default=TOKENS)
    ap.add_argument("--fondo", action="store_true", help="correr desprendido y volver")
    ap.add_argument("--es", action="store_true",
                    help="ventanas en castellano (sin esto, en ingles: DECISIONES 42)")
    ap.add_argument("--esfuerzo", choices=("low", "high"),
                    help="reasoning_effort de la plantilla en las ventanas (por "
                    "defecto high: DECISIONES 42)")
    llaves_q4.agregar(ap)
    return ap


def main() -> None:
    ap = parser()
    a = ap.parse_args()
    if a.modo != "dflash":
        raise SystemExit("verif_exacta_q4: el modo es dflash")
    datos = candado_gpu.datos()
    llaves_q4.aplicar_candidata(a, datos)
    llaves_q4.validar(a, False, datos)
    config = llaves_q4.configuracion(a)
    trabajo = datos / "t" / "verif"
    trabajo.mkdir(parents=True, exist_ok=True)
    avance = trabajo / f"avance_{config}.log"
    if a.fondo:
        candado_gpu.antes_del_fondo()
    al_fondo(avance)
    panel = Panel(f"verif-{config}", avance)
    llaves_q4.revisar_codigo(panel, a.exigir_limpio)
    llaves_q4.revisar_vllm(panel)
    candado_gpu.tomar_en_panel(panel, f"verif_exacta_q4 {config}")
    llaves_q4.prender(a, ya_arriba=False, datos=datos)
    import pruebas_q4

    borrador = None
    if a.tap_hc:  # como en pruebas_q4.py: el borrador con dflash_config.tap_hc
        borrador = pruebas_q4.borrador_con_tap(datos, a.tap_hc)
        os.environ["BORRADOR"] = str(borrador)
        panel.anotar(f"borrador     {borrador} (tap_hc={a.tap_hc})")
    panel.etapa("cargando el tokenizer", None)
    from transformers import AutoTokenizer

    tk = AutoTokenizer.from_pretrained(datos / "q4-tok-oficial", trust_remote_code=True)
    # En ingles (DECISIONES fila 42), salvo --es; con el reasoning_effort de --esfuerzo.
    pruebas_q4.usar_textos(pruebas_q4.idioma(a))
    pruebas_q4.ESFUERZO = pruebas_q4.esfuerzo(a)
    ventanas = [prompt_ids(tk, "\n\n".join([pruebas_q4.DOCUMENTO] * c) + "\n---\n\n"
                           + pruebas_q4.PEDIDOS[n]) for n, c in VENTANAS]
    panel.anotar(f"textos       {pruebas_q4.idioma(a)}, reasoning_effort "
                 f"{pruebas_q4.ESFUERZO}")
    largos = [len(v) for v in ventanas]
    bien = max(largos) + a.tokens > PRESUPUESTO_INDEXADOR + 64
    panel.anotar(f"ventanas     {'ok ' if bien else 'MAL'} prompts {largos} tokens "
                 f"(alguno pasa las {PRESUPUESTO_INDEXADOR} posiciones del indexador)")
    if not bien:
        panel.cerrar()
        raise SystemExit("ningun prompt llega a la seleccion del indexador")
    s = Servidor(a.url, panel)
    if s.arriba():
        raise SystemExit(f"ya hay un servidor en {a.url}: bajarlo antes")
    llaves_q4.revisar_ram(panel)
    carpeta = trabajo / f"volcado_{config}"
    shutil.rmtree(carpeta, ignore_errors=True)
    proc = None
    registro = trabajo / f"servidor_{config}_A.log"
    try:
        panel.anotar("arranque A de 2: dflash con el volcado de la verificacion")
        os.environ["VLLM_Q4_VERIF_VOLCAR"] = str(carpeta)
        proc = levantar("dflash", registro, s, a.carga)
        llaves_q4.revisar(a, vars(pruebas_q4), registro, panel, datos)
        if borrador is not None:
            pruebas_q4.revisar_tap_hc(registro, panel, a.tap_hc, borrador)
        panel.etapa("generando con volcado", 600)
        capturas = generar_con_volcado(s, panel, ventanas, carpeta, a.tokens, 300)
        panel.etapa("bajando vLLM", 60)
        bajar(proc)
        proc = None
        del os.environ["VLLM_Q4_VERIF_VOLCAR"]

        panel.anotar("arranque B de 2: base, pasos de una fila por trace replay")
        registro = trabajo / f"servidor_{config}_B.log"
        proc = levantar("base", registro, s, a.carga, ("--enable-trace-replay",))
        panel.etapa("referencia de una fila", 1200)
        res = referencias(s, panel, capturas, 300)
        todo = {c: np.concatenate([m[c] for m in res]) for c in res[0]}
        ok, fila = fila_panel("verif resumen", todo)
        panel.anotar(fila)
        salida = trabajo / f"verif_{config}.npz"
        np.savez(salida, **todo, ventana=np.concatenate(
            [np.full(len(m["kl"]), w) for w, m in enumerate(res)]))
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
