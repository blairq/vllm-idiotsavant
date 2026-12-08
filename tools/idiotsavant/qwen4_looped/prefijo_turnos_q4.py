"""Caché de prefijos del Qwen4 servido (VLLM_Q4_PREFIJO, DECISIONES 58): la prueba que
cierra la fase 1, sin DFlash2.

    prefijo_turnos_q4.py base --candidata --fondo

Levanta el servidor con ``--prefijo`` (siempre: es lo que se prueba) y, de a un pedido,
greedy:

1. Hashes de hoy (fila informativa): los pedidos de prosa y de código de la batería
   (~1.500 tokens, con su calentamiento, como ``pruebas_q4.bateria``) y la huella de
   sus 300 primeros ids contra la de la candidata sin caché (``HASHES_HOY``). ``AVISO``
   si difieren: el bloque de 4096 (hoy 2080) cambia el recorrido de la KV paginada,
   no la rejilla de los trozos; esos prompts no llenan un bloque y nunca aciertan.
2. Turno 1: texto natural (``--texto1``, recortado a ``--tokens-turno1`` tokens del
   texto) y un pedido; ``--tokens-respuesta`` generados. Sal de caché ``a``.
3. Turno 2: el turno 1, su respuesta como mensaje del asistente (sin el pensamiento) y
   un mensaje nuevo (``--texto2``, ``--tokens-turno2`` tokens). Antes de medir, la
   cuenta del acierto esperado: ⌊min(compartido, P1, P2 − 1) / bloque⌋ · bloque (solo
   se guarda el prompt del turno 1, en bloques enteros); corta si da menos de dos
   bloques.
4. Turno 2 con caché (sal ``a``), sin caché (sal ``b``, la misma secuencia releída
   entera) y otra vez sin caché (sal ``c``, ``repite``). La sal (``cache_salt`` de
   vLLM) cambia los hashes de los bloques: ``b`` y ``c`` no pueden acertar nada.

Filas: ``turnos`` (largos y acierto esperado), ``acierto`` (de
``vllm:prefix_cache_hits`` de /metrics: el turno con caché acierta lo esperado, los
sin caché 0), ``turno 2`` (con caché = sin caché: mismos ids y hash; criterio de
aceptación), ``repite`` (sin caché = sin caché), ``lectura`` (tiempo al primer token
del turno 2 con y sin acierto) y ``memoria KV`` (tokens de KV que reserva vLLM con el
bloque de 4096 contra la última fila de la candidata sin caché en pruebas.tsv: el costo
fijo del bloque). Una fila en ``datos/t/prefijo.tsv``.

El texto solo va al servidor local: no se escribe en ningún archivo ni adjunto.
"""

import argparse
import csv
import pathlib
import re
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
import candado_gpu  # noqa: E402
import llave_prefijo_q4  # noqa: E402
import llaves_q4  # noqa: E402
import pruebas_q4 as pq  # noqa: E402
import registro_servidor  # noqa: E402
from panel_q4 import Panel, al_fondo, bajar, para_archivo  # noqa: E402

RAIZ = pathlib.Path(__file__).resolve().parents[3]
DOCS = RAIZ / "docs" / "idiotsavant" / "qwen4_looped"
# La candidata sin caché de prefijos (DECISIONES, bloque candidata y fila 43).
HASHES_HOY = {"prosa": "4bb720dd19", "codigo": "e1ec3d5d3c"}
BLOQUE = 4096
PEDIDO1 = "Resumí en cinco puntos lo que dice el texto de arriba."
PEDIDO2 = ("Con lo que resumiste y este otro texto, decí qué tienen en común y qué "
           "queda pendiente, en cinco puntos.")
SALES = {"caliente": "a", "frio": "b", "frio2": "c"}
COLUMNAS = ["fecha", "modo", "commit", "sucio", "p1", "p2", "compartido",
            "acierto_esperado", "acierto", "aciertos_frio", "t_caliente", "t_frio",
            "igual", "repite", "hash_turno2", "hash_prosa", "hash_codigo", "kv_tokens",
            "kv_referencia", "bloque"]


def comun(a: list[int], b: list[int]) -> int:
    """Largo del prefijo común de dos listas de ids."""
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def acierto_esperado(p1: list[int], p2: list[int], bloque: int = BLOQUE) -> int:
    """Tokens que el turno 2 tiene que acertar: solo se guarda el prompt del turno 1
    en bloques enteros y vLLM relee al menos el último token del turno 2."""
    tope = min(comun(p1, p2), len(p1), len(p2) - 1)
    return max(tope, 0) // bloque * bloque


def aciertos(texto_metricas: str) -> float:
    """Suma de ``vllm:prefix_cache_hits_total`` (tokens) en el texto de /metrics."""
    total = 0.0
    for m in re.finditer(r"^vllm:prefix_cache_hits_total(?:\{[^}]*\})? (\S+)$",
                         texto_metricas, re.M):
        total += float(m.group(1))
    return total


def kv_de_referencia(registro: pathlib.Path, modo: str) -> tuple[int, str, str] | None:
    """(tokens de KV, bloque, fecha) de la última fila de ``modo`` en pruebas.tsv con
    kv_tokens, o None."""
    if not registro.exists():
        return None
    mejor = None
    with registro.open() as f:
        for fila in csv.DictReader(f, delimiter="\t"):
            if fila.get("modo") == modo and (fila.get("kv_tokens") or "").isdigit():
                mejor = (int(fila["kv_tokens"]), fila.get("bloque_atencion") or "?",
                         fila.get("fecha") or "?")
    return mejor


def fila_memoria(kv: int | None, ref: tuple[int, str, str] | None,
                 bloque: int | None) -> tuple[str, str]:
    """(marca, fila) de memoria KV: el costo fijo del bloque contra la referencia."""
    if kv is None:
        return "MAL", "memoria KV   MAL sin 'GPU KV cache size' en el registro"
    if ref is None:
        return "AVISO", (f"memoria KV   AVISO {kv} tokens con bloque {bloque}; sin "
                         "fila de referencia sin caché en pruebas.tsv")
    d = kv - ref[0]
    return "ok ", (f"memoria KV   {kv} tokens con bloque {bloque} contra {ref[0]} con "
                   f"bloque {ref[1]} ({ref[2]}): {d:+d} tokens "
                   f"({100 * d / ref[0]:+.1f} %), el costo fijo del bloque")


def fila_hashes(hashes: dict[str, str]) -> tuple[str, str]:
    """(marca, fila) de la comparación informativa con los hashes de hoy."""
    partes = [f"{t} {hashes.get(t, '-')} (hoy {h})" for t, h in HASHES_HOY.items()]
    igual = all(hashes.get(t) == h for t, h in HASHES_HOY.items())
    if igual:
        return "ok ", "hashes hoy   ok  " + ", ".join(partes)
    return "AVISO", ("hashes hoy   AVISO " + ", ".join(partes) + "; informativa: el "
                     "bloque 4096 (hoy 2080) cambia el recorrido de la KV paginada; "
                     "no es el criterio de aceptación")


def recortar(tk, texto: str, n: int) -> str:
    """Los primeros ``n`` tokens de ``texto`` como texto."""
    ids = tk.encode(texto, add_special_tokens=False)
    if len(ids) < n:
        raise SystemExit(f"el texto tiene {len(ids)} tokens, se piden {n}")
    return tk.decode(ids[:n])


def render(tk, mensajes: list[dict]) -> list[int]:
    ids = tk.apply_chat_template(mensajes, add_generation_prompt=True, tokenize=True,
                                 reasoning_effort=pq.ESFUERZO)
    if hasattr(ids, "keys"):
        ids = ids["input_ids"]
    return list(ids[0] if ids and isinstance(ids[0], list) else ids)


def turnos(tk, a) -> tuple[list[dict], str, str]:
    """Mensaje del turno 1 y los dos textos del turno 2 (sin la respuesta)."""
    t1 = recortar(tk, pathlib.Path(a.texto1).read_text(), a.tokens_turno1)
    t2 = recortar(tk, pathlib.Path(a.texto2).read_text(), a.tokens_turno2)
    return [{"role": "user", "content": f"{t1}\n---\n\n{PEDIDO1}"}], t2, PEDIDO2


def respuesta_visible(texto: str) -> str:
    """Lo que un cliente de agente reenvía del asistente: sin el pensamiento."""
    return texto.split("</think>")[-1].strip() or "(sin respuesta)"


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("modo", choices=("base",), help="fase 1: sin DFlash2")
    ap.add_argument("--url", default="http://localhost:8010")
    ap.add_argument("--carga", type=float, default=300, help="tope para levantar (s)")
    ap.add_argument("--segundos", type=float, default=600,
                    help="tope de los pedidos (s)")
    ap.add_argument("--texto1", default=str(DOCS / "ESTADO.md"))
    ap.add_argument("--texto2", default=str(DOCS / "PLAN.md"))
    ap.add_argument("--tokens-turno1", type=int, default=20_000)
    ap.add_argument("--tokens-turno2", type=int, default=1_000)
    ap.add_argument("--tokens-respuesta", type=int, default=300)
    ap.add_argument("--fondo", action="store_true", help="correr desprendido y volver")
    llaves_q4.agregar(ap)
    return ap


def main() -> None:
    ap = parser()
    a = ap.parse_args()
    a.prefijo = True
    llaves_q4.aplicar_candidata(a)
    llaves_q4.validar(a, False, candado_gpu.datos())
    datos = candado_gpu.datos()
    config = llaves_q4.configuracion(a)
    nombre = config + "+turnos"
    if a.fondo:
        candado_gpu.antes_del_fondo(cola=True)
    registro_avance = datos / "t" / f"avance_{para_archivo(nombre)}.log"
    al_fondo(registro_avance)
    panel = Panel(nombre, registro_avance)
    sello = time.strftime("%Y%m%d-%H%M%S")
    codigo = llaves_q4.revisar_codigo(panel, a.exigir_limpio)
    llaves_q4.revisar_vllm(panel)
    espera = candado_gpu.espera_de_cola()
    if candado_gpu.tomar_en_panel(panel, f"prefijo_turnos_q4 {nombre}", espera):
        codigo = llaves_q4.revisar_codigo(panel, a.exigir_limpio)
    candado_gpu.revisar_placas(panel, espera=min(espera, 120))

    panel.etapa("cargando el tokenizer", None)
    from transformers import AutoTokenizer

    tk = AutoTokenizer.from_pretrained(datos / "q4-tok-oficial", trust_remote_code=True)
    mensajes1, texto2, pedido2 = turnos(tk, a)
    ids1 = render(tk, mensajes1)
    if len(ids1) < 2 * BLOQUE + 1:
        panel.anotar(f"turnos       MAL turno 1 de {len(ids1)} tokens: hacen falta "
                     f"más de {2 * BLOQUE}")
        panel.cerrar()
        raise SystemExit("turno 1 corto: --tokens-turno1")

    s = pq.Servidor(a.url, panel)
    fila = {"fecha": time.strftime("%F %T"), "modo": config,
            "commit": codigo["commit"], "sucio": codigo["sucio"]}
    llaves_q4.prender(a, False, datos)
    log = datos / "t" / f"servidor_{para_archivo(nombre)}_{sello}.log"
    panel.anotar(f"sello        {sello}: servidor {log.name}")
    proc = None
    falla: BaseException | None = None
    try:
        if s.arriba():
            raise SystemExit(f"ya hay un servidor en {a.url}: bajarlo")
        llaves_q4.revisar_ram(panel)
        proc = pq.levantar(a.modo, log, s, a.carga)
        candado_gpu.anotar_memoria(panel, "con vLLM arriba")
        llaves_q4.revisar(a, vars(pq), log, panel, datos)
        texto = registro_servidor.leer(log)
        kv, _ = pq.kv_del_registro(log)
        r = llave_prefijo_q4.rejilla(texto)
        bloque = r[1] if r else None
        if bloque != BLOQUE:
            raise SystemExit(f"bloque {bloque}, la prueba cuenta con {BLOQUE}")
        sin_prefijo = argparse.Namespace(**{**vars(a), "prefijo": False})
        ref = kv_de_referencia(datos / "t" / "pruebas.tsv",
                               llaves_q4.configuracion(sin_prefijo))
        marca, texto_fila = fila_memoria(kv, ref, bloque)
        panel.anotar(texto_fila)
        fila.update(kv_tokens=kv or "", bloque=bloque,
                    kv_referencia=ref[0] if ref else "")

        panel.etapa("hashes de hoy", a.segundos)
        limite = time.perf_counter() + a.segundos
        hashes = {}
        for tipo in HASHES_HOY:
            ids = pq.prompt_ids(tk, pq.DOCUMENTO + "\n---\n\n" + pq.PEDIDOS[tipo])
            s.generar(f"{tipo}: calentamiento", pq.prompt_calentar(tk, ids), 1, limite)
            g = s.generar(tipo, ids, 300, limite)
            hashes[tipo] = pq.huella(g["ids"])
        marca, texto_fila = fila_hashes(hashes)
        panel.anotar(texto_fila)
        fila.update(hash_prosa=hashes["prosa"], hash_codigo=hashes["codigo"])

        panel.etapa("turnos", a.segundos)
        limite = time.perf_counter() + a.segundos
        g1 = s.generar("turno 1", ids1, a.tokens_respuesta, limite,
                       muestreo={"cache_salt": SALES["caliente"]})
        mensajes2 = mensajes1 + [
            {"role": "assistant", "content": respuesta_visible(g1["texto"])},
            {"role": "user", "content": f"{texto2}\n---\n\n{pedido2}"}]
        ids2 = render(tk, mensajes2)
        esperado = acierto_esperado(ids1, ids2)
        compartido = comun(ids1, ids2)
        ok = esperado >= 2 * BLOQUE and not g1["cortado"]
        panel.anotar(f"turnos       {'ok ' if ok else 'MAL'} P1 {len(ids1)}, P2 "
                     f"{len(ids2)}, compartido {compartido}, acierto esperado "
                     f"{esperado} (bloque {BLOQUE}); respuesta 1: {g1['generados']}")
        fila.update(p1=len(ids1), p2=len(ids2), compartido=compartido,
                    acierto_esperado=esperado)
        if not ok:
            raise SystemExit("el turno 2 no comparte dos bloques con el turno 1")

        res, hits = {}, {}
        for clave, sal in SALES.items():
            antes = aciertos(s.texto_metricas())
            res[clave] = s.generar(f"turno 2 {clave}", ids2, a.tokens_respuesta,
                                   limite, muestreo={"cache_salt": sal})
            hits[clave] = aciertos(s.texto_metricas()) - antes
            if res[clave]["pp"] is None or res[clave]["cortado"]:
                raise SystemExit(f"turno 2 {clave}: no terminó en el tope")
        ok = hits["caliente"] == esperado and hits["frio"] == hits["frio2"] == 0
        panel.anotar(f"acierto      {'ok ' if ok else 'MAL'} con caché "
                     f"{hits['caliente']:.0f} de {esperado} esperados; sin caché "
                     f"{hits['frio']:.0f} y {hits['frio2']:.0f} (0 esperados)")
        h = {k: pq.huella(v["ids"]) for k, v in res.items()}
        igual = res["caliente"]["ids"] == res["frio"]["ids"]
        repite = res["frio"]["ids"] == res["frio2"]["ids"]
        panel.anotar(f"turno 2      {'ok ' if igual else 'MAL'} con caché = releyendo:"
                     f" {res['caliente']['generados']} y {res['frio']['generados']} "
                     f"tokens, hash {h['caliente']} / {h['frio']}")
        panel.anotar(f"repite       {'ok ' if repite else 'MAL'} releyendo dos veces: "
                     f"hash {h['frio']} / {h['frio2']}")
        t = {k: len(ids2) / v["pp"] for k, v in res.items()}
        panel.anotar(f"lectura      turno 2 con caché {t['caliente']:.2f} s "
                     f"({len(ids2) - hits['caliente']:.0f} tokens leídos), sin caché "
                     f"{t['frio']:.2f} / {t['frio2']:.2f} s ({len(ids2)} tokens)")
        fila.update(acierto=f"{hits['caliente']:.0f}",
                    aciertos_frio=f"{hits['frio']:.0f}/{hits['frio2']:.0f}",
                    t_caliente=f"{t['caliente']:.3f}", t_frio=f"{t['frio']:.3f}",
                    igual=igual, repite=repite, hash_turno2=h["caliente"])
        if not (ok and igual and repite):
            raise SystemExit("caché de prefijos: acierto o bits distintos (ver filas)")
    except BaseException as e:
        falla = e
        raise
    finally:
        if falla is not None:
            motivo = (str(falla).strip().splitlines() or [type(falla).__name__])[0]
            panel.anotar(f"fallo        MAL {motivo[:120]} | servidor: "
                         f"{pq.ultimo_error(log)}")
        if proc is not None:
            panel.etapa("bajando vLLM", 60)
            bajar(proc)
        panel.cerrar()
        if len(fila) > 4:
            llaves_q4.agregar_fila(datos / "t" / "prefijo.tsv", COLUMNAS, fila)


if __name__ == "__main__":
    import panel_q4

    panel_q4.principal(main)
