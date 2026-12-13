"""El servidor de la evaluacion: la misma configuracion que el engine del
orquestador, sobre la carpeta servible que se pida, y las preguntas cortas.

El engine (el ``docker-compose.yml`` del Qwen4 en la configuracion del orquestador)
corre ``servir_candidata_q4.py dflash`` con: las llaves de la candidata menos
``Q4_SIN=ple_vram`` (la tabla de n-gramas en RAM fijada), el checkpoint y el
tokenizer de la carpeta servible, la cabeza int8 de ``<carpeta>/cabeza``, el borrador
``<carpeta>/dflash2`` con el tap de su config, ``AGENTE=1``, ``MAX_LEN`` 450.000,
``Q4_NUM_SPEC_TOKENS`` 5 y ``--max-num-seqs 6 --enable-prefix-caching``. Aca se arma
lo mismo con las mismas funciones (``llaves_q4`` y ``servir_candidata_q4.quitar``),
sin ``servir_candidata_q4.py`` (que fuera del contenedor no levanta nada), y se
levanta con ``pruebas_q4.levantar``.

``revisar_servicio`` comprueba con el servidor arriba que sirve ESA carpeta
(``/v1/models``: ``root``), el largo maximo por pedido, los tokens de borrador y los
pedidos a la vez (del registro de vLLM); ``revisar_esfuerzo`` que el
``reasoning_effort`` llega a la plantilla; ``preguntas`` hace las 6 preguntas cortas
de respuesta conocida.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import sys
import time
import urllib.request

AQUI = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent))

import llaves_q4  # noqa: E402

ENGINE = {"max_len": 450_000, "seqs": 6, "k": 5, "sin": "ple_vram"}
SERVIDO = "q4"
URL = "http://127.0.0.1:8010"

# Las 6 de la noche del 10-12 (run_sanity_and_rpg.py), con la respuesta como
# expresion regular sobre el contenido (sin el pensamiento).
PREGUNTAS = (
    ("capital_francia", "¿Cuál es la capital de Francia? Responde en una sola "
     "palabra.", r"par[ií]s"),
    ("aritmetica", "¿Cuánto es 17 * 23? Responde solo el número.", r"\b391\b"),
    ("python_reverse", "En Python, ¿qué devuelve `'hola'[::-1]`? Responde solo el "
     "resultado.", r"aloh"),
    ("http_404", "¿Qué significa el código HTTP 404? Responde en máximo 5 "
     "palabras.", r"not found|no encontrad[oa]"),
    ("planeta_rojo", "¿Qué planeta del sistema solar es conocido como el planeta "
     "rojo? Responde en una palabra.", r"\bmarte\b|\bmars\b"),
    ("primo_despues_19", "¿Cuál es el siguiente número primo después de 19? "
     "Responde solo el número.", r"\b23\b"),
)
# Muestreo de las preguntas: el del card en modo pensamiento (nunca greedy), con
# semilla fija, esfuerzo low y tope de 4.096 tokens.
MUESTREO_PREGUNTAS = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
                      "presence_penalty": 0.0, "repetition_penalty": 1.0,
                      "seed": 20261211}


def revisar_carpeta(modelo: pathlib.Path) -> list[str]:
    """Lo que le falta a la carpeta servible (vacio = esta todo)."""
    faltan = []
    for rel in ("config.json", "model.safetensors.index.json", "tokenizer_config.json",
                "cabeza/lm_head_int8rg.safetensors", "cabeza/lm_head_int8rg.json",
                "cabeza/hess_lm_head.pt.json", "dflash2/config.json",
                "dflash2/model.safetensors"):
        if not (modelo / rel).exists():
            faltan.append(rel)
    if (modelo / "lm_head_int4.safetensors").exists():
        faltan.append("quitar lm_head_int4.safetensors (la cabeza va en int8)")
    return faltan


def preparar(modelo: pathlib.Path, datos: pathlib.Path, max_len: int, seqs: int,
             k: int = ENGINE["k"], sin: str = ENGINE["sin"],
             borrador: pathlib.Path | None = None
             ) -> tuple[argparse.Namespace, tuple[str, ...]]:
    """Pone en el entorno lo del engine sobre ``modelo`` y devuelve (argumentos de
    las llaves, argumentos extra de ``vllm serve``). Corta si algo no se puede
    servir (las mismas validaciones de ``llaves_q4``). ``borrador``: otra carpeta
    DFlash2 en vez de ``<modelo>/dflash2`` (con ``config.json`` y
    ``model.safetensors``)."""
    import pruebas_q4
    import servir_candidata_q4

    faltan = revisar_carpeta(modelo)
    if borrador is not None:
        faltan += [str(borrador / x) for x in ("config.json", "model.safetensors")
                   if not (borrador / x).exists()]
    if faltan:
        raise SystemExit(f"{modelo} no es una carpeta servible: faltan {faltan}")
    ap = argparse.ArgumentParser()
    ap.add_argument("modo")
    llaves_q4.agregar(ap, con_borrador=True)
    a = ap.parse_args(["dflash", "--llaves-candidata", "--modelo", str(modelo),
                       "--borrador", str(borrador or modelo / "dflash2")])
    llaves_q4.aplicar_candidata(a, datos)
    a.quitadas = servir_candidata_q4.quitar(a, sin)
    llaves_q4.prender(a, False, datos)
    os.environ["VLLM_Q4_LM_HEAD_INT8_DIR"] = str(modelo / "cabeza")
    borrador = pruebas_q4.borrador_pedido(a, datos)
    os.environ["BORRADOR"] = str(borrador)
    os.environ["TOKENIZADOR"] = str(modelo)
    os.environ["AGENTE"] = "1"
    os.environ["MAX_LEN"] = str(max_len)
    os.environ["Q4_NUM_SPEC_TOKENS"] = str(k)
    return a, ("--max-num-seqs", str(seqs), "--enable-prefix-caching")


def pedir(url: str, ruta: str, cuerpo: dict | None, tope: float = 60) -> dict:
    req = urllib.request.Request(
        url.rstrip("/") + ruta,
        data=None if cuerpo is None else json.dumps(cuerpo).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=tope) as r:
        return json.loads(r.read())


def valor_en_registro(texto: str, clave: str) -> int | None:
    """El ultimo ``clave: N`` (o ``"clave": N``) del registro de vLLM."""
    hallados = re.findall(rf"['\"]?{clave}['\"]?\s*[:=]\s*(\d+)", texto)
    return int(hallados[-1]) if hallados else None


def revisar_servicio(url: str, log: pathlib.Path, modelo: pathlib.Path,
                     max_len: int, seqs: int, k: int, panel) -> dict:
    """Fila ``servicio``: sirve ``modelo`` con ``max_len``, ``k`` y ``seqs``; corta si
    algo no coincide."""
    modelos = pedir(url, "/v1/models", None).get("data", [])
    m = next((x for x in modelos if x.get("id") == SERVIDO), None)
    raiz = pathlib.Path(str((m or {}).get("root", ""))).resolve()
    largo = (m or {}).get("max_model_len")
    texto = log.read_text(errors="replace")
    k_log = valor_en_registro(texto, "num_speculative_tokens")
    seqs_log = valor_en_registro(texto, "max_num_seqs")
    malos = []
    if m is None:
        malos.append(f"no sirve {SERVIDO}: {[x.get('id') for x in modelos]}")
    if raiz != modelo.resolve():
        malos.append(f"sirve {raiz}, se pidio {modelo.resolve()}")
    if largo != max_len:
        malos.append(f"max_model_len {largo}, se pidio {max_len}")
    if k_log != k:
        malos.append(f"num_speculative_tokens {k_log} en el registro, el engine usa "
                     f"{k} (Q4_NUM_SPEC_TOKENS de servir_q4.sh)")
    if seqs_log != seqs:
        malos.append(f"max_num_seqs {seqs_log} en el registro, se pidio {seqs}")
    panel.anotar(f"servicio     {'ok ' if not malos else 'MAL'} carpeta {raiz}; "
                 f"max_model_len {largo}; borrador k={k_log}; pedidos a la vez "
                 f"{seqs_log}" + (f"; {'; '.join(malos)}" if malos else ""))
    if malos:
        raise SystemExit("el servidor no es el pedido: " + "; ".join(malos))
    return {"root": str(raiz), "max_model_len": largo, "k": k_log, "seqs": seqs_log}


def contar_plantilla(url: str, esfuerzo: str) -> tuple[int, str]:
    """(tokens, texto) del prompt de chat con ``reasoning_effort`` ``esfuerzo``, como
    lo arma el servidor (``/tokenize`` y ``/detokenize``)."""
    r = pedir(url, "/tokenize", {
        "model": SERVIDO, "add_generation_prompt": True,
        "messages": [{"role": "user", "content": "2+2?"}],
        "chat_template_kwargs": {"enable_thinking": True,
                                 "reasoning_effort": esfuerzo}})
    tokens = r.get("tokens") or []
    texto = pedir(url, "/detokenize", {"model": SERVIDO, "tokens": tokens}).get(
        "prompt", "")
    return len(tokens), texto


def revisar_esfuerzo(url: str, esfuerzo: str, panel) -> None:
    """Fila ``esfuerzo``: la plantilla del servidor cambia con ``esfuerzo`` contra
    ``low`` y el texto lo nombra; corta si no (el pedido no le llegaria)."""
    n_bajo, t_bajo = contar_plantilla(url, "low")
    n, t = contar_plantilla(url, esfuerzo)
    ok = t != t_bajo and esfuerzo in t and esfuerzo not in t_bajo
    panel.anotar(f"esfuerzo     {'ok ' if ok else 'MAL'} la plantilla con "
                 f"reasoning_effort={esfuerzo} tiene {n} tokens y lo nombra: "
                 f"{esfuerzo in t}; con low {n_bajo} tokens")
    if not ok:
        raise SystemExit(f"reasoning_effort={esfuerzo} no llega a la plantilla")


def sin_pensamiento(texto: str) -> str:
    return re.sub(r"<think>.*?</think>", "", texto or "", flags=re.S).strip()


def preguntas(url: str, panel, tope: float = 600.0) -> list[dict]:
    """Las 6 preguntas cortas; una fila por pregunta y ``preguntas ok|MAL``. Corta
    con SystemExit si alguna falla."""
    panel.etapa("preguntas cortas", tope)
    limite = time.time() + tope
    out = []
    for nombre, pregunta, patron in PREGUNTAS:
        t0 = time.time()
        r = pedir(url, "/v1/chat/completions", {
            "model": SERVIDO, "messages": [{"role": "user", "content": pregunta}],
            "max_tokens": 4096, **MUESTREO_PREGUNTAS,
            "chat_template_kwargs": {"enable_thinking": True,
                                     "reasoning_effort": "low"}},
            max(5.0, limite - time.time()))
        c = r["choices"][0]
        contenido = sin_pensamiento(c["message"].get("content") or "")
        ok = re.search(patron, contenido, re.I) is not None and \
            c.get("finish_reason") == "stop"
        gen = (r.get("usage") or {}).get("completion_tokens")
        out.append({"id": nombre, "ok": ok, "respuesta": contenido[:200],
                    "fin": c.get("finish_reason"), "generados": gen,
                    "segundos": round(time.time() - t0, 2)})
        panel.anotar(f"pregunta     {'ok ' if ok else 'MAL'} {nombre}: "
                     f"{contenido[:80]!r} (fin {c.get('finish_reason')}, {gen} "
                     f"tokens, se espera /{patron}/)")
    bien = sum(x["ok"] for x in out)
    panel.anotar(f"preguntas    {'ok ' if bien == len(out) else 'MAL'} {bien}/"
                 f"{len(out)} bien")
    if bien != len(out):
        raise SystemExit("las preguntas cortas fallaron: no se sigue")
    return out
