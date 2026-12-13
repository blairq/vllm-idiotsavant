"""Los datos de entrenamiento del borrador DFlash2 (captura_dflash2_q4.py y
entrenar_dflash2_q4.py): de donde salen las secuencias, cuales se apartan, y el
formato de cada muestra capturada.

Una secuencia es ``prompt`` + ``resp`` (ids): la respuesta la genero el Qwen4 servido
(la candidata, sin DFlash2). Solo la respuesta lleva perdida; del prompt se guardan
las ultimas ``contexto`` posiciones (las que lee la ventana del borrador).

Muestra (``m_<id>.safetensors``, una por secuencia), posiciones ``inicio .. fin-1``
de la secuencia (``fin`` = largo total):

    taps     bf16  [n, capas, 2048]  attn_in_next de las capas target_layer_ids
    tokens   int64 [n]                los ids de esas posiciones
    top_ids  int32 [n, k]             top-k del target que predice el token t + 1
    top_lp   fp16  [n, k]             sus logprobs (la ultima fila, ceros)
    perdida  uint8 [n]                1 si el token t + 1 es de la respuesta

con metadatos ``id``, ``grupo``, ``tarea``, ``apartado``, ``inicio``, ``prompt``
(largo del prompt), ``fin``.
"""

from __future__ import annotations

import dataclasses
import glob
import hashlib
import json
import os
import pathlib

import numpy as np

IM_START, IM_END = 248045, 248046
K_TOP = 16
CONTEXTO = 2048
CAPAS = (19, 23, 27, 31, 35)
OCULTO = 2048
BYTES_TAP = 2  # bf16
# Tareas de opencode apartadas (comparacion de borradores, nunca entrenadas): una de
# arreglo, una de refactor, una web y una de leer dos archivos.
OPENCODE_APARTADAS = frozenset({"fix_bug", "rename_refactor", "web_newsletter",
                                "two_files_summary"})
PENSAR_APARTADO = 0.15   # fraccion de tareas de pensar_q4 apartadas (por huella)


@dataclasses.dataclass
class Item:
    id: str
    grupo: str
    tarea: str
    prompt: list[int]
    resp: list[int] | None = None   # None: la genera el servidor
    apartado: bool = False
    semilla: int = 0
    # sampling of the recorded opencode request (MUESTREO_GRABADO keys), or None
    muestreo: dict | None = None

    def largo(self) -> int:
        return len(self.prompt) + len(self.resp or [])


def bytes_por_posicion(capas: int = len(CAPAS), oculto: int = OCULTO,
                       k: int = K_TOP) -> int:
    """Lo que ocupa una posicion guardada en una muestra."""
    return capas * oculto * BYTES_TAP + 8 + k * (4 + 2) + 1


CONTEXTO_MIN = 256
RAZON_CONTEXTO = 1.0


def tramo(prompt: int, fin: int, contexto: int = CONTEXTO,
          minimo: int = CONTEXTO_MIN, razon: float = RAZON_CONTEXTO
          ) -> tuple[int, int]:
    """Posiciones que se guardan: toda la respuesta y, antes, hasta ``contexto`` del
    prompt (la ventana del borrador), pero no mas que ``razon`` veces la respuesta
    (con ``minimo``): un pedido de agente de 100 tokens de respuesta no se lleva 2.048
    de contexto. Las anclas cercanas al comienzo ven entonces menos contexto que al
    servir (el entrenador marca lo que falta como fuera de la ventana)."""
    resp = fin - prompt
    ctx = min(contexto, max(minimo, int(razon * resp)))
    return max(0, prompt - ctx), fin


def _apartado_por_huella(clave: str, fraccion: float) -> bool:
    h = int(hashlib.sha1(clave.encode()).hexdigest()[:8], 16)
    return h / 0xFFFFFFFF < fraccion


# ----------------------------------------------------------------- opencode


def ids_del_sse(sse: str) -> list[int] | None:
    """Los ``prompt_token_ids`` del primer trozo del SSE que los trae."""
    for linea in sse.splitlines():
        if not linea.startswith("data:"):
            continue
        dato = linea[5:].strip()
        if not dato or dato == "[DONE]" or "prompt_token_ids" not in dato:
            continue
        try:
            t = json.loads(dato)
        except ValueError:
            continue
        ids = t.get("prompt_token_ids")
        for c in t.get("choices") or []:
            ids = ids or c.get("prompt_token_ids")
        if ids:
            return [int(x) for x in ids]
    return None


def de_pedido(fila: dict) -> tuple[list[int], list[int]] | None:
    """(prompt, respuesta) de una fila de ``pedidos.jsonl`` del Grabador, o None si no
    es un pedido de chat bueno con los ids de los dos lados."""
    if not str(fila.get("ruta", "")).endswith("/chat/completions"):
        return None
    if fila.get("estado") != 200:
        return None
    resp = (fila.get("respuesta") or {})
    if resp.get("error") or not resp.get("token_ids"):
        return None
    prompt = ids_del_sse(fila.get("sse") or "")
    if not prompt:
        return None
    return prompt, [int(x) for x in resp["token_ids"]]


MUESTREO_GRABADO = ("temperature", "top_p", "top_k", "min_p", "presence_penalty",
                    "repetition_penalty", "frequency_penalty")


def muestreo_grabado(fila: dict) -> dict | None:
    """The sampling values the recorded request carried (``pedido``), or None."""
    pedido = fila.get("pedido") or {}
    m = {k: pedido[k] for k in MUESTREO_GRABADO if k in pedido}
    return m or None


def de_opencode(raiz: pathlib.Path, corridas: str = "*"
                ) -> tuple[list[Item], dict]:
    """Un Item por pedido de chat de cada sesion grabada (``*/sesiones/*/pedidos.jsonl``
    bajo ``raiz``; ``corridas``: patron glob de las carpetas de corrida, p. ej.
    ``*q4-rdsm-*``). Cada pedido se captura con su prompt entero: su respuesta es la
    unica generada por el modelo en esa secuencia (el historial lo re-arma la
    plantilla). Devuelve tambien cuentas para las filas."""
    items: list[Item] = []
    cuenta = {"archivos": 0, "filas": 0, "sin_ids": 0, "repetidos": 0}
    vistos: set[str] = set()
    patron = raiz / corridas / "sesiones" / "*" / "pedidos.jsonl"
    for ruta in sorted(glob.glob(str(patron))):
        cuenta["archivos"] += 1
        p = pathlib.Path(ruta)
        tarea, corrida = p.parent.name, p.parent.parent.parent.name
        clave = hashlib.sha1(corrida.encode()).hexdigest()[:8]
        with open(ruta) as f:
            for linea in f:
                if not linea.strip():
                    continue
                fila = json.loads(linea)
                if not str(fila.get("ruta", "")).endswith("/chat/completions"):
                    continue
                cuenta["filas"] += 1
                par = de_pedido(fila)
                if par is None:
                    cuenta["sin_ids"] += 1
                    continue
                huella = hashlib.sha1(np.asarray(par[0] + par[1], np.int64)
                                      .tobytes()).hexdigest()
                if huella in vistos:
                    cuenta["repetidos"] += 1
                    continue
                vistos.add(huella)
                items.append(Item(
                    id=f"oc-{clave}-{tarea}-{fila.get('n', len(items))}",
                    grupo="agente", tarea=tarea, prompt=par[0], resp=par[1],
                    apartado=tarea in OPENCODE_APARTADAS,
                    muestreo=muestreo_grabado(fila)))
    return items, cuenta


# ----------------------------------------------------------------- generadas


def de_pensar(tareas_jsonl: pathlib.Path, prompt_de, repeticiones: int = 1
              ) -> list[Item]:
    """Las tareas de pensar_q4 (``tareas.jsonl``) a generar con ``prompt_de(mensajes,
    herramientas)`` (ids con reasoning_effort high). Se aparta una fraccion por
    huella del id, igual en cada corrida."""
    items = []
    with open(tareas_jsonl) as f:
        tareas = [json.loads(x) for x in f if x.strip()]
    for t in tareas:
        ids = prompt_de(t["mensajes"], t.get("herramientas"))
        aparte = _apartado_por_huella(t["id"], PENSAR_APARTADO)
        for r in range(repeticiones):
            items.append(Item(id=f"pe-{t['id']}-{r}", grupo=f"pensar_{t['grupo']}",
                              tarea=t["id"], prompt=ids, apartado=aparte, semilla=r))
    return items


def de_swe(banco_jsonl: pathlib.Path, prompt_de, apartado: bool,
           perfil: str = "coder") -> list[Item]:
    """Los pedidos de agente de un banco de ``armar_banco_codigo.py`` (trayectorias
    de SWE-rebench con herramientas, cortadas justo antes de un turno del asistente;
    la receta del borrador del 27B), a generar: grupo ``agente``, la tarea es el repo,
    ``apartado`` para todo el banco (el de evaluacion, de repos excluidos del de
    entrenamiento). ``muestreo`` declara el perfil de opencode con que se capturan
    (``{"perfil": ...}``; ``captura_dflash2_q4.perfil_de``) y ``prompt_de(mensajes,
    herramientas)`` arma los ids con el esfuerzo de ese perfil."""
    items = []
    with open(banco_jsonl) as f:
        for linea in f:
            if not linea.strip():
                continue
            b = json.loads(linea)
            ids = prompt_de(b["messages"], b.get("tools") or None)
            items.append(Item(id=f"swe-{b['id']}", grupo="agente", tarea=b["repo"],
                              prompt=ids, apartado=apartado,
                              muestreo={"perfil": perfil}))
    return items


def de_genericos(banco_jsonl: pathlib.Path, prompt_de, vuelta: int,
                 con_apartados: bool) -> list[Item]:
    """Los pedidos genericos de ``dflash2_genericos.py armar`` (codigo suelto, prosa,
    documento largo) de la ``vuelta`` pedida, y los apartados (``vuelta`` 0) si
    ``con_apartados``; ``vuelta`` 0 da solo los apartados. El grupo es el tipo, la
    tarea la fuente, ``muestreo`` declara el perfil y ``prompt_de(mensajes,
    perfil)`` arma los ids."""
    items = []
    with open(banco_jsonl) as f:
        for linea in f:
            if not linea.strip():
                continue
            b = json.loads(linea)
            if b["apartado"] != (b["vuelta"] == 0):
                raise ValueError(f"{b['id']}: apartado {b['apartado']} en la vuelta "
                                 f"{b['vuelta']}")
            if not (b["vuelta"] == vuelta or (b["apartado"] and con_apartados)):
                continue
            items.append(Item(id=b["id"], grupo=b["tipo"], tarea=b["fuente"],
                              prompt=prompt_de(b["messages"], b["perfil"]),
                              apartado=b["apartado"],
                              muestreo={"perfil": b["perfil"]}))
    return items


def de_textos(prompt_de, repeticiones: int = 1) -> list[Item]:
    """Los prompts de dflash2_textos, a generar."""
    import dflash2_textos as T

    items = []
    for grupo, lista in T.GRUPOS.items():
        for i, texto in enumerate(lista):
            ids = prompt_de([{"role": "user", "content": texto}], None)
            for r in range(repeticiones):
                items.append(Item(id=f"tx-{grupo}-{i}-{r}", grupo=grupo,
                                  tarea=f"{grupo}-{i}", prompt=ids,
                                  apartado=(grupo, i) in T.APARTADOS, semilla=r))
    return items


# ----------------------------------------------------------------- muestras


def nombre_muestra(item_id: str) -> str:
    seguro = "".join(c if c.isalnum() or c in "-_." else "_" for c in item_id)
    return f"m_{seguro}.safetensors"


def armar_muestra(item: Item, ini: int, taps, tops: dict) -> dict:
    """Los arreglos de la muestra.

    Args:
        item: con ``resp``.
        ini: primera posicion guardada (``tramo``).
        taps: [L - ini, capas, oculto] (torch bf16): las posiciones ini .. L-1.
        tops: ``kl_servido_q4.de_respuesta`` de la secuencia entera: ``top_ids`` y
            ``top_lp`` [L - 1, k] (la fila t predice el token t + 1).

    Returns:
        {"tensores": {...}, "meta": {...}}
    """
    import torch

    seq = item.prompt + (item.resp or [])
    L, P = len(seq), len(item.prompt)
    fin = L
    n = fin - ini
    if not 0 <= ini < P or taps.shape[0] != n:
        raise ValueError(f"{item.id}: {taps.shape[0]} filas de taps para el tramo "
                         f"{ini}..{L} (prompt {P})")
    if tops["top_ids"].shape[0] != L - 1:
        raise ValueError(f"{item.id}: top-k de {tops['top_ids'].shape[0]} posiciones "
                         f"para {L} tokens")
    k = tops["top_ids"].shape[1]
    top_ids = np.zeros((n, k), np.int32)
    top_lp = np.zeros((n, k), np.float16)
    top_ids[: n - 1] = tops["top_ids"][ini: fin - 1]
    top_lp[: n - 1] = tops["top_lp"][ini: fin - 1]
    perdida = np.zeros(n, np.uint8)
    # la fila t (absoluta) predice t + 1: lleva perdida si t + 1 >= P
    perdida[max(P - 1 - ini, 0): n - 1] = 1
    tensores = {
        "taps": taps.contiguous(),
        "tokens": torch.tensor(seq[ini:fin], dtype=torch.int64),
        "top_ids": torch.from_numpy(top_ids),
        "top_lp": torch.from_numpy(top_lp),
        "perdida": torch.from_numpy(perdida),
    }
    meta = {"id": item.id, "grupo": item.grupo, "tarea": item.tarea,
            "apartado": "1" if item.apartado else "0", "inicio": str(ini),
            "prompt": str(P), "fin": str(fin)}
    return {"tensores": tensores, "meta": meta}


def escribir_muestra(carpeta: pathlib.Path, muestra: dict) -> pathlib.Path:
    from safetensors.torch import save_file

    ruta = carpeta / nombre_muestra(muestra["meta"]["id"])
    tmp = ruta.with_suffix(".tmp")
    save_file(muestra["tensores"], str(tmp), metadata=muestra["meta"])
    os.replace(tmp, ruta)
    return ruta


def leer_meta(ruta) -> dict:
    from safetensors import safe_open

    with safe_open(str(ruta), "pt", device="cpu") as f:
        return dict(f.metadata() or {})


def leer_muestra(ruta, dispositivo: str = "cpu") -> tuple[dict, dict]:
    """(tensores, meta) de una muestra; valida formas y alineacion."""
    from safetensors import safe_open

    with safe_open(str(ruta), "pt", device=dispositivo) as f:
        meta = dict(f.metadata() or {})
        t = {k: f.get_tensor(k) for k in f.keys()}  # noqa: SIM118
    n = t["tokens"].shape[0]
    ini, fin = int(meta["inicio"]), int(meta["fin"])
    if fin - ini != n or t["taps"].shape[0] != n or t["top_ids"].shape[0] != n:
        raise ValueError(
            f"{ruta}: formas desalineadas ({n} tokens, tramo {ini}..{fin})")
    return t, meta


def listar_muestras(carpeta: pathlib.Path) -> list[pathlib.Path]:
    return sorted(pathlib.Path(carpeta).glob("m_*.safetensors"))
