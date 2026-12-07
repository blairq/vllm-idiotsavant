"""Mascara de posiciones de respuesta del asistente para las ventanas de evaluacion.

Como el 27B (DECISIONES.md: la KL sobre posiciones de prompt no dice nada de un
modelo de chat), la KL se cuenta donde el siguiente token lo escribio el asistente.
Las ventanas de calibracion_q4.py son los ULTIMOS L tokens de una trayectoria de
agente (plantilla ChatML de Qwen4), cortada despues de un turno del asistente.

Un token es de respuesta si esta dentro de un turno ``<|im_start|>assistant\\n`` ...
``<|im_end|>``, sin la cabecera (``<|im_start|>``, el rol y el ``\\n``), con el
``<|im_end|>`` (lo emite el modelo) y sin el ``<think></think>`` vacio que pone la
plantilla (si hubiera razonamiento adentro, cuenta). El ``\\n`` despues de
``<|im_end|>`` no es de nadie. Dos variantes:

- ``incl`` (``<ventanas>_resp.npy``): texto y tool calls del asistente.
- ``texto`` (``<ventanas>_resp_texto.npy``): sin los tokens de ``<tool_call>`` a
  ``</tool_call>`` inclusive.

El tramo antes del primer ``<|im_start|>`` de la ventana es un turno cortado sin su
cabecera: no cuenta (el modelo no ve que es del asistente); se informa cuantos tokens
serian si el turno siguiente es ``tool`` (lo que sigue a una tool call).

Sale un bool [N, L-1]: la posicion p predice el token p+1, y cuenta si ese token es
de respuesta (el formato 2-D que acepta ``referencia.mascara_respuesta``).

    .venv/bin/python tools/idiotsavant/qwen4_looped/mascara_respuesta_q4.py \\
        --ventanas datos/calib.eval.npy --tokenizer datos/q4-tok-oficial
"""

import argparse
import pathlib

import numpy as np


def ids_especiales(tokenizer: str) -> dict:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer, trust_remote_code=True)
    out = {}
    for k in ("<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>",
              "</tool_call>"):
        out[k] = tok.convert_tokens_to_ids(k)
    for k in ("assistant", "tool", "\n"):
        e = tok.encode(k, add_special_tokens=False)
        if len(e) != 1:
            raise SystemExit(f"{k!r} no es un solo token: {e}")
        out[k] = e[0]
    return out


def de_respuesta(fila: np.ndarray, t: dict) -> tuple[np.ndarray, np.ndarray, int]:
    """Por token de la ventana: (de respuesta incl. tool calls, solo texto, tokens del
    turno cortado del principio que serian del asistente)."""
    L = len(fila)
    incl = np.zeros(L, bool)
    texto = np.zeros(L, bool)
    rol, en_llamada, cortado = None, False, 0
    inicio = np.flatnonzero(fila == t["<|im_start|>"])
    if len(inicio) and inicio[0] + 1 < L and fila[inicio[0] + 1] == t["tool"]:
        fin = np.flatnonzero(fila[: inicio[0]] == t["<|im_end|>"])
        cortado = int(fin[-1] + 1) if len(fin) else 0
    i = 0
    while i < L:
        x = fila[i]
        if x == t["<|im_start|>"]:
            rol = int(fila[i + 1]) if i + 1 < L else None
            i += 3 if i + 2 < L and fila[i + 2] == t["\n"] else 2
            en_llamada = False
            continue
        if rol == t["assistant"]:
            if x in (t["<think>"], t["</think>"]):
                i += 1
                continue
            if x == t["<tool_call>"]:
                en_llamada = True
            incl[i] = True
            texto[i] = not en_llamada
            if x == t["</tool_call>"]:
                en_llamada = False
            if x == t["<|im_end|>"]:
                rol = None
        elif x == t["<|im_end|>"]:
            rol = None
        i += 1
    return incl, texto, cortado


def mascaras(ids: np.ndarray, t: dict) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """[N, L-1] por posicion (predice el token p+1) en las dos variantes."""
    N, L = ids.shape
    incl = np.zeros((N, L - 1), bool)
    texto = np.zeros((N, L - 1), bool)
    cortados = []
    for s in range(N):
        a, b, c = de_respuesta(ids[s], t)
        incl[s], texto[s] = a[1:], b[1:]
        cortados.append(c)
    return incl, texto, cortados


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ventanas", required=True, help=".npy int [N, L]")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--hasta", type=int, default=1024,
                    help="cuenta tambien en las primeras N posiciones")
    a = ap.parse_args()
    ids = np.load(a.ventanas).astype(np.int64)
    t = ids_especiales(a.tokenizer)
    incl, texto, cortados = mascaras(ids, t)
    base = pathlib.Path(a.ventanas)
    np.save(base.with_name(base.stem + "_resp.npy"), incl)
    np.save(base.with_name(base.stem + "_resp_texto.npy"), texto)
    h = a.hasta
    print(f"ventana\tresp\tresp_texto\tresp_<{h}\ttexto_<{h}\tcortado_inicio")
    for s in range(len(ids)):
        print(f"{s}\t{incl[s].sum()}\t{texto[s].sum()}\t{incl[s, :h].sum()}\t"
              f"{texto[s, :h].sum()}\t{cortados[s]}")
    print(f"media\t{incl.sum(1).mean():.1f}\t{texto.sum(1).mean():.1f}\t"
          f"{incl[:, :h].sum(1).mean():.1f}\t{texto[:, :h].sum(1).mean():.1f}\t"
          f"{np.mean(cortados):.1f}")
    print(f"-> {base.stem}_resp.npy y {base.stem}_resp_texto.npy [N, L-1] bool")


if __name__ == "__main__":
    main()
