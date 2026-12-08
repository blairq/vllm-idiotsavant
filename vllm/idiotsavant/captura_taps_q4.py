# SPDX-License-Identifier: Apache-2.0
"""Captura de los taps del borrador DFlash2 con el Qwen4 servido SIN especular
(``VLLM_Q4_CAPTURA_TAPS=DIR``), para reentrenar el borrador (DECISIONES fila 49).

Sin especulacion el runner no pide taps (``aux_hidden_state_layers`` vacio). Con la
variable, ``Qwen4ExpModel`` toma en las capas ``target_layer_ids + 1`` (por defecto
19, 23, 27, 31 y 35 + 1, ``VLLM_Q4_CAPTURA_TAPS_CAPAS`` las cambia) la senal
``attn_in_next`` (la de ``_tap_hc``: la entrada de la atencion releida en bf16 con la
HC int8) y la copia a un buffer fijo ``[filas, capas, oculto]`` dentro del tronco
compilado (una copia a una direccion fija: vale en los grafos CUDA por piezas y en los
enteros del decode, como el buffer del MTP).

``despues`` lo llama ``ModelRunner.sample`` (runner V2) en cada paso, despues del
forward y fuera de todo grafo, con las filas reales del lote (``num_tokens``): asi se
capturan el prefill del prompt y cada paso de decode de la generacion, el camino que
se sirve. Solo escribe si existe ``DIR/armado`` (lo crea y lo borra la herramienta
alrededor de cada pedido; trae la primera posicion que interesa, las de antes no se
escriben) y desde el rango 0 de TP (el residuo esta replicado). Un archivo por paso
con filas, ``DIR/c_NNNNNNNN.safetensors``, con

    taps  bf16  [T', capas, oculto]
    ids   int64 [T']   los input_ids (la herramienta los compara con el pedido)
    pos   int64 [T']   sus posiciones

Si el disco de ``DIR`` baja de ``VLLM_Q4_CAPTURA_TAPS_MIN_GB`` (60) GB libres, error:
no sigue callado. Apagada (variable vacia) no se crea el buffer, la traza del tronco
es la de siempre y el runner no llama nada.
"""

from __future__ import annotations

import os
import pathlib
import shutil

import torch

VARIABLE = "VLLM_Q4_CAPTURA_TAPS"
ACTIVO = bool(os.environ.get(VARIABLE, ""))
CAPAS = (19, 23, 27, 31, 35)
TOMA = "attn_in_next"
ARMADO = "armado"
MIN_GB = 60.0
_estado: dict = {"n": 0}


def carpeta() -> pathlib.Path:
    return pathlib.Path(os.environ.get(VARIABLE, ""))


def capas_pedidas() -> tuple[int, ...]:
    """Los ``target_layer_ids`` a capturar (como los declara el borrador)."""
    texto = os.environ.get(f"{VARIABLE}_CAPAS", "")
    if not texto:
        return CAPAS
    return tuple(int(x) for x in texto.split(","))


def ids_del_modelo(capas: tuple[int, ...], n_capas: int) -> dict[int, int]:
    """{indice de capa del modelo: lugar en el buffer}. El id ``i`` del borrador es la
    entrada de la atencion de la capa ``i + 1`` (``eagle3_utils``, ids + 1); la toma
    despues de la ultima capa (el mezclador final) no se captura."""
    if len(set(capas)) != len(capas):
        raise ValueError(f"{VARIABLE}_CAPAS repetidas: {capas}")
    fuera = [c for c in capas if not 0 <= c + 1 < n_capas]
    if fuera:
        raise ValueError(f"{VARIABLE}_CAPAS {fuera}: la capa siguiente no existe "
                         f"(el modelo tiene {n_capas})")
    return {c + 1: k for k, c in enumerate(capas)}


def preparar(n_capas: int, oculto: int, filas: int,
             dtype: torch.dtype) -> tuple[dict[int, int], torch.Tensor]:
    """El mapa de capas y el buffer, en el dispositivo por defecto (el del modelo)."""
    mapa = ids_del_modelo(capas_pedidas(), n_capas)
    buf = torch.zeros(filas, len(mapa), oculto, dtype=dtype)
    _estado["buf"] = buf
    return mapa, buf


def guardar(buf: torch.Tensor, lugar: int, x: torch.Tensor) -> None:
    """Dentro del tronco compilado: la toma de una capa a su lugar del buffer."""
    buf[: x.shape[0], lugar].copy_(x)


def _rango() -> int:
    try:
        from vllm.distributed import get_tensor_model_parallel_rank

        return get_tensor_model_parallel_rank()
    except Exception:
        return 0


def _capturando() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def armado(destino: pathlib.Path | None = None) -> int | None:
    """None sin ``DIR/armado``; si esta, la primera posicion que se escribe (el
    numero que trae el archivo, 0 si esta vacio)."""
    try:
        texto = ((destino or carpeta()) / ARMADO).read_text().strip()
    except FileNotFoundError:
        return None
    return int(texto) if texto else 0


def libre_gb(destino: pathlib.Path) -> float:
    return shutil.disk_usage(destino).free / 1e9


def despues(input_ids: torch.Tensor, positions: torch.Tensor, t: int,
            buf: torch.Tensor | None = None, destino: pathlib.Path | None = None,
            rango: int | None = None) -> pathlib.Path | None:
    """Fuera de los grafos, despues del forward: escribe las ``t`` filas reales del
    paso (prefill o decode) si toca. Devuelve la ruta escrita o None."""
    buf = _estado.get("buf") if buf is None else buf
    if buf is None or t <= 0 or _capturando():
        return None
    destino = destino or carpeta()
    if (_rango() if rango is None else rango) != 0:
        return None
    desde = armado(destino)
    if desde is None:
        return None
    pos = (positions if positions.dim() == 1 else positions[0])[:t].to(torch.int64)
    filas = torch.nonzero(pos >= desde).flatten()
    if filas.numel() == 0:
        return None
    minimo = float(os.environ.get(f"{VARIABLE}_MIN_GB", MIN_GB))
    if libre_gb(destino) < minimo:
        raise RuntimeError(f"{VARIABLE}: quedan {libre_gb(destino):.1f} GB libres en "
                           f"{destino}, minimo {minimo:g}")
    from safetensors.torch import save_file

    datos = {
        "taps": buf[:t][filas].contiguous().cpu(),
        "ids": input_ids[:t].to(torch.int64)[filas].cpu(),
        "pos": pos[filas].cpu(),
    }
    ruta = destino / f"c_{_estado['n']:08d}.safetensors"
    tmp = ruta.with_suffix(".tmp")
    save_file(datos, str(tmp), metadata={"toma": TOMA,
                                         "capas": ",".join(map(str, capas_pedidas()))})
    os.replace(tmp, ruta)
    _estado["n"] += 1
    return ruta
