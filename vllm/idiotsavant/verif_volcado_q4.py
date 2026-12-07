# SPDX-License-Identifier: Apache-2.0
"""Volcado de los logits de la verificacion (``VLLM_Q4_VERIF_VOLCAR=DIR``), para la
prueba de exactitud ``verif_exacta_q4.py``.

``ModelRunner.sample`` (runner V2) lo llama con la llave prendida, despues de
``compute_logits`` y antes de la gramatica y del rejection sampler, solo en los pasos
con borradores. Por paso escribe ``DIR/r{rango}_{n:06d}.npz`` con, por cada fila de
logits del lote (las de todos los pedidos, tambien las que se rechazan):

- ``pedido`` (indice del pedido en el lote) y ``req_ids`` (sus nombres);
- ``pos`` y ``tok``: posicion y token de entrada de la fila (la fila predice pos + 1);
- ``padre``: la fila padre dentro del pedido en este paso (-1 = la raiz, el ultimo
  aceptado). En lista es la fila anterior; si el lote trae ``padre_filas`` (arbol, la
  segunda etapa), ese;
- ``top_ids`` y ``top_lp``: las ``TOP`` mayores log-probabilidades (fp32) de la fila.

Con la llave apagada no se llama (una condicion en ``sample``). Sin tope de pasos el
disco se llena: ``VLLM_Q4_VERIF_VOLCAR_MAX`` (4096 por defecto) y despues corta con
error, no sigue callado.
"""

from __future__ import annotations

import os
import pathlib

import numpy as np
import torch

TOP = 64
_n = 0


def _rango() -> int:
    try:
        from vllm.distributed import get_tensor_model_parallel_rank

        return get_tensor_model_parallel_rank()
    except Exception:
        return 0


def padres_lista(cu: np.ndarray) -> np.ndarray:
    """``padre`` de lista para filas agrupadas por pedido segun ``cu`` (acumulado)."""
    padre = np.arange(-1, int(cu[-1]) - 1, dtype=np.int32)
    padre[cu[:-1][np.diff(cu) > 0]] = -1
    return padre


def volcar(logits: torch.Tensor, input_batch, destino: str) -> pathlib.Path | None:
    global _n
    if input_batch.num_reqs == 0 or input_batch.num_draft_tokens == 0:
        return None
    tope = int(os.environ.get("VLLM_Q4_VERIF_VOLCAR_MAX", "4096"))
    if _n >= tope:
        raise RuntimeError(f"VLLM_Q4_VERIF_VOLCAR: mas de {tope} pasos volcados")
    cu = input_batch.cu_num_logits_np[: input_batch.num_reqs + 1].astype(np.int64)
    n = int(cu[-1])
    idx = input_batch.logits_indices[:n]
    lp = torch.log_softmax(logits[:n].float(), dim=-1)
    top_lp, top_ids = lp.topk(min(TOP, lp.shape[-1]), dim=-1)
    padre = getattr(input_batch, "padre_filas", None)
    padre = (padres_lista(cu) if padre is None
             else np.asarray(padre.cpu() if torch.is_tensor(padre) else padre,
                             np.int32)[:n])
    carpeta = pathlib.Path(destino)
    carpeta.mkdir(parents=True, exist_ok=True)
    ruta = carpeta / f"r{_rango()}_{_n:06d}.npz"
    np.savez(ruta,
             pedido=np.repeat(np.arange(len(cu) - 1), np.diff(cu)).astype(np.int32),
             req_ids=np.array(list(input_batch.req_ids[: input_batch.num_reqs])),
             pos=input_batch.positions[idx].cpu().numpy().astype(np.int64),
             tok=input_batch.input_ids[idx].cpu().numpy().astype(np.int64),
             padre=padre, top_ids=top_ids.cpu().numpy().astype(np.int32),
             top_lp=top_lp.cpu().numpy())
    _n += 1
    return ruta
