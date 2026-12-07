# SPDX-License-Identifier: Apache-2.0
"""Volcado por capa del estado del ULTIMO token de cada prefill
(``VLLM_Q4_VOLCADO_CAPAS=DIR``), diagnostico de la fila 17 del TODO: el mismo pedido
en el mismo arranque da otro prefill; comparando los volcados de dos pasadas se ve en
que capa se separan.

``Qwen4ExpModel.forward`` llama al op ``vllm::q4_volcado_capa`` despues de cada capa
del tronco (``capa`` = indice) y una vez mas al final (``capa`` = -1). El op es opaco
para torch.compile (muta ``testigo``, asi no se elimina) y su cuerpo corre en Python en
cada forward que no es la reproduccion de un grafo CUDA: el prefill largo. Con una sola
fila (decode) no hace nada.

Por forward con T > 1 filas reales (``query_start_loc[-1]``) guarda, de la fila T - 1:
``h`` [capas, ancho] el estado de varias corrientes de la HC que sale de cada capa y
``b`` [capas, 2048] la salida del bloque pendiente (ceros si no hay), en fp32; al final
escribe ``DIR/r{rango}_{n:05d}_T{T}.npz``. Tope ``TOPE`` archivos por rango y despues
corta con error, no sigue callado.

Apagada (variable vacia) el forward no llama al op y la traza no cambia.
"""

from __future__ import annotations

import pathlib

import numpy as np
import torch

from vllm.utils.torch_utils import direct_register_custom_op

TOPE = 400
_filas: dict[int, tuple[np.ndarray, np.ndarray]] = {}
_n = [0]


def _rango() -> int:
    try:
        from vllm.distributed import get_tensor_model_parallel_rank

        return get_tensor_model_parallel_rank()
    except Exception:
        return 0


def _reales(h: torch.Tensor, qsl: torch.Tensor | None) -> int:
    return int(qsl[-1].item()) if qsl is not None and qsl.numel() else h.shape[0]


def volcar(h: torch.Tensor, b: torch.Tensor | None, qsl: torch.Tensor | None,
           capa: int, testigo: torch.Tensor, destino: str) -> pathlib.Path | None:
    """El cuerpo del op, sin el registro (las pruebas lo llaman directo)."""
    t = _reales(h, qsl)
    if t <= 1:
        return None
    if capa >= 0:
        # sin bloque pendiente: vacio, se rellena con ceros al ancho de los otros
        fila_b = (np.zeros(0, np.float32) if b is None
                  else b[t - 1].float().cpu().numpy())
        _filas[capa] = (h[t - 1].float().cpu().numpy(), fila_b)
        return None
    if not _filas:
        return None
    if _n[0] >= TOPE:
        raise RuntimeError(f"VLLM_Q4_VOLCADO_CAPAS: mas de {TOPE} prefills volcados")
    capas = sorted(_filas)
    carpeta = pathlib.Path(destino)
    carpeta.mkdir(parents=True, exist_ok=True)
    ruta = carpeta / f"r{_rango()}_{_n[0]:05d}_T{t}.npz"
    anchos = {_filas[c][1].shape[0] for c in capas}
    ancho_b = max(anchos)
    np.savez(ruta, capas=np.array(capas, np.int32), T=np.int64(t),
             h=np.stack([_filas[c][0] for c in capas]),
             b=np.stack([np.pad(_filas[c][1], (0, ancho_b - _filas[c][1].shape[0]))
                         for c in capas]))
    _filas.clear()
    _n[0] += 1
    return ruta


def _op(h: torch.Tensor, b: torch.Tensor | None, qsl: torch.Tensor | None, capa: int,
        testigo: torch.Tensor) -> None:
    from vllm import envs

    volcar(h, b, qsl, capa, testigo, envs.VLLM_Q4_VOLCADO_CAPAS)


def _op_fake(h, b, qsl, capa, testigo) -> None:
    return None


direct_register_custom_op(
    op_name="q4_volcado_capa",
    op_func=_op,
    mutates_args=["testigo"],
    fake_impl=_op_fake,
)
