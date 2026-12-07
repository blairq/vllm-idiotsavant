# SPDX-License-Identifier: Apache-2.0
"""Qwen4: el lm_head siempre con clase propia (bf16, o int8rg con
``VLLM_Q4_LM_HEAD_INT8=1``) y lo que quedo al cargar (tambien si la extension
``marlin_s16`` de PN130 cargo: ``describir_marlin_s16``). PN77/PN139 cerrados para el
Qwen4 (DECISIONES, «Ganchos»): ``VLLM_Q4_LM_HEAD_BF16`` queda como sinonimo sin efecto.

PN139 (``lm_head_int4.py``, RTN int4 g128 con la entrada int8) y PN77 (fp8) se ponen
desde el recorrido de ``process_weights_after_loading`` del cargador, que reconoce el
lm_head por el nombre de su clase (``kernels_legacy/lm_head_fp8_method._is_lm_head``:
``ParallelLMHead`` o un nombre que termina en ``LMHead``). Con la llave, el Qwen4 arma
su lm_head con ``ParallelLMHeadQ4Bf16``, que no cumple ninguna de las dos: el
recorrido lo deja con ``UnquantizedEmbeddingMethod`` y el peso queda en el dtype del
modelo. Los dos archivos compartidos con el 27B no cambian y el 27B no usa esta clase.

``describir`` mira el objeto ya cargado (clase, metodo, dtype del peso, si PN139 lo
preparo y si la entrada va en int8); el Qwen4 lo escribe en el registro despues del
recorrido y ``pruebas_q4.py`` lo pasa a la fila ``lm_head`` del panel.
"""

from vllm import envs
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

PREFIJO = "[Q4 lm_head]"


class ParallelLMHeadQ4Bf16(ParallelLMHead):
    """El lm_head del Qwen4 sin PN139 ni PN77 (ver el docstring del modulo: el nombre
    no termina en ``LMHead`` a proposito)."""


class ParallelLMHeadQ4Int8(ParallelLMHead):
    """El lm_head int8rg (``VLLM_Q4_LM_HEAD_INT8``, lm_head_int8_q4.py): carga el bf16
    como siempre, sin PN139 ni PN77, y al cargar pasa a int8."""


def clase() -> type[ParallelLMHead]:
    """La clase del lm_head del Qwen4 (y de su cabeza MTP): nunca ``ParallelLMHead``,
    asi PN77/PN139 no la reconocen por nombre."""
    if envs.VLLM_Q4_LM_HEAD_BF16 and envs.VLLM_Q4_LM_HEAD_INT8:
        raise ValueError("VLLM_Q4_LM_HEAD_BF16 y VLLM_Q4_LM_HEAD_INT8 se excluyen")
    if envs.VLLM_Q4_LM_HEAD_INT8:
        return ParallelLMHeadQ4Int8
    return ParallelLMHeadQ4Bf16


def describir(cabeza) -> str:
    from vllm.idiotsavant.lm_head_int4 import MARCA

    if getattr(cabeza, "q4_int8", None):
        q = cabeza.q4i8_q
        return (f"{PREFIJO} clase {type(cabeza).__name__}, metodo "
                f"{type(cabeza.quant_method).__name__}, peso {cabeza.q4_int8} "
                f"{list(q.shape)} {q.dtype} + escala {cabeza.q4i8_s.dtype} por fila, "
                "PN139 no, entrada int8 rotada por token (SK-42bf + SK-56)")
    w = cabeza.weight
    pn139 = bool(getattr(cabeza, MARCA, False))
    int8 = getattr(cabeza, "pn139_igs", None) is not None
    return (f"{PREFIJO} clase {type(cabeza).__name__}, metodo "
            f"{type(cabeza.quant_method).__name__}, peso {list(w.shape)} {w.dtype}, "
            f"PN139 {'si' if pn139 else 'no'}, entrada "
            f"{'int8 por token' if int8 else 'en el dtype del modelo'}")


PREFIJO_S16 = "[Q4 marlin_s16]"


def describir_marlin_s16(marlin_s16) -> str:
    """Si la extension de PN130 quedo cargada en este proceso (``ACTIVO_Y_CARGADO``:
    sin ella el Marlin W4A8 va por el kernel de vLLM) y de donde."""
    return (f"{PREFIJO_S16} cargada {'si' if marlin_s16.ACTIVO_Y_CARGADO else 'no'} "
            f"({marlin_s16.BUILD})")
