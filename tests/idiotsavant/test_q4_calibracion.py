# SPDX-License-Identifier: Apache-2.0
"""La calibracion de Qwen4 corta en un turno del asistente y aparta la evaluacion.

pytest -q tests/idiotsavant/test_q4_calibracion.py        # sin GPU ni tokenizer
"""

import importlib.util
import pathlib
import random

import numpy as np
import pytest

_RUTA = (
    pathlib.Path(__file__).resolve().parents[2]
    / "tools/idiotsavant/qwen4_looped/calibracion_q4.py"
)
_spec = importlib.util.spec_from_file_location("calibracion_q4", _RUTA)
calibracion_q4 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(calibracion_q4)


class _Tok:
    """Un token por caracter del contenido; falla con la conversacion marcada."""

    def apply_chat_template(self, mensajes, tools=None, **kw):
        if any(m["content"] == "rota" for m in mensajes):
            raise ValueError("plantilla")
        return {"input_ids": [ord(c) for m in mensajes for c in m["content"]]}


def _charla(n):
    return [
        {"role": "user", "content": "u" * n},
        {"role": "assistant", "content": "a" * n},
        {"role": "tool", "content": "t" * n},
        {"role": "assistant", "content": "b" * n},
        {"role": "user", "content": "v" * n},
    ]


def test_el_recorte_termina_en_un_turno_del_asistente():
    r = calibracion_q4.recortar(_charla(10), 35, random.Random(0))
    assert r[-1]["role"] == "assistant" and len(r) == 4
    assert calibracion_q4.recortar(_charla(10), 500, random.Random(0)) is None


def test_juntar_se_queda_con_la_cola_y_saltea_cortas_y_rotas():
    fuente = [
        (_charla(2), None),
        ([{"role": "user", "content": "rota"}], None),
        (_charla(10), None),
        (_charla(20), None),
    ]
    arr, descartes = calibracion_q4.juntar(fuente, _Tok(), {}, n=8, largo=30)
    assert arr.shape == (2, 30) and arr.dtype == np.int32
    assert descartes == {"cortas": 1, "con_error": 1}
    assert arr[0, -1] == ord("v") and arr[0, 0] == ord("t")


def test_la_evaluacion_no_queda_en_la_calibracion():
    arr = np.arange(40, dtype=np.int32).reshape(10, 4)
    calib, evalua = calibracion_q4.partir(arr, 3)
    assert len(calib) == 7 and len(evalua) == 3
    assert not set(map(tuple, calib)) & set(map(tuple, evalua))
    with pytest.raises(SystemExit):
        calibracion_q4.partir(arr, 10)
