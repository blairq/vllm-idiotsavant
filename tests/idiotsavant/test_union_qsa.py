# SPDX-License-Identifier: Apache-2.0
"""union_qsa.py (la U de la QSA por bloque de filas) con casos armados a mano, en CPU.

Que garantiza: los grupos de 4 de los tokens elegidos (-1 no cuenta), la union por
bloque de filas seguidas, el factor de trafico en los dos extremos (filas que eligen lo
mismo: factor = filas; filas sin nada en comun: 1) y el ida y vuelta de packbits que
lee ``main``. No mide U: eso pide el volcado del indexador (ESTADO).

    .venv/bin/python -m pytest -q --confcutdir=tests/idiotsavant -p no:cacheprovider \\
        tests/idiotsavant/test_union_qsa.py
"""

import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]
                       / "tools/idiotsavant/qwen4_looped"))
import union_qsa as U  # noqa: E402


def test_marcas_grupos():
    sel = np.array([[0, 1, 2, 3, 9, -1], [4, 5, -1, -1, -1, -1]])
    m = U.marcas_grupos(sel, 10)
    assert m.shape == (2, 3)
    assert m.tolist() == [[True, False, True], [False, True, False]]


def test_union_y_factor_en_los_extremos():
    n, G, f = 64, 512, 16
    iguales = np.zeros((1, n, G), bool)
    iguales[..., :128] = True
    r = U.resumen(iguales, f)
    assert r["U_media"] == 128 and r["factor"] == f and r["lista_media"] == 128
    distintas = np.zeros((1, n, G), bool)
    for i in range(n):
        distintas[0, i, (i % f) * 8:(i % f) * 8 + 8] = True
    r = U.resumen(distintas, f)
    assert r["U_media"] == 8 * f and r["factor"] == 1.0


def test_main_lee_el_volcado(tmp_path, capsys, monkeypatch):
    rng = np.random.default_rng(0)
    marcas = rng.random((2, 32, 40)) < 0.3
    np.save(tmp_path / "sel_c03.npy", np.packbits(marcas, axis=-1))
    (tmp_path / "sel.json").write_text(json.dumps({"G": 40, "desde": 2051}))
    monkeypatch.setattr(sys, "argv", ["union_qsa.py", str(tmp_path), "--filas", "16"])
    U.main()
    salida = capsys.readouterr().out
    r = U.resumen(marcas, 16)
    assert f"U media {r['U_media']:.0f}" in salida and "4 bloques" in salida
