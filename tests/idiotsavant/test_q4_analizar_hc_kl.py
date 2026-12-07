"""``analizar_hc_kl.py --recortada ref:servido --mascara``, en CPU y con datos chicos.

Garantiza: el top-20 servido (el .npz de ``pruebas_q4.py --kl``) se puntua contra la
referencia sobre la mascara de respuesta sin --pares; si el servidor contesta lo de la
referencia la KL da ~0 y la de un servidor desviado da > 0 en la mascara; un servido
de otras ventanas corta.

    .venv/bin/python -m pytest -q --confcutdir=tests/idiotsavant -p no:cacheprovider \\
        tests/idiotsavant/test_q4_analizar_hc_kl.py
"""

import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "tools"
                       / "idiotsavant" / "qwen4_looped"))
import analizar_hc_kl as an  # noqa: E402

N, L, V, K = 3, 40, 32, 5


def _lsm(x):
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def _top(lp, ev):
    ids = np.argsort(-lp, -1)[..., :K].astype(np.int32)
    top_lp = np.take_along_axis(lp, ids, -1).astype(np.float32)
    real = np.take_along_axis(lp, ev[:, 1:, None], -1)[..., 0].astype(np.float32)
    return {"top_ids": ids, "top_lp": top_lp, "lp_real": real,
            "piso": top_lp[..., -1]}


@pytest.fixture
def datos(tmp_path):
    rng = np.random.default_rng(0)
    ev = rng.integers(0, V, (N, L))
    ref = _lsm(rng.normal(0, 2, (N, L - 1, V)))
    mascara = np.zeros((N, L - 1), bool)
    mascara[:, 20:] = True
    np.save(tmp_path / "eval.npy", ev)
    np.save(tmp_path / "eval_resp.npy", mascara)
    r = _top(ref, ev)
    np.savez(tmp_path / "ref.npz", **{k: r[k] for k in ("top_ids", "top_lp",
                                                         "lp_real")})
    np.savez(tmp_path / "igual.npz", **r, ventanas=ev)
    otro = ref.copy()
    otro[:, 20:] = _lsm(ref[:, 20:] + rng.normal(0, 1, (N, L - 21, V)))
    np.savez(tmp_path / "desviado.npz", **_top(otro, ev), ventanas=ev)
    np.savez(tmp_path / "ajeno.npz", **r, ventanas=(ev + 1) % V)
    return tmp_path


def _correr(monkeypatch, capsys, d, servido):
    monkeypatch.setattr(sys, "argv", [
        "analizar_hc_kl.py", "--ref", str(d / "ref.npz"), "--tokens",
        str(d / "eval.npy"), "--mascara", str(d / "eval_resp.npy"), "--hasta", "30",
        "--servido", str(d / servido), "--recortada", "ref:servido"])
    an.main()
    filas = {}
    for linea in capsys.readouterr().out.splitlines():
        c = linea.split("\t")
        if len(c) == 6 and c[0] in ("eval_resp", "eval_resp<30", "0-64"):
            filas[c[0]] = (float(c[1]), int(c[3]), int(c[4]), float(c[5]))
    return filas


def test_servido_sobre_la_mascara_sin_pares(datos, monkeypatch, capsys):
    f = _correr(monkeypatch, capsys, datos, "igual.npz")
    assert f["eval_resp"][1:3] == (N, N * (L - 1 - 20))
    assert f["eval_resp<30"][2] == N * 10 and f["0-64"][2] == N * (L - 1)
    assert abs(f["eval_resp"][0]) < 1e-5 and f["eval_resp"][3] == pytest.approx(1)
    g = _correr(monkeypatch, capsys, datos, "desviado.npz")
    assert g["eval_resp"][0] > 0.05


def test_diferencia_pareada_contra_la_primera(datos, monkeypatch, capsys):
    """ref:servido y ref:brazo: el brazo desviado en la mascara da diferencia > 0
    ahi, con s.e. entre ventanas, y 0 antes (posiciones 0-20 iguales)."""
    import shutil

    shutil.copy(datos / "desviado.npz", datos / "brazo.npz")
    monkeypatch.setattr(sys, "argv", [
        "analizar_hc_kl.py", "--ref", str(datos / "ref.npz"), "--tokens",
        str(datos / "eval.npy"), "--mascara", str(datos / "eval_resp.npy"),
        "--servido", str(datos / "igual.npz"), "--dir", str(datos),
        "--recortada", "ref:servido", "ref:brazo"])
    an.main()
    out = capsys.readouterr().out.split("diferencia pareada ref:brazo - ref:servido")
    assert len(out) == 2
    filas = {c[0]: c for c in (x.split("\t") for x in out[1].splitlines())
             if len(c) == 6}
    assert float(filas["eval_resp"][1]) > 0.05 and filas["eval_resp"][5] == "0"
    assert float(filas["eval_resp"][2]) > 0 and filas["eval_resp"][3] == str(N)
    assert float(filas["todas"][1]) > 0


def test_servido_de_otras_ventanas_corta(datos, monkeypatch, capsys):
    with pytest.raises(SystemExit, match="no son las de"):
        _correr(monkeypatch, capsys, datos, "ajeno.npz")


def test_dos_servidos_pareados(datos, monkeypatch, capsys):
    """--servido-b: dos top-20 servidos en la misma corrida, pareados por ventana."""
    monkeypatch.setattr(sys, "argv", [
        "analizar_hc_kl.py", "--ref", str(datos / "ref.npz"), "--tokens",
        str(datos / "eval.npy"), "--mascara", str(datos / "eval_resp.npy"),
        "--servido", str(datos / "igual.npz"),
        "--servido-b", str(datos / "desviado.npz"),
        "--recortada", "ref:servido", "ref:servido_b"])
    an.main()
    texto = capsys.readouterr().out
    out = texto.split("diferencia pareada ref:servido_b - ref:servido")
    filas = {c[0]: c for c in (x.split("\t") for x in out[1].splitlines())
             if len(c) == 6}
    assert float(filas["eval_resp"][1]) > 0.05
    monkeypatch.setattr(sys, "argv", [
        "analizar_hc_kl.py", "--ref", str(datos / "ref.npz"), "--tokens",
        str(datos / "eval.npy"), "--servido-b", str(datos / "ajeno.npz"),
        "--recortada", "ref:servido_b"])
    with pytest.raises(SystemExit, match="no son las de"):
        an.main()
