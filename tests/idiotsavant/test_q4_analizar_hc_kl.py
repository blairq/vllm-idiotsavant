"""``analizar_hc_kl.py``: --recortada, --pares con --mascara y --detalle, en CPU.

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


def _brazos(d, deltas, fuera=5.0):
    """base y brazo en --dir: el brazo tiene la KL de la base + deltas[w] en la
    mascara de la ventana w y + `fuera` antes (lo que la mascara tiene que dejar)."""
    r = {k: v for k, v in np.load(d / "ref.npz").items()}
    kb = np.full((N, L - 1), 0.5, np.float32)
    kx = kb + fuera
    kx[:, 20:] = kb[:, 20:] + np.asarray(deltas, np.float32)[:, None]
    np.savez(d / "base.npz", **r, kl=kb)
    np.savez(d / "brazo.npz", **r, kl=kx)
    return kb, kx


def test_pares_sobre_la_mascara(datos, monkeypatch, capsys):
    """--pares con --mascara: la KL extra del par es la de las posiciones de la
    mascara (no la de afuera; media por posicion), con el error estandar entre las
    medias por ventana, el de conglomerados y cuantas ventanas dan menos."""
    deltas = [0.3, -0.1, 0.2]
    _brazos(datos, deltas)
    # Ventanas con distinto numero de posiciones: asi el error estandar entre
    # medias por ventana y el de conglomerados no coinciden.
    m = np.load(datos / "eval_resp.npy")
    m[2, :35] = False
    np.save(datos / "eval_desigual.npy", m)
    monkeypatch.setattr(sys, "argv", [
        "analizar_hc_kl.py", "--ref", str(datos / "ref.npz"), "--tokens",
        str(datos / "eval.npy"), "--dir", str(datos), "--pares", "base:brazo",
        "--mascara", str(datos / "eval_desigual.npy"), "--hasta", "30"])
    an.main()
    lineas = capsys.readouterr().out.splitlines()
    cab = next(x for x in lineas if x.startswith("par\tKL_base")).split("\t")
    fila = dict(zip(cab, next(x for x in lineas
                              if x.startswith("base:brazo\t0.")).split("\t")))
    pos = np.array([19, 19, 4])
    media = (pos * deltas).sum() / pos.sum()
    assert float(fila["extra"]) == pytest.approx(media, abs=1e-5)
    ee = np.std(deltas, ddof=1) / np.sqrt(N)
    assert float(fila["ee_ventanas"]) == pytest.approx(ee, abs=1e-5)
    assert float(fila["ee_razon"]) > 0
    assert abs(float(fila["ee_razon"]) - ee) > 1e-3
    # En las primeras 30 la ventana 2 no tiene posiciones.
    assert float(fila["extra<30"]) == pytest.approx(0.1, abs=1e-5)
    assert len(cab) == len(set(cab))
    assert fila["ventanas_con_menos"] == f"1/{N}"
    assert fila["peor_ventana"].startswith("v0 ")
    por = next(x for x in lineas if x.startswith("base:brazo\tpor ventana: "))
    assert [float(v) for v in por.split(": ")[1].split()] == pytest.approx(
        deltas, abs=1e-4)


def test_detalle_de_una_ventana(datos, monkeypatch, capsys):
    """--detalle W: el perfil de la KL extra de la ventana W por tramos suma la
    extra media, y la posicion de mas KL extra sale primera con su texto."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel

    vocab = {f"t{i}": i for i in range(V)} | {"[UNK]": V}
    tok_dir = datos / "tok"
    tok_dir.mkdir()
    tok = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tok.save(str(tok_dir / "tokenizer.json"))
    kb, kx = _brazos(datos, [0.0, 0.0, 0.0], fuera=0.0)
    kx[1, 33] = kb[1, 33] + 2.0
    np.savez(datos / "brazo.npz", **{k: v for k, v in np.load(
        datos / "brazo.npz").items() if k != "kl"}, kl=kx)
    monkeypatch.setattr(sys, "argv", [
        "analizar_hc_kl.py", "--ref", str(datos / "ref.npz"), "--tokens",
        str(datos / "eval.npy"), "--dir", str(datos), "--pares", "base:brazo",
        "--detalle", "1", "--tokenizer", str(tok_dir)])
    an.main()
    lineas = capsys.readouterr().out.splitlines()
    cab = next(x for x in lineas if x.startswith("base:brazo ventana 1:"))
    assert f"extra {2.0 / (L - 1):+.4f}" in cab
    tramos = next(x for x in lineas if x.startswith("extra\t")).split("\t")[1:]
    assert sum(float(t) for t in tramos) == pytest.approx(2.0 / (L - 1), abs=1e-3)
    i = next(i for i, x in enumerate(lineas) if x.startswith("pos\textra"))
    assert lineas[i + 1].split("\t")[:2] == ["33", "+2.000"]


def test_ventanas_con_una_referencia_sin_kl(datos, monkeypatch, capsys):
    """--ventanas N con una referencia que no guardo la KL exacta (ref_base_27b.npz,
    ref_base_charla.npz): antes cortaba con TypeError al recortar ``kl`` = None."""
    monkeypatch.setattr(sys, "argv", [
        "analizar_hc_kl.py", "--ref", str(datos / "ref.npz"), "--tokens",
        str(datos / "eval.npy"), "--mascara", str(datos / "eval_resp.npy"),
        "--ventanas", "2", "--servido", str(datos / "igual.npz"),
        "--recortada", "ref:servido"])
    an.main()
    filas = {c[0]: c for c in (x.split("\t") for x in
                               capsys.readouterr().out.splitlines()) if len(c) == 6}
    assert filas["eval_resp"][3] == "2"
