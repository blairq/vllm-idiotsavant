# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the int8 layer of the draft head (``VLLM_Q4_VIVO_CABEZA``;
``vllm/idiotsavant/vivo/cabeza_i8*.py`` and the trainer
``tools/idiotsavant/qwen4/vivo/cabeza_i8_entrenar.py``).

* Integer reference (``cabeza_i8_formato.emular``): slot-0 weights are the identity
  bit for bit, a hand-computed row (rounding half up, arithmetic shift of negative
  values, saturation at +-127), and the kernel in the Triton interpreter against it.
* Weight file and order: round trip, crc32, and the rejections (-128, |b| >= 2^30,
  multiplier or shift out of range, wrong dtype, wrong format).
* ``CabezaI8`` orders on the CPU: load into the free slot, use, reject, and the
  reference path with the slot in service.
* Capture fields (``corrector_formato.CAMPOS_CABEZA``): write and read back; the
  default reader leaves them out; a fragment without them is rejected when asked.
* API validator (``rutas._validar_cabeza``) and the rank row of ``vivo_engine``.
* Trainer: loading and the time split of a synthetic capture, the exact chain
  against ``lm_head_int8_q4.emular``, and that the exported integers give exactly
  what the training pass computed.

Run through the panel (``lanzar_q4.py pruebas``, ``--cpu --fondo``).
"""

from __future__ import annotations

import os

os.environ.setdefault("TRITON_INTERPRET", "1")

import pathlib  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from vllm.idiotsavant.vivo import cabeza_i8_formato as CF  # noqa: E402
from vllm.idiotsavant.vivo import corrector_formato as FMT  # noqa: E402

RAIZ = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "tools" / "idiotsavant" / "qwen4"))

HS, R = CF.HS, CF.R


def random_weights(rng: np.random.Generator, big: bool = False) -> dict:
    p = {"V": rng.integers(-127, 128, (R, HS)).astype(np.int8),
         "b": rng.integers(-(1 << 20), 1 << 20, R).astype(np.int32),
         "Ep": rng.integers(-(1 << 18), 1 << 18, (CF.P_POS, R)).astype(np.int32),
         "Ea": rng.integers(-(1 << 18), 1 << 18, (CF.N_ANC, R)).astype(np.int32),
         "mv": rng.integers(0, CF.M_MAX, R).astype(np.int32),
         "sv": rng.integers(18, 28, R).astype(np.int32),
         "U": rng.integers(-127, 128, (HS, R)).astype(np.int8),
         "mu": rng.integers(0, CF.M_MAX, HS).astype(np.int32),
         "su": rng.integers(14, 24, HS).astype(np.int32)}
    if big:
        p["su"][:] = 0
        p["mu"][:] = CF.M_MAX - 1
    CF.validar_pesos(p)
    return p


def random_xq(rng: np.random.Generator, n: int) -> np.ndarray:
    return rng.integers(-127, 128, (n, HS)).astype(np.int8)


def test_zero_weights_are_identity():
    rng = np.random.default_rng(0)
    x = random_xq(rng, 9)
    p = CF.cero()
    p["mv"][:] = 7
    p["sv"][:] = 3
    p["mu"][:] = 12345
    p["su"][:] = 0
    assert np.array_equal(CF.emular(x, p), x)


def test_hand_computed_row():
    """One hidden unit fed by x[0] and x[1]; output channels 0..3 with different
    multipliers and shifts, checked by hand."""
    p = CF.cero()
    p["V"][0, 0], p["V"][0, 1] = 3, -2
    p["b"][0] = 5
    p["mv"][0], p["sv"][0] = 3, 2            # z = (a * 3 + 2) >> 2
    p["U"][0, 0], p["U"][1, 0], p["U"][2, 0], p["U"][3, 0] = 1, -1, 127, -127
    p["mu"][:4] = [1, 1, 1000, 1000]
    p["su"][:4] = [1, 1, 0, 0]
    x = np.zeros((1, HS), np.int8)
    x[0, 0], x[0, 1], x[0, 2], x[0, 3] = 10, 4, 0, 5
    # a = 30 - 8 + 5 = 27; z = (81 + 2) >> 2 = 20
    assert CF.oculta(x, p)[0, 0] == 20
    y = CF.emular(x, p)
    # c0: d = 20, e = (20 + 1) >> 1 = 10 -> 20; c1: d = -20, e = (-20 + 1) >> 1 =
    # -10 (floor of -9.5) -> 4 - 10 = -6; c2: 0 + 2540000 -> 127; c3: 5 - big -> -127
    assert list(y[0, :4]) == [20, -6, 127, -127]
    assert np.array_equal(y[0, 4:], x[0, 4:])
    # half rounds up, also for negatives: (-3 + 1) >> 1 = -1 (-1.5 -> -1)
    p2 = CF.cero()
    p2["V"][0, 0], p2["mv"][0], p2["sv"][0] = 1, 1, 0
    p2["U"][0, 0], p2["mu"][0], p2["su"][0] = -1, 3, 1
    x2 = np.zeros((1, HS), np.int8)
    x2[0, 0] = 1                              # z = 1, d = -1, e = (-3 + 1) >> 1
    assert CF.emular(x2, p2)[0, 0] == 0


def test_relu_saturates_hidden_at_127():
    p = CF.cero()
    p["V"][0, :] = 127
    p["mv"][0], p["sv"][0] = 1, 0
    x = np.full((1, HS), 127, np.int8)
    assert CF.oculta(x, p)[0, 0] == 127
    x = np.full((1, HS), -127, np.int8)
    assert CF.oculta(x, p)[0, 0] == 0


def test_kernel_in_interpreter_matches_reference():
    from vllm.idiotsavant.vivo.cabeza_i8 import CabezaI8

    rng = np.random.default_rng(1)
    c = CabezaI8(8, torch.device("cpu"))
    c.kernels = True                      # the Triton kernel, interpreted
    for s, big in ((1, False), (2, True)):
        p = random_weights(rng, big)
        o = {"accion": "cargar", "pesos": CF.pesos_a_orden(p), "version": 10 + s,
             "usar": True}
        assert "rechazo" not in c.orden(o)
        x = random_xq(rng, 3)
        y = c.aplicar(torch.from_numpy(x)).numpy()
        assert np.array_equal(y, CF.emular(x, p)), s
    c.orden({"accion": "usar", "ranura": 0})
    x = random_xq(rng, 2)
    assert np.array_equal(c.aplicar(torch.from_numpy(x)).numpy(), x)


def test_weight_file_round_trip_and_rejections(tmp_path):
    rng = np.random.default_rng(2)
    p = random_weights(rng)
    ruta = tmp_path / "w.safetensors"
    sha = CF.escribir_pesos(ruta, p, 7, {"a": 1})
    leido = CF.leer_pesos(ruta.read_bytes())
    assert leido["version"] == 7 and leido["sha256"] == sha
    assert leido["crc32"] == CF.crc32(p) and leido["extra"] == {"a": 1}
    for k in CF.PESOS:
        assert np.array_equal(leido["pesos"][k], p[k])
    q = CF.pesos_de_orden(CF.pesos_a_orden(p))
    assert CF.crc32(q) == CF.crc32(p)
    for k, v in (("V", -128), ("b", 1 << 30), ("mv", CF.M_MAX), ("su", CF.S_MAX + 1),
                 ("mu", -1)):
        malo = {x: y.copy() for x, y in p.items()}
        malo[k].flat[0] = v
        with pytest.raises(ValueError):
            CF.validar_pesos(malo)
    malo = dict(p, V=p["V"].astype(np.int16))
    with pytest.raises(ValueError):
        CF.validar_pesos(malo)
    with pytest.raises(ValueError):
        CF.escribir_pesos(ruta, p, 0)
    from safetensors.numpy import save

    otro = save({k: p[k] for k in CF.PESOS}, metadata={"formato": "otro",
                                                      "version": "1"})
    with pytest.raises(ValueError, match="formato"):
        CF.leer_pesos(otro)


def test_orders_on_cpu():
    from vllm.idiotsavant.vivo.cabeza_i8 import CabezaI8

    rng = np.random.default_rng(3)
    c = CabezaI8(4, torch.device("cpu"))
    p = random_weights(rng)
    o = {"accion": "cargar", "pesos": CF.pesos_a_orden(p), "version": 5}
    r = c.orden(o)
    assert r["despues"]["usar"] == 0 and r["despues"]["crc32"]["1"] == CF.crc32(p)
    assert c.orden({**o, "ranura": 2})["rechazo"].startswith("ranura 2")
    assert "rechazo" in c.orden({**o, "version": 0})
    assert "rechazo" in c.orden({**o, "crc32": CF.crc32(p) + 1})
    assert "rechazo" in c.orden({"accion": "usar", "ranura": 2})
    r = c.orden({"accion": "usar", "ranura": 1})
    assert r["despues"] == {"usar": 1, "version": 5,
                            "crc32": {"0": CF.crc32(CF.cero()), "1": CF.crc32(p)}}
    assert int(c.uso) == 1 and int(c.version_t) == 5
    x = random_xq(rng, 2)
    assert np.array_equal(c.aplicar(torch.from_numpy(x)).numpy(), CF.emular(x, p))
    # the next load goes to slot 2 (1 is in service)
    r = c.orden({**o, "version": 6})
    assert set(r["despues"]["crc32"]) == {"0", "1", "2"}
    ctl = c.control()
    assert ctl["usar"] == ctl["uso_placa"] == 1 and len(ctl["suma_pesos"]) == 3
    assert ctl["suma_pesos"][0] == 0


def _fragmento(n: int, rng: np.random.Generator, pedido0: int = 0) -> dict:
    P, K = FMT.P, FMT.K
    meta = np.zeros(n, FMT.META)
    meta["pedido"] = pedido0 + np.repeat(np.arange(n // 2 + 1), 2)[:n]
    meta["paso"] = np.arange(n)
    meta["ns"] = 3
    meta["nb"] = P
    arr = {"meta": meta}
    for k, (forma, dt) in FMT.CAMPOS.items():
        arr[k] = np.zeros((n, *forma), dt)
    arr["cand"] = rng.integers(0, 300, (n, P, K)).astype(np.int32)
    arr["emit"] = rng.integers(0, 300, (n, P + 1)).astype(np.int32)
    arr["xq"] = rng.integers(-127, 128, (n, P, HS)).astype(np.int8)
    arr["sx"] = rng.random((n, P)).astype(np.float32)
    arr["cab_version"] = np.zeros(n, np.int32)
    return arr


def test_capture_fields_round_trip(tmp_path):
    rng = np.random.default_rng(4)
    arr = _fragmento(6, rng)
    d = FMT.escribir_fragmento(tmp_path, 0, arr)
    sin = FMT.leer_fragmento(d)
    assert not set(FMT.CAMPOS_CABEZA) & set(sin)
    con = FMT.leer_fragmento(d, cabeza=True)
    for k in FMT.CAMPOS_CABEZA:
        assert np.array_equal(con[k], arr[k])
    arr2 = {k: v for k, v in arr.items() if k not in FMT.CAMPOS_CABEZA}
    d2 = FMT.escribir_fragmento(tmp_path, 1, arr2)
    with pytest.raises(ValueError, match="sin xq"):
        FMT.leer_fragmento(d2, cabeza=True)
    assert FMT.bytes_por_fila(cabeza=True) - FMT.bytes_por_fila() == (
        FMT.P * HS + 4 * FMT.P + 4)


def test_api_validator(tmp_path, monkeypatch):
    monkeypatch.setenv("VLLM_Q4_VIVO_DIR", str(tmp_path / "corridas"))
    from vllm.idiotsavant.vivo import rutas

    rng = np.random.default_rng(5)
    p = random_weights(rng)
    ruta = tmp_path / "cabeza.safetensors"
    CF.escribir_pesos(ruta, p, 9)
    o = rutas._validar_cabeza({"accion": "cargar", "archivo": str(ruta),
                               "usar": True})
    assert o["tipo"] == "cabeza" and o["version"] == 9 and o["usar"] is True
    assert o["crc32"] == CF.crc32(p)
    assert CF.crc32(CF.pesos_de_orden(o["pesos"])) == CF.crc32(p)
    with pytest.raises(ValueError, match="dentro de"):
        rutas._validar_cabeza({"accion": "cargar", "archivo": "/etc/hostname"})
    with pytest.raises(ValueError, match="version"):
        rutas._validar_cabeza({"accion": "cargar", "archivo": str(ruta),
                               "version": 3})
    assert rutas._validar_cabeza({"accion": "usar", "ranura": 0})["ranura"] == 0
    with pytest.raises(ValueError):
        rutas._validar_cabeza({"accion": "usar", "ranura": 3})
    assert rutas.ORDENES["cabeza"] is rutas._validar_cabeza


def test_engine_rank_row():
    import vivo_engine as VE

    c = {"usar": 1, "version": 5, "uso_placa": 1, "filas": 28, "suma_entrada": 11,
         "suma_escala": 12, "suma_salida": 13, "distintas": 40,
         "crc32": {"0": 1, "1": 2}, "suma_pesos": [0, 9, 0]}
    est = {"rangos": [{"rango": 0, "cabeza": c}, {"rango": 1, "cabeza": dict(c)}]}
    ok, fila = VE.filas_cabeza_rangos(est, True, exigir_datos=True)
    assert ok and fila.startswith("cabeza rangos ok"), fila
    malo = {"rangos": [{"rango": 0, "cabeza": c},
                       {"rango": 1, "cabeza": dict(c, suma_salida=14)}]}
    assert not VE.filas_cabeza_rangos(malo, True, exigir_datos=False)[0]
    sin = {"rangos": [{"rango": 0, "cabeza": None}, {"rango": 1, "cabeza": None}]}
    assert VE.filas_cabeza_rangos(sin, False, exigir_datos=False)[0]
    assert not VE.filas_cabeza_rangos(sin, True, exigir_datos=False)[0]
    assert not VE.filas_cabeza_rangos(est, False, exigir_datos=False)[0]
    vacia = {"rangos": [{"rango": i, "cabeza": dict(c, filas=0)} for i in (0, 1)]}
    assert not VE.filas_cabeza_rangos(vacia, True, exigir_datos=True)[0]


def test_trainer_runs_like_the_panel_runs_it(tmp_path):
    """The panel runs the trainer as a script from another directory, with the
    environment's ``vllm`` (which may be another tree's): the modules it shares with
    the engine must come from THIS tree, by path. The in-process tests below import
    ``vllm`` from this tree through pytest's root, so they cannot see this (the
    18-12 ``ModuleNotFoundError: No module named 'vllm.idiotsavant.vivo'``)."""
    import subprocess

    from vivo import cabeza_i8_entrenar as E

    script = RAIZ / "tools" / "idiotsavant" / "qwen4" / "vivo" / "cabeza_i8_entrenar.py"
    for mod, nombre in ((E.CF, "cabeza_i8_formato.py"),
                        (E.FMT, "corrector_formato.py")):
        assert pathlib.Path(mod.__file__) == RAIZ / "vllm" / "idiotsavant" / "vivo" / (
            nombre)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    r = subprocess.run([sys.executable, str(script), "--help"], cwd=tmp_path,
                       env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "--frecuentes" in r.stdout


def test_trainer_load_split_and_chain(tmp_path):
    from vivo import cabeza_i8_entrenar as E

    from vllm.idiotsavant import lm_head_int8_q4

    rng = np.random.default_rng(6)
    for i in range(3):
        FMT.escribir_fragmento(tmp_path, i, _fragmento(10, rng, pedido0=5 * i))
    pos, c = E.cargar(tmp_path)
    # ns 3, nb P: 3 verified positions per row; 15 requests of 2 rows
    assert c["fragmentos"] == 3 and c["posiciones"] == 3 * 10 * 3
    assert pos["xq"].shape == (90, HS) and pos["xq"].dtype == np.int8
    ent, ap = E.apartar(pos, 0.2)
    # the 3 most recent requests, whole: 12, 13 and 14
    assert set(pos["pedido"][ap].tolist()) == {12, 13, 14}
    assert set(pos["pedido"][ent].tolist()).isdisjoint({12, 13, 14})
    # y is emit[j] of the row and xq the captured row
    assert np.array_equal(pos["y"][:3], FMT.leer_fragmento(
        tmp_path / "000000")["emit"][0, :3])
    V = 320
    q = torch.from_numpy(rng.integers(-127, 128, (V, HS)).astype(np.int8))
    s = torch.from_numpy((rng.random(V) * 1e-3).astype(np.float32))
    cad = E.Cadena(q, s)
    x, sx = pos["xq"][:5], pos["sx"][:5]
    ref = lm_head_int8_q4.emular(torch.from_numpy(x), torch.from_numpy(sx), q, s)
    assert torch.equal(cad.logits(x, sx).view(torch.int16), ref.view(torch.int16))


def test_trainer_export_matches_training_pass():
    from vivo import cabeza_i8_entrenar as E

    rng = np.random.default_rng(7)
    n, V = 200, 300
    pos = {"xq": random_xq(rng, n), "sx": (rng.random(n) * 1e-2).astype(np.float32),
           "y": rng.integers(0, V, n), "cand": rng.integers(0, V, (n, FMT.K))}
    q = torch.from_numpy(rng.integers(-127, 128, (V, HS)).astype(np.int8))
    s = torch.from_numpy((rng.random(V) * 1e-3).astype(np.float32))
    capa = E.Capa(pos["xq"][:64], 0)
    frec = np.arange(0, V, 3)
    ent = np.ones(n, bool)
    hist = E.entrenar(capa, pos, ent, q, s, frec, pasos=12, lote=32, lr=0.5,
                      semilla=0)
    assert all(np.isfinite(hist))
    p = capa.exportar()
    assert np.abs(p["U"].astype(np.int64)).sum() > 0
    with torch.no_grad():
        xf = capa.adelante(torch.from_numpy(pos["xq"].astype(np.float64))).numpy()
    assert np.array_equal(xf.astype(np.int64), CF.emular(pos["xq"], p).astype(
        np.int64))
