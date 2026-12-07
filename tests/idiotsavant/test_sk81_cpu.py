# SPDX-License-Identifier: Apache-2.0
"""``tools/idiotsavant/qwen4_looped/sk81_emu.py`` (la lectura de la HC con entrada entera,
SK-81, de T filas) en CPU, sin la placa.

Garantiza:

* la parte entera de xn es la de SK-42bf por stream (los mismos int8 y escalas que
  ``sk42bf_emu`` con los signos del stream);
* la parte entera de a (int16 rotada) da a lo sumo 1 de diferencia contra la cuenta
  fp32 (Hadamard 256 en float64 y redondeo de 32767 b / max|b|), con la misma escala
  salvo redondeo;
* con ``rep`` (el repeat de la primera lectura) da lo mismo que con h repetida;
* contra la receta del estudio (``estudio_hc_int8.Lectura.cuenta``, variante
  ``w8a8h16``, la que va al simulador con ``--hc-lectura w8a8h16``): el error de la
  entrada contra la cuenta fp32 es el de la receta (mismo orden) y la distancia entre
  las dos es chica contra ese error. Imprime los numeros.

    .venv/bin/python -m pytest -q -s --confcutdir=tests/idiotsavant -p no:cacheprovider \\
        tests/idiotsavant/test_sk81_cpu.py
"""

import pathlib
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

RAIZ = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "tools/idiotsavant/qwen4_looped"))

import sk42bf_emu as e42  # noqa: E402
import sk81_emu as emu  # noqa: E402
from sk41bf_emu import a_bf16, a_f32  # noqa: E402

from vllm.idiotsavant import hc_int8_q4 as h8  # noqa: E402

HC, HS, RANGO, EPS = 4, 2048, 256, 1e-6


def _datos(filas, R, semilla):
    g = np.random.default_rng(semilla)
    h = g.standard_normal((filas, HC, HS)) * np.array([1.0, 3.0, 0.5, 8.0])[:, None]
    h[:, :, g.choice(HS, 3, replace=False)] *= 40.0
    wd = torch.from_numpy(0.02 * g.standard_normal((R, HC * HS))).to(torch.bfloat16)
    wu = torch.from_numpy(0.05 * g.standard_normal((HC * HS, RANGO))).to(torch.bfloat16)
    w = 0.3 * g.standard_normal(HC * HS)
    return (a_bf16(np.asarray(h.reshape(filas, -1), np.float32)),
            a_bf16(np.asarray(w, np.float32)), wd, wu)


def _pesos(wd, wu):
    p = {k: v.numpy() for k, v in h8.convertir(wd, wu).items()}
    p["sg_d"], p["sg_u"] = h8.signos(HC * HS).numpy(), h8.signos(RANGO).numpy()
    return p


def _ceros(filas):
    return np.zeros((filas, HS), np.uint16), np.zeros((filas, HC), np.uint16)


def test_xn_entera_es_sk42bf_por_stream():
    h, w, wd, wu = _datos(3, 260, 1)
    y, iny = _ceros(3)
    from sk40bbf_emu import sk40bbf_hc_norma_at

    _, xn = sk40bbf_hc_norma_at(h, y, iny, w, EPS)
    xq, ex = emu.xq_por_stream(xn, h8.signos(HC * HS).numpy())
    sg = h8.signos(HC * HS).numpy().reshape(HC, HS)
    for s in range(HC):
        q, e = e42.sk42bf_had_q8(xn.reshape(3, HC, HS)[:, s], sg[s], np.float32(1))
        assert np.array_equal(xq[:, s], q) and np.array_equal(ex[:, s], e)


def test_a_int16_contra_la_cuenta_flotante():
    g = np.random.default_rng(2)
    a = (g.standard_normal((16, RANGO)) * np.logspace(-3, 1, 16)[:, None]).astype(np.float32)
    sg = h8.signos(RANGO).numpy()
    q, ea = emu.a_int16(a, sg)
    H = np.array([[(-1) ** bin(i & j).count("1") for j in range(RANGO)]
                  for i in range(RANGO)], np.float64)
    b = (a.astype(np.float64) * sg) @ H / 16
    m = np.abs(b).max(-1, keepdims=True)
    r = np.round(b * 32767 / m)
    assert np.abs(q.astype(np.int64) - r).max() <= 1
    assert np.allclose(ea, (m[:, 0] / 32767), rtol=1e-5)


def test_rep_es_el_repeat():
    h, w, wd, wu = _datos(1, 256, 3)
    h1 = h[:, :HS]
    y, iny = _ceros(1)
    p = _pesos(wd, wu)
    a = emu.lectura(np.tile(h1, (1, HC)), y, iny, w, p, EPS)
    b = emu.lectura(h1, y, iny, w, p, EPS, rep=True)
    for x, z in zip(a, b):
        assert np.array_equal(x, z)


@pytest.mark.parametrize("R", [256, 260])
def test_contra_la_receta_del_estudio(R):
    import estudio_hc_int8 as est

    T = 8
    h, w, wd, wu = _datos(T, R, 4 + R)
    y, iny = _ceros(T)
    p = _pesos(wd, wu)
    ho, xn, ent, z = emu.lectura(h, y, iny, w, p, EPS)
    assert np.array_equal(ho, h)
    hc = SimpleNamespace(
        hc_norm=SimpleNamespace(weight=torch.from_numpy(a_f32(w)), eps=EPS),
        input_mix_weight_down=SimpleNamespace(weight=wd[:RANGO].float()),
        block_inject_weight=(SimpleNamespace(weight=wd[RANGO:R].float())
                             if R > RANGO else None),
        input_mix_weight_up=SimpleNamespace(weight=wu.float()),
    )
    lec = est.Lectura(hc, ("w8a8h16", "w8fh"))
    ht = torch.from_numpy(a_f32(h))
    ref = lec.cuenta(ht, "ref")[4].double()
    rec = lec.cuenta(ht, "w8a8h16")[4].double()
    w8fh = lec.cuenta(ht, "w8fh")[4].double()
    k = torch.from_numpy(a_f32(ent)).double()

    def rel(a, b):
        return float((a - b).norm() / b.norm())

    e_k, e_rec, e_w8 = rel(k, ref), rel(rec, ref), rel(w8fh, ref)
    d = rel(k, rec)
    print(f"\nR={R}: entrada contra fp32: SK-81 {e_k:.3e}, w8a8h16 del estudio "
          f"{e_rec:.3e}, w8fh {e_w8:.3e}; SK-81 contra w8a8h16 {d:.3e}")
    assert e_k < 1.25 * e_rec and d < 0.6 * e_rec
    if R > RANGO:
        zi_rec = lec.cuenta(ht, "w8a8h16")[1][:, RANGO:R]
        zi_k = torch.from_numpy(a_f32(z[:, RANGO:R]))
        assert float((zi_k - zi_rec).abs().max()) <= 0.05 * float(zi_rec.abs().max())


def test_varias_filas_es_fila_por_fila():
    """La especificacion de SK-81 (sk81_emu con T filas) es la de una fila, fila por fila:
    con pendiente y con rep, las T filas juntas dan bit a bit lo mismo que de a una."""
    T = 5
    h, w, wd, wu = _datos(T, 260, 9)
    g = np.random.default_rng(10)
    y = a_bf16((2 * g.standard_normal((T, HS))).astype(np.float32))
    iny = a_bf16((3 * g.standard_normal((T, HC))).astype(np.float32))
    p = _pesos(wd, wu)
    for rep, hh in ((False, h), (True, h[:, :HS])):
        juntas = emu.lectura(hh, y, iny, w, p, EPS, rep=rep)
        for t in range(T):
            una = emu.lectura(hh[t : t + 1], y[t : t + 1], iny[t : t + 1], w, p, EPS,
                              rep=rep)
            for a, b in zip(juntas, una):
                assert np.array_equal(a[t : t + 1], b)


NVCC = pathlib.Path("/usr/local/cuda/bin/nvcc")
CONTRATO = ("sk55_hc_lectura_i8", "sk53_hc_norma_down_i8", "sk54_hc_compuerta_i8")
CONTRATO81 = ("sk81_norma", "sk81_down", "sk81_up", "sk81_a16", "sk81_up_aq", "sk81_piso")


@pytest.mark.skipif(not NVCC.exists(), reason="necesita nvcc (no la placa)")
def test_contrato_de_punto_flotante():
    """SK-81 y SK-53/54/55 (contrato declarado despues, sin tocar su codigo) cumplen su
    PTX-FP y SASS-FP, sin division ni f64; SK-81 sin conversiones en las GEMV: lo que
    corre por fila (norma, a16 y up_aq) tiene menos de un tercio de la aritmetica y las
    conversiones de SK-55."""
    import os
    import subprocess

    orden = [sys.executable, str(RAIZ / "tools/idiotsavant/ptx_sin_fp.py")]
    orden += [str(RAIZ / "vllm/idiotsavant/kernels/cuda" / f"{x}.cu") for x in CONTRATO]
    orden += [str(RAIZ / "vllm/idiotsavant/kernels/cuda/sk81_hc_lectura_a8_filas.cu")]
    entorno = dict(os.environ, PATH=f"{NVCC.parent}:{os.environ.get('PATH', '')}")
    r = subprocess.run(orden + ["--estricto"], capture_output=True, text=True, cwd=RAIZ,
                       env=entorno)
    assert r.returncode == 0, r.stdout + r.stderr
    filas = {x.split()[0]: x.split() for x in r.stdout.splitlines()
             if x.split() and x.split()[0] in CONTRATO}
    filas.update({x.split()[0]: x.split() for x in r.stdout.splitlines()
                  if x.split() and x.split()[0] in CONTRATO81})
    for nombre in CONTRATO + CONTRATO81:
        assert "ptx ok, sass ok" in " ".join(filas[nombre]), filas[nombre]
        assert filas[nombre][6:8] == ["0", "0"], filas[nombre]
    a81 = sum(int(filas[x][1]) for x in ("sk81_norma", "sk81_a16", "sk81_up_aq"))
    c81 = sum(int(filas[x][2]) for x in ("sk81_norma", "sk81_a16", "sk81_up_aq"))
    a55, c55 = int(filas["sk55_hc_lectura_i8"][1]), int(filas["sk55_hc_lectura_i8"][2])
    assert 3 * a81 < a55 and 3 * c81 < c55
