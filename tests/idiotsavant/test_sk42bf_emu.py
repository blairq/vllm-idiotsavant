# SPDX-License-Identifier: Apache-2.0
"""Emulaciones de SK-42bf, SK-42bfr y SK-23bf (VLLM_Q4_A8) contra la cuenta de la
simulacion, y la convencion de la rotacion contra los pesos reales de datos/q4-w4r.

Que garantiza
-------------
* sk42bf: el int8 es el de ``cuant.int8_por_token(rotar(x), nucleo=True)`` (lo que
  mide ``Simulador.transformar`` de simular_w4a8.py) salvo en un escalon de int8 en
  los empates que el punto fijo de 19 bits mueve; la escala, a 5e-5 relativo (el
  punto fijo: medido 9,4e-6 en 64 filas).
* sk42bfr: el bf16 rotado esta a un ulp de bf16 de la rotacion en float64, mas
  2^-17 del maximo de la fila (el punto fijo, para los elementos chicos).
* sk23bf: el int8 es el de rotar con H256 a silu(g) * u (en float64) salvo un escalon.
* Bordes: fila de ceros, subnormales, infinito, una fila con exponentes de 2^-120 a
  2^100: sin desborde (|v| < 2^19, |u| < 2^30, |h| <= 2^30) y escala normal.
* El resultado de una fila no depende de cuantas filas van en la llamada (la
  verificacion especulativa manda 1 + k filas): se compara fila sola contra lote.
* Con los pesos reales de q4-w4r (capa 3) y las entradas capturadas del estudio A8:
  el router guardado (gate.R) con la entrada rotada por sk42bfr da los logits del
  gate original (a error de bf16) y SIN rotar no; o_proj (W4, rotada por placa) con
  int8 de sk42bf por placa da la salida del o_proj bf16 original a error de W4A8, y
  sin rotar no. Es la prueba de que signos, orden y bloque son los del checkpoint.
* La GEMM entera (int8 x int4 por grupo de 128 con la escala int16 de Marlin W4A8)
  da lo mismo que la simulacion (int8 decuantizado por el peso decuantizado).

    pytest -q --noconftest -p no:cacheprovider tests/idiotsavant/test_sk42bf_emu.py
"""

import json
import pathlib
import sys

import numpy as np
import pytest
import torch

_RAIZ = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_RAIZ / "tools/idiotsavant/qwen4_looped"))

import cuant  # noqa: E402
import sk23bf_emu as emu23  # noqa: E402
import sk42bf_emu as emu  # noqa: E402
import candado_gpu  # noqa: E402

HS, GSCALE = 2048, 0.0123
DATOS = candado_gpu.datos()
CK = DATOS / "q4-w4r"
CAP = DATOS / "t/estudio_a8/cap_c03.pt"
PREF = "model.language_model.layers.3."


def _signos():
    return cuant.signos(HS).numpy().astype(np.int32)


def _x(filas, semilla=7):
    g = np.random.default_rng(semilla)
    x = g.standard_normal((filas, HS)) * 10.0 ** g.integers(-3, 3, (filas, 1))
    x[:, g.choice(HS, 5, replace=False)] *= 60.0
    return emu.bits_bf16(x)


def _ref_q8(xb, sg, bloque=HS, partes=1):
    xf = torch.from_numpy(emu.bf16_a_f32(xb).astype(np.float64))
    y = cuant.rotar(xf, bloque, None if sg is None else torch.from_numpy(sg))
    q, e = cuant.int8_por_token(y, partes, nucleo=True)
    return q.numpy(), e.numpy().reshape(q.shape[0], -1)[:, 0], y.numpy()


def test_sk42bf_contra_simulacion():
    xb, sg = _x(64), _signos()
    q, esc = emu.sk42bf_had_q8(xb, sg, GSCALE)
    q_ref, e_ref, _ = _ref_q8(xb, sg)
    d = np.abs(q.astype(np.int32) - q_ref.astype(np.int32))
    assert d.max() <= 1
    assert (d > 0).mean() < 1e-3, (d > 0).mean()
    rel = np.abs(esc / np.float32(GSCALE) - e_ref) / e_ref
    assert rel.max() < 5e-5, rel.max()


def test_sk42bfr_bf16_rotado():
    xb, sg = _x(16, 9), _signos()
    q, esc, yb = emu.sk42bfr_had_q8(xb, sg, GSCALE)
    q2, esc2 = emu.sk42bf_had_q8(xb, sg, GSCALE)
    assert np.array_equal(q, q2) and np.array_equal(
        esc.view(np.uint32), esc2.view(np.uint32)
    )
    _, _, y = _ref_q8(xb, sg)
    yf = emu.bf16_a_f32(yb).astype(np.float64)
    ulp = np.spacing(np.abs(y).astype(np.float32)).astype(np.float64) * 2**16
    piso = np.abs(y).max(-1, keepdims=True) * 2.0**-17
    assert (np.abs(yf - y) <= ulp + piso).all()


def test_fila_sola_igual_que_en_lote():
    xb, sg = _x(9, 11), _signos()
    q, esc, yb = emu.sk42bfr_had_q8(xb, sg, GSCALE)
    for i in (0, 4, 8):
        qi, ei, ybi = emu.sk42bfr_had_q8(xb[i : i + 1], sg, GSCALE)
        assert np.array_equal(qi[0], q[i]) and ei[0] == esc[i]
        assert np.array_equal(ybi[0], yb[i])
    gu = _gu(9, 3)
    q, esc = emu23.sk23bf_silu_had_q8(gu, GSCALE)
    qi, ei = emu23.sk23bf_silu_had_q8(gu[4:5], GSCALE)
    assert np.array_equal(qi[0], q[4]) and ei[0] == esc[4]


def test_bordes():
    sg = _signos()
    x = np.zeros((5, HS), np.uint16)
    x[1, :] = 0x0001  # subnormales
    x[2, 7] = 0x7F80  # infinito
    x[2, 9] = 0xFF80
    g = np.random.default_rng(3)
    x[3] = emu.bits_bf16(g.standard_normal(HS) * 2.0 ** g.integers(-120, 100, HS))
    x[4] = emu.bits_bf16(np.full(HS, -3.0))
    q, esc = emu.sk42bf_had_q8(x, sg, GSCALE)
    assert (q[0] == 0).all() and (q[1] == 0).all()
    assert np.isfinite(esc).all() and (esc > 0).all()
    assert np.abs(q[2]).max() == 127 and np.abs(q[3]).max() == 127
    # una constante con signos: la rotacion la reparte, el maximo va a 127
    assert np.abs(q[4]).max() == 127


def _gu(filas, semilla):
    g = np.random.default_rng(semilla)
    gu = g.standard_normal((filas, 512)) * 10.0 ** g.integers(-2, 2, (filas, 1))
    return emu.bits_bf16(gu)


def test_sk23bf_contra_simulacion():
    gu = _gu(64, 5)
    q, esc = emu23.sk23bf_silu_had_q8(gu, GSCALE)
    gf = emu.bf16_a_f32(gu).astype(np.float64)
    y = gf[:, :256] / (1 + np.exp(-gf[:, :256])) * gf[:, 256:]
    q_ref, e_ref = cuant.int8_por_token(
        cuant.rotar(torch.from_numpy(y), 256, None), 1, nucleo=True
    )
    d = np.abs(q.astype(np.int32) - q_ref.numpy().astype(np.int32))
    assert d.max() <= 1 and (d > 0).mean() < 2e-3, (d > 0).mean()
    e_ref = e_ref.numpy().reshape(-1)
    rel = np.abs(esc / np.float32(GSCALE) - e_ref) / e_ref
    assert rel.max() < 1e-5, rel.max()
    ceros = emu23.sk23bf_silu_had_q8(np.zeros((1, 512), np.uint16), GSCALE)
    # la placa compila con ftz: la escala de una fila nula queda en 0 (q tambien)
    assert (ceros[0] == 0).all() and ceros[1][0] == 0


# ------------------------------------------------------------- pesos reales


def _gemm_entera(q, esc, Q, S):
    """La cuenta de Marlin W4A8: int32 por grupo de 128, por la escala int16 del
    grupo, por esc (que ya trae el factor global de la lineal)."""
    T, K = q.shape
    acc = torch.einsum(
        "tgk,ngk->tng",
        torch.from_numpy(q.astype(np.float64)).reshape(T, K // 128, 128),
        Q.double().reshape(Q.shape[0], K // 128, 128),
    )
    return (acc * S.double()[None]).sum(-1) * torch.from_numpy(esc.astype(np.float64))[
        :, None
    ]


def _rotacion():
    return json.loads((CK / "config.json").read_text())["residual_rotation"]


def _tensores(capa: int, nombre: str) -> dict:
    """Solo los tensores de esa lineal, de a uno (sin cargar la capa entera)."""
    from safetensors import safe_open

    with safe_open(str(CK / f"capa_{capa:02d}.safetensors"), "pt") as f:
        claves = list(f.keys())
        return {k: f.get_tensor(k) for k in claves if k.startswith(nombre + ".")}


def _lineal(nombre):
    t = _tensores(3, PREF + nombre)
    if nombre.endswith("gate"):
        return t[PREF + nombre + ".weight"]
    return cuant.leer_lineal(t, PREF + nombre)


hay_datos = pytest.mark.skipif(
    not (CK.exists() and CAP.exists()), reason="faltan datos/q4-w4r o la captura"
)


@pytest.fixture(scope="module")
def cap():
    return torch.load(CAP, map_location="cpu", weights_only=False)


@hay_datos
def test_signos_del_config(cap):
    fam = _rotacion()["familias"]
    for nombre in ("in_proj_qkvz", "qkv_proj", "indexer", "moe"):
        f = fam[nombre]
        assert (f["bloque"], f["ancho"]) == (HS, HS)
        b = np.frombuffer(bytes.fromhex(f["signos"]), np.uint8)
        sg = np.unpackbits(b, bitorder="little")[:HS].astype(np.int32) * 2 - 1
        assert np.array_equal(sg, _signos()), nombre
    for nombre in ("o_proj", "out_proj"):
        f = fam[nombre]
        b = np.frombuffer(bytes.fromhex(f["signos"]), np.uint8)
        sg = np.unpackbits(b, bitorder="little")[: f["ancho"]].astype(np.int32) * 2 - 1
        assert f["por_placa"] and f["bloque"] == HS
        assert np.array_equal(sg[:HS], _signos()) and np.array_equal(sg[HS:], sg[:HS])
    assert (fam["down_proj"]["bloque"], fam["down_proj"]["signos"]) == (256, None)


@hay_datos
def test_router_rotado_da_los_logits_del_original(cap):
    x = cap["fam"]["moe"][0][:128]
    G = cap["pesos_bf16"]["mlp.gate.weight"].double()
    Gr = _lineal("mlp.gate").double()
    ref = x.double() @ G.T
    xb = emu.bits_bf16(x.numpy())
    _, _, yb = emu.sk42bfr_had_q8(xb, _signos(), 1.0)
    rot = torch.from_numpy(emu.bf16_a_f32(yb).astype(np.float64)) @ Gr.T
    sin = torch.from_numpy(emu.bf16_a_f32(xb).astype(np.float64)) @ Gr.T
    e_rot = float((rot - ref).norm() / ref.norm())
    e_sin = float((sin - ref).norm() / ref.norm())
    assert e_rot < 0.01, e_rot
    assert e_sin > 0.5, e_sin


@hay_datos
def test_o_proj_por_placa_w4a8(cap):
    x = cap["fam"]["o_proj"][0][:128]
    W = cap["pesos_bf16"]["self_attn.o_proj.weight"].double()
    Q, S = _lineal("self_attn.o_proj")
    ref = x.double() @ W.T
    xb = emu.bits_bf16(x.numpy())
    sal = 0
    for p in range(2):
        tramo = slice(p * HS, (p + 1) * HS)
        s16, f = cuant.escalas_w4a8(S[:, p * 16 : (p + 1) * 16].bfloat16())
        q, esc = emu.sk42bf_had_q8(
            np.ascontiguousarray(xb[:, tramo]), _signos(), float(f)
        )
        sal = sal + _gemm_entera(q, esc, Q[:, tramo], s16)
    e = float((sal - ref).norm() / ref.norm())
    sin = (
        torch.from_numpy(emu.bf16_a_f32(xb).astype(np.float64))
        @ cuant.decuant(Q, S).double().T
    )
    e_sin = float((sin - ref).norm() / ref.norm())
    assert e < 0.08, e
    assert e_sin > 0.5, e_sin


@hay_datos
def test_gemm_entera_igual_que_la_simulacion(cap):
    """in_proj_qkvz de la capa 4 (GDN): la GEMM entera con las escalas int16 contra
    la cuenta de simular_w4a8 (q8 de la entrada rotada por el peso decuantizado)."""
    c4 = DATOS / "t/estudio_a8/cap_c04.pt"
    if not c4.exists():
        pytest.skip("falta cap_c04")
    x = torch.load(c4, map_location="cpu", weights_only=False)["fam"]["in_proj_qkvz"][
        0
    ][:64]
    nombre = "model.language_model.layers.4.linear_attn.in_proj_z"
    Q, S = cuant.leer_lineal(_tensores(4, nombre), nombre)
    xb = emu.bits_bf16(x.numpy())
    s16, f = cuant.escalas_w4a8(S.bfloat16())
    q, esc = emu.sk42bf_had_q8(xb, _signos(), float(f))
    sal = _gemm_entera(q, esc, Q, s16)
    xr = cuant.rotar(
        torch.from_numpy(emu.bf16_a_f32(xb).astype(np.float64)),
        HS,
        torch.from_numpy(_signos()),
    )
    sim = cuant.q8(xr, 1, nucleo=True) @ cuant.decuant(Q, S).double().T
    e = float((sal - sim).norm() / sim.norm())
    assert e < 2e-3, e
