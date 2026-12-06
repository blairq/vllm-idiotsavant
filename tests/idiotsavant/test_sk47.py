# SPDX-License-Identifier: Apache-2.0
"""sk47_qsa_escribir (KV int8 de Qwen4 y q del decode) contra su emulacion.

Que garantiza:

- Los bytes que deja en el pool (K, V y escalas, y nada fuera de los slots validos) y
  la q int8 y mqb que devuelve son los de `sk47_emu`, bit a bit, con 1, 9 y 36 tokens,
  slots desordenados y de relleno (-1), bloque que no es potencia de dos, filas con
  paso y vectores extremos (ceros, subnormales, enormes, inf).
- La emulacion: los signos literales del fuente son los de la semilla 126, la pagina por
  multiplicacion de 64 bits es exacta, y el int8 decuantizado reproduce H(s x)/16 con el
  error de un int8 por fila.
- Contrato `PTX-FP 0` y `SASS-FP 0` (sin GPU).

Como correr:
    PATH=/usr/local/cuda/bin:$PATH .venv/bin/python -m pytest -q --noconftest \
        -p no:cacheprovider tests/idiotsavant/test_sk47.py
"""

import ctypes
import importlib.util
import pathlib
import re
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch

RAIZ = pathlib.Path(__file__).resolve().parents[2]
FUENTE = RAIZ / "vllm/idiotsavant/kernels/cuda/sk47_qsa_escribir.cu"
CENTINELA = 0x5A

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita GPU")
toolkit = pytest.mark.skipif(
    not all(shutil.which(x) for x in ("nvcc", "ptxas", "cuobjdump")),
    reason="necesita nvcc, ptxas y cuobjdump",
)


def _cargar(nombre):
    ruta = RAIZ / f"tools/idiotsavant/qwen4_looped/{nombre}.py"
    spec = importlib.util.spec_from_file_location(nombre, ruta)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


W = _cargar("sk47_emu")


def test_signos_del_fuente_son_los_de_la_emulacion():
    lit = dict(re.findall(r"#define SK47_SG(\d) (0x[0-9a-f]+)u", FUENTE.read_text()))
    assert [int(lit[str(i)], 16) for i in range(8)] == W.mascara_signos()


def test_pagina_por_multiplicacion_es_exacta():
    rng = np.random.default_rng(0)
    for bs in (16, 24, 528, 1056, 4096):
        slots = [0, bs - 1, bs, (1 << 31) - 1, (1 << 40) + 7]
        slots += rng.integers(0, 1 << 48, 2000).tolist()
        for s in slots:
            assert W.pagina(int(s), bs) == divmod(int(s), bs)


def test_int8_reproduce_la_rotacion():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((50, 256)) * np.exp(rng.standard_normal((50, 1)) * 3)
    bits = W.a_bf16(x)
    xb = torch.from_numpy(bits.view(np.int16)).view(torch.bfloat16).double().numpy()
    y = (W.fwht(np.eye(256, dtype=np.int64)) @ (xb * W.signos()).T).T / 16
    q8, umax, E = W.rotar_int8(bits)
    esc = umax.astype(np.float64) / 127 * 2.0 ** (E.astype(np.float64) - 162)
    err = np.abs(q8 * esc[:, None] - y).max(1) / esc
    assert err.max() <= 0.5 + 1e-6


@toolkit
def test_contrato_sin_punto_flotante():
    orden = [sys.executable, str(RAIZ / "tools/idiotsavant/ptx_sin_fp.py"), str(FUENTE)]
    r = subprocess.run(orden + ["--estricto"], capture_output=True, text=True, cwd=RAIZ)
    assert r.returncode == 0, r.stdout + r.stderr
    fila = next(x for x in r.stdout.splitlines() if x.startswith("sk47_qsa_escribir"))
    assert fila.split()[1:11] == ["0"] * 10 and "ptx ok, sass ok" in fila


@pytest.fixture(scope="module")
def kernel():
    from vllm.idiotsavant.kernels.ptx_lab import Kernel

    return Kernel("sk47_qsa_escribir.cu", "sk47_qsa_escribir", defs=[], warps=10)


def _caso(semilla, tokens, bs):
    """q [T, 8, 256], k y v [T, 256] en bits bf16 dentro de filas con paso, y slots."""
    rng = np.random.default_rng(semilla)
    esc = np.exp(rng.standard_normal((tokens, 10, 1)) * 2)
    x = rng.standard_normal((tokens, 10, 256)) * esc
    x[:, :, rng.integers(0, 256)] *= 30  # un canal grande, como los reales
    if tokens >= 9:
        x[1, 0] = 0.0                    # K entera en cero
        x[2, 1] = rng.standard_normal(256) * 1e-39   # V subnormal
        x[3, 2] = rng.standard_normal(256) * 1e30    # q enorme
        x[4, 0, 5] = np.inf              # inf en la K
        x[5, 1, :128] = 0.0
    bits = W.a_bf16(x)
    ancho = 8 * 256 + 64  # filas con paso, como un corte de un tensor mayor
    filas = np.zeros((tokens, ancho), np.uint16)
    filas[:, :2048] = bits[:, 2:].reshape(tokens, -1)
    kf = np.zeros((tokens, 512 + 8), np.uint16)
    kf[:, :256] = bits[:, 0]
    kf[:, 264:520] = bits[:, 1]
    npag = -(-tokens // bs) + 2
    slots = rng.permutation(npag * bs)[:tokens].astype(np.int64)
    if tokens >= 9:
        slots[[3, 7]] = -1
    return filas, kf, slots, npag


def _lanzar(kernel, filas, kf, slots, ek, bs, blk, npag):
    T = len(slots)
    pool = torch.full((npag * blk,), CENTINELA, dtype=torch.int8, device="cuda")
    q = torch.from_numpy(filas.view(np.int16)).cuda()
    kv = torch.from_numpy(kf.view(np.int16)).cuda()
    sl = torch.from_numpy(slots).cuda()
    q8 = torch.zeros((T, 8, 256), dtype=torch.int8, device="cuda")
    mqb = torch.zeros((T, 8), dtype=torch.int32, device="cuda")
    kernel.lanzar((T, 1), [q, kv, kv[:, 264:], sl, pool, q8, mqb, filas.shape[1],
                           kf.shape[1], kf.shape[1], ek, bs,
                           ctypes.c_uint64(W.magia64(bs)), blk], sync=True)
    return pool.cpu().numpy(), q8.cpu().numpy(), mqb.cpu().numpy()


@gpu
@pytest.mark.parametrize("tokens,bs,ek", [(1, 16, 0), (9, 16, -2), (36, 528, 1)])
def test_bit_a_bit_contra_la_emulacion(kernel, tokens, bs, ek):
    filas, kf, slots, npag = _caso(10 + tokens, tokens, bs)
    blk = bs * 520
    pool, q8, mqb = _lanzar(kernel, filas, kf, slots, ek, bs, blk, npag)
    esperado = np.full(npag * blk, CENTINELA, np.int8)
    q = filas[:, :2048].reshape(tokens, 8, 256)
    eq8, emqb = W.sk47_emu(q, kf[:, :256], kf[:, 264:520], slots, ek, esperado, bs, blk)
    distintos = np.flatnonzero(pool != esperado)
    assert distintos.size == 0, (
        f"{distintos.size} bytes distintos, el primero {distintos[0]}")
    assert np.array_equal(q8, eq8)
    assert np.array_equal(mqb, emqb)


@gpu
def test_lanzamientos_repetidos_dan_los_mismos_bytes(kernel):
    filas, kf, slots, npag = _caso(77, 36, 16)
    a = _lanzar(kernel, filas, kf, slots, 0, 16, 16 * 520, npag)
    for _ in range(20):
        b = _lanzar(kernel, filas, kf, slots, 0, 16, 16 * 520, npag)
        assert all(np.array_equal(x, y) for x, y in zip(a, b))
