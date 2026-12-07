# SPDX-License-Identifier: Apache-2.0
"""Emulación de SK-51 (tools/idiotsavant/qwen4_looped/sk51_emu.py) contra el fork,
en CPU.

Que garantiza
-------------
* Los ids [T, 16] son los de ``compute_ngram_ids`` del fork, bit a bit, con lotes de
  1 a 9 filas (decode y verificación) y de 2048 (prefill), varias peticiones,
  peticiones vacías, EOS en el texto y en el contexto, tokens de relleno detrás de
  ``qsl[-1]`` (los de los grafos), ids int32 e int64 y tokens fuera del vocabulario o
  negativos (el desborde y el módulo de piso).
* Lo mismo sobre texto real (``datos/calib.eval.npy``) partido como lo parte el
  servidor: trozos de 2048 con el contexto de los dos tokens anteriores, y pasos de 1
  y de 8 tokens.
* El módulo de Barrett da el módulo de piso de Python para los bordes de int64.
* La salida [T, 16, 128] de cada rango es la de ``VocabParallelEmbedding`` (máscara +
  búsqueda + ``masked_fill``), y la suma de los dos rangos es la tabla entera.
* Las constantes por defecto del .cu son las del Qwen4.

    CUDA_VISIBLE_DEVICES= .venv/bin/python -m pytest -q --noconftest \
        tests/idiotsavant/test_sk51_emu.py
"""

import pathlib
import re
import sys

import numpy as np
import pytest

RAIZ = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "tools/idiotsavant/qwen4_looped"))

import sk51_emu as emu  # noqa: E402
import candado_gpu  # noqa: E402

K = emu.Constantes.qwen4()
EVAL = candado_gpu.datos() / "calib.eval.npy"
VOCAB = 248320


def _lote(rng, largos, eos_frac=0.02, relleno=0, dtype=np.int32, ctx_eos=0.3):
    """Un lote: ids, qsl, contexto [R, 2]."""
    n = sum(largos) + relleno
    ids = rng.integers(0, VOCAB, n).astype(dtype)
    ids[rng.random(n) < eos_frac] = K.eos
    qsl = np.concatenate([[0], np.cumsum(largos)]).astype(np.int32)
    ctx = rng.integers(0, VOCAB, (len(largos), 2)).astype(np.int32)
    ctx[rng.random(ctx.shape) < ctx_eos] = K.eos
    return ids, qsl, ctx


def _igual(ids, qsl, ctx):
    a = emu.ids_emu(K, ids, qsl, ctx)
    b = emu.ids_fork(K, ids, qsl, ctx)
    np.testing.assert_array_equal(a, b)
    return a


@pytest.mark.parametrize("T", [1, 2, 3, 7, 8, 9])
def test_decode_y_verificacion(T):
    rng = np.random.default_rng(T)
    for _ in range(20):
        _igual(*_lote(rng, [T], eos_frac=0.2))


def test_prefill_2048():
    rng = np.random.default_rng(0)
    _igual(*_lote(rng, [2048]))


def test_varias_peticiones_vacias_y_relleno():
    rng = np.random.default_rng(1)
    _igual(*_lote(rng, [5, 0, 3, 1, 0, 9], eos_frac=0.1, relleno=7))
    _igual(*_lote(rng, [1, 1, 1, 1], relleno=4))
    _igual(*_lote(rng, [300, 0, 1700], relleno=48, dtype=np.int64))


def test_eos_seguidos_y_al_principio():
    ids = np.array([K.eos, K.eos, 5, K.eos, 7, 8, 9, K.eos], np.int32)
    for ctx in ([[K.eos, K.eos]], [[3, K.eos]], [[K.eos, 4]], [[3, 4]]):
        _igual(ids, np.array([0, 8], np.int32), np.array(ctx, np.int32))


def test_fuera_de_vocabulario_y_negativos():
    rng = np.random.default_rng(2)
    ids = rng.integers(-(2**31), 2**31 - 1, 512).astype(np.int64)
    ids[:4] = [-1, 0, 2**31 - 1, -(2**31)]
    ctx = np.array([[-5, 2**31 - 1]], np.int64)
    _igual(ids, np.array([0, 512], np.int32), ctx)


def test_barrett_bordes():
    for p, mb in zip(K.primos, K.mb):
        xs = [0, 1, p - 1, p, p + 1, 2**63 - 1, -1, -p, -p - 1, -(2**63), 2**62 + 17]
        x = np.array(xs, np.int64)
        got = emu.mod_piso(x, p, mb).astype(np.int64)
        assert got.tolist() == [v % p for v in xs]


@pytest.mark.skipif(not EVAL.exists(), reason="falta datos/calib.eval.npy")
@pytest.mark.parametrize("paso", [1, 8, 2048])
def test_texto_real(paso):
    toks = np.load(EVAL)[:4]
    for s in toks:
        s = s.astype(np.int32)
        hechos = 0
        while hechos < (len(s) if paso == 2048 else 64):
            fin = min(hechos + paso, len(s))
            ctx = np.full((1, 2), K.eos, np.int32)
            for j in (0, 1):
                k = hechos - 2 + j
                if k >= 0:
                    ctx[0, j] = s[k]
            _igual(s[hechos:fin], np.array([0, fin - hechos], np.int32), ctx)
            hechos = fin


def test_salida_por_rango_y_suma():
    # La tabla es sintética (bytes calculados del número de fila): nunca se aloja.
    rng = np.random.default_rng(3)
    ids, qsl, ctx = _lote(rng, [40, 25])
    th = emu.ids_emu(K, ids, qsl, ctx)
    total = K.desp[-1] + K.primos[-1]
    corte = 80_001_792
    partes = []
    for inicio, fin in ((0, corte), (corte, 2 * corte)):

        def local(f, inicio=inicio):
            return emu.fila_sintetica(f + inicio)

        a = emu.salida_emu(th, local, inicio, fin)
        b = emu.salida_fork(th, local, inicio, fin)
        np.testing.assert_array_equal(a, b)
        partes.append(a.astype(np.int64))
    assert total <= 2 * corte
    # La suma de los dos rangos es la tabla entera: cada fila tiene un solo dueño.
    np.testing.assert_array_equal(partes[0] + partes[1], emu.fila_sintetica(th))


def test_constantes_por_defecto_del_cu():
    src = (RAIZ / "vllm/idiotsavant/kernels/cuda/sk51_ple_ids.cu").read_text()
    val = {m: int(v) for m, v in re.findall(r"#define ([MPO]\d+) (\d+)ULL", src)}
    assert [val[f"M{i}"] for i in range(3)] == K.mult
    assert [val[f"P{i}"] for i in range(16)] == K.primos
    assert [val[f"O{i}"] for i in range(16)] == K.desp
    assert f"#define EOS {K.eos}LL" in src


def test_constantes_escaladas():
    # Las de las pruebas en la placa (tabla chica): los mismos ids que el fork.
    k = emu.escaladas(4096)
    rng = np.random.default_rng(4)
    ids, qsl, ctx = _lote(rng, [700, 0, 3, 1], eos_frac=0.05, relleno=5)
    np.testing.assert_array_equal(
        emu.ids_emu(k, ids, qsl, ctx), emu.ids_fork(k, ids, qsl, ctx)
    )
