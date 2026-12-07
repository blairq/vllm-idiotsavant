# SPDX-License-Identifier: Apache-2.0
"""SK-90 (la busqueda de la tabla PLE en int4g32) en la placa (la parte CPU:
test_sk90.py).

Que garantiza, bit a bit contra ``sk90_emu`` sin tolerancia: int8 [T, 16, 128] y S'
[T, 16] con 1, 2, 7, 8, 9 y 2048 filas, con la tabla en VRAM y fijada por UVA, los
dos rangos de TP=2 (el corte dentro de una cabeza; la suma es la tabla entera), ids y
contexto int32 e int64, ``padre`` de lista (igual que sin padre) y de arbol, y una
cabeza con un formato sin kernel (S' NaN, int8 0).

    PATH=/usr/local/cuda/bin:$PATH .venv/bin/python -m pytest -q \\
        --confcutdir=tests/idiotsavant -p no:cacheprovider \\
        tests/idiotsavant/test_sk90_gpu.py
"""

import pathlib
import sys

import numpy as np
import pytest
import torch

RAIZ = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "tools/idiotsavant/qwen4_looped"))
import sk51_emu  # noqa: E402
import sk90_emu as emu  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita GPU")
DEV = "cuda"
VOCAB = 248320
CHICA = sk51_emu.escaladas(4096)


def _rangos(K):
    total = K.desp[-1] + K.primos[-1]
    corte = K.desp[8] + 37
    return ((0, corte), (corte, total))


def _tabla(filas, inicio, uva):
    datos = torch.from_numpy(emu.fila_sintetica(np.arange(inicio, inicio + filas)))
    if not uva:
        return datos.to(DEV)
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

    fijada = torch.empty((filas, emu.BYTES_FILA), dtype=torch.uint8, pin_memory=True)
    fijada.copy_(datos)
    vista = get_accelerator_view_from_cpu_tensor(fijada)
    vista._fijada = fijada
    return vista


def _lote(rng, largos, ids_dt=np.int32, ctx_dt=np.int32):
    n = sum(largos)
    ids = rng.integers(0, VOCAB, n).astype(ids_dt)
    ids[rng.random(n) < 0.05] = CHICA.eos
    qsl = np.concatenate([[0], np.cumsum(largos)]).astype(np.int32)
    ctx = rng.integers(0, VOCAB, (len(largos), 2)).astype(ctx_dt)
    return ids, qsl, ctx


def _correr(ids, qsl, ctx, tabla, inicio, fin, padre=None, fmt=0):
    from vllm.idiotsavant import ple_i4_q4 as H

    T = len(ids)
    _, sal, esc = H.salida_y_escala(T, DEV)
    sal.fill_(99)
    esc.fill_(7)
    H.sk90_cuda(torch.from_numpy(ids).to(DEV), torch.from_numpy(qsl).to(DEV),
                torch.from_numpy(np.ascontiguousarray(ctx)).to(DEV), tabla, sal, esc,
                (CHICA.mult, CHICA.primos, CHICA.desp, CHICA.eos), inicio, fin, fmt,
                None if padre is None else torch.from_numpy(
                    np.asarray(padre, np.int32)).to(DEV))
    torch.cuda.synchronize()
    return sal.cpu().numpy(), esc.cpu().numpy().view(np.uint16)


def _comparar(ids, qsl, ctx, uva=False, padre=None, fmt=0):
    th = emu.ids_emu(CHICA, ids, qsl, ctx, padre)
    suma = np.zeros((len(ids), 16, 128), np.int64)
    for inicio, fin in _rangos(CHICA):
        q8, sp = _correr(ids, qsl, ctx, _tabla(fin - inicio, inicio, uva), inicio,
                         fin, padre, fmt)
        rq, rsp = emu.salida_emu(th, lambda f, i=inicio: emu.fila_sintetica(f + i),
                                 inicio, fin, fmt)
        np.testing.assert_array_equal(q8, rq)
        np.testing.assert_array_equal(sp, rsp)
        suma += q8
    if fmt == 0:
        np.testing.assert_array_equal(suma, emu.desempaquetar(
            emu.fila_sintetica(th))[0])


@pytest.mark.parametrize("T", [1, 2, 7, 8, 9, 2048])
@pytest.mark.parametrize("uva", [False, True])
def test_igual_a_la_emulacion(T, uva):
    _comparar(*_lote(np.random.default_rng(T), [T]), uva=uva)


@pytest.mark.parametrize("ids_dt", [np.int32, np.int64])
@pytest.mark.parametrize("ctx_dt", [np.int32, np.int64])
def test_tipos_y_varios_pedidos(ids_dt, ctx_dt):
    _comparar(*_lote(np.random.default_rng(5), [8, 3, 1, 8], ids_dt, ctx_dt))


def test_padre_lista_y_arbol():
    ids, qsl, ctx = _lote(np.random.default_rng(6), [8, 5])
    lista = np.concatenate([np.arange(-1, b - a - 1) for a, b in zip(qsl, qsl[1:])])
    _comparar(ids, qsl, ctx, padre=lista)
    _comparar(ids, qsl, ctx, padre=[-1, 0, 1, 0, 3, 1, 5, 2, -1, 0, 0, 1, 2])


def test_formato_sin_kernel():
    _comparar(*_lote(np.random.default_rng(7), [8]), fmt=1 << 6)
