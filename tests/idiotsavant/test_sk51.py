# SPDX-License-Identifier: Apache-2.0
"""SK-51 (búsqueda de la tabla PLE del Qwen4 en un kernel entero) en la placa.

Que garantiza
-------------
* Bit a bit igual a la emulación (tools/idiotsavant/qwen4_looped/sk51_emu.py), sin
  tolerancia: ids [T, 16] y bytes [T, 16, 128], con 1, 2, 3, 7, 8, 9, 64 y 2048
  filas, varias peticiones (vacías incluidas), tokens de relleno, EOS, ids int32 e
  int64 y contexto int32 e int64. La emulación ya es igual al fork en CPU
  (test_sk51_emu.py); acá además se compara con ``compute_ngram_ids`` del fork en
  la placa.
* Con las constantes del Qwen4 (primos de 10^7, tabla en una ventana) y con unas
  escaladas (tabla chica, el corte de TP=2 dentro de una cabeza como en el modelo).
* La tabla en RAM fijada leída por UVA (como ``ple_en_ram``) da lo mismo que en VRAM.
* Los dos rangos sumados dan la tabla entera (la suma int8 del all-reduce es exacta).
* En un grafo CUDA (``ESCRIBIR_IDS=0``, como en el servidor): capturado una vez y
  reproducido con otros tokens, otro contexto y otro ``qsl`` del mismo largo, da lo
  mismo que la emulación.
* ptxas no derrama registros.

    # en la placa, con nvcc en el PATH:
    .venv/bin/python -m pytest -q --noconftest tests/idiotsavant/test_sk51.py
"""

import pathlib
import sys

import numpy as np
import pytest
import torch

RAIZ = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "tools/idiotsavant/qwen4_looped"))

import sk51_emu as emu  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita GPU")

DEV = "cuda"
VOCAB = 248320
Q4 = emu.Constantes.qwen4()
CHICA = emu.escaladas(4096)


def _consts(K):
    return (K.mult, K.primos, K.desp, K.eos)


def _lote(rng, largos, eos_frac=0.03, relleno=0, ids_dt=np.int32, ctx_dt=np.int32):
    n = sum(largos) + relleno
    ids = rng.integers(0, VOCAB, n).astype(ids_dt)
    ids[rng.random(n) < eos_frac] = Q4.eos
    qsl = np.concatenate([[0], np.cumsum(largos)]).astype(np.int32)
    ctx = rng.integers(0, VOCAB, (len(largos), 2)).astype(ctx_dt)
    ctx[rng.random(ctx.shape) < 0.3] = Q4.eos
    return ids, qsl, ctx


def _tabla(filas: int, inicio: int, uva: bool) -> torch.Tensor:
    """Filas [inicio, inicio + filas) de la tabla sintética, en VRAM o fijada + UVA."""
    datos = torch.from_numpy(emu.fila_sintetica(np.arange(inicio, inicio + filas)))
    if not uva:
        return datos.to(DEV)
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

    fijada = torch.empty((filas, 128), dtype=torch.uint8, pin_memory=True)
    fijada.copy_(datos)
    vista = get_accelerator_view_from_cpu_tensor(fijada)
    vista._fijada = fijada  # que no se libere mientras se usa
    return vista


def _correr(K, ids, qsl, ctx, tabla, inicio, fin, con_ids=True):
    from vllm.idiotsavant import ple_q4

    T = len(ids)
    x = torch.from_numpy(ids).to(DEV)
    q = torch.from_numpy(qsl).to(DEV)
    c = torch.from_numpy(np.ascontiguousarray(ctx)).to(DEV)
    out_ids = torch.full((T, 16), -7, dtype=torch.long, device=DEV) if con_ids else None
    sal = torch.full((T, 16, 128), 99, dtype=torch.int8, device=DEV)
    ple_q4.sk51_cuda(x, q, c, tabla, out_ids, sal, _consts(K), inicio, fin)
    torch.cuda.synchronize()
    got = sal.view(torch.uint8).cpu().numpy()
    return (out_ids.cpu().numpy() if con_ids else None), got


def _rangos(K):
    """Los dos rangos de TP=2 con el corte dentro de la cabeza 8, como el modelo."""
    total = K.desp[-1] + K.primos[-1]
    corte = K.desp[8] + 37
    return ((0, corte), (corte, total))


@pytest.mark.parametrize("T", [1, 2, 3, 7, 8, 9, 64, 2048])
@pytest.mark.parametrize("uva", [False, True])
def test_igual_a_la_emulacion_tabla_chica(T, uva):
    rng = np.random.default_rng(T)
    ids, qsl, ctx = _lote(rng, [T], eos_frac=0.1)
    ref_ids = emu.ids_emu(CHICA, ids, qsl, ctx)
    suma = np.zeros((T, 16, 128), np.int64)
    for inicio, fin in _rangos(CHICA):
        tabla = _tabla(fin - inicio, inicio, uva)
        got_ids, got = _correr(CHICA, ids, qsl, ctx, tabla, inicio, fin)
        np.testing.assert_array_equal(got_ids, ref_ids)
        ref = emu.salida_emu(
            ref_ids, lambda f, i=inicio: emu.fila_sintetica(f + i), inicio, fin
        )
        np.testing.assert_array_equal(got, ref)
        suma += got
    np.testing.assert_array_equal(suma, emu.fila_sintetica(ref_ids))


@pytest.mark.parametrize("ids_dt", [np.int32, np.int64])
@pytest.mark.parametrize("ctx_dt", [np.int32, np.int64])
def test_lotes_mezclados_y_tipos(ids_dt, ctx_dt):
    rng = np.random.default_rng(11)
    ids, qsl, ctx = _lote(rng, [5, 0, 9, 1, 0, 700], 0.05, 13, ids_dt, ctx_dt)
    inicio, fin = _rangos(CHICA)[1]
    tabla = _tabla(fin - inicio, inicio, uva=True)
    got_ids, _ = _correr(CHICA, ids, qsl, ctx, tabla, inicio, fin)
    np.testing.assert_array_equal(got_ids, emu.ids_emu(CHICA, ids, qsl, ctx))


@pytest.mark.parametrize("T", [1, 9, 2048])
def test_constantes_del_qwen4_contra_el_fork_en_la_placa(T):
    rng = np.random.default_rng(100 + T)
    ids, qsl, ctx = _lote(rng, [T])
    # Una ventana de 250 mil filas alrededor del corte de TP=2 (las búsquedas de
    # afuera dan ceros): la tabla de verdad son 20 GB.
    inicio, fin = 79_900_000, 80_150_000
    tabla = _tabla(fin - inicio, inicio, uva=True)
    got_ids, got = _correr(Q4, ids, qsl, ctx, tabla, inicio, fin)
    f = emu.capa_fork(Q4, T, 1, DEV)
    fork = f.compute_ngram_ids(
        torch.from_numpy(ids).to(DEV),
        torch.from_numpy(qsl).to(DEV),
        torch.from_numpy(ctx).to(DEV),
    )
    np.testing.assert_array_equal(got_ids, fork.cpu().numpy())
    ref = emu.salida_emu(
        got_ids, lambda f, i=inicio: emu.fila_sintetica(f + i), inicio, fin
    )
    np.testing.assert_array_equal(got, ref)


def test_grafo_cuda_sin_ids():
    from vllm.idiotsavant import ple_q4

    T, R = 9, 3
    inicio, fin = _rangos(CHICA)[0]
    tabla = _tabla(fin - inicio, inicio, uva=True)
    x = torch.zeros(T, dtype=torch.int32, device=DEV)
    q = torch.zeros(R + 1, dtype=torch.int32, device=DEV)
    c = torch.zeros((R, 2), dtype=torch.int32, device=DEV)
    sal = torch.zeros((T, 16, 128), dtype=torch.int8, device=DEV)

    def cargar(rng, largos):
        ids, qsl, ctx = _lote(rng, largos, eos_frac=0.1)
        x.copy_(torch.from_numpy(ids))
        q.copy_(torch.from_numpy(qsl))
        c.copy_(torch.from_numpy(ctx))
        return ids, qsl, ctx

    rng = np.random.default_rng(5)
    cargar(rng, [3, 3, 3])
    ple_q4.sk51_cuda(x, q, c, tabla, None, sal, _consts(CHICA), inicio, fin)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        ple_q4.sk51_cuda(x, q, c, tabla, None, sal, _consts(CHICA), inicio, fin)
    for largos in ([3, 3, 3], [1, 0, 8], [9, 0, 0], [0, 2, 7]):
        ids, qsl, ctx = cargar(rng, largos)
        g.replay()
        torch.cuda.synchronize()
        th = emu.ids_emu(CHICA, ids, qsl, ctx)
        ref = emu.salida_emu(
            th, lambda f, i=inicio: emu.fila_sintetica(f + i), inicio, fin
        )
        np.testing.assert_array_equal(sal.view(torch.uint8).cpu().numpy(), ref)


def test_sin_derrame():
    from vllm.idiotsavant import ple_q4
    from vllm.idiotsavant.kernels.ptx_lab import Kernel

    for ids64 in (False, True):
        for escribir in (False, True):
            d = ple_q4.defines(*_consts(Q4), ids64, False, escribir)
            r = Kernel("sk51_ple_ids.cu", "sk51_ple_ids", defs=d, warps=4).recursos()
            assert r["derrame_st"] == 0 and r["derrame_ld"] == 0, r
