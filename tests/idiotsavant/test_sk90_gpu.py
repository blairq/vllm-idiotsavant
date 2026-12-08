# SPDX-License-Identifier: Apache-2.0
"""SK-90 (la busqueda de la tabla PLE en int4g32) en la placa (la parte CPU:
test_sk90.py).

Que garantiza, bit a bit contra ``sk90_emu`` sin tolerancia: int8 [T, 16, 128] y S'
[T, 16] con 1, 2, 7, 8, 9 y 2048 filas, con la tabla en VRAM y fijada por UVA, los
dos rangos de TP=2 (el corte dentro de una cabeza; la suma es la tabla entera), ids y
contexto int32 e int64, ``padre`` de lista (igual que sin padre) y de arbol, y una
cabeza con un formato sin kernel (S' NaN, int8 0). Con la tabla en VRAM, en RAM
fijada y en el archivo plano mapeado sin fijar (``--ple-disco``, HMM; tambien despues
de soltar sus paginas y dentro de un grafo CUDA), los mismos bytes; la RAM fijada con
el tamano justo (``fijada_exacta``) tambien (DECISIONES 62).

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


def _en_disco(directorio, filas, inicio):
    """La tabla del rango en el archivo plano de ``ple_lugar_q4.TablaEnDisco``,
    escrita por trozos y mapeada sin fijar (VLLM_Q4_PLE_DISCO, DECISIONES 62)."""
    from vllm.idiotsavant import ple_lugar_q4

    modelo = directorio / "modelo"
    modelo.mkdir(parents=True, exist_ok=True)
    (modelo / "config.json").write_text("{}")
    datos = torch.from_numpy(emu.fila_sintetica(np.arange(inicio, inicio + filas)))
    t = ple_lugar_q4.TablaEnDisco(modelo, inicio, inicio + filas, emu.BYTES_FILA,
                                  carpeta=directorio / "c")
    for a in range(0, filas, 1000):
        t.trozo(inicio + a, datos[a:a + 1000])
    t.terminar()
    t.mapear(cada=0)
    return t


def _fijada_exacta(filas, inicio):
    """La tabla en RAM fijada con el tamano justo (``ple_lugar_q4.fijada_exacta``,
    como la crea ``ple_int4g32m`` con ``ple_en_ram``), leida por UVA."""
    from vllm.idiotsavant import ple_lugar_q4
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

    fijada = ple_lugar_q4.fijada_exacta((filas, emu.BYTES_FILA))
    fijada.copy_(torch.from_numpy(emu.fila_sintetica(np.arange(inicio,
                                                               inicio + filas))))
    vista = get_accelerator_view_from_cpu_tensor(fijada)
    vista._fijada = fijada
    return vista


def test_la_placa_lee_memoria_paginable():
    from vllm.idiotsavant import ple_lugar_q4

    assert ple_lugar_q4.hmm(torch.cuda.current_device()), \
        "sin HMM: la tabla en disco (VLLM_Q4_PLE_DISCO) no se puede leer"


@pytest.mark.parametrize("T", [1, 8, 2048])
def test_mismos_bits_en_la_placa_en_ram_fijada_y_en_disco(tmp_path, T):
    """VLLM_Q4_PLE_VRAM y VLLM_Q4_PLE_DISCO solo cambian a donde apunta la tabla:
    la salida y S' de SK-90 son los mismos bytes con la tabla en la VRAM, en RAM
    fijada (UVA) y en el archivo mapeado (HMM), en los dos rangos; con el disco,
    tambien despues de soltar las paginas (la placa las vuelve a pedir)."""
    ids, qsl, ctx = _lote(np.random.default_rng(100 + T), [T])
    for inicio, fin in _rangos(CHICA):
        placa = _correr(ids, qsl, ctx, _tabla(fin - inicio, inicio, False), inicio,
                        fin)
        fijada = _correr(ids, qsl, ctx, _tabla(fin - inicio, inicio, True), inicio,
                         fin)
        exacta = _correr(ids, qsl, ctx, _fijada_exacta(fin - inicio, inicio), inicio,
                         fin)
        t = _en_disco(tmp_path / f"r{inicio}", fin - inicio, inicio)
        disco = _correr(ids, qsl, ctx, t.tabla, inicio, fin)
        assert t.residente() > 0
        t.soltar()
        disco2 = _correr(ids, qsl, ctx, t.tabla, inicio, fin)
        for otro in (fijada, exacta, disco, disco2):
            np.testing.assert_array_equal(placa[0], otro[0])
            np.testing.assert_array_equal(placa[1], otro[1])


def test_disco_dentro_de_un_grafo_cuda(tmp_path):
    """La tabla en disco dentro de un grafo capturado (como el decode del servidor):
    la reproduccion da los bits de la tabla en la VRAM."""
    from vllm.idiotsavant import ple_i4_q4 as H

    ids, qsl, ctx = _lote(np.random.default_rng(9), [8])
    inicio, fin = _rangos(CHICA)[1]
    esperado = _correr(ids, qsl, ctx, _tabla(fin - inicio, inicio, False), inicio, fin)
    t = _en_disco(tmp_path, fin - inicio, inicio)
    x = torch.from_numpy(ids).to(DEV)
    q = torch.from_numpy(qsl).to(DEV)
    c = torch.from_numpy(np.ascontiguousarray(ctx)).to(DEV)
    _, sal, esc = H.salida_y_escala(len(ids), DEV)
    consts = (CHICA.mult, CHICA.primos, CHICA.desp, CHICA.eos)
    H.sk90_cuda(x, q, c, t.tabla, sal, esc, consts, inicio, fin)
    torch.cuda.synchronize()
    sal.fill_(99)
    esc.fill_(7)
    t.soltar()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        H.sk90_cuda(x, q, c, t.tabla, sal, esc, consts, inicio, fin)
    g.replay()
    torch.cuda.synchronize()
    np.testing.assert_array_equal(sal.cpu().numpy(), esperado[0])
    np.testing.assert_array_equal(esc.cpu().numpy().view(np.uint16), esperado[1])
