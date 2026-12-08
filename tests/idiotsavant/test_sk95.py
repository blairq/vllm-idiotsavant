# SPDX-License-Identifier: Apache-2.0
"""SK-95 (la seleccion de bloques del indexador QSA, determinista, DECISIONES 60) en la
placa. Va por el panel, nunca con pytest suelto:

    .venv/bin/python tools/idiotsavant/qwen4_looped/lanzar_q4.py pruebas test_sk95.py --fondo

Que garantiza
-------------
* Bit a bit igual a ``topk_estable`` (la seleccion estable de la candidata, ops/qsa.py)
  y a su emulacion (sk95_emu.py) con la forma servida: 8 filas, 32768 columnas, k 512,
  largos 0, 1, 511, 512, 513, 516, 2732, 8514 y 32768 (y todos mezclados en un lote),
  con muchos empates en 0.0 (la mitad), -0.0 mezclado, pocos niveles y valores
  distintos; las columnas fuera de largo con basura (NaN, 1e30) no cuentan.
* logits como vista con paso de fila mayor que las columnas y salida con paso mayor
  que k: lee y escribe solo lo suyo.
* Determinista: 20 llamadas y un grafo CUDA repetido dan los mismos bits.
* Con valores distintos (sin empates), el mismo conjunto que ``persistent_topk``.
* ``test_tiempos``: us por llamada (en un grafo CUDA, 200 llamadas) de SK-95 contra
  ``topk_estable`` y ``persistent_topk`` con largos 516, 2732 y 8514. Imprime
  ``fila sk95 ...``. Sin umbral: lo decide la lectura.
"""

import pathlib
import sys

import numpy as np
import pytest
import torch

sys.path.insert(
    0,
    str(pathlib.Path(__file__).resolve().parents[2] / "tools/idiotsavant/qwen4_looped"),
)

import sk95_emu  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="sin placa")

FILAS, COLUMNAS, K = 8, 32768, 512
LARGOS = (0, 1, 511, 512, 513, 516, 2732, 8514, 32768)


def _q():
    from vllm.models.qwen4_exp.nvidia.ops import qsa

    return qsa


def _sk95(x, largos, out, k=K):
    from vllm.idiotsavant import qsa_topk_q4

    qsa_topk_q4.topk(x, largos, k, out)


def _datos(largos, semilla, tipo="empates"):
    g = torch.Generator(device="cuda").manual_seed(semilla)
    filas = len(largos)
    if tipo == "distintos":
        x = torch.randn((filas, COLUMNAS), generator=g, device="cuda")
    else:
        r = torch.rand((filas, COLUMNAS), generator=g, device="cuda")
        # suma de max(q.k, 0): la mitad en 0.0 exacto (algunos -0.0), el resto en pocos
        # niveles
        x = torch.where(r < 0.5, 0.0, torch.round(r * 8) / 8)
        x = torch.where(r < 0.05, -0.0, x)
    lg = torch.tensor(largos, dtype=torch.int32, device="cuda")
    col = torch.arange(COLUMNAS, device="cuda")
    basura = torch.where(col % 2 == 0, float("nan"), 1e30)
    x = torch.where(col[None, :] >= lg[:, None].long(), basura[None, :], x)
    return x, lg


def _igual_a_estable_y_emu(x, lg, emu=True):
    a = torch.full((len(lg), K), 7, dtype=torch.int32, device="cuda")
    b = torch.full_like(a, 7)
    _q().topk_estable(x, lg, K, a)
    _sk95(x, lg, b)
    assert torch.equal(a, b)
    if emu:
        e = sk95_emu.seleccion(x.cpu().numpy(), lg.cpu().numpy(), K)
        assert np.array_equal(b.cpu().numpy(), e)
    return b


@pytest.mark.parametrize("largo", LARGOS)
@pytest.mark.parametrize("tipo", ["empates", "distintos"])
def test_bit_a_bit_por_largo(largo, tipo):
    x, lg = _datos([largo] * FILAS, largo + (tipo == "distintos"), tipo)
    _igual_a_estable_y_emu(x, lg, emu=largo in (513, 2732))


def test_bit_a_bit_largos_mezclados_y_vistas():
    x, lg = _datos(list(LARGOS), 11)
    _igual_a_estable_y_emu(x, lg)
    # logits con paso de fila 33000 y salida con paso 600: el resto no se toca
    ancho = torch.full((len(LARGOS), 33000), float("nan"), device="cuda")
    ancho[:, :COLUMNAS] = x
    vista = ancho[:, :COLUMNAS]
    sal = torch.full((len(LARGOS), 600), 7, dtype=torch.int32, device="cuda")
    _sk95(vista, lg, sal[:, :K])
    a = torch.empty((len(LARGOS), K), dtype=torch.int32, device="cuda")
    _q().topk_estable(x, lg, K, a)
    assert torch.equal(sal[:, :K], a)
    assert bool((sal[:, K:] == 7).all())


def test_determinista_y_en_grafo():
    x, lg = _datos([8514, 2732, 516, 513, 32768, 8514, 600, 9000], 5)
    ref = torch.empty((FILAS, K), dtype=torch.int32, device="cuda")
    _sk95(x, lg, ref)
    out = torch.empty_like(ref)
    for _ in range(20):
        out.fill_(-7)
        _sk95(x, lg, out)
        assert torch.equal(out, ref)
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        _sk95(x, lg, out)
    torch.cuda.current_stream().wait_stream(s)
    with torch.cuda.graph(g):
        _sk95(x, lg, out)
    for _ in range(20):
        out.fill_(-7)
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, ref)


def _persistent(x, lg, out, ws):
    torch.ops._C.persistent_topk(x, lg, out, ws, K, x.shape[1])


def _ws():
    return torch.empty((_q()._TOPK_WORKSPACE_BYTES,), dtype=torch.uint8, device="cuda")


def test_mismo_conjunto_que_persistent_sin_empates():
    x, lg = _datos([516, 2732, 8514, 32768, 513, 1000, 4096, 20000], 3, "distintos")
    b = torch.empty((FILAS, K), dtype=torch.int32, device="cuda")
    _sk95(x, lg, b)
    p = torch.empty_like(b)
    _persistent(x, lg, p, _ws())
    assert torch.equal(p.sort(dim=1).values, b)


def _us(fn, por_grafo=20, repes=10) -> float:
    """us por llamada dentro de un grafo CUDA (como se sirve: sin el costo de lanzar
    desde Python)."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(por_grafo):
            fn()
    g.replay()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    a.record()
    for _ in range(repes):
        g.replay()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) * 1000 / (por_grafo * repes)


@pytest.mark.parametrize("largo", [516, 2732, 8514])
def test_tiempos(largo):
    x, lg = _datos([largo - i for i in range(FILAS)], largo)
    out = torch.empty((FILAS, K), dtype=torch.int32, device="cuda")
    ws = _ws()
    t_e = _us(lambda: _q().topk_estable(x, lg, K, out))
    t_p = _us(lambda: _persistent(x, lg, out, ws))
    t_s = _us(lambda: _sk95(x, lg, out))
    print(f"\nfila sk95 largo {largo}: estable {t_e:.1f} us, persistent {t_p:.1f} us, "
          f"sk95 {t_s:.1f} us por llamada (8 filas, k 512)", flush=True)
