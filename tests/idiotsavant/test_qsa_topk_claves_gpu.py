"""En la placa: ``topk_estable_claves`` contra ``topk_estable`` (la seleccion estable
de la QSA de la candidata, DECISIONES 56) con la forma servida: 8 filas de
verificacion, 32768 columnas (131072 / 4, todas aunque se vean menos), k = 512.
Bit a bit con empates (muchos 0.0) y largos de 516 (codigo, paso 687), 2732 (10k) y
8514 (agente de 34k); y el tiempo de cada una por llamada (una por capa QSA y paso),
impreso para la fila del panel. No hay umbral de tiempo: lo decide la lectura."""

import pytest
import torch

from vllm.models.qwen4_exp.nvidia.ops import qsa as Q

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="placa")

FILAS, COLUMNAS, K = 8, 32768, 512


def _datos(largo: int, semilla: int):
    g = torch.Generator(device="cuda").manual_seed(semilla)
    x = torch.rand((FILAS, COLUMNAS), generator=g, device="cuda")
    # suma de max(q.k, 0): la mitad en 0.0 exacto, el resto en pocos niveles
    x = torch.where(x < 0.5, 0.0, torch.round(x * 8) / 8)
    largos = torch.full((FILAS,), largo, dtype=torch.int32, device="cuda")
    largos -= torch.arange(FILAS, dtype=torch.int32, device="cuda")
    return x, largos


def _ms(fn, veces=200) -> float:
    for _ in range(10):
        fn()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    a.record()
    for _ in range(veces):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / veces


@pytest.mark.parametrize("largo", [516, 2732, 8514])
def test_claves_igual_y_tiempo(largo):
    x, largos = _datos(largo, largo)
    a = torch.empty((FILAS, K), dtype=torch.int32, device="cuda")
    b = torch.empty_like(a)
    Q.topk_estable(x, largos, K, a)
    Q.topk_estable_claves(x, largos, K, b)
    assert torch.equal(a, b)
    t_a = _ms(lambda: Q.topk_estable(x, largos, K, a))
    t_b = _ms(lambda: Q.topk_estable_claves(x, largos, K, b))
    print(f"\n[topk QSA] largo {largo}: estable {t_a * 1000:.1f} us, "
          f"claves {t_b * 1000:.1f} us por llamada")
