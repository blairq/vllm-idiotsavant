# SPDX-License-Identifier: Apache-2.0
"""Cuanto cuestan los expertos del MoE A8 con 1, 2, 4 y 8 filas (verificacion).

Para la cuenta del paso de verificacion de dflash (1,74 ms de expertos por paso en el
perfil) y para saber si juntar filas que comparten experto ahorraria algo. Pesos al
azar con las formas de un rango con TP=2 (los de ``test_a8_q4._Moe``), COPIAS capas
distintas en fila (~200 MB cada una: los pesos tocados no quedan en la L2, como en el
decode), cada llamada en un grafo CUDA.

Que mide, por cantidad de filas T (imprime ``moe8 T=t ...``):
* ``nucleo``: ``a8_q4.moe_nucleo`` entero (SK-42bfr, router, Marlin gate_up, SK-23bf,
  Marlin down, moe_sum), filas distintas.
* ``marlin``: solo los 2 Marlin MoE W4A8 y SK-23bf, con el ruteo ya hecho; con filas
  distintas (cada fila sus 8 expertos: ~8T+1 expertos tocados) y con las T filas
  iguales (los mismos 8 expertos + el compartido: lo mas que puede dar juntar filas
  que comparten experto). Imprime tambien los expertos tocados de cada caso.

No compara numeros (eso es test_a8_q4.py); falla solo si algo no corre.

    PATH=/usr/local/cuda/bin:$PATH .venv/bin/python -m pytest -q -s \\
        --confcutdir=tests/idiotsavant -p no:cacheprovider \\
        tests/idiotsavant/test_moe_a8_filas.py
"""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita GPU")

COPIAS = 4
FILAS = (1, 2, 4, 8)


def _marlin(moe, x, sg):
    """Ruteo y entrada int8 hechos una vez; devuelve (llamada, expertos tocados)."""
    from vllm import _custom_ops as ops
    from vllm.idiotsavant import a8_q4, moe_q4

    T = x.shape[0]
    xr, q1, e1 = a8_q4.q8r_cuda(x, sg, moe.g1)
    bloque = moe_q4.bloque_marlin(T, a8_q4.LB_INT8)
    ids, pesos, orden, eids, npp = moe_q4.router_sk(xr, moe.wr, a8_q4.LB_INT8)
    m = moe.a8
    n = a8_q4.BLOQUE_DOWN
    comun = dict(
        workspace=m["workspace"],
        sorted_token_ids=orden,
        expert_ids=eids,
        num_tokens_past_padded=npp,
        topk_weights=pesos,
        moe_block_size=bloque,
        b_q_type=m["quant_type"],
        is_k_full=True,
        use_atomic_add=False,
        use_fp32_reduce=True,
        is_zp_float=False,
    )
    c1 = torch.empty((T * a8_q4.SLOTS, 2 * n), dtype=x.dtype, device=x.device)
    c3 = torch.empty((T * a8_q4.SLOTS, a8_q4.HS), dtype=x.dtype, device=x.device)

    def llamada():
        ops.moe_wna16_marlin_gemm(
            q1,
            c1,
            m["w1"],
            None,
            m["w1_scale"],
            e1,
            None,
            None,
            None,
            None,
            top_k=a8_q4.SLOTS,
            mul_topk_weights=False,
            size_m=T,
            size_n=2 * n,
            size_k=a8_q4.HS,
            **comun,
        )
        q2, e2 = a8_q4.silu_q8_cuda(c1, moe.g2)
        ops.moe_wna16_marlin_gemm(
            q2,
            c3,
            m["w2"],
            None,
            m["w2_scale"],
            e2,
            None,
            None,
            None,
            None,
            top_k=1,
            mul_topk_weights=True,
            size_m=T * a8_q4.SLOTS,
            size_n=a8_q4.HS,
            size_k=n,
            **comun,
        )

    return llamada, len(set(ids.flatten().tolist()))


def test_tiempos():
    import test_a8_q4 as ta

    from vllm.idiotsavant import moe_q4

    print()
    moe_q4.trabajo(torch.device(ta.DEV))
    sg = ta._signos()
    capas = [ta._Moe(40 + i) for i in range(COPIAS)]
    for t in FILAS:
        x = ta._x(t, 200 + t)
        igual = x[:1].expand(t, -1).contiguous()
        nucleo = ta._us([lambda c=c, x=x: c.nuestro(x, sg) for c in capas])
        res = {}
        for nombre, xx in (("distintas", x), ("iguales", igual)):
            pares = [_marlin(c, xx, sg) for c in capas]
            res[nombre] = (ta._us([f for f, _ in pares]), pares[0][1])
        (ud, ed), (ui, ei) = res["distintas"], res["iguales"]
        print(
            f"moe8 T={t}: nucleo {nucleo:.2f} us | marlin {ud:.2f} us ({ed} "
            f"expertos) | marlin filas iguales {ui:.2f} us ({ei} expertos)"
        )
        assert nucleo > 0 and ud > 0 and ui > 0
