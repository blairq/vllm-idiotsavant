# SPDX-License-Identifier: Apache-2.0
"""SK-43bf (copia bf16 de SK-43, router del MoE de Qwen4) en la placa.

Que garantiza
-------------
* Bit a bit igual a la emulacion (tools/idiotsavant/qwen4_looped/sk43bf_emu.py), sin
  tolerancia: logits (redondeados a bf16), los 8 elegidos y su orden, topk_w (pesos
  y compuerta, con exp_det / rec_det), sorted_ids, expert_ids y npp. Con 1, 9 y 36
  filas y bloque de Marlin 8 (entrada bf16) y 16 (entrada int8).
* El paso de fase con contadores atomicos con bloques de verdad en paralelo (36
  filas = 33 x 9 bloques): 50 lanzamientos seguidos dan lo mismo y dejan los
  contadores en cero.
* Los indices son los de ``moe_align_block_size`` de vLLM (el op real, con 257
  expertos): mismo npp, mismo experto por bloque y las mismas filas por experto.
* Contra el camino del fork (F.linear bf16 de cuBLAS + topk_softmax): los mismos 8
  expertos salvo casi-empates del logit bf16, y los pesos cerca.
* Una fila da los mismos bits sola que dentro de un lote de 2 a 16 filas
  (``test_fila_igual_sola_o_en_lote``).
* Empates al indice menor; una fila de ceros elige 0..7 con peso 1/8.
* ptxas no derrama registros.
* ``test_tiempo_por_fase`` imprime cuanto cuesta cada fase (-DFASES=1, 2, 3).

    pytest -q tests/idiotsavant/test_sk43bf.py        # en la placa, con nvcc en el PATH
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

import sk43bf_emu as emu  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita GPU")

DEV = "cuda"
CENTINELA = -7
_K = None


def _kernel():
    global _K
    if _K is None:
        from vllm.idiotsavant.kernels.ptx_lab import Kernel

        _K = Kernel("sk43bf_router.cu", "sk43bf_router", warps=8)
    return _K


def _bf(x):
    u = np.ascontiguousarray(x, np.float32).view(np.uint32)
    return ((u + (((u >> 16) & 1) + 0x7FFF)) >> 16).astype(np.uint16)


def _datos(semilla, m, escala_w=0.04):
    """x [m][2048] y w [257][2048] en bits bf16; logits con desvio ~1.8."""
    g = np.random.default_rng(semilla)
    x = _bf(g.standard_normal((m, emu.ANCHO)))
    w = _bf(g.standard_normal((emu.EXPERTOS + 1, emu.ANCHO)) * escala_w)
    return x, w


def _t(b):
    return torch.from_numpy(np.ascontiguousarray(b).view(np.int16)).to(DEV)


def lanzar(x, w, lb=3, veces=1):
    """Lanza sk43bf_router ``veces`` veces sobre los mismos buffers de trabajo."""
    m = x.shape[0]
    xt, wt = _t(x), _t(w)
    lg = torch.zeros(emu.FILAS_MAX * emu.ANCHO_LG, dtype=torch.int32, device=DEV)
    cuenta = torch.zeros(emu.FILAS_MAX + 1, dtype=torch.int32, device=DEV)
    salidas = []
    for _ in range(veces):
        ids = torch.full((m, emu.SLOTS), CENTINELA, dtype=torch.int32, device=DEV)
        pesos = torch.full((m, emu.SLOTS), -7.0, dtype=torch.float32, device=DEV)
        orden = torch.full((emu.CAP_ORDEN,), CENTINELA, dtype=torch.int32, device=DEV)
        eid = torch.full((emu.CAP_EID,), CENTINELA, dtype=torch.int32, device=DEV)
        npp = torch.full((1,), CENTINELA, dtype=torch.int32, device=DEV)
        args = [xt, emu.ANCHO, wt, lg, cuenta, ids, pesos, orden, eid, npp, lb, m]
        _kernel().lanzar((33, (m + 3) // 4), args, sync=True)
        n = int(npp.item())
        salidas.append(
            dict(
                lg=lg.cpu().numpy().view(np.uint32).reshape(emu.FILAS_MAX, -1),
                cuenta=cuenta.cpu().numpy(),
                topk_ids=ids.cpu().numpy(),
                topk_w=pesos.cpu().numpy(),
                sorted_ids=orden.cpu().numpy()[:n],
                cola_orden=orden.cpu().numpy()[n:],
                expert_ids=eid.cpu().numpy()[: n >> lb],
                cola_eid=eid.cpu().numpy()[n >> lb :],
                npp=n,
            )
        )
    return salidas


def comparar(sal, ref):
    m = ref.topk_ids.shape[0]
    distintos = sal["lg"][:m, : emu.EXPERTOS + 1] != ref.logits
    assert not distintos.any(), f"logits: {int(distintos.sum())} distintos"
    assert np.array_equal(sal["topk_ids"], ref.topk_ids), "topk_ids"
    pw = sal["topk_w"].view(np.uint32) != ref.topk_w.view(np.uint32)
    assert not pw.any(), (
        f"topk_w: {int(pw.sum())} distintos, max |dif| "
        f"{np.abs(sal['topk_w'] - ref.topk_w).max():.3e}"
    )
    assert sal["npp"] == ref.npp, ("npp", sal["npp"], ref.npp)
    assert np.array_equal(sal["sorted_ids"], ref.sorted_ids), "sorted_ids"
    assert np.array_equal(sal["expert_ids"], ref.expert_ids), "expert_ids"
    assert (sal["cola_orden"] == CENTINELA).all(), "escribio fuera de [0, npp)"
    assert (sal["cola_eid"] == CENTINELA).all(), "escribio fuera de [0, npp / B)"
    assert not sal["cuenta"].any(), "los contadores no quedaron en cero"


@pytest.mark.parametrize("lb", [3, 4])
@pytest.mark.parametrize("m", [1, 9, 36])
def test_bit_a_bit(m, lb):
    for semilla in (0, 1, 2):
        x, w = _datos(100 * m + semilla, m)
        comparar(lanzar(x, w, lb)[0], emu.sk43bf_router(x, w, lb))


def test_fila_igual_sola_o_en_lote():
    """El logit, los 8 y topk_w de una fila no dependen de cuantas filas lleva la
    llamada ni de su lugar en el grupo de 4: la verificacion especulativa (2 a 9
    filas) tiene que ver lo mismo que el decode (1 fila). El router de cuBLAS no lo
    cumple (ver test_cerca_del_camino_del_fork)."""
    x, w = _datos(77, 16)
    lotes = {m: lanzar(x[:m], w)[0] for m in (2, 3, 5, 9, 16)}
    for f in range(16):
        sola = lanzar(x[f : f + 1], w)[0]
        for m, lote in lotes.items():
            if f >= m:
                continue
            assert np.array_equal(
                sola["lg"][0, : emu.EXPERTOS + 1], lote["lg"][f, : emu.EXPERTOS + 1]
            ), (f, m, "logits")
            assert np.array_equal(sola["topk_ids"][0], lote["topk_ids"][f]), (f, m)
            assert np.array_equal(
                sola["topk_w"][0].view(np.uint32), lote["topk_w"][f].view(np.uint32)
            ), (f, m, "topk_w")


def test_lanzamientos_repetidos():
    x, w = _datos(9, emu.FILAS_MAX)
    ref = emu.sk43bf_router(x, w)
    for sal in lanzar(x, w, veces=50):
        comparar(sal, ref)
    x1, w1 = _datos(10, 1)
    ref1 = emu.sk43bf_router(x1, w1)
    for sal in lanzar(x1, w1, veces=50):
        comparar(sal, ref1)


def test_empates_y_fila_de_ceros():
    x, w = _datos(8, 5)
    x = _bf(np.abs(emu.a_f32(x)))
    x[4] = 0
    w[[200, 5, 17]] = _bf(np.full(emu.ANCHO, 0.25))
    w[[40, 41]] = w[39]
    sal = lanzar(x, w)[0]
    comparar(sal, emu.sk43bf_router(x, w))
    assert (sal["topk_ids"][:4, :3] == [5, 17, 200]).all()
    assert sal["topk_ids"][4].tolist() == [0, 1, 2, 3, 4, 5, 6, 7, 256]
    assert (sal["topk_w"][4, :8] == np.float32(0.125)).all()
    assert sal["topk_w"][4, 8] == np.float32(0.5)


@pytest.mark.parametrize("lb", [3, 4])
def test_indices_de_moe_align_block_size(lb):
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size,
    )

    x, w = _datos(7, emu.FILAS_MAX)
    sal = lanzar(x, w, lb)[0]
    ids = torch.from_numpy(sal["topk_ids"]).to(DEV)
    s, e, n = moe_align_block_size(ids, 1 << lb, emu.EXPERTOS + 1, None)
    n = int(n.item())
    assert sal["npp"] == n
    e = e.cpu().numpy()[: n >> lb]
    assert np.array_equal(sal["expert_ids"], e)
    s = s.cpu().numpy()[:n]
    # Upstream ordena las filas de un experto por quien gana un atomicAdd: se compara
    # el conjunto de filas de cada experto (todos sus bloques juntos).
    for x_e in np.unique(e):
        filas = np.repeat(e == x_e, 1 << lb)
        assert sorted(s[filas].tolist()) == sorted(sal["sorted_ids"][filas].tolist())


def test_cerca_del_camino_del_fork():
    """F.linear bf16 (cuBLAS) + topk_softmax de vLLM, como el MoE del fork.

    Medido: el logit bf16 del kernel queda a <= 0.5 ulp del producto exacto (float64);
    el de cuBLAS no: hasta ~5 ulp, y cambia con el numero de filas (otro algoritmo
    para M = 1 que para M = 36). Entonces el top-8 del fork no es una referencia
    exacta: se acepta otro 8.o solo donde los logits exactos estan a menos de lo que
    erra cuBLAS en esa fila.
    """
    from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
        fused_topk,
    )

    m = emu.FILAS_MAX
    total, casi_empates, peor, peor_ulp_fork = 0, 0, 0.0, 0.0
    for semilla in range(20):
        x, w = _datos(500 + semilla, m)
        sal = lanzar(x, w)[0]
        xt = _t(x).view(torch.bfloat16)
        wt = _t(w).view(torch.bfloat16)
        lg = torch.nn.functional.linear(xt, wt)
        pf, idf, _ = fused_topk(xt, lg[:, :256].contiguous(), 8, True)
        idf, pf = idf.cpu().numpy(), pf.cpu().numpy()
        lgf = lg.float().cpu().numpy()
        exacto = emu.a_f32(x).astype(np.float64) @ emu.a_f32(w).astype(np.float64).T
        ulp = 2.0 ** (np.floor(np.log2(np.maximum(np.abs(exacto), 1e-30))) - 7)
        nuestro_lg = sal["lg"][:m, :257].view(np.float32)
        # fp32 en orden fijo y un redondeo a bf16: 0.5 ulp mas el error de la suma fp32.
        assert (np.abs(nuestro_lg - exacto) <= 0.5 * ulp + 1e-5).all()
        err_fork = np.abs(lgf - exacto)
        grandes = np.abs(exacto) > 0.25
        peor_ulp_fork = max(peor_ulp_fork, float((err_fork / ulp)[grandes].max()))
        for r in range(m):
            total += 1
            nuestro = dict(zip(sal["topk_ids"][r, :8], sal["topk_w"][r, :8]))
            if set(idf[r]) == set(nuestro):
                # El orden puede cambiar donde dos logits casi empatan: Marlin no
                # depende del orden de los slots; se comparan los pesos por experto.
                dif = [abs(p - nuestro[i]) for i, p in zip(idf[r], pf[r])]
                peor = max(peor, float(max(dif)))
                continue
            l8 = np.sort(exacto[r, :256])[::-1][7]
            margen = err_fork[r].max() + 0.5 * ulp[r].max()
            cambio = set(idf[r].tolist()) ^ set(sal["topk_ids"][r, :8].tolist())
            for i in cambio:
                assert abs(exacto[r, i] - l8) <= margen, (r, i, exacto[r, i], l8)
            casi_empates += 1
        comp = 1 / (1 + np.exp(-exacto[:, 256]))
        assert np.abs(comp - sal["topk_w"][:, 8]).max() < 1e-2
    print(
        f"\nsk43bf contra el fork: {total} filas, {casi_empates} con otro 8.o por "
        f"casi-empate; error del logit de cuBLAS hasta {peor_ulp_fork:.1f} ulp de "
        f"bf16; max |dif| de pesos con los mismos 8: {peor:.2e}"
    )
    assert casi_empates <= total // 20
    assert peor < 2e-2


def _us(f, reps=20):
    """Tiempo de placa por llamada (us), reps llamadas en un grafo CUDA."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            f()
    torch.cuda.current_stream().wait_stream(s)
    grafo = torch.cuda.CUDAGraph()
    with torch.cuda.graph(grafo):
        for _ in range(reps):
            f()
    grafo.replay()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(5):
        grafo.replay()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) * 1e3 / (5 * reps)


def test_tiempo_por_fase():
    """Cuanto cuesta cada fase: el kernel compilado con -DFASES=1, 2 y 3 (completo)."""
    from vllm.idiotsavant.kernels.ptx_lab import Kernel

    ks = {
        f: Kernel("sk43bf_router.cu", "sk43bf_router", [f"-DFASES={f}"], warps=8)
        for f in (1, 2, 3)
    }
    lg = torch.zeros(emu.FILAS_MAX * emu.ANCHO_LG, dtype=torch.int32, device=DEV)
    cuenta = torch.zeros(emu.FILAS_MAX + 1, dtype=torch.int32, device=DEV)
    print()
    for m in (1, 9, 36):
        x, w = _datos(m, m)
        xt, wt = _t(x), _t(w)
        ids = torch.empty((m, 9), dtype=torch.int32, device=DEV)
        pesos = torch.empty((m, 9), dtype=torch.float32, device=DEV)
        orden = torch.empty(emu.CAP_ORDEN, dtype=torch.int32, device=DEV)
        eid = torch.empty(emu.CAP_EID, dtype=torch.int32, device=DEV)
        npp = torch.empty(1, dtype=torch.int32, device=DEV)
        args = [xt, emu.ANCHO, wt, lg, cuenta, ids, pesos, orden, eid, npp, 3, m]
        g = (m + 3) // 4
        t = {
            f: _us(lambda k=k, g=g, a=args: k.lanzar((33, g), a)) for f, k in ks.items()
        }
        print(
            f"M {m:2d}: fase 1 {t[1]:5.1f} us, hasta 2 {t[2]:5.1f}, "
            f"completo {t[3]:5.1f}"
        )
    assert not cuenta.any()


def test_sin_derrame():
    r = _kernel().recursos()
    print(f"\nsk43bf_router: {r}")
    assert r["derrame_st"] == 0 and r["derrame_ld"] == 0 and r["stack"] == 0, r
