# SPDX-License-Identifier: Apache-2.0
"""La emulacion de sk43_router hace el router de Qwen4 y los indices de Marlin MoE.

Que garantiza
-------------
* Los logits son la GEMV en fp32 con fma en el orden del kernel: se rehacen
  elemento por elemento con aritmetica exacta y dan los mismos bits. Contra la
  cuenta en float64 los logits quedan a menos de TOL_LOGIT y los pesos y la
  compuerta a menos de TOL_PESO (medido: 7.7e-7, 1.8e-7 y 1.1e-7).
* Con las dimensiones reales (2048 de ancho, 256 expertos, top-8) y pesos al azar,
  los expertos elegidos son los de ``Qwen4MoeTextTopKRouter`` (transformers, fp32):
  el mismo conjunto en toda fila donde el oraculo separa al octavo del noveno por
  mas de DELTA, y en las demas un top-8 valido a menos de DELTA. Los pesos
  (renormalizados sobre los 8) y la compuerta del experto compartido quedan a menos
  de TOL_ORACULO de los del oraculo. Medido: 5.1e-7 en los pesos, 3.6e-7 en la
  compuerta y 3.1e-6 en los logits, con 181 filas comparables de 181. El oraculo
  suma en fp32 en el orden de su BLAS: la mayor parte de esa diferencia es suya.
* Los empates van al experto de indice menor, tambien +0 contra -0, y la clave
  entera ordena como fp32.
* Los indices son los de ``moe_align_block_size(topk_ids [M][9], 16, 257)``,
  rehecho aca en Python, con las filas de cada experto en orden creciente; lo que
  sobra de los buffers fijos queda de relleno. 16 es el bloque que elige
  ``fused_marlin_moe`` con entrada int8 a estos tamanos.
* Leidos como los lee Marlin (``read_moe_block_data``), cada fila (token, slot)
  aparece una sola vez y bajo su experto, en los dos lanzamientos (top_k 9 y 1).

Que NO garantiza: que el kernel CUDA haga lo que hace la emulacion. Eso es
tests/idiotsavant/test_sk43.py, que necesita GPU.

    pytest -q --noconftest -p no:cacheprovider tests/idiotsavant/test_sk43_emu.py
"""

import importlib.util
import pathlib
from fractions import Fraction

import numpy as np
import pytest

_RUTA = (
    pathlib.Path(__file__).resolve().parents[2]
    / "tools/idiotsavant/qwen4_looped/sk43_emu.py"
)
_spec = importlib.util.spec_from_file_location("sk43_emu", _RUTA)
emu = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(emu)

TOL_LOGIT = 4e-6
TOL_PESO = 1e-6
TOL_LOGIT_ORACULO = 1e-5
TOL_ORACULO = 4e-6
DELTA = 1e-4
SEMILLAS = (0, 1, 2, 3, 4)


def _datos(semilla: int, m: int, escala_w: float = 0.04):
    """x fp16 [m][2048] y w fp16 [257][2048]; logits con desvio ~1.8."""
    rng = np.random.default_rng(semilla)
    x = rng.standard_normal((m, emu.ANCHO)).astype(np.float16)
    w = (rng.standard_normal((emu.EXPERTOS + 1, emu.ANCHO)) * escala_w).astype(
        np.float16
    )
    return x, w


def _fp32_exacto(fr: Fraction) -> np.float32:
    return np.float32(float(fr))


def _logit_exacto(xf, wf) -> np.float32:
    """Un producto punto en el orden del kernel, con cada fma rehecha en exacto."""
    acc = [[None] * 8 for _ in range(32)]
    for lane in range(32):
        for i in range(8):
            for j in range(8):
                k = lane * 64 + 8 * i + j
                p = Fraction(float(xf[k])) * Fraction(float(wf[k]))
                previo = Fraction(float(acc[lane][j])) if i else 0
                acc[lane][j] = _fp32_exacto(previo + p)
    s = []
    for a in acc:
        s.append(((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7])))
    for paso in (16, 8, 4, 2, 1):
        s = [s[i] + s[i ^ paso] for i in range(32)]
    return s[0]


def _alinear_ref(topk_ids: np.ndarray, bloque: int, n_expertos: int):
    """moe_align_block_size, directo: (sorted_ids, expert_ids, num_tokens_post_pad)."""
    plano = topk_ids.reshape(-1)
    numel = plano.size
    max_pad = numel + n_expertos * (bloque - 1)
    if numel < n_expertos:
        max_pad = min(numel * bloque, max_pad)
    sorted_ids = np.full(max_pad, numel, dtype=np.int32)
    expert_ids = np.full(-(-max_pad // bloque), -1, dtype=np.int32)
    pos = 0
    for e in range(n_expertos):
        idx = np.nonzero(plano == e)[0]
        con_relleno = -(-idx.size // bloque) * bloque
        sorted_ids[pos : pos + idx.size] = idx
        expert_ids[pos // bloque : (pos + con_relleno) // bloque] = e
        pos += con_relleno
    return sorted_ids, expert_ids, pos


def _bloque_marlin(m: int, topk: int, n_expertos: int) -> int:
    """El bloque que elige fused_marlin_moe con entrada int8."""
    for bloque in (8, 16, 32, 48, 64):
        if m * topk / n_expertos / bloque < 0.9:
            break
    return max(bloque, 16)


def _ruteo_al_azar(semilla: int, m: int) -> np.ndarray:
    rng = np.random.default_rng(semilla)
    ids = np.stack(
        [rng.permutation(emu.EXPERTOS)[: emu.TOPK] for _ in range(m)]
    ).astype(np.int32)
    return np.concatenate([ids, np.full((m, 1), emu.EXPERTOS, np.int32)], axis=1)


def _ruteos(m: int):
    """Ruteos [m][9]: al azar, todos al mismo experto y lo mas repartido posible."""
    juntos = np.tile(np.arange(100, 100 + emu.TOPK, dtype=np.int32), (m, 1))
    repartido = (np.arange(m * emu.TOPK, dtype=np.int32) * 5 % emu.EXPERTOS).reshape(
        m, emu.TOPK
    )
    compartido = np.full((m, 1), emu.EXPERTOS, np.int32)
    return [
        _ruteo_al_azar(m, m),
        np.concatenate([juntos, compartido], axis=1),
        np.concatenate([repartido, compartido], axis=1),
    ]


def test_logits_bit_a_bit_con_fma_exacta():
    x, w = _datos(10, 3)
    lg = emu.logits(x, w)
    for fila, experto in ((0, 0), (1, 137), (2, 256)):
        esperado = _logit_exacto(x[fila], w[experto])
        assert lg[fila, experto].tobytes() == esperado.tobytes()


def test_productos_exactos_en_fp32():
    x, w = _datos(11, 4)
    p32 = x.astype(np.float32)[:, None, :] * w.astype(np.float32)[None, :, :]
    p64 = x.astype(np.float64)[:, None, :] * w.astype(np.float64)[None, :, :]
    assert np.array_equal(p32.astype(np.float64), p64)
    assert np.abs(p32[p32 != 0]).min() >= 2.0**-48


def test_logits_y_pesos_cerca_de_float64():
    err_logit = err_peso = err_comp = 0.0
    for semilla in SEMILLAS:
        x, w = _datos(semilla, emu.FILAS_MAX)
        sal = emu.sk43_router(x, w)
        ref = x.astype(np.float64) @ w.astype(np.float64).T
        err_logit = max(err_logit, float(np.abs(sal.logits - ref).max()))
        elegidos = np.take_along_axis(ref, sal.topk_ids[:, :8].astype(np.int64), 1)
        p = np.exp(elegidos - elegidos.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        err_peso = max(err_peso, float(np.abs(sal.topk_w[:, :8] - p).max()))
        comp = 1 / (1 + np.exp(-ref[:, 256]))
        err_comp = max(err_comp, float(np.abs(sal.topk_w[:, 8] - comp).max()))
    medido = dict(logit=err_logit, peso=err_peso, comp=err_comp)
    print("\nsk43_emu contra float64:", medido)
    assert err_logit < TOL_LOGIT, medido
    assert err_peso < TOL_PESO and err_comp < TOL_PESO, medido


def test_router_igual_al_oraculo():
    torch = pytest.importorskip("torch")
    q4_hf = pytest.importorskip("transformers.models.qwen4_moe")
    from transformers.models.qwen4_moe import modeling_qwen4_moe as q4

    cfg = q4_hf.Qwen4MoeTextConfig(
        hidden_size=emu.ANCHO, num_experts=emu.EXPERTOS, num_experts_per_tok=emu.TOPK
    )
    assert cfg.norm_topk_prob  # el config real no lo trae: vale el defecto
    router = q4.Qwen4MoeTextTopKRouter(cfg)
    compuerta = torch.nn.Linear(emu.ANCHO, 1, bias=False)

    err_peso = err_comp = err_logit = 0.0
    comparables = total = 0
    for semilla, m in [(s, emu.FILAS_MAX) for s in SEMILLAS] + [(9, 1)]:
        x, w = _datos(semilla, m)
        sal = emu.sk43_router(x, w)
        with torch.no_grad():
            router.weight.copy_(torch.from_numpy(w[:256].astype(np.float32)))
            compuerta.weight.copy_(torch.from_numpy(w[256:].astype(np.float32)))
            xt = torch.from_numpy(x.astype(np.float32))
            lo, pesos_o, ids_o = (t.numpy() for t in router(xt))
            comp_o = torch.sigmoid(compuerta(xt)).numpy()[:, 0]
        err_logit = max(err_logit, float(np.abs(sal.logits[:, :256] - lo).max()))
        err_comp = max(err_comp, float(np.abs(sal.topk_w[:, 8] - comp_o).max()))
        assert np.array_equal(sal.topk_ids[:, 8], np.full(m, 256))
        for f in range(m):
            total += 1
            mios = sal.topk_ids[f, :8]
            orden = np.sort(lo[f])[::-1]
            assert len(set(mios.tolist())) == 8
            assert lo[f, mios].min() >= np.delete(lo[f], mios).max() - DELTA
            assert (np.diff(lo[f, mios]) <= DELTA).all()
            if orden[7] - orden[8] <= DELTA:
                continue
            comparables += 1
            assert set(mios.tolist()) == set(ids_o[f].tolist())
            del_oraculo = dict(zip(ids_o[f].tolist(), pesos_o[f].tolist()))
            for e, peso in zip(mios.tolist(), sal.topk_w[f].tolist()):
                err_peso = max(err_peso, abs(del_oraculo[e] - peso))
    medido = dict(
        peso=err_peso,
        comp=err_comp,
        logit=err_logit,
        comparables=comparables,
        total=total,
    )
    print("\nsk43_emu contra el oraculo:", medido)
    assert comparables >= 0.95 * total, medido
    assert err_peso < TOL_ORACULO and err_comp < TOL_ORACULO, medido
    assert err_logit < TOL_LOGIT_ORACULO, medido


def test_pesos_suman_uno_y_la_compuerta_no_se_renormaliza():
    x, w = _datos(20, emu.FILAS_MAX)
    sal = emu.sk43_router(x, w)
    assert np.abs(sal.topk_w[:, :8].sum(1) - 1).max() < 1e-6
    z = sal.logits[:, 256].astype(np.float64)
    assert np.abs(sal.topk_w[:, 8] - 1 / (1 + np.exp(-z))).max() < TOL_ORACULO
    assert (np.diff(sal.topk_w[:, :8], axis=1) <= 0).all()


def test_fila_de_ceros():
    x, w = _datos(21, 2)
    x[1] = 0
    sal = emu.sk43_router(x, w)
    assert sal.topk_ids[1].tolist() == [0, 1, 2, 3, 4, 5, 6, 7, 256]
    assert sal.topk_w[1].tolist() == [0.125] * 8 + [0.5]


def test_empates_al_indice_menor():
    x, w = _datos(22, 4)
    x = np.abs(x)
    grande = (np.ones(emu.ANCHO) * 0.25).astype(np.float16)
    # tres filas iguales arriba de todo y, mas abajo, un empate que cruza el corte
    w[[200, 5, 17]] = grande
    sal = emu.sk43_router(x, w)
    lg = sal.logits
    assert (lg[:, 200] == lg[:, 5]).all() and (lg[:, 5] == lg[:, 17]).all()
    assert (sal.topk_ids[:, :3] == [5, 17, 200]).all()
    assert (sal.topk_w[:, 0] == sal.topk_w[:, 1]).all()

    for f in range(x.shape[0]):
        octavo, noveno = (int(e) for e in np.argsort(-lg[f, :256], kind="stable")[7:9])
        w2 = w.copy()
        w2[noveno] = w2[octavo]
        elegidos = emu.sk43_router(x[f : f + 1], w2).topk_ids[0, :8].tolist()
        assert min(octavo, noveno) in elegidos
        assert max(octavo, noveno) not in elegidos


def test_cero_positivo_y_negativo_empatan():
    x, w = _datos(23, 1)
    x = np.abs(x)
    w = -np.abs(w)
    w[3] = np.float16(0.0)
    w[1] = np.float16(-0.0)
    w[9] = np.float16(0.0)
    sal = emu.sk43_router(x, w)
    bits = sal.logits.view(np.uint32)[0]
    assert bits[1] == 0x80000000 and bits[3] == 0 and bits[9] == 0
    assert sal.topk_ids[0, :3].tolist() == [1, 3, 9]


def test_claves_ordenan_como_fp32():
    rng = np.random.default_rng(24)
    v = (rng.standard_normal(256) * 10.0 ** rng.integers(-30, 30, 256)).astype(
        np.float32
    )
    v[:6] = [0.0, -0.0, np.inf, -np.inf, 1e-45, -1e-45]
    c = emu.claves(v.view(np.uint32)[None])[0] >> np.uint64(8)
    i, j = np.meshgrid(np.arange(256), np.arange(256), indexing="ij")
    assert np.array_equal(c[i] > c[j], v[i] > v[j])
    assert np.array_equal(c[i] == c[j], v[i] == v[j])


@pytest.mark.parametrize("m", [1, 2, 9, 16, 17, 28, 29, 32, 33, 36])
def test_indices_iguales_a_moe_align_block_size(m):
    assert _bloque_marlin(m, emu.SLOTS, emu.EXPERTOS + 1) == emu.BLOQUE
    for topk_ids in _ruteos(m):
        sorted_ids, expert_ids, npp = emu.indices(topk_ids)
        ref_s, ref_e, ref_npp = _alinear_ref(topk_ids, emu.BLOQUE, emu.EXPERTOS + 1)
        assert sorted_ids.shape == (emu.CAP_ORDEN,)
        assert expert_ids.shape == (emu.CAP_EID,)
        assert ref_s.size <= emu.CAP_ORDEN and ref_e.size <= emu.CAP_EID
        assert npp == ref_npp
        assert np.array_equal(sorted_ids[: ref_s.size], ref_s)
        assert (sorted_ids[ref_s.size :] == m * emu.SLOTS).all()
        assert np.array_equal(expert_ids[: ref_e.size], ref_e)
        assert (expert_ids[ref_e.size :] == -1).all()


def test_indices_del_ruteo_emulado():
    x, w = _datos(30, emu.FILAS_MAX)
    sal = emu.sk43_router(x, w)
    ref_s, ref_e, ref_npp = _alinear_ref(sal.topk_ids, emu.BLOQUE, emu.EXPERTOS + 1)
    assert sal.npp == ref_npp
    assert np.array_equal(sal.sorted_ids[: ref_s.size], ref_s)
    assert np.array_equal(sal.expert_ids[: ref_e.size], ref_e)


def test_capacidad_de_los_buffers():
    peor = 0
    for m in range(1, emu.FILAS_MAX + 1):
        numel = m * emu.SLOTS
        max_pad = numel + (emu.EXPERTOS + 1) * (emu.BLOQUE - 1)
        if numel < emu.EXPERTOS + 1:
            max_pad = min(numel * emu.BLOQUE, max_pad)
        peor = max(peor, max_pad)
    assert peor <= emu.CAP_ORDEN and emu.CAP_ORDEN % emu.BLOQUE == 0
    assert emu.CAP_EID == emu.CAP_ORDEN // emu.BLOQUE
    assert emu.PARES == emu.FILAS_MAX * emu.TOPK


@pytest.mark.parametrize("m", [1, 7, 16, 36])
def test_marlin_lee_cada_fila_una_vez(m):
    numel = m * emu.SLOTS
    for topk_ids in _ruteos(m):
        sorted_ids, expert_ids, npp = emu.indices(topk_ids)
        assert npp % emu.BLOQUE == 0 and npp <= emu.CAP_ORDEN
        vistos = []
        for bloque in range(npp // emu.BLOQUE):
            experto = int(expert_ids[bloque])
            ids = sorted_ids[bloque * emu.BLOQUE : (bloque + 1) * emu.BLOQUE]
            validos = ids < numel
            n = int(validos.sum())
            assert 0 <= experto <= emu.EXPERTOS and n >= 1
            assert validos[:n].all()
            vistos += [(experto, int(i)) for i in ids[:n]]
        planos = sorted(i for _, i in vistos)
        assert planos == list(range(numel))
        plano = topk_ids.reshape(-1)
        for experto, i in vistos:
            # gate_up (top_k = 9) lee la fila i // 9 de x; down (top_k = 1) la fila i
            assert plano[i] == experto and topk_ids[i // emu.SLOTS, i % emu.SLOTS] == (
                experto
            )


def test_fuera_de_rango():
    x, w = _datos(40, emu.FILAS_MAX + 1)
    with pytest.raises(ValueError):
        emu.logits(x, w)
    with pytest.raises(ValueError):
        emu.logits(x[:1, :100], w)
