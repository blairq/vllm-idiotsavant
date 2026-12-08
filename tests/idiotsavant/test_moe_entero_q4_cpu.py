# SPDX-License-Identifier: Apache-2.0
"""VLLM_Q4_MOE_ENTERO (SK-94, vllm/idiotsavant/moe_entero_q4.py) sin placa.

Que garantiza
-------------
* La emulacion (tools/idiotsavant/qwen4_looped/sk94_emu.py) lee el formato de Marlin
  W4A8 como lo arma vLLM (``marlin_weights`` / ``marlin_permute_scales`` con
  ``is_a_8bit``) en las dos formas del Qwen4 por placa: gate_up K=2048 N=512 y down
  K=256 N=2048.
* La emulacion entera contra una cuenta directa: con pesos y escalas en el formato
  real, el ruteo de SK-43bf (su emulacion) y 3 filas, cada salida es la de la suma en
  enteros hecha con los pesos SIN empacar y el experto de cada (fila, slot), sin pasar
  por ``orden`` ni por el desempacado (int64 de numpy, y enteros de Python en una
  muestra), con el redondeo hecho aparte (fp32, ftz, bf16; en down el peso del slot).
* La propiedad buscada, en la emulacion: una fila da los mismos bits sola, en un lote
  de 8 y con las filas en otro orden.
* El int32 de Marlin: ``envuelto32`` y la cota por columna. down (2 grupos, escalas
  <= 4096) no puede envolver; gate_up (16 grupos) si, con escalas y entradas
  legales: el caso esta construido. ``cota_int32`` de torch da lo que la de numpy.
* El contrato de punto flotante del kernel (PTX-FP y SASS-FP, sin division ni f64);
  pide nvcc, no la placa.
* El cableado: ``al_cargar`` sin A8, sin capas o con una capa que no sirve es ERROR
  con su nombre; con todo bien carga los dos kernels y activa; ``moe_nucleo`` con 1 a
  16 filas va por SK-94 (gate_up y down con los pesos del top-k) y con 17 por Marlin;
  sin activar, Marlin. La fila ``llave moe entero`` lee las lineas del registro.

    lanzar_q4.py pruebas test_moe_entero_q4_cpu.py --cpu --fondo
"""

import os

os.environ.setdefault("VLLM_TARGET_DEVICE", "cpu")

import pathlib  # noqa: E402
import sys  # noqa: E402
import types  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

RAIZ = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "tools/idiotsavant/qwen4_looped"))

import llave_moe_entero_q4 as fila_llave  # noqa: E402
import sk43bf_emu  # noqa: E402
import sk94_emu as emu  # noqa: E402

from vllm.idiotsavant import a8_q4, moe_entero_q4, moe_q4  # noqa: E402
from vllm.model_executor.layers.quantization.utils.marlin_utils import (  # noqa: E402
    marlin_permute_scales,
)
from vllm.model_executor.layers.quantization.utils.marlin_utils_test import (  # noqa: E402
    get_weight_perm,
    marlin_weights,
)
from vllm.scalar_type import scalar_types  # noqa: E402

FORMAS = {"gu": (2048, 512, 9), "down": (256, 2048, 1)}
E, F32 = 257, np.float32


def _experto(k, n, r, smax=4096):
    """(wq Marlin [k/16, 2n], ws int16 permutadas [k/128, n], w4 [k, n], s16)."""
    w4 = r.integers(0, 16, (k, n))
    s16 = r.integers(1, smax + 1, (k // 128, n))
    wq = marlin_weights(torch.from_numpy(w4), k, n, 4, get_weight_perm(4, True), True)
    ws = marlin_permute_scales(
        torch.from_numpy(s16).to(torch.int16), k, n, 128, is_a_8bit=True
    )
    return wq.numpy(), ws.numpy(), w4, s16


@pytest.mark.parametrize("entrada", list(FORMAS))
def test_formato_de_marlin(entrada):
    k, n, _ = FORMAS[entrada]
    wq, ws, w4, s16 = _experto(k, n, np.random.default_rng(1))
    assert wq.shape == (k // 16, 2 * n) and ws.shape == (k // 128, n)
    np.testing.assert_array_equal(emu.desempacar(wq, k, n), w4)
    np.testing.assert_array_equal(emu.escalas(ws, k, n), s16)


# ------------------------------------------------- emulacion contra cuenta directa

POZO = (3, 17, 40, 41, 99, 128, 200, 201, 254, 255, 0, 77)


class _Capa:
    """Pesos de los expertos de POZO y del compartido (256) en el formato real."""

    def __init__(self, entrada, semilla):
        self.k, self.n, self.topk = FORMAS[entrada]
        r = np.random.default_rng(semilla)
        self.wq = np.zeros((E, self.k // 16, 2 * self.n), np.int32)
        self.ws = np.zeros((E, self.k // 128, self.n), np.int16)
        self.w4, self.s16 = {}, {}
        for e in (*POZO, 256):
            partes = _experto(self.k, self.n, r)
            self.wq[e], self.ws[e], self.w4[e], self.s16[e] = partes
        self.cache: dict = {}


@pytest.fixture(scope="module", params=list(FORMAS))
def capa(request):
    return request.param, _Capa(request.param, 7)


def _ruteo(r, filas):
    """ids [filas, 9]: 8 expertos distintos del pozo por fila y el compartido."""
    ids = np.stack([r.permutation(POZO)[:8] for _ in range(filas)])
    return np.concatenate([ids, np.full((filas, 1), 256)], axis=1)


def _entradas(r, m, k):
    q = r.integers(-127, 128, (m, k)).astype(np.int8)
    q[:, r.integers(0, k, 4)] = -128
    esc = np.exp(r.uniform(-9, -3, m)).astype(F32)
    return q, esc


def _rn_bf16(x) -> int:
    u = int(np.asarray(x, F32).view(np.uint32))
    hi, lo = u >> 16, u & 0xFFFF
    if lo > 0x8000 or (lo == 0x8000 and hi & 1):
        hi += 1
    return hi & 0xFFFF


def _f32_de_bf16(b: int) -> np.float32:
    return np.array([b << 16], np.uint32).view(F32)[0]


def _redondeo(acc: int, esc, peso=None) -> int:
    """El redondeo de la salida hecho aparte de la emulacion, elemento a elemento."""
    a = F32(int(acc))  # entero -> float64 exacto (< 2^53) -> fp32 al mas cercano
    r = F32(np.float64(a) * np.float64(esc))
    if abs(r) < 2.0**-126:
        r = F32(np.copysign(0.0, r))
    b = _rn_bf16(r)
    if peso is None:
        return b
    pb = _f32_de_bf16(_rn_bf16(F32(peso)))
    return _rn_bf16(F32(np.float64(_f32_de_bf16(b)) * np.float64(pb)))


def _directa(c, ids, q, esc, pesos):
    """acc int64 [m * topk, n] y sus bits bf16, con los pesos sin empacar y el experto
    de cada posicion p = fila_de_token * 9 + slot (en down la fila de q es p)."""
    m = q.shape[0]
    acc = np.zeros((m * c.topk, c.n), np.int64)
    for p in range(m * c.topk):
        f = p // c.topk
        e = int(ids.reshape(-1)[p])
        w = c.w4[e].astype(np.int64) - 8
        for gr in range(c.k // 128):
            sl = slice(gr * 128, (gr + 1) * 128)
            acc[p] += c.s16[e][gr] * (q[f, sl].astype(np.int64) @ w[sl])
    bits = np.empty(acc.shape, np.uint16)
    for p in range(acc.shape[0]):
        f = p // c.topk
        for j in range(c.n):
            bits[p, j] = _redondeo(acc[p, j], esc[f],
                                   None if pesos is None else pesos[p])
    return acc, bits


def test_emulacion_contra_la_cuenta_directa(capa):
    entrada, c = capa
    r = np.random.default_rng(11)
    filas = 3
    ids = _ruteo(r, filas)
    orden, eids, npp = sk43bf_emu.indices(ids, 4)
    m = filas if entrada == "gu" else filas * 9
    q, esc = _entradas(r, m, c.k)
    pesos = None if entrada == "gu" else r.uniform(0.01, 1, m).astype(F32)
    y, escrita = emu.expertos(q, esc, c.wq, c.ws, orden, eids, npp, c.topk, pesos,
                              cache=c.cache)
    assert escrita.all() and y.shape == (filas * 9, c.n)
    acc, bits = _directa(c, ids, q, esc, pesos)
    np.testing.assert_array_equal(y, bits)
    assert np.abs(acc).max() > 2**20  # la muestra no es trivial
    # una muestra en enteros de Python, sin numpy en la suma
    for p, j in ((0, 0), (8, c.n - 1), (13, 33), (26, 7)):
        f, e = p // c.topk, int(ids.reshape(-1)[p])
        suma = 0
        for gr in range(c.k // 128):
            parcial = sum(int(q[f, kk]) * (int(c.w4[e][kk, j]) - 8)
                          for kk in range(gr * 128, (gr + 1) * 128))
            assert abs(parcial) <= emu.COTA_GRUPO
            suma += int(c.s16[e][gr, j]) * parcial
        assert suma == int(acc[p, j])
        assert int(y[p, j]) == _redondeo(suma, esc[f],
                                         None if pesos is None else pesos[p])


def test_la_fila_no_depende_del_lote_ni_del_orden(capa):
    """Lo que SK-94 tiene que cumplir en la placa, aca en su emulacion: la fila sola,
    en un lote de 8 y con las filas permutadas da los mismos bits."""
    entrada, c = capa
    r = np.random.default_rng(23)
    filas = 8
    ids = _ruteo(r, filas)
    por = 1 if entrada == "gu" else 9  # filas de la entrada por fila de token
    q, esc = _entradas(r, filas * por, c.k)
    pesos = None if entrada == "gu" else r.uniform(0.01, 1, filas * 9).astype(F32)

    def correr(cuales):
        cuales = list(cuales)
        sel = [f * por + i for f in cuales for i in range(por)]
        o, ei, npp = sk43bf_emu.indices(ids[cuales], 4)
        y, escrita = emu.expertos(
            q[sel], esc[sel], c.wq, c.ws, o, ei, npp, c.topk,
            None if pesos is None else pesos.reshape(filas, 9)[cuales].reshape(-1),
            cache=c.cache)
        assert escrita.all()
        return y.reshape(len(cuales), 9, c.n)

    lote = correr(range(filas))
    perm = [5, 2, 7, 0, 3, 6, 1, 4]
    otro = correr(perm)
    for i, f in enumerate(perm):
        np.testing.assert_array_equal(otro[i], lote[f])
    for f in (0, 3, 7):
        np.testing.assert_array_equal(correr([f])[0], lote[f])


# ------------------------------------------- los pesos como operando A de la mma


@pytest.mark.parametrize("filas", [1, 3, 8, 16])
def test_pesos_como_operando_a(capa, filas):
    """El formato de Marlin sirve tal cual como operando A de mma.m16n8k32 (16 columnas
    de pesos por 8 posiciones del bloque del MoE). ``fragmentos`` hace cada mma hilo
    por hilo con la disposicion de fragmentos de la instruccion: con las filas en A
    (gate_up y down) da los bits de ``expertos``, y con los pesos en A tambien, cada
    salida escrita una sola vez; con 3 filas, ademas, los de la cuenta directa. Hasta
    8 filas la segunda mitad de todo bloque es relleno y son la mitad de las mma; con
    16 se hacen las dos mitades. El kernel con los pesos en A se probo en la placa
    (mismos bits, sin ganancia) y se retiro: queda esto como registro de la cuenta."""
    entrada, c = capa
    r = np.random.default_rng(100 + filas)
    ids = _ruteo(r, filas)
    orden, eids, npp = sk43bf_emu.indices(ids, 4)
    m = filas if entrada == "gu" else filas * 9
    q, esc = _entradas(r, m, c.k)
    pesos = None if entrada == "gu" else r.uniform(0.01, 1, m).astype(F32)
    args = (q, esc, c.wq, c.ws, orden, eids, npp, c.topk, pesos)
    ref, escrita = emu.expertos(*args, cache=c.cache)
    assert escrita.all()
    filas_a, veces, mma_filas = emu.fragmentos(*args, pesos_en_a=False)
    assert (veces == 1).all()
    np.testing.assert_array_equal(filas_a, ref)
    pesos_a, veces, mma_pesos = emu.fragmentos(*args, pesos_en_a=True)
    assert (veces == 1).all()
    np.testing.assert_array_equal(pesos_a, ref)
    if filas == 3:
        np.testing.assert_array_equal(pesos_a, _directa(c, ids, q, esc, pesos)[1])
    bloques = int(((eids[:npp >> 4] >= 0) & (eids[:npp >> 4] < E)).sum())
    por_mosaico = bloques * (c.n // 32) * (c.k // 32)
    assert mma_filas == 4 * por_mosaico
    if filas <= 8:
        assert (orden.reshape(-1, 16)[:, 8:] >= m * c.topk).all()
        assert mma_pesos == 2 * por_mosaico
    else:
        assert 2 * por_mosaico < mma_pesos <= 4 * por_mosaico


# ------------------------------------------------------------- el int32 de Marlin


def test_down_no_puede_envolver_y_gate_up_si():
    """Con escalas <= 4096 (marlin_act_int8_process_scales): down, 2 grupos, queda
    bajo 2^31 en el peor caso; gate_up, 16 grupos, no: caso construido en que el
    int32 de Marlin envuelve y el int64 de SK-94 no."""
    assert 2 * 4096 * emu.COTA_GRUPO < 2**31 <= 16 * 4096 * emu.COTA_GRUPO
    k, n = 2048, 32
    w4 = np.zeros((k, n), np.int64)  # w4 - 8 = -8
    s16 = np.full((k // 128, n), 4096, np.int64)
    q = np.full((1, k), -128, np.int8)
    acc = emu.acumular(q, w4, s16)
    peor = 16 * 4096 * emu.COTA_GRUPO  # 2^33
    assert int(acc[0, 0]) == peor == int(emu.cota_int32(w4, s16)[0])
    vuelta = emu.envuelto32(acc)
    assert int(vuelta[0, 0]) == peor - 2**33
    esc = np.array([1e-6], F32)
    assert not np.array_equal(emu.salida(acc, esc), emu.salida(vuelta, esc))
    chico = emu.acumular(q, w4, s16 // 16)
    np.testing.assert_array_equal(chico, emu.envuelto32(chico))


@pytest.mark.parametrize("k,n,smax", [(256, 64, 4096), (2048, 32, 4096),
                                      (2048, 32, 300)])
def test_cota_de_torch_es_la_de_numpy(k, n, smax):
    r = np.random.default_rng(k + smax)
    partes = [_experto(k, n, r, smax) for _ in range(3)]
    w = torch.from_numpy(np.stack([p[0] for p in partes]))
    s = torch.from_numpy(np.stack([p[1] for p in partes]))
    cotas = np.stack([emu.cota_int32(p[2], p[3]) for p in partes])
    c = moe_entero_q4.cota_int32(w, s.view(torch.bfloat16), trozo=2)
    assert c == {"max": int(cotas.max()), "riesgo": int((cotas >= 2**31).sum()),
                 "columnas": 3 * n, "smax": int(max(p[3].max() for p in partes))}
    assert (c["riesgo"] > 0) == (k == 2048 and smax == 4096)


# ------------------------------------------------------ contrato de punto flotante

NVCC = pathlib.Path("/usr/local/cuda/bin/nvcc")
ENTRADAS = ("sk94_moe_entero_gu", "sk94_moe_entero_down", "sk94_moe_entero_gu8")


@pytest.mark.skipif(not NVCC.exists(), reason="necesita nvcc (no la placa)")
def test_contrato_de_punto_flotante():
    """SK-94 cumple su PTX-FP y SASS-FP, sin division ni f64: la unica aritmetica
    flotante es la de la salida (una conversion y un producto por elemento; en down,
    ademas el producto por el peso)."""
    import subprocess

    orden = [sys.executable, str(RAIZ / "tools/idiotsavant/ptx_sin_fp.py"),
             str(RAIZ / "vllm/idiotsavant/kernels/cuda/sk94_moe_entero.cu"),
             "--estricto"]
    entorno = dict(os.environ, PATH=f"{NVCC.parent}:{os.environ.get('PATH', '')}")
    res = subprocess.run(orden, capture_output=True, text=True, cwd=RAIZ, env=entorno)
    assert res.returncode == 0, res.stdout + res.stderr
    filas = {x.split()[0]: x.split() for x in res.stdout.splitlines()
             if x.split() and x.split()[0] in ENTRADAS}
    assert set(filas) == set(ENTRADAS), res.stdout
    for nombre in ENTRADAS:
        assert "ptx ok, sass ok" in " ".join(filas[nombre]), filas[nombre]
        assert filas[nombre][6:8] == ["0", "0"], filas[nombre]
        assert filas[nombre][3:5] == ["0", "0"], filas[nombre]  # sin setp ni mma FP


# ------------------------------------------------------------------------ cableado


def _marlin(**cambios):
    d = dict(
        w1=torch.zeros((E, 128, 1024), dtype=torch.int32),
        w2=torch.zeros((E, 16, 4096), dtype=torch.int32),
        w1_scale=torch.ones((E, 16, 512), dtype=torch.int16).view(torch.bfloat16),
        w2_scale=torch.ones((E, 2, 2048), dtype=torch.int16),
        quant_type=scalar_types.uint4b8,
        # Como en el modelo real: MarlinExperts toma get_marlin_input_dtype() sin
        # prefijo (None con A8); la entrada int8 esta en el metodo (ver _modelo).
        input_dtype=None,
        workspace=None,
        is_k_full=True,
    )
    for nombre in ("bias1", "bias2", "w1_zeros", "w2_zeros", "g_idx1", "g_idx2",
                   "global_scale1", "global_scale2", "sort_indices1", "sort_indices2"):
        d[nombre] = None
    d.update(cambios)
    return d


def _modelo(*marlins, entradas=None):
    """Capas MoE A8 con su dict ``marlin`` y, en ``experts.routed_experts
    .quant_method.input_dtype``, la entrada del reempaquetado (int8 salvo que
    ``entradas`` diga otra cosa, una por capa)."""
    md = nn.Module()
    md.layers = nn.ModuleList()
    for i, m in enumerate(marlins):
        capa = nn.Module()
        capa.mlp = nn.Module()
        capa.mlp.q4_a8 = True
        capa.mlp._q4_capa = f"layers.{i}.mlp"
        capa.mlp._q4 = types.SimpleNamespace(marlin=m)
        qm = types.SimpleNamespace(
            input_dtype=torch.int8 if entradas is None else entradas[i])
        capa.mlp.experts = types.SimpleNamespace(
            routed_experts=types.SimpleNamespace(quant_method=qm))
        md.layers.append(capa)
    otra = nn.Module()  # un MoE que no es A8 (el del MTP): no se mira
    otra.q4_a8 = False
    otra._q4_capa = "mtp.mlp"
    md.mtp = otra
    return md


@pytest.fixture
def cableado(monkeypatch):
    cargados: list = []
    monkeypatch.setattr(moe_entero_q4, "_ACTIVO", [])
    monkeypatch.setattr(moe_entero_q4, "_kernel", lambda e: cargados.append(e))
    monkeypatch.setattr(moe_entero_q4.envs, "VLLM_Q4_A8", True, raising=False)
    monkeypatch.setattr(moe_entero_q4.envs, "VLLM_Q4_ROUTER_SK", True, raising=False)
    return cargados


def test_al_cargar_valida_carga_los_kernels_y_activa(cableado):
    r = moe_entero_q4.al_cargar(_modelo(_marlin(), _marlin()))
    assert cableado == ["gu", "down", "gu8"] and moe_entero_q4.activo()
    # pesos en cero (|w4 - 8| = 8) y escalas en 1: 128 * grupos * 128 * 8
    assert r["capas"] == 2
    assert r["gu"] == {"max": 128 * 16 * 1024, "riesgo": 0,
                       "columnas": 2 * E * 512, "smax": 1}
    assert r["down"] == {"max": 128 * 2 * 1024, "riesgo": 0,
                         "columnas": 2 * E * 2048, "smax": 1}


@pytest.mark.parametrize("cambios,motivo", [
    (dict(w1=torch.zeros((E, 128, 512), dtype=torch.int32)), "w1 .*se espera int32"),
    (dict(w2_scale=torch.ones((E, 2, 2048))), "w2_scale .*se espera 16 bits"),
    (dict(bias2=torch.zeros(3)), "tiene bias2"),
    (dict(g_idx1=torch.zeros(3)), "tiene g_idx1"),
    (dict(quant_type=scalar_types.uint4), "pesos .*no uint4b8"),
])
def test_capa_que_no_sirve_es_error_con_su_nombre(cableado, cambios, motivo):
    """Con la llave no hay repliegue: la carga falla, dice cual y por que, y no
    activa ni carga los kernels."""
    with pytest.raises(ValueError, match=f"layers.1.mlp: {motivo}"):
        moe_entero_q4.al_cargar(_modelo(_marlin(), _marlin(**cambios)))
    assert cableado == [] and not moe_entero_q4.activo()


def test_la_entrada_es_la_del_reempaquetado_no_la_de_marlinexperts(cableado,
                                                                    monkeypatch):
    """La corrida del 08-12 con --moe-entero murio al arrancar: «40 capas MoE que
    SK-94 no puede servir … entrada None, no int8». MarlinExperts toma input_dtype de
    get_marlin_input_dtype() sin prefijo (marlin_moe.py), que con A8 da None
    (a8_q4.tipo_entrada), y moe_q4._Preparado lo copia a marlin['input_dtype']; la
    entrada int8 del reempaquetado la pone a8_q4.preparar_moe en el metodo de
    cuantizacion. al_cargar tiene que mirar esa: con la de MarlinExperts nunca pasa."""
    from vllm.model_executor.layers.quantization.utils.marlin_utils import (
        get_marlin_input_dtype,
    )

    monkeypatch.setattr(a8_q4.envs, "VLLM_Q4_A8", True, raising=False)
    monkeypatch.setattr(a8_q4, "_estado", lambda: object())
    assert get_marlin_input_dtype() is None
    md = _modelo(_marlin(input_dtype=get_marlin_input_dtype()), entradas=(None,))
    with pytest.raises(ValueError, match="layers.0.mlp: entrada None, no int8"):
        moe_entero_q4.al_cargar(md)
    qm = md.layers[0].mlp.experts.routed_experts.quant_method
    qm.is_marlin = True
    a8_q4.preparar_moe(md.layers[0].mlp, "model.layers.0.mlp")
    assert qm.input_dtype == torch.int8
    assert moe_entero_q4.al_cargar(md)["capas"] == 1
    assert cableado == ["gu", "down", "gu8"] and moe_entero_q4.activo()


def test_sin_a8_o_sin_capas_rechaza(cableado, monkeypatch):
    with pytest.raises(ValueError, match="ninguna capa MoE A8"):
        moe_entero_q4.al_cargar(_modelo())
    monkeypatch.setattr(moe_entero_q4.envs, "VLLM_Q4_A8", False, raising=False)
    with pytest.raises(ValueError, match="pide VLLM_Q4_A8=1 y VLLM_Q4_ROUTER_SK=1"):
        moe_entero_q4.al_cargar(_modelo(_marlin()))
    assert cableado == [] and not moe_entero_q4.activo()


@pytest.fixture
def nucleo(monkeypatch, cableado):
    """moe_nucleo con dobles de todo lo que lanza a la placa: anota quien corre."""
    from vllm import _custom_ops as ops

    pasos: list = []

    def q8r(x, signos, g1):
        t = x.shape[0]
        return x, torch.zeros((t, 2048), dtype=torch.int8), torch.ones((t, 1))

    def router(nombre):
        def f(x, wr, lb):
            t = x.shape[0]
            pasos.append((nombre, t))
            return (torch.zeros((t, 9), dtype=torch.int32), torch.ones((t, 9)),
                    torch.zeros(4192, dtype=torch.int32),
                    torch.zeros(272, dtype=torch.int32),
                    torch.zeros(1, dtype=torch.int32))
        return f

    def silu(gu, g2):
        return (torch.zeros((gu.shape[0], 256), dtype=torch.int8),
                torch.ones((gu.shape[0], 1)))

    def sk94(entrada, q, esc, w, ws, orden, eids, npp, y, pesos=None, fino=False):
        pasos.append((f"sk94 {entrada}{'8' if fino else ''}", q.shape[0],
                      tuple(y.shape), None if pesos is None else tuple(pesos.shape)))
        return y

    def marlin(q, c, *a, **k):
        pasos.append(("marlin", q.shape[0], k["top_k"]))
        return c

    monkeypatch.setattr(a8_q4, "q8r_cuda", q8r)
    monkeypatch.setattr(a8_q4, "silu_q8_cuda", silu)
    monkeypatch.setattr(a8_q4, "_avisar", lambda *a: None)
    monkeypatch.setattr(moe_q4, "router_sk", router("router_sk"))
    monkeypatch.setattr(moe_q4, "router_fork", router("router_fork"))
    monkeypatch.setattr(moe_entero_q4, "expertos_cuda", sk94)
    monkeypatch.setattr(ops, "moe_wna16_marlin_gemm", marlin)
    monkeypatch.setattr(ops, "moe_sum", lambda c, y: None)

    def correr(t):
        pasos.clear()
        x = torch.zeros((t, 2048), dtype=torch.bfloat16)
        y = a8_q4.moe_nucleo(x, None, _marlin(), None, None, None)
        assert tuple(y.shape) == (t, 2048)
        return list(pasos)

    return correr


def test_moe_nucleo_va_por_sk94_hasta_16_filas(nucleo):
    marlin = lambda t: [("marlin", t, 9), ("marlin", 9 * t, 1)]  # noqa: E731
    # sin activar: Marlin, como hoy
    assert nucleo(1) == [("router_sk", 1), *marlin(1)]
    moe_entero_q4._ACTIVO.append(True)
    # gate_up con 1 y 2 filas va por la entrada de K partida entre los 8 warps
    for t in (1, 2, 3, 8, 16):
        assert nucleo(t) == [
            ("router_sk", t),
            (f"sk94 gu{'8' if t <= 2 else ''}", t, (9 * t, 512), None),
            ("sk94 down", 9 * t, (9 * t, 2048), (t, 9)),
        ]
    assert nucleo(17) == [("router_fork", 17), *marlin(17)]


# ------------------------------------------------------------- la fila de la llave

LINEAS = (
    "(Worker_TP{r} pid=7) INFO 12-08 [moe_entero_q4.py:190] [Q4 MOE ENTERO] rango {r}: "
    "SK-94 en 30 capas MoE (1 a 16 filas; con mas, Marlin); cota int32 gate_up max "
    "1811939328, (experto, columna) >= 2^31: 0 de 3947520, escala max 4096; down max "
    "268435456, >= 2^31: 0 de 15790080, escala max 4096\n"
    "(Worker_TP{r} pid=7) INFO 12-08 [moe_entero_q4.py:240] [Q4 MOE ENTERO] rango {r}: "
    "primer SK-94 gu (1 filas de entrada)\n"
    "(Worker_TP{r} pid=7) INFO 12-08 [moe_entero_q4.py:240] [Q4 MOE ENTERO] rango {r}: "
    "primer SK-94 down (9 filas de entrada)\n"
)


def test_fila_de_la_llave():
    """Las lineas son las que escribe moe_entero_q4 (los mismos formatos)."""
    texto = LINEAS.format(r=0) + LINEAS.format(r=1)
    ok, fila = fila_llave.revisar_texto(texto)
    assert ok and fila.startswith("llave moe entero ok  VLLM_Q4_MOE_ENTERO=1: r0: 30")
    assert "gate_up cota max 1811939328 (0 de 3947520 >= 2^31" in fila
    assert "primero gu 1 / down 9 filas" in fila
    # un solo rango, o sin el primer down: MAL
    assert not fila_llave.revisar_texto(LINEAS.format(r=0))[0]
    sin_down = texto.replace("rango 1: primer SK-94 down", "rango 1: otra cosa")
    ok, fila = fila_llave.revisar_texto(sin_down)
    assert not ok and "llave moe entero MAL" in fila
    assert fila_llave.revisar_texto("")[1].endswith("sin linea de carga")
    # el formato del registro es el del modulo
    import inspect

    fuente = inspect.getsource(moe_entero_q4)
    assert "SK-94 en %d capas MoE (1 a %d filas; con mas," in fuente
    assert "primer SK-94 %s (%d filas de entrada)" in fuente
