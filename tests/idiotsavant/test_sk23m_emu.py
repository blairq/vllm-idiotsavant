# SPDX-License-Identifier: Apache-2.0
"""La emulacion de sk23m hace silu*mul + Hadamard 512 + int8 por fila, y la cadena
del MoE (sk43 -> expertos -> sk23m -> down) reproduce el bloque MoE de Qwen4.

Que garantiza
-------------
* La Hadamard entera es la de Sylvester, H[i][j] = (-1)^popcount(i & j): la misma
  recursion de ``rot_down.hadamard()`` (y, donde el fork se puede importar, esa
  funcion misma).
* Contra la referencia en float64 (silu(g) * u, producto explicito por H / sqrt(512),
  int8 por fila como ``per_token_quant_int8``) el int8 difiere a lo sumo en UN paso,
  en menos de FRACCION de los elementos, y la escala en menos de TOL_ESC_REF
  relativo. Por que puede diferir: la emulacion (como el kernel) hace la SiLU en
  fp32 y redondea silu*mul a un entero de 21 bits relativo al maximo de la fila
  antes de rotar; eso mueve h * 127 / hm en ~1e-3 de paso o menos, y cambia el
  redondeo solo donde cae a esa distancia de un medio. Medido en 5 distribuciones
  de 324 filas: peor fraccion 1.7e-4, peor escala 1.1e-5.
* Descuantizado, q * esc queda a menos de medio paso + HOLGURA de la referencia
  (medido: 0.5007 pasos; la cota del peor caso es 0.5 + 256 * 127 / 2^20).
* El redondeo a int8 es entero y al mas cercano con el medio alejado del cero
  (exacto cuando el maximo de la fila es potencia de 2; a un paso si no).
* Fila de ceros -> q = 0 y escala 0; la escala global solo multiplica la escala;
  cada fila se cuantiza sola.
* La cadena completa con las dimensiones reales y pesos al azar: sk43_emu rutea, los
  expertos (gate_up) se calculan en punto flotante y se redondean a fp16, sk23m_emu
  rota y cuantiza, y ``down`` se aplica sobre el int8 descuantizado con W H
  horneada. Contra ``Qwen4MoeTextSparseMoeBlock`` (transformers, fp32) el error
  relativo por fila queda debajo de TOL_CADENA. Medido con 12 filas (108 filas de
  experto), maximo y media por fila:
      con sk23m_emu                     8.25e-3   7.13e-3
      con la referencia float64 + int8  8.25e-3   7.13e-3   (el error es del int8)
      sin cuantizar (gate_up en fp16)   3.5e-4    3.2e-4    (el fp16 de gate_up)
      sin cuantizar ni fp16             5.4e-7    4.3e-7    (ruteo, pesos y W H)

Que NO garantiza: que el kernel CUDA haga lo que hace la emulacion. Eso es
tests/idiotsavant/test_sk23m.py, que necesita GPU.

    pytest -q --noconftest -p no:cacheprovider tests/idiotsavant/test_sk23m_emu.py

La prueba de la cadena arma el bloque MoE real (3.2 GB en fp32) y tarda ~30 s.
"""

import importlib.util
import pathlib

import numpy as np
import pytest

_DIR = pathlib.Path(__file__).resolve().parents[2] / "tools/idiotsavant/qwen4_looped"


def _cargar(nombre: str):
    spec = importlib.util.spec_from_file_location(nombre, _DIR / f"{nombre}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


emu = _cargar("sk23m_emu")
sk43 = _cargar("sk43_emu")

N = 512
FILAS = 324
FRACCION = 2e-3
TOL_ESC_REF = 5e-5
HOLGURA = 0.04
TOL_CADENA = 1.5e-2
TOL_SIN_CUANT = 1e-3
TOL_EXACTO = 1e-5
CASOS = ("normal", "cresta", "chico", "grande", "ralo")


def _hadamard_popcount() -> np.ndarray:
    i = np.arange(N)
    return np.where(np.bitwise_count(i[:, None] & i[None, :]) & 1, -1, 1)


def _hadamard_recursiva() -> np.ndarray:
    """La recursion de rot_down.hadamard(), normalizada."""
    h = np.ones((1, 1))
    while h.shape[0] < N:
        h = np.block([[h, h], [h, -h]])
    return h / N**0.5


def _filas(caso: str, semilla: int = 0, filas: int = FILAS) -> np.ndarray:
    """Salidas de gate_up sinteticas: fp16 [filas][1024] (gate | up)."""
    rng = np.random.default_rng(semilla)
    x = rng.standard_normal((filas, 2 * N)) * 1.5
    if caso == "cresta":
        x[rng.random(x.shape) < 0.01] *= 30
    elif caso == "chico":
        x *= 1e-3
    elif caso == "grande":
        x *= 40
    elif caso == "ralo":
        x[rng.random(x.shape) < 0.9] = 0
    return x.astype(np.float16)


def _rotado_ref(x: np.ndarray) -> np.ndarray:
    """silu(g) * u y el producto explicito por la Hadamard normalizada, en float64."""
    g = x[:, :N].astype(np.float64)
    u = x[:, N:].astype(np.float64)
    with np.errstate(over="ignore"):
        y = g / (1 + np.exp(-g)) * u
    return y @ (_hadamard_popcount() / N**0.5)


def _int8_ref(z: np.ndarray):
    """per_token_quant_int8: maximo con piso 1e-10 y redondeo con medio hacia afuera."""
    absmax = np.maximum(np.abs(z).max(axis=1, keepdims=True), 1e-10)
    q = np.sign(z) * np.floor(np.abs(z) * (127 / absmax) + 0.5)
    return q.astype(np.int8), (absmax / 127)[:, 0]


def test_hadamard_de_sylvester():
    h = emu.fwht512(np.eye(N, dtype=np.int64))
    assert np.array_equal(h, _hadamard_popcount())
    assert np.array_equal(h, np.rint(_hadamard_recursiva() * N**0.5).astype(np.int64))
    assert np.array_equal(h, h.T) and np.array_equal(h @ h, N * np.eye(N))


def test_hadamard_es_la_de_rot_down():
    rot_down = pytest.importorskip("vllm.idiotsavant.rot_down")
    h = rot_down.hadamard().double().cpu().numpy() * N**0.5
    assert np.array_equal(emu.fwht512(np.eye(N, dtype=np.int64)), np.rint(h))


@pytest.mark.parametrize("caso", CASOS)
def test_igual_a_la_referencia_a_un_paso(caso):
    x = _filas(caso)
    q, esc = emu.sk23m(x, 1.0)
    z = _rotado_ref(x)
    q_ref, esc_ref = _int8_ref(z)
    nula = ~z.any(axis=1)
    assert not q[nula].any() and not esc[nula].any()
    q, esc, z, q_ref, esc_ref = (a[~nula] for a in (q, esc, z, q_ref, esc_ref))
    dif = q.astype(np.int64) - q_ref
    fraccion = float((dif != 0).mean())
    err_esc = float(np.abs(esc / esc_ref - 1).max())
    deq = q * esc[:, None].astype(np.float64)
    pasos = float((np.abs(deq - z) / esc_ref[:, None]).max())
    medido = dict(caso=caso, fraccion=fraccion, esc=err_esc, pasos=pasos)
    print("\nsk23m_emu contra float64:", medido, "filas nulas:", int(nula.sum()))
    assert q.dtype == np.int8 and esc.dtype == np.float32
    assert np.abs(dif).max() <= 1, medido
    assert fraccion < FRACCION, medido
    assert err_esc < TOL_ESC_REF, medido
    assert pasos <= 0.5 + HOLGURA, medido
    assert np.abs(q).max(axis=1).min() == 127


def test_entero_de_21_bits_y_sin_desborde():
    for caso in CASOS:
        v, _ = emu.a_entero(emu.silu_mul(_filas(caso)))
        tope = np.abs(v).max(axis=1)
        tope = tope[tope > 0]
        assert (tope >= 1 << 20).all() and (tope <= 1 << 21).all()
        assert np.abs(emu.fwht512(v)).max() <= 1 << 30


def test_redondeo_medio_lejos_del_cero():
    rng = np.random.default_rng(1)
    for k in (1, 7, 20, 30):
        hm = 1 << k
        h = rng.integers(-hm, hm + 1, size=(8, N))
        h[:, 0], h[:, 1], h[:, 2] = hm, hm >> 1, -(hm >> 1)
        q, hmf = emu.cuantizar(h)
        a = np.abs(h)
        exacto = np.sign(h) * np.minimum((2 * a * 127 + hm) // (2 * hm), 127)
        assert np.array_equal(q, exacto)
        assert q[0, :3].tolist() == [127, 64, -64]
        assert (hmf == hm).all()


def test_redondeo_a_un_paso_con_cualquier_maximo():
    rng = np.random.default_rng(2)
    hm = rng.integers(1, 1 << 30, size=64)
    h = rng.integers(-(1 << 30), 1 << 30, size=(64, N)) % (2 * hm[:, None] + 1)
    h -= hm[:, None]
    h[:, 0] = hm
    q, _ = emu.cuantizar(h)
    a = np.abs(h).astype(object)
    hmo = hm.astype(object)[:, None]
    exacto = np.sign(h) * np.minimum((2 * a * 127 + hmo) // (2 * hmo), 127)
    dif = q.astype(np.int64) - exacto.astype(np.int64)
    assert np.abs(dif).max() <= 1
    assert (dif != 0).mean() < 1e-4
    assert (q[:, 0] == 127).all()


def test_fila_de_ceros_y_fila_minima():
    x = _filas("normal", filas=3)
    x[0] = 0
    x[1] = 0
    x[1, 5], x[1, N + 5] = 1.0, np.float16(2.0**-20)
    q, esc = emu.sk23m(x, 1.0)
    assert not q[0].any() and esc[0] == 0
    z = _rotado_ref(x[1:2])
    assert (np.abs(q[1]) == 127).all()
    assert np.abs(q[1] * np.float64(esc[1]) / z[0] - 1).max() < 1e-5


def test_escala_global_y_filas_independientes():
    x = _filas("cresta", semilla=3, filas=40)
    q1, e1 = emu.sk23m(x, 1.0)
    q2, e2 = emu.sk23m(x, 0.37)
    assert np.array_equal(q1, q2)
    assert np.abs(e2 / (e1 * np.float32(0.37)) - 1).max() < 1e-6
    for f in (0, 17, 39):
        qf, ef = emu.sk23m(x[f : f + 1], 1.0)
        assert np.array_equal(qf[0], q1[f]) and ef[0] == e1[f]


def test_fuera_de_contrato():
    x = _filas("normal", filas=2)
    for malo in (np.inf, np.nan):
        y = x.copy()
        y[1, 3] = malo
        with pytest.raises(ValueError):
            emu.sk23m(y, 1.0)
    with pytest.raises(ValueError):
        emu.sk23m(x[:, :100], 1.0)


def test_cadena_del_moe_contra_el_oraculo():
    torch = pytest.importorskip("torch")
    q4_hf = pytest.importorskip("transformers.models.qwen4_moe")
    from transformers.models.qwen4_moe import modeling_qwen4_moe as q4

    m = 12
    cfg = q4_hf.Qwen4MoeTextConfig(
        hidden_size=sk43.ANCHO,
        num_experts=sk43.EXPERTOS,
        num_experts_per_tok=sk43.TOPK,
        moe_intermediate_size=N,
        shared_expert_intermediate_size=N,
    )
    bloque = q4.Qwen4MoeTextSparseMoeBlock(cfg).eval()
    gen = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for nombre, p in bloque.named_parameters():
            p.normal_(0, 0.04 if nombre.startswith("gate") else 0.03, generator=gen)
        for p in (bloque.gate.weight, bloque.shared_expert_gate.weight):
            p.copy_(p.half().float())
        x = torch.randn(m, sk43.ANCHO, generator=gen).half()
        oraculo = bloque(x.float()[None])[0].double()
        _, _, ids_o = bloque.gate(x.float())

    w = torch.cat([bloque.gate.weight, bloque.shared_expert_gate.weight])
    ruteo = sk43.sk43_router(x.numpy(), w.detach().half().numpy())
    assert np.array_equal(np.sort(ruteo.topk_ids[:, :8], 1), np.sort(ids_o.numpy(), 1))

    compartido = bloque.shared_expert

    def gate_up(e: int):
        if e == sk43.EXPERTOS:
            return torch.cat([compartido.gate_proj.weight, compartido.up_proj.weight])
        return bloque.experts.gate_up_proj[e]

    def down(e: int):
        if e == sk43.EXPERTOS:
            return compartido.down_proj.weight
        return bloque.experts.down_proj[e]

    h = torch.from_numpy(_hadamard_popcount() / N**0.5)
    gu64 = np.empty((m * sk43.SLOTS, 2 * N))
    with torch.no_grad():
        for t in range(m):
            for k in range(sk43.SLOTS):
                gu = gate_up(int(ruteo.topk_ids[t, k])).double() @ x[t].double()
                gu64[t * sk43.SLOTS + k] = gu.numpy()

        filas = gu64.astype(np.float16)
        q, esc = emu.sk23m(filas, 1.0)
        z = _rotado_ref(filas)
        q_ref, esc_ref = _int8_ref(z)
        entradas = {
            "int8": q * esc[:, None].astype(np.float64),
            "int8_ref": q_ref * esc_ref[:, None],
            "sin_cuantizar": z,
            "exacto": _rotado_ref(gu64),
        }
        salidas = {k: torch.zeros(m, sk43.ANCHO, dtype=torch.float64) for k in entradas}
        for t in range(m):
            for k in range(sk43.SLOTS):
                fila = t * sk43.SLOTS + k
                horneada = down(int(ruteo.topk_ids[t, k])).double() @ h
                peso = float(ruteo.topk_w[t, k])
                for nombre, entrada in entradas.items():
                    parcial = horneada @ torch.from_numpy(entrada[fila])
                    salidas[nombre][t] += peso * parcial

    norma = oraculo.norm(dim=1)
    err = {k: ((v - oraculo).norm(dim=1) / norma) for k, v in salidas.items()}
    medido = {k: (float(v.max()), float(v.mean())) for k, v in err.items()}
    print("\ncadena del MoE contra el oraculo (maximo, media por fila):", medido)
    assert medido["exacto"][0] < TOL_EXACTO, medido
    assert medido["sin_cuantizar"][0] < TOL_SIN_CUANT, medido
    assert medido["int8"][0] < TOL_CADENA, medido
    assert medido["int8"][0] < 1.05 * medido["int8_ref"][0] + 1e-4, medido
