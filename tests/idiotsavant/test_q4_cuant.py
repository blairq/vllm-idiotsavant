# SPDX-License-Identifier: Apache-2.0
"""La biblioteca de cuantizacion de Qwen4 hace las cuentas del idiotSavant del 27B.

`cuant.py` es lo que van a llamar el simulador W4A8 y el script final. Aca se fija, con
tensores sinteticos, que el GPTQ, el empaquetado y el int8 por token son los del 27B (se
comparan bit a bit con una copia literal de sus funciones), que cada rotacion es exacta,
que encoger la Hessiana de un experto con pocos tokens lo deja cuantizable y que lo
empaquetado es lo que lee el cargador MoE del fork.

    pytest -q --noconftest tests/idiotsavant/test_q4_cuant.py        # CPU, sin pesos
"""

import importlib.util
import pathlib

import numpy as np
import pytest
import torch

_RUTA = (
    pathlib.Path(__file__).resolve().parents[2]
    / "tools/idiotsavant/qwen4_looped/cuant.py"
)
_spec = importlib.util.spec_from_file_location("q4_cuant", _RUTA)
cuant = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cuant)

G = 128
F64 = torch.float64


def _gen(semilla: int) -> torch.Generator:
    return torch.Generator().manual_seed(semilla)


def _correlada(g, n: int) -> torch.Tensor:
    """Mezcla con espectro que decae: entradas con canales muy correlacionados."""
    base = torch.linalg.qr(torch.randn(n, n, generator=g))[0]
    return (base * (1 + torch.arange(n)) ** -0.7) @ base.T * 4


# ---------------------------------------------------- copias literales del 27B
# genesis-vllm-patches/entrenamiento/cuant/gptq.py, error_a8.py y calibrar.py.


def _gptq_27b(W, H, damp=0.01, bloque=128):
    W = W.float().clone()
    out, inn = W.shape
    H = H.float().clone()
    muertos = torch.diag(H) == 0
    H[muertos, muertos] = 1
    W[:, muertos] = 0
    H += damp * torch.mean(torch.diag(H)) * torch.eye(inn, device=H.device)
    Hinv = torch.linalg.cholesky(
        torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True
    )
    Q = torch.zeros(out, inn, dtype=torch.int8, device=W.device)
    S = torch.zeros(out, inn // G, dtype=torch.float16, device=W.device)
    for i1 in range(0, inn, bloque):
        i2 = min(i1 + bloque, inn)
        W1 = W[:, i1:i2].clone()
        E1 = torch.zeros_like(W1)
        Hi1 = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            col = i1 + i
            if col % G == 0:
                g = col // G
                ini = col - i1
                s = torch.cat([W1[:, ini:], W[:, i2 : col + G]], 1)[:, :G]
                S[:, g] = (s.abs().amax(1) / 7.5).clamp_min(1e-10).half()
            sc = S[:, col // G].float()
            w = W1[:, i]
            q = (w / sc).round().clamp(-8, 7)
            Q[:, col] = q.to(torch.int8)
            err = (w - q * sc) / Hi1[i, i]
            W1[:, i:] -= err.unsqueeze(1) * Hi1[i, i:].unsqueeze(0)
            E1[:, i] = err
        W[:, i2:] -= E1 @ Hinv[i1:i2, i2:]
    return Q, S


def _empaquetar_27b(Q, S):
    out, inn = Q.shape
    q = (Q.to(torch.int32) + 8).view(out, inn // 8, 8).cpu()
    sh = torch.arange(0, 32, 4, dtype=torch.int32)
    p = (q << sh).sum(-1, dtype=torch.int64)
    p = torch.where(p >= 2**31, p - 2**32, p).to(torch.int32)
    return p.contiguous(), S.cpu().contiguous(), torch.tensor([out, inn])


def _q8_27b(x, partes=1):
    xs = x.reshape(*x.shape[:-1], partes, -1)
    e = xs.abs().amax(-1, keepdim=True).clamp_min(1e-8) / 127
    return ((xs / e).round().clamp(-127, 127) * e).reshape(x.shape)


def _triu_guardar_27b(H, ruta):
    n = H.shape[0]
    m = torch.ones(n, n, dtype=torch.bool, device=H.device).triu_()
    torch.save({"n": n, "triu": H.masked_select(m).cpu()}, ruta)


# ----------------------------------------------------------------------- pesos


def _lineal(semilla: int, out: int, inn: int, tokens: int):
    g = _gen(semilla)
    W = torch.randn(out, inn, generator=g) * 0.05
    M = _correlada(g, inn)
    X = torch.randn(tokens, inn, generator=g) @ M
    return W, X, M, g


@pytest.mark.parametrize(
    "out,inn,tokens,bloque",
    [
        (64, 256, 1024, 128),
        (48, 384, 300, 128),
        (32, 512, 2048, 64),
        (32, 512, 900, 256),
    ],
)
def test_gptq_es_el_del_27b(out, inn, tokens, bloque):
    """Mismos enteros y mismas escalas que el gptq del 27B, tambien con menos tokens
    que columnas, con una entrada muerta y con otro tamano de bloque."""
    W, X, _, _ = _lineal(out + inn, out, inn, tokens)
    X[:, 5] = 0
    H = X.T @ X
    Q, S = cuant.gptq(W, H, bloque=bloque)
    Q0, S0 = _gptq_27b(W, H, bloque=bloque)
    assert torch.equal(Q, Q0)
    assert torch.equal(S, S0)
    assert not Q[:, 5].any()


def test_gptq_le_gana_a_rtn_con_entradas_correlacionadas():
    """Lo que GPTQ compra: menos error de SALIDA que redondear, sobre los tokens de
    calibracion y sobre otros nuevos, aunque el error de PESOS sea mayor."""
    W, X, M, g = _lineal(1, 64, 512, 4096)
    H = X.T @ X
    Xn = torch.randn(4096, 512, generator=g) @ M
    Wg = cuant.decuant(*cuant.gptq(W, H))
    Wr = cuant.decuant(*cuant.rtn(W))
    for Hm in (H, Xn.T @ Xn):
        assert cuant.error_salida(W, Wg, Hm) < 0.75 * cuant.error_salida(W, Wr, Hm)
    assert cuant.error_pesos(W, Wg) > cuant.error_pesos(W, Wr)


def test_grilla_int4_y_escalas_fp16():
    """Q cabe en 4 bits con signo y la escala es fp16: es lo que se guarda, sin otra
    conversion. La del primer grupo es max|w| / 7,5 (ahi todavia no hay correccion)."""
    W, X, _, _ = _lineal(2, 48, 384, 1000)
    Wo = W.clone()
    for Q, S in (cuant.gptq(W, X.T @ X), cuant.rtn(W)):
        assert Q.dtype == torch.int8 and Q.shape == W.shape
        assert int(Q.min()) >= -8 and int(Q.max()) <= 7
        assert S.dtype == torch.float16 and S.shape == (48, 3)
        assert bool((S > 0).all()) and bool(torch.isfinite(S).all())
        assert torch.equal(S[:, 0], (W[:, :G].abs().amax(1) / 7.5).half())
        Wd = cuant.decuant(Q, S)
        assert Wd.dtype == torch.float32
        assert torch.equal(Wd[:, :G], Q[:, :G] * S[:, :1].float())
        # Con las mismas escalas, lo ya cuantizado vuelve a sus enteros.
        assert torch.equal(cuant.rtn(Wd, S)[0], Q)
    assert torch.equal(W, Wo)
    Q, S = cuant.rtn(W)
    assert torch.equal(S, (W.view(48, 3, G).abs().amax(-1) / 7.5).half())
    assert (W - cuant.decuant(Q, S)).abs().max() <= S.float().max() * 0.5001


def test_gptq_por_lotes_es_gptq_por_matriz():
    """Los expertos de una capa se cuantizan juntos sin cambiar el resultado, con una
    Hessiana por experto o con una sola para todos."""
    g = _gen(3)
    W = torch.randn(5, 32, 256, generator=g) * 0.05
    X = torch.randn(5, 600, 256, generator=g) @ _correlada(g, 256)
    H = X.mT @ X
    for Hl, Hu in ((H, list(H)), (H[0], [H[0]] * 5)):
        Q, S = cuant.gptq(W, Hl)
        uno = [cuant.gptq(W[e], Hu[e]) for e in range(5)]
        Qu, Su = (torch.stack(v) for v in zip(*uno, strict=True))
        assert torch.eq(Q, Qu).float().mean() > 0.999
        assert torch.eq(S, Su).float().mean() > 0.999
        assert torch.allclose(
            cuant.error_salida(W, cuant.decuant(Q, S), Hl),
            cuant.error_salida(W, cuant.decuant(Qu, Su), Hl),
            rtol=1e-3,
        )


def test_gptq_no_depende_de_la_escala_de_la_hessiana():
    """Por eso la Hessiana encogida puede ir dividida por los tokens."""
    W, X, _, _ = _lineal(4, 32, 256, 700)
    H = X.T @ X
    Q, S = cuant.gptq(W, H)
    Q4, S4 = cuant.gptq(W, H / 4096)
    assert torch.equal(Q, Q4) and torch.equal(S, S4)


def test_grupo_de_ceros_no_da_nan():
    """Un grupo entero en cero (128 entradas muertas, o pesos nulos al redondear) daba
    escala 0 en fp16 y 0/0 de ahi en adelante. Queda en cero, con la menor escala
    positiva, y el resto de la fila se cuantiza bien."""
    W, X, _, _ = _lineal(5, 16, 384, 800)
    X[:, G : 2 * G] = 0
    H = X.T @ X
    Q, S = cuant.gptq(W, H)
    Wd = cuant.decuant(Q, S)
    assert bool(torch.isfinite(Wd).all())
    assert not Q[:, G : 2 * G].any()
    assert bool((S[:, 1] == cuant.ESC_MIN).all())
    assert cuant.error_salida(W, Wd, H) < 0.8 * cuant.error_salida(
        W, cuant.decuant(*cuant.rtn(W)), H
    )
    Q0, S0 = _gptq_27b(W, H)
    assert torch.equal(Q[:, :G], Q0[:, :G]) and torch.equal(S[:, 0], S0[:, 0])
    assert not S0[:, 1].any()
    W[3, 2 * G :] = 0
    Q, S = cuant.rtn(W)
    assert bool(torch.isfinite(cuant.decuant(Q, S)).all())
    assert not Q[3, 2 * G :].any() and float(S[3, 2]) == cuant.ESC_MIN


# ------------------------------------------------------------------- hessianas


def test_hess_acumula_como_el_calibrador():
    g = _gen(6)
    x = torch.randn(3, 3000, 64, generator=g).to(torch.bfloat16)
    h = cuant.Hess(64)
    h.sumar(x[:2])
    h.sumar(x[2])
    xf = x.float().reshape(-1, 64)
    assert h.n == 9000
    assert torch.allclose(h.H, xf.T @ xf, rtol=1e-4, atol=1e-2)
    assert torch.equal(h.amax, xf.abs().amax(0))
    assert torch.allclose(h.sq, xf.double().square().sum(0))


def test_hessiana_por_experto_es_la_de_sus_tokens():
    """Con top-k cada token suma en sus k expertos, y la comun por token es la global
    de la capa por token."""
    g = _gen(7)
    E, n, k, T = 6, 64, 2, 5000
    x = torch.randn(T, n, generator=g) @ _correlada(g, n)
    puntaje = x @ torch.randn(n, E, generator=g)
    puntaje[:, 4] = -1e9
    ids = puntaje.topk(k, -1).indices
    hm = cuant.HessMoE(E, n)
    hm.sumar(x[:3000], ids[:3000])
    hm.sumar(x[3000:], ids[3000:])
    for e in range(E):
        xe = x[(ids == e).any(-1)]
        assert int(hm.n[e]) == len(xe)
        assert torch.allclose(hm.de(e), xe.T @ xe, rtol=1e-4, atol=1e-2)
        assert torch.equal(hm.de(e), hm.de(e).T)
    assert int(hm.n[4]) == 0 and not hm.de(4).any()
    Hc, nc = hm.comun()
    assert nc == k * T
    assert torch.allclose(Hc / nc, x.T @ x / T, rtol=1e-4, atol=1e-4)
    assert hm.de([1, 3]).shape == (2, n, n)
    # Un experto por fila, como llegan las entradas de down_proj.
    h1 = cuant.HessMoE(E, n)
    h1.sumar(x, ids[:, 0])
    h2 = cuant.HessMoE(E, n)
    for e in range(E):
        h2.sumar_experto(e, x[ids[:, 0] == e])
    assert torch.equal(h1.n, h2.n) and int(h1.n.sum()) == T
    assert torch.allclose(h1.T, h2.T, rtol=1e-4, atol=1e-2)


def test_triangulo_es_el_formato_del_27b(tmp_path):
    g = _gen(8)
    x = torch.randn(200, 40, generator=g)
    H = x.T @ x
    H = torch.triu(H) + torch.triu(H, 1).T
    m = torch.ones(40, 40, dtype=torch.bool).triu_()
    assert torch.equal(cuant.triu(H), H.masked_select(m))
    assert torch.equal(cuant.de_triu(cuant.triu(H)), H)
    assert cuant.triu(torch.stack([H, 2 * H])).shape == (2, 820)
    _triu_guardar_27b(H, str(tmp_path / "del_27b.pt"))
    assert torch.equal(cuant.h_cargar(str(tmp_path / "del_27b.pt")), H)
    cuant.h_guardar(H, str(tmp_path / "nuevo.pt"))
    d = torch.load(str(tmp_path / "nuevo.pt"), weights_only=True)
    assert d["n"] == 40 and torch.equal(d["triu"], H.masked_select(m))


def _expertos(semilla: int, cuentas, n=256, out=48, fuerza=1.0):
    """Expertos que ven la misma entrada de la capa mas unas direcciones propias."""
    g = _gen(semilla)
    E = len(cuentas)
    M = _correlada(g, n)
    A = torch.randn(E, 8, n, generator=g) * fuerza / n**0.5

    def tokens(e, m):
        z = torch.randn(m, n, generator=g) @ M
        return z + torch.randn(m, 8, generator=g) @ A[e]

    hm = cuant.HessMoE(E, n)
    for e, m in enumerate(cuentas):
        hm.sumar_experto(e, tokens(e, m))
    W = torch.randn(E, out, n, generator=g) * 0.05
    return hm, W, tokens


def test_encoger_rescata_al_experto_con_pocos_tokens():
    """Con 32 tokens para 256 entradas la Hessiana propia es singular. Encogida es
    definida positiva y GPTQ acierta mas en tokens nuevos de ese experto que con la
    propia sola, que con la comun sola y que redondeando."""
    hm, W, tokens = _expertos(9, [32, 1500, 1500, 1500, 1500, 1500])
    He = hm.de(0)
    assert int(torch.linalg.matrix_rank(He)) == 32
    assert int(torch.linalg.cholesky_ex(He).info) > 0
    Hs = hm.encogida(0, n0=64)
    assert Hs.shape == He.shape and Hs.dtype == He.dtype
    assert int(torch.linalg.cholesky_ex(Hs).info) == 0
    assert float(torch.linalg.eigvalsh(Hs.double())[0]) > 0
    xn = tokens(0, 20000)
    Hn = xn.T @ xn

    def nuevo(H):
        return float(cuant.error_salida(W[0], cuant.decuant(*cuant.gptq(W[0], H)), Hn))

    encogida, propia, comun = nuevo(Hs), nuevo(He), nuevo(hm.comun()[0])
    redondeo = float(cuant.error_salida(W[0], cuant.decuant(*cuant.rtn(W[0])), Hn))
    assert encogida < 0.9 * propia
    assert encogida < 0.9 * comun
    assert propia < redondeo


def test_encoger_tiende_a_la_hessiana_del_experto():
    """El peso de la comun es n0 / (n0 + n_e): la mitad con n_e = n0, casi nada con
    muchos tokens, todo sin tokens. Por lotes da lo mismo que de a uno."""
    hm, _, tokens = _expertos(10, [0, 2000, 2000, 2000])
    Hg, ng = hm.comun()
    n0 = 64
    x = tokens(0, 64000).double()
    Hg, difs = Hg.double(), []
    for ne in (64, 640, 6400, 64000):
        He = x[:ne].T @ x[:ne]
        Hs = cuant.encoger(He, ne, Hg, ng, n0)
        a = n0 / (n0 + ne)
        assert torch.allclose(Hs, (1 - a) * He / ne + a * Hg / ng, rtol=1e-12)
        difs.append(float((Hs - He / ne).norm() / (He / ne).norm()))
    assert difs == sorted(difs, reverse=True)
    assert difs[0] > 0.1 and difs[-1] < 1e-3
    assert torch.allclose(cuant.encoger(He, ne, Hg, ng, 0), He / ne, rtol=1e-12)
    assert torch.allclose(cuant.encoger(0 * He, 0, Hg, ng, n0), Hg / ng, rtol=1e-12)
    assert torch.allclose(cuant.encoger(0 * He, 0, Hg, ng, 0), Hg / ng, rtol=1e-12)
    lote = hm.encogida([0, 1, 2], n0)
    for i in range(3):
        assert torch.allclose(lote[i], hm.encogida(i, n0), rtol=1e-6)


def test_experto_sin_tokens():
    """Sin tokens la Hessiana propia es cero: gptq toma todas las entradas por
    muertas y borra el experto. Encogida es la comun y el experto se cuantiza."""
    hm, W, _ = _expertos(11, [0, 800, 800, 800])
    Q, S = cuant.gptq(W[0], hm.de(0))
    assert not Q.any()
    Hc, nc = hm.comun()
    Hs = hm.encogida(0, n0=64)
    assert torch.allclose(Hs, Hc / nc, rtol=1e-5)
    Wd = cuant.decuant(*cuant.gptq(W[0], Hs))
    redondeo = cuant.decuant(*cuant.rtn(W[0]))
    assert cuant.error_salida(W[0], Wd, Hc) < 0.75 * cuant.error_salida(
        W[0], redondeo, Hc
    )


# ------------------------------------------------------------------ rotaciones

LINEALES = [
    ("self_attn.q_proj", 2048),
    ("self_attn.o_proj", 4096),
    ("linear_attn.out_proj", 4096),
    ("mlp.experts.down_proj", 512),
]
LEEN_LA_ENTRADA = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.indexer.index_qk_proj",
    "linear_attn.in_proj_qkv",
    "linear_attn.in_proj_z",
    "linear_attn.in_proj_a",
    "linear_attn.in_proj_b",
    "mlp.gate",
    "mlp.experts.gate_up_proj",
    "mlp.shared_expert.gate_proj",
    "mlp.shared_expert.up_proj",
    "mlp.shared_expert_gate",
)


def test_signos_y_hadamard_del_27b():
    """La rotacion va horneada en los pesos y el kernel la repite: los signos tienen
    que ser siempre los mismos. Rt = diag(signos) @ Hadamard, como `Rt_de` del 27B."""
    sg = cuant.signos(2048)
    assert sg.dtype == torch.int8 and set(sg.tolist()) == {-1, 1}
    assert sg[:16].tolist() == [-1, -1, 1, 1, 1, 1, 1, 1, 1, -1, -1, 1, -1, -1, 1, -1]
    assert int(sg.sum()) == 30
    Hd = cuant.hadamard(512, dt=F64)
    assert torch.equal(Hd, Hd.T) and set((Hd * 512**0.5).flatten().tolist()) == {-1, 1}
    assert torch.allclose(Hd @ Hd, torch.eye(512, dtype=F64), atol=1e-13)
    sg = cuant.signos(512)
    Rt = cuant.matriz_rotacion(512, 256, sg, dt=F64)
    Hb = torch.block_diag(*[cuant.hadamard(256, dt=F64)] * 2)
    assert torch.equal(Rt, sg.to(F64)[:, None] * Hb)
    assert torch.allclose(Rt @ Rt.T, torch.eye(512, dtype=F64), atol=1e-13)
    x = torch.randn(40, 512, dtype=F64, generator=_gen(12))
    assert torch.allclose(cuant.rotar(x, 256, sg), x @ Rt, atol=1e-13)
    assert torch.allclose(cuant.desrotar(x, 256, sg), x @ Rt.T, atol=1e-13)
    H = x.T @ x
    assert torch.allclose(cuant.rotar_hessiana(H, 256, sg), Rt.T @ H @ Rt, atol=1e-11)


def test_que_rotacion_lleva_cada_lineal():
    for nombre in LEEN_LA_ENTRADA:
        bloque, sg = cuant.rotacion_de(nombre)
        assert bloque == 2048 and torch.equal(sg, cuant.signos(2048))
    assert cuant.rotacion_de("self_attn.o_proj") == (256, None)
    assert cuant.rotacion_de("linear_attn.out_proj") == (128, None)
    assert cuant.rotacion_de("mlp.experts.down_proj") == (512, None)
    assert cuant.rotacion_de("mlp.shared_expert.down_proj") == (512, None)
    assert cuant.rotacion_de("lm_head") is None
    assert cuant.rotacion_de("attn_hyper_connection.block_inject_weight") is None


@pytest.mark.parametrize("nombre,ancho", LINEALES)
def test_rotacion_exacta(nombre, ancho):
    """W R R^T x = W x, y la Hessiana rotada es la de las entradas rotadas: no hace
    falta volver a calibrar. En fp64, con los tamanos reales."""
    g = _gen(len(nombre))
    bloque, sg = cuant.rotacion_de(nombre)
    x = torch.randn(96, ancho, dtype=F64, generator=g)
    x[:, ::97] *= 40
    W = torch.randn(24, ancho, dtype=F64, generator=g)
    xr, Wr = cuant.rotar(x, bloque, sg), cuant.rotar(W, bloque, sg)
    assert cuant.error_rotacion(W, x, bloque, sg) < 1e-13
    assert torch.allclose(xr @ Wr.T, x @ W.T, rtol=0, atol=1e-10)
    assert torch.allclose(cuant.desrotar(xr, bloque, sg), x, rtol=0, atol=1e-11)
    assert torch.allclose(xr.norm(dim=-1), x.norm(dim=-1), rtol=1e-13)
    H = x.T @ x
    Hr = cuant.rotar_hessiana(H, bloque, sg)
    assert (Hr - xr.T @ xr).norm() / Hr.norm() < 1e-13


def test_gptq_en_la_base_rotada():
    """Lo que se cuantiza es W R con R^T H R. Visto desde la base original es el mismo
    error de salida, y sigue ganandole al redondeo."""
    W, X, _, _ = _lineal(13, 32, 512, 2000)
    H = (X.T @ X).double()
    sg = cuant.signos(512)
    Wr = cuant.rotar(W.double(), 512, sg)
    Hr = cuant.rotar_hessiana(H, 512, sg)
    Wd = cuant.decuant(*cuant.gptq(Wr, Hr)).double()
    rotado = cuant.error_salida(Wr, Wd, Hr)
    original = cuant.error_salida(W, cuant.desrotar(Wd, 512, sg), H)
    assert torch.allclose(rotado, original, rtol=1e-9)
    assert rotado < 0.9 * cuant.error_salida(Wr, cuant.decuant(*cuant.rtn(Wr)), Hr)


@pytest.mark.parametrize("nombre,ancho", LINEALES)
def test_rotar_baja_la_cresta_y_el_error_int8(nombre, ancho):
    """Con unos pocos canales enormes el int8 por token aplasta a los demas. Rotada,
    la entrada tiene cresta de ruido y la salida de la lineal pierde 5 veces menos."""
    g = _gen(ancho + len(nombre))
    bloque, sg = cuant.rotacion_de(nombre)
    x = torch.randn(256, ancho, generator=g)
    x[:, 3::bloque] *= 40
    W = torch.randn(32, ancho, generator=g) / ancho**0.5
    xr, Wr = cuant.rotar(x, bloque, sg), cuant.rotar(W, bloque, sg)
    assert cuant.cresta(x).median() > 10
    assert cuant.cresta(xr).median() < 4
    for nucleo in (False, True):
        antes = cuant.error_a8(W, x, nucleo=nucleo)
        assert cuant.error_a8(Wr, xr, nucleo=nucleo) < antes / 5


def test_los_signos_evitan_el_peor_caso_de_la_hadamard():
    """Una entrada pareja es una fila de la Hadamard: sin signos toda su energia cae
    en un canal (cresta raiz de n). Con signos queda repartida."""
    x = torch.ones(1, 2048, dtype=F64)
    assert float(cuant.cresta(cuant.bloques(x, 2048))) == pytest.approx(2048**0.5)
    assert float(cuant.cresta(cuant.rotar(x, 2048, cuant.signos(2048)))) < 5


# ---------------------------------------------------------------- activaciones


def _per_token_quant_int8(x: np.ndarray):
    """La cuenta de `_per_token_quant_int8` del fork (int8_utils.py), fila por fila."""
    q = np.zeros(x.shape, np.int8)
    escala = np.zeros(x.shape[0], np.float32)
    for i, fila in enumerate(x.astype(np.float32)):
        absmax = np.maximum(np.max(np.abs(fila)), np.float32(1e-10))
        escala[i] = absmax / np.float32(127)
        v = (fila * (np.float32(127) / absmax)).astype(np.float64)
        q[i] = (np.sign(v) * np.floor(np.abs(v) + 0.5)).astype(np.int8)
    return q, escala


def _reshape_cache_per_token_head(x: np.ndarray):
    """La cuenta de `_reshape_cache_per_token_head` del fork con cache int8."""
    q = np.zeros(x.shape, np.int8)
    escala = np.zeros(x.shape[:2], np.float32)
    uno, medio = np.float32(1.0), np.float32(0.5)
    for t in range(x.shape[0]):
        for c in range(x.shape[1]):
            v = x[t, c].astype(np.float32)
            s = np.maximum(np.max(np.abs(v)) / np.float32(127.0), np.float32(1e-6))
            escala[t, c] = s
            r = v * (uno / s)
            r = np.where(r >= 0, r + medio, r - medio)
            q[t, c] = np.clip(r, np.float32(-128.0), np.float32(127.0)).astype(np.int8)
    return q, escala


def _activacion(semilla: int, filas=64, ancho=512) -> torch.Tensor:
    g = _gen(semilla)
    x = torch.randn(filas, ancho, generator=g)
    return x * torch.rand(filas, 1, generator=g).mul(6).exp()


def test_int8_por_token():
    """Una escala por fila, max|x| / 127: el maximo de la fila vale +-127, el error no
    pasa de media escala y cuantizar lo ya cuantizado no lo cambia."""
    x = _activacion(14)
    x[5] = 0
    q, e = cuant.int8_por_token(x)
    assert q.dtype == torch.int8 and q.shape == x.shape and e.shape == (64, 1)
    assert int(q.min()) >= -127 and int(q.max()) <= 127
    assert torch.equal(q.abs().amax(-1) == 127, x.abs().amax(-1) > 0)
    piso = torch.tensor(1e-8 / 127)
    assert torch.allclose(e[:, 0], (x.abs().amax(-1) / 127).clamp_min(piso))
    y = cuant.q8(x)
    assert torch.equal(y, q * e)
    assert bool(((y - x).abs() <= e * 0.5001).all())
    assert not q[5].any() and bool(torch.isfinite(y).all())
    q2, e2 = cuant.int8_por_token(y)
    assert torch.equal(q2, q) and torch.allclose(e2, e, rtol=1e-6)
    assert torch.allclose(cuant.q8(y), y, rtol=1e-6)
    # Escalar una fila no cambia sus enteros: cada token es independiente.
    z = x.clone()
    z[7] *= 1024
    qz, ez = cuant.int8_por_token(z)
    assert torch.equal(qz, q) and float(ez[7]) == float(e[7]) * 1024


def test_int8_por_token_es_el_q8_del_27b():
    x = _activacion(15)
    for partes in (1, 2):
        assert torch.equal(cuant.q8(x, partes), _q8_27b(x, partes))
    q, e = cuant.int8_por_token(x, partes=2)
    assert e.shape == (64, 2)
    assert torch.equal(e[:, 1:], cuant.int8_por_token(x[:, 256:])[1])
    bf = x.to(torch.bfloat16)
    assert torch.equal(cuant.q8(bf), _q8_27b(bf.float()))
    assert cuant.q8(x.double()).dtype == F64


def test_int8_por_token_como_el_kernel():
    """nucleo=True es la cuenta del kernel de Marlin. Contra la del 27B solo cambia en
    los empates (el kernel los aleja del cero) y a lo sumo en un escalon."""
    x = _activacion(16, filas=32, ancho=256)
    q, e = cuant.int8_por_token(x, nucleo=True)
    q_ref, e_ref = _per_token_quant_int8(x.numpy())
    assert np.array_equal(q.numpy(), q_ref)
    assert np.array_equal(e.numpy()[:, 0], e_ref)
    q0, _ = cuant.int8_por_token(x)
    dif = (q.int() - q0.int()).abs()
    assert int(dif.max()) <= 1 and float((dif > 0).float().mean()) < 1e-3
    medios = torch.tensor([[127.0, 0.5, 1.5, 2.5, -0.5, -2.5, 3.49, -3.51]])
    assert cuant.int8_por_token(medios)[0].tolist() == [[127, 0, 2, 2, 0, -2, 3, -4]]
    q, e = cuant.int8_por_token(medios, nucleo=True)
    assert q.tolist() == [[127, 1, 2, 3, -1, -3, 3, -4]] and float(e) == 1.0
    q, e = cuant.int8_por_token(torch.zeros(2, 8), nucleo=True)
    assert not q.any() and bool((e > 0).all())


_SK42 = _RUTA.with_name("sk42_emu.py")


@pytest.mark.skipif(not _SK42.exists(), reason="falta la emulacion de sk42_had_q8")
def test_rotar_y_cuantizar_es_lo_que_hace_el_kernel_sk42():
    """La lineal lleva W R horneado y el kernel que lee la entrada tiene que aplicar la
    misma R antes del int8. Contra la especificacion entera de sk42_had_q8, con los
    signos de `signos(2048)`: los mismos enteros y la misma escala."""
    spec = importlib.util.spec_from_file_location("sk42_emu", _SK42)
    sk42 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sk42)
    x = _activacion(27, filas=64, ancho=2048).half()
    x[:, [3, 700]] *= 30
    sg = cuant.signos(2048)
    q_k, e_k = sk42.sk42_had_q8(x.numpy(), sg.numpy().astype(np.int32), 1.0)
    q, e = cuant.int8_por_token(cuant.rotar(x.double(), 2048, sg), nucleo=True)
    assert np.array_equal(q.numpy(), q_k)
    assert np.allclose(e.numpy()[:, 0], e_k, rtol=1e-6)


def test_int8_estatico():
    """Escala fija: lo que pasa de 127 escalas satura; con la escala de cada token es
    el int8 por token."""
    x = _activacion(17)
    q, e = cuant.int8_por_token(x)
    assert torch.equal(cuant.int8_estatico(x, e), q)
    assert torch.equal(cuant.q8_estatico(x, e), cuant.q8(x))
    escala = float(x.abs().amax(-1).median()) / 127
    qe = cuant.int8_estatico(x, escala)
    assert qe.dtype == torch.int8 and int(qe.abs().max()) == 127
    satura = x.abs() > 127.5 * escala
    assert bool(satura.any()) and bool((qe[satura].abs() == 127).all())
    y = cuant.q8_estatico(x, escala)
    assert bool(((y - x).abs()[~satura] <= escala * 0.5001).all())
    assert torch.equal(y, qe * escala)


def test_kv_int8_por_token_y_cabeza():
    """Una escala fp32 por (token, cabeza): lo que guarda la cache
    `int8_per_token_head`. Una cabeza enorme no le quita resolucion a la otra."""
    g = _gen(18)
    k = torch.randn(40, 2, 256, generator=g) * torch.rand(40, 2, 1, generator=g).exp()
    k[3, 1] = 0
    k[4] = k[4].to(torch.bfloat16).float()
    q, escala = cuant.kv_int8(k)
    assert q.dtype == torch.int8 and q.shape == k.shape
    assert escala.dtype == torch.float32 and escala.shape == (40, 2)
    q_ref, e_ref = _reshape_cache_per_token_head(k.numpy())
    assert np.array_equal(q.numpy(), q_ref) and np.array_equal(escala.numpy(), e_ref)
    assert int(q.abs().max()) == 127
    assert not q[3, 1].any() and float(escala[3, 1]) == pytest.approx(1e-6)
    y = cuant.kv_decuant(q, escala)
    assert bool(((y - k).abs() <= escala[..., None] * 0.5001).all())
    grande = k.clone()
    grande[:, 0] *= 1000
    qg, eg = cuant.kv_int8(grande)
    assert torch.equal(qg[:, 1], q[:, 1]) and torch.equal(eg[:, 1], escala[:, 1])
    assert torch.equal(cuant.kv_int8(k.to(torch.bfloat16))[0][4], q[4])
    medios = torch.tensor([[[127.0, 0.5, -0.5, 2.5, -2.5, 126.5, -127.0, 0.4]]])
    assert cuant.kv_int8(medios)[0].tolist() == [[[127, 1, -1, 3, -3, 127, -127, 0]]]


def test_escalas_w4a8():
    """Marlin W4A8 guarda las escalas de peso como int16 sobre 4096 con UN maximo por
    tensor. Las chicas pierden precision y bajo max / 8192 valen 0: en el MoE ese
    tensor son los 256 expertos de la capa juntos."""
    g = _gen(19)
    S = (torch.rand(4, 16, 3, generator=g) * 0.02 + 0.005).half()
    S[2, 5, 1] = 0.05
    s16, factor = cuant.escalas_w4a8(S)
    m = S.abs().max()
    del_fork = (S / m * 4096).round().to(torch.int16).view(S.dtype)
    assert s16.dtype == torch.int16 and torch.equal(s16, del_fork.view(torch.int16))
    assert float(factor) == float(m) / 4096 and int(s16.max()) == 4096
    efectiva = s16.float() * factor
    assert ((efectiva - S.float()).abs() / S.float()).max() < 3e-3
    S[0, 0, 0] = float(m) / 10000
    S[0, 0, 1] = float(m) / 3000
    s16, factor = cuant.escalas_w4a8(S)
    assert int(s16[0, 0, 0]) == 0
    assert abs(float(s16[0, 0, 1]) * float(factor) / float(S[0, 0, 1]) - 1) > 0.2


# ----------------------------------------------------------------- empaquetado


def _cuantizada(semilla: int, *forma):
    g = _gen(semilla)
    Q = torch.randint(-8, 8, forma, generator=g, dtype=torch.int8)
    S = (torch.rand(*forma[:-1], forma[-1] // G, generator=g) * 0.01 + 1e-4).half()
    return Q, S


def test_empaquetar_es_el_del_27b():
    """q + 8 en nibbles, el valor i de cada int32 en los bits 4i..4i+3."""
    Q, S = _cuantizada(20, 48, 384)
    p, s, forma = cuant.empaquetar(Q, S)
    p0, s0, forma0 = _empaquetar_27b(Q, S)
    assert torch.equal(p, p0) and torch.equal(s, s0) and torch.equal(forma, forma0)
    assert p.dtype == torch.int32 and p.shape == (48, 48)
    assert s.dtype == torch.float16 and s.shape == (48, 3)
    assert forma.dtype == torch.int64 and forma.tolist() == [48, 384]
    fila = torch.tensor([[-8, -7, -6, -5, -4, -3, -2, -1] + [7] * 8 + [0] * 112])
    p, _, _ = cuant.empaquetar(fila.to(torch.int8), torch.ones(1, 1).half())
    assert p[0, :3].tolist() == [0x76543210, -1, 0x88888888 - 2**32]
    assert torch.equal(cuant.desempaquetar(p, [1, 128]), fila.to(torch.int8))


def test_ida_y_vuelta_de_una_lineal(tmp_path):
    """Lo que se lee del safetensors es bit a bit lo que salio del cuantizador."""
    W, X, _, _ = _lineal(21, 64, 512, 1500)
    Q, S = cuant.gptq(W, X.T @ X)
    nombre = "model.language_model.layers.3.self_attn.k_proj"
    t = cuant.tensores_lineal(nombre, Q, S)
    assert sorted(t) == [
        nombre + ".weight_packed",
        nombre + ".weight_scale",
        nombre + ".weight_shape",
    ]
    ruta = str(tmp_path / "capa_03.safetensors")
    cuant.guardar(t, ruta)
    leido = cuant.cargar(ruta)
    assert {k: (v.dtype, tuple(v.shape)) for k, v in leido.items()} == {
        nombre + ".weight_packed": (torch.int32, (64, 64)),
        nombre + ".weight_scale": (torch.float16, (64, 4)),
        nombre + ".weight_shape": (torch.int64, (2,)),
    }
    Q2, S2 = cuant.leer_lineal(leido, nombre)
    assert Q2.dtype == torch.int8 and torch.equal(Q2, Q)
    assert torch.equal(S2.view(torch.int16), S.view(torch.int16))
    assert torch.equal(cuant.decuant(Q2, S2), cuant.decuant(Q, S))


LINEALES_MOE = ("gate_proj", "down_proj", "up_proj")


def _cargador_moe_del_fork(tensores: dict, capa: str, E: int, inter: int, H: int):
    """Lo que hace `RoutedExperts.load_weights` del fork con WNA16 (Marlin).

    El nombre de cada tensor tiene que contener `experts.{e}.{gate,down,up}_proj.`;
    lo que sigue (weight_packed, weight_scale, weight_shape) se pega a `w13_` o `w2_`.
    Los pesos y las escalas se trasponen; gate va a la primera mitad de w13 y up a la
    segunda.
    """
    par = {
        "w13_weight_packed": torch.zeros(E, H // 8, 2 * inter, dtype=torch.int32),
        "w13_weight_scale": torch.zeros(E, H // G, 2 * inter, dtype=torch.float16),
        "w13_weight_shape": torch.zeros(E, 2),
        "w2_weight_packed": torch.zeros(E, inter // 8, H, dtype=torch.int32),
        "w2_weight_scale": torch.zeros(E, inter // G, H, dtype=torch.float16),
        "w2_weight_shape": torch.zeros(E, 2),
    }
    mapa = [
        ("w2_" if lineal == "down_proj" else "w13_", f"experts.{e}.{lineal}.", e, corte)
        for e in range(E)
        for corte, lineal in zip(("w1", "w2", "w3"), LINEALES_MOE, strict=True)
    ]
    cargados = set()
    for clave, t in tensores.items():
        assert clave.startswith(capa + ".experts.")
        relativo = clave[len(capa) + 1 :]
        (entrada,) = [m for m in mapa if m[1] in relativo]
        destino, patron, e, corte = entrada
        nombre = relativo.replace(patron, "experts." + destino)
        nombre = nombre.removeprefix("experts.")
        assert nombre in par, clave
        cargados.add((nombre, e, corte))
        if nombre.endswith("weight_shape"):
            par[nombre][e] = t
            continue
        t = t.t().contiguous()
        if corte == "w2":
            par[nombre][e].copy_(t)
        else:
            ini = 0 if corte == "w1" else inter
            par[nombre][e].narrow(1, ini, inter).copy_(t)
    assert len(cargados) == 9 * E
    return par


def _unpack_and_dequant_int4_gptq(w_int32, scale):
    """De `oracle/int_wna16.py` del fork, con transpose_output y salida fp32."""
    E, K_packed, N = w_int32.shape
    K = K_packed * 8
    shifts = torch.arange(8, dtype=torch.int32) * 4
    nibbles = (w_int32.unsqueeze(-1) >> shifts) & 0xF
    w = nibbles.permute(0, 1, 3, 2).reshape(E, K, N).to(torch.int16) - 8
    gs = K // scale.shape[1]
    w = w.float() * scale.repeat_interleave(gs, dim=1).float()
    return w.permute(0, 2, 1).contiguous()


def test_expertos_con_los_nombres_del_cargador_moe(tmp_path):
    """Los expertos van de a uno, con gate y up separadas: asi los lee el cargador MoE
    del fork. Lo que el cargador arma y decuantiza es lo que se cuantizo."""
    E, inter, H = 12, 128, 256
    Qgu, Sgu = _cuantizada(22, E, 2 * inter, H)
    Qd, Sd = _cuantizada(23, E, H, inter)
    capa = "model.language_model.layers.7.mlp"
    t = cuant.tensores_expertos(capa + ".experts", Qgu, Sgu, Qd, Sd)
    esperados = {
        f"{capa}.experts.{e}.{lineal}.weight_{parte}"
        for e in range(E)
        for lineal in ("gate_proj", "up_proj", "down_proj")
        for parte in ("packed", "scale", "shape")
    }
    assert set(t) == esperados
    base = f"{capa}.experts.4."
    assert t[base + "gate_proj.weight_packed"].shape == (inter, H // 8)
    assert t[base + "up_proj.weight_scale"].shape == (inter, H // G)
    assert t[base + "down_proj.weight_packed"].shape == (H, inter // 8)
    assert t[base + "down_proj.weight_shape"].tolist() == [H, inter]
    # up es la segunda mitad de gate_up_proj.
    assert torch.equal(cuant.leer_lineal(t, base + "up_proj")[0], Qgu[4, inter:])
    ruta = str(tmp_path / "capa_07.safetensors")
    cuant.guardar(t, ruta)
    leido = cuant.cargar(ruta)
    vuelta = cuant.leer_expertos(leido, capa + ".experts")
    for a, b in zip(vuelta, (Qgu, Sgu, Qd, Sd), strict=True):
        assert a.dtype == b.dtype and torch.equal(a, b)
    par = _cargador_moe_del_fork(leido, capa, E, inter, H)
    assert par["w13_weight_shape"].tolist() == [[inter, H]] * E
    w13, w2 = (
        _unpack_and_dequant_int4_gptq(
            par[w + "_weight_packed"], par[w + "_weight_scale"]
        )
        for w in ("w13", "w2")
    )
    assert torch.equal(w13, cuant.decuant(Qgu, Sgu))
    assert torch.equal(w2, cuant.decuant(Qd, Sd))


def test_config_cuantizacion_elige_la_via_wna16():
    """Sin `input_activations` y en pack-quantized, como el 27B: el fork carga las
    lineales y el MoE por la via WNA16 (Marlin)."""
    c = cuant.config_cuantizacion(["lm_head"])
    grupo = c["config_groups"]["group_0"]
    assert grupo["input_activations"] is None and grupo["targets"] == ["Linear"]
    assert c["format"] == grupo["format"] == "pack-quantized"
    pesos = grupo["weights"]
    assert pesos["num_bits"] == 4 and pesos["group_size"] == G
    assert pesos["strategy"] == "group"
    assert pesos["symmetric"] and pesos["actorder"] is None and not pesos["dynamic"]
    assert c["ignore"] == ["lm_head"] and c["kv_cache_scheme"] is None


# -------------------------------------------------------------------- metricas


def test_error_salida_es_el_error_sobre_los_tokens():
    W, X, _, _ = _lineal(24, 32, 256, 900)
    Wd = cuant.decuant(*cuant.rtn(W))
    Xd, Wdd, D = X.double(), W.double(), (Wd - W).double()
    directo = (Xd @ D.T).norm() / (Xd @ Wdd.T).norm()
    assert torch.allclose(cuant.error_salida(W, Wd, Xd.T @ Xd), directo, rtol=1e-9)
    lote = cuant.error_salida(torch.stack([W, W]), torch.stack([Wd, W]), Xd.T @ Xd)
    assert lote.shape == (2,) and float(lote[1]) == 0
    assert torch.allclose(lote[0], directo, rtol=1e-9)
    assert torch.allclose(cuant.error_pesos(W, Wd), (Wd - W).norm() / W.norm())
    assert cuant.error_pesos(torch.stack([W, W]), torch.stack([Wd, W])).shape == (2,)


def test_error_local_mide_el_aporte_de_la_capa():
    """||salida - referencia|| / ||referencia - entrada||: contra lo que la capa suma,
    no contra el residuo que arrastra."""
    g = _gen(25)
    entrada = torch.randn(3, 50, 64, generator=g) * 100
    aporte = torch.randn(3, 50, 64, generator=g)
    ruido = torch.randn(3, 50, 64, generator=g) * 0.1
    ref = entrada + aporte
    e = cuant.error_local(ref + ruido, ref, entrada)
    assert torch.allclose(e, ruido.norm() / aporte.norm(), rtol=1e-3)
    assert 0.09 < float(e) < 0.11
    pm = cuant.error_local(ref + ruido, ref, entrada, por_muestra=True)
    assert pm.shape == (3,)
    assert torch.allclose(pm[1], ruido[1].norm() / aporte[1].norm(), rtol=1e-3)
    sin = cuant.error_local(aporte + ruido, aporte)
    assert torch.allclose(sin, ruido.norm() / aporte.norm(), rtol=1e-5)
    bf = cuant.error_local((ref + ruido).to(torch.bfloat16), ref, entrada)
    assert bf.dtype == torch.float32 and float(bf) > float(e)


def test_error_por_experto():
    g = _gen(26)
    ref = torch.randn(400, 32, generator=g)
    ids = torch.randint(0, 5, (400,), generator=g)
    ids[ids == 3] = 0
    nivel = torch.tensor([0.01, 0.02, 0.04, 0.0, 0.08])
    salida = ref + torch.randn(400, 32, generator=g) * nivel[ids, None]
    e = cuant.error_por_experto(salida, ref, ids, 5)
    assert e.shape == (5,) and bool(torch.isnan(e[3]))
    for i in (0, 1, 2, 4):
        f = ids == i
        directo = (salida[f] - ref[f]).norm() / ref[f].norm()
        assert torch.allclose(e[i].float(), directo, rtol=1e-4)
    assert e[0] < e[1] < e[2] < e[4]


def test_gptq_orden_estatico():
    """actorder static: escalas de RTN sobre los grupos contiguos (sin g_idx), columnas
    en orden de diag(H); con H diagonal es RTN; con entradas correlacionadas y canales
    de energia muy distinta le gana a RTN en la salida; por lotes da lo mismo que por
    matriz; una columna muerta va a cero."""
    W, X, M, g = _lineal(5, 64, 512, 4096)
    X = X * torch.linspace(0.2, 5.0, 512)[torch.randperm(512, generator=g)]
    H = X.T @ X
    Q, S = cuant.gptq(W, H, orden="estatico")
    assert torch.equal(S, cuant.rtn(W)[1])
    Hd = torch.diag(torch.rand(512, generator=g) + 0.5)
    assert torch.equal(cuant.gptq(W, Hd, orden="estatico")[0], cuant.rtn(W)[0])
    Ws, Wr = cuant.decuant(Q, S), cuant.decuant(*cuant.rtn(W))
    assert cuant.error_salida(W, Ws, H) < 0.75 * cuant.error_salida(W, Wr, H)
    Wl = torch.randn(3, 16, 256, generator=g) * 0.05
    Xl = torch.randn(3, 500, 256, generator=g) @ _correlada(g, 256)
    Hl = Xl.mT @ Xl
    Ql, Sl = cuant.gptq(Wl, Hl, orden="estatico")
    uno = [cuant.gptq(Wl[e], Hl[e], orden="estatico") for e in range(3)]
    assert torch.eq(Ql, torch.stack([u[0] for u in uno])).float().mean() > 0.999
    H2 = H.clone()
    H2[7, :] = 0
    H2[:, 7] = 0
    assert not cuant.gptq(W, H2, orden="estatico")[0][:, 7].any()
    with pytest.raises(ValueError):
        cuant.gptq(W, H, orden="otro")
