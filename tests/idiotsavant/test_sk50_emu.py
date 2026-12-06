# SPDX-License-Identifier: Apache-2.0
"""Emulacion de sk50_gdn_decode y sk50b_gdn_q8 (GDN de Qwen4 en decode) en CPU.

Que garantiza:

- `sk50_emu` (la especificacion de los kernels), token por token, da lo que da el
  oraculo de transformers: `torch_recurrent_gated_delta_rule` y la capa
  `Qwen4MoeTextGatedDeltaNet` con la geometria real (16 cabezas K, 32 V, 128, conv 4,
  compuerta sigmoide) y pesos al azar. La cota es el redondeo a fp16 del estado y de los
  vectores canonicos; los errores medidos estan en `COTAS`.
- Una cadena de varios tokens en UN paso da lo mismo que los tokens de a uno.
- Un arbol da BIT A BIT lo mismo que cada camino raiz-hoja corrido como cadena.
- Reproducir la cinta sobre el prefijo aceptado da bit a bit lo mismo que una corrida
  nueva sobre ese prefijo, y la regla `S <- e S + d~ k~^T` da el estado del oraculo.
- La etapa de salida es la norma RMS con compuerta mas la Hadamard explicita por cabeza,
  y el int8 por token queda a medio paso de la escala.
- Un lote da lo mismo que cada pedido solo; un pedido invalido no escribe nada.
- El FUENTE de los dos kernels, compilado para CPU con un emulador de warp (fibras; mma,
  shfl y barreras se resuelven cuando llega el warp o el bloque), escribe los mismos
  bits que `sk50_emu`, con los hilos y los bloques corridos en tres ordenes (una
  carrera en shared o en la cinta se veria como diferencia). No prueba el hardware ni el
  codigo que genera nvcc: la mma del emulador es el MODELO de la emulacion (suma exacta
  redondeada una vez), no la HMMA real.

Como correr:
    .venv/bin/python -m pytest -q --noconftest -p no:cacheprovider \
        tests/idiotsavant/test_sk50_emu.py
Con `-s` se ven los errores medidos. Las pruebas contra el oraculo necesitan torch y
transformers con qwen4_moe; la del fuente, g++.
"""

import importlib.util
import pathlib
import re
import shutil
import subprocess

import numpy as np
import pytest

RAIZ = pathlib.Path(__file__).resolve().parents[2]
CUDA = RAIZ / "vllm/idiotsavant/kernels/cuda"
QKV = 8192  # fila de la salida de la conv: q [2048] | k [2048] | v [4096]

# Error relativo (norma) maximo admitido; al lado, lo medido al escribir el test. En 300
# tokens de a uno contra el oraculo el error no crece: de 3.6e-4 a 3.9e-4 en o y estado.
COTAS = {
    "recurrencia_o": 1e-3,  # 3.6e-4
    "recurrencia_estado": 1e-3,  # 3.7e-4
    "capa_norma": 2e-3,  # 6.9e-4 (z, a y b entran redondeados a fp16)
    "capa_estado": 2e-3,  # 6.0e-4
    "cadena_o": 5e-4,  # 1.1e-4
    "cadena_estado": 5e-4,  # 2.4e-4
    "cinta_estado": 1e-3,  # 2.8e-4
    "salida": 2e-6,  # 1.2e-7
}


def _cargar():
    ruta = RAIZ / "tools/idiotsavant/qwen4_looped/sk50_emu.py"
    spec = importlib.util.spec_from_file_location("sk50_emu", ruta)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


E = _cargar()


def rel(x, ref):
    x, ref = np.asarray(x, np.float64), np.asarray(ref, np.float64)
    return float(np.linalg.norm(x - ref) / np.linalg.norm(ref))


def parametros(rng):
    """A_log como lo inicializa el oraculo, dt_bias y peso de la norma no triviales."""
    return {
        "A_log": np.log(rng.uniform(0.01, 16.0, E.HV)).astype(np.float32),
        "dt_bias": rng.normal(0, 1, E.HV).astype(np.float32),
        "peso": (1 + 0.2 * rng.normal(size=E.VD)).astype(np.float32),
    }


def entradas(rng, tokens):
    """a, b, z y la fila q | k | v de la conv, en fp16, con las formas del servidor."""
    return {
        "a": rng.normal(0, 2, (tokens, E.HV)).astype(np.float16),
        "b": rng.normal(0, 2, (tokens, E.HV)).astype(np.float16),
        "qkv": rng.normal(0, 1, (tokens, QKV)).astype(np.float16),
        "z": rng.normal(0, 1.5, (tokens, E.HV * E.VD)).astype(np.float16),
    }


def qkv_de(ent):
    """Vistas q, k [tokens, 16, 128] y v [tokens, 32, 128] de la fila de la conv."""
    t = ent["qkv"].shape[0]
    q = ent["qkv"][:, :2048].reshape(t, E.H, E.KD)
    k = ent["qkv"][:, 2048:4096].reshape(t, E.H, E.KD)
    v = ent["qkv"][:, 4096:].reshape(t, E.HV, E.VD)
    return q, k, v


def filas(ent, idx):
    return {n: np.ascontiguousarray(x[idx]) for n, x in ent.items()}


class Sesion:
    """Estado, cinta y camino de un grupo de pedidos; `paso` es un lanzamiento."""

    def __init__(self, par, pedidos=1, estado=None, rng=None):
        self.par = par
        self.h = np.zeros((pedidos + 1, E.HV, E.VD, E.KD), np.float16)
        if estado is not None:
            self.h[1:] = estado
        elif rng is not None:
            self.h[1:] = (0.3 * rng.normal(size=self.h[1:].shape)).astype(np.float16)
        self.cinta = np.zeros((pedidos + 1, E.TM, E.FILA), np.uint16)
        self.camino = np.zeros((pedidos + 1, E.TM), np.int32)
        self.nacc = np.ones(pedidos, np.int32)

    def lanzamiento(self, ent, cu, padre, sidx=None):
        n = len(cu) - 1
        return {
            **self.par, **ent, "h": self.h, "cinta": self.cinta, "camino": self.camino,
            "cu": np.asarray(cu, np.int32), "padre": np.asarray(padre, np.int32),
            "sidx": np.arange(1, n + 1, dtype=np.int32) if sidx is None else sidx,
            "slots": np.arange(1, n + 1, dtype=np.int32), "nacc": self.nacc,
            "y": np.full((ent["a"].shape[0], E.HV * E.VD), 7.0, np.float32),
        }  # fmt: skip

    def paso(self, ent, cu, padre, sidx=None):
        """Corre la emulacion. Devuelve (o, y)."""
        lz = self.lanzamiento(ent, cu, padre, sidx)
        return emular(lz), lz["y"]

    def aceptar(self, pedido, camino_tokens):
        """`camino_tokens`: tokens aceptados del paso, en orden, empezando por el 0."""
        self.nacc[pedido] = len(camino_tokens)
        self.camino[pedido + 1, : len(camino_tokens) - 1] = [
            t - 1 for t in camino_tokens[1:]
        ]


def emular(lz):
    q, k, v = qkv_de(lz)
    z = lz["z"].reshape(-1, E.HV, E.VD)
    return E.gdn_decode(
        lz["A_log"], lz["dt_bias"], lz["peso"], lz["a"], lz["b"], q, k, v, z, lz["h"],
        lz["cu"], lz["sidx"], lz["nacc"], lz["slots"], lz["camino"], lz["padre"],
        lz["cinta"], lz["y"],
    )  # fmt: skip


# --------------------------------------------------------------------------------------
# oraculo
# --------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def oraculo():
    torch = pytest.importorskip("torch")
    modelo = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
    torch.set_grad_enabled(False)
    return torch, modelo


def _g_beta(torch, par, ent):
    """g y beta como los calcula la capa del oraculo (fp32)."""
    a = torch.from_numpy(ent["a"].astype(np.float32))
    b = torch.from_numpy(ent["b"].astype(np.float32))
    sp = torch.nn.functional.softplus(a + torch.from_numpy(par["dt_bias"]))
    return -torch.from_numpy(par["A_log"]).exp() * sp, b.sigmoid()


def recurrencia_oraculo(oraculo, par, ent, estado_vk):
    """Los tokens de `ent` en secuencia. Devuelve (o [T, 32, 128], estado [32, v, k])"""
    torch, modelo = oraculo
    q, k, v = (torch.from_numpy(x.astype(np.float32))[None] for x in qkv_de(ent))
    g, beta = _g_beta(torch, par, ent)
    ini = torch.from_numpy(np.asarray(estado_vk, np.float32)).transpose(-1, -2)[None]
    o, fin = modelo.torch_recurrent_gated_delta_rule(
        q, k, v, g=g[None], beta=beta[None], initial_state=ini,
        output_final_state=True, use_qk_l2norm_in_kernel=True,
    )  # fmt: skip
    return o[0].numpy(), fin[0].transpose(-1, -2).numpy()


def test_un_token_por_paso_contra_la_recurrencia_del_oraculo(oraculo):
    rng = np.random.default_rng(10)
    par, ent = parametros(rng), entradas(rng, 20)
    ses = Sesion(par, rng=rng)
    h0 = ses.h[1].copy()
    o = np.concatenate([ses.paso(filas(ent, [t]), [0, 1], [-1])[0] for t in range(20)])
    o_ref, s_ref = recurrencia_oraculo(oraculo, par, ent, h0)
    errores = rel(o, o_ref), rel(ses.h[1], s_ref)
    print(
        f"\nrecurrencia, 20 tokens de a uno: o {errores[0]:.2e} estado {errores[1]:.2e}"
    )
    assert (
        errores[0] < COTAS["recurrencia_o"] and errores[1] < COTAS["recurrencia_estado"]
    )
    por_token = [rel(o[t], o_ref[t]) for t in range(20)]
    assert max(por_token) < 2 * COTAS["recurrencia_o"], por_token


class _Cache:
    """Lo minimo que la capa del oraculo le pide a su cache en decode de un token."""

    def __init__(self, estado, conv):
        self.estado, self.conv = estado, conv

    def get_recurrent_state(self, layer_idx, state_idx=0):
        return self.estado

    def get_conv_state(self, layer_idx, state_idx=0):
        return self.conv

    def is_recording_past(self, layer_idx):
        return False

    def increase_count(self, layer_idx, state_idx):
        pass

    def update_recurrent_state(self, estado, layer_idx):
        self.estado = estado


def _hadamard(n):
    m = np.ones((1, 1))
    while m.shape[0] < n:
        m = np.block([[m, m], [m, -m]])
    return m / np.sqrt(n)


def test_capa_del_oraculo_token_por_token(oraculo, monkeypatch):
    """La capa entera del oraculo; la emulacion recibe lo que sale de su conv."""
    torch, modelo = oraculo
    from transformers.models.qwen4_moe.configuration_qwen4_moe import (
        Qwen4MoeTextConfig,
    )

    # la compuerta del checkpoint (config.json de Qwen4-35B-A3B) es sigmoide
    cfg = Qwen4MoeTextConfig(output_gate_type="sigmoid")
    geometria = (
        cfg.hidden_size, cfg.linear_num_key_heads, cfg.linear_num_value_heads,
        cfg.linear_key_head_dim, cfg.linear_value_head_dim, cfg.linear_conv_kernel_dim,
    )  # fmt: skip
    assert geometria == (2048, 16, 32, 128, 128, 4) and cfg.rms_norm_eps == 1e-6
    torch.manual_seed(0)
    capa = modelo.Qwen4MoeTextGatedDeltaNet(cfg, 0).float().eval()
    assert capa.norm.activation == "sigmoid"
    capa.dt_bias.copy_(torch.randn(32))
    capa.norm.weight.copy_(1 + 0.2 * torch.randn(128))
    par = {
        "A_log": capa.A_log.numpy().copy(),
        "dt_bias": capa.dt_bias.numpy().copy(),
        "peso": capa.norm.weight.numpy().copy(),
    }
    visto = {}
    original = modelo.torch_recurrent_gated_delta_rule

    def espia(query, key, value, **kw):
        visto["qkv"] = torch.cat([x.reshape(1, -1) for x in (query, key, value)], 1)
        return original(query, key, value, **kw)

    monkeypatch.setattr(modelo, "torch_recurrent_gated_delta_rule", espia)
    capa.norm.register_forward_hook(
        lambda m, ent, sal: visto.update(z=ent[1], norma=sal)
    )
    estado0 = (0.3 * torch.randn(32, 128, 128)).half().float()  # [k, v] del oraculo
    cache = _Cache(estado0[None].clone(), torch.zeros(1, 8192, 3))
    ses = Sesion(par, estado=estado0.transpose(-1, -2).numpy())
    had = _hadamard(128)
    err_norma, err_q8 = [], []
    for _ in range(12):
        x = torch.randn(1, 1, 2048)
        capa(x, cache=cache)
        ent = {
            "a": capa.in_proj_a(x)[0].numpy().astype(np.float16),
            "b": capa.in_proj_b(x)[0].numpy().astype(np.float16),
            "qkv": visto["qkv"].numpy().astype(np.float16),
            "z": visto["z"].reshape(1, -1).numpy().astype(np.float16),
        }
        _, y = ses.paso(ent, [0, 1], [-1])
        ref = visto["norma"].numpy().astype(np.float64)  # [32, 128]
        err_norma.append(rel(y.reshape(32, 128) @ had, ref))
        q8, esc = E.gdn_q8(y, 1.0)
        assert np.abs(q8.astype(np.float64) * esc[:, None] - y).max() <= 0.5001 * esc[0]
        err_q8.append(rel((q8 * esc[:, None]).reshape(32, 128) @ had, ref))
    err_estado = rel(ses.h[1], cache.estado[0].transpose(-1, -2).numpy())
    print(
        f"\ncapa, 12 tokens: norma {max(err_norma):.2e} estado {err_estado:.2e}"
        f" int8 {max(err_q8):.2e}"
    )
    assert max(err_norma) < COTAS["capa_norma"] and err_estado < COTAS["capa_estado"]
    assert max(err_q8) < 0.05


# --------------------------------------------------------------------------------------
# cadena, arbol y cinta
# --------------------------------------------------------------------------------------


def test_cadena_en_un_paso_igual_a_token_por_token(oraculo):
    rng = np.random.default_rng(11)
    par, ent = parametros(rng), entradas(rng, 19)
    de_a_uno, junto = Sesion(par, rng=rng), Sesion(par)
    junto.h[:] = de_a_uno.h
    h0 = de_a_uno.h[1].copy()
    o1 = np.concatenate(
        [de_a_uno.paso(filas(ent, [t]), [0, 1], [-1])[0] for t in range(19)]
    )
    # 9 + 9 + 1 tokens: cada paso acepta toda la cadena anterior
    o9 = []
    for ini, n in ((0, 9), (9, 9), (18, 1)):
        o9.append(junto.paso(filas(ent, range(ini, ini + n)), [0, n], E.cadena(n))[0])
        junto.aceptar(0, list(range(n)))
    o9 = np.concatenate(o9)
    o_ref, _ = recurrencia_oraculo(oraculo, par, ent, h0)
    errores = rel(o9, o1), rel(o9, o_ref)
    # el estado en memoria es el de despues del token 0 del ultimo paso: el del token 18
    err_estado = rel(junto.h[1], de_a_uno.h[1])
    print(
        f"\ncadena 9+9+1 contra de a uno: o {errores[0]:.2e} estado {err_estado:.2e};"
        f" contra el oraculo: o {errores[1]:.2e}"
    )
    assert errores[0] < COTAS["cadena_o"] and err_estado < COTAS["cadena_estado"]
    assert errores[1] < COTAS["recurrencia_o"]


ARBOL = [-1, 0, 0, 1, 1, 2, 5, 0, 7]  # padre de cada token; hojas 3, 4, 6, 8


def _camino(padre, hoja):
    cam = [hoja]
    while padre[cam[0]] >= 0:
        cam.insert(0, padre[cam[0]])
    return cam


def _paso_arbol(rng, par, ent):
    """Un paso con filas de cinta que reproducir (dos pasos antes, para llenarla)."""
    ses = Sesion(par, rng=rng)
    ses.paso(entradas(rng, 6), [0, 6], [-1, 0, 1, 1, 3, 0])
    ses.aceptar(0, [0, 1, 3, 4])
    antes = (ses.h.copy(), ses.cinta.copy(), ses.camino.copy(), ses.nacc.copy())
    o, y = ses.paso(ent, [0, 9], ARBOL)
    return ses, antes, o, y


def test_arbol_igual_a_cada_camino_como_cadena():
    rng = np.random.default_rng(12)
    par, ent = parametros(rng), entradas(rng, 9)
    ses, antes, o, y = _paso_arbol(rng, par, ent)
    for hoja in (3, 4, 6, 8):
        cam = _camino(ARBOL, hoja)
        sola = Sesion(par)
        sola.h[:], sola.cinta[:], sola.camino[:], sola.nacc[:] = antes
        o_c, y_c = sola.paso(filas(ent, cam), [0, len(cam)], E.cadena(len(cam)))
        assert np.array_equal(o_c, o[cam]) and np.array_equal(y_c, y[cam]), hoja
        assert np.array_equal(sola.h, ses.h), hoja
        # la fila de cinta del token t del arbol es la del lugar que ocupa en la cadena
        for lugar, t in enumerate(cam[1:], 1):
            assert np.array_equal(sola.cinta[1, lugar - 1], ses.cinta[1, t - 1]), hoja


def test_cinta_reproduce_el_prefijo_aceptado(oraculo):
    rng = np.random.default_rng(13)
    par, ent = parametros(rng), entradas(rng, 9)
    ses, antes, _, _ = _paso_arbol(rng, par, ent)
    h_paso, cinta_paso = ses.h[1].astype(np.float32), ses.cinta[1][None].copy()
    cam = _camino(ARBOL, 6)  # se acepta 0 -> 2 -> 5 -> 6
    ses.aceptar(0, cam)
    # corrida nueva sobre el prefijo aceptado, como cadena, en otro bloque y otro slot
    nueva = Sesion(par, pedidos=2)
    nueva.h[2], nueva.cinta[2], nueva.camino[2] = antes[0][1], antes[1][1], antes[2][1]
    nueva.nacc[1] = antes[3][0]
    emular(nueva.lanzamiento(filas(ent, cam), [0, 0, len(cam)], E.cadena(len(cam))))
    nueva.aceptar(1, list(range(len(cam))))
    # el paso siguiente: reproduce 3 filas de cinta y procesa un arbol de 5
    sig = entradas(rng, 5)
    o_a, y_a = ses.paso(sig, [0, 5], [-1, 0, 1, 1, 0])
    lz = nueva.lanzamiento(sig, [0, 0, 5], [-1, 0, 1, 1, 0])
    o_n = emular(lz)
    assert np.array_equal(o_a, o_n) and np.array_equal(y_a, lz["y"])
    assert np.array_equal(ses.h[1], nueva.h[2])
    assert np.array_equal(ses.cinta[1, :4], nueva.cinta[2, :4])
    # Contra el oraculo. El estado de antes del paso se materializa con la regla de la
    # cinta; el oraculo corre el prefijo aceptado desde ahi, y su estado final tiene que
    # ser el que da la regla sobre el estado y la cinta que dejo el paso.
    previos = [int(antes[2][1][j]) for j in range(antes[3][0] - 1)]
    inicio = np.stack(
        [
            E.reproducir(antes[0][1][hv], antes[1][1][None], 0, previos, hv)
            for hv in range(E.HV)
        ]
    )
    _, s_ref = recurrencia_oraculo(oraculo, par, filas(ent, cam), inicio)
    aceptadas = [t - 1 for t in cam[1:]]
    s_emu = np.stack(
        [E.reproducir(h_paso[hv], cinta_paso, 0, aceptadas, hv) for hv in range(E.HV)]
    )
    err = rel(s_emu, s_ref)
    o_sig, _ = recurrencia_oraculo(oraculo, par, filas(sig, [0, 1, 2]), s_ref)
    err_o = rel(o_a[[0, 1, 2]], o_sig)
    print(f"\ncinta: estado materializado {err:.2e}; paso siguiente o {err_o:.2e}")
    assert err < COTAS["cinta_estado"] and err_o < COTAS["recurrencia_o"]


# --------------------------------------------------------------------------------------
# salida, lote, funciones propias
# --------------------------------------------------------------------------------------


def test_salida_es_norma_con_compuerta_hadamard_e_int8(oraculo):
    torch, modelo = oraculo
    rng = np.random.default_rng(14)
    par, ent = parametros(rng), entradas(rng, 9)
    ses = Sesion(par, rng=rng)
    o, y = ses.paso(ent, [0, 9], ARBOL)
    norma = modelo.Qwen4MoeTextRMSNormGated(128, eps=1e-6, activation="sigmoid")
    norma.weight.copy_(torch.from_numpy(par["peso"]))
    z = torch.from_numpy(ent["z"].astype(np.float32)).reshape(-1, 128)
    ref = norma(torch.from_numpy(o).double().reshape(-1, 128), z).numpy()
    rotada = ref.reshape(9, 32, 128) @ _hadamard(128).T
    err = rel(y.reshape(9, 32, 128), rotada)
    print(f"\nsalida contra norma con compuerta + Hadamard explicita: {err:.2e}")
    assert err < COTAS["salida"]
    q8, esc = E.gdn_q8(y, 0.37)
    absmax = np.abs(y).max(axis=1)
    assert np.array_equal(np.abs(q8.astype(np.int32)).max(axis=1), np.full(9, 127))
    assert np.allclose(esc, absmax / 127 * 0.37, rtol=1e-6)
    paso = absmax / 127
    assert (np.abs(q8 * paso[:, None] - y) <= 0.5001 * paso[:, None]).all()


def test_lote_igual_a_cada_pedido_y_el_invalido_no_escribe():
    lz = caso_del_fuente(15)
    cu, sidx = lz["cu"], lz["sidx"]
    lote = _copia(lz)
    emular(lote)
    for n in (0, 1, 3):
        uno = _copia(lz)
        uno["sidx"] = np.where(np.arange(4) == n, sidx, 0).astype(np.int32)
        emular(uno)
        fl = slice(cu[n], cu[n + 1])
        assert np.array_equal(uno["y"][fl], lote["y"][fl])
        assert np.array_equal(uno["h"][n + 1], lote["h"][n + 1])
        assert np.array_equal(uno["cinta"][n + 1], lote["cinta"][n + 1])
    # el pedido de relleno: ni y, ni estado, ni cinta; el estado 0 y el slot 0 tampoco
    assert (lote["y"][13:15] == 7.0).all() and (lote["y"][:13] != 7.0).all()
    assert np.array_equal(lote["h"][[0, 3]], lz["h"][[0, 3]])
    assert np.array_equal(lote["cinta"][[0, 3]], lz["cinta"][[0, 3]])
    # solo se escriben las filas de cinta 0..T-2 de cada pedido (T = 9, 4 y 1)
    assert np.array_equal(lote["cinta"][2, 3:], lz["cinta"][2, 3:])
    assert np.array_equal(lote["cinta"][4], lz["cinta"][4])
    for fila in range(8):
        assert not np.array_equal(lote["cinta"][1, fila], lz["cinta"][1, fila])
    for fila in range(3):
        assert not np.array_equal(lote["cinta"][2, fila], lz["cinta"][2, fila])


def test_funciones_propias_cerca_de_las_exactas():
    rng = np.random.default_rng(16)

    def peor(x, ref):
        return float(np.max(np.abs(x.astype(np.float64) - ref) / np.abs(ref)))

    t = rng.uniform(-80, 80, 200_000).astype(np.float32)
    t64 = t.astype(np.float64)
    assert peor(E.exp_det(t), np.exp(t64)) < 1.5e-7
    d = np.exp(rng.uniform(0, 80, 200_000)).astype(np.float32)
    assert peor(E.rec_det(d), 1 / d.astype(np.float64)) < 1.5e-7
    d = np.exp(rng.uniform(np.log(1e-10), np.log(1e30), 200_000)).astype(np.float32)
    assert peor(E.rec_q8(d), 1 / d.astype(np.float64)) < 1.5e-7
    x = np.exp(rng.uniform(np.log(1e-6), np.log(1e12), 200_000)).astype(np.float32)
    assert peor(E.rsqrt_det(x), 1 / np.sqrt(x.astype(np.float64))) < 3e-7
    ref = np.maximum(t64, 0) + np.log1p(np.exp(-np.abs(t64)))
    assert peor(E.softplus_det(t), ref) < 5e-7
    s = rng.uniform(-30, 30, 200_000).astype(np.float32)
    assert peor(E.sigmoide_det(s), 1 / (1 + np.exp(-s.astype(np.float64)))) < 3e-7
    # fma: el empate que el doble redondeo por fp64 resuelve mal
    a = np.float32(1 + 2.0**-12)
    assert E.fma(a, a, np.float32(2.0**-60)) == np.float32(1 + 2.0**-11 + 2.0**-23)
    assert E.fma(a, a, np.float32(-(2.0**-60))) == np.float32(1 + 2.0**-11)


# --------------------------------------------------------------------------------------
# El fuente de los kernels en CPU. Del .cu se saca el tramo PTX-INICIO..PTX-FIN (asm en
# linea) y se pone este emulador: cada hilo es una fibra; shfl y mma se resuelven cuando
# los 32 hilos del warp llegaron a la instruccion y la barrera cuando llego el bloque.
# La shared arranca envenenada (NaN) en cada bloque, los arreglos van pegados a una
# pagina sin permisos y el binario se arma con UBSan (cargas desalineadas, desbordes).
# Los hilos corren en orden creciente, decreciente o al azar, y los bloques tambien.
# --------------------------------------------------------------------------------------
_PRELUDIO = r"""
#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#define __device__
#define __forceinline__ inline
#define __global__
#define __launch_bounds__(...)
#define __shared__ static
#define __align__(n) __attribute__((aligned(n)))
struct alignas(8) uint2 { unsigned x, y; };
struct alignas(16) uint4 { unsigned x, y, z, w; };
struct alignas(8) float2 { float x, y; };
struct alignas(16) float4 { float x, y, z, w; };
static inline uint2 make_uint2(unsigned x, unsigned y) { return {x, y}; }
static inline uint4 make_uint4(unsigned x, unsigned y, unsigned z, unsigned w) {
    return {x, y, z, w};
}
static inline float2 make_float2(float x, float y) { return {x, y}; }
static inline float4 make_float4(float x, float y, float z, float w) {
    return {x, y, z, w};
}
static inline int min(int a, int b) { return a < b ? a : b; }
static inline int max(int a, int b) { return a > b ? a : b; }
static inline unsigned min(unsigned a, unsigned b) { return a < b ? a : b; }
static inline unsigned max(unsigned a, unsigned b) { return a > b ? a : b; }
template <class T> static inline T __ldg(const T* p) { return *p; }
// .ftz: un operando o un resultado subnormal vale cero con su signo
static inline float ftz(float x) {
    return fabsf(x) < 0x1p-126f ? copysignf(0.f, x) : x;
}
static inline float __fmaf_rn(float a, float b, float c) {
    return ftz(fmaf(ftz(a), ftz(b), ftz(c)));
}
static inline float __fmul_rn(float a, float b) { return ftz(ftz(a) * ftz(b)); }
static inline float __fadd_rn(float a, float b) { return ftz(ftz(a) + ftz(b)); }
static inline int __float_as_int(float x) { int r; memcpy(&r, &x, 4); return r; }
static inline unsigned __float_as_uint(float x) {
    unsigned r; memcpy(&r, &x, 4); return r;
}
static inline float __int_as_float(int x) { float r; memcpy(&r, &x, 4); return r; }
static inline float __uint_as_float(unsigned x) {
    float r; memcpy(&r, &x, 4); return r;
}
static inline int __float2int_rn(float x) { return (int)lrintf(x); }
static inline int __popc(unsigned x) { return __builtin_popcount(x); }
struct Dim3 { unsigned x, y, z; };
static Dim3 threadIdx, blockIdx;
static void fallo(const char* m) {
    fprintf(stderr, "emulador de warp: %s\n", m);
    exit(2);
}
alignas(64) static unsigned char sm_mem[1 << 16];
#define SK50_SHARED(tipo, nombre) \
    static_assert(sizeof(tipo) <= sizeof(sm_mem), "shared"); \
    tipo& nombre = *reinterpret_cast<tipo*>(sm_mem)

static inline float de_mitad(unsigned x) {
    const uint16_t b = (uint16_t)x;
    _Float16 h;
    memcpy(&h, &b, 2);
    return (float)h;
}
static inline float h2f(unsigned x) { return de_mitad(x & 0xffffu); }
static inline unsigned f2h(float x) {
    const _Float16 h = (_Float16)x;
    uint16_t b;
    memcpy(&b, &h, 2);
    return b;
}
static inline void st_si_f32(unsigned p, float* d, float x) { if (p) *d = x; }
static inline void st_si_u16(unsigned p, unsigned short* d, unsigned x) {
    if (p) *d = (unsigned short)x;
}
static inline void st_si_u32x2(unsigned p, unsigned short* d, unsigned x, unsigned y) {
    if (p) *reinterpret_cast<uint2*>(d) = make_uint2(x, y);
}
static inline void st_si_u32x4(unsigned p, unsigned short* d, uint4 x) {
    if (p) *reinterpret_cast<uint4*>(d) = x;
}

enum { CORRE, EN_SHFL, EN_MMA, EN_BARRERA, FIN };
struct Hilo {
    ucontext_t ctx;
    int estado, m;
    float x, *c;
    unsigned a[4], b[2];
};
enum { MAXH = 544, PILA = 1 << 18 };
static Hilo hilos[MAXH];
static ucontext_t planificador;
static int actual, nhilos, orden;
static unsigned azar = 12345;

static void ceder(int e) {
    hilos[actual].estado = e;
    swapcontext(&hilos[actual].ctx, &planificador);
}
static inline float __shfl_xor_sync(unsigned, float v, int m) {
    hilos[actual].x = v;
    hilos[actual].m = m;
    ceder(EN_SHFL);
    return hilos[actual].x;
}
static inline void mma16(float (&c)[4], unsigned a0, unsigned a1, unsigned a2,
                         unsigned a3, unsigned b0, unsigned b1) {
    Hilo& h = hilos[actual];
    h.a[0] = a0; h.a[1] = a1; h.a[2] = a2; h.a[3] = a3; h.b[0] = b0; h.b[1] = b1;
    h.c = c;
    ceder(EN_MMA);
}
static inline void __syncthreads() { ceder(EN_BARRERA); }

static void resolver_shfl(Hilo* w) {
    float x[32];
    for (int t = 0; t < 32; ++t) {
        if (w[t].m != w[0].m) fallo("shfl: mascaras distintas en el warp");
        x[t] = w[t].x;
    }
    for (int t = 0; t < 32; ++t) w[t].x = x[t ^ w[t].m];
}
// m16n8k16 f16 (layout del manual de PTX): carril t, g = t / 4, tq = t % 4.
//   A: a0 = fila g, k (2tq, 2tq+1); a1 = fila g+8, mismos k; a2, a3 = idem con k + 8
//   B: b0 = k (2tq, 2tq+1) de la columna g; b1 = k + 8
//   C: c0, c1 = fila g, columnas 2tq, 2tq+1; c2, c3 = fila g+8
// La suma es el modelo de sk50_emu.mma: en fp64, en el orden de las columnas fisicas
// del llamador (k = 2tq, 2tq+1, 2tq+8, 2tq+9 para tq = 0..3), un redondeo a fp32.
static void resolver_mma(Hilo* w) {
    double A[16][16], B[16][8];
    for (int t = 0; t < 32; ++t) {
        const int g = t >> 2, tq = t & 3;
        for (int i = 0; i < 2; ++i) {
            A[g][2 * tq + i] = de_mitad(w[t].a[0] >> (16 * i));
            A[g + 8][2 * tq + i] = de_mitad(w[t].a[1] >> (16 * i));
            A[g][2 * tq + 8 + i] = de_mitad(w[t].a[2] >> (16 * i));
            A[g + 8][2 * tq + 8 + i] = de_mitad(w[t].a[3] >> (16 * i));
            B[2 * tq + i][g] = de_mitad(w[t].b[0] >> (16 * i));
            B[2 * tq + 8 + i][g] = de_mitad(w[t].b[1] >> (16 * i));
        }
    }
    static const int ks[16] = {0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15};
    for (int t = 0; t < 32; ++t)
        for (int e = 0; e < 4; ++e) {
            const int f = (t >> 2) + 8 * (e >> 1), col = 2 * (t & 3) + (e & 1);
            double s = w[t].c[e];
            for (int i = 0; i < 16; ++i) s += A[f][ks[i]] * B[ks[i]][col];
            w[t].c[e] = (float)s;
        }
}
static void (*cuerpo)();
static void entrada() {
    cuerpo();
    ceder(FIN);
}
static void correr_bloque() {
    static std::vector<char> pilas((size_t)MAXH * PILA);
    static int turno[MAXH];
    const int nw = nhilos / 32;
    for (int i = 0; i < nhilos; ++i) {
        Hilo& h = hilos[i];
        h.estado = CORRE;
        getcontext(&h.ctx);
        h.ctx.uc_stack.ss_sp = &pilas[(size_t)i * PILA];
        h.ctx.uc_stack.ss_size = PILA;
        h.ctx.uc_link = nullptr;
        makecontext(&h.ctx, entrada, 0);
        turno[i] = orden == 1 ? nhilos - 1 - i : i;
    }
    for (;;) {
        if (orden == 2)
            for (int i = nhilos - 1; i > 0; --i) {
                azar = azar * 1664525u + 1013904223u;
                const int j = (azar >> 8) % (unsigned)(i + 1), x = turno[i];
                turno[i] = turno[j];
                turno[j] = x;
            }
        for (int i = 0; i < nhilos; ++i)
            if (hilos[turno[i]].estado == CORRE) {
                actual = turno[i];
                threadIdx.x = actual;
                swapcontext(&planificador, &hilos[actual].ctx);
            }
        int avance = 0, fin = 0, barrera = 0;
        for (int w = 0; w < nw; ++w) {
            Hilo* hw = hilos + 32 * w;
            const int e = hw[0].estado;
            for (int t = 1; t < 32; ++t)
                if (hw[t].estado != e) fallo("el warp no llega junto a la instruccion");
            if (e == EN_BARRERA) { ++barrera; continue; }
            if (e == FIN) { ++fin; continue; }
            if (e == EN_MMA) resolver_mma(hw);
            if (e == EN_SHFL) resolver_shfl(hw);
            for (int t = 0; t < 32; ++t) hw[t].estado = CORRE;
            avance = 1;
        }
        if (fin == nw) return;
        if (barrera == nw) {
            for (int i = 0; i < nhilos; ++i) hilos[i].estado = CORRE;
            avance = 1;
        }
        if (!avance) fallo("barrera a la que no llegan todos los hilos");
    }
}
"""

_PROGRAMA = r"""
static struct {
    float *A_log, *dt_bias, *peso, *y, *gscale, *esc;
    unsigned short *a, *b, *qkv, *z, *h, *cinta;
    int *cu, *sidx, *nacc, *slots, *camino, *padre;
    signed char* q8;
} g;
static void k50() {
    sk50_gdn_decode(g.A_log, g.dt_bias, g.peso, g.a, g.b, g.qkv, g.qkv + 2048,
                    g.qkv + 4096, g.z, 32, 8192, 8192, 8192, 4096, g.h, 32 * 128 * 128,
                    g.cu, g.sidx, g.nacc, g.slots, g.camino, g.padre, g.cinta, g.y);
}
static void k50b() { sk50b_gdn_q8(g.y, g.gscale, g.q8, g.esc); }
// Buffer alineado a 16 bytes y pegado (a menos de 16) a una pagina sin permisos.
static void* reservar(size_t n) {
    const size_t pag = sysconf(_SC_PAGESIZE), n16 = (n + 15) / 16 * 16;
    const size_t tot = (n16 + pag - 1) / pag * pag;
    void* m = mmap(nullptr, tot + 2 * pag, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) fallo("mmap");
    unsigned char* p = (unsigned char*)m;
    mprotect(p, pag, PROT_NONE);
    mprotect(p + pag + tot, pag, PROT_NONE);
    return p + pag + tot - n16;
}
static void* leer(FILE* f, size_t n) {
    void* p = reservar(n);
    if (fread(p, 1, n, f) != n) fallo("entrada corta");
    return p;
}
int main(int, char** argv) {
    int cab[4];
    FILE* f = fopen(argv[1], "rb");
    if (!f || fread(cab, 4, 4, f) != 4) fallo("entrada");
    const size_t N = cab[0], T = cab[1], NB = cab[2], NS = cab[3];
    orden = atoi(argv[3]);
    g.A_log = (float*)leer(f, 4 * HV);
    g.dt_bias = (float*)leer(f, 4 * HV);
    g.peso = (float*)leer(f, 4 * VD);
    g.a = (unsigned short*)leer(f, 2 * T * HV);
    g.b = (unsigned short*)leer(f, 2 * T * HV);
    g.qkv = (unsigned short*)leer(f, 2 * T * 8192);
    g.z = (unsigned short*)leer(f, 2 * T * HV * VD);
    g.h = (unsigned short*)leer(f, 2 * NB * HV * VD * KD);
    g.cu = (int*)leer(f, 4 * (N + 1));
    g.sidx = (int*)leer(f, 4 * N);
    g.nacc = (int*)leer(f, 4 * N);
    g.slots = (int*)leer(f, 4 * N);
    g.camino = (int*)leer(f, 4 * NS * TM);
    g.padre = (int*)leer(f, 4 * T);
    g.cinta = (unsigned short*)leer(f, 2 * NS * TM * FILA);
    g.y = (float*)leer(f, 4 * T * HV * VD);
    g.gscale = (float*)leer(f, 4);
    fclose(f);
    g.q8 = (signed char*)reservar(T * HV * VD);
    g.esc = (float*)reservar(4 * T);
    cuerpo = k50;
    nhilos = 544;
    const int nbl = (int)(H * N);
    for (int i = 0; i < nbl; ++i) {
        int bl = orden == 1 ? nbl - 1 - i : i;
        if (orden == 2) bl = (int)(((size_t)i * 7 + 3) % nbl);     // 7 no divide a 16 N
        blockIdx.x = bl % H;
        blockIdx.y = bl / H;
        memset(sm_mem, 0xFF, sizeof sm_mem);
        correr_bloque();
    }
    cuerpo = k50b;
    nhilos = 256;
    for (size_t i = 0; i < T; ++i) {
        blockIdx.x = orden == 1 ? T - 1 - i : i;
        blockIdx.y = 0;
        correr_bloque();
    }
    f = fopen(argv[2], "wb");
    fwrite(g.h, 2, NB * HV * VD * KD, f);
    fwrite(g.cinta, 2, NS * TM * FILA, f);
    fwrite(g.y, 4, T * HV * VD, f);
    fwrite(g.q8, 1, T * HV * VD, f);
    fwrite(g.esc, 4, T, f);
    fclose(f);
    return 0;
}
"""

_ORDEN_ENTRADA = [
    "A_log", "dt_bias", "peso", "a", "b", "qkv", "z", "h", "cu", "sidx", "nacc",
    "slots", "camino", "padre", "cinta", "y", "gscale",
]  # fmt: skip


def fuente_sin_ptx(nombre):
    """El .cu sin el tramo de asm en linea (si lo tiene)."""
    texto = (CUDA / nombre).read_text()
    cuerpo = re.sub(r"// PTX-INICIO.*?// PTX-FIN\n", "", texto, flags=re.S)
    assert "asm" not in cuerpo and "#include" not in cuerpo
    return cuerpo


@pytest.fixture(scope="module")
def fuente_en_cpu(tmp_path_factory):
    """Ejecutable con el fuente de los dos kernels sobre el emulador de warp."""
    if shutil.which("g++") is None:
        pytest.skip("necesita g++")
    carpeta = tmp_path_factory.mktemp("sk50_cpu")
    partes = [_PRELUDIO, fuente_sin_ptx("sk50_gdn_decode.cu")]
    partes += [fuente_sin_ptx("sk50b_gdn_q8.cu"), _PROGRAMA]
    (carpeta / "sk50_cpu.cpp").write_text("\n".join(partes))
    orden = ["g++", "-std=c++17", "-O1", "-g", "-ffp-contract=off"]
    orden += ["-fsanitize=undefined", "-fno-sanitize-recover=all"]
    orden += ["-o", "sk50_cpu", "sk50_cpu.cpp"]
    r = subprocess.run(orden, cwd=carpeta, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    return carpeta


def correr_fuente(carpeta, lz, gscale, orden):
    """Corre los dos kernels sobre una copia de `lz`. Devuelve h, cinta, y, q8, esc."""
    t, n = lz["a"].shape[0], len(lz["cu"]) - 1
    lz = {**lz, "gscale": np.array([gscale], np.float32)}
    cab = np.array([n, t, lz["h"].shape[0], lz["cinta"].shape[0]], np.int32)
    datos = [cab] + [np.ascontiguousarray(lz[x]) for x in _ORDEN_ENTRADA]
    (carpeta / "entrada.bin").write_bytes(b"".join(x.tobytes() for x in datos))
    r = subprocess.run(
        ["./sk50_cpu", "entrada.bin", "salida.bin", str(orden)],
        cwd=carpeta, capture_output=True, text=True,
    )  # fmt: skip
    assert r.returncode == 0, r.stderr[-2000:]
    crudo = (carpeta / "salida.bin").read_bytes()
    formas = (
        ("h", np.uint16, lz["h"].shape), ("cinta", np.uint16, lz["cinta"].shape),
        ("y", np.float32, lz["y"].shape), ("q8", np.int8, lz["y"].shape),
        ("esc", np.float32, (t,)),
    )  # fmt: skip
    sal, pos = {}, 0
    for nombre, tipo, forma in formas:
        cuenta = int(np.prod(forma))
        sal[nombre] = np.frombuffer(crudo, tipo, cuenta, pos).reshape(forma)
        pos += cuenta * np.dtype(tipo).itemsize
    assert pos == len(crudo)
    return sal


def caso_del_fuente(semilla=20):
    """Un lanzamiento con todo: arbol con cinta, cadena corta, relleno y un token."""
    rng = np.random.default_rng(semilla)
    par = parametros(rng)
    ses = Sesion(par, pedidos=4, rng=rng)
    # un paso previo llena la cinta y deja caminos aceptados distintos por pedido
    previo = entradas(rng, 9 + 3 + 6)
    ses.paso(previo, [0, 9, 12, 12, 18], ARBOL + [-1, 0, 1] + [-1, 0, 0, 2, 2, 4])
    ses.aceptar(0, [0, 2, 5, 6])
    ses.aceptar(1, [0, 1, 2])
    ses.aceptar(3, [0, 2, 4, 5])
    ent = entradas(rng, 9 + 4 + 2 + 1)
    padre = ARBOL + [-1, 0, 0, 2] + [-1, 0] + [-1]
    sidx = np.array([1, 2, 0, 4], np.int32)  # el tercero es de relleno
    return ses.lanzamiento(ent, [0, 9, 13, 15, 16], padre, sidx)


def _copia(lz):
    return {n: (x.copy() if isinstance(x, np.ndarray) else x) for n, x in lz.items()}


@pytest.mark.parametrize("orden", [0, 1, 2])
def test_fuente_de_los_kernels_en_cpu(fuente_en_cpu, orden):
    """Los .cu, con el asm emulado, escriben los bits de la emulacion."""
    lz = caso_del_fuente()
    sal = correr_fuente(fuente_en_cpu, lz, 0.37, orden)
    esp = _copia(lz)
    emular(esp)
    q8, esc = E.gdn_q8(esp["y"], 0.37)
    assert np.array_equal(sal["h"].view(np.float16), esp["h"])
    assert np.array_equal(sal["cinta"], esp["cinta"])
    assert np.array_equal(sal["y"].view(np.uint32), esp["y"].view(np.uint32))
    assert np.array_equal(sal["q8"], q8) and np.array_equal(sal["esc"], esc)
    # y que el caso ejercita lo que dice: escribio estado, cinta e y, y no el relleno
    assert not np.array_equal(esp["h"][[1, 2, 4]], lz["h"][[1, 2, 4]])
    assert np.array_equal(esp["h"][[0, 3]], lz["h"][[0, 3]])
    assert (esp["y"][13:15] == 7.0).all() and np.isfinite(esp["y"]).all()
    assert not np.array_equal(esp["cinta"][1], lz["cinta"][1])
    assert np.array_equal(esp["cinta"][[0, 3, 4]], lz["cinta"][[0, 3, 4]])


def test_fuente_en_cpu_un_pedido_de_un_token(fuente_en_cpu):
    """El caso de siempre (un token aceptado, sin cinta) y una fila sin pedido."""
    rng = np.random.default_rng(21)
    ses = Sesion(parametros(rng), rng=rng)
    lz = ses.lanzamiento(entradas(rng, 2), [1, 2], [-1, -1])
    sal = correr_fuente(fuente_en_cpu, lz, 1.0, 0)
    esp = _copia(lz)
    emular(esp)
    assert np.array_equal(sal["h"].view(np.float16), esp["h"])
    assert np.array_equal(sal["cinta"], esp["cinta"])
    assert np.array_equal(sal["y"].view(np.uint32), esp["y"].view(np.uint32))
    assert (esp["y"][0] == 7.0).all() and not esp["cinta"].any()
    q8, esc = E.gdn_q8(esp["y"], 1.0)
    assert np.array_equal(sal["q8"], q8) and np.array_equal(sal["esc"], esc)
