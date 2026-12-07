# SPDX-License-Identifier: Apache-2.0
"""sk71_gdn_verif (GDN de Qwen4 con 1 a 8 filas por pedido, TP=2) en la GPU.

Que garantiza:

- El kernel escribe BIT A BIT lo de `sk71_emu` (salida, estado fp32, estado de la conv
  y cinta): T = 8 en cadena, tres pasos con 0, 7 y 3 borradores aceptados, dos pedidos
  y uno de relleno; T = 1; y un paso en arbol mas el siguiente con el camino aceptado.
  El contador queda en cero.
- Alternando decode de 1 fila por sk70_gdn_decode1 (sobre un estado de la conv de K + 3
  columnas) y verificacion por SK-71, bit a bit contra la emulacion.
- Con el paso [5] (out_proj W4A8), la entrada int8 rotada es bit a bit la de
  sk42bf_had_q8 sobre la salida, y los tiempos de SK-71 con y sin [5] y de SK-42bf.
- Capturado en un grafo CUDA y repetido da lo mismo que suelto.
- Fila de tiempos (eventos CUDA, 200 repeticiones en grafo, un pedido, una capa): SK-70
  con T = 1 (para retirarlo si SK-71 no pierde) y SK-71 con T = 1, 2, 4, 8 contra lo
  de hoy con varias filas (conv spec de Triton, PN122:
  `_k_spec` + cinta, norma de Triton, y el relleno de la salida).

Como correr (con la placa libre; el conftest pide el candado):
    .venv/bin/python -m pytest -q --confcutdir=tests/idiotsavant -p no:cacheprovider \
        tests/idiotsavant/test_sk71.py -s
"""

import ctypes
import os
import sys
import types

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_sk70_emu as b70  # noqa: E402
import test_sk71_emu as b71  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita GPU")

E = b71.E
DEV = "cuda"


def _t(x):
    t = torch.from_numpy(np.ascontiguousarray(x))
    if x.dtype == np.uint16:
        t = t.view(torch.bfloat16)
    return t.to(DEV)


def _np16(t):
    return t.contiguous().view(torch.int16).cpu().numpy().view(np.uint16)


class Placa:
    """Un mundo (estado de la conv en layout SD, estado, cinta) en la GPU."""

    def __init__(self, par, nega, mundo):
        from vllm.idiotsavant.kernels.ptx_lab import Kernel

        cs, st, cinta = mundo
        self.k = Kernel("sk71_gdn_verif.cu", "sk71_gdn_verif", warps=8)
        self.cw = _t(par["cw"])
        self.cs_sd = _t(np.ascontiguousarray(cs.transpose(0, 2, 1)))  # [NB, L, 4096]
        self.st, self.cinta = _t(st), _t(cinta)
        self.nega = _t(nega)
        self.dtb = _t(par["dtb"].astype(np.float32))
        self.nw = _t(par["nw"].astype(np.float32))
        self.o32 = torch.zeros(64, 16, 128, device=DEV)
        self.cnt = torch.zeros(8, 8, dtype=torch.int32, device=DEV)
        self.y = torch.full((64, 16, 128), 7.0, dtype=torch.bfloat16, device=DEV)

    def preparar(self, pedidos, con_padre):
        x = np.concatenate([p[0] for p in pedidos])
        n = len(pedidos)
        cam = np.zeros((n, 8), np.int32)
        pad = np.zeros((n, 8), np.int32)
        for i, (f, _, _, c, p) in enumerate(pedidos):
            cam[i, :len(c)] = c
            pp = list(range(-1, f.shape[0] - 1)) if p is None else p
            pad[i, :len(pp)] = pp
        cu = np.cumsum([0] + [p[0].shape[0] for p in pedidos]).astype(np.int32)
        return dict(
            x=_t(x), cu=_t(cu), n=n, filas=x.shape[0],
            sidx=_t(np.array([p[1] for p in pedidos], np.int32)),
            nacc=_t(np.array([len(p[3]) + 1 for p in pedidos], np.int32)),
            cam=_t(cam),
            pad=_t(pad) if con_padre else ctypes.c_uint64(0),  # NULL: cadena
            slots=_t(np.array([p[2] for p in pedidos], np.int32)))

    def lanzar(self, a, q8=None):
        """``q8 = (signos, q, esc, gscale, cnt2)``: con el paso [5]."""
        cs = self.cs_sd.transpose(-1, -2)
        x = a["x"]
        self.k.lanzar((8, 8, a["n"]), [
            x, x[:, 6144:], x.stride(0), a["cu"], self.cw, cs, cs.stride(0),
            cs.stride(1), cs.stride(2), self.st, self.st.stride(0), a["sidx"], 1,
            a["nacc"], a["cam"], a["pad"], a["slots"], self.cinta,
            self.cinta.stride(0), self.nega, self.dtb, self.nw, self.o32, self.cnt,
            self.y, *(q8 if q8 is not None else (ctypes.c_uint64(0),) * 5)])

    def igual(self, par, nega, mundo, pedidos, con_padre):
        a = self.preparar(pedidos, con_padre)
        self.lanzar(a)
        cs, st, cinta = mundo
        ys = [E.paso(f, par["cw"], cs, st, cinta, b, sl, c, nega, par["dtb"],
                     par["nw"], padre=p) for f, b, sl, c, p in pedidos]
        torch.cuda.synchronize()
        assert np.array_equal(_np16(self.y[:a["filas"]]), np.concatenate(ys))
        assert np.array_equal(_np16(self.cs_sd).transpose(0, 2, 1), cs)
        assert np.array_equal(self.st.cpu().numpy().view(np.uint32), st.view(np.uint32))
        assert np.array_equal(self.cinta.cpu().numpy().view(np.uint32),
                              cinta.view(np.uint32))
        assert not self.cnt.any()


def _mundo(rng, T):
    cs, st = b71._estado(rng, T + 2)
    return cs, st, rng.normal(0, 0.1, (b71.NSL, max(T - 1, 1), E.FILA)).astype(
        np.float32)


def test_cadena_bit_a_bit_con_la_emulacion():
    rng = np.random.default_rng(90)
    par, nega = b71._par(rng)
    T = 8
    mundo = _mundo(rng, T)
    p = Placa(par, nega, mundo)
    camino = {1: [], 3: [1, 2, 3]}
    for a in (0, 7, 3):
        pedidos = [(b70.fila(rng, T), 1, 2, camino[1], None),
                   (b70.fila(rng, T), 0, 1, [], None),
                   (b70.fila(rng, T), 3, 0, camino[3], None)]
        p.igual(par, nega, mundo, pedidos, False)
        camino = {1: list(range(1, a + 1)), 3: list(range(1, (a + 2) % T))}


def test_una_fila_bit_a_bit():
    rng = np.random.default_rng(91)
    par, nega = b71._par(rng)
    mundo = _mundo(rng, 1)
    p = Placa(par, nega, mundo)
    for _ in range(2):
        p.igual(par, nega, mundo, [(b70.fila(rng, 1), b, 0, [], None)
                                   for b in (2, 0, 1)], False)


def test_arbol_bit_a_bit_con_la_emulacion():
    rng = np.random.default_rng(92)
    par, nega = b71._par(rng)
    A = b71.ARBOL
    T = len(A)
    mundo = _mundo(rng, T)
    p = Placa(par, nega, mundo)
    p.igual(par, nega, mundo, [(b70.fila(rng, T), 2, 1, [], A)], True)
    p.igual(par, nega, mundo, [(b70.fila(rng, T), 2, 1,
                                b71._camino_hasta(A, 7)[1:], A)], True)


def test_alternar_decode_por_sk70_y_verificacion_por_sk71():
    """Lo que despacha --gdn-sk71: T = 1 por sk70_gdn_decode1 sobre las columnas 0..2
    del estado de la conv de K + 3 columnas, T = 8 por sk71_gdn_verif; bit a bit contra
    la emulacion (decode tras verificacion sin aceptados, como exige el despacho)."""
    from vllm.idiotsavant.kernels.ptx_lab import Kernel

    rng = np.random.default_rng(94)
    par, nega = b71._par(rng)
    T = 8
    mundo = _mundo(rng, T)
    p = Placa(par, nega, mundo)
    k70 = Kernel("sk70_gdn_decode1.cu", "sk70_gdn_decode1", warps=8)
    o32 = torch.zeros(16, 16, 128, device=DEV)
    cnt = torch.zeros(16, 8, dtype=torch.int32, device=DEV)
    cs_e, st_e, cinta_e = mundo
    camino = []
    for a in b71.ALTERNADO:
        if a is not None:
            p.igual(par, nega, mundo, [(b70.fila(rng, T), 1, 2, camino, None)], False)
            camino = list(range(1, 1 + a))
            continue
        x_np = b70.fila(rng, 1)
        x = _t(x_np)
        cs = p.cs_sd.transpose(-1, -2)
        k70.lanzar((8, 8, 1), [
            x, x[:, 6144:], x.stride(0), p.cw, cs, cs.stride(0), cs.stride(1),
            cs.stride(2), p.st, p.st.stride(0), _t(np.array([1], np.int32)), p.nega,
            p.dtb, p.nw, o32, cnt, p.y])
        v = cs_e[:, :, :3].copy()
        y = E.E.gdn_decode1(x_np, x_np[:, 6144:], par["cw"], v, st_e,
                            np.array([1], np.int32), nega, par["dtb"], par["nw"])
        cs_e[:, :, :3] = v
        torch.cuda.synchronize()
        assert np.array_equal(_np16(p.y[:1]), y)
        assert np.array_equal(_np16(p.cs_sd).transpose(0, 2, 1), cs_e)
        assert np.array_equal(p.st.cpu().numpy().view(np.uint32), st_e.view(np.uint32))


def test_q8_igual_a_sk42bf_y_tiempos():
    """[5]: la entrada int8 de out_proj que escribe SK-71 es bit a bit la de
    sk42bf_had_q8 lanzado sobre su salida y; tiempos de SK-71 con y sin [5] y de
    SK-42bf, T = 8 y T = 1."""
    from vllm.idiotsavant.kernels.ptx_lab import Kernel

    rng = np.random.default_rng(96)
    par, nega = b71._par(rng)
    k42 = Kernel("sk42bf_had_q8.cu", "sk42bf_had_q8", warps=8)
    signos = _t(rng.choice([-1, 1], 2048).astype(np.int32))
    gscale = _t(np.array([0.37], np.float32))
    s = torch.cuda.Stream()
    lineas = []
    for T in (1, 8):
        mundo = _mundo(rng, T)
        p = Placa(par, nega, mundo)
        a = p.preparar([(b70.fila(rng, T), 1, 0, [], None)], False)
        q = torch.zeros(64, 2048, dtype=torch.int8, device=DEV)
        esc = torch.zeros(64, device=DEV)
        cnt2 = torch.zeros(8, dtype=torch.int32, device=DEV)
        extra = (signos, q, esc, gscale, cnt2)
        p.lanzar(a, extra)
        q42 = torch.zeros(T, 2048, dtype=torch.int8, device=DEV)
        e42 = torch.zeros(T, 1, device=DEV)
        y = p.y[:T].reshape(T, 2048)
        k42.lanzar((T, 1), [y, signos, q42, e42, gscale, y.stride(0)])
        torch.cuda.synchronize()
        assert torch.equal(q[:T], q42) and torch.equal(esc[:T], e42[:, 0])
        assert not cnt2.any()
        graficos = {}
        for nombre, fn in (("sk71", lambda: p.lanzar(a)),
                           ("sk71+[5]", lambda: p.lanzar(a, extra)),
                           ("sk42bf", lambda: k42.lanzar(
                               (T, 1), [y, signos, q42, e42, gscale, y.stride(0)]))):
            with torch.cuda.stream(s):
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=s):
                    fn()
            graficos[nombre] = _medir(g)
        lineas.append(f"  T={T}: " + ", ".join(f"{k} {v:.2f}" for k, v in
                                               graficos.items()))
    print("\nus por lanzamiento (grafo, 200 reps):")
    print("\n".join(lineas))


def _triton_hoy(par, capa, cs_sd, st, x, cu, sidx, nacc, slots, sal):
    """Lo de hoy con varias filas: conv spec de Triton, PN122 (_k_spec y la cinta) y la
    norma de Triton, con el relleno de la salida."""
    from vllm.idiotsavant import gdn_cinta
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
    from vllm.third_party.flash_linear_attention.ops.layernorm_guard import (
        layer_norm_fwd,
    )

    T = x.shape[0]
    sal.zero_()
    qkv = causal_conv1d_update(
        x[:, :4096], cs_sd.transpose(-1, -2), par["cw_t"], None, "silu",
        conv_state_indices=sidx, num_accepted_tokens=nacc, query_start_loc=cu,
        max_query_len=T, validate_data=False)
    q = qkv[:, :1024].reshape(1, T, 8, 128)
    k = qkv[:, 1024:2048].reshape(1, T, 8, 128)
    v = qkv[:, 2048:].reshape(1, T, 16, 128)
    gdn_cinta.spec_update(capa, par["a_log_t"], x[:, 6160:6176], x[:, 6144:6160],
                          par["dtb_t"], q, k, v, st, cu, sidx, nacc, slots,
                          o_dest=sal.unsqueeze(0))
    s2 = sal.reshape(-1, 128)
    layer_norm_fwd(s2, par["nw_t"], None, 1e-6, z=x[:, 4096:6144].reshape(-1, 128),
                   out=s2, group_size=128, norm_before_gate=True, is_rms_norm=True,
                   activation="sigmoid")


def _medir(grafo, reps=200):
    a, b = torch.cuda.Event(True), torch.cuda.Event(True)
    grafo.replay()
    a.record()
    for _ in range(reps):
        grafo.replay()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) * 1000 / reps


def test_grafo_y_tiempos(monkeypatch):
    from vllm.idiotsavant import gdn_cinta

    monkeypatch.setattr(gdn_cinta, "_ARBOL", False)  # sin servidor no hay opciones
    rng = np.random.default_rng(93)
    par, nega = b71._par(rng)
    par["cw_t"] = _t(par["cw"])
    par["a_log_t"] = _t(par["a_log"])
    par["dtb_t"] = _t(par["dtb"]).bfloat16()
    par["nw_t"] = _t(par["nw"]).bfloat16()
    s = torch.cuda.Stream()
    filas = []
    for T in (1, 2, 4, 8):
        mundo = _mundo(rng, T)
        p = Placa(par, nega, mundo)
        a = p.preparar([(b70.fila(rng, T), 1, 0, list(range(1, T // 2 + 1)), None)],
                       False)
        p.k.cargar()
        cs0, st0, ci0 = p.cs_sd.clone(), p.st.clone(), p.cinta.clone()
        p.lanzar(a)
        suelto = (p.y.clone(), p.st.clone(), p.cinta.clone())
        p.cs_sd.copy_(cs0)
        p.st.copy_(st0)
        p.cinta.copy_(ci0)
        with torch.cuda.stream(s):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s):
                p.lanzar(a)
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(p.y, suelto[0]) and torch.equal(p.st, suelto[1])
        assert torch.equal(p.cinta, suelto[2]) and not p.cnt.any()
        t71 = _medir(g)
        # lo de hoy (con T = 1 no hay especulacion: la fila es solo de referencia)
        capa = types.SimpleNamespace(prefix="model.layers.3.linear_attn",
                                     _g122_cinta=torch.zeros(4, max(T - 1, 1), 8 * 128
                                                             + 16 * 128 + 32,
                                                             device=DEV))
        st_h = p.st.clone()
        sal = torch.zeros(T, 16, 128, dtype=torch.bfloat16, device=DEV)
        args = (par, capa, p.cs_sd.clone(), st_h, a["x"], a["cu"], a["sidx"],
                a["nacc"], a["slots"], sal)
        _triton_hoy(*args)  # compila
        g2 = torch.cuda.CUDAGraph()
        with torch.cuda.stream(s):
            with torch.cuda.graph(g2, stream=s):
                _triton_hoy(*args)
        filas.append((T, t71, _medir(g2)))
        if T == 1:
            t70 = _tiempo_sk70(par, nega, p, a, s)
    print("\nus por paso de una capa, un pedido (grafo, 200 reps):")
    print(f"  T=1: sk70 {t70:.2f} (para decidir si SK-70 se retira)")
    for T, t71, th in filas:
        print(f"  T={T}: sk71 {t71:.2f}  hoy (conv spec + PN122 + norma + relleno) "
              f"{th:.2f}")


def _tiempo_sk70(par, nega, p, a, s):
    """SK-70 sobre el mismo pedido de 1 fila (sus buffers propios)."""
    from vllm.idiotsavant.kernels.ptx_lab import Kernel

    k = Kernel("sk70_gdn_decode1.cu", "sk70_gdn_decode1", warps=8)
    k.cargar()
    o32 = torch.zeros(16, 16, 128, device=DEV)
    cnt = torch.zeros(16, 8, dtype=torch.int32, device=DEV)
    cs = p.cs_sd.transpose(-1, -2)
    x = a["x"]
    args = [x, x[:, 6144:], x.stride(0), p.cw, cs, cs.stride(0), cs.stride(1),
            cs.stride(2), p.st, p.st.stride(0), a["sidx"], p.nega, p.dtb, p.nw, o32,
            cnt, p.y]
    with torch.cuda.stream(s):
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            k.lanzar((8, 8, 1), args)
    return _medir(g)
