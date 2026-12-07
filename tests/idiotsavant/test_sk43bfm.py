# SPDX-License-Identifier: Apache-2.0
"""SK-43bfm (router de 1 a 8 filas, VLLM_Q4_ROUTER_M) en la placa.

Que garantiza
-------------
* Bit a bit igual a la emulacion de SK-43bf (sk43bf_emu.py), que es su especificacion:
  logits, los 8 y su orden, topk_w, sorted_ids, expert_ids y npp, con 1 a 8 filas y
  bloque de Marlin 8 y 16; empates al indice menor y fila de ceros; 50 lanzamientos
  seguidos dan lo mismo y dejan el contador en cero; tambien en un grafo CUDA.
* Las mismas salidas que SK-43bf con las mismas entradas.
* ``test_tiempos``: us por llamada en grafo con 16 juegos de pesos del router (fuera de
  la L2), SK-43bfm contra SK-43bf, 1, 2, 4 y 8 filas. Imprime ``sk43m M=m ...``.

    PATH=/usr/local/cuda/bin:$PATH .venv/bin/python -m pytest -q -s \\
        --confcutdir=tests/idiotsavant -p no:cacheprovider \\
        tests/idiotsavant/test_sk43bfm.py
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
COPIAS = 16
_K: dict = {}


def _kernel(nombre):
    if nombre not in _K:
        from vllm.idiotsavant.kernels.ptx_lab import Kernel

        _K[nombre] = Kernel(f"{nombre}.cu", nombre, warps=8)
    return _K[nombre]


def _bf(x):
    u = np.ascontiguousarray(x, np.float32).view(np.uint32)
    return ((u + (((u >> 16) & 1) + 0x7FFF)) >> 16).astype(np.uint16)


def _datos(semilla, m, escala_w=0.04):
    g = np.random.default_rng(semilla)
    x = _bf(g.standard_normal((m, emu.ANCHO)))
    w = _bf(g.standard_normal((emu.EXPERTOS + 1, emu.ANCHO)) * escala_w)
    return x, w


def _t(b):
    return torch.from_numpy(np.ascontiguousarray(b).view(np.int16)).to(DEV)


class _Trabajo:
    def __init__(self, m):
        self.lg = torch.zeros(
            emu.FILAS_MAX * emu.ANCHO_LG, dtype=torch.int32, device=DEV
        )
        self.cuenta = torch.zeros(emu.FILAS_MAX + 1, dtype=torch.int32, device=DEV)
        self.ids = torch.full((m, emu.SLOTS), CENTINELA, dtype=torch.int32, device=DEV)
        self.pesos = torch.full((m, emu.SLOTS), -7.0, dtype=torch.float32, device=DEV)
        self.orden = torch.full(
            (emu.CAP_ORDEN,), CENTINELA, dtype=torch.int32, device=DEV
        )
        self.eid = torch.full((emu.CAP_EID,), CENTINELA, dtype=torch.int32, device=DEV)
        self.npp = torch.full((1,), CENTINELA, dtype=torch.int32, device=DEV)

    def args(self, xt, wt, lb, m):
        return [
            xt,
            emu.ANCHO,
            wt,
            self.lg,
            self.cuenta,
            self.ids,
            self.pesos,
            self.orden,
            self.eid,
            self.npp,
            lb,
            m,
        ]

    def salida(self, lb):
        n = int(self.npp.item())
        return dict(
            lg=self.lg.cpu().numpy().view(np.uint32).reshape(emu.FILAS_MAX, -1),
            cuenta=self.cuenta.cpu().numpy(),
            topk_ids=self.ids.cpu().numpy(),
            topk_w=self.pesos.cpu().numpy(),
            sorted_ids=self.orden.cpu().numpy()[:n],
            cola_orden=self.orden.cpu().numpy()[n:],
            expert_ids=self.eid.cpu().numpy()[: n >> lb],
            cola_eid=self.eid.cpu().numpy()[n >> lb :],
            npp=n,
        )


def lanzar(x, w, lb=3, nombre="sk43bfm_router", veces=1):
    m = x.shape[0]
    xt, wt = _t(x), _t(w)
    tr = _Trabajo(m)
    grilla = (33, 1) if nombre == "sk43bfm_router" else (33, (m + 3) // 4)
    sal = []
    for _ in range(veces):
        _kernel(nombre).lanzar(grilla, tr.args(xt, wt, lb, m), sync=True)
        sal.append(tr.salida(lb))
    return sal


def comparar(sal, ref):
    m = ref.topk_ids.shape[0]
    assert not (sal["lg"][:m, : emu.EXPERTOS + 1] != ref.logits).any(), "logits"
    assert np.array_equal(sal["topk_ids"], ref.topk_ids), "topk_ids"
    assert np.array_equal(sal["topk_w"].view(np.uint32), ref.topk_w.view(np.uint32))
    assert sal["npp"] == ref.npp, ("npp", sal["npp"], ref.npp)
    assert np.array_equal(sal["sorted_ids"], ref.sorted_ids), "sorted_ids"
    assert np.array_equal(sal["expert_ids"], ref.expert_ids), "expert_ids"
    assert (sal["cola_orden"] == CENTINELA).all(), "escribio fuera de [0, npp)"
    assert (sal["cola_eid"] == CENTINELA).all(), "escribio fuera de [0, npp / B)"
    assert not sal["cuenta"].any(), "el contador no quedo en cero"


@pytest.mark.parametrize("lb", [3, 4])
@pytest.mark.parametrize("m", [1, 2, 3, 5, 8])
def test_bit_a_bit(m, lb):
    for semilla in (0, 1, 2):
        x, w = _datos(100 * m + semilla, m)
        comparar(lanzar(x, w, lb)[0], emu.sk43bf_router(x, w, lb))


@pytest.mark.parametrize("m", [1, 4, 8])
def test_igual_a_sk43bf(m):
    x, w = _datos(300 + m, m)
    a = lanzar(x, w, 4)[0]
    b = lanzar(x, w, 4, nombre="sk43bf_router")[0]
    for k in ("topk_ids", "topk_w", "sorted_ids", "expert_ids"):
        assert np.array_equal(a[k], b[k]), k
    assert a["npp"] == b["npp"]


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


def test_lanzamientos_repetidos_y_grafo():
    for m in (1, 8):
        x, w = _datos(9 + m, m)
        ref = emu.sk43bf_router(x, w)
        for sal in lanzar(x, w, veces=50):
            comparar(sal, ref)
        xt, wt = _t(x), _t(w)
        tr = _Trabajo(m)
        args = tr.args(xt, wt, 3, m)
        _kernel("sk43bfm_router").lanzar((33, 1), args, sync=True)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(3):
                _kernel("sk43bfm_router").lanzar((33, 1), args)
        for _ in range(3):
            g.replay()
            torch.cuda.synchronize()
            comparar(tr.salida(3), ref)


def _us(llamadas, veces=20) -> float:
    for f in llamadas:
        f()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for f in llamadas:
            f()
    g.replay()
    torch.cuda.synchronize()
    a = torch.cuda.Event(enable_timing=True)
    b = torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(veces):
        g.replay()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) * 1e3 / (veces * len(llamadas))


def test_tiempos():
    """us por llamada, 16 routers distintos (16 MB, mas que la L2): como en el modelo,
    donde cada capa tiene el suyo."""
    print()
    ws = [_t(_datos(900 + i, 1)[1]) for i in range(COPIAS)]
    for m in (1, 2, 4, 8):
        xt = _t(_datos(950 + m, m)[0])
        tr = _Trabajo(m)
        res = {}
        for nombre, grilla in (
            ("sk43bfm_router", (33, 1)),
            ("sk43bf_router", (33, (m + 3) // 4)),
        ):
            k = _kernel(nombre)
            k.cargar()
            juegos = [tr.args(xt, w, 4, m) for w in ws]
            res[nombre] = _us(
                [lambda a=a, k=k, g=grilla: k.lanzar(g, a) for a in juegos]
            )
        print(
            f"sk43m M={m}: SK-43bfm {res['sk43bfm_router']:.2f} us | SK-43bf "
            f"{res['sk43bf_router']:.2f} us"
        )
