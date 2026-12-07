# SPDX-License-Identifier: Apache-2.0
"""SK-81 (lectura de la HC con entrada entera, receta w8a8h16, de 1 a 16 filas en
lanzamientos comunes, sin barreras) en la placa contra su emulacion, sus recursos y sus
tiempos.

Que garantiza
-------------
* ho, xn, la entrada y las 4 columnas de inject de z son bit a bit los de
  ``tools/idiotsavant/qwen4_looped/sk81_emu.py`` con T = 1, 2, 3, 8, 9 y 16 filas, con
  y sin escritura pendiente, con down/inject de 272 filas (C = 260) y con el mezclador
  final (256), con a int16 en el prologo de up o aparte (sk81_a16).
* ``rep`` (el repeat de la primera lectura, adentro) da bit a bit lo de h repetida.
* ptxas no derrama en ninguna entrada.
* ``test_sk81_tiempos``: frio/tibio contra SK-55 (T=1, la receta w8fh que sirve hoy) y
  el camino bf16 (SK-40bbf + cuBLAS + SK-41bfm/compuerta), 1, 2, 4, 8 y 16 filas.
  Imprime ``lectura_i8 filas T KERNEL frio X us tibio Y us``.
* ``test_ablacion_por_partes``: el piso y cada lanzamiento solo.

    .venv/bin/python -m pytest -q -s --confcutdir=tests/idiotsavant -p no:cacheprovider \\
        tests/idiotsavant/test_sk81.py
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
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import sk81_emu as emu  # noqa: E402
import test_sk53 as base  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita GPU")

DEV = "cuda"
HS, HC, RANGO, EPS = 2048, 4, 256, 1e-6


def _pe(pw):
    from vllm.idiotsavant import hc_int8_q4 as h8

    pe = {k: v.cpu().numpy() for k, v in pw.items()}
    pe["sg_d"] = h8.signos(HC * HS).numpy()
    pe["sg_u"] = h8.signos(RANGO).numpy()
    return pe


def _comparar(sal, d, pw, filas_wd):
    ho, xn, ent, zi = sal
    ho_r, xn_r, ent_r, z_r = emu.lectura(d["h"], d["y"], d["iny"], d["w"], _pe(pw), EPS)
    base._bit_a_bit(base._np(ho), ho_r, "ho")
    base._bit_a_bit(base._np(xn), xn_r, "xn")
    base._bit_a_bit(base._np(ent), ent_r, "entrada")
    if filas_wd == 272:
        base._bit_a_bit(base._np(zi), z_r[:, RANGO : RANGO + HC], "z de inject")
    else:
        assert zi is None


def _datos_t(T, filas_wd, semilla, pendiente):
    d = base._datos(T, filas_wd, semilla)
    if not pendiente:
        d["y"] = np.zeros_like(d["y"])
        d["iny"] = np.zeros_like(d["iny"])
    return d


@pytest.mark.parametrize("filas_wd", [272, 256])
@pytest.mark.parametrize("pendiente", [True, False])
@pytest.mark.parametrize("T", [1, 2, 3, 8, 9, 16])
@pytest.mark.parametrize("pro", [True, False])
def test_sk81_bit_a_bit(T, pendiente, filas_wd, pro):
    """pro: a int16 en el prologo de up (cada bloque) o en sk81_a16 (una vez por fila)."""
    from vllm.idiotsavant import hc_int8_q4 as h8

    d = _datos_t(T, filas_wd, 8100 + T + filas_wd + pendiente, pendiente)
    pw = base._convertir(d)
    t = {k: base._t(v) for k, v in d.items()}
    sal = h8.lectura_cuda81(
        t["h"], t["y"] if pendiente else None, t["iny"] if pendiente else None,
        t["w"], pw["qd"], pw["sd"], pw["qu"], pw["su"], EPS, pro=pro)
    torch.cuda.synchronize()
    _comparar(sal, d, pw, filas_wd)


def test_sk81_rep():
    from vllm.idiotsavant import hc_int8_q4 as h8

    d = _datos_t(8, 272, 8181, True)
    d["h"] = np.tile(d["h"][:, :HS], (1, HC))
    pw = base._convertir(d)
    t = {k: base._t(v) for k, v in d.items()}
    sal = h8.lectura_cuda81(t["h"][:, :HS].contiguous(), t["y"], t["iny"], t["w"],
                            pw["qd"], pw["sd"], pw["qu"], pw["su"], EPS, rep=True)
    torch.cuda.synchronize()
    _comparar(sal, d, pw, 272)


def test_sk81_recursos():
    from vllm.idiotsavant import hc_int8_q4 as h8
    from vllm.idiotsavant.kernels.ptx_lab import Kernel

    for e in h8._ENTRADAS81:
        r = Kernel("sk81_hc_lectura_a8_filas.cu", e, warps=8).recursos()
        print(f"\n{e}: {r}")
        assert r["derrame_st"] == 0 and r["derrame_ld"] == 0 and r["stack"] == 0, r


def test_sk81_tiempos():
    from vllm.idiotsavant import hc_int8_q4 as h8

    g = torch.Generator(device=DEV).manual_seed(81)
    pesos = []
    for _ in range(base.NU):
        wd = (torch.randn((272, HC * HS), generator=g, device=DEV) * 0.01).bfloat16()
        up = (torch.randn((HC * HS, RANGO), generator=g, device=DEV) * 0.05).bfloat16()
        c = h8.convertir(wd, up)
        c.update(wd=wd, up=up,
                 w=(torch.randn(HC * HS, generator=g, device=DEV) * 0.05).bfloat16())
        pesos.append(c)
    dev = torch.device(DEV, torch.cuda.current_device())
    h8.signos_placa(dev)
    print()
    for T in (1, 2, 4, 8, 16):
        h = torch.randn((T, HC * HS), generator=g, device=DEV).bfloat16()
        y = torch.randn((T, HS), generator=g, device=DEV).bfloat16()
        iny = torch.randn((T, HC), generator=g, device=DEV).bfloat16()

        def sk81(p):
            h8.lectura_cuda81(h, y, iny, p["w"], p["qd"], p["sd"], p["qu"], p["su"], EPS)

        def hoy(p):
            h8.lectura_op_cuda(h, y, iny, p["w"], p["wd"], p["up"], p["qd"], p["sd"],
                               p["qu"], p["su"], EPS)

        otros = (("SK-55" if T == 1 else "bf16-SK-40bbf+cuBLAS", hoy),)
        for nombre, f in (("SK-81", sk81),) + otros:
            frio = base._us([lambda p=p, f=f: f(p) for p in pesos])
            tibio = base._us([lambda f=f: f(pesos[0])] * base.NU)
            print(f"lectura_i8 filas {T} {nombre} frio {frio:.2f} us tibio {tibio:.2f} us")


def test_ablacion_por_partes():
    """Medida por partes (frio: cada llamada con otros pesos). SK-81 por lanzamiento con
    T = 1, 2, 4, 8 y 16 (cada uno solo: el resultado no vale); el piso: leer los pesos int8 una vez
    (qd 272 x 8192 + qu 8192 x 256) y un lanzamiento vacio. Imprime ``ablacion ...``."""
    from vllm.idiotsavant import hc_int8_q4 as h8
    from vllm.idiotsavant import hc_q4

    g = torch.Generator(device=DEV).manual_seed(82)
    pesos = []
    for _ in range(base.NU):
        wd = (torch.randn((272, HC * HS), generator=g, device=DEV) * 0.01).bfloat16()
        up = (torch.randn((HC * HS, RANGO), generator=g, device=DEV) * 0.05).bfloat16()
        c = h8.convertir(wd, up)
        c["w"] = (torch.randn(HC * HS, generator=g, device=DEV) * 0.05).bfloat16()
        # qd y qu juntos, para el piso
        c["todo"] = torch.cat([c["qd"].view(-1), c["qu"].view(-1)]).contiguous()
        pesos.append(c)
    dev = torch.device(DEV, torch.cuda.current_device())
    h8.signos_placa(dev)
    hc_q4._cero(dev)
    print()
    cu = "sk81_hc_lectura_a8_filas.cu"

    def us(f):
        return (base._us([lambda p=p: f(p) for p in pesos]),
                base._us([lambda: f(pesos[0])] * base.NU))

    out = torch.zeros(1024, dtype=torch.int32, device=DEV)
    kp = hc_q4._kernel(cu, "sk81_piso", 8)
    n16 = pesos[0]["todo"].numel() // 16
    for nombre, f in (
        ("piso lanzamiento vacio", lambda p: kp.lanzar((1, 1), [p["todo"], out, 0])),
        (f"piso leer {pesos[0]['todo'].numel()} B 164 bloques",
         lambda p: kp.lanzar((164, 1), [p["todo"], out, n16])),
        (f"piso leer {pesos[0]['todo'].numel()} B 328 bloques",
         lambda p: kp.lanzar((328, 1), [p["todo"], out, n16])),
    ):
        fr, ti = us(f)
        print(f"ablacion {nombre} frio {fr:.2f} us tibio {ti:.2f} us")

    fases81 = {"entero": ((0, 1, 2), None), "entero a16 en up": ((0, 1, 2), True),
               "entero a16 aparte": ((0, 1, 2), False), "solo norma": ((0,), None),
               "solo down": ((1,), None), "solo up con a16 en up": ((2,), True),
               "solo a16 aparte + up": ((2,), False)}
    for T in (1, 2, 4, 8, 16):
        h = torch.randn((T, HC * HS), generator=g, device=DEV).bfloat16()
        y = torch.randn((T, HS), generator=g, device=DEV).bfloat16()
        iny = torch.randn((T, HC), generator=g, device=DEV).bfloat16()
        for nombre, (fases, pro) in fases81.items():
            def f(p, fases=fases, pro=pro):
                h8.lectura_cuda81(h, y, iny, p["w"], p["qd"], p["sd"], p["qu"], p["su"],
                                  EPS, fases=fases, pro=pro)

            fr, ti = us(f)
            print(f"ablacion SK-81 T={T} {nombre} frio {fr:.2f} us tibio {ti:.2f} us")
