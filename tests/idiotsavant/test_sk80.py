# SPDX-License-Identifier: Apache-2.0
"""SK-80 (lectura de la HC de 1 fila con entrada entera, receta w8a8h16) en la placa
contra su emulacion, sus recursos y sus tiempos.

Que garantiza
-------------
* ho, xn, la entrada y las 4 columnas de inject de z son bit a bit los de
  ``tools/idiotsavant/qwen4_looped/sk80_emu.py``, con y sin escritura pendiente, con
  down/inject de 272 filas (C = 260) y con el mezclador final (256), y sin error.
* ``rep`` (el repeat de la primera lectura, adentro) da bit a bit lo de h repetida.
* Con la barrera inalcanzable (-DMETA80=1) no se cuelga: marca el error, avisa por la
  palabra fijada del host y da lo mismo por el camino sin barrera.
* ptxas no derrama y los 128 bloques entran a la vez.
* SK-81 (1 a 16 filas en un lanzamiento persistente): bit a bit contra la misma
  emulacion con T filas, con y sin pendiente, 272 y 256 filas de down, y con rep; con la
  barrera inalcanzable cada bloque hace todo solo y da lo mismo; sin derrame y los 128
  bloques a la vez. ``test_sk81_tiempos``: frio/tibio contra el camino bf16 de hoy
  (SK-40bbf + cuBLAS + SK-41bfm/compuerta), 1, 2, 4, 8 y 16 filas.
* ``test_sk80_tiempos``: us por lectura en frio y en tibio de SK-80 contra SK-55 y
  SK-53 + SK-54. Imprime ``lectura_i8 filas 1 KERNEL frio X us tibio Y us``.

    .venv/bin/python -m pytest -q -s --confcutdir=tests/idiotsavant -p no:cacheprovider \\
        tests/idiotsavant/test_sk80.py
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

import sk80_emu as emu  # noqa: E402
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


def _correr(d, pendiente, defs=(), rep=False):
    from vllm.idiotsavant import hc_int8_q4 as h8

    pw = base._convertir(d)
    t = {k: base._t(v) for k, v in d.items()}
    h = t["h"][:, :HS].contiguous() if rep else t["h"]
    k, _, err, _, _ = h8._sk80_placa(t["h"].device, defs)
    err.zero_()
    sal = h8.lectura_cuda80(
        h, t["y"] if pendiente else None, t["iny"] if pendiente else None,
        t["w"], pw["qd"], pw["sd"], pw["qu"], pw["su"], EPS, defs=defs, rep=rep,
    )
    torch.cuda.synchronize()
    return sal, int(err.item()), pw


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


def _datos(filas_wd, semilla, pendiente):
    d = base._datos(1, filas_wd, semilla)
    if not pendiente:
        d["y"] = np.zeros_like(d["y"])
        d["iny"] = np.zeros_like(d["iny"])
    return d


@pytest.mark.parametrize("filas_wd", [272, 256])
@pytest.mark.parametrize("pendiente", [True, False])
def test_sk80_bit_a_bit(pendiente, filas_wd):
    d = _datos(filas_wd, 8000 + filas_wd + pendiente, pendiente)
    sal, err, pw = _correr(d, pendiente)
    assert err == 0
    _comparar(sal, d, pw, filas_wd)


def test_sk80_rep():
    d = _datos(272, 8001, False)
    d["h"] = np.tile(d["h"][:, :HS], (1, HC))
    sal, err, pw = _correr(d, False, rep=True)
    assert err == 0
    _comparar(sal, d, pw, 272)


def test_sk80_tope_marca_error_y_avisa():
    """Meta inalcanzable: marca el error, pone el aviso del host en 1 (lo ve
    mirar_aviso sin sincronizar) y da lo mismo por el camino sin barrera."""
    from vllm.idiotsavant import hc_int8_q4 as h8

    defs = ("-DMETA80=1", "-DTOPE80_NS=20000ull")
    d = _datos(272, 8002, True)
    sal, err, pw = _correr(d, True, defs=defs)
    assert err & 1
    _comparar(sal, d, pw, 272)
    dev = torch.device(DEV, torch.cuda.current_device())
    aviso = h8._sk80_placa(dev, defs)[4]
    assert int(aviso[0]) == 1 and h8.mirar_aviso("prueba", aviso)
    aviso.zero_()


def test_sk80_recursos_y_coresidencia():
    from vllm.idiotsavant import hc_int8_q4 as h8
    from vllm.idiotsavant.kernels.ptx_lab import Kernel

    r = Kernel("sk80_hc_lectura_a8.cu", "sk80_hc_lectura_a8", warps=8).recursos()
    assert r["derrame_st"] == 0 and r["derrame_ld"] == 0 and r["stack"] == 0, r
    dev = torch.device(DEV, torch.cuda.current_device())
    _, _, _, lugares, _ = h8._sk80_placa(dev)
    print(f"\nsk80: {r}; {lugares} lugares para {h8.BLOQUES_SK55} bloques")
    assert lugares >= h8.BLOQUES_SK55


def test_sk80_tiempos():
    from vllm.idiotsavant import hc_int8_q4 as h8
    from vllm.idiotsavant import hc_q4

    g = torch.Generator(device=DEV).manual_seed(80)
    pesos = []
    for _ in range(base.NU):
        wd = (torch.randn((272, HC * HS), generator=g, device=DEV) * 0.01).bfloat16()
        up = (torch.randn((HC * HS, RANGO), generator=g, device=DEV) * 0.05).bfloat16()
        c = h8.convertir(wd, up)
        c["w"] = (torch.randn(HC * HS, generator=g, device=DEV) * 0.05).bfloat16()
        pesos.append(c)
    dev = torch.device(DEV, torch.cuda.current_device())
    sg_d, sg_u = h8.signos_placa(dev)
    hc_q4._cero(dev)
    h = torch.randn((1, HC * HS), generator=g, device=DEV).bfloat16()
    y = torch.randn((1, HS), generator=g, device=DEV).bfloat16()
    iny = torch.randn((1, 272), generator=g, device=DEV).bfloat16()[:, 256:260]
    ho, xn = torch.empty_like(h), torch.empty_like(h)
    ent = torch.empty((1, HS), dtype=torch.bfloat16, device=DEV)
    zi = torch.empty((1, HC), dtype=torch.bfloat16, device=DEV)
    pp = torch.empty((1, HC, h8.COL_PASO), dtype=torch.float32, device=DEV)
    p80 = torch.empty(HC * h8.COL_PASO + HC, dtype=torch.int32, device=DEV)
    k55, c55, e55, _ = h8._sk55_placa(dev)
    k80, c80, e80, _, a80 = h8._sk80_placa(dev)

    def dos(p):
        h8.lectura_cuda(h, y, iny, p["w"], p["qd"], p["sd"], p["qu"], p["su"], EPS)

    def sk55(p):
        k55.lanzar((h8.BLOQUES_SK55, 1),
                   [h, ho, xn, y, iny, p["w"], p["qd"], sg_d, pp, p["sd"], p["qu"],
                    p["su"], sg_u, ent, zi, c55, e55, 1, 260, EPS])

    def sk80(p):
        k80.lanzar((h8.BLOQUES_SK55, 1),
                   [h, ho, xn, y, iny, p["w"], p["qd"], sg_d, p80, p["sd"], p["qu"],
                    p["su"], sg_u, ent, zi, c80, e80, a80, 1, 260, EPS, 0])

    print()
    for nombre, f in (("SK-53+SK-54", dos), ("SK-55", sk55), ("SK-80", sk80)):
        frio = base._us([lambda p=p, f=f: f(p) for p in pesos])
        tibio = base._us([lambda f=f: f(pesos[0])] * base.NU)
        print(f"lectura_i8 filas 1 {nombre} frio {frio:.2f} us tibio {tibio:.2f} us")
    torch.cuda.synchronize()
    assert int(e55.item()) == 0 and int(e80.item()) == 0


def _datos_t(T, filas_wd, semilla, pendiente):
    d = base._datos(T, filas_wd, semilla)
    if not pendiente:
        d["y"] = np.zeros_like(d["y"])
        d["iny"] = np.zeros_like(d["iny"])
    return d


@pytest.mark.parametrize("filas_wd", [272, 256])
@pytest.mark.parametrize("pendiente", [True, False])
@pytest.mark.parametrize("T", [1, 2, 3, 8, 9, 16])
def test_sk81_bit_a_bit(T, pendiente, filas_wd):
    from vllm.idiotsavant import hc_int8_q4 as h8

    d = _datos_t(T, filas_wd, 8100 + T + filas_wd + pendiente, pendiente)
    pw = base._convertir(d)
    t = {k: base._t(v) for k, v in d.items()}
    _, _, err, _, _ = h8._sk80_placa(t["h"].device, (), "SK-81")
    sal = h8.lectura_cuda81(
        t["h"], t["y"] if pendiente else None, t["iny"] if pendiente else None,
        t["w"], pw["qd"], pw["sd"], pw["qu"], pw["su"], EPS)
    torch.cuda.synchronize()
    assert int(err.item()) == 0
    _comparar(sal, d, pw, filas_wd)


@pytest.mark.parametrize("T", [1, 8])
def test_sk81_tope_marca_error_y_da_lo_mismo(T):
    """Meta inalcanzable (-DMETA81=1): cada bloque llega al tope, hace todo solo y da lo
    mismo bit a bit; el error queda marcado y el aviso del host en 1."""
    from vllm.idiotsavant import hc_int8_q4 as h8

    defs = ("-DMETA81=1", "-DTOPE81_NS=20000ull")
    d = _datos_t(T, 272, 8200 + T, True)
    pw = base._convertir(d)
    t = {k: base._t(v) for k, v in d.items()}
    _, _, err, _, aviso = h8._sk80_placa(t["h"].device, defs, "SK-81")
    err.zero_()
    sal = h8.lectura_cuda81(t["h"], t["y"], t["iny"], t["w"], pw["qd"], pw["sd"], pw["qu"],
                            pw["su"], EPS, defs=defs)
    torch.cuda.synchronize()
    assert int(err.item()) & 1 and int(aviso[0]) == 1
    _comparar(sal, d, pw, 272)
    aviso.zero_()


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


def test_sk81_recursos_y_coresidencia():
    from vllm.idiotsavant import hc_int8_q4 as h8
    from vllm.idiotsavant.kernels.ptx_lab import Kernel

    r = Kernel("sk81_hc_lectura_a8_filas.cu", "sk81_hc_lectura_a8", warps=8).recursos()
    dev = torch.device(DEV, torch.cuda.current_device())
    _, _, _, lugares, _ = h8._sk80_placa(dev, (), "SK-81")
    print(f"\nsk81: {r}; {lugares} lugares para {h8.BLOQUES_SK55} bloques")
    assert r["derrame_st"] == 0 and r["derrame_ld"] == 0 and r["stack"] == 0, r
    assert lugares >= h8.BLOQUES_SK55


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

        for nombre, f in (("SK-81", sk81),
                          ("SK-55" if T == 1 else "bf16-SK-40bbf+cuBLAS", hoy)):
            frio = base._us([lambda p=p, f=f: f(p) for p in pesos])
            tibio = base._us([lambda f=f: f(pesos[0])] * base.NU)
            print(f"lectura_i8 filas {T} {nombre} frio {frio:.2f} us tibio {tibio:.2f} us")


def test_ablacion_por_partes():
    """Medida por partes (frio: cada llamada con otros pesos). SK-81 por fase (builds
    -DABL81=N) con T = 1, 2, 8 y 16; SK-80 por fase (builds -DABL80=N); el piso: leer los pesos int8 una vez
    (qd 272 x 8192 + qu 8192 x 256) y un lanzamiento vacio. Imprime ``ablacion ...``."""
    import ctypes  # noqa: F401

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
    sg_d, sg_u = h8.signos_placa(dev)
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

    nombres81 = {0: "entero", 1: "solo las 3 barreras", 2: "grilla vacia", 3: "sin B",
                 4: "sin A1", 5: "sin A2 (down)", 6: "sin B0"}
    for T in (1, 2, 8, 16):
        h = torch.randn((T, HC * HS), generator=g, device=DEV).bfloat16()
        y = torch.randn((T, HS), generator=g, device=DEV).bfloat16()
        iny = torch.randn((T, HC), generator=g, device=DEV).bfloat16()
        for abl, nombre in nombres81.items():
            defs = () if abl == 0 else (f"-DABL81={abl}",)
            e = h8._sk80_placa(dev, defs, "SK-81")[2]
            e.zero_()

            def f(p, defs=defs):
                h8.lectura_cuda81(h, y, iny, p["w"], p["qd"], p["sd"], p["qu"], p["su"],
                                  EPS, defs=defs)

            fr, ti = us(f)
            torch.cuda.synchronize()
            print(f"ablacion SK-81 T={T} {nombre} frio {fr:.2f} us tibio {ti:.2f} us "
                  f"error {int(e.item())}")

    h = torch.randn((1, HC * HS), generator=g, device=DEV).bfloat16()
    y = torch.randn((1, HS), generator=g, device=DEV).bfloat16()
    iny = torch.randn((1, HC), generator=g, device=DEV).bfloat16()
    ho, xn = torch.empty_like(h), torch.empty_like(h)
    ent = torch.empty((1, HS), dtype=torch.bfloat16, device=DEV)
    zi = torch.empty((1, HC), dtype=torch.bfloat16, device=DEV)
    p80 = torch.zeros(HC * h8.COL_PASO + HC, dtype=torch.int32, device=DEV)
    nombres = {0: "entero", 1: "solo barrera", 2: "grilla vacia", 3: "fase A + barrera",
               4: "barrera + fase B", 5: "sin la cuenta entera de xn",
               6: "sin la cuenta entera de a"}
    for abl, nombre in nombres.items():
        defs = () if abl == 0 else (f"-DABL80={abl}",)
        k, c, e, _, av = h8._sk80_placa(dev, defs)
        e.zero_()

        def f(p, k=k, c=c, e=e, av=av):
            k.lanzar((h8.BLOQUES_SK55, 1),
                     [h, ho, xn, y, iny, p["w"], p["qd"], sg_d, p80, p["sd"], p["qu"],
                      p["su"], sg_u, ent, zi, c, e, av, 1, 260, EPS, 0])

        fr, ti = us(f)
        torch.cuda.synchronize()
        print(f"ablacion SK-80 {nombre} frio {fr:.2f} us tibio {ti:.2f} us "
              f"error {int(e.item())}")
