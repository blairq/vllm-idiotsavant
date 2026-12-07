# SPDX-License-Identifier: Apache-2.0
"""La HC de Qwen4 con VLLM_Q4_HC_SK (vllm/idiotsavant/hc_q4.py) contra la del fork.

Que garantiza
-------------
* Un GatedResidual con pesos bf16 al azar da lo mismo con la llave prendida que
  apagada, dentro del redondeo: ``mix``, ``combine_and_mix`` y el mezclador final
  (``use_combine=False``), con 1 a 4 filas (SK-41bfm) y con 8 y 64 (por encima de
  FILAS_SK41M la compuerta vuelve al camino del fork dentro de la op). Cotas:
    residuo         1 ulp de bf16 (la sigmoide de inject es otra cuenta)
    logits inject   2e-2 del maximo (el GEMM down lee una xn a 1-2 ulps)
    entrada         2e-2 del maximo, la cota de test_sk41bf.py (a y la compuerta
                    quedan en fp32 en el kernel; el fork las redondea a bf16)
* Los tiempos que fijan el umbral de filas (FILAS_SK41M): SK-41bf, SK-41bfm y SK-40bbf
  contra el fork, en grafo CUDA (sin el lanzamiento desde Python), en frio (cada
  llamada con otra matriz de pesos, como en el modelo) y en tibio (la misma, en la L2).
  Se imprimen con ``-s``; de ahi salen los numeros de hc_q4.py y de las cabeceras.
"""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita GPU")

DEV = "cuda"
HS, HC, RANGO, EPS = 2048, 4, 256, 1e-6


@pytest.fixture(scope="module")
def tp1():
    """Grupo de TP de 1 proceso: las lineales de vLLM lo piden al construirse."""
    import socket

    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import (
        cleanup_dist_env_and_memory,
        ensure_model_parallel_initialized,
        init_distributed_environment,
    )

    with socket.socket() as so:
        so.bind(("127.0.0.1", 0))
        puerto = so.getsockname()[1]
    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment(1, 0, f"tcp://127.0.0.1:{puerto}", 0)
        ensure_model_parallel_initialized(1, 1)
        yield
    cleanup_dist_env_and_memory()


def _hc(use_combine: bool):
    from vllm.idiotsavant import hc_q4
    from vllm.models.qwen4_exp.nvidia.hyperconnection import (
        GatedResidual,
        HyperConnectionConfig,
    )

    cfg = HyperConnectionConfig(
        hc_count=HC,
        hidden_size=HS,
        params_dtype=torch.bfloat16,
        hc_lowrank=RANGO,
        rms_norm_eps=EPS,
        hc_per_branch_norm=True,
    )
    with torch.device(DEV):
        m = GatedResidual(cfg, use_combine=use_combine)
    g = torch.Generator(device=DEV).manual_seed(41 + use_combine)
    for p in m.parameters():
        p.data.copy_(torch.randn(p.shape, generator=g, device=DEV) * 0.05)
    m.hc_norm.weight.data.mul_(4)
    assert hc_q4.aplica(m)
    return m


def _ulps(a, b):
    ia = a.view(torch.int16).int()
    ib = b.view(torch.int16).int()
    ia = torch.where(ia < 0, -32768 - ia, ia)
    ib = torch.where(ib < 0, -32768 - ib, ib)
    return (ia - ib).abs().max().item()


def _rel(a, b):
    return ((a.float() - b.float()).abs().max() / b.float().abs().max()).item()


def _ambos(m, metodo, *args):
    m.hc_sk = False
    fork = getattr(m, metodo)(*args)
    m.hc_sk = True
    nuestro = getattr(m, metodo)(*args)
    torch.cuda.synchronize()
    return fork, nuestro


def _comparar(fork, nuestro, use_combine):
    print(f"residuo {_ulps(nuestro[0], fork[0])} ulp  entrada "
          f"{_rel(nuestro[1], fork[1]):.2e}"
          + (f"  inject {_rel(nuestro[2], fork[2]):.2e}" if use_combine else ""))
    assert _ulps(nuestro[0], fork[0]) <= 1
    assert _rel(nuestro[1], fork[1]) <= 2e-2, _rel(nuestro[1], fork[1])
    if use_combine:
        assert _rel(nuestro[2], fork[2]) <= 2e-2, _rel(nuestro[2], fork[2])
    else:
        assert nuestro[2] is None and fork[2] is None


@pytest.mark.parametrize("filas", [1, 2, 3, 4, 8, 64])
@pytest.mark.parametrize("use_combine", [True, False])
def test_llave_prendida_igual_que_apagada(tp1, filas, use_combine):
    m = _hc(use_combine)
    g = torch.Generator(device=DEV).manual_seed(filas)
    h = (torch.randn((filas, HC * HS), generator=g, device=DEV) * 2).bfloat16()
    y = torch.randn((filas, HS), generator=g, device=DEV).bfloat16()
    z = (torch.randn((filas, 272), generator=g, device=DEV) * 3).bfloat16()
    iny = z[:, RANGO : RANGO + HC]

    _comparar(*_ambos(m, "mix", h), use_combine)
    _comparar(*_ambos(m, "combine_and_mix", h, y, iny), use_combine)



@pytest.mark.parametrize("filas", [1, 2])
@pytest.mark.parametrize("use_combine", [True, False])
def test_fusion_igual_que_sin_fusion(tp1, filas, use_combine):
    """VLLM_Q4_HC_FUSION (SK-52bf) contra VLLM_Q4_HC_SK solo: el residuo es el mismo
    bit a bit; z cambia en el orden de las sumas (cuBLAS contra SK-52bf), y con el las
    salidas, dentro de las mismas cotas. Con 2 filas va por el camino de siempre."""
    from vllm.idiotsavant import hc_q4

    m = _hc(use_combine)
    assert hc_q4.aplica_fusion(m)
    g = torch.Generator(device=DEV).manual_seed(100 + filas)
    h = (torch.randn((filas, HC * HS), generator=g, device=DEV) * 2).bfloat16()
    y = torch.randn((filas, HS), generator=g, device=DEV).bfloat16()
    z = (torch.randn((filas, 272), generator=g, device=DEV) * 3).bfloat16()
    iny = z[:, RANGO : RANGO + HC]
    for metodo, args in (("mix", (h,)), ("combine_and_mix", (h, y, iny))):
        m.hc_sk, m.hc_fusion = True, False
        sin = getattr(m, metodo)(*args)
        m.hc_fusion = True
        con = getattr(m, metodo)(*args)
        torch.cuda.synchronize()
        assert _ulps(con[0], sin[0]) == 0
        _comparar(sin, con, use_combine)

NU = 100  # matrices up distintas para medir en frio: 100 x 4 MB, mucho mas que la L2


def _us(fs, vueltas=5):
    """Tiempo de placa por llamada (us) de la lista de llamadas ``fs``, capturadas en un
    grafo CUDA como en el decode (no cuenta el lanzamiento desde Python)."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for f in fs[:3]:
            f()
    torch.cuda.current_stream().wait_stream(s)
    grafo = torch.cuda.CUDAGraph()
    with torch.cuda.graph(grafo):
        for f in fs:
            f()
    grafo.replay()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(vueltas):
        grafo.replay()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) * 1e3 / (vueltas * len(fs))


def _frio_tibio(llamar, pesos):
    """(frio, tibio) en us. Frio: cada llamada con otro juego de pesos (NU juegos, no
    caben en la L2: como en el modelo, donde cada capa tiene los suyos). Tibio: NU
    llamadas con el mismo juego, que queda en la L2."""
    frio = _us([lambda p=p: llamar(p) for p in pesos])
    tibio = _us([lambda: llamar(pesos[0])] * len(pesos))
    return frio, tibio


def test_umbral_de_filas():
    """Tiempos de la compuerta (SK-41bf, SK-41bfm) y de la norma (SK-40bbf) contra el
    fork, en frio y en tibio. Imprime una fila por kernel y cantidad de filas."""
    from vllm.idiotsavant import hc_q4
    from vllm.models.qwen4_exp.nvidia.ops.hc import (
        hc_combine_norm,
        hc_gate_mix,
        hc_silu,
    )

    g = torch.Generator(device=DEV).manual_seed(7)
    ups = [(torch.randn((HC * HS, RANGO), generator=g, device=DEV) * 0.05).bfloat16()
           for _ in range(NU)]
    ws = [(torch.randn(HC * HS, generator=g, device=DEV) * 0.05).bfloat16()
          for _ in range(NU)]
    k41 = hc_q4._kernel("sk41bf_hc_compuerta.cu", "sk41bf_hc_compuerta", 4)
    k40 = hc_q4._kernel("sk40bbf_hc_norma_at.cu", "sk40bbf_hc_norma_at", 8)
    t = {}
    print()
    for filas in (1, 2, 3, 4, 8, 16, 64, 2048):
        z = torch.randn((filas, 272), generator=g, device=DEV).bfloat16()
        xn = torch.randn((filas, HC * HS), generator=g, device=DEV).bfloat16()
        h = torch.randn((filas, HC * HS), generator=g, device=DEV).bfloat16()
        y = torch.randn((filas, HS), generator=g, device=DEV).bfloat16()
        ent = xn.new_empty((filas, HS))
        ho, xo = torch.empty_like(h), torch.empty_like(h)
        iny = z[:, RANGO : RANGO + HC]

        def sk41(up, z=z, xn=xn, ent=ent, filas=filas):
            k41.lanzar((filas, HS // 32), [z, xn, up, ent, 272])

        def sk41m(up, z=z, xn=xn, ent=ent, filas=filas):
            hc_q4.compuerta_sk41bfm(z, xn, up, ent)

        def fork41(up, z=z, xn=xn):
            hc_gate_mix(xn, torch.nn.functional.linear(hc_silu(z[:, :RANGO], HC), up),
                        HC)

        def sk40(w, h=h, y=y, iny=iny, ho=ho, xo=xo, filas=filas):
            k40.lanzar((filas, HC), [h, ho, xo, y, iny, w, HS, 272, EPS])

        def fork40(w, h=h, y=y, iny=iny):
            hc_combine_norm(h, y, iny, w, EPS, HC)

        nps = NU if filas <= 64 else 8  # con 2048 filas el kernel ya no cabe en L2
        casos = (("sk41bf", sk41, "silu+up+mix", fork41, ups[:nps]),
                 ("sk41bfm", sk41m, "silu+up+mix", fork41, ups[:nps]),
                 ("sk40bbf", sk40, "combine_norm", fork40, ws[:nps]))
        for nombre, f, ref, fr, pesos in casos:
            a, b = _frio_tibio(f, pesos), _frio_tibio(fr, pesos)
            t[nombre, filas] = a, b
            print(f"filas {filas:5d}  {nombre:8s} frio {a[0]:7.1f} us  tibio "
                  f"{a[1]:7.1f} us  |  {ref:12s} frio {b[0]:7.1f} us  tibio "
                  f"{b[1]:7.1f} us")
    assert t["sk41bfm", 1][0][0] < t["sk41bfm", 1][1][0]
    assert t["sk41bf", 2048][0][0] > t["sk41bf", 2048][1][0]


def test_prefetch_l2():
    """Experimento (no se sirve): una lectura de la HC con 1 fila en frio, norma
    (SK-40bbf) + GEMM down/inject (F.linear) + compuerta (SK-41bfm), con y sin bloques
    de mas en la norma que piden a la L2 los pesos de un kernel siguiente
    (kernels/cuda/lab_hc_l2_prefetch.cu). Imprime el tiempo por lectura."""
    from vllm.idiotsavant import hc_q4
    from vllm.idiotsavant.kernels.ptx_lab import Kernel

    g = torch.Generator(device=DEV).manual_seed(11)
    ups = [(torch.randn((HC * HS, RANGO), generator=g, device=DEV) * 0.05).bfloat16()
           for _ in range(NU)]
    downs = [(torch.randn((272, HC * HS), generator=g, device=DEV) * 0.01).bfloat16()
             for _ in range(NU)]
    ws = [(torch.randn(HC * HS, generator=g, device=DEV) * 0.05).bfloat16()
          for _ in range(NU)]
    k40 = hc_q4._kernel("sk40bbf_hc_norma_at.cu", "sk40bbf_hc_norma_at", 8)
    lab = Kernel("lab_hc_l2_prefetch.cu", "lab_hc_l2_prefetch", warps=8)
    h = torch.randn((1, HC * HS), generator=g, device=DEV).bfloat16()
    y = torch.randn((1, HS), generator=g, device=DEV).bfloat16()
    z0 = torch.randn((1, 272), generator=g, device=DEV).bfloat16()
    ho, xo = torch.empty_like(h), torch.empty_like(h)
    ent = torch.empty((1, HS), dtype=torch.bfloat16, device=DEV)
    iny = z0[:, RANGO : RANGO + HC]
    base = [h, ho, xo, y, iny]

    def lectura(i, pf=None, p=64):
        if pf is None:
            k40.lanzar((1, HC), [*base, ws[i], HS, 272, EPS])
        else:
            n128 = pf.numel() * 2 // 128
            lab.lanzar((1, HC + p), [*base, ws[i], HS, 272, EPS, pf, n128])
        z = torch.nn.functional.linear(xo, downs[i])
        hc_q4.compuerta_sk41bfm(z, xo, ups[i], ent)

    def norma(i):
        k40.lanzar((1, HC), [*base, ws[i], HS, 272, EPS])

    def gemm(i):
        torch.nn.functional.linear(xo, downs[i])

    def compuerta(i):
        hc_q4.compuerta_sk41bfm(z0, xo, ups[i], ent)

    casos = {
        "sin prefetch": lambda i: lectura(i),
        "prefetch up (2 kernels antes)": lambda i: lectura(i, ups[i]),
        "prefetch down (kernel siguiente)": lambda i: lectura(i, downs[i]),
        "prefetch up y down en dos tandas": None,
        "solo norma": norma,
        "solo GEMM down": gemm,
        "solo compuerta": compuerta,
    }
    casos["prefetch up y down en dos tandas"] = lambda i: (
        lab.lanzar((1, HC + 64), [*base, ws[i], HS, 272, EPS, downs[i],
                                  downs[i].numel() * 2 // 128]),
        lab.lanzar((1, HC + 64), [*base, ws[i], HS, 272, EPS, ups[i],
                                  ups[i].numel() * 2 // 128]),
        torch.nn.functional.linear(xo, downs[i]),
        hc_q4.compuerta_sk41bfm(z0, xo, ups[i], ent),
    )
    print()
    for nombre, f in casos.items():
        frio = _us([lambda i=i, f=f: f(i) for i in range(NU)])
        print(f"prefetch_l2  {nombre:34s} frio {frio:7.1f} us por lectura")


def test_tiempos_lectura():
    """Una lectura entera de la HC en frio y en tibio: norma + down/inject (+ compuerta)
    por el camino de la llave HC (SK-40bbf + cuBLAS + SK-41bfm) y fundidas (SK-52bf +
    SK-41bfm). Imprime una fila por caso y cantidad de filas."""
    from vllm.idiotsavant import hc_q4

    g = torch.Generator(device=DEV).manual_seed(13)
    pesos = [
        dict(
            up=(torch.randn((HC * HS, RANGO), generator=g, device=DEV) * 0.05)
            .bfloat16(),
            wd=(torch.randn((272, HC * HS), generator=g, device=DEV) * 0.01).bfloat16(),
            w=(torch.randn(HC * HS, generator=g, device=DEV) * 0.05).bfloat16(),
        )
        for _ in range(NU)
    ]
    print()
    for filas in (1, 2, 3, 4, 8, 16):
        h = torch.randn((filas, HC * HS), generator=g, device=DEV).bfloat16()
        y = torch.randn((filas, HS), generator=g, device=DEV).bfloat16()
        z0 = torch.randn((filas, 272), generator=g, device=DEV).bfloat16()
        iny = z0[:, RANGO : RANGO + HC]
        ho, xn = torch.empty_like(h), torch.empty_like(h)
        z = torch.empty((filas, 272), dtype=torch.bfloat16, device=DEV)
        ent = torch.empty((filas, HS), dtype=torch.bfloat16, device=DEV)
        k40 = hc_q4._kernel("sk40bbf_hc_norma_at.cu", "sk40bbf_hc_norma_at", 8)

        def fork_nd(p):
            k40.lanzar((filas, HC), [h, ho, xn, y, iny, p["w"], HS, 272, EPS])
            torch.nn.functional.linear(xn, p["wd"])

        def sk52(p):
            hc_q4.norma_down_sk52bf(h, y, iny, HS, 272, p["w"], p["wd"], ho, xn, z, EPS)

        def fork_lectura(p):
            k40.lanzar((filas, HC), [h, ho, xn, y, iny, p["w"], HS, 272, EPS])
            zz = torch.nn.functional.linear(xn, p["wd"])
            hc_q4.compuerta_sk41bfm(zz, xn, p["up"], ent)

        def c1_lectura(p):
            sk52(p)
            hc_q4.compuerta_sk41bfm(z, xn, p["up"], ent)

        for nombre, f in (("norma+down: SK-40bbf + cuBLAS", fork_nd),
                          ("norma+down: SK-52bf", sk52),
                          ("lectura: SK-40bbf + cuBLAS + SK-41bfm", fork_lectura),
                          ("lectura: SK-52bf + SK-41bfm", c1_lectura)):
            frio, tibio = _frio_tibio(f, pesos)
            print(f"lectura filas {filas:3d}  {nombre:40s} frio {frio:7.1f} us  "
                  f"tibio {tibio:7.1f} us")


def _marlin(K, N, tipo, grupo, a8=False):
    """Pesos Marlin RTN (aleatorios: solo para tiempos) [K, N] y la llamada
    f(x, pesos) -> [T, N]. Con a8, x se pasa a int8 por token (un lanzamiento mas) y
    la escala fija del truco de W4A8 de Marlin se pliega al preparar."""
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.quantization.utils.int8_utils import (
        per_token_quant_int8,
    )
    from vllm.model_executor.layers.quantization.utils.marlin_utils import (
        marlin_make_workspace_new,
    )
    from vllm.model_executor.layers.quantization.utils.marlin_utils_test import (
        marlin_quantize,
    )

    w = (torch.randn((K, N), device=DEV) * 0.02).bfloat16()
    ref, qw, s, g_idx, orden, _ = marlin_quantize(
        w, tipo, grupo, False, input_dtype=torch.int8 if a8 else None
    )
    c = 1.0
    if a8 and grupo != -1:
        c = float(s.float().max()) / 4096
        s = (s.float() / s.float().max() * 4096).round().to(torch.int16)
        s = s.view(torch.bfloat16)
    ws = marlin_make_workspace_new(w.device)

    def f(x, p):
        qw_, s_ = p
        a_s = None
        if a8:
            x, a_s = per_token_quant_int8(x)
            if grupo != -1:
                a_s = a_s * c
        return ops.marlin_gemm(
            x, None, qw_, None, s_, a_s, None, None, g_idx, orden, ws, tipo,
            x.shape[0], N, K, is_k_full=True, use_atomic_add=False,
            use_fp32_reduce=True, is_zp_float=False,
        )

    return (qw, s), ref, f


def test_tiempos_marlin():
    """GEMM down/inject [272 -> 320 para Marlin, 8192] y GEMM up [8192, 256] de una
    lectura con 1, 3 y 8 filas, en frio y en tibio: cuBLAS bf16 contra Marlin tal cual
    W8A16 (por canal), W4A16 g128 y W4A8 g128 (activaciones int8 por token, cuenta el
    lanzamiento de la cuantizacion). Pesos RTN aleatorios: solo tiempos; la salida de
    Marlin se compara con su peso de referencia para no medir algo roto."""
    from vllm.scalar_type import scalar_types

    rutas = {
        "W8A16 canal": (scalar_types.uint8b128, -1, False),
        "W4A16 g128": (scalar_types.uint4b8, 128, False),
        "W4A8 g128": (scalar_types.uint4b8, 128, True),
    }
    g = torch.Generator(device=DEV).manual_seed(17)
    wd = [(torch.randn((272, HC * HS), generator=g, device=DEV) * 0.01).bfloat16()
          for _ in range(NU)]
    wu = [(torch.randn((HC * HS, RANGO), generator=g, device=DEV) * 0.05).bfloat16()
          for _ in range(NU)]
    print()
    for filas in (1, 3, 8):
        xd = torch.randn((filas, HC * HS), generator=g, device=DEV).bfloat16()
        xu = torch.randn((filas, RANGO), generator=g, device=DEV).bfloat16()
        for nombre, (pd, pu) in (
            ("down", (wd, None)), ("up", (None, wu)),
        ):
            pesos, x = (pd, xd) if pd is not None else (pu, xu)
            frio, tibio = _frio_tibio(
                lambda w: torch.nn.functional.linear(x, w), pesos
            )
            print(f"marlin filas {filas}  {nombre:4s} cuBLAS bf16          frio "
                  f"{frio:6.1f} us  tibio {tibio:6.1f} us")
        for ruta, (tipo, grupo, a8) in rutas.items():
            for nombre, K, N, x in (("down", HC * HS, 320, xd),
                                    ("up", RANGO, HC * HS, xu)):
                p, ref, f = _marlin(K, N, tipo, grupo, a8)
                y = f(x, p).float()
                yr = (x.float() @ ref.float())
                err = float((y - yr).norm() / yr.norm())
                assert err < (3e-2 if a8 else 1e-2), (ruta, nombre, err)
                pesos = [p] + [tuple(t.clone() for t in p) for _ in range(NU - 1)]
                frio, tibio = _frio_tibio(lambda q: f(x, q), pesos)
                print(f"marlin filas {filas}  {nombre:4s} {ruta:20s} frio "
                      f"{frio:6.1f} us  tibio {tibio:6.1f} us  (err contra su "
                      f"referencia {err:.1e})")
                del pesos
