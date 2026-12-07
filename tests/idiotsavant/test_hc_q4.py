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
    """Experimento (no se sirve): una lectura de la HC con 1 fila en frio, norma (SK-40bbf)
    + GEMM down/inject (F.linear) + compuerta (SK-41bfm), con y sin bloques de mas en la
    norma que piden a la L2 los pesos de un kernel siguiente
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
            lab.lanzar((1, HC + p), [*base, ws[i], HS, 272, EPS, pf, pf.numel() * 2 // 128])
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
