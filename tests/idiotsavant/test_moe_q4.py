# SPDX-License-Identifier: Apache-2.0
"""PLAN 4.2: el MoE con SK-43bf y el compartido como experto 256 (moe_q4.py) contra
el camino del fork, armado con las mismas piezas de vLLM y pesos al azar (sin modelo).

Formas de un rango con TP=2: 256 ruteados + el compartido, intermedio 256 por rango,
int4 simetrico grupo 128 en Marlin (uint4b8), entrada bf16.

El camino del fork por capa (lo que hace el MoE de Qwen3Next en el fork):
    router   F.linear(x, gate) -> fused_topk (topk_softmax) -> fused_marlin_moe, que
             hace moe_align_block_size, crea y llena el workspace, 2 Marlin MoE,
             act_and_mul y moe_sum
    compart. Marlin denso gate_up -> silu_and_mul -> Marlin denso down;
             F.linear(x, shared_expert_gate) -> sigmoide -> producto; suma
El nuestro: moe_q4.moe_nucleo (SK-43bf, 2 Marlin MoE de 9 slots, act_and_mul,
moe_sum).

Que garantiza
-------------
* Con 1, 9 y 40 filas (40 va por el router de vLLM dentro de la misma op) la salida
  es la del fork en las filas donde los dos eligen los mismos 8: la diferencia es la
  de los redondeos bf16 que se ahorran (compuerta y suma en fp32). Se acota y se
  imprime cuantas filas eligen otro 8.o.
* El compartido como experto 256 da lo mismo que el MLP denso del fork (mismos
  int4, mismas escalas): se comprueba aparte, con el ruteo fijo.
* El workspace de Marlin se reusa entre llamadas (el fork lo crea en cero en cada
  una): 20 repeticiones en un grafo CUDA dan lo mismo bit a bit.
* Lanzamientos y us por capa con T=1, en grafo CUDA (``test_lanzamientos_y_us``,
  imprime la tabla) y el umbral de filas de SK-43bf (``test_umbral_de_filas``).

    pytest -q -s tests/idiotsavant/test_moe_q4.py     # en la placa, con nvcc en el PATH
"""

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita GPU")

DEV = "cuda"
HS, E, N, GRUPO = 2048, 256, 256, 128
DISTINTOS = 16


def _act(activation, output, input, *, topk_ids=None, expert_map=None, **_):
    from vllm.model_executor.layers.fused_moe.activation import (
        ApplyMoEActivationConfig,
        apply_moe_activation,
    )

    apply_moe_activation(
        activation,
        output,
        input,
        activation_config=ApplyMoEActivationConfig(),
        topk_ids=topk_ids,
        expert_map=expert_map,
    )


def _suma(a, o, ids, em):
    """moe_sum como en MarlinExperts: ops.moe_sum sobre la salida dada."""
    from vllm import _custom_ops as ops

    ops.moe_sum(a, o)
    return o


def _cuantizar(w):
    """w [n_out, k] bf16 -> (qweight, escalas) de Marlin, int4 simetrico g128."""
    from vllm.model_executor.layers.quantization.utils.marlin_utils_test import (
        marlin_quantize,
    )
    from vllm.scalar_type import scalar_types

    _, q, s, _, _, _ = marlin_quantize(
        w.T.contiguous(), scalar_types.uint4b8, GRUPO, False
    )
    return q, s


class Capa:
    """Pesos de una capa: DISTINTOS expertos cuantizados de verdad, repartidos al azar
    en los 256 (cada experto en su propia memoria), y el compartido."""

    def __init__(self, semilla):
        from vllm.model_executor.layers.quantization.utils.marlin_utils import (
            marlin_make_workspace_new,
        )
        from vllm.scalar_type import scalar_types

        g = torch.Generator(device=DEV).manual_seed(semilla)
        q13, s13, q2, s2 = [], [], [], []
        for _ in range(DISTINTOS + 1):
            a, b = _cuantizar(
                (torch.randn((2 * N, HS), generator=g, device=DEV) * 0.05).bfloat16()
            )
            c, d = _cuantizar(
                (torch.randn((HS, N), generator=g, device=DEV) * 0.05).bfloat16()
            )
            q13.append(a), s13.append(b), q2.append(c), s2.append(d)
        cual = torch.randint(0, DISTINTOS, (E,), generator=g, device=DEV).tolist()
        cual.append(DISTINTOS)  # el 256 es el compartido
        self.w13 = torch.stack([q13[i] for i in cual]).contiguous()
        self.s13 = torch.stack([s13[i] for i in cual]).contiguous()
        self.w2 = torch.stack([q2[i] for i in cual]).contiguous()
        self.s2 = torch.stack([s2[i] for i in cual]).contiguous()
        # El compartido del fork: Marlin denso, su propia copia.
        self.sh13, self.shs13 = q13[-1].clone(), s13[-1].clone()
        self.sh2, self.shs2 = q2[-1].clone(), s2[-1].clone()
        self.wr = (torch.randn((E + 1, HS), generator=g, device=DEV) * 0.04).bfloat16()
        self.gate = self.wr[:E]
        self.sgate = self.wr[E:]
        self.tipo = scalar_types.uint4b8
        self.vacio = torch.empty(0, dtype=torch.int32, device=DEV)
        self.ws_denso = marlin_make_workspace_new(torch.device(DEV), 4)
        self.marlin = dict(
            w1=self.w13,
            w2=self.w2,
            bias1=None,
            bias2=None,
            w1_scale=self.s13,
            w2_scale=self.s2,
            quant_type=self.tipo,
            activation=_silu(),
            activation_func=_act,
            input_global_scale1=None,
            input_global_scale2=None,
            global_scale1=None,
            global_scale2=None,
            g_idx1=None,
            g_idx2=None,
            sort_indices1=None,
            sort_indices2=None,
            w1_zeros=None,
            w2_zeros=None,
            workspace=marlin_make_workspace_new(torch.device(DEV), 4),
            input_dtype=None,
            is_k_full=True,
        )

    def nuestro(self, x):
        from vllm.idiotsavant import moe_q4

        return moe_q4.moe_nucleo(x, self.wr, self.marlin, 3)

    def ruteados_fork(self, x, p8, i8):
        from vllm.model_executor.layers.fused_moe.experts.marlin_moe import (
            fused_marlin_moe,
        )

        return fused_marlin_moe(
            x,
            self.w13[:E],
            self.w2[:E],
            None,
            None,
            self.s13[:E],
            self.s2[:E],
            p8,
            i8,
            quant_type_id=self.tipo.id,
            global_num_experts=E,
            activation=_silu(),
            activation_func=_act,
            moe_sum=_suma,
            is_k_full=True,
        )

    def compartido_fork(self, x):
        from vllm.model_executor.layers.quantization.utils.marlin_utils import (
            apply_gptq_marlin_linear,
        )

        def lineal(a, q, s, n, k):
            return apply_gptq_marlin_linear(
                a,
                q,
                s,
                self.vacio,
                self.vacio,
                self.vacio,
                self.ws_denso,
                self.tipo,
                n,
                k,
                True,
            )

        gu = lineal(x, self.sh13, self.shs13, 2 * N, HS)
        a = gu.new_empty((gu.shape[0], N))
        torch.ops._C.silu_and_mul(a, gu)
        return lineal(a, self.sh2, self.shs2, HS, N)

    def fork(self, x):
        from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
            fused_topk,
        )

        p8, i8, _ = fused_topk(x, F.linear(x, self.gate), 8, True)
        rut = self.ruteados_fork(x, p8, i8)
        sh = torch.sigmoid(F.linear(x, self.sgate)) * self.compartido_fork(x)
        return rut + sh, i8


def _silu():
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    return MoEActivation.SILU


@pytest.fixture(scope="module")
def capa():
    return Capa(43)


def _x(filas, semilla):
    g = torch.Generator(device=DEV).manual_seed(semilla)
    return torch.randn((filas, HS), generator=g, device=DEV).bfloat16()


@pytest.mark.parametrize("filas", [1, 9, 40])
def test_igual_al_fork(capa, filas):
    from vllm.idiotsavant import moe_q4

    x = _x(filas, filas)
    moe_q4.trabajo(x.device)
    fork, ids_fork = capa.fork(x)
    nuestro = capa.nuestro(x)
    torch.cuda.synchronize()
    if filas <= moe_q4.FILAS_SK43BF:
        ids = moe_q4.router_sk(x, capa.wr, 3)[0]
    else:
        ids = moe_q4.router_fork(x, capa.wr, moe_q4.bloque_marlin(filas, 3))[0]
    mismos = (ids[:, :8].sort(1).values == ids_fork.sort(1).values).all(1)
    escala = fork.abs().amax(1)
    rel = ((nuestro - fork).abs().amax(1) / escala)[mismos].max().item()
    print(f"\nfilas {filas}: {int(mismos.sum())} con los mismos 8, rel {rel:.2e}")
    assert mismos.sum() >= 0.9 * filas
    assert rel <= 2e-2, rel


def test_compartido_como_experto_256(capa):
    """Con el ruteo fijo (pesos 0 en los 8, la compuerta en el slot 9) la salida es
    sigmoide(z) * el MLP denso del compartido."""
    from vllm.model_executor.layers.fused_moe.experts.marlin_moe import (
        fused_marlin_moe,
    )

    x = _x(9, 99)
    z = F.linear(x, capa.sgate).float()
    ids = torch.cat(
        [torch.arange(8, device=DEV).expand(9, 8), torch.full((9, 1), E, device=DEV)], 1
    ).int()
    pesos = torch.cat([torch.zeros(9, 8, device=DEV), torch.sigmoid(z)], 1)
    fundido = fused_marlin_moe(
        x,
        capa.w13,
        capa.w2,
        None,
        None,
        capa.s13,
        capa.s2,
        pesos,
        ids,
        quant_type_id=capa.tipo.id,
        global_num_experts=E + 1,
        activation=_silu(),
        activation_func=_act,
        moe_sum=_suma,
        is_k_full=True,
    )
    denso = torch.sigmoid(z) * capa.compartido_fork(x).float()
    rel = ((fundido.float() - denso).abs().max() / denso.abs().max()).item()
    print(f"\ncompartido fundido contra denso: rel {rel:.2e}")
    assert rel <= 1e-2, rel


def _us(f, reps=20):
    """Tiempo de placa por llamada (us), reps llamadas en un grafo CUDA."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            f()
    torch.cuda.current_stream().wait_stream(s)
    grafo = torch.cuda.CUDAGraph()
    with torch.cuda.graph(grafo):
        for _ in range(reps):
            f()
    grafo.replay()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(5):
        grafo.replay()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) * 1e3 / (5 * reps)


def test_workspace_reusado_en_grafo(capa):
    x = _x(1, 5)
    ref = capa.nuestro(x).clone()
    salidas = []
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        capa.nuestro(x)
    torch.cuda.current_stream().wait_stream(s)
    grafo = torch.cuda.CUDAGraph()
    with torch.cuda.graph(grafo):
        for _ in range(20):
            salidas.append(capa.nuestro(x))
    grafo.replay()
    torch.cuda.synchronize()
    for y in salidas:
        assert torch.equal(y, ref)


def _lanzamientos(f):
    """Kernels que lanza f (una corrida en vivo, con el profiler de torch)."""
    from torch.profiler import ProfilerActivity, profile

    f()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as pr:
        f()
        torch.cuda.synchronize()
    nombres = [
        f"{ev.name[:40]} ({ev.device_time:.1f})"
        for ev in pr.events()
        if ev.device_type == torch.autograd.DeviceType.CUDA
        and not ev.name.startswith(("Memcpy", "Memset"))
    ]
    return nombres


def test_lanzamientos_y_us():
    """T = 1. Por capa con 8 capas de pesos distintos en el grafo (los pesos de una
    capa no quedan en la L2 para la siguiente, como en el modelo)."""
    from vllm.idiotsavant import moe_q4
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size,
    )
    from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
        fused_topk,
    )

    capas = [Capa(100 + i) for i in range(8)]
    x = _x(1, 1)
    moe_q4.trabajo(x.device)

    def router_fork(c):
        p8, i8, _ = fused_topk(x, F.linear(x, c.gate), 8, True)
        moe_align_block_size(i8, 8, E, None, ignore_invalid_experts=True)
        torch.sigmoid(F.linear(x, c.sgate))

    def router_sk(c):
        moe_q4.router_sk(x, c.wr, 3)

    filas = []
    for nombre, f_fork, f_sk in (
        ("router", router_fork, router_sk),
        ("capa MoE", lambda c: c.fork(x), lambda c: c.nuestro(x)),
    ):
        lf = _lanzamientos(lambda f=f_fork: f(capas[0]))
        ls = _lanzamientos(lambda f=f_sk: f(capas[0]))
        tf = _us(lambda f=f_fork: [f(c) for c in capas], reps=5) / len(capas)
        ts = _us(lambda f=f_sk: [f(c) for c in capas], reps=5) / len(capas)
        filas.append((nombre, len(lf), tf, len(ls), ts, lf, ls))
    print()
    for nombre, nf, tf, ns, ts, lf, ls in filas:
        print(
            f"{nombre:9s} fork {nf:2d} lanzamientos {tf:6.1f} us | "
            f"moe_q4 {ns:2d} lanzamientos {ts:6.1f} us"
        )
        print("   fork:  ", ", ".join(lf))
        print("   moe_q4:", ", ".join(ls))
    assert filas[1][3] < filas[1][1]


def test_umbral_de_filas(capa):
    """SK-43bf contra el router de vLLM dentro de la op (cuBLAS + topk_softmax +
    moe_align_block_size), 257 expertos."""
    from vllm.idiotsavant import moe_q4

    moe_q4.trabajo(torch.device(DEV))
    t = {}
    print()
    for filas in (1, 2, 4, 9, 16, 24, 36):
        x = _x(filas, 300 + filas)
        bloque = moe_q4.bloque_marlin(filas, 3)
        t[filas] = (
            _us(lambda x=x: moe_q4.router_sk(x, capa.wr, 3)),
            _us(lambda x=x, b=bloque: moe_q4.router_fork(x, capa.wr, b)),
        )
        print(
            f"filas {filas:3d}  sk43bf {t[filas][0]:6.1f} us  "
            f"cuBLAS+topk+align {t[filas][1]:6.1f} us"
        )
    assert t[1][0] < t[1][1]
    f = moe_q4.FILAS_SK43BF
    if f in t:
        assert t[f][0] < t[f][1], (f, t[f])


# Con VLLM_Q4_ROUTER_SK y VLLM_Q4_AR_MOE_I8 juntas: cada placa saca su parte por
# moe_q4.adelante sin sumar (skip_final_all_reduce, lo pone ar_q4.preparar) y la suma
# la hace vllm::idiotsavant_q4_ar_moe. Dos procesos, pesos distintos por placa.
FILAS_AR = [1, 9, 40, 64]  # 1 y 9 por SK-43bf; 64 por la suma int8


def _trabajador_ar(rank: int, puerto: int, cola) -> None:
    try:
        cola.put((rank, _partes_y_sumas(rank, puerto)))
    except BaseException:
        import traceback

        cola.put((rank, traceback.format_exc()))
        raise


def _partes_y_sumas(rank: int, puerto: int) -> list:
    import types

    import torch.distributed as dist

    from vllm.idiotsavant import ar_q4, moe_q4

    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{puerto}", rank=rank, world_size=2
    )
    ar_q4.inicializar(rank, 2, dist.group.WORLD, ar_q4._bytes_ranura(64, HS))
    c = Capa(43 + rank)
    blk = types.SimpleNamespace(
        tp_size=2,
        _q4_capa=f"prueba_ar.{rank}",
        _q4=types.SimpleNamespace(wr=c.wr, marlin=c.marlin, lb=3),
        experts=types.SimpleNamespace(
            moe_config=types.SimpleNamespace(skip_final_all_reduce=True)
        ),
    )
    moe_q4._capas[blk._q4_capa] = blk
    moe_q4.trabajo(torch.device(DEV))
    partes = []
    for filas in FILAS_AR:
        x = _x(filas, 700 + filas)
        partes.append((moe_q4.adelante(blk, x), c.nuestro(x)))
    torch.cuda.synchronize()
    # La suma P2P espera a la otra placa sin tope: los dos rangos llegan aca con todo
    # calculado y hacen las mismas llamadas, en el mismo orden.
    dist.barrier()
    res = []
    for parte, directa in partes:
        suma = torch.ops.vllm.idiotsavant_q4_ar_moe(parte)
        res.append([t.cpu().view(torch.int16).numpy() for t in (parte, directa, suma)])
    torch.cuda.synchronize()
    dist.barrier()
    dist.destroy_process_group()
    return res


@pytest.fixture(scope="module")
def salidas_ar():
    import os
    import socket

    import torch.multiprocessing as mp

    if torch.cuda.device_count() < 2:
        pytest.skip("hace falta 2 GPU")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        puerto = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    cola = ctx.Queue()
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    procs = [
        ctx.Process(target=_trabajador_ar, args=(r, puerto, cola), daemon=True)
        for r in range(2)
    ]
    for p in procs:
        p.start()
    got, falla = {}, None
    try:
        for _ in range(2):
            r, res = cola.get(timeout=120)
            if isinstance(res, str):
                falla = f"rango {r}:\n{res}"
                break
            got[r] = [
                [torch.from_numpy(a).view(torch.bfloat16) for a in trio] for trio in res
            ]
    except Exception as e:  # queue.Empty: un rango colgado o muerto sin avisar
        falla = f"sin respuesta de los dos rangos en 120 s ({e!r})"
    finally:
        for p in procs:
            p.join(30 if falla is None else 1)
            if p.is_alive():  # p. ej. girando en la espera P2P: que suelte la placa
                p.kill()
                p.join()
    assert falla is None, falla
    assert all(p.exitcode == 0 for p in procs), [p.exitcode for p in procs]
    return got


@pytest.mark.parametrize("i", range(len(FILAS_AR)))
def test_router_sk_con_ar_moe_i8(salidas_ar, i):
    """adelante devuelve la parte de la placa sin sumar (moe_nucleo; bit a bit con
    SK-43bf) y el op de ar_q4 la suma: exacta con menos de 64 filas, int8 desde 64;
    las dos placas terminan con los mismos bits."""
    (p0, d0, s0), (p1, d1, s1) = salidas_ar[0][i], salidas_ar[1][i]
    bits = lambda t: t.view(torch.int16)  # noqa: E731
    from vllm.idiotsavant import moe_q4

    for p, d in ((p0, d0), (p1, d1)):
        if FILAS_AR[i] <= moe_q4.FILAS_SK43BF:
            assert torch.equal(bits(p), bits(d))
        else:  # router de vLLM: moe_align reparte las filas en orden atomico
            rel = ((p.float() - d.float()).abs().amax() / d.float().abs().amax()).item()
            assert rel <= 1e-2, rel
    assert torch.equal(bits(s0), bits(s1)), "las placas no tienen los mismos bits"
    if FILAS_AR[i] < 64:
        assert torch.equal(bits(s0), bits(p0 + p1))
    else:
        ref = p0.float() + p1.float()
        rel = ((s0.float() - ref).norm() / ref.norm()).item()
        print(f"\nfilas {FILAS_AR[i]} int8: error relativo {rel:.2e}")
        assert rel < 1e-2, rel
