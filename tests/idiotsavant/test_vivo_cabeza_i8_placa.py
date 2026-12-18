# SPDX-License-Identifier: Apache-2.0
"""GPU tests for the int8 layer of the draft head (``VLLM_Q4_VIVO_CABEZA``,
``vllm/idiotsavant/vivo/cabeza_i8.py``), on the card.

* ``test_kernel_matches_integer_reference_on_gpu``: the compiled kernel against
  ``cabeza_i8_formato.emular`` with random integers, several row counts and the
  three slots, bit for bit.
* ``test_saturation_on_gpu``: weights that push every output past +-127 (and the
  hidden units past 127): the kernel saturates exactly like the reference.
* ``test_slot0_same_bits_as_the_head_on_gpu``: through the real head path (SK-42bf
  and SK-56 with a per-rank vocabulary of 124,160 rows), the draft wrapper with
  slot 0 gives the logits of the Qwen4 head bit for bit, for 1 to 40 rows.
* ``test_loaded_layer_through_the_head_on_gpu``: with a loaded slot, the wrapper
  gives ``lm_head_int8_q4.emular`` of the integer layer applied to SK-42bf's output,
  bit for bit; ``sx`` passes untouched; the capture buffers hold the layer input.
* ``test_slot_switch_inside_cuda_graph_on_gpu``: a CUDA graph recorded with slot 0
  follows the slot read from the card: replayed after ``usar`` it gives the loaded
  layer, and back to slot 0 the head of always.
* ``test_two_ranks_bit_identical_on_gpu``: the same input and weights on cuda:0 and
  cuda:1 (the two ranks of the server) give the same bytes through the whole draft
  head.
* ``test_kernel_compiled_not_interpreted``: the kernel went through the compiler.
* ``test_service_accounting_keeps_graph_bits_on_gpu``: the per-version acceptance
  counts, the service history, ``prueba``, ``descartado`` and ``capa_metricas``
  (what feeds ``vllm:q4_vivo_capa_*``) leave the recorded graph and its output bits
  alone, and report the counts of each version while it served.
* ``test_slot_swap_under_generation_on_gpu``: a graph replayed step after step
  (the draft of a running generation) while new weights go to the free slot and
  into service between steps: every step gives exactly the layer in service at
  that step, no step is lost or mixed.

Run through the panel (``lanzar_q4.py pruebas``, ``--fondo``).
"""

from __future__ import annotations

import os

os.environ["TRITON_INTERPRET"] = "0"

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from vllm.idiotsavant.vivo import cabeza_i8_formato as CF  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

HS, R = CF.HS, CF.R
FILAS_RANGO = 124160          # vocabulary rows per card (TP = 2)


def _pesos(rng: np.random.Generator, grande: bool = False) -> dict:
    p = {"V": rng.integers(-127, 128, (R, HS)).astype(np.int8),
         "b": rng.integers(-(1 << 22), 1 << 22, R).astype(np.int32),
         "Ep": rng.integers(-(1 << 18), 1 << 18, (CF.P_POS, R)).astype(np.int32),
         "Ea": rng.integers(-(1 << 18), 1 << 18, (CF.N_ANC, R)).astype(np.int32),
         "mv": rng.integers(0, CF.M_MAX, R).astype(np.int32),
         "sv": rng.integers(18, 28, R).astype(np.int32),
         "U": rng.integers(-127, 128, (HS, R)).astype(np.int8),
         "mu": rng.integers(0, CF.M_MAX, HS).astype(np.int32),
         "su": rng.integers(12, 24, HS).astype(np.int32)}
    if grande:
        p["sv"][:] = 0
        p["mv"][:] = CF.M_MAX - 1
        p["su"][:] = 0
        p["mu"][:] = CF.M_MAX - 1
    CF.validar_pesos(p)
    return p


def _capa(dev: str, filas: int = 64):
    from vllm.idiotsavant.vivo.cabeza_i8 import CabezaI8

    return CabezaI8(filas, torch.device(dev))


def _cargar(c, p: dict, version: int, usar: bool = True) -> None:
    r = c.orden({"accion": "cargar", "pesos": CF.pesos_a_orden(p),
                 "version": version, "usar": usar})
    assert "rechazo" not in r, r
    torch.cuda.synchronize()


class _CabezaQ4(torch.nn.Module):
    """The int8rg head of one rank with what ``al_cargar`` leaves on it."""

    def __init__(self, q: torch.Tensor, s: torch.Tensor, dev: str) -> None:
        from vllm.idiotsavant import lm_head_int8_q4 as L

        super().__init__()
        self.register_buffer("q4i8_q", q.to(dev))
        self.register_buffer("q4i8_s", s.to(dev))
        self.register_buffer("q4i8_signos", L.signos().to(dev))
        self.register_buffer("q4i8_gscale", torch.ones(1, device=dev))
        self.quant_method = L.MetodoLmHeadInt8()
        self.q4_int8 = L.VARIANTE
        self.embedding_dim = HS
        self.marca = "base"


def _cabeza(rng: np.random.Generator, dev: str, filas: int = FILAS_RANGO):
    q = torch.from_numpy(rng.integers(-127, 128, (filas, HS)).astype(np.int8))
    s = torch.from_numpy((rng.random(filas) * 1e-4 + 1e-6).astype(np.float32))
    return _CabezaQ4(q, s, dev)


def _envolver(base, capa):
    from vllm.idiotsavant.vivo.cabeza_i8 import CabezaBorradorQ4

    w = CabezaBorradorQ4(base, capa)
    assert w.marca == "base" and w.q4i8_q is base.q4i8_q     # delegated
    assert getattr(w, "pn159_w", None) is None
    return w


def _x(rng: np.random.Generator, T: int, dev: str) -> torch.Tensor:
    return torch.from_numpy(rng.standard_normal((T, HS)).astype(np.float32)).to(
        dev).to(torch.bfloat16)


def _bits(y: torch.Tensor) -> torch.Tensor:
    return y.contiguous().view(torch.int16).cpu()


def test_kernel_matches_integer_reference_on_gpu():
    rng = np.random.default_rng(11)
    c = _capa("cuda")
    pesos = {1: _pesos(rng), 2: _pesos(rng)}
    _cargar(c, pesos[1], 101)
    _cargar(c, pesos[2], 102)        # slot 2, in service
    for s in (2, 1):
        c.orden({"accion": "usar", "ranura": s})
        for T in (1, 7, 28, 64):
            x = rng.integers(-127, 128, (T, HS)).astype(np.int8)
            y = c.aplicar(torch.from_numpy(x).cuda()).cpu().numpy()
            ref = CF.emular(x, pesos[s])
            assert np.array_equal(y, ref), (s, T, int((y != ref).sum()))
            print(f"ranura {s}, {T} filas: igual a la referencia entera, "
                  f"{int((ref != x).sum())} valores cambiados por la capa")
    c.orden({"accion": "usar", "ranura": 0})
    x = rng.integers(-127, 128, (5, HS)).astype(np.int8)
    assert np.array_equal(c.aplicar(torch.from_numpy(x).cuda()).cpu().numpy(), x)


def test_saturation_on_gpu():
    rng = np.random.default_rng(12)
    c = _capa("cuda")
    p = _pesos(rng, grande=True)
    _cargar(c, p, 7)
    x = rng.integers(-127, 128, (16, HS)).astype(np.int8)
    y = c.aplicar(torch.from_numpy(x).cuda()).cpu().numpy()
    ref = CF.emular(x, p)
    assert np.array_equal(y, ref)
    z = CF.oculta(x, p)
    n127, nm127 = int((ref == 127).sum()), int((ref == -127).sum())
    print(f"saturacion: ocultas en 127 {int((z == 127).sum())} de {z.size}, salida "
          f"en +127 {n127} y en -127 {nm127} de {ref.size}")
    assert (z == 127).any() and n127 > 0 and nm127 > 0
    assert int(ref.min()) >= -127


@pytest.mark.parametrize("T", [1, 7, 16, 17, 28, 40])
def test_slot0_same_bits_as_the_head_on_gpu(T):
    rng = np.random.default_rng(13)
    base = _cabeza(rng, "cuda")
    w = _envolver(base, _capa("cuda"))
    x = _x(rng, T, "cuda")
    y0 = base.quant_method.apply(base, x)
    y1 = w.quant_method.apply(w, x)
    assert y1.shape == y0.shape == (T, FILAS_RANGO) and y1.dtype == torch.bfloat16
    assert torch.equal(_bits(y1), _bits(y0))
    print(f"{T} filas: la cabeza del borrador con la ranura 0 = la del Qwen4 bit a "
          "bit")


def test_loaded_layer_through_the_head_on_gpu():
    from vllm.idiotsavant import a8_q4
    from vllm.idiotsavant import lm_head_int8_q4 as L

    rng = np.random.default_rng(14)
    base = _cabeza(rng, "cuda")
    capa = _capa("cuda")
    p = _pesos(rng)
    _cargar(capa, p, 33)
    w = _envolver(base, capa)
    T = 28
    x = _x(rng, T, "cuda")
    y = w.quant_method.apply(w, x)
    xq, sx = a8_q4.q8_cuda(x, base.q4i8_signos, base.q4i8_gscale)
    xq2 = torch.from_numpy(CF.emular(xq.cpu().numpy(), p)).cuda()
    ref = L.emular(xq2, sx, base.q4i8_q, base.q4i8_s)
    assert torch.equal(_bits(y), _bits(ref))
    assert torch.equal(capa.cap_xq[:T].cpu(), xq.cpu())
    assert torch.equal(capa.cap_sx[:T].cpu(), sx.reshape(-1).cpu())
    assert torch.equal(capa.cap_sal[:T].cpu(), xq2.cpu())
    assert int(capa.cap_n) == T
    y0 = base.quant_method.apply(base, x)
    print(f"con la capa cargada: logits = la emulacion exacta; distintos de la "
          f"cabeza sin capa en {int((_bits(y) != _bits(y0)).sum())} de {y.numel()}")
    ctl = capa.control()
    assert ctl["filas"] == T and ctl["distintas"] == int((xq2 != xq).sum())


def test_slot_switch_inside_cuda_graph_on_gpu():
    from vllm.idiotsavant import a8_q4
    from vllm.idiotsavant import lm_head_int8_q4 as L

    rng = np.random.default_rng(15)
    base = _cabeza(rng, "cuda")
    capa = _capa("cuda")
    w = _envolver(base, capa)
    T = 28
    x = _x(rng, T, "cuda")
    p = _pesos(rng)
    # warm-up outside the graph, then record with slot 0
    w.quant_method.apply(w, x)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    corriente = torch.cuda.Stream()
    with torch.cuda.stream(corriente):
        w.quant_method.apply(w, x)
        torch.cuda.synchronize()
        with torch.cuda.graph(g, stream=corriente):
            y = w.quant_method.apply(w, x)
    y0 = base.quant_method.apply(base, x)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(_bits(y), _bits(y0))
    _cargar(capa, p, 44)
    g.replay()
    torch.cuda.synchronize()
    xq, sx = a8_q4.q8_cuda(x, base.q4i8_signos, base.q4i8_gscale)
    xq2 = torch.from_numpy(CF.emular(xq.cpu().numpy(), p)).cuda()
    ref = L.emular(xq2, sx, base.q4i8_q, base.q4i8_s)
    assert torch.equal(_bits(y), _bits(ref))
    capa.orden({"accion": "usar", "ranura": 0})
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(_bits(y), _bits(y0))
    print("grafo grabado con la ranura 0: sigue a la ranura de la placa (0 -> 1 -> 0) "
          "sin regrabar")


def test_two_ranks_bit_identical_on_gpu():
    if torch.cuda.device_count() < 2:
        pytest.skip("needs the two cards")
    rng = np.random.default_rng(16)
    q = torch.from_numpy(rng.integers(-127, 128, (FILAS_RANGO, HS)).astype(np.int8))
    s = torch.from_numpy((rng.random(FILAS_RANGO) * 1e-4).astype(np.float32))
    x = torch.from_numpy(rng.standard_normal((28, HS)).astype(np.float32)).to(
        torch.bfloat16)
    p = _pesos(rng)
    salidas = []
    for d in ("cuda:0", "cuda:1"):
        with torch.cuda.device(d):
            base = _CabezaQ4(q, s, d)
            capa = _capa(d)
            _cargar(capa, p, 55)
            w = _envolver(base, capa)
            y = w.quant_method.apply(w, x.to(d))
            torch.cuda.synchronize(d)
            salidas.append((_bits(y), capa.cap_sal[:28].cpu(), capa.control()))
    assert torch.equal(salidas[0][0], salidas[1][0])
    assert torch.equal(salidas[0][1], salidas[1][1])
    claves = ("suma_pesos", "suma_entrada", "suma_escala", "suma_salida", "crc32")
    assert all(salidas[0][2][k] == salidas[1][2][k] for k in claves)
    print("cuda:0 y cuda:1: mismos bytes de la cabeza del borrador con la capa y las "
          f"mismas sumas de verificacion ({salidas[0][2]['suma_salida']})")


def test_kernel_compiled_not_interpreted():
    from triton.runtime.jit import JITFunction

    from vllm.idiotsavant.vivo.cabeza_i8_kernels import capa_i8_kernel

    assert isinstance(capa_i8_kernel, JITFunction)
    n = sum(len(c[0]) for c in capa_i8_kernel.device_caches.values())
    print(f"capa_i8_kernel: compilado para la placa, {n} variantes")
    assert n > 0


class _Memoria:
    """Only the counters the layer reads (``memoria.Memoria.cuentas``)."""

    def __init__(self, dev: str) -> None:
        from vllm.idiotsavant.vivo.memoria import CLASES, CUENTAS

        self.cuentas = torch.zeros((2, 3, 4, len(CLASES), len(CUENTAS)),
                                   dtype=torch.int64, device=dev)
        self.i = CUENTAS.index("borrador")

    def sumar(self, aceptadas: int, rechazadas: int) -> None:
        from vllm.idiotsavant.vivo import opciones

        self.cuentas[opciones.VIVO, 1, 2, 0, self.i] += aceptadas
        self.cuentas[opciones.VIVO, 2, 0, 1, self.i] += rechazadas


def _grafo(w, x):
    """A CUDA graph of the draft head recorded with whatever slot is in service."""
    w.quant_method.apply(w, x)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    corriente = torch.cuda.Stream()
    with torch.cuda.stream(corriente):
        w.quant_method.apply(w, x)
        torch.cuda.synchronize()
        with torch.cuda.graph(g, stream=corriente):
            y = w.quant_method.apply(w, x)
    return g, y


def _referencia(base, x, p):
    from vllm.idiotsavant import a8_q4
    from vllm.idiotsavant import lm_head_int8_q4 as L

    if p is None:
        return _bits(base.quant_method.apply(base, x))
    xq, sx = a8_q4.q8_cuda(x, base.q4i8_signos, base.q4i8_gscale)
    xq2 = torch.from_numpy(CF.emular(xq.cpu().numpy(), p)).cuda()
    return _bits(L.emular(xq2, sx, base.q4i8_q, base.q4i8_s))


def test_service_accounting_keeps_graph_bits_on_gpu():
    from vllm.idiotsavant.vivo.cabeza_i8 import CabezaI8

    rng = np.random.default_rng(17)
    base = _cabeza(rng, "cuda")
    mem = _Memoria("cuda")
    capa = CabezaI8(64, torch.device("cuda"), mem)
    w = _envolver(base, capa)
    x = _x(rng, 28, "cuda")
    g, y = _grafo(w, x)
    p1, p2 = _pesos(rng), _pesos(rng)
    refs = {0: _referencia(base, x, None), 11: _referencia(base, x, p1),
            12: _referencia(base, x, p2)}
    prueba = {"nueva": 0.71, "anterior": 0.64, "margen": 0.01, "superior": 0.05,
              "pedidos": 9, "posiciones": 1500, "contra": 0}

    def paso(version):
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(_bits(y), refs[version]), version

    paso(0)
    mem.sumar(30, 70)                                  # version 0 serving
    capa.orden({"accion": "cargar", "pesos": CF.pesos_a_orden(p1), "version": 11,
                "usar": True, "prueba": prueba})
    paso(11)
    mem.sumar(50, 50)                                  # version 11 serving
    capa.capa_metricas({"pensamiento": 1})             # read between steps
    paso(11)
    r = capa.orden({"accion": "descartado", "version": 12,
                    "prueba": {**prueba, "contra": 11}})
    assert "rechazo" not in r
    paso(11)
    capa.orden({"accion": "cargar", "pesos": CF.pesos_a_orden(p2), "version": 12,
                "usar": True, "prueba": {**prueba, "contra": 11}})
    paso(12)
    mem.sumar(8, 2)                                    # version 12 serving
    m = capa.capa_metricas({"pensamiento": 5})
    paso(12)
    assert m["actual"] == {"version": 12, "aceptacion": 0.8}
    assert m["anterior"] == {"version": 11, "aceptacion": 0.5}
    assert m["datos"] == {"pensamiento": 5}
    assert [h["version"] for h in m["historia"]] == [12, 11, 0]
    h11 = m["historia"][1]
    assert (h11["aceptadas"], h11["propuestas"]) == (50, 100)
    assert h11["prueba_nueva"] == 0.71 and h11["prueba_servida"] == 0.64
    assert h11["prueba_inferior"] == 0.01 and h11["contra"] == 0
    assert (m["historia"][2]["aceptadas"], m["historia"][2]["propuestas"]) == (30, 100)
    ctl = capa.control()
    assert ctl["descartados"] == 1 and ctl["anterior"] == 11 and ctl["cargados"] == 2
    capa.orden({"accion": "usar", "ranura": 0})
    paso(0)
    print("cuentas por version, historia, prueba y descartado: el grafo sigue dando "
          "los mismos bits en cada paso; aceptacion v12 0,8, v11 0,5, v0 0,3")


def test_slot_swap_under_generation_on_gpu():
    rng = np.random.default_rng(18)
    base = _cabeza(rng, "cuda")
    capa = _capa("cuda")
    w = _envolver(base, capa)
    x = _x(rng, 28, "cuda")
    g, y = _grafo(w, x)
    refs = {0: _referencia(base, x, None)}
    servida, cambios = 0, 0
    for paso in range(60):
        if paso and paso % 7 == 0:
            # an order between two steps, as ``vivo_orden`` comes between
            # ``execute_model`` calls on the same queue
            v = 100 + paso
            p = _pesos(rng)
            refs[v] = _referencia(base, x, p)
            libre = 2 if capa.usar == 1 else 1
            r = capa.orden({"accion": "cargar", "pesos": CF.pesos_a_orden(p),
                            "version": v, "usar": True})
            assert "rechazo" not in r and capa.usar == libre
            servida, cambios = v, cambios + 1
        if paso == 45:
            capa.orden({"accion": "usar", "ranura": 0})
            servida, cambios = 0, cambios + 1
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(_bits(y), refs[servida]), (paso, servida)
        assert int(capa.version_t.item()) == servida
    print(f"60 pasos con {cambios} cambios de version entre pasos: cada paso dio la "
          "capa en servicio en ese paso, sin pasos perdidos ni mezclados")
