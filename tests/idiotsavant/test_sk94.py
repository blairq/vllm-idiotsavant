# SPDX-License-Identifier: Apache-2.0
"""SK-94 (kernels/cuda/sk94_moe_entero.cu, vllm/idiotsavant/moe_entero_q4.py) en la
placa: los expertos del MoE W4A8 de 1 a 16 filas con la suma entera.

Que garantiza
-------------
Con los 257 expertos en el formato real (los de ``test_a8_q4._Moe``, formas de un
rango con TP=2), la entrada de SK-42bfr, el ruteo de SK-43bf y SK-23bf entre las dos
etapas; todos los bufers con basura alrededor (y basura con pinta de valida despues
de ``npp`` en ``orden`` y ``eids``), que tiene que quedar intacta:

* Bit a bit contra la emulacion (sk94_emu.py), gate_up y down, con 1, 2, 3, 8 y 16
  filas, y con otras grillas (1, 7 y 33 bloques).
* La propiedad buscada: cada fila da los MISMOS bits sola, en un lote de 8 con otras
  filas y con las filas en otro orden (gate_up y down); 20 repeticiones de cada lote
  dan siempre lo mismo. La misma comparacion con Marlin se imprime (``SK94 marlin
  fila sola/lote``): cuantos elementos cambia Marlin al pasar la fila de sola al lote.
* Contra Marlin (``moe_wna16_marlin_gemm`` con las mismas entradas), 1, 2, 8 y 16
  filas: no igualdad de bits; se imprime ``SK94 contra marlin`` con cuantos elementos
  difieren y la mayor diferencia en ulp de bf16, y se exige que cada salida este a
  medio ulp de bf16 (mas el fp32 intermedio) del valor exacto para SK-94 y, para
  Marlin, a eso mas 16 redondeos fp32 sobre la magnitud L1 de la suma.
* En un grafo CUDA (1 y 8 filas), repetido: los mismos bits que fuera del grafo.
* ``moe_nucleo`` con el camino activado: va por SK-94 hasta 16 filas y por Marlin con
  17; lo que cambia la salida del MoE contra hoy se imprime (``SK94 nucleo``).
* Recursos de ptxas y tiempos (``SK94 tiempo T=t``: us de las dos etapas por SK-94 y
  por Marlin, pesos de 4 capas distintas en fila, en grafo).
* gate_up con K partida entre los 8 warps (``sk94_moe_entero_gu8``, ``fino=True``; el
  modelo no la usa): los mismos bits que gate_up con 1, 2, 3, 8 y 16 filas, 4 grillas
  y 5 repeticiones (``SK94 gu8 T=t``), y su tiempo al lado (``SK94 tiempo gate_up``).
* Los pesos como operando A de la mma (``sk94_moe_entero_gua`` / ``downa``,
  ``variante="a"``; el modelo no las usa todavia): los mismos bits que gate_up y down
  con 1, 2, 3, 8 y 16 filas al azar y con 2, 4 y 8 filas que comparten expertos como
  en el modelo (13, 22 y 36 distintos: ``datos/t/ruteo.tsv``), 5 grillas y 5
  repeticiones (``SK94a bits``); y los tiempos de las dos etapas, simple / pesos en A
  (2 y 3 bloques por SM) / Marlin (``SK94a tiempo T=t``).

    lanzar_q4.py pruebas test_sk94.py --fondo
"""

import pathlib
import sys

import numpy as np
import pytest
import torch

QL = pathlib.Path(__file__).resolve().parents[2] / "tools/idiotsavant/qwen4_looped"
sys.path.insert(0, str(QL))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import sk94_emu as emu  # noqa: E402

if not torch.cuda.is_available():
    pytest.skip("sin placa", allow_module_level=True)

DEV = "cuda"
MARGEN = 4096
REPETICIONES = 20


@pytest.fixture(scope="module")
def moe():
    import test_a8_q4 as ta

    from vllm.idiotsavant import moe_q4

    moe_q4.trabajo(torch.device(DEV))
    m = ta._Moe(31)
    m.sg = ta._signos()
    m.cache = {"gu": {}, "down": {}}
    return m


def _x(filas, semilla):
    g = torch.Generator(device=DEV).manual_seed(semilla)
    x = torch.randn((filas, 2048), generator=g, device=DEV) * torch.exp(
        torch.rand((filas, 1), generator=g, device=DEV) * 4 - 2
    )
    return x.bfloat16()


class _Margen:
    """Un tensor [forma] de ``dtype`` en medio de un bufer con basura a los lados."""

    def __init__(self, forma, dtype, semilla, contenido=None):
        n = int(np.prod(forma))
        b = torch.empty(n + 2 * MARGEN, dtype=dtype, device=DEV)
        g = torch.Generator(device=DEV).manual_seed(semilla)
        bruto = b.view(torch.uint8)
        bruto.copy_(torch.randint(0, 256, bruto.shape, generator=g, device=DEV,
                                  dtype=torch.uint8))
        self.buf = b
        self.t = b[MARGEN:MARGEN + n].view(forma)
        if contenido is not None:
            self.t.copy_(contenido.reshape(forma))
        self.antes = bruto.clone()
        self.n = n * b.element_size()

    def intacto(self, salida=False) -> bool:
        ahora, m = self.buf.view(torch.uint8), MARGEN * self.buf.element_size()
        lados = torch.equal(ahora[:m], self.antes[:m]) and torch.equal(
            ahora[m + self.n:], self.antes[m + self.n:])
        return lados and (salida or torch.equal(ahora, self.antes))


def _ruteo(moe, x):
    """SK-42bfr + SK-43bf; ``orden`` y ``eids`` con basura valida despues de npp."""
    from vllm.idiotsavant import a8_q4, moe_q4

    t = x.shape[0]
    xr, q1, e1 = a8_q4.q8r_cuda(x, moe.sg, moe.g1)
    ids, pesos, orden, eids, npp = moe_q4.router_sk(xr, moe.wr, a8_q4.LB_INT8)
    torch.cuda.synchronize()
    n = int(npp.item())
    assert n % 16 == 0 and 16 <= n <= 16 * (8 * t + 1)
    g = torch.Generator(device=DEV).manual_seed(5)
    orden[n:] = torch.randint(0, t * 9, (orden.numel() - n,), generator=g, device=DEV,
                              dtype=torch.int32)
    eids[n // 16:] = torch.randint(0, 257, (eids.numel() - n // 16,), generator=g,
                                   device=DEV, dtype=torch.int32)
    return dict(t=t, q1=q1, e1=e1, ids=ids, pesos=pesos, orden=orden, eids=eids,
                npp=npp)


def _sk94(moe, r, bloques=None):
    """Las dos etapas por SK-94 con margenes; (c1, q2, e2, c3) y que nada se piso."""
    from vllm.idiotsavant import a8_q4, moe_entero_q4

    t, m = r["t"], moe.a8
    q1 = _Margen((t, 2048), torch.int8, 1, r["q1"])
    e1 = _Margen((t, 1), torch.float32, 2, r["e1"])
    c1 = _Margen((t * 9, 512), torch.bfloat16, 3)
    moe_entero_q4.expertos_cuda("gu", q1.t, e1.t, m["w1"], m["w1_scale"], r["orden"],
                                r["eids"], r["npp"], c1.t, bloques=bloques)
    q2s, e2s = a8_q4.silu_q8_cuda(c1.t, moe.g2)
    q2 = _Margen((t * 9, 256), torch.int8, 4, q2s)
    e2 = _Margen((t * 9, 1), torch.float32, 5, e2s)
    pesos = _Margen((t, 9), torch.float32, 6, r["pesos"])
    c3 = _Margen((t * 9, 2048), torch.bfloat16, 7)
    moe_entero_q4.expertos_cuda("down", q2.t, e2.t, m["w2"], m["w2_scale"], r["orden"],
                                r["eids"], r["npp"], c3.t, pesos.t, bloques=bloques)
    torch.cuda.synchronize()
    assert all(x.intacto() for x in (q1, e1, q2, e2, pesos))
    assert c1.intacto(salida=True) and c3.intacto(salida=True)
    return c1.t.clone(), q2s, e2s, c3.t.clone()


def _bits(y):
    return y.contiguous().view(torch.int16).cpu().numpy().view(np.uint16)


def _np(t):
    return t.cpu().numpy()


def _emu(moe, r, entrada, q, esc, pesos=None):
    m = moe.a8
    w, s = (m["w1"], m["w1_scale"]) if entrada == "gu" else (m["w2"], m["w2_scale"])
    y, escrita = emu.expertos(
        _np(q), _np(esc), _np(w), _np(s.view(torch.int16)), _np(r["orden"]),
        _np(r["eids"]), int(r["npp"].item()), 9 if entrada == "gu" else 1,
        None if pesos is None else _np(pesos), cache=moe.cache[entrada])
    assert escrita.all()
    return y


@pytest.mark.parametrize("filas", [1, 2, 3, 8, 16])
def test_bit_a_bit_con_la_emulacion(moe, filas):
    r = _ruteo(moe, _x(filas, 40 + filas))
    c1, q2, e2, c3 = _sk94(moe, r)
    np.testing.assert_array_equal(_bits(c1), _emu(moe, r, "gu", r["q1"], r["e1"]))
    np.testing.assert_array_equal(
        _bits(c3), _emu(moe, r, "down", q2, e2, r["pesos"]))
    for bloques in (1, 7, 33):
        d1, _, _, d3 = _sk94(moe, r, bloques)
        assert torch.equal(d1.view(torch.int16), c1.view(torch.int16)), bloques
        assert torch.equal(d3.view(torch.int16), c3.view(torch.int16)), bloques


def _marlin(moe, r, q2=None, e2=None):
    """gate_up (o down con q2, e2) por moe_wna16_marlin_gemm, como a8_q4.moe_nucleo."""
    from vllm import _custom_ops as ops
    from vllm.idiotsavant import a8_q4, moe_q4

    t, m = r["t"], moe.a8
    comun = dict(
        workspace=m["workspace"], sorted_token_ids=r["orden"], expert_ids=r["eids"],
        num_tokens_past_padded=r["npp"], topk_weights=r["pesos"],
        moe_block_size=moe_q4.bloque_marlin(t, a8_q4.LB_INT8),
        b_q_type=m["quant_type"], is_k_full=True, use_atomic_add=False,
        use_fp32_reduce=True, is_zp_float=False,
    )
    if q2 is None:
        c = torch.empty((t * 9, 512), dtype=torch.bfloat16, device=DEV)
        return ops.moe_wna16_marlin_gemm(
            r["q1"], c, m["w1"], None, m["w1_scale"], r["e1"], None, None, None, None,
            top_k=9, mul_topk_weights=False, size_m=t, size_n=512, size_k=2048,
            **comun)
    c = torch.empty((t * 9, 2048), dtype=torch.bfloat16, device=DEV)
    return ops.moe_wna16_marlin_gemm(
        q2, c, m["w2"], None, m["w2_scale"], e2, None, None, None, None,
        top_k=1, mul_topk_weights=True, size_m=t * 9, size_n=2048, size_k=256,
        **comun)


def _fila(c, i):
    return c.view(-1, 9, c.shape[-1])[i].contiguous().view(torch.int16)


def test_la_fila_no_depende_del_lote_ni_del_orden(moe):
    """Lo que se busca: la fila i da los MISMOS bits sola, en un lote de 8 y con las
    filas en otro orden. 20 repeticiones de cada lote. Marlin, con las mismas
    entradas, se imprime al lado."""
    x = _x(8, 77)
    perm = [5, 2, 7, 0, 3, 6, 1, 4]
    lotes = {"lote": x, "permutado": x[perm].contiguous()}
    res, mar = {}, {}
    for nombre, xs in lotes.items():
        r = _ruteo(moe, xs)
        res[nombre] = (r, *_sk94(moe, r))
        for _ in range(REPETICIONES - 1):
            c1, _, _, c3 = _sk94(moe, r)
            assert torch.equal(c1.view(torch.int16), res[nombre][1].view(torch.int16))
            assert torch.equal(c3.view(torch.int16), res[nombre][4].view(torch.int16))
        mar[nombre] = (_marlin(moe, r).clone(),
                       _marlin(moe, r, res[nombre][2], res[nombre][3]).clone())
    r, c1, q2, e2, c3 = res["lote"]
    rp, p1, _, _, p3 = res["permutado"]
    distintos = {"sola gu": 0, "sola down": 0, "orden gu": 0, "orden down": 0}
    for j, i in enumerate(perm):
        # el ruteo y la entrada de la fila no dependen del lote (SK-42bfr, SK-43bf)
        assert torch.equal(rp["ids"][j], r["ids"][i])
        assert torch.equal(rp["q1"][j], r["q1"][i])
        assert torch.equal(_fila(p1, j), _fila(c1, i)), ("gate_up permutado", i)
        assert torch.equal(_fila(p3, j), _fila(c3, i)), ("down permutado", i)
        distintos["orden gu"] += int((_fila(mar["permutado"][0], j)
                                      != _fila(mar["lote"][0], i)).sum())
        distintos["orden down"] += int((_fila(mar["permutado"][1], j)
                                        != _fila(mar["lote"][1], i)).sum())
    for i in range(8):
        rs = _ruteo(moe, x[i:i + 1].contiguous())
        assert torch.equal(rs["ids"][0], r["ids"][i])
        s1, sq2, se2, s3 = _sk94(moe, rs)
        for _ in range(REPETICIONES - 1):
            t1, _, _, t3 = _sk94(moe, rs)
            assert torch.equal(t1.view(torch.int16), s1.view(torch.int16))
            assert torch.equal(t3.view(torch.int16), s3.view(torch.int16))
        assert torch.equal(_fila(s1, 0), _fila(c1, i)), ("gate_up sola", i)
        assert torch.equal(_fila(s3, 0), _fila(c3, i)), ("down sola", i)
        distintos["sola gu"] += int((_fila(_marlin(moe, rs), 0)
                                     != _fila(mar["lote"][0], i)).sum())
        distintos["sola down"] += int((_fila(_marlin(moe, rs, sq2, se2), 0)
                                       != _fila(mar["lote"][1], i)).sum())
    print(f"\nSK94 fila sola/lote/orden: 0 elementos distintos en 8 filas (gate_up "
          f"{8 * 9 * 512}, down {8 * 9 * 2048}), {REPETICIONES} repeticiones")
    print(f"SK94 marlin fila sola/lote: gate_up {distintos['sola gu']} de "
          f"{8 * 9 * 512} distintos, down {distintos['sola down']} de {8 * 9 * 2048}; "
          f"otro orden: gate_up {distintos['orden gu']}, down "
          f"{distintos['orden down']}")


def _exacto(moe, r, entrada, q, esc, pesos=None):
    """(valor exacto float64, magnitud L1 float64) de cada salida."""
    m = moe.a8
    w, s = (m["w1"], m["w1_scale"]) if entrada == "gu" else (m["w2"], m["w2_scale"])
    topk = 9 if entrada == "gu" else 1
    acc, l1, escrita = emu.sumas(
        _np(q), _np(w), _np(s.view(torch.int16)), _np(r["orden"]), _np(r["eids"]),
        int(r["npp"].item()), topk, cache=moe.cache[entrada])
    assert escrita.all()
    f = np.repeat(_np(esc).astype(np.float64).reshape(-1), topk)[:, None]
    if pesos is not None:
        pb = emu.bf16_a_f32(emu.bits_bf16(_np(pesos).reshape(-1)))
        f = f * pb.astype(np.float64)[:, None]
    return acc * f, l1 * f


def _ulp(v):
    """Medio ulp de bf16 de |v| (float64)."""
    return np.ldexp(1.0, np.frexp(np.abs(v))[1] - 9)


@pytest.mark.parametrize("filas", [1, 2, 8, 16])
def test_contra_marlin(moe, filas):
    """No hay igualdad de bits con Marlin (corta K y suma parciales en fp32): se mide
    la diferencia y se acota contra el valor exacto. down lleva dos redondeos a bf16
    (la salida y el producto por el peso): un ulp entero de margen."""
    r = _ruteo(moe, _x(filas, 60 + filas))
    c1, q2, e2, c3 = _sk94(moe, r)
    casos = (("gu", c1, _marlin(moe, r), r["q1"], r["e1"], None, 1.0),
             ("down", c3, _marlin(moe, r, q2, e2), q2, e2, r["pesos"], 3.0))
    for entrada, nuestro, marlin, q, esc, pesos, medios in casos:
        exacto, l1 = _exacto(moe, r, entrada, q, esc, pesos)
        ys = nuestro.float().cpu().numpy().astype(np.float64)
        ym = marlin.float().cpu().numpy().astype(np.float64)
        dif = (nuestro.view(torch.int16).int() - marlin.view(torch.int16).int()).abs()
        dif = dif.cpu().numpy()
        f, c = np.unravel_index(int(dif.argmax()), dif.shape)
        print(f"\nSK94 contra marlin {entrada} T={filas}: {int((dif > 0).sum())} de "
              f"{dif.size} distintos, {int((dif > 1).sum())} con mas de 1 ulp; max "
              f"{int(dif[f, c])} ulp de bf16 en fila {f} columna {c}: sk94 "
              f"{ys[f, c]:.6g} marlin {ym[f, c]:.6g} exacto {exacto[f, c]:.6g} L1 "
              f"{l1[f, c]:.6g}")
        tope = medios * _ulp(exacto) * (1 + 2.0**-15) + 1e-30
        assert np.all(np.abs(ys - exacto) <= tope), entrada
        tope_m = medios * _ulp(ym) + 16 * 2.0**-24 * l1 + 1e-30
        malos = np.abs(ym - exacto) > tope_m
        assert not malos.any(), (entrada, int(malos.sum()), np.argwhere(malos)[:4])


@pytest.mark.parametrize("filas", [1, 8])
def test_en_grafo(moe, filas):
    from vllm.idiotsavant import a8_q4, moe_entero_q4

    r = _ruteo(moe, _x(filas, 90 + filas))
    c1, _, _, c3 = _sk94(moe, r)
    m = moe.a8
    y1 = torch.empty((filas * 9, 512), dtype=torch.bfloat16, device=DEV)
    y3 = torch.empty((filas * 9, 2048), dtype=torch.bfloat16, device=DEV)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        moe_entero_q4.expertos_cuda("gu", r["q1"], r["e1"], m["w1"], m["w1_scale"],
                                    r["orden"], r["eids"], r["npp"], y1)
        q2, e2 = a8_q4.silu_q8_cuda(y1, moe.g2)
        moe_entero_q4.expertos_cuda("down", q2, e2, m["w2"], m["w2_scale"],
                                    r["orden"], r["eids"], r["npp"], y3, r["pesos"])
    for _ in range(5):
        y1.fill_(float("nan"))
        y3.fill_(float("nan"))
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(y1.view(torch.int16), c1.view(torch.int16))
        assert torch.equal(y3.view(torch.int16), c3.view(torch.int16))


def test_moe_nucleo_con_el_camino_activado(moe, monkeypatch):
    """a8_q4.moe_nucleo con SK-94 activado: hasta 16 filas cambia (poco) contra hoy y
    cada fila deja de depender del lote; con 17 es Marlin, igual que hoy."""
    from vllm.idiotsavant import a8_q4, moe_entero_q4

    def nucleo(x):
        y = a8_q4.moe_nucleo(x, moe.wr, moe.a8, moe.sg, moe.g1, moe.g2)
        torch.cuda.synchronize()
        return y.clone()

    x8, x17 = _x(8, 123), _x(17, 124)
    hoy8, hoy17 = nucleo(x8), nucleo(x17)
    for e in ("gu", "down"):
        moe_entero_q4._kernel(e)
    monkeypatch.setattr(moe_entero_q4, "_ACTIVO", [True])
    y8, y17 = nucleo(x8), nucleo(x17)
    assert torch.equal(y17.view(torch.int16), hoy17.view(torch.int16))
    solas = torch.cat([nucleo(x8[i:i + 1].contiguous()) for i in range(8)])
    assert torch.equal(solas.view(torch.int16), y8.view(torch.int16))
    d = (y8.double() - hoy8.double()).abs()
    rel = float(d.max() / hoy8.double().abs().max())
    dist = int((y8.view(torch.int16) != hoy8.view(torch.int16)).sum())
    print(f"\nSK94 nucleo T=8: {dist} de {y8.numel()} elementos distintos de hoy "
          f"(Marlin); diferencia maxima {float(d.max()):.6g} ({rel:.3e} del maximo de "
          "la salida)")
    assert rel < 2e-2


def _gu8(moe, r, bloques=None):
    """gate_up con K partida entre los 8 warps (fino=True), con margenes."""
    from vllm.idiotsavant import moe_entero_q4

    t, m = r["t"], moe.a8
    q1 = _Margen((t, 2048), torch.int8, 11, r["q1"])
    e1 = _Margen((t, 1), torch.float32, 12, r["e1"])
    c1 = _Margen((t * 9, 512), torch.bfloat16, 13)
    moe_entero_q4.expertos_cuda("gu", q1.t, e1.t, m["w1"], m["w1_scale"], r["orden"],
                                r["eids"], r["npp"], c1.t, bloques=bloques, fino=True)
    torch.cuda.synchronize()
    assert q1.intacto() and e1.intacto() and c1.intacto(salida=True)
    return c1.t.clone()


@pytest.mark.parametrize("filas", [1, 2, 3, 8, 16])
def test_k_partida_en_8_warps_da_los_mismos_bits(moe, filas):
    """sk94_moe_entero_gu8 (una tarea por bloque, los grupos de K repartidos entre los
    8 warps, suma int64 tras una barrera): la misma suma entera en otro orden, asi que
    los mismos bits que gate_up, con cualquier grilla y repetido."""
    r = _ruteo(moe, _x(filas, 400 + filas))
    c1 = _sk94(moe, r)[0].view(torch.int16)
    for bloques in (None, 1, 7, 33):
        for _ in range(5):
            assert torch.equal(_gu8(moe, r, bloques).view(torch.int16), c1), bloques
    print(f"\nSK94 gu8 T={filas}: iguales a gate_up en {c1.numel()} elementos, 4 "
          "grillas, 5 repeticiones")


def test_tiempos_k_partida(moe):
    """us de gate_up solo, una tarea por warp contra K partida entre los 8 warps, con
    4 capas de pesos distintos en fila, en un grafo CUDA."""
    import test_a8_q4 as ta

    from vllm.idiotsavant import moe_entero_q4

    capas = [moe, *(ta._Moe(70 + i) for i in range(3))]
    print()
    for filas in (1, 2, 4, 8, 16):
        r = _ruteo(moe, _x(filas, 500 + filas))
        y1 = torch.empty((filas * 9, 512), dtype=torch.bfloat16, device=DEV)

        def gu(c, fino):
            a = c.a8
            moe_entero_q4.expertos_cuda("gu", r["q1"], r["e1"], a["w1"],
                                        a["w1_scale"], r["orden"], r["eids"],
                                        r["npp"], y1, fino=fino)

        us1 = ta._us([lambda c=c: gu(c, False) for c in capas])
        us8 = ta._us([lambda c=c: gu(c, True) for c in capas])
        n = int(r["npp"].item()) // 16
        print(f"SK94 tiempo gate_up T={filas}: {n} bloques del MoE | por warp us "
              f"{us1:.2f} | K en 8 warps us {us8:.2f}")
        assert us1 > 0 and us8 > 0


# --------------------------------------------- los pesos como operando A de la mma

# expertos distintos (sin el compartido) con R filas seguidas en el modelo real: media
# de las 40 capas de datos/t/ruteo.tsv (B7 de PRUEBAS_GPU.md), redondeada
DISTINTOS_MODELO = {1: 8, 2: 13, 4: 22, 8: 36}


def _ruteo_fijo(moe, x, distintos, semilla):
    """Como ``_ruteo`` pero con los expertos elegidos a mano: las filas se reparten
    ``distintos`` expertos (8 por fila, todos usados), como comparten expertos las
    filas seguidas del modelo. Indices por la emulacion de SK-43bf."""
    import sk43bf_emu

    from vllm.idiotsavant import a8_q4

    t = x.shape[0]
    assert 8 <= distintos <= 8 * t
    rg = np.random.default_rng(semilla)
    pozo = rg.permutation(256)[:distintos]
    ids = np.empty((t, 9), np.int64)
    for i in range(t):
        if 8 * i < distintos:
            ids[i, :8] = pozo[(8 * i + np.arange(8)) % distintos]
        else:
            ids[i, :8] = rg.permutation(pozo)[:8]
    ids[:, 8] = 256
    assert len(set(ids[:, :8].ravel().tolist())) == distintos
    o, ei, n = sk43bf_emu.indices(ids, 4)
    assert n == 16 * (distintos + 1), (n, distintos)
    _, q1, e1 = a8_q4.q8r_cuda(x, moe.sg, moe.g1)
    g = torch.Generator(device=DEV).manual_seed(semilla)
    orden = torch.randint(0, t * 9, (4192,), generator=g, device=DEV,
                          dtype=torch.int32)
    eids = torch.randint(0, 257, (272,), generator=g, device=DEV, dtype=torch.int32)
    orden[:n] = torch.from_numpy(np.asarray(o, np.int32)).to(DEV)
    eids[:n // 16] = torch.from_numpy(np.asarray(ei, np.int32)).to(DEV)
    pesos = torch.rand((t, 9), generator=g, device=DEV) * 0.2 + 0.01
    torch.cuda.synchronize()
    return dict(t=t, q1=q1, e1=e1, ids=torch.from_numpy(ids).to(DEV), pesos=pesos,
                orden=orden, eids=eids,
                npp=torch.tensor([n], dtype=torch.int32, device=DEV))


def _sk94a(moe, r, q2s, e2s, bloques=None):
    """Las dos etapas por las entradas ``a`` (pesos en A), con margenes; down con la
    misma entrada que la version simple (q2s, e2s)."""
    from vllm.idiotsavant import moe_entero_q4

    t, m = r["t"], moe.a8
    q1 = _Margen((t, 2048), torch.int8, 21, r["q1"])
    e1 = _Margen((t, 1), torch.float32, 22, r["e1"])
    c1 = _Margen((t * 9, 512), torch.bfloat16, 23)
    moe_entero_q4.expertos_cuda("gu", q1.t, e1.t, m["w1"], m["w1_scale"], r["orden"],
                                r["eids"], r["npp"], c1.t, bloques=bloques,
                                variante="a")
    q2 = _Margen((t * 9, 256), torch.int8, 24, q2s)
    e2 = _Margen((t * 9, 1), torch.float32, 25, e2s)
    pesos = _Margen((t, 9), torch.float32, 26, r["pesos"])
    c3 = _Margen((t * 9, 2048), torch.bfloat16, 27)
    moe_entero_q4.expertos_cuda("down", q2.t, e2.t, m["w2"], m["w2_scale"], r["orden"],
                                r["eids"], r["npp"], c3.t, pesos.t, bloques=bloques,
                                variante="a")
    torch.cuda.synchronize()
    assert all(x.intacto() for x in (q1, e1, q2, e2, pesos))
    assert c1.intacto(salida=True) and c3.intacto(salida=True)
    return c1.t.clone(), c3.t.clone()


def _iguales_a(moe, r, nombre):
    c1, q2, e2, c3 = _sk94(moe, r)
    for bloques in (None, 1, 7, 33, 3 * 82):
        for _ in range(5):
            a1, a3 = _sk94a(moe, r, q2, e2, bloques)
            assert torch.equal(a1.view(torch.int16), c1.view(torch.int16)), bloques
            assert torch.equal(a3.view(torch.int16), c3.view(torch.int16)), bloques
    n = int(r["npp"].item()) // 16
    print(f"\nSK94a bits {nombre}: {n} bloques del MoE, iguales a gate_up y down en "
          f"{c1.numel()} + {c3.numel()} elementos, 5 grillas, 5 repeticiones")


@pytest.mark.parametrize("filas", [1, 2, 3, 8, 16])
def test_pesos_en_a_da_los_mismos_bits(moe, filas):
    """sk94_moe_entero_gua / downa (los pesos como operando A de la mma, el bloque del
    MoE por mitades): la misma suma entera, los mismos bits que gate_up y down, con
    cualquier grilla y repetido. Con 16 filas trabajan las dos mitades."""
    _iguales_a(moe, _ruteo(moe, _x(filas, 600 + filas)), f"T={filas} al azar")


@pytest.mark.parametrize("filas", [2, 4, 8])
def test_pesos_en_a_con_expertos_compartidos(moe, filas):
    """Lo mismo con las filas compartiendo expertos como en el modelo."""
    d = DISTINTOS_MODELO[filas]
    r = _ruteo_fijo(moe, _x(filas, 700 + filas), d, 700 + filas)
    _iguales_a(moe, r, f"T={filas} con {d} expertos distintos")


def test_tiempos_pesos_en_a(moe):
    """us de gate_up + down de una capa (solo los dos kernels; 4 capas de pesos
    distintos en fila, en un grafo CUDA): la version simple, los pesos en A (con 2 y
    con 3 bloques de CUDA por SM) y Marlin. Filas al azar (casi no comparten
    expertos) y filas que comparten expertos como en el modelo."""
    import test_a8_q4 as ta

    from vllm.idiotsavant import moe_entero_q4

    capas = [moe, *(ta._Moe(90 + i) for i in range(3))]
    sms = moe_entero_q4._sms(torch.device(DEV))
    print()
    casos = [(t, "al azar", None) for t in (1, 2, 4, 8)]
    casos += [(t, "como el modelo", DISTINTOS_MODELO[t]) for t in (2, 4, 8)]
    for filas, nombre, d in casos:
        x = _x(filas, 800 + filas)
        r = _ruteo(moe, x) if d is None else _ruteo_fijo(moe, x, d, 800 + filas)
        _, q2, e2, _ = _sk94(moe, r)
        y1 = torch.empty((filas * 9, 512), dtype=torch.bfloat16, device=DEV)
        y3 = torch.empty((filas * 9, 2048), dtype=torch.bfloat16, device=DEV)

        def nuestro(c, variante, bloques):
            a = c.a8
            moe_entero_q4.expertos_cuda(
                "gu", r["q1"], r["e1"], a["w1"], a["w1_scale"], r["orden"], r["eids"],
                r["npp"], y1, bloques=bloques, variante=variante)
            moe_entero_q4.expertos_cuda(
                "down", q2, e2, a["w2"], a["w2_scale"], r["orden"], r["eids"],
                r["npp"], y3, r["pesos"], bloques=bloques, variante=variante)

        def hoy(c):
            _marlin(c, r)
            _marlin(c, r, q2, e2)

        def us(variante, bloques=None):
            return ta._us([lambda c=c: nuestro(c, variante, bloques) for c in capas])

        simple, a2, a3 = us(""), us("a"), us("a", 3 * sms)
        usm = ta._us([lambda c=c: hoy(c) for c in capas])
        n = int(r["npp"].item()) // 16
        print(f"SK94a tiempo T={filas} {nombre}: {n} bloques del MoE | simple us "
              f"{simple:.2f} | pesos en A us {a2:.2f} | pesos en A con 3 bloques por "
              f"SM us {a3:.2f} | marlin us {usm:.2f}")
        assert min(simple, a2, a3, usm) > 0


def test_recursos():
    from vllm.idiotsavant import moe_entero_q4

    print(f"\nSK94 recursos gu8: {moe_entero_q4._kernel('gu8').recursos()}")
    for e in ("gua", "downa"):
        print(f"\nSK94 recursos {e}: {moe_entero_q4._kernel(e).recursos()}")
    for e in ("gu", "down"):
        print(f"\nSK94 recursos {e}: {moe_entero_q4._kernel(e).recursos()}")


def test_tiempos(moe):
    """us de las dos etapas de expertos (sin router ni SK-23bf), SK-94 contra Marlin,
    con 4 capas de pesos distintos en fila (no quedan en la L2) en un grafo CUDA."""
    import test_a8_q4 as ta

    from vllm.idiotsavant import moe_entero_q4

    capas = [moe, *(ta._Moe(50 + i) for i in range(3))]
    print()
    for filas in (1, 2, 4, 8, 16):
        r = _ruteo(moe, _x(filas, 300 + filas))
        _, q2, e2, _ = _sk94(moe, r)
        y1 = torch.empty((filas * 9, 512), dtype=torch.bfloat16, device=DEV)
        y3 = torch.empty((filas * 9, 2048), dtype=torch.bfloat16, device=DEV)

        def nuestro(c):
            a = c.a8
            moe_entero_q4.expertos_cuda("gu", r["q1"], r["e1"], a["w1"],
                                        a["w1_scale"], r["orden"], r["eids"],
                                        r["npp"], y1)
            moe_entero_q4.expertos_cuda("down", q2, e2, a["w2"], a["w2_scale"],
                                        r["orden"], r["eids"], r["npp"], y3,
                                        r["pesos"])

        def hoy(c):
            _marlin(c, r)
            _marlin(c, r, q2, e2)

        us94 = ta._us([lambda c=c: nuestro(c) for c in capas])
        usm = ta._us([lambda c=c: hoy(c) for c in capas])
        n = int(r["npp"].item()) // 16
        print(f"SK94 tiempo T={filas}: {n} bloques del MoE | sk94 us {us94:.2f} | "
              f"marlin us {usm:.2f}")
        assert us94 > 0 and usm > 0
