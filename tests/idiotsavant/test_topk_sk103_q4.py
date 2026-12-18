# SPDX-License-Identifier: Apache-2.0
"""SK-103 (``VLLM_Q4_TOPK_SK``, ``vllm/idiotsavant/topk_sk103_q4.py``) en la placa.

Que garantiza:

- La misma mascara, bit a bit (``torch.equal`` de los logits despues), que
  ``apply_top_k_top_p`` de upstream (8 filas: su Triton) sobre logits con la forma
  real (8 filas x 248.320), despues de la temperatura y del ``apply_min_p`` de
  upstream: 300 lotes al azar (temperatura 0,35 / 0,7 / 1; min_p 0,08 / 0,06 / 0,02 /
  0, sin min_p la fila es densa y va a upstream; top_k 1 / 5 / 20 / 40 / 64; top_p 1,
  0,95, 0,9, 0,8, 0,5, al azar o justo la masa acumulada de los j primeros, que pone
  el corte en el borde; sobrevivientes en el primer bloque de 8192 o no, varios en un
  mismo bloque, logits que desbordan exp en upstream) y filas armadas para cada ruta:
  empates exactos en el borde del top-p (en un bloque y entre bloques), la biseccion
  sobre todo el vocabulario (upstream), el desborde, p = 1, fila densa.
- Que cada ruta de SK-103 se ejercito (``ruta`` por fila).
- Que lo que no entra (top_k > 64, menos de 8 filas, fp16) se decide sin la placa y
  va a upstream.
- Contratos ``// PTX-FP`` de los cuatro kernels contra el PTX que genera Triton.

Como correr (por el panel, con la placa libre):
    .venv/bin/python tools/idiotsavant/qwen4/lanzar_q4.py pruebas \
        tests/idiotsavant/test_topk_sk103_q4.py --fondo
"""

import importlib.util
import inspect
import pathlib

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita GPU")

DEV = "cuda"
V = 248320
R = 8
B0 = 8192


def _modulos():
    from vllm.idiotsavant import topk_sk103_q4 as sk
    from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p
    from vllm.v1.worker.gpu.sample.min_p import apply_min_p

    return sk, apply_top_k_top_p, apply_min_p


def _filas(gen, cfg):
    """[R, V] fp32: ruido + picos (los que sobreviven al min_p), / temperatura, y el
    min_p de upstream. ``cfg`` por fila: (temp, min_p, picos, en_b0, tope, mayor_b0);
    con ``mayor_b0`` el mayor de la fila va en el primer bloque (como en el modelo: con
    min_p el primer bloque suele tener un solo sobreviviente, el mas probable)."""
    x = torch.randn(R, V, generator=gen, device=DEV) * 2.5
    for r, (temp, _, picos, en_b0, tope, mayor_b0) in enumerate(cfg):
        n0 = int(round(picos * en_b0))
        pos = torch.cat([
            torch.randint(0, B0, (n0,), generator=gen, device=DEV),
            torch.randint(B0, V, (picos - n0,), generator=gen, device=DEV)])
        val = tope - torch.rand(picos, generator=gen, device=DEV) * 2.0
        x[r, pos] = val
        if mayor_b0:
            x[r, torch.randint(0, B0, (1,), generator=gen, device=DEV)] = tope + 0.5
        x[r] /= temp
    _, _, apply_min_p = _modulos()
    mp = torch.tensor([c[1] for c in cfg], dtype=torch.float32, device=DEV)
    apply_min_p(x, torch.arange(R, dtype=torch.int32, device=DEV), mp)
    return x


def _comparar(x, k, p):
    sk, apply_top_k_top_p, _ = _modulos()
    a = apply_top_k_top_p(x.clone(), k, p)
    b = sk.aplicar(x.clone(), k, p)
    e = sk._espacio(x.device, R, (V + sk.BLOCK_SIZE - 1) // sk.BLOCK_SIZE)
    rutas = e["ruta"][:R].tolist()
    distintas = [r for r in range(R) if not torch.equal(a[r], b[r])]
    return distintas, rutas, a, b


def _p_en_el_borde(x, r, gen):
    """La masa acumulada (fp32) de los j primeros de la fila: el corte del top-p cae
    justo en un borde."""
    fin = x[r][x[r] > -float("inf")].double()
    pr = torch.softmax(fin, 0).sort(descending=True).values.cumsum(0)
    j = int(torch.randint(0, max(len(pr) - 1, 1), (1,), generator=gen,
                          device=DEV).item())
    return float(np.float32(pr[j].item()))


def test_misma_mascara_al_azar():
    """300 lotes de 8 filas: la mascara de SK-103 es la de upstream, bit a bit."""
    gen = torch.Generator(device=DEV).manual_seed(20261217)
    rng = np.random.default_rng(20261217)
    vistas, con_min_p = {}, {}
    malas = []
    for lote in range(300):
        cfg = []
        for _ in range(R):
            cfg.append((float(rng.choice([0.35, 0.7, 1.0])),
                        float(rng.choice([0.08, 0.06, 0.02, 0.0], p=[.4, .3, .2, .1])),
                        int(rng.integers(1, 16)),
                        float(rng.choice([0.0, 0.0, 0.0, 0.3, 1.0])),
                        float(rng.uniform(8.0, 40.0)),
                        bool(rng.random() < 0.85)))
        x = _filas(gen, cfg)
        # 100: sobre el tope, la fila va a upstream con su k (ruta 0)
        k = torch.tensor(rng.choice([1, 5, 20, 40, 64, 100], size=R,
                                    p=[.15, .15, .3, .15, .15, .1]),
                         dtype=torch.int32, device=DEV)
        ps = []
        for r in range(R):
            u = rng.random()
            if u < 0.3:
                ps.append(_p_en_el_borde(x, r, gen))
            else:
                ps.append(float(rng.choice([1.0, 0.95, 0.9, 0.8, 0.5,
                                            rng.uniform(0.3, 0.999)])))
        p = torch.tensor(ps, dtype=torch.float32, device=DEV)
        distintas, rutas, _, _ = _comparar(x, k, p)
        kl = k.tolist()
        for r, ru in enumerate(rutas):
            vistas[ru] = vistas.get(ru, 0) + 1
            if cfg[r][1] > 0 and ps[r] < 1.0 and kl[r] <= 64:
                con_min_p[ru] = con_min_p.get(ru, 0) + 1
        if distintas:
            malas.append((lote, distintas, [rutas[r] for r in distintas],
                          [cfg[r] for r in distintas], [ps[r] for r in distintas]))
    resumen = (f"rutas por fila: {sorted(vistas.items())}; con min_p, p < 1 y "
               f"k <= 64: {sorted(con_min_p.items())}")
    assert not malas, f"mascara distinta de upstream: {malas[:5]}; {resumen}"
    for ru in (0, 1, 4, 5):
        assert vistas.get(ru, 0) > 0, f"ruta {ru} sin ejercitar: {resumen}"
    assert vistas.get(3, 0) == 0, resumen
    # la biseccion sobre todo el vocabulario propia, en la mayoria de las filas con
    # min_p (en el modelo, 81 %)
    assert con_min_p.get(5, 0) * 2 > sum(con_min_p.values()), resumen


def _fila(pos, val):
    f = torch.full((V,), -float("inf"), device=DEV)
    i = torch.tensor(pos, dtype=torch.long, device=DEV)
    f[i] = torch.tensor(val, dtype=torch.float32, device=DEV)
    return f


def test_rutas_construidas():
    """Una fila por ruta, con su codigo esperado y la mascara de upstream."""
    L = 20.0
    empates = [L, L - 1, L - 1, L - 1, L - 1]  # probs .405 y .149 x 4: p = .6 corta
    g7 = torch.Generator(device=DEV).manual_seed(7)
    dens = torch.randn(V, device=DEV, generator=g7)
    dens[torch.tensor([5, 6, 7, 8, 9000, 9001], device=DEV)] = 9.0
    casos = [
        # 4: empates en el borde del top-p, en bloques distintos (nada en el primero)
        (_fila([10000, 20000, 90000, 150000, 240000], empates), 20, 0.6, 4),
        # 4: los mismos empates dentro de un bloque
        (_fila([30001, 30002, 30005, 30007, 30100], empates), 20, 0.6, 4),
        # 4: 12 sobrevivientes en un mismo bloque (la suma del bloque en su orden)
        (_fila(list(range(40000, 40012)),
               (L - torch.linspace(0, 2.4, 12)).tolist()), 20, 0.9, 4),
        # 5: el mayor solo en el primer bloque: max_sample = el, ninguno atipico, la
        # biseccion sobre todo el vocabulario (propia, solo los bloques con finitos)
        (_fila([100, 20000, 90000, 150000, 240000], empates), 20, 0.6, 5),
        # 2: exp desborda (nada en el primer bloque: max_sample = 0, logits > 88)
        (_fila([20000, 30000, 40000], [100.0, 99.0, 98.5]), 20, 0.95, 2),
        # 1: p = 1
        (_fila([10, 20000], [L, L - 1]), 20, 1.0, 1),
        # 0: densa (top-k de verdad: upstream con su k), con empates en el k-esimo
        (dens, 5, 0.9, 0),
        # 0: todo -inf
        (_fila([], []), 20, 0.9, 0),
    ]
    x = torch.stack([c[0] for c in casos])
    distintas, rutas, _, _ = _comparar(
        x, torch.tensor([c[1] for c in casos], dtype=torch.int32, device=DEV),
        torch.tensor([c[2] for c in casos], dtype=torch.float32, device=DEV))
    esperadas = [c[3] for c in casos]
    assert rutas == esperadas, f"rutas {rutas}, esperadas {esperadas}"
    assert not distintas, f"filas distintas de upstream: {distintas}"


def test_fuera_de_alcance_va_a_upstream():
    """Lo que se decide sin leer la placa."""
    sk, _, _ = _modulos()
    x = torch.zeros(R, V, device=DEV)
    assert sk.en_alcance(x, np.full(R, 20))
    assert not sk.en_alcance(x, np.array([20] * 7 + [100]))
    assert not sk.en_alcance(x, np.array([20] * 7 + [0]))
    assert not sk.en_alcance(x[:7], np.full(7, 20))
    assert not sk.en_alcance(x.half(), np.full(R, 20))


def test_contratos_ptx_fp():
    """El punto flotante del PTX de cada kernel no supera su contrato."""
    sk, _, _ = _modulos()
    raiz = pathlib.Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location(
        "ptx_sin_fp", raiz / "tools/idiotsavant/ptx_sin_fp.py")
    psf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(psf)
    x = torch.randn(R, V, device=DEV)
    sk.aplicar(x, torch.full((R,), 20, dtype=torch.int32, device=DEV),
               torch.full((R,), 0.9, device=DEV))
    pactos = psf.contratos(inspect.getsource(sk))
    medidos, faltan = {}, []
    for clave in ("estad", "sumexp", "atipicos", "resolver"):
        nombre = f"_sk103_{clave}"
        m = psf.auditar(sk._compilados[clave].asm["ptx"])[nombre]
        medidos[nombre] = {c: m[c] for c in psf.CLASES if m[c]}
        texto, falla = psf.veredicto(m, pactos.get(nombre), psf.CLASES, True)
        if falla:
            faltan.append(f"{nombre} {texto}")
    print(f"medido: {medidos}")
    assert not faltan, f"contratos: {faltan}; medido: {medidos}"
