# SPDX-License-Identifier: Apache-2.0
"""Hoja contra el residuo del bloque, con temperatura (``VLLM_Q4_ARBOL_RESIDUO``,
DECISIONES 81, etapa T2), en la placa.

Que garantiza:

- La cadena cortada con -1 en las filas de hoja: ``rejection_sample`` de upstream
  (bloque) sobre las T filas del paso da lo mismo, bit a bit, que sobre solo las c
  filas de la cadena de cada pedido (c de 1 a 8, uno greedy).
- Exactitud en distribucion de todo el camino (SK-101 con la regla medible, el
  sorteo de la hoja, el bloque de upstream y el paso de rechazo recursivo por SK-104,
  ``residuo_sk104_q4.aceptar_residuo``, lo que corre en el engine; la referencia de
  torch paso esta prueba el 17-12 en a2c7c6c67c) con un modelo de Markov chico (8 tokens, p y q por
  token anterior; q es la distribucion de la que sale el borrador): 204.800 pasos por
  caso, y la marginal del 1.er token emitido y la conjunta de los tokens 1.o-3.o,
  4.o-5.o y 6.o-7.o (despues del paso se sigue con p) contra la exacta, con chi
  cuadrado (celdas con esperado < 5 juntas): pasa con el menor p-valor > 1e-4. Casos:
  p = q (el bloque acepta todo: el largo de la cadena es lo que se mide) y p != q
  (cortes y hojas), con la forma de SK-101 medible (tablas iniciales: siempre dos
  hojas, K = 5; con g = 0,05: la cadena de 7, de 6 o de 5 segun X<=3, y se afirma
  que se usaron K = 7 y alguna menor; con las tablas medidas de la version 4 de la
  capa, ``medible_tabla``, como las deja RECALIBRAR) y con la forma fija [0, 1]
  (calibracion). ``medible_unica`` (``VLLM_Q4_ARBOL_HOJA_UNICA``): el borrador con
  min_p 0,3 (q filtrada: en mas del 20 % de los pasos queda un solo candidato) y la
  hoja determinista de ``hoja_unica_q4.corregir`` (el segundo por el puntaje sin
  filtros) donde no hay otro candidato vivo; ademas de la estadistica, que SK-104
  evalue mas de 1000 de esas hojas y acepte mas de 100.
  Controles negativos, que la prueba tiene que ver (p-valor < 1e-6): la hoja colgada
  solo si su sorteo es el mejor alternativo, o solo si q'(x2) del x2 sorteado supera
  0,2 (p != q), y el largo de la cadena segun la probabilidad del propio nodo 6
  (p = q).

Como correr (por el panel, con la placa libre):
    .venv/bin/python tools/idiotsavant/qwen4/lanzar_q4.py pruebas \
        tests/idiotsavant/test_arbol_residuo_q4.py --fondo
"""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita GPU")

DEV = "cuda"
T = 8
K = 7
V = 8


def _mods():
    from vllm.idiotsavant import arbol_q4, arbol_runner_q4, residuo_q4
    from vllm.v1.worker.gpu.spec_decode import rejection_sampler_utils as rsu

    return arbol_q4, arbol_runner_q4, residuo_q4, rsu


def test_cadena_cortada_igual_a_upstream_con_c_filas():
    _, _, _, rsu = _mods()
    g = torch.Generator().manual_seed(1001)
    R, Vb = 48, 64
    c = torch.randint(1, T + 1, (R,), generator=g)
    c[0], c[1] = 1, T
    temp = (torch.rand(R, generator=g) + 0.4).float()
    temp[2] = 0.0
    seeds = torch.randint(0, 2**40, (R,), generator=g)
    base = torch.randint(100, 9000, (R,), generator=g)
    logits = torch.randn(R * T, Vb, generator=g) * 2
    dl = torch.randn(R, K, Vb, generator=g) * 2
    tok = torch.randint(0, Vb, (R, T), generator=g)
    # que el bloque acepte a veces: el borrador = el argmax del objetivo en la mitad
    tgt = (logits.view(R, T, Vb)).argmax(-1)
    mitad = torch.rand(R, T, generator=g) < 0.6
    tok[:, 1:] = torch.where(mitad[:, 1:], tgt[:, :-1], tok[:, 1:])
    f = torch.arange(T)
    pad = torch.where(f[None] < c[:, None], tok, torch.full_like(tok, -1))
    slots = torch.arange(R, dtype=torch.int32)

    def correr(filas, n):
        cu = torch.cat([torch.zeros(1, dtype=torch.long), n.cumsum(0)])
        exp = torch.repeat_interleave(slots, n)
        local = torch.cat([torch.arange(int(k)) for k in n])
        pos = torch.cat([base[r] + torch.arange(int(n[r])) for r in range(R)])
        return rsu.rejection_sample(
            logits[filas].to(DEV).contiguous(), dl.to(DEV).contiguous(),
            pad.reshape(-1)[filas].to(DEV).contiguous(), cu.to(DEV), pos.to(DEV),
            slots.to(DEV), exp.to(DEV), local.to(DEV), temp.to(DEV), seeds.to(DEV),
            K, use_block_verification=True)

    todas = torch.arange(R * T)
    s1, n1 = correr(todas, torch.full((R,), T))
    compactas = torch.cat([r * T + torch.arange(int(c[r])) for r in range(R)])
    s2, n2 = correr(compactas, c)
    s1, n1, s2, n2 = s1.cpu(), n1.cpu(), s2.cpu(), n2.cpu()
    assert torch.equal(n1, n2)
    for r in range(R):
        k = int(n1[r])
        assert s1[r, :k].tolist() == s2[r, :k].tolist(), r
    assert int((n1 > 1).sum()) > R // 4  # se acepto algo


# ───────────────────────── exactitud en distribucion ─────────────────────────

A0 = 3  # token de la raiz
TABLA_F_V4 = [0.228, 0.208, 0.246, 0.220, 0.224, 0.265, 0.308, 0.301, 0.314, 0.705]
TABLA_G_V4 = [0.135, 0.134, 0.232, 0.042, 0.288, 0.236, 0.276, 0.149, 0.182, 0.389]
LOTE = 4096
VUELTAS = 50  # 204.800 pasos


def _tablas(regimen: str):
    g = torch.Generator().manual_seed(77)
    lq = torch.log_softmax(torch.randn(V, V, generator=g) * 1.2, -1)
    if regimen == "p=q":
        return lq.clone(), lq
    lp = torch.log_softmax(lq + torch.randn(V, V, generator=g) * 0.9, -1)
    return lp, lq


def _forma_control(regla, aq, Q, X, alt):
    """Formas por pedido de los controles (en Python): ``fija`` [0, 1];
    ``p2_realizado``: hoja en 0 solo si su sorteo es el mejor alternativo del paso 0;
    ``f_cola``: [0, 1] (cadena de 5) si q(X_6) < 0,3, si no la cadena de 7."""
    i01 = aq.FORMAS.index((0, 1))
    i0 = aq.FORMAS.index((0,))
    R = X.shape[0]
    if regla == "fija":
        return torch.full((R,), i01, dtype=torch.int32, device=DEV)
    if regla == "p2_realizado":
        q0 = Q[X[:, 0]].clone()  # paso 0: de la raiz
        q0.scatter_(1, X[:, 1:2], -1.0)
        mejor = q0.argmax(1)
        return torch.where(alt[:, 0] == mejor, i0, 0).to(torch.int32)
    if regla == "p2_umbral":
        # la hoja en 0 solo si q'(x2) del x2 sorteado supera 0,2
        q0 = Q[X[:, 0]]
        x1p = q0.gather(1, X[:, 1:2]).squeeze(1)
        qp = q0.gather(1, alt[:, 0:1]).squeeze(1) / (1 - x1p).clamp_min(1e-12)
        return torch.where(qp > 0.2, i0, 0).to(torch.int32)
    if regla == "f_cola":
        p6 = Q[X[:, 5]].gather(1, X[:, 6:7]).squeeze(1)
        return torch.where(p6 < 0.3, i01, 0).to(torch.int32)
    raise ValueError(regla)


MIN_P_UNICA = 0.3  # min_p del borrador de ``medible_unica``


def _filtrar_min_p(lq: torch.Tensor, min_p: float) -> torch.Tensor:
    """log q con el min_p del borrador: -inf debajo de max + log(min_p), renormalizada
    (como el recorrido con filtros)."""
    corte = lq.max(-1, keepdim=True).values + torch.log(torch.tensor(min_p))
    f = torch.where(lq < corte, float("-inf"), lq)
    return torch.log_softmax(f, -1)


def _segundo_sin_filtro(lq_cruda, X, cand):
    """[R, KMAX] el segundo candidato de cada paso por el puntaje sin filtros (sin
    penalizaciones), como ``hoja_unica_q4.segundo``: el mayor que no es el token de
    la cadena, el primero en empate."""
    from vllm.idiotsavant import hoja_unica_q4 as hu

    R = X.shape[0]
    sc = lq_cruda[X[:, :K]]  # [R, K, V] (cand = 0..V-1)
    sc = sc.masked_fill(cand == X[:, 1:, None], float("-inf"))
    out = torch.zeros(R, hu.KMAX, dtype=torch.long, device=DEV)
    out[:, :K] = cand.gather(2, sc.argmax(-1, keepdim=True)).squeeze(-1)
    return out


def _control_unica(cont, lpd, lqd, X, tok, padre, base, num, acep, aq) -> None:
    """Por corte con la hoja determinista evaluada (la regla de SK-104, en fp64 y
    aparte): r'(x2) = max(p_tau p(x2) - q(x2), 0) / Z con q(x2) = 0; suma a
    ``cont`` los cortes, sus aceptadas (de SK-104), la suma de r'(x2) y la de
    r'(1 - r') (varianza de la cuenta)."""
    R = X.shape[0]
    f = torch.arange(T, device=DEV)
    pl = padre.long()
    cad = (pl == f - 1) | (f == 0)
    c = cad.sum(1)
    a = acep.bool()
    tau = num.long() - 1 - a.long()
    hoja = (~cad) & (pl == tau[:, None])
    hay = hoja.any(1)
    L = hoja.int().argmax(1)
    cierra = (base.long() + tau + 2) % aq.RATIO == 0
    tc = tau.clamp(0, K - 1)
    filas = torch.arange(R, device=DEV)
    x2 = tok[filas, L]
    x1 = tok[filas, (tau + 1).clamp(max=T - 1)]
    lq2 = lqd[X[filas, tc], x2]
    det = (x2 != x1) & (lq2 == float("-inf"))
    # p_tau: el producto acumulado del bloque hasta tau (como ``residuo_q4``)
    lpd64, lqd64 = lpd.double(), lqd.double()
    log_p = torch.zeros(R, dtype=torch.float64, device=DEV)
    log_tau = torch.zeros_like(log_p)
    for i in range(K):
        x = tok[:, i + 1]
        lp_i = lpd64[tok[:, i], x]
        lq_i = lqd64[X[:, i], x]
        log_p = torch.minimum(log_p + lp_i - lq_i, torch.zeros_like(log_p))
        log_tau = torch.where(tau == i + 1, log_p, log_tau)
    P = torch.exp(lpd64[X[filas, tc]] + log_tau[:, None])
    q = torch.exp(lqd64[X[filas, tc]])
    res = (P - q).clamp_min(0)
    Z = res.sum(1)
    ev = (tau < c - 1) & hay & ~cierra & det & (Z > 0)
    r2 = res[filas, x2] / Z.clamp_min(1e-300)
    cont["cortes_det"] += int(ev.sum())
    cont["acept_det"] += int((ev & a).sum())
    cont["suma_r"] += float(r2[ev].sum())
    cont["var_r"] += float((r2 * (1 - r2))[ev].sum())


def _paso(regla, lp, lq, gen, aq, ar, rq, rsu, semilla0, cont=None):
    """Un lote de LOTE pasos: los tokens emitidos [LOTE, 7] (completados con p).
    ``medible_unica``: el borrador con el min_p ``MIN_P_UNICA`` (a veces deja un solo
    candidato) y la hoja determinista (``hoja_unica_q4``); ``cont``: suma las hojas
    deterministas evaluadas y aceptadas y los pasos con un solo candidato."""
    R = LOTE
    unica = regla == "medible_unica"
    lq_cruda = lq.to(DEV)
    if unica:
        lq = _filtrar_min_p(lq, MIN_P_UNICA)
    P, Q = lp.exp().to(DEV), lq.exp().to(DEV)
    lpd, lqd = lp.to(DEV), lq.to(DEV)
    X = torch.empty(R, T, dtype=torch.long, device=DEV)  # X[:, 0] = raiz
    X[:, 0] = A0
    for s in range(1, T):
        X[:, s] = torch.multinomial(Q[X[:, s - 1]], 1, generator=gen).squeeze(1)
    sc = lqd[X[:, :K]].contiguous()  # [R, K, V]: paso s de la fila s
    cand = torch.arange(V, device=DEV).repeat(R, K, 1).contiguous()
    draft = X[:, 1:].contiguous()
    idx = torch.arange(R, dtype=torch.int32, device=DEV)
    base = torch.randint(100, 9000, (R,), generator=gen, device=DEV).to(torch.int32)
    temp = torch.ones(R, device=DEV)
    seeds = torch.arange(R, device=DEV, dtype=torch.long) + semilla0
    tab = aq.tablas_formas(DEV)
    alt = torch.zeros(R, K, dtype=torch.long, device=DEV)
    forma = torch.zeros(R, dtype=torch.int32, device=DEV)
    banda = torch.zeros(R, 2 * K, dtype=torch.int32, device=DEV)
    centro = (torch.arange(aq.NB, dtype=torch.float32, device=DEV) + 0.5) / aq.NB
    F = centro.repeat(K, 1).contiguous()
    # ``medible_g_baja``: g = 0,05 en todo tramo: la cadena de 7, una hoja (6) o dos
    # (5) segun f de los pasos 0..3, o sea segun X<=3
    G = torch.full_like(F, 0.05) if regla == "medible_g_baja" else F.clone()
    if regla in ("medible_tabla", "medible_unica"):
        # tablas medidas (RECALIBRAR): las de j0 de la version 4 de la capa en
        # respuesta (captura 20261217-170102, ``vivo_arbol_diag``), en tramos de 0,1
        # repetidos a los NB = 20 de SK-101, para todas las posiciones
        F = torch.tensor(TABLA_F_V4, device=DEV).repeat_interleave(
            aq.NB // 10).repeat(K, 1).contiguous()
        G = torch.tensor(TABLA_G_V4, device=DEV).repeat_interleave(
            aq.NB // 10).repeat(K, 1).contiguous()
    if unica:
        from vllm.idiotsavant import hoja_unica_q4

        # el tramo 0 de g (un solo candidato vivo) como lo deja el engine con la
        # opcion (``arbol_runner_q4._preparar_forma``)
        G[:, 0] = hoja_unica_q4.G_TRAMO0
    ar.elegir_forma(sc, cand, draft, idx, base, temp, F, G, tab["hojas"], alt,
                    forma, banda, medible=True)
    rq.sortear_hojas(sc, cand, draft, idx, base, temp, seeds, alt)
    if unica:
        antes_alt = alt.clone()
        hoja_unica_q4.corregir(sc, cand, draft, idx, temp,
                               _segundo_sin_filtro(lq_cruda, X, cand), alt)
        if cont is not None:
            cont["corregidas"] += int((alt != antes_alt).sum())
            vivos = ((sc > float("-inf")) & (cand != draft[..., None])).sum(-1)
            cont["un_solo"] += int((vivos == 0).sum())
            cont["pasos"] += R * K
    if not regla.startswith("medible"):
        forma = _forma_control(regla, aq, Q, X, alt)
    padre = tab["padre"][forma.long()].contiguous()  # [R, T]
    f = torch.arange(T, device=DEV)
    cadena = (padre == f - 1) | (f == 0)
    hoja_tok = alt.gather(1, padre.long().clamp(0, K - 1))
    tok = torch.where(cadena, X, hoja_tok)  # cadena primero, hojas al final
    logits = lpd[tok].reshape(R * T, V).contiguous()
    pos = (base.long()[:, None] + f).reshape(-1).contiguous()
    exp = idx.repeat_interleave(T)
    local = f.repeat(R)
    cu = torch.arange(R + 1, device=DEV) * T
    args = (exp, local, temp, seeds, K)
    from vllm.idiotsavant import residuo_sk104_q4 as sk

    antes = sk._cuenta["kernel"]
    clave = torch.device(DEV, torch.cuda.current_device())
    c0 = sk._contador[clave].clone() if clave in sk._contador else None
    sampled, num, (acep, _, _), desc = sk.aceptar_residuo(
        rsu.rejection_sample, logits, lqd[X[:, :K]].contiguous(), tok.reshape(-1),
        cu, pos, idx, padre, T, args, {"use_block_verification": True}, unica=unica)
    assert sk._cuenta["kernel"] == antes + 1  # por el kernel, no por la referencia
    if unica and cont is not None:
        d = (sk._contador[clave] - (c0 if c0 is not None else 0)).tolist()
        cont["evaluadas"] += d[3]
        cont["aceptadas"] += d[4]
        _control_unica(cont, lpd, lqd, X, tok, padre, base, num, acep, aq)
    out = torch.empty(R, 7, dtype=torch.long, device=DEV)
    n = num.long()
    for j in range(7):
        prev = out[:, j - 1] if j else torch.full((R,), A0, device=DEV)
        sig = torch.multinomial(P[prev], 1, generator=gen).squeeze(1)
        out[:, j] = torch.where(j < n, sampled[:, min(j, sampled.shape[1] - 1)].long(),
                                sig)
    return out, int(desc), forma


def _chi2(cuentas: torch.Tensor, prob: torch.Tensor) -> float:
    n = cuentas.sum()
    esp = prob * n
    chicas = esp < 5
    c = torch.cat([cuentas[~chicas], cuentas[chicas].sum()[None]])
    e = torch.cat([esp[~chicas], esp[chicas].sum()[None]])
    keep = e > 0
    x2 = (((c - e) ** 2) / e)[keep].sum()
    gl = int(keep.sum()) - 1
    return float(torch.special.gammaincc(torch.tensor(gl / 2, dtype=torch.float64),
                                         x2.double() / 2))


def _exactas(lp):
    P = lp.double().exp()
    pi = torch.zeros(V, dtype=torch.float64)
    pi[A0] = 1
    marg = [pi]
    for _ in range(7):
        marg.append(marg[-1] @ P)
    tri = (marg[0][:, None, None, None] * P[:, :, None, None]
           * P[None, :, :, None] * P[None, None, :, :]).sum(0).reshape(-1)
    par45 = (marg[4][:, None] * P).reshape(-1)  # (t4, t5): t4 ~ marg[4]
    par67 = (marg[6][:, None] * P).reshape(-1)
    return tri, par45, par67


@pytest.mark.parametrize("regimen,regla,pasa", [
    ("p=q", "medible", True),
    ("p=q", "fija", True),
    ("p=q", "f_cola", False),
    ("p!=q", "medible", True),
    ("p!=q", "fija", True),
    ("p!=q", "p2_realizado", False),
    ("p!=q", "p2_umbral", False),
    ("p=q", "medible_g_baja", True),
    ("p!=q", "medible_g_baja", True),
    ("p=q", "medible_tabla", True),
    ("p!=q", "medible_tabla", True),
    ("p=q", "medible_unica", True),
    ("p!=q", "medible_unica", True),
])
def test_exacto_en_distribucion(regimen, regla, pasa):
    aq, ar, rq, rsu = _mods()
    lp, lq = _tablas(regimen)
    gen = torch.Generator(device=DEV).manual_seed(4242)
    c1 = torch.zeros(V, dtype=torch.float64)
    c3 = torch.zeros(V ** 3, dtype=torch.float64)
    c45 = torch.zeros(V * V, dtype=torch.float64)
    c67 = torch.zeros(V * V, dtype=torch.float64)
    descartadas = 0
    formas = set()
    cont = {"un_solo": 0, "pasos": 0, "evaluadas": 0, "aceptadas": 0,
            "corregidas": 0, "cortes_det": 0, "acept_det": 0, "suma_r": 0.0,
            "var_r": 0.0}
    for v in range(VUELTAS):
        out, desc, forma = _paso(regla, lp, lq, gen, aq, ar, rq, rsu,
                                 1_000_003 * (v + 1), cont)
        descartadas += desc
        formas.update(forma.unique().tolist())
        o = out.cpu()
        c1 += torch.bincount(o[:, 0], minlength=V).double()
        c3 += torch.bincount(o[:, 0] * V * V + o[:, 1] * V + o[:, 2],
                             minlength=V ** 3).double()
        c45 += torch.bincount(o[:, 3] * V + o[:, 4], minlength=V * V).double()
        c67 += torch.bincount(o[:, 5] * V + o[:, 6], minlength=V * V).double()
    tri, p45, p67 = _exactas(lp)
    p1 = lp[A0].double().exp()
    pvs = {"t1": _chi2(c1, p1), "t1-3": _chi2(c3, tri), "t4-5": _chi2(c45, p45),
           "t6-7": _chi2(c67, p67)}
    pv = min(pvs.values())
    nh = [len(aq.FORMAS[t]) for t in sorted(formas)]
    print(f"{regimen} {regla}: p-valor minimo {pv:.3g} "
          f"({', '.join(f'{k} {v:.3g}' for k, v in pvs.items())}), formas "
          f"{sorted(formas)} (K = {sorted({K - h for h in nh})}), descartadas por "
          f"cierre {descartadas}")
    if regla == "medible_unica":
        # el min_p deja un solo candidato en buena parte de los pasos y la hoja
        # determinista se evalua y a veces se acepta en esos cortes
        de = (cont["acept_det"] - cont["suma_r"]) / max(cont["var_r"], 1e-12) ** 0.5
        print(f"un solo candidato en {cont['un_solo']} de {cont['pasos']} pasos; "
              f"alt corregido {cont['corregidas']}; hojas deterministas evaluadas "
              f"{cont['evaluadas']}, aceptadas {cont['aceptadas']} (contador de "
              f"SK-104); control por corte: {cont['cortes_det']} cortes, aceptadas "
              f"{cont['acept_det']} contra la suma de r'(x2) {cont['suma_r']:.1f} "
              f"(+- {cont['var_r'] ** 0.5:.1f}; {de:+.2f} errores estandar)")
        assert cont["un_solo"] > 0.2 * cont["pasos"], cont
        assert cont["evaluadas"] > 1000 and cont["aceptadas"] > 100, cont
        assert cont["cortes_det"] == cont["evaluadas"], cont
        assert cont["acept_det"] == cont["aceptadas"], cont
        assert abs(de) <= 3.0, cont
    if regla in ("medible", "medible_tabla"):
        # las hojas cambian con X<=3. Con ``medible_tabla`` se esperan exactamente
        # tres formas, las de indice 5, 6 y 7 de FORMAS ((0,1), (0,2), (1,2): dos
        # hojas, K = 5; la corrida del 17-12 dio [5, 6, 7]): con esas tablas SK-101
        # cuelga siempre dos hojas y X<=3 decide donde
        assert len(formas) > 2
    if regla == "medible_g_baja":
        # el largo de la cadena cambia con X<=3: la cadena de 7 y alguna de 6 o 5
        assert 0 in nh and any(h > 0 for h in nh), sorted(formas)
    if pasa:
        assert pv > 1e-4, (regimen, regla, pv)
    else:
        assert pv < 1e-6, (regimen, regla, pv)
