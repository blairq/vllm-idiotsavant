# SPDX-License-Identifier: Apache-2.0
"""SK-104 (``vllm/idiotsavant/residuo_sk104_q4.py``, la hoja contra el residuo del
bloque en dos lanzamientos) contra la referencia de torch
(``residuo_q4.aceptar_residuo``), en la placa.

Que garantiza:

- Con la forma real (8 pedidos x 8 filas x 248.320), 600 pasos al azar. Los slots
  estan permutados. Formas de SK-101 con y sin hojas, temperatura 0,35 / 0,7 / 1 y a
  veces 0. El borrador tiene 16 candidatos por paso (-inf en el resto, como lo deja el
  recorrido con filtros). El objetivo tiene los candidatos arriba con p != q (ruido
  0 / 0,3 / 1), algunos tokens que el borrador no tiene, y despues la temperatura, el
  min_p (0,08 / 0,06 / 0,02) y el top_k 20. A veces un pedido va sin min_p ni top_k
  (fila densa: SK-104 la recorre entera).
  - Comparadas por pedido: ``num``, los tokens hasta ``num``, la aceptacion de la
    hoja, L, d y la cuenta de ``desc``.
  - Toda diferencia se muestra y tiene que ser de uno de dos tipos; cualquier otra
    falla:
    - ``u``: las dos versiones deciden distinto la hoja y |u q'(x2) - r(x2)|, en
      fp64, no pasa de ``TOL`` x la escala de la cuenta ((P(x2) + q(x2)) / Z);
    - ``empate``: las dos rechazan y remuestrean distinto, y los dos puntajes
      log(max(r - q', 0)) + Gumbel, en fp64 con el ruido de upstream, difieren en no
      mas de ``TOL`` x su escala.
  - Que se ejercito: pedidos que cortan en un nodo con hoja, hojas aceptadas y
    rechazadas, cortes en los nodos 0 a 3, filas densas, cierre de grupo
    (``desc``) y pedidos con T = 0.
- La estadistica de ``test_arbol_residuo_q4.py`` (con sus tres controles) corre por
  SK-104: esa prueba llama a ``residuo_sk104_q4.aceptar_residuo``.
- Contratos ``// PTX-FP`` de los dos kernels contra el PTX que genera Triton.

Como correr (por el panel, con la placa libre):
    .venv/bin/python tools/idiotsavant/qwen4/lanzar_q4.py pruebas \
        tests/idiotsavant/test_residuo_sk104_q4.py --fondo
"""

import importlib.util
import inspect
import math
import pathlib

import pytest
import torch

from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import gumbel_noised_argmax

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita GPU")

DEV = "cuda"
R = 8
T = 8
K = 7
V = 248320
TK = 16
SLOTS = 11
PASOS = 600
TOL = 1e-5


def _mods():
    from vllm.idiotsavant import arbol_q4, residuo_q4
    from vllm.idiotsavant import residuo_sk104_q4 as sk
    from vllm.v1.worker.gpu.spec_decode import rejection_sampler_utils as rsu

    return arbol_q4, residuo_q4, sk, rsu


@triton.jit
def _ruido_kernel(seed_ptr, pos_ptr, tok_ptr, out_ptr):
    i = tl.program_id(0)
    j = tl.arange(0, 2)
    tok = tl.load(tok_ptr + i + j * 0).to(tl.int32)
    v, _ = gumbel_noised_argmax(tl.zeros([2], tl.float32), tok, j == 0,
                                tl.load(seed_ptr + i), tl.load(pos_ptr + i), 1.0,
                                IS_DRAFTING=False, USE_FP64=False,
                                APPLY_TEMPERATURE=False)
    tl.store(out_ptr + i, v)


def _ruido(seed: int, pos: int, toks: list[int]) -> list[float]:
    """El ruido de Gumbel de upstream (``gumbel_noised_argmax``) en cada token."""
    n = len(toks)
    s = torch.full((n,), seed, dtype=torch.int64, device=DEV)
    p = torch.full((n,), pos, dtype=torch.int64, device=DEV)
    t = torch.tensor(toks, dtype=torch.int64, device=DEV)
    out = torch.empty(n, dtype=torch.float32, device=DEV)
    _ruido_kernel[(n,)](s, p, t, out)
    return out.tolist()


def _paso(gen, aq, tab, unica=False):
    """Las entradas de un paso con la forma del modelo. ``unica``: la mitad de las
    hojas sale del borrador (logit -inf en la fila de su nodo), como la hoja
    determinista de ``hoja_unica_q4``."""
    forma = torch.randint(0, len(aq.FORMAS), (R,), generator=gen, device=DEV)
    padre = tab["padre"][forma].contiguous()
    f = torch.arange(T, device=DEV)
    cadena = (padre.long() == f - 1) | (f == 0)
    idx = torch.randperm(SLOTS, generator=gen, device=DEV)[:R].to(torch.int32)
    sl = idx.long()
    opciones = torch.tensor([0.35, 0.7, 1.0], device=DEV)
    temperature = opciones[torch.randint(0, 3, (SLOTS,), generator=gen, device=DEV)]
    if torch.rand(1, generator=gen, device=DEV).item() < 0.15:
        temperature[sl[0]] = 0.0
    seeds = torch.randint(0, 2**40, (SLOTS,), generator=gen, device=DEV)
    base = torch.randint(100, 9000, (R,), generator=gen, device=DEV)
    tq = torch.where(temperature > 0, temperature, torch.ones_like(temperature))[sl]
    # borrador: 16 candidatos por paso, -inf en el resto (antes de la temperatura)
    dl = torch.full((SLOTS, K, V), float("-inf"), device=DEV)
    cand = torch.randint(0, V, (R, K, TK), generator=gen, device=DEV)
    s = torch.randn(R, K, TK, generator=gen, device=DEV) * 1.5
    dl[sl] = dl[sl].scatter(2, cand, s)
    q = torch.softmax(dl[sl] / tq[:, None, None], -1)  # [R, K, V]

    def sorteo(pr):
        g = -torch.log(-torch.log(torch.rand(pr.shape, generator=gen, device=DEV)
                                  .clamp_min(1e-20)))
        return (pr.log() + g).argmax(-1)

    X = torch.zeros(R, T, dtype=torch.long, device=DEV)
    X[:, 0] = torch.randint(0, V, (R,), generator=gen, device=DEV)
    for i in range(T - 1):
        X[:, i + 1] = sorteo(q[:, i])
    # hojas: de q' del nodo padre, sin el token de la cadena
    p_hoja = padre.long().clamp(0, K - 1)
    qh = q[torch.arange(R, device=DEV)[:, None], p_hoja]  # [R, T, V]
    qh = qh.scatter(2, X.gather(1, (p_hoja + 1).clamp(max=T - 1))[..., None], 0.0)
    hoja_tok = sorteo(qh.clamp_min(1e-30))
    tok = torch.where(cadena, X, hoja_tok)
    det = torch.zeros(R, T, dtype=torch.bool, device=DEV)
    if unica:
        det = (~cadena) & (torch.rand(R, T, generator=gen, device=DEV) < 0.5)
        rr, ff = det.nonzero(as_tuple=True)
        dl[sl[rr], p_hoja[rr, ff], tok[rr, ff]] = float("-inf")
    # objetivo: los candidatos de su paso arriba, con ruido; algunos tokens propios
    ruido = torch.tensor([0.0, 0.3, 1.0], device=DEV)[
        torch.randint(0, 3, (R,), generator=gen, device=DEV)]
    paso_fila = torch.where(cadena, f, p_hoja).clamp(max=K - 1)  # [R, T]
    z = torch.randn(R, T, V, generator=gen, device=DEV)
    cf = cand[torch.arange(R, device=DEV)[:, None], paso_fila]  # [R, T, TK]
    sf = s[torch.arange(R, device=DEV)[:, None], paso_fila]
    sf = sf + torch.randn(sf.shape, generator=gen, device=DEV) * ruido[:, None, None]
    z = z.scatter(2, cf, sf + 12.0)
    propios = torch.randint(0, V, (R, T, 3), generator=gen, device=DEV)
    z = z.scatter(2, propios, 11.0 + torch.rand(R, T, 3, generator=gen, device=DEV)
                  * 2)
    z = z / tq[:, None, None]
    min_p = torch.tensor([0.08, 0.06, 0.02], device=DEV)[
        torch.randint(0, 3, (R,), generator=gen, device=DEV)]
    denso = torch.zeros(R, dtype=torch.bool, device=DEV)
    if torch.rand(1, generator=gen, device=DEV).item() < 0.08:
        denso[torch.randint(0, R, (1,), generator=gen, device=DEV)] = True
    m = z.max(-1, keepdim=True).values
    filtrar = ~denso[:, None, None]
    z = torch.where(filtrar & (z < m + min_p.log()[:, None, None]),
                    float("-inf"), z)
    kth = z.topk(20, -1).values[..., -1:]
    z = torch.where(filtrar & (z < kth), float("-inf"), z)
    logits = z.reshape(R * T, V).contiguous()
    pos = (base[:, None] + f).reshape(-1).contiguous()
    exp = idx.repeat_interleave(T)
    local = f.repeat(R)
    cu = torch.arange(R + 1, device=DEV) * T
    args = (exp, local, temperature, seeds, K)
    return dict(logits=logits, dl=dl, tok=tok.reshape(-1).contiguous(), cu=cu, pos=pos,
                idx=idx, padre=padre, args=args, denso=denso, base=base,
                temperature=temperature, seeds=seeds, det=det)


def _f64(e, r, tau, L, rq):
    """Las cuentas de la referencia en fp64 para el pedido r (corte tau, hoja L)."""
    sl = int(e["idx"][r])
    tq = float(e["temperature"][sl])
    lg = e["logits"].double().view(R, T, V)[r]
    dl = (e["dl"][sl].float() / tq).double()
    ds = e["tok"].view(R, T)[r]
    log_p = 0.0
    log_tau = 0.0
    for i in range(min(K, T - 1)):
        x = max(int(ds[i + 1]), 0)
        lp = float(lg[i, x] - torch.logsumexp(lg[i], 0))
        lq = float(dl[i, x] - torch.logsumexp(dl[i], 0))
        log_p = min(log_p + lp - lq, 0.0)
        if tau == i + 1:
            log_tau = log_p
    t_ix = min(tau, K - 1)
    P = torch.exp(lg[tau] - torch.logsumexp(lg[tau], 0) + log_tau)
    q = torch.softmax(dl[t_ix], 0)
    res = (P - q).clamp_min(0)
    Z = float(res.sum())
    rr = res / max(Z, 1e-30)
    x1 = max(int(ds[min(tau + 1, T - 1)]), 0)
    x2 = max(int(ds[L]), 0)
    q1 = float(q[x1])
    qp = q.clone()
    qp[x1] = 0.0
    qp = qp / max(1 - q1, 1e-30)
    if bool(e["det"][r, L]):
        # la hoja determinista: q' = delta(x2)
        qp = torch.zeros_like(qp)
        qp[x2] = 1.0
    base = int(e["base"][r])
    u = float(rq.uniforme(torch.tensor([sl], dtype=torch.int32, device=DEV),
                          e["seeds"], torch.tensor([base + tau + 1], device=DEV),
                          rq.SAL_U)[0])
    return dict(P=P, q=q, Z=Z, r=rr, qp=qp, x2=x2, u=u, base=base, sl=sl)


def _clasificar(e, r, ref, sk, rq):
    """('u' | 'empate', margen, escala) o None si no es de los dos tipos."""
    s_ref, n_ref, (a_ref, L_ref, _), _ = ref
    s_sk, n_sk, (a_sk, _, _), _ = sk
    L = int(L_ref[r])
    tau = int(n_ref[r]) - 1 - int(a_ref[r])
    v = _f64(e, r, tau, L, rq)
    x2 = v["x2"]
    if bool(a_ref[r]) != bool(a_sk[r]):
        margen = abs(v["u"] * float(v["qp"][x2]) - float(v["r"][x2]))
        escala = ((float(v["P"][x2]) + float(v["q"][x2])) / max(v["Z"], 1e-30)
                  + v["u"] * float(v["qp"][x2]))
        return "u", margen, escala
    if bool(a_ref[r]) or int(n_ref[r]) != int(n_sk[r]):
        return None
    y_ref, y_sk = int(s_ref[r, tau]), int(s_sk[r, tau])
    if y_ref == y_sk:
        return None
    seed = int(e["seeds"][v["sl"]])
    ruido = _ruido(seed, v["base"] + tau + rq.SAL_REMUESTREO, [y_ref, y_sk])
    punt, escala = [], 0.0
    for y, g in zip((y_ref, y_sk), ruido):
        res2 = float(v["r"][y] - v["qp"][y])
        if res2 <= 0:
            return None
        punt.append(math.log(res2) + g)
        escala += (float(v["r"][y]) + float(v["qp"][y])) / res2
    escala += max(abs(x) for x in punt)
    return "empate", abs(punt[0] - punt[1]), escala


@pytest.mark.parametrize("unica", [False, True])
def test_igual_a_la_referencia_con_la_forma_real(unica):
    """``unica`` (``VLLM_Q4_ARBOL_HOJA_UNICA``): la mitad de las hojas fuera del
    borrador (propuesta determinista); ademas, los contadores 3 y 4 de la placa
    cuentan esas hojas evaluadas y aceptadas."""
    aq, rq, sk, rsu = _mods()
    tab = aq.tablas_formas(DEV)
    gen = torch.Generator(device=DEV).manual_seed(20261217)
    kw = {"use_block_verification": True}
    antes = sk._cuenta["kernel"]
    clave = torch.device(DEV, torch.cuda.current_device())
    cont0 = (sk._contador[clave].cpu() if clave in sk._contador
             else torch.zeros(5, dtype=torch.int64))
    cuentas = dict(activos=0, aceptadas=0, rechazadas=0, densos=0, t0=0, desc=0,
                   det=0, det_aceptadas=0)
    taus, casos, malos = set(), [], []
    for paso in range(PASOS):
        e = _paso(gen, aq, tab, unica)
        entrada = (e["logits"], e["dl"], e["tok"], e["cu"], e["pos"], e["idx"],
                   e["padre"], T, e["args"], kw)
        ref = rq.aceptar_residuo(rsu.rejection_sample, *entrada, unica=unica)
        nuevo = sk.aceptar_residuo(rsu.rejection_sample, *entrada, unica=unica)
        _, n0 = rsu.rejection_sample(
            e["logits"], e["dl"], torch.where(
                (e["padre"].long() == torch.arange(T, device=DEV) - 1)
                | (torch.arange(T, device=DEV) == 0), e["tok"].view(R, T),
                -1).reshape(-1), e["cu"], e["pos"], e["idx"], *e["args"], **kw)
        s_ref, n_ref, (a_ref, L_ref, d_ref), desc_ref = ref
        s_sk, n_sk, (a_sk, L_sk, d_sk), desc_sk = nuevo
        assert torch.equal(L_ref, L_sk) and int(desc_ref) == int(desc_sk), paso
        assert a_sk.dtype == torch.bool and d_sk.dtype == d_ref.dtype
        # cobertura (de la cadena sola: corte en un nodo con hoja y sin cierre)
        tau = n0.long() - 1
        f = torch.arange(T, device=DEV)
        pl = e["padre"].long()
        cad = (pl == f - 1) | (f == 0)
        hay = ((~cad) & (pl == tau[:, None])).any(1)
        temp = e["temperature"][e["idx"].long()]
        abre = (e["base"] + tau + 2) % 4 != 0
        pre = (tau < cad.sum(1) - 1) & hay & abre & (temp > 0)
        cuentas["activos"] += int(pre.sum())
        cuentas["aceptadas"] += int((a_ref & pre).sum())
        cuentas["rechazadas"] += int((pre & ~a_ref).sum())
        cuentas["densos"] += int((pre & e["denso"]).sum())
        cuentas["t0"] += int((temp == 0).sum())
        cuentas["desc"] += int(desc_ref)
        det = pre & e["det"].gather(1, L_ref.long()[:, None]).squeeze(1)
        cuentas["det"] += int(det.sum())
        cuentas["det_aceptadas"] += int((det & a_ref).sum())
        taus.update(tau[pre].tolist())
        for r in range(R):
            n = int(n_ref[r])
            igual = (n == int(n_sk[r]) and bool(a_ref[r]) == bool(a_sk[r])
                     and int(d_ref[r]) == int(d_sk[r])
                     and torch.equal(s_ref[r, :n], s_sk[r, :n]))
            if igual:
                continue
            c = _clasificar(e, r, ref, nuevo, rq)
            texto = (f"paso {paso} pedido {r}: num {n}/{int(n_sk[r])}, acepta "
                     f"{bool(a_ref[r])}/{bool(a_sk[r])}, tokens "
                     f"{s_ref[r, :n].tolist()} / {s_sk[r, :int(n_sk[r])].tolist()}")
            if c is None or c[1] > TOL * c[2]:
                malos.append(f"{texto}, {c}")
            else:
                casos.append(f"{texto}: {c[0]}, margen {c[1]:.3g}, escala {c[2]:.3g}")
    print(f"{PASOS} pasos x {R} pedidos: {cuentas}, cortes en {sorted(taus)}; "
          f"diferencias {len(casos)} admitidas, {len(malos)} no")
    for c in casos + malos:
        print(c)
    assert sk._cuenta["kernel"] - antes == PASOS
    # el contador de la placa (linea [Q4 RESIDUO SK-104] del engine) cuenta lo mismo
    cont = (sk._contador[torch.device(DEV, torch.cuda.current_device())].cpu()
            - cont0).tolist()
    print(f"contador SK-104: {cont}")
    assert cont[0] == cuentas["activos"] and cont[1] == cuentas["densos"], cont
    if unica:
        assert cont[3] == cuentas["det"], (cont, cuentas)
        assert cuentas["det"] >= 200 and cuentas["det_aceptadas"] >= 30, cuentas
    else:
        assert cont[3] == 0 and cont[4] == 0, cont
    assert not malos, malos[:5]
    assert cuentas["activos"] >= 600 and cuentas["aceptadas"] >= 100
    assert cuentas["rechazadas"] >= 100 and cuentas["densos"] >= 3
    assert cuentas["desc"] > 0 and cuentas["t0"] > 0
    assert {0, 1, 2, 3} <= taus


def test_precompilar_sin_efecto():
    """La compilacion del arranque (``precompilar``, con los tensores del engine) no
    escribe en ellos ni cuenta pedidos, y queda hecha para esa placa."""
    aq, _, sk, _ = _mods()
    e = _paso(torch.Generator(device=DEV).manual_seed(9), aq, aq.tablas_formas(DEV))
    copia = {k: v.clone() for k, v in e.items() if isinstance(v, torch.Tensor)}
    clave = torch.device(DEV, torch.cuda.current_device())
    sk._precompilado.discard(clave)
    antes = sk._contador[clave].clone() if clave in sk._contador else None
    sk.precompilar(e["logits"], e["dl"], e["tok"], e["pos"], e["idx"], e["padre"], T,
                   e["args"], {"use_block_verification": True})
    assert clave in sk._precompilado
    assert "filas" in sk._compilados and "paso" in sk._compilados
    for k, v in copia.items():
        assert torch.equal(v, e[k]), k
    if antes is not None:
        assert torch.equal(antes, sk._contador[clave])


def test_fuera_de_alcance_va_a_la_referencia():
    _, _, sk, _ = _mods()
    x = torch.zeros(16, 32, device=DEV)
    d = torch.zeros(4, K, 32, device=DEV)
    assert sk.en_alcance(x, d, {}, T)
    assert not sk.en_alcance(x, d, {"use_fp64": True}, T)
    assert not sk.en_alcance(x.half(), d, {}, T)
    assert not sk.en_alcance(x, torch.zeros(4, K, 64, device=DEV), {}, T)
    assert not sk.en_alcance(x, None, {}, T)
    assert not sk.en_alcance(x.cpu(), d.cpu(), {}, T)


def test_contratos_ptx_fp():
    """El punto flotante del PTX de cada kernel no supera su contrato."""
    aq, _, sk, rsu = _mods()
    for unica, clave in ((False, "paso"), (True, "paso_unica")):
        if clave not in sk._compilados:
            e = _paso(torch.Generator(device=DEV).manual_seed(5), aq,
                      aq.tablas_formas(DEV), unica)
            sk.aceptar_residuo(rsu.rejection_sample, e["logits"], e["dl"], e["tok"],
                               e["cu"], e["pos"], e["idx"], e["padre"], T, e["args"],
                               {"use_block_verification": True}, unica=unica)
    raiz = pathlib.Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location(
        "ptx_sin_fp", raiz / "tools/idiotsavant/ptx_sin_fp.py")
    psf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(psf)
    pactos = psf.contratos(inspect.getsource(sk))
    medidos, faltan = {}, []
    # ``paso_unica``: el mismo kernel con UNICA (``hoja_unica_q4``), contrato aparte
    for clave in ("filas", "paso", "paso_unica"):
        nombre = f"_sk104_{clave}"
        m = psf.auditar(sk._compilados[clave].asm["ptx"])[
            nombre.removesuffix("_unica")]
        medidos[nombre] = {c: m[c] for c in psf.CLASES if m[c]}
        texto, falla = psf.veredicto(m, pactos.get(nombre), psf.CLASES, True)
        if falla:
            faltan.append(f"{nombre} {texto}")
    print(f"medido: {medidos}")
    assert not faltan, f"contratos: {faltan}; medido: {medidos}"
