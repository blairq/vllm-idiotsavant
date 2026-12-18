# SPDX-License-Identifier: Apache-2.0
"""``thinking_token_budget`` con el arbol reducido del Qwen4
(``VLLM_Q4_ARBOL_PRESUPUESTO``, desactivada por defecto), en la placa.

Upstream (``thinking_budget._thinking_budget_kernel``) toma la posicion local de la
fila como profundidad y las filas anteriores del pedido como su prefijo: supone
cadena. En el arbol del Qwen4 (``arbol_q4.padres_forma``: la cadena acortada y las
hojas al final, cada hoja colgada de una fila de la cadena) la profundidad de cada
fila es su padre + 1 y su prefijo es su camino. Con la opcion, el gancho de
``arbol_runner_q4`` le pasa al kernel de upstream un camino por fila
(``path_len = T``) y la profundidad, solo en los pasos con arbol de T filas por
pedido; ``_no_elegible`` deja de mandar a la cadena los pasos con presupuesto.

Interfaz que prueba (la del diseno aprobado el 17-12):

- ``arbol_runner_q4.PRESUPUESTO`` (bool, de ``VLLM_Q4_ARBOL_PRESUPUESTO``);
- ``arbol_runner_q4.caminos_presupuesto(tokens [R, T], padre [R, T])`` ->
  ``(caminos [R*T, T] int32, profundidad [R*T] int32)``, lo mismo que
  ``arbol_borrador.caminos_de_tokens`` con ``bits_ancestros(padre)``;
- ``arbol_runner_q4._instalar_presupuesto()``: envuelve
  ``thinking_budget.apply_thinking_budget``; actua si ``PRESUPUESTO``,
  ``E.en_arbol`` y ``logits.shape[0] == E.filas == R * T``, con
  ``arbol_q4.placa(dispositivo).padre[:R]`` (por fila del lote); si no, llama al de
  upstream sin cambios.

Que garantiza:

- el invariante profundidad = padre + 1 y los caminos, en las 8 formas, contra
  ``arbol_borrador`` (importado, sin tocarlo) y ``arbol_q4.profundidades``;
- las 8 formas contra la referencia que sigue los padres
  (``referencia_presupuesto.fuerza_el_cierre``) con el presupuesto agotado antes del
  paso, en la hoja (con un cierre natural en la cadena hermana) y en la cadena
  despues de la hoja; cierre de varios tokens por camino; lote mixto (pedidos sin
  presupuesto, ranuras desordenadas);
- con la opcion apagada, o en un paso sin arbol, la salida es la de upstream;
- ``_no_elegible`` con la opcion deja con hojas el paso con presupuesto (los demas
  motivos siguen);
- la fila 0 de cada pedido de ``input_ids`` en el paso con arbol es el ancla (SK-102
  no la escribe);
- SK-104 con filas forzadas (top_k 20 y densas): igual a la referencia, lo emitido en
  el corte es el token forzado y la hoja se acepta solo si es ese token;
- la log p de la captura de la capa sale de los logits ya procesados (con el forzado):
  ``_verify`` aplica ``apply_sampling_params`` (que llama al presupuesto) y el
  rechazo le pasa ``processed_logits`` a la captura.

La exactitud de punta a punta en greedy contra la cadena va por ``pruebas_q4.py``
(un pedido con presupuesto chico, huellas con la opcion apagada y prendida).

Como correr (por el panel, con la placa libre y el codigo del engine con la opcion):
    .venv/bin/python tools/idiotsavant/qwen4/lanzar_q4.py pruebas \
        tests/idiotsavant/test_arbol_presupuesto_q4.py --fondo
"""

import inspect
import pathlib
import sys
from types import SimpleNamespace as N

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita GPU")

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from referencia_presupuesto import fuerza_el_cierre  # noqa: E402

DEV = "cuda"
ABRE, CIERRA, FIN_A, FIN_B = 90, 91, 92, 93
VOCAB, LARGO = 100, 64
# dos tokens de pensamiento ya confirmados; el ancla es el 11
CONFIRMADOS = [1, ABRE, 10, 11]


def _mods():
    from vllm.idiotsavant import arbol_borrador as ab
    from vllm.idiotsavant import arbol_q4 as aq
    from vllm.idiotsavant import arbol_runner_q4 as ar
    from vllm.v1.worker.gpu.sample import thinking_budget as tb

    return aq, ar, ab, tb


@pytest.fixture
def gancho(monkeypatch):
    """La opcion prendida y el gancho puesto; al terminar, todo como estaba."""
    aq, ar, _, tb = _mods()
    monkeypatch.setattr(tb, "apply_thinking_budget", tb.apply_thinking_budget)
    monkeypatch.setattr(ar, "PRESUPUESTO", True, raising=False)
    for campo in ("en_arbol", "filas"):
        monkeypatch.setattr(ar.E, campo, getattr(ar.E, campo))
    monkeypatch.setattr(aq, "placa", aq.placa)
    ar._instalar_presupuesto()
    return monkeypatch


def _entero(x):
    return torch.tensor(x, dtype=torch.int32, device=DEV)


def _forzados(mp, pedidos, en_arbol=True, fin=(CIERRA,), natural=(CIERRA,),
              cadena_upstream=False):
    """Lo que fuerza el presupuesto en cada fila: ``[[token o None] * T, ...]``.

    ``pedidos``: ``(confirmados, hojas de la forma, nodos [T - 1], presupuesto o
    None)``. Las ranuras van desordenadas (el padre es por fila del lote).
    ``cadena_upstream``: sin gancho (lo de upstream, para comparar)."""
    aq, ar, _, tb = _mods()
    T = aq.T
    R = len(pedidos)
    slots = [3, 0, 4, 1, 2][:R]
    S = max(slots) + 1
    historia = torch.full((S, LARGO), CIERRA, dtype=torch.int32)
    largos = torch.zeros(S, dtype=torch.int32)
    budget = torch.full((S,), -1, dtype=torch.int32)
    usa = np.zeros(S, bool)
    padres, ids = [], []
    for slot, (conf, hojas, nodos, pres) in zip(slots, pedidos):
        historia[slot, :len(conf)] = torch.tensor(conf)
        largos[slot] = len(conf)
        if pres is not None:
            budget[slot] = pres
            usa[slot] = True
        padres.append(aq.padres_forma(tuple(hojas)))
        ids += [conf[-1], *nodos]
    padre = _entero(padres)
    mp.setattr(aq, "placa", lambda dev: N(padre=padre))
    mp.setattr(ar.E, "en_arbol", en_arbol)
    mp.setattr(ar.E, "filas", R * T if en_arbol else 0)
    s = tb.ThinkingBudgetState.__new__(tb.ThinkingBudgetState)
    s.enabled = True
    s.use_thinking_budget = usa
    s.thinking_token_budget = N(gpu=budget.to(DEV))
    s.req_states = N(all_token_ids=N(gpu=historia.to(DEV)),
                     total_len=N(gpu=largos.to(DEV)))
    s.cached_last_start = _entero([-1] * S)
    s.cached_last_end = _entero([-1] * S)
    s.cached_scan_pos = _entero([0] * S)
    s.reasoning_start_token_ids = _entero([ABRE])
    s.natural_reasoning_end_token_ids = _entero(list(natural))
    s.reasoning_end_token_ids = _entero(list(fin))
    logits = torch.zeros((R * T, VOCAB), device=DEV)
    args = (logits, _entero([x for x in slots for _ in range(T)]), _entero(slots),
            np.array(slots), _entero(ids), _entero(list(range(T)) * R))
    if cadena_upstream:
        mp.setattr(ar.E, "en_arbol", False)
    s.apply(*args)
    out = logits.cpu()
    assert set(out.unique().tolist()) <= {0.0, 1.0e9}
    elegidos = [next(iter(torch.nonzero(f).flatten().tolist()), None) for f in out]
    assert int((out != 0).sum()) == sum(x is not None for x in elegidos)
    return [elegidos[i:i + T] for i in range(0, len(elegidos), T)], padres


def _referencia(conf, padre, nodos, pres):
    quiere = fuerza_el_cierre(conf, padre, nodos, pres, ABRE, CIERRA)
    return [CIERRA if x else None for x in quiere]


def test_profundidad_es_padre_mas_uno_y_los_caminos():
    """En las 8 formas: profundidad = padre + 1 (la fila 0, 0), igual a
    ``arbol_q4.profundidades``, y los caminos iguales a los de ``arbol_borrador``
    con ``bits_ancestros``."""
    aq, ar, ab, _ = _mods()
    T = aq.T
    padres = [aq.padres_forma(h) for h in aq.FORMAS]
    for pr in padres:
        assert aq.profundidades(pr) == [p + 1 for p in pr]
    padre = _entero(padres)
    tokens = torch.randint(0, VOCAB, (len(padres), T), dtype=torch.int32,
                           device=DEV)
    caminos, prof = ar.caminos_presupuesto(tokens, padre)
    c_ref, p_ref = ab.caminos_de_tokens(tokens, ab.bits_ancestros(padre))
    assert caminos.dtype == torch.int32 and prof.dtype == torch.int32
    assert caminos.shape == (len(padres) * T, T)
    assert torch.equal(prof, p_ref) and torch.equal(caminos, c_ref.to(caminos.dtype))
    assert torch.equal(prof.view(-1, T), (padre + 1).to(torch.int32))


@pytest.mark.parametrize("forma", range(8))
@pytest.mark.parametrize("presupuesto", range(1, 11))
def test_las_ocho_formas_contra_la_referencia(gancho, forma, presupuesto):
    """Presupuesto 1-2: agotado antes del paso (todas las filas fuerzan); 3 a 9: se
    agota dentro del paso, en la hoja y en la cadena despues de la hoja; 10: no se
    agota. La cadena lleva un cierre natural en el nodo 2: las filas de la cadena
    despues de el no fuerzan, y una hoja hermana o anterior si."""
    aq, _, _, _ = _mods()
    hojas = aq.FORMAS[forma]
    nodos = [20, 21, CIERRA, 22, 23, 24, 25]
    for f, d in enumerate(hojas):
        nodos[aq.T - len(hojas) - 1 + f] = 40 + d  # hoja colgada de la fila d
    (fuerza,), (padre,) = _forzados(gancho, [(CONFIRMADOS, hojas, nodos,
                                              presupuesto)])
    assert fuerza == _referencia(CONFIRMADOS, padre, nodos, presupuesto)


def test_la_hoja_fuerza_y_su_hermana_con_cierre_no(gancho):
    """Forma (1,): hoja colgada de la fila 1, hermana del nodo 2 (un cierre natural).
    Con presupuesto 4 la fila de la hoja (profundidad 2, 4 tokens de pensamiento)
    fuerza; la del nodo 2 no (cerro el pensamiento); la cadena despues tampoco."""
    nodos = [20, CIERRA, 22, 23, 24, 25, 41]  # filas 1-6 la cadena, la 7 la hoja
    (fuerza,), (padre,) = _forzados(gancho, [(CONFIRMADOS, (1,), nodos, 4)])
    hoja = len(padre) - 1
    assert padre[hoja] == 1
    assert fuerza[hoja] == CIERRA
    assert fuerza[2] is None and all(x is None for x in fuerza[3:hoja])


def test_cierre_de_varios_tokens_sigue_el_camino(gancho):
    """Cierre FIN_A FIN_B: una fila cuyo camino termina en FIN_A fuerza FIN_B; la
    hoja hermana (sin FIN_A en su camino) fuerza FIN_A."""
    aq, _, _, _ = _mods()
    nodos = [20, FIN_A, 22, 23, 24, 25, 41]  # forma (1,): hoja hermana de la fila 2
    (fuerza,), (padre,) = _forzados(gancho, [(CONFIRMADOS, (1,), nodos, 2)],
                                    fin=(FIN_A, FIN_B))
    hoja = aq.T - 1
    assert fuerza[2] == FIN_B
    assert fuerza[hoja] == FIN_A and fuerza[1] == FIN_A


def test_lote_mixto(gancho):
    """Tres pedidos con formas distintas y ranuras desordenadas, uno sin
    presupuesto: ese no fuerza nunca; los otros, como la referencia."""
    aq, _, _, _ = _mods()
    pedidos = [
        (CONFIRMADOS, (0, 2), [20, 21, 22, 23, 24, 40, 42], 4),
        ([5, ABRE, 6], (), [30, 31, 32, 33, 34, 35, 36], None),
        ([7, ABRE, 8, 9, 10], (3,), [50, 51, CIERRA, 53, 54, 55, 43], 5),
    ]
    fuerza, padres = _forzados(gancho, pedidos)
    for (conf, _, nodos, pres), f, pr in zip(pedidos, fuerza, padres):
        if pres is None:
            assert f == [None] * aq.T
        else:
            assert f == _referencia(conf, pr, nodos, pres)


def test_apagado_o_sin_arbol_es_upstream(gancho):
    """Con la opcion apagada, o en un paso sin arbol, la salida es la de upstream
    (la de la cadena con las mismas filas)."""
    _, ar, _, _ = _mods()
    pedidos = [(CONFIRMADOS, (0, 1), [20, 21, 22, 23, 24, 40, 41], 4),
               ([5, ABRE, 6], (2,), [30, 31, 32, 33, 34, 35, 42], 3)]
    upstream, _ = _forzados(gancho, pedidos, cadena_upstream=True)
    sin_arbol, _ = _forzados(gancho, pedidos, en_arbol=False)
    gancho.setattr(ar, "PRESUPUESTO", False)
    apagado, _ = _forzados(gancho, pedidos)
    assert sin_arbol == upstream and apagado == upstream
    gancho.setattr(ar, "PRESUPUESTO", True)
    prendido, _ = _forzados(gancho, pedidos)
    assert prendido != upstream  # las hojas cuentan su camino, no la fila anterior


def test_no_elegible_deja_hojas_con_presupuesto(monkeypatch):
    """Con la opcion, un pedido con presupuesto ya no lleva el paso a la cadena; las
    palabras prohibidas y el logit_bias siguen."""
    _, ar, _, _ = _mods()
    n = 3
    uso = np.array([False, True, False])
    malas = np.array([0, 0, 1], dtype=np.int32)
    sm = N(logit_bias_state=N(use_logit_bias=np.zeros(n, bool)),
           bad_words_state=N(num_bad_words=N(np=malas)),
           thinking_budget_state=N(enabled=True, use_thinking_budget=uso),
           sampling_states=N(temperature=N(np=np.full(n, 0.7, np.float32))))
    monkeypatch.setattr(ar.E, "runner", N(sampler=sm))
    monkeypatch.setattr(ar.E, "alt", torch.zeros(1))
    for campo in ("sorteo", "todo_sorteo"):
        monkeypatch.setattr(ar.E, campo, getattr(ar.E, campo))
    monkeypatch.setattr(ar, "CON_HOJAS", True)
    monkeypatch.setattr(ar, "RESIDUO", True)

    def ib(filas):
        return N(has_structured_output_reqs=False, num_reqs=len(filas),
                 idx_mapping_np=np.array(filas))

    monkeypatch.setattr(ar, "PRESUPUESTO", False, raising=False)
    assert ar._no_elegible(ib([0, 1])) == "presupuesto"
    monkeypatch.setattr(ar, "PRESUPUESTO", True)
    assert ar._no_elegible(ib([0, 1])) is None
    assert ar._no_elegible(ib([1, 2])) == "bad_words"


def test_fila_cero_es_el_ancla():
    """SK-102 (``aplicar_forma``) escribe solo las filas de hoja: la fila 0 de cada
    pedido sigue siendo el ancla (el ultimo token confirmado), que el kernel del
    presupuesto lee como columna 0 del camino."""
    aq, ar, _, _ = _mods()
    T, K = aq.T, 16
    g = torch.Generator().manual_seed(20261217)
    formas = list(range(len(aq.FORMAS)))
    R = len(formas)
    slots = R + 3
    idx = torch.randperm(slots, generator=g)[:R].int()
    forma = torch.zeros(slots, dtype=torch.int32)
    forma[idx.long()] = torch.tensor(formas, dtype=torch.int32)
    alt = torch.randint(5000, 6000, (slots, K), generator=g)
    padre = torch.full((R, T), 77, dtype=torch.int32)
    salto = torch.full((R * T,), 77, dtype=torch.int32)
    retro = torch.full((R * T,), 77, dtype=torch.int64)
    ids = torch.randint(0, 5000, (R * T,), generator=g).int()
    d = {k: v.to(DEV) for k, v in dict(forma=forma, idx=idx, alt=alt, padre=padre,
                                         salto=salto, retro=retro, ids=ids).items()}
    ar.aplicar_forma(d["forma"], d["idx"], R, 0, aq.tablas_formas(DEV), d["alt"],
                     False, d["padre"], d["salto"], d["retro"], d["ids"])
    torch.cuda.synchronize()
    out = d["ids"].cpu().view(R, T)
    assert torch.equal(out[:, 0], ids.view(R, T)[:, 0])
    assert d["padre"].cpu()[:, 0].tolist() == [-1] * R
    caminos, prof = ar.caminos_presupuesto(d["ids"].view(R, T), d["padre"])
    assert torch.equal(caminos.view(R, T, T)[:, :, 0].cpu(),
                       ids.view(R, T)[:, :1].expand(R, T))


def _sk104():
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import test_residuo_sk104_q4 as base

    return base


def test_sk104_con_filas_forzadas():
    """Todas las filas de algunos pedidos forzadas a un token X (logit 1e9 sobre la
    fila ya procesada: con top_k 20 y densas). SK-104 da lo mismo que la referencia;
    lo emitido en el corte es X; con la hoja colgada del nodo 0, temperatura > 0 y sin
    cierre de grupo, la hoja se acepta si y solo si es X."""
    base = _sk104()
    aq, rq, sk, rsu = base._mods()
    tab = aq.tablas_formas(DEV)
    R, T = base.R, base.T
    gen = torch.Generator(device=DEV).manual_seed(171217)
    kw = {"use_block_verification": True}
    cuentas = dict(forzados=0, densos=0, filtrados=0, aceptadas=0, rechazadas=0)
    f = torch.arange(T, device=DEV)
    for paso in range(120):
        e = base._paso(gen, aq, tab)
        pl = e["padre"].long()
        cad = (pl == f - 1) | (f == 0)
        tok = e["tok"].view(R, T)
        hoja0 = (~cad) & (pl == 0)
        quiere = {}
        for r in range(0, R, 2 if paso % 2 else 1):
            fila_h = hoja0[r].nonzero().flatten().tolist()
            if fila_h and r % 4 == 0:
                X = int(tok[r, fila_h[0]])
            else:
                X = (int(tok[r].max()) + 1) % base.V
            cadena1 = int(tok[r, 1])
            if cadena1 == X:
                continue
            e["logits"][r * T:(r + 1) * T, X] = 1.0e9
            quiere[r] = (X, fila_h[0] if fila_h else None)
        entrada = (e["logits"], e["dl"], e["tok"], e["cu"], e["pos"], e["idx"],
                   e["padre"], T, e["args"], kw)
        s_ref, n_ref, (a_ref, _, _), _ = rq.aceptar_residuo(
            rsu.rejection_sample, *entrada, unica=False)
        s_sk, n_sk, (a_sk, _, _), _ = sk.aceptar_residuo(
            rsu.rejection_sample, *entrada, unica=False)
        temp = e["temperature"][e["idx"].long()]
        for r, (X, fh) in quiere.items():
            n = int(n_ref[r])
            assert n == int(n_sk[r]) and bool(a_ref[r]) == bool(a_sk[r]), (paso, r)
            assert torch.equal(s_ref[r, :n], s_sk[r, :n]), (paso, r)
            assert int(s_sk[r, 0]) == X, (paso, r)
            abre = (int(e["base"][r]) + 2) % 4 != 0
            if fh is not None and float(temp[r]) > 0 and abre:
                acepta = int(tok[r, fh]) == X
                assert bool(a_sk[r]) == acepta, (paso, r)
                cuentas["aceptadas" if acepta else "rechazadas"] += 1
            cuentas["forzados"] += 1
            cuentas["densos" if bool(e["denso"][r]) else "filtrados"] += 1
    print(f"SK-104 con filas forzadas: {cuentas}")
    assert cuentas["aceptadas"] >= 10 and cuentas["rechazadas"] >= 10, cuentas
    assert cuentas["densos"] >= 1 and cuentas["filtrados"] >= 100, cuentas


def test_la_captura_lee_los_logits_con_el_forzado():
    """La log p de la captura (``lp`` y ``lp_hoja``) sale de ``processed_logits``:
    ``_verify`` los arma con ``apply_sampling_params``, que aplica el presupuesto
    antes de la temperatura, y el rechazo se los pasa a ``rechazo`` (captura
    completa) o a ``rechazo_corrector`` (captura liviana de la capa)."""
    from vllm.v1.worker.gpu.sample import sampler as smp
    from vllm.v1.worker.gpu.spec_decode import rejection_sampler as rs

    aplicar = inspect.getsource(smp.Sampler.apply_sampling_params)
    assert aplicar.index("thinking_budget_state.apply(") < aplicar.index(
        "apply_temperature(")
    verificar = inspect.getsource(rs.RejectionSampler._verify)
    assert "processed_logits = self.sampler.apply_sampling_params(" in verificar
    fuente = inspect.getsource(rs.RejectionSampler)
    for llamada in ("_vivo.rechazo(\n", "_vivo.rechazo_corrector(\n"):
        i = fuente.index(llamada)
        assert fuente[i:i + 200].split("(", 1)[1].lstrip().startswith(
            "processed_logits"), llamada
