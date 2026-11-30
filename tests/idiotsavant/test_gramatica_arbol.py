# SPDX-License-Identifier: Apache-2.0
"""Salidas estructuradas con el borrador en arbol, de punta a punta en CPU.

Es de verdad: ``EngineCore.step`` y ``step_with_batch_queue``, los dos schedulers,
``StructuredOutputManager``, xgrammar, ``_antes_del_forward`` y el codigo Python de los
kernels de mascaras y de aceptacion (``triton_en_cpu``). La placa es de mentira: inventa
los borradores y los logits de cada nodo, que dependen solo de su camino.

La salida correcta se calcula aparte: token por token, sin borradores, sin xgrammar y
sin mascaras. Cada gramatica es una lista finita de textos, y despues de un prefijo se
puede seguir con lo que siga en alguno. No prueba kernels compilados, HTTP ni una GPU.
"""

import collections
import random
import sys
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import xgrammar as xgr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from triton_en_cpu import Kernel, TritonFalso  # noqa: E402

import vllm.triton_utils  # noqa: E402
from tests.v1.core import utils  # noqa: E402
from vllm.idiotsavant import arbol_borrador as ab  # noqa: E402
from vllm.idiotsavant import arbol_runner as ar  # noqa: E402
from vllm.idiotsavant import gdn_cinta, sk18_attn  # noqa: E402
from vllm.sampling_params import SamplingParams, StructuredOutputsParams  # noqa: E402
from vllm.v1.engine.core import EngineCore  # noqa: E402
from vllm.v1.outputs import DraftTokenIds, ModelRunnerOutput  # noqa: E402
from vllm.v1.request import Request, RequestStatus  # noqa: E402
from vllm.v1.structured_output.backend_types import (  # noqa: E402
    StructuredOutputOptions,
)
from vllm.v1.structured_output.backend_xgrammar import XgrammarBackend  # noqa: E402
from vllm.v1.worker.gpu import structured_outputs as so  # noqa: E402

LETRAS = "abcdefghijklmnopqrstuvwxyz"
EOS, VOCAB = 40, 64
K, T, SLOTS = 8, 9, 4
PROMPT = [30, 31, 32]
CADENA = list(range(-1, K))


def ids(texto):
    return [LETRAS.index(c) for c in texto]


def siguientes(lenguaje, hecho: tuple) -> set[int]:
    """Lo que se puede escribir despues de ``hecho``."""
    textos = [tuple(ids(t)) + (EOS,) for t in lenguaje]
    return {
        t[len(hecho)]
        for t in textos
        if t[: len(hecho)] == hecho and len(t) > len(hecho)
    }


def rama(padre, j):
    out = []
    while j >= 0:
        out.insert(0, j)
        j = padre[j]
    return out


class Placa:
    """El ejecutor: los forwards y el muestreo de un pedido por slot."""

    def __init__(self, modelo, borrador, modo) -> None:
        self.modelo, self.borrador, self.modo = modelo, borrador, modo
        self.slots, self.salida, self.propuesto = {}, {}, {}
        self.cola = collections.deque()
        self.ultimo = None
        self.cuenta = collections.Counter()

    # --- lo que llama EngineCore

    def execute_model(self, so_, non_block=True):
        for r in so_.scheduled_new_reqs:
            self.slots[r.req_id] = len(self.slots)
            self.salida[r.req_id] = ()
        f = Future()
        vacio = not so_.num_scheduled_tokens
        f.set_result(ModelRunnerOutput([], {}) if vacio else None)
        if not vacio:
            pedidos = list(so_.num_scheduled_tokens)
            borradores = {
                i: len(so_.scheduled_spec_decode_tokens.get(i, ())) for i in pedidos
            }
            # los tokens los pone la placa: en modo asincronico el scheduler manda -1
            entradas = {
                i: self.propuesto.get(i, ([], [-1])) if borradores[i] else ([], [-1])
                for i in pedidos
            }
            uniforme = self.modo == "arbol" and self._decidir(so_, pedidos, borradores)
            self.cola.append((so_, pedidos, borradores, entradas, uniforme))
        return f

    def sample_tokens(self, gramatica, non_block=False):
        r = self._muestrear(gramatica)
        if not non_block:
            return r
        f = Future()
        f.set_result(r)
        return f

    def take_draft_token_ids(self):
        # como DraftTokensHandler: sin gramatica en el lote no se copian
        pedidos, con_gramatica = self.ultimo
        return DraftTokenIds(
            list(pedidos),
            [
                list(self.propuesto[i][0]) if con_gramatica else [-1] * K
                for i in pedidos
            ],
        )

    # --- la placa

    def _decidir(self, so_, pedidos, borradores) -> bool:
        n = np.array([so_.num_scheduled_tokens[i] for i in pedidos])
        filas = np.array([1 + borradores[i] for i in pedidos])
        lote = SimpleNamespace(
            num_reqs=len(pedidos),
            num_scheduled_tokens=n,
            idx_mapping=torch.tensor([self.slots[i] for i in pedidos]).int(),
            idx_mapping_np=np.array([self.slots[i] for i in pedidos]),
            has_prefill=any(not self.salida[i] for i in pedidos),
            cu_num_logits_np=np.concatenate([[0], np.cumsum(filas)]),
            num_draft_tokens_per_req=np.array([borradores[i] for i in pedidos]),
            has_structured_output_reqs=so_.has_structured_output_requests,
        )
        runner = SimpleNamespace(sampler=SimpleNamespace())
        estado = SimpleNamespace(rope_state=SimpleNamespace(positions=None))
        ar._antes_del_forward(runner, estado, lote)
        return ar.E.uniforme

    def _muestrear(self, gramatica):
        so_, pedidos, borradores, entradas, uniforme = self.cola.popleft()
        self.cuenta["pasos_en_arbol"] += uniforme
        padres = torch.tensor([CADENA] * (SLOTS + 1), dtype=torch.int32)
        cu, tokens, filas = [0], [], []
        for i in pedidos:
            nodos, padre = entradas[i]
            b = borradores[i]
            nodos, padre = nodos[:b], padre[: b + 1]
            if b:
                padres[self.slots[i], : b + 1] = torch.tensor(padre, dtype=torch.int32)
            for j in range(b + 1):
                # sin la mascara del arbol, la atencion es causal: ve los anteriores
                antes = rama(padre, j) if uniforme else range(j + 1)
                camino = tuple(nodos[k - 1] for k in antes if k)
                filas.append(self.modelo(i, (*self.salida[i], *camino)))
            tokens += [0, *nodos]
            cu.append(len(tokens))
        logits = torch.stack(filas)
        if gramatica is not None:
            self._mascaras(logits, gramatica, pedidos, borradores, cu)
        ar_t = torch.arange(T)
        corrida = (padres.long() == ar_t - 1).long().cumprod(1).bool().contiguous()
        sampled, nacc, camino, _ = ab.aceptar_kernel(
            torch.tensor(tokens),
            logits.argmax(-1),
            torch.tensor(cu),
            padres,
            None if uniforme else corrida,
            T,
            K,
            idx_map=torch.tensor([self.slots[i] for i in pedidos]),
        )
        nuevos = []
        for r, i in enumerate(pedidos):
            n = int(nacc[r])
            suyo = camino[r, : n - 1].tolist()
            if suyo != list(range(1, n)):
                self.cuenta["hermanas_aceptadas"] += 1
            self.cuenta["rechazo_total" if n == 1 else "aceptados"] += bool(
                borradores[i]
            )
            dichos = sampled[r, :n].tolist()
            nuevos.append(dichos)
            self.salida[i] += tuple(dichos)
            self.propuesto[i] = self.borrador(i, self.salida[i])
        self.ultimo = (pedidos, so_.has_structured_output_requests)
        return ModelRunnerOutput(
            req_ids=list(pedidos),
            req_id_to_index={i: n for n, i in enumerate(pedidos)},
            sampled_token_ids=nuevos,
        )

    def _mascaras(self, logits, gramatica, pedidos, borradores, cu):
        por_pedido = None
        if any(borradores.values()):
            por_pedido = np.array([borradores[i] for i in pedidos])
        cu_np = np.array(cu)
        mapa = so._build_grammar_mapping(
            list(pedidos),
            gramatica.structured_output_request_ids,
            cu_np,
            por_pedido,
            1,
            T,
        )
        mascara = torch.from_numpy(np.array(gramatica.grammar_bitmask))
        assert len(mapa) == len(mascara)
        so._apply_grammar_bitmask_kernel[(len(mapa), 1)](
            logits, logits.stride(0), torch.tensor(mapa), torch.tensor(cu),
            mascara.contiguous(), mascara.stride(0), VOCAB,
            MASK_STRIDE=T, BLOCK_SIZE=VOCAB,
        )  # fmt: skip


@pytest.fixture(autouse=True)
def kernels(monkeypatch):
    nombre = "_apply_grammar_bitmask_kernel"
    monkeypatch.setattr(so, nombre, Kernel(getattr(so, nombre), so))
    falso = TritonFalso()
    monkeypatch.setattr(vllm.triton_utils, "triton", falso)
    monkeypatch.setattr(vllm.triton_utils, "tl", falso.tl)
    monkeypatch.setattr(ab, "_k_acep", None)
    monkeypatch.setattr(ab, "preparar_paso_kernel", lambda *a: None)
    monkeypatch.setattr(sk18_attn, "mascara_arbol", lambda *a: torch.zeros(99))
    monkeypatch.setattr(gdn_cinta, "paso_en_arbol", lambda x: None)
    for k, v in {"listo": True, "T": T, "K": K, "uniforme": False}.items():
        monkeypatch.setattr(ar.E, k, v)


def correr(lenguajes, modelo, borrador, modo, asincronico):
    """``({pedido: (salida, estado)}, cuenta)``. ``lenguajes``: uno por pedido, o None
    si no usa gramatica. ``modo``: arbol; degradado (los mismos nodos, en un paso que no
    va en arbol); cadena (cada nodo cuelga del anterior); o sin_borrador."""
    if modo == "cadena":
        con_ramas = borrador

        def borrador(pedido, hecho):
            return con_ramas(pedido, hecho)[0], CADENA

    k: dict = {}
    if modo != "sin_borrador":
        k = {"num_speculative_tokens": K, "speculative_method": "ngram_gpu"}
    s = utils.create_scheduler(
        max_num_seqs=SLOTS,
        async_scheduling=asincronico,
        skip_tokenizer_init=True,
        use_v2_model_runner=True,
        **k,
    )
    # ngram lo apaga en la configuracion, aunque la clase sea AsyncScheduler
    s.vllm_config.scheduler_config.async_scheduling = asincronico
    backend = XgrammarBackend.__new__(XgrammarBackend)
    backend.vocab_size = VOCAB
    backend.disable_any_whitespace = False
    backend.num_speculative_tokens = k.get("num_speculative_tokens", 0)
    vocab = [*LETRAS, *(f"<{i}>" for i in range(len(LETRAS), VOCAB))]
    info = xgr.TokenizerInfo(vocab, vocab_size=VOCAB, stop_token_ids=[EOS])
    backend.compiler = xgr.GrammarCompiler(info)
    s.structured_output_manager.backend = backend

    placa = Placa(modelo, borrador, modo)
    core = EngineCore.__new__(EngineCore)
    core.scheduler, core.model_executor = s, placa
    core.structured_output_manager = s.structured_output_manager
    core.vllm_config = s.vllm_config
    core.log_stats = core.is_pooling_model = False
    core.is_ec_consumer = True  # tambien un motor comun, sin productor de encoder
    core.async_scheduling = asincronico
    core.check_for_draft_tokens = bool(k)
    core.aborts_queue = SimpleNamespace(empty=lambda: True)
    core._should_throttle_prefills = lambda: False
    core.batch_queue_size, core.batch_queue = 2, collections.deque(maxlen=2)

    pedidos = []
    for n, lenguaje in enumerate(lenguajes):
        params = None
        if lenguaje is not None:
            opciones = " | ".join(f'"{t}"' for t in lenguaje)
            params = StructuredOutputsParams(grammar=f"root ::= {opciones}")
        sp = SamplingParams(temperature=0, max_tokens=24, structured_outputs=params)
        sp.update_from_generation_config({}, EOS)
        p = Request(f"p{n}", list(PROMPT), sp, None)
        if params is not None:
            p.structured_output_request.grammar = backend.compile_grammar(
                StructuredOutputOptions.GRAMMAR, params.grammar, {EOS}
            )
        s.add_request(p)
        pedidos.append(p)
    for _ in range(200):
        if not s.has_requests() and not core.batch_queue:
            break
        if asincronico:
            core.step_with_batch_queue()
        else:
            _, hecho = core.step()
            core.post_step(hecho)
    else:
        raise AssertionError("no termino")
    return {
        p.request_id: (tuple(p.output_token_ids), p.status) for p in pedidos
    }, placa.cuenta


def correcta(lenguaje, modelo, pedido):
    """Un token por vez: el preferido entre los que se pueden."""
    hecho: tuple = ()
    while len(hecho) < 24:
        logits = modelo(pedido, hecho).clone()
        if lenguaje is not None:
            puede = siguientes(lenguaje, hecho)
            logits[[i for i in range(VOCAB) if i not in puede]] = -float("inf")
        hecho += (int(logits.argmax()),)
        if hecho[-1] == EOS:
            return hecho, RequestStatus.FINISHED_STOPPED
    return hecho, RequestStatus.FINISHED_LENGTH_CAPPED


def prefiere(reglas, resto="z"):
    """Un modelo que despues de cada texto prefiere, en orden, las letras de
    ``reglas`` (``$`` es el fin)."""

    def modelo(pedido, hecho):
        texto = "".join("$" if t == EOS else LETRAS[t] for t in hecho if t <= EOS)
        logits = -torch.arange(VOCAB, dtype=torch.float32) - 100
        for n, c in enumerate(reglas.get(texto, resto)):
            logits[EOS if c == "$" else LETRAS.index(c)] = 50.0 - n
        return logits

    return modelo


def arbol_fijo(reglas, resto=("zzzzzzzz", CADENA)):
    def borrador(pedido, hecho):
        texto = "".join(LETRAS[t] for t in hecho if t < len(LETRAS))
        nodos, padre = reglas.get(texto, resto)
        return ids(nodos), list(padre)

    return borrador


RAMAS = [-1, 0, 1, 2, 3, 0, 5, 6, 7]  # 1-2-3-4 y 5-6-7-8
# Despues de "q": el ancla de todos los casos. (lenguaje, modelo, borrador)
CASOS = {
    # El primer hijo es invalido y la hermana vale: el scheduler pone -1 en los ocho, y
    # de la fila 1 en adelante casi no quedan mascaras. El modelo prefiere "z".
    "solo vale la hermana": (
        ["qcde", "qab"],
        prefiere({"": "q", "q": "xc", "qc": "zd", "qcd": "ze", "qcde": "$"}),
        arbol_fijo({"q": ("xyyycyyy", RAMAS)}),
    ),
    # Los nodos 1 y 5 forman "ab", que como cadena es valido. Son hermanos: despues de
    # "qb" solo va "x", y la mascara de esa fila es la de "qab".
    "las hermanas juntas parecen una cadena valida": (
        ["qabc", "qbx"],
        prefiere({"": "q", "q": "ba", "qb": "cx", "qbx": "$"}),
        arbol_fijo({"q": ("abczzzzz", [-1, 0, 0, 2, 3, 4, 5, 6, 7])}),
    ),
    # Un hijo que seria valido cuelga de un padre invalido: no se puede aceptar.
    "valido despues de un padre invalido": (
        ["qab", "qcd"],
        prefiere({"": "q", "q": "xc", "qc": "zd", "qcd": "$"}),
        arbol_fijo({"q": ("xabcdzzz", [-1, 0, 1, 2, 0, 4, 5, 6, 7])}),
    ),
    # Se rechaza todo: sale el token corregido, y el paso que sigue parte de ahi.
    "rechazo total y el paso que sigue": (
        ["qabcd"],
        prefiere({"": "q", "q": "za", "qa": "zb", "qab": "zc", "qabc": "zd"}, "z$"),
        arbol_fijo(
            {
                "q": ("xyyyxyyy", RAMAS),
                "qa": ("xyyybyyy", RAMAS),
                "qab": ("xyyycyyy", RAMAS),
            }
        ),
    ),
    # La gramatica termina en una rama y sigue en la otra.
    "termina en una rama": (
        ["qa", "qbcd"],
        prefiere({"": "q", "q": "ba", "qb": "zc", "qbc": "zd", "qbcd": "$"}),
        lambda pedido, hecho: (
            [0, EOS, 25, 25, 1, 2, 25, 25],
            [-1, 0, 1, 2, 3, 0, 5, 6, 7],
        ),
    ),
}
MODOS = ["sin_borrador", "cadena", "degradado", "arbol"]
ASINCRONICO = pytest.mark.parametrize(
    "asincronico", [False, True], ids=["sync", "async"]
)


@ASINCRONICO
@pytest.mark.parametrize("modo", MODOS)
@pytest.mark.parametrize("cual", CASOS)
def test_la_salida_es_la_de_decodificar_sin_borradores(cual, modo, asincronico):
    """No alcanza con que sea valida: es la misma que sin borradores."""
    lenguaje, modelo, borrador = CASOS[cual]
    visto, _ = correr([lenguaje], modelo, borrador, modo, asincronico)
    quiere = correcta(lenguaje, modelo, "p0")
    assert quiere[1] == RequestStatus.FINISHED_STOPPED
    assert "".join(LETRAS[t] for t in quiere[0][:-1]) in lenguaje
    assert visto["p0"] == quiere


def al_azar(semilla):
    """Un modelo que suele preferir algo invalido y un borrador con ramas. Los dos
    dependen solo del pedido y de su camino."""

    def dado(*que):
        return random.Random(repr((semilla, *que)))

    def modelo(pedido, hecho):
        r = dado("modelo", pedido, hecho)
        logits = -torch.arange(VOCAB, dtype=torch.float32) - 100
        for n, c in enumerate(r.sample("abcdz", 5)):
            logits[LETRAS.index(c)] = 50.0 - n
        logits[EOS] = 50.0 - r.choice([0.5, 9])
        return logits

    def borrador(pedido, hecho):
        r = dado("borrador", pedido, hecho)
        padre, nodos = [-1], []
        for j in range(1, T):
            padre.append(r.choice(rama(padre, j - 1)))
            # casi siempre lo que el modelo prefiere ahi, o lo segundo
            camino = tuple(nodos[k - 1] for k in rama(padre, j)[1:-1])
            mejores = modelo(pedido, (*hecho, *camino)).topk(3).indices.tolist()
            usados = [nodos[k - 1] for k in range(1, j) if padre[k] == padre[j]]
            libres = [t for t in mejores if t not in usados]
            nodos.append(r.choice(libres) if libres else 25)
        return nodos, padre

    r = dado("lenguaje")
    lenguaje = {
        "".join(r.choice("abcd") for _ in range(r.randint(3, 9))) for _ in range(14)
    }
    return sorted(lenguaje), modelo, borrador


@ASINCRONICO
@pytest.mark.parametrize("modo", MODOS)
def test_al_azar_con_varios_pedidos_y_solo_uno_con_gramatica(modo, asincronico):
    """Los que no usan gramatica tambien tienen que dar lo suyo. Cuando el otro termina,
    el lote vuelve a ir en arbol."""
    total = collections.Counter()
    for semilla in range(20):
        lenguaje, modelo, borrador = al_azar(semilla)
        lenguajes = [None, lenguaje, None]
        visto, cuenta = correr(lenguajes, modelo, borrador, modo, asincronico)
        total += cuenta
        for n, suyo in enumerate(lenguajes):
            p = f"p{n}"
            assert visto[p] == correcta(suyo, modelo, p), (semilla, p)
    assert bool(total["pasos_en_arbol"]) == (modo == "arbol")
    if modo != "sin_borrador":
        assert total["aceptados"] and total["rechazo_total"]


@ASINCRONICO
def test_sin_gramatica_el_lote_sigue_en_arbol(asincronico):
    """Los lotes sin gramatica no cambian: van en arbol y aceptan hermanas."""
    total = collections.Counter()
    for semilla in range(6):
        _, modelo, borrador = al_azar(semilla)
        visto, cuenta = correr([None, None], modelo, borrador, "arbol", asincronico)
        for p in visto:
            assert visto[p] == correcta(None, modelo, p), (semilla, p)
        total += cuenta
    assert total["pasos_en_arbol"] > 20 and total["hermanas_aceptadas"] > 10
