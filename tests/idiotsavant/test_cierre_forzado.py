# SPDX-License-Identifier: Apache-2.0
"""PN175 (``cierre_forzado.envolver``) con una y con varias salidas, en CPU.

Lo unico inventado son los tokens que "genera" el modelo. Los arman en resultados las
clases de vLLM que usa el servidor (``OutputProcessor``, ``ParentRequest``,
``RequestOutputCollector`` y el detokenizador), y ``envolver`` corre entero.
``Motor.generate`` reparte un pedido con ``n > 1`` igual que ``AsyncLLM.add_request``.
No prueba el motor, el parser de razonamiento ni el servidor HTTP.

Con ``n = 1`` no se fija si la continuacion lleva o no el token de fin antes de
``</think>``: su efecto no esta medido.
"""

import asyncio
from copy import copy
from types import SimpleNamespace

import pytest
from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from vllm.idiotsavant import cierre_forzado as CF
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.v1.engine import EngineCoreOutput, EngineCoreRequest, FinishReason
from vllm.v1.engine.output_processor import OutputProcessor, RequestOutputCollector
from vllm.v1.engine.parallel_sampling import ParentRequest

# Un token por byte, y despues los marcadores. El de fin es el unico especial.
ALFABETO = sorted(pre_tokenizers.ByteLevel.alphabet())
MARCADORES = ("<think>", "</think>", "<tool_call>", "<|fin|>")
ABRE, CIERRA, HERRAMIENTA, FIN = range(256, 260)
PROMPT = [1, 2, ABRE]
# Con ``stop`` el ultimo token de los guiones es FIN: va en los ids, sin texto.
DELTA, FINAL = RequestOutputKind.DELTA, RequestOutputKind.FINAL_ONLY


@pytest.fixture(scope="module")
def tok():
    t = Tokenizer(models.BPE({c: i for i, c in enumerate(ALFABETO)}, []))
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    t.decoder = decoders.ByteLevel()
    t.add_tokens([AddedToken(x, normalized=False) for x in MARCADORES[:3]])
    t.add_special_tokens([AddedToken(MARCADORES[3], normalized=False)])
    rapido = PreTrainedTokenizerFast(tokenizer_object=t, eos_token=MARCADORES[3])
    ids = rapido.convert_tokens_to_ids(list(MARCADORES))
    assert ids == [ABRE, CIERRA, HERRAMIENTA, FIN]
    return rapido


class Motor:
    """Los pasos salen de ``guiones``: uno por llamada a ``generate``. Cada paso es una
    lista de ``(indice de la salida, tokens, termina)``."""

    def __init__(self, tok, guiones, lento=False) -> None:
        self.tok, self.guiones, self.lento = tok, list(guiones), lento
        self.llamadas = []

    async def generate(self, prompt, params, request_id, **kw):
        ids = prompt["prompt_token_ids"]
        self.llamadas.append((list(ids), params.n, kw))
        salidas = OutputProcessor(self.tok, log_stats=False)
        cola = RequestOutputCollector(params.output_kind, request_id)
        pedido = EngineCoreRequest(
            request_id=f"{request_id}-x",
            external_req_id=request_id,
            prompt_token_ids=list(ids),
            mm_features=None,
            sampling_params=params,
            pooling_params=None,
            arrival_time=0.0,
            lora_request=None,
            cache_salt=None,
            data_parallel_rank=None,
        )
        # como AsyncLLM.add_request
        if params.n == 1:
            nombres = [pedido.request_id]
            salidas.add_request(pedido, None, None, 0, cola)
        else:
            padre, nombres = ParentRequest(pedido), []
            for i in range(params.n):
                nombre, suyos = padre.get_child_info(i)
                hijo = copy(pedido)
                hijo.request_id, hijo.sampling_params = nombre, suyos
                salidas.add_request(hijo, None, padre, i, cola)
                nombres.append(nombre)

        for paso in self.guiones.pop(0):
            salidas.process_outputs(
                [
                    EngineCoreOutput(
                        request_id=nombres[i],
                        new_token_ids=list(tokens),
                        finish_reason=FinishReason.STOP if termina else None,
                    )
                    for i, tokens, termina in paso
                ]
            )
            # con un consumidor lento, la cola junta los deltas de varios pasos
            if not self.lento and (r := cola.get_nowait()) is not None:
                yield r
        if (r := cola.get_nowait()) is not None:
            yield r


def letras(texto):
    return [ALFABETO.index(c) for c in texto]


def correr(tok, n, kind, guiones, lento=False, envuelto=True):
    """``(resultados, motor)``: cada resultado, en datos simples."""
    sp = SamplingParams(n=n, max_tokens=1000, output_kind=kind, temperature=1.0)
    motor = Motor(tok, guiones, lento)

    async def todo():
        gen = motor.generate({"prompt_token_ids": PROMPT}, sp, "pedido")
        if envuelto:
            gen = CF.envolver(
                gen, engine_client=motor, engine_input={}, sampling_params=sp,
                request_id="pedido", tokenizer=tok, chat_template_kwargs=None,
                include_reasoning=True, reasoning_ended=False,
            )  # fmt: skip
        out = []
        async for r in gen:
            # una copia: ``envolver`` vuelve a usar el mismo objeto
            salidas = [
                (o.index, o.text, tuple(o.token_ids), o.finish_reason)
                for o in r.outputs
            ]
            out.append((r.request_id, r.finished, salidas))
        return out

    return asyncio.run(todo()), motor


def por_indice(resultados, kind):
    """``{indice: (texto, ids, motivo)}``, como lo veria el cliente."""
    out = {}
    for _, _, salidas in resultados:
        for i, texto, ids, motivo in salidas:
            previo = out.get(i, ("", (), None)) if kind == DELTA else ("", (), None)
            out[i] = (previo[0] + texto, previo[1] + ids, motivo or previo[2])
    return out


A, B, C, D = letras("abcd")
X = letras("x")
# (indice, tokens, termina): cierran la 0, la 1, ninguna o las dos. Los pasos de las dos
# salidas van intercalados y terminan en momentos distintos.
GUIONES = {
    "cierra la 0": [
        [(0, [A], False), (1, [C], False)],
        [(0, [CIERRA, B, FIN], True)],
        [(1, [D, FIN], True)],
    ],
    "cierra la 1": [
        [(0, [A], False), (1, [C], False)],
        [(0, [B, FIN], True)],
        [(1, [CIERRA, D, FIN], True)],
    ],
    "no cierra ninguna": [
        [(0, [A], False), (1, [C], False)],
        [(1, [D, FIN], True)],
        [(0, [B, FIN], True)],
    ],
    "cierran las dos": [
        [(0, [A, CIERRA], False), (1, [C, CIERRA], False)],
        [(0, [B, FIN], True), (1, [D, FIN], True)],
    ],
}
# Lo que responderia la continuacion, si la hubiera, para cada una de sus salidas.
CONTINUACION = [[(0, [*X, FIN], True), (1, [*X, FIN], True)]]


@pytest.mark.parametrize("lento", [False, True])
@pytest.mark.parametrize("kind", [DELTA, FINAL])
@pytest.mark.parametrize("cual", GUIONES)
def test_con_dos_salidas_no_actua(tok, cual, kind, lento):
    """Cada salida llega con su indice, su texto y sus ids, como sin ``envolver``, y no
    se lanza ninguna continuacion."""
    guiones = [GUIONES[cual], CONTINUACION]
    sin, _ = correr(tok, 2, kind, guiones, lento, envuelto=False)
    con, motor = correr(tok, 2, kind, guiones, lento)
    salidas = por_indice(sin, kind)
    esperado = {i: () for i in (0, 1)}
    for paso in GUIONES[cual]:
        for i, tokens, _ in paso:
            esperado[i] += tuple(tokens)
    # la referencia sirve: trae las dos salidas, sin mezclar
    assert {i: ids for i, (_, ids, _) in salidas.items()} == esperado
    assert por_indice(con, kind) == salidas
    assert con == sin
    assert len(motor.llamadas) == 1


UNA = [[(0, [A], False)], [(0, [B, FIN], True)]]
UNA_CERRADA = [[(0, [A, CIERRA], False)], [(0, [B, FIN], True)]]


def sin_fin(ids):
    """Los ids sin el token de fin: a proposito, no se fija donde queda."""
    return [t for t in ids if t != FIN]


@pytest.mark.parametrize("kind", [DELTA, FINAL])
def test_con_una_salida_sin_cerrar_cierra_y_sigue(tok, kind):
    """``n = 1``: se agrega el cierre, la continuacion lleva todo lo anterior y el
    cliente recibe una sola salida."""
    con, motor = correr(tok, 1, kind, [UNA, [[(0, [*X, FIN], True)]]])
    cierre = tuple(tok.encode("</think>\n\n", add_special_tokens=False))
    assert cierre[0] == CIERRA
    (_, n, _), (prompt2, n2, _) = motor.llamadas
    assert (n, n2) == (1, 1)
    assert sin_fin(prompt2) == [*PROMPT, A, B, *cierre]
    (texto, ids, motivo), *otras = por_indice(con, kind).values()
    assert not otras and motivo == "stop"
    assert sin_fin(ids) == [A, B, *cierre, *X] and texto == "ab</think>\n\nx"
    assert [fin for _, fin, _ in con][-1] and {r for r, _, _ in con} == {"pedido"}


@pytest.mark.parametrize("kind", [DELTA, FINAL])
def test_con_una_salida_cerrada_no_cambia_nada(tok, kind):
    sin, _ = correr(tok, 1, kind, [UNA_CERRADA], envuelto=False)
    con, motor = correr(tok, 1, kind, [UNA_CERRADA])
    assert con == sin and len(motor.llamadas) == 1


@pytest.mark.parametrize("n, actua", [(1, True), (2, False), (5, False)])
def test_aplica_segun_la_cantidad_de_salidas(n, actua):
    sp = SamplingParams(n=n, temperature=1.0)
    assert CF._aplica({}, sp, None, True, False) == actua
    # el resto de las condiciones sigue igual
    assert not CF._aplica({}, sp, {"enable_thinking": False}, True, False)
    assert not CF._aplica(SimpleNamespace(), sp, None, False, False)
