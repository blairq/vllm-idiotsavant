# SPDX-License-Identifier: Apache-2.0
"""Los taps del borrador en el Qwen4 del fork: la interfaz EAGLE3 ([PN179]).

El target tiene 4 flujos y no se sabe cual de sus tensores lee el borrador; por eso el
tap es uno de los candidatos de ``opciones.TAPS_HC`` (lo decide el gate G4). Garantiza,
con el arnes de CPU de ``test_q4_vllm_vs_hf`` (sus mismos reemplazos, ni uno mas):

- sin taps pedidos el modelo devuelve el tensor de siempre y no calcula nada de mas, y
  pedirlos no le cambia un bit al estado final;
- el id ``i`` es la salida de la capa ``i - 1`` (el 0, los embeddings), tambien en la
  capa que tiene PLE y despues de la ultima, y la lista sale en orden de capa;
- cada candidato es la misma cantidad que da ``Qwen4MoeForCausalLM`` de transformers;
- las tres clases del fork pasan los taps, y el candidato sale del config del borrador;
- ``attn_in_next`` (la toma de SGLang) es ``entrada`` en bf16 aunque la lectura servida
  sea otra (la HC int8): se relee en bf16 desde el residuo que leyo la capa.

    VLLM_TARGET_DEVICE=cpu python -m pytest -q --confcutdir=tests/idiotsavant \
        -p no:cacheprovider tests/idiotsavant/test_q4_taps.py
"""

import dataclasses
import os
import sys
import types

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_q4_vllm_vs_hf as arnes  # noqa: E402

from vllm.forward_context import set_forward_context  # noqa: E402
from vllm.idiotsavant import opciones  # noqa: E402
from vllm.model_executor.model_loader.utils import (  # noqa: E402
    process_weights_after_loading,
)
from vllm.model_executor.models.interfaces import supports_eagle3  # noqa: E402
from vllm.models.qwen4_exp.nvidia import model as q4  # noqa: E402

CAPAS = 8
FRONTERAS = tuple(range(CAPAS + 1))
CANDIDATOS = ("media", "stream0", "stream1", "stream2", "stream3")
CANDIDATOS += ("entrada", "bloque", "mezclador", "attn_in_next")
# attn_in_next es entrada siempre en bf16: sin HC int8 (este arnes) son el mismo tensor
IGUALES = {"attn_in_next": "entrada", "entrada": "attn_in_next"}


def correr(par, ids, taps=(), candidato="media"):
    """Corre ``par.fork`` con esos taps pedidos por la interfaz EAGLE3, y los apaga."""
    fork = par.fork
    decoder = fork.get_submodule(arnes.DECODER[type(fork)])
    fork.set_aux_hidden_state_layers(tuple(taps))
    decoder.tap_hc = candidato
    try:
        with torch.no_grad(), set_forward_context(None, par.vc):
            return fork(
                input_ids=ids,
                positions=torch.arange(ids.numel()),
                query_start_loc=torch.tensor([0, ids.numel()]),
                ngram_context=torch.full((1, 2), arnes.EOS),
            )
    finally:
        fork.set_aux_hidden_state_layers(())
        decoder.tap_hc = "media"


def fronteras_del_oraculo(oraculo, ids):
    """Cada candidato en cada frontera 0..CAPAS, calculado con transformers.

    La frontera ``i`` es lo que hay entre la capa ``i - 1`` y la ``i``.
    """
    modelo = oraculo.model
    residuos, entradas, bloques = [], [], []
    ganchos = []
    for capa in modelo.layers:
        ganchos += [
            capa.register_forward_hook(lambda m, e, s: residuos.append(s[0])),
            capa.attn_hyper_connection.register_forward_hook(
                lambda m, e, s: entradas.append(s[0][0])
            ),
            capa.mlp.register_forward_hook(lambda m, e, s: bloques.append(s[0])),
        ]
    try:
        with torch.no_grad():
            final = modelo(input_ids=ids[None]).last_hidden_state[0]
            embeddings = modelo.embed_tokens(ids)
            residuos.insert(0, embeddings.repeat(1, arnes.HC))
            mezclas = [modelo.hyper_connection_mixer(r) for r in residuos]
    finally:
        for gancho in ganchos:
            gancho.remove()
    flujos = [r.unflatten(-1, (arnes.HC, -1)) for r in residuos]
    senales = {
        "media": [f.mean(-2) for f in flujos],
        # despues de la ultima capa lo que sigue es el mezclador final
        "entrada": [*entradas, final],
        # antes de la primera capa no hay bloque: vale el embedding
        "bloque": [embeddings, *bloques],
        "mezclador": mezclas,
        "attn_in_next": [*entradas, final],
    }
    for k in range(arnes.HC):
        senales[f"stream{k}"] = [f[:, k] for f in flujos]
    assert all(len(v) == CAPAS + 1 for v in senales.values())
    return final, senales


@pytest.fixture(scope="module")
def par():
    """El fork y el oraculo con los mismos pesos y unos tokens; lo que da el oraculo
    en cada frontera y lo que da el fork con todos los ids pedidos, por candidato."""
    with pytest.MonkeyPatch.context() as mp:
        arnes.sustituir(mp)
        oraculo = arnes.armar_oraculo()
        fork, vc = arnes.armar_fork()
        fork.load_weights(arnes.pesos_como_checkpoint(oraculo))
        process_weights_after_loading(fork, vc.model_config, torch.device("cpu"))
        ids = torch.randint(
            0, arnes.EOS, (24,), generator=torch.Generator().manual_seed(3)
        )
        final, senales = fronteras_del_oraculo(oraculo, ids)
        par = types.SimpleNamespace(
            fork=fork, vc=vc, oraculo=oraculo, ids=ids, final=final, senales=senales
        )
        par.todos = {c: correr(par, ids, FRONTERAS, c) for c in CANDIDATOS}
        yield par


def test_los_candidatos_son_los_del_plan():
    assert opciones.TAPS_HC == CANDIDATOS
    por_defecto = {f.name: f.default for f in dataclasses.fields(opciones.Opciones)}
    assert por_defecto["tap_hc"] == "media"


def test_sin_taps_no_cambia_nada(par):
    """Apagados: un tensor, sin trabajo de mas. Prendidos: el mismo estado final."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(q4.Qwen4ExpModel, "_tap_hc", None)  # llamarlo seria un error
        antes = correr(par, par.ids)
    assert isinstance(antes, torch.Tensor)
    assert arnes.diferencia(antes, par.final)[1] < 1e-4
    for candidato, (final, taps) in par.todos.items():
        assert torch.equal(final, antes), candidato
        assert len(taps) == len(FRONTERAS)
        assert all(t.shape == antes.shape and t.dtype == antes.dtype for t in taps)
    assert torch.equal(correr(par, par.ids), antes)


@pytest.mark.parametrize("candidato", CANDIDATOS)
def test_cada_candidato_contra_el_oraculo(par, candidato):
    """El tap del id ``i`` es ese candidato en la frontera ``i`` del oraculo."""
    senales, (_, taps) = par.senales[candidato], par.todos[candidato]
    peor = 0.0
    for i, (tap, esperado) in enumerate(zip(taps, senales)):
        relativa = arnes.diferencia(tap, esperado)[1]
        peor = max(peor, relativa)
        assert relativa < 1e-4, f"{candidato}, id {i}"
        # y no es la frontera de al lado: el id no esta corrido en una capa
        for vecino in (i - 1, i + 1):
            if 0 <= vecino <= CAPAS:
                lejos = arnes.diferencia(tap, senales[vecino])[1]
                assert lejos > 1e-2, f"{candidato}: el id {i} es igual al {vecino}"
    print(f"{candidato}: peor diferencia relativa de los 9 ids {peor:.3e}")
    # ni es otro candidato: de cada uno de los demas se separa en algun id
    for otro in set(CANDIDATOS) - {candidato, IGUALES.get(candidato)}:
        pares = zip(taps, par.senales[otro])
        assert max(arnes.diferencia(t, e)[1] for t, e in pares) > 1e-2, otro


def test_el_id_0_son_los_embeddings(par):
    embeddings = par.fork.model.embed_input_ids(par.ids)
    for candidato in ("media", "stream0", "stream3", "bloque"):
        assert torch.equal(par.todos[candidato][1][0], embeddings), candidato


def test_el_id_i_es_la_salida_de_la_capa_i_menos_1(par):
    """Con el fork solo: la media del residuo que deja cada capa, visto con ganchos."""
    _, residuos = arnes.correr_fork(par.fork, par.vc, par.ids)
    taps = par.todos["media"][1][1:]
    assert len(taps) == len(residuos) == CAPAS
    for i, (tap, residuo) in enumerate(zip(taps, residuos), start=1):
        media = residuo.unflatten(-1, (arnes.HC, -1)).mean(-2)
        assert torch.equal(tap, media), f"id {i}"


def test_se_piden_sueltos_y_salen_en_orden_de_capa(par):
    """Un subconjunto da los mismos tensores, en orden de capa aunque se pida al reves.

    El 1 se lee en la capa que tiene PLE (el residuo es el de antes de sumarlo) y el 8
    despues de la ultima capa.
    """
    assert par.fork.model.layers[1].ple is not None
    for candidato in ("media", "entrada", "mezclador"):
        _, sueltos = correr(par, par.ids, (8, 5, 1), candidato)
        assert len(sueltos) == 3
        for tap, i in zip(sueltos, (1, 5, 8)):
            assert torch.equal(tap, par.todos[candidato][1][i]), f"{candidato}, id {i}"


def test_las_tres_clases_pasan_los_taps(par):
    """``Qwen4ExpForCausalLM`` y ``Qwen4ExpForConditionalGeneration`` llegan al mismo
    ``Qwen4ExpModel``, y los ids por defecto de EAGLE3 son los de 8 capas."""
    envuelto, vc = arnes.armar_fork(envuelto=True)
    envuelto.load_weights(arnes.pesos_como_checkpoint(par.oraculo))
    process_weights_after_loading(envuelto, vc.model_config, torch.device("cpu"))
    for fork in (par.fork, envuelto):
        decoder = fork.get_submodule(arnes.DECODER[type(fork)])
        assert supports_eagle3(fork) and isinstance(decoder, q4.Qwen4ExpModel)
        assert fork.get_eagle3_default_aux_hidden_state_layers() == (2, 4, 5)
        fork.set_aux_hidden_state_layers((2, 4, 5))
        assert decoder.aux_hidden_state_layers == (2, 4, 5)
    final, taps = par.todos["entrada"]
    par_e = types.SimpleNamespace(fork=envuelto, vc=vc)
    final_e, taps_e = correr(par_e, par.ids, (2, 4, 5), "entrada")
    assert torch.equal(final, final_e) and len(taps_e) == 3
    assert all(torch.equal(taps[i], t_e) for i, t_e in zip((2, 4, 5), taps_e))


@pytest.mark.usefixtures("par")
def test_el_candidato_sale_del_config_del_borrador():
    """``tap_hc`` suelto o junto a los ids de tap; sin la clave vale ``media``."""
    borrador = types.SimpleNamespace
    assert opciones.tap_hc(None) == "media"
    assert opciones.tap_hc(borrador(eagle_aux_hidden_state_layer_ids=[2])) == "media"
    assert opciones.tap_hc(borrador(tap_hc="stream2")) == "stream2"
    assert opciones.tap_hc(borrador(dflash_config={"tap_hc": "bloque"})) == "bloque"
    assert opciones.tap_hc(borrador(eagle_config={"tap_hc": "entrada"})) == "entrada"
    with pytest.raises(ValueError, match="promedio"):
        opciones.tap_hc(borrador(dflash_config={"tap_hc": "promedio"}))
    # del --speculative-config a la opcion: configurar() lee el config del borrador
    vc = types.SimpleNamespace(
        speculative_config=types.SimpleNamespace(
            tree_drafting=False,
            draft_vocab_size=0,
            draft_residual_scale=0,
            draft_model_config=borrador(
                hf_config=borrador(dflash_config={"tap_hc": "bloque"})
            ),
        ),
        model_config=borrador(hf_config=None, max_model_len=4096),
        scheduler_config=borrador(max_num_seqs=4, max_num_batched_tokens=4096),
        cache_config=borrador(prefix_cache_retention_interval=0),
        kv_transfer_config=None,
    )
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(opciones, "_al_configurar", lambda: None)
        mp.setattr(opciones, "_actual", None)
        opciones.configurar(vc)
        assert opciones.actual().tap_hc == "bloque"
        vc.speculative_config = None
        opciones.configurar(vc)
        assert opciones.actual().tap_hc == "media"
    # de la opcion al modelo, y un flujo que el target no tiene se rechaza al armarlo
    con_stream3 = dataclasses.replace(opciones.actual(), tap_hc="stream3")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(opciones, "_actual", con_stream3)
        assert arnes.armar_fork()[0].model.tap_hc == "stream3"
        with pytest.raises(ValueError, match="stream3"):
            arnes.armar_fork(hc_count=2)


@pytest.mark.parametrize("capa", (1, 5))
def test_attn_in_next_con_la_hc_int8_se_relee_en_bf16(par, capa):
    """Con la lectura de la HC int8 (aca una falsa que corre la bf16 y corre la entrada)
    en la capa del tap, ``entrada`` es lo servido y ``attn_in_next`` sigue siendo la
    entrada en bf16 del oraculo, releida del residuo que leyo la capa (en la 1, con la
    PLE sumada). El estado final es el de la lectura servida: el tap no lo toca."""
    from vllm.idiotsavant import hc_int8_q4

    hc = par.fork.model.layers[capa].attn_hyper_connection

    def falsa(hc_, h, y, iny):
        hc_.hc_int8 = False
        try:
            ho, ent, z = hc_.mix(h) if y is None else hc_.combine_and_mix(h, y, iny)
        finally:
            hc_.hc_int8 = True
        return ho, ent * 1.01 + 0.01, z

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(hc_int8_q4, "lectura", falsa)
        mp.setattr(hc, "hc_int8", True)
        servido = {c: correr(par, par.ids, (capa,), c) for c in CANDIDATOS[-4:]}
    final, (tap,) = servido["attn_in_next"]
    assert not torch.equal(final, par.todos["entrada"][0])
    assert torch.equal(tap, par.todos["attn_in_next"][1][capa])
    assert arnes.diferencia(tap, par.senales["attn_in_next"][capa])[1] < 1e-4
    _, (entrada,) = servido["entrada"]
    assert arnes.diferencia(entrada, tap)[1] > 5e-3
    for c, (f, _) in servido.items():
        assert torch.equal(f, final), c


def test_lectura_bf16_es_la_entrada_de_mix(par):
    """``GatedResidual.lectura_bf16`` sobre el residuo da lo mismo que ``mix``, bit a
    bit, tambien en el mezclador final (sin inject)."""
    h = torch.randn(5, arnes.HC * par.fork.model.config.hidden_size,
                    generator=torch.Generator().manual_seed(4))
    h = h.to(par.final.dtype)
    for hc in (par.fork.model.layers[3].attn_hyper_connection,
               par.fork.model.hyper_connection_mixer):
        assert torch.equal(hc.lectura_bf16(h), hc.mix(h)[1])
