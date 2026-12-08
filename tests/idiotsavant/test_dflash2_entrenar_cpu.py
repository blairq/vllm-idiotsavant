# SPDX-License-Identifier: Apache-2.0
"""The DFlash2 retraining chain on CPU (DECISIONES rows 29 and 49): capture of the
draft taps from the served model without speculation, along the served path (prompt
prefill and one decode step per generated token), the training samples, the trainer
and the draft selection of the served comparison.

What it guards:

* ``captura_taps_q4``: writes only while armed, only from TP rank 0, prefill and
  decode rows from the armed position on, only the real rows of the step, and stops
  when the disk is short; in the fork model the capture leaves the final state bit
  for bit equal and its taps are the ``attn_in_next`` taps of the EAGLE3 interface.
* ``captura_dflash2_q4``: the decode capture of one generation (fake server running
  the hook per step) gives a sample whose taps are the steps' and whose targets are
  each step's top-16 on the row that predicts that token; ``juntar_crudo`` refuses
  ids or positions that are not the sequence's.
* ``dflash2_datos``: opencode recordings to (prompt, response) ids, the stored range,
  sample round trip and loss mask; generation prompts are not the served battery.
* ``entrenar_dflash2_q4``: zero-initialised LoRA keeps the draft, the merge is
  W + s B A, TV/CE, the sampling transforms of the offline acceptance, anchors start
  at the first generated token, a tiny draft trains (loss goes down), the merged
  model reloads and evaluates like the LoRA, and the output folder can never be the
  current draft; ``--repetir`` oversamples a group's anchors with a fixed seed (no
  change without it), the ``reparto`` rows count training tokens per group, and
  ``--solo-datos`` stops before loading the draft.
* the ``velocidad agente`` row of ``pruebas_q4.py dflash`` sends the held-out agent
  prompts of the capture plan (shortest / middle / longest) as recorded, greedy and
  600 tokens, and is skipped with its reason when there is no plan.
* ``--borrador`` of pruebas_q4/perfil_q4/verif_exacta_q4 picks the draft to serve;
  tools that do not serve it do not offer it.

    lanzar_q4.py pruebas --tanda dflash2_entrenar --cpu --fondo
"""

import json
import os
import pathlib
import sys
import types

import numpy as np
import pytest
import torch

RAIZ = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "tools/idiotsavant/qwen4_looped"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import borrador_ref as R  # noqa: E402
import captura_dflash2_q4 as C  # noqa: E402
import dflash2_datos as D  # noqa: E402
import entrenar_dflash2_q4 as E  # noqa: E402

from vllm.idiotsavant import captura_taps_q4 as cap  # noqa: E402

# ----------------------------------------------------------------- captura (vLLM)


def _paso(tmp, desde, rango=0, filas=6, n=8, p0=100):
    buf = torch.randn(n, 2, 16).to(torch.bfloat16)
    ids = torch.arange(1000, 1000 + n)
    pos = torch.arange(p0, p0 + n)
    if desde is not None:
        (tmp / cap.ARMADO).write_text(str(desde))
    return buf, cap.despues(ids, pos, filas, buf=buf, destino=tmp, rango=rango)


def test_capture_writes_only_armed_rank0_real_rows(tmp_path, monkeypatch):
    from safetensors.torch import load_file

    monkeypatch.setenv("VLLM_Q4_CAPTURA_TAPS_MIN_GB", "0")
    assert _paso(tmp_path, None)[1] is None                    # not armed
    assert _paso(tmp_path, 0, rango=1)[1] is None              # rank 1
    assert _paso(tmp_path, 500)[1] is None                     # all before desde
    buf, ruta = _paso(tmp_path, 102)
    t = load_file(str(ruta))
    assert t["pos"].tolist() == [102, 103, 104, 105]           # 6 real rows, >= 102
    assert t["ids"].tolist() == [1002, 1003, 1004, 1005]
    assert torch.equal(t["taps"], buf[2:6])
    buf, ruta = _paso(tmp_path, 0, filas=1)                    # a decode step
    t = load_file(str(ruta))
    assert t["pos"].tolist() == [100] and torch.equal(t["taps"], buf[:1])
    monkeypatch.setenv("VLLM_Q4_CAPTURA_TAPS_MIN_GB", "1e12")
    with pytest.raises(RuntimeError, match="libres"):
        _paso(tmp_path, 0)


def test_capture_layers_are_draft_ids_plus_one():
    assert cap.ids_del_modelo(cap.CAPAS, 40) == {20: 0, 24: 1, 28: 2, 32: 3, 36: 4}
    with pytest.raises(ValueError):
        cap.ids_del_modelo((19, 39), 40)
    with pytest.raises(ValueError):
        cap.ids_del_modelo((3, 3), 40)


@pytest.fixture(scope="module")
def par():
    pytest.importorskip("transformers.models.qwen4_moe")
    import test_q4_taps as T
    import test_q4_vllm_vs_hf as arnes

    from vllm.model_executor.model_loader.utils import process_weights_after_loading

    with pytest.MonkeyPatch.context() as mp:
        arnes.sustituir(mp)
        oraculo = arnes.armar_oraculo()
        fork, vc = arnes.armar_fork()
        fork.load_weights(arnes.pesos_como_checkpoint(oraculo))
        process_weights_after_loading(fork, vc.model_config, torch.device("cpu"))
        ids = torch.randint(0, arnes.EOS, (24,),
                            generator=torch.Generator().manual_seed(3))
        yield types.SimpleNamespace(fork=fork, vc=vc, ids=ids, T=T, arnes=arnes)


def test_capture_in_the_model_keeps_output_and_matches_eagle3_taps(par, tmp_path,
                                                                    monkeypatch):
    """The trunk fills the buffer; ``despues`` (called by the runner after the
    forward) writes the real rows: equal to the EAGLE3 ``attn_in_next`` taps."""
    from safetensors.torch import load_file

    decoder = par.fork.get_submodule(par.arnes.DECODER[type(par.fork)])
    sin = par.T.correr(par, par.ids)
    _, eagle = par.T.correr(par, par.ids, (2, 6), "attn_in_next")
    H = decoder.config.hidden_size
    monkeypatch.setenv("VLLM_Q4_CAPTURA_TAPS_MIN_GB", "0")
    (tmp_path / cap.ARMADO).write_text("0")
    buf = torch.zeros(64, 2, H, dtype=sin.dtype)
    decoder._captura_capas, decoder._captura_buf = {2: 0, 6: 1}, buf
    try:
        con = par.T.correr(par, par.ids)
    finally:
        decoder._captura_capas, decoder._captura_buf = {}, None
    assert torch.equal(con, sin)
    n = par.ids.numel()
    ruta = cap.despues(par.ids, torch.arange(n), n, buf=buf, destino=tmp_path,
                       rango=0)
    t = load_file(str(ruta))
    assert t["ids"].tolist() == par.ids.tolist()
    assert torch.equal(t["taps"][:, 0], eagle[0])
    assert torch.equal(t["taps"][:, 1], eagle[1])


class _Servidor:
    """Generates ``gen`` after ``prompt``: the runner hook runs once for the prefill
    (in two chunks) and once per decode step (every token but the last)."""

    def __init__(self, crudo, gen, monkeypatch):
        self.crudo, self.gen = crudo, gen
        self.tabla = torch.randn(400, 2, 8).to(torch.bfloat16)
        monkeypatch.setenv("VLLM_Q4_CAPTURA_TAPS_MIN_GB", "0")

    def _paso(self, seq, a, b):
        ids = torch.tensor(seq[a:b])
        cap.despues(ids, torch.arange(a, b), b - a, buf=self.tabla[ids],
                    destino=self.crudo, rango=0)

    def generar(self, nombre, prompt, max_tokens, limite, logprobs=None,
                muestreo=None):
        seq = prompt + self.gen
        P = len(prompt)
        self._paso(seq, 0, P // 2)
        self._paso(seq, P // 2, P)
        for p in range(P, len(seq) - 1):
            self._paso(seq, p, p + 1)
        top = [{t: -0.1, **{x: -5.0 - x / 1000 for x in range(300, 300 + logprobs)}}
               for t in self.gen]
        return {"ids": list(self.gen), "top": top, "generados": len(self.gen),
                "cortado": False, "tg": 100.0}


def test_decode_capture_gives_served_path_taps_and_step_targets(tmp_path,
                                                                 monkeypatch):
    crudo = tmp_path / "crudo"
    crudo.mkdir()
    prompt, gen = list(range(10, 40)), list(range(100, 120))
    s = _Servidor(crudo, gen, monkeypatch)
    item = D.Item("x", "agente", "t", prompt, None)
    a = types.SimpleNamespace(tope_generar=60, max_tokens=64, temperatura_agente=0.35,
                              muestreo_captura="ficha")
    m, r = C.capturar_uno(s, item, crudo, a)
    assert m["meta"]["perfil"] == "ficha"
    assert not (crudo / cap.ARMADO).exists() and not list(crudo.glob("c_*"))
    t = m["tensores"]
    seq = prompt + gen
    ini = int(m["meta"]["inicio"])
    assert t["tokens"].tolist() == seq[ini:]
    assert torch.equal(t["taps"][:-1], s.tabla[torch.tensor(seq[ini:-1])])
    assert not t["taps"][-1].any()                    # last token: never fed back
    # row P - 1 + i predicts generated token i, with that step's top-16
    filas = np.nonzero(t["perdida"].numpy())[0]
    assert filas[0] == len(prompt) - 1 - ini and len(filas) == len(gen)
    assert t["top_ids"][filas, 0].tolist() == gen
    # the tool's own alignment check: sampled token in the stored top-16, and the
    # step files counted (2 prefill chunks + one per fed decode step)
    assert r["en_top"] == 1.0 and r["top1"] == 1.0
    assert r["archivos"] == 2 + len(gen) - 1
    shifted = {"top_ids": np.roll(t["top_ids"].numpy(), 1, 0)}
    assert C.alineacion(gen, shifted, len(prompt) - ini)[0] < 0.2
    assert C.muestreo_de(item, a)["temperature"] == 0.35
    item.grupo = "codigo"
    assert C.muestreo_de(item, a)["temperature"] == 1.0


def test_capture_defaults_to_the_real_opencode_sampling():
    """DECISIONES 67 (owner: «pone esos valores tambien para entrenar el dflash2»):
    by default every captured request is sampled with an opencode profile from the
    one table (perfiles_q4, the one the battery uses), never greedy: top_k 20,
    presence 1.5, a fixed seed per request. A recorded opencode request keeps the
    profile its values match; otherwise the declared coder/primary split.
    ``--muestreo-captura ficha`` goes back to the sampling before 67."""
    import perfiles_q4 as PF
    import pruebas_q4

    assert pruebas_q4.PERFILES_OPENCODE is PF.PERFILES_OPENCODE    # one table
    a = C.parser().parse_args(["planear"])
    assert a.muestreo_captura == "opencode"
    grabado = {**PF.PERFILES_OPENCODE["primary"]["muestreo"], "presence_penalty": 0}
    items = [D.Item("oc-a", "agente", "t", [1], muestreo=grabado),
             D.Item("oc-b", "agente", "t", [1], muestreo={"temperature": 1.0}),
             D.Item("p-c", "pensar", "t", [1]), D.Item("x-d", "textos", "t", [1])]
    assert C.perfil_de(items[0], a) == ("primary", "recorded")
    assert C.perfil_de(items[1], a)[1] == "split"
    for it in items:
        perfil, _ = C.perfil_de(it, a)
        assert perfil in PF.PERFILES_CAPTURA
        m = C.muestreo_de(it, a)
        assert m["temperature"] > 0 and m["top_k"] == 20
        assert m["presence_penalty"] == 1.5
        assert m == {**PF.PERFILES_OPENCODE[perfil]["muestreo"],
                     "seed": PF.semilla_de(it.id, C.SEMILLA)}
    seeds = {C.muestreo_de(it, a)["seed"] for it in items}
    assert len(seeds) == len(items)                     # one seed per request
    split = [PF.perfil_repartido(f"id-{k}") for k in range(200)]
    assert 60 < split.count("coder") < 140              # a real half-and-half
    viejo = C.parser().parse_args(["planear", "--muestreo-captura", "ficha"])
    assert C.muestreo_de(items[2], viejo)["temperature"] == 1.0
    assert C.muestreo_de(items[0], viejo)["temperature"] == 0.35


def test_join_raw_steps_checks_ids_and_positions(tmp_path, monkeypatch):
    monkeypatch.setenv("VLLM_Q4_CAPTURA_TAPS_MIN_GB", "0")
    seq = list(range(1000, 1010))
    (tmp_path / cap.ARMADO).write_text("3")
    partes = []
    for a, b in ((0, 6), (6, 7), (7, 8), (8, 9), (9, 10)):   # (9, 10): cut request
        buf = torch.randn(b - a, 2, 16).to(torch.bfloat16)
        cap.despues(torch.tensor(seq[a:b]), torch.arange(a, b), b - a, buf=buf,
                    destino=tmp_path, rango=0)
        partes.append(buf[max(0, 3 - a):])
    taps = C.juntar_crudo(tmp_path, seq, 3, 5)
    esperado = torch.cat(partes[:-1])[2:]
    assert torch.equal(taps[:-1], esperado) and not taps[-1].any()
    assert taps.shape[0] == len(seq) - 5
    assert not list(tmp_path.glob("c_*"))          # consumed
    cap.despues(torch.tensor(seq[3:9]), torch.arange(3, 9), 6,
                buf=torch.zeros(6, 2, 16, dtype=torch.bfloat16), destino=tmp_path,
                rango=0)
    with pytest.raises(ValueError, match="ids"):
        C.juntar_crudo(tmp_path, [0] * 10, 3, 3)

# ----------------------------------------------------------------- datos


def _fila_pedido(prompt, resp, ruta="/v1/chat/completions"):
    sse = "\n".join([
        "data: " + json.dumps({"choices": [{"delta": {}}],
                               "prompt_token_ids": prompt}),
        "data: " + json.dumps({"choices": [{"delta": {"content": "x"},
                                            "token_ids": resp}]}),
        "data: [DONE]"])
    return {"n": 1, "ruta": ruta, "estado": 200, "sse": sse,
            "respuesta": {"token_ids": resp, "error": None}}


def test_opencode_recordings_to_items(tmp_path):
    for corrida, tarea in (("r1", "fix_bug"), ("r1", "cli_flag"), ("r2", "cli_flag")):
        d = tmp_path / corrida / "sesiones" / tarea
        d.mkdir(parents=True)
        base = 100 if tarea == "fix_bug" else 0
        filas = [{**_fila_pedido([base + 1, 2, 3], [4, 5]),
                  "pedido": {"model": "q4", "temperature": 0.7, "top_k": 20,
                             "messages": []}},
                 _fila_pedido([base + 1, 2], [9]),
                 {"ruta": "/v1/models", "estado": 200}]
        if corrida == "r2":
            filas.append({**_fila_pedido([7], [8]), "estado": 400})
        (d / "pedidos.jsonl").write_text("\n".join(json.dumps(f) for f in filas))
    items, cuenta = D.de_opencode(tmp_path)
    assert cuenta["archivos"] == 3 and cuenta["sin_ids"] == 1
    assert cuenta["repetidos"] == 2               # same pairs in r2/cli_flag
    assert len(items) == 4
    por = {(x.tarea, tuple(x.prompt)): x for x in items}
    assert por[("cli_flag", (1, 2, 3))].resp == [4, 5]
    assert por[("fix_bug", (101, 2))].resp == [9]
    # the recorded sampling travels with the item (DECISIONES 67), nothing else
    assert por[("cli_flag", (1, 2, 3))].muestreo == {"temperature": 0.7, "top_k": 20}
    assert por[("fix_bug", (101, 2))].muestreo is None
    assert [x.apartado for x in items] == [x.tarea == "fix_bug" for x in items]


def test_stored_range_and_sample_round_trip(tmp_path):
    assert D.tramo(5000, 5100) == (5000 - D.CONTEXTO_MIN, 5100)
    assert D.tramo(5000, 9000) == (5000 - D.CONTEXTO, 9000)
    assert D.tramo(100, 1000) == (0, 1000)
    item = D.Item("a/b", "agente", "t", list(range(300)), list(range(300, 400)))
    ini, fin = D.tramo(300, 400)
    taps = torch.randn(fin - ini, 2, 8).to(torch.bfloat16)
    L = 400
    tops = {"top_ids": np.tile(np.arange(16, dtype=np.int32), (L - 1, 1)),
            "top_lp": np.full((L - 1, 16), -2.0, np.float32)}
    ruta = D.escribir_muestra(tmp_path, D.armar_muestra(item, ini, taps, tops))
    t, meta = D.leer_muestra(ruta)
    assert meta["inicio"] == str(ini) and meta["prompt"] == "300"
    assert torch.equal(t["taps"], taps)
    # row t predicts t + 1: loss from the row of the last prompt token on
    perdida = t["perdida"].numpy()
    assert perdida[: 299 - ini].sum() == 0 and perdida[299 - ini: -1].all()
    assert perdida[-1] == 0
    with pytest.raises(ValueError):
        D.armar_muestra(item, ini, taps[1:], tops)


def test_generation_prompts_are_not_the_served_battery():
    import dflash2_textos as T
    import textos_en_q4 as B

    servidos = [*B.PEDIDOS.values(), *B.SUELTOS.values(), B.PEDIDO_CALENTAR]
    for lista in T.GRUPOS.values():
        for texto in lista:
            assert all(s[:60] not in texto and texto[:60] not in s for s in servidos)
    assert all(i < len(T.GRUPOS[g]) for g, i in T.APARTADOS)


def test_plan_order_is_mixed_and_fixed():
    """Origins and held-out mixed (a cut keeps the proportions), same order on
    every run (capture resumes by sample name)."""
    grupos = ["agente"] * 30 + ["pensar_x"] * 30 + ["codigo"] * 30
    items = [D.Item(str(i), g, "t", [1], [2], apartado=i % 3 == 0)
             for i, g in enumerate(grupos)]
    orden = C.ordenar(items)
    assert C.ordenar(items) == orden
    primeros = orden[:30]
    assert {C.origen(x) for x in primeros} == {"agente", "pensar", "textos"}
    assert 0 < sum(x.apartado for x in primeros) < 30


def test_plan_estimates_use_the_token_cap():
    est = C.estimadas("pensar=1000,textos=3700")
    grabada = D.Item("a", "agente", "t", [1] * 10, [2] * 9000)
    nueva = D.Item("b", "pensar_x", "t", [1] * 10, None)
    assert C.largo_resp(grabada, est, 4096) == 4096
    assert C.largo_resp(nueva, est, 4096) == 1000
    por = C.resumen_plan([grabada, nueva], est, 4096)
    assert por["agente"]["resp"] == 4096 and por["pensar_x"]["estimada"] == 1000


def test_pilot_covers_the_three_origins_with_held_out(tmp_path):
    grupos = ["agente"] * 6 + ["pensar_funcion"] * 6 + ["codigo"] * 6
    items = [D.Item(f"i{k}", g, "t", [1], [2], apartado=k % 6 == 5)
             for k, g in enumerate(grupos)]
    piloto = C.elegir_piloto(items, 14)
    assert len(piloto) == 14
    assert {C.origen(x) for x in piloto} == {"agente", "pensar", "textos"}
    assert sum(x.apartado for x in piloto) == 3
    ruta = tmp_path / "plan.jsonl"
    ruta.write_text("\n".join(json.dumps(x.__dict__) for x in items))
    assert [x.id for x in C.leer_plan(ruta)] == [x.id for x in items]


def test_raw_logprobs_check_reads_the_server_args(tmp_path):
    panel = types.SimpleNamespace(anotar=lambda texto: None)
    log = tmp_path / "s.log"
    log.write_text("INFO non-default args: {'model': 'x', 'port': 8010}\n")
    C.revisar_logprobs(log, panel)
    log.write_text("INFO non-default args: {'logprobs_mode': 'processed_logprobs'}\n")
    with pytest.raises(SystemExit):
        C.revisar_logprobs(log, panel)


# ----------------------------------------------------------------- entrenador

H, V, NT = 64, 300, 2


def _config():
    return {
        "hidden_size": H, "vocab_size": V, "num_hidden_layers": 2,
        "intermediate_size": 128, "rms_norm_eps": 1e-6, "num_attention_heads": 4,
        "num_key_value_heads": 2, "head_dim": 16, "is_causal": True,
        "layer_types": ["sliding_attention"] * 2, "sliding_window": 16,
        "use_sliding_window": True, "max_window_layers": 2,
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
        "block_size": 4, "architectures": ["DFlash2DraftModel"],
        "dflash_config": {"block_size": 4, "target_layer_ids": [0, 1],
                          "mask_token_id": V - 1, "conv_kernel_size": 2,
                          "conv_group_size": 16, "selector_rank": 8,
                          "selector_top_k": 4},
    }


def _borrador(d: pathlib.Path):
    from safetensors.torch import save_file

    d.mkdir(parents=True)
    c = _config()
    (d / "config.json").write_text(json.dumps(c))
    g = torch.Generator().manual_seed(0)
    t = {}
    for k, forma in R.formas_esperadas(c).items():
        if k.endswith("norm.weight"):
            t[k] = torch.ones(forma)
        elif k.endswith("base_kernel"):
            b = torch.zeros(forma)
            b[:, 0] = 1
            t[k] = b
        else:
            t[k] = torch.randn(forma, generator=g) * 0.05
    save_file(t, str(d / "model.safetensors"))


def _target(datos: pathlib.Path):
    from safetensors.torch import save_file

    g = torch.Generator().manual_seed(1)
    modelo = datos / "modelo"
    modelo.mkdir(parents=True)
    emb = torch.randn(V, H, generator=g)
    save_file({"model.language_model.embed_tokens.weight": emb},
              str(modelo / "resto.safetensors"))
    cabeza = datos / "cabeza"
    cabeza.mkdir()
    q = torch.randint(-127, 128, (V, H), generator=g, dtype=torch.int8)
    save_file({"q": q, "s": torch.full((V,), 0.01)},
              str(cabeza / "lm_head_int8rg.safetensors"))
    (cabeza / "lm_head_int8rg.json").write_text(json.dumps(
        {"variante": "int8rg", "rotar": True}))
    return modelo, cabeza


def _muestras(captura: pathlib.Path, n=6):
    """Periodic sequences: the next tokens follow from the context."""
    captura.mkdir(parents=True)
    tabla = torch.randn(V, NT, H, generator=torch.Generator().manual_seed(2))
    for s in range(n):
        periodo = [3 + s, 50 + s, 120 + s, 7 + 2 * s, 200 - s]
        seq = [periodo[i % 5] for i in range(80)]
        item = D.Item(f"m{s}", "agente" if s % 2 else "codigo", f"t{s}", seq[:30],
                      seq[30:], apartado=s == 0)
        L = len(seq)
        top_ids = np.zeros((L - 1, 16), np.int32)
        top_lp = np.full((L - 1, 16), -12.0, np.float32)
        for t in range(L - 1):
            top_ids[t] = [seq[t + 1]] + [x for x in range(16) if x != seq[t + 1]][:15]
            top_lp[t, 0] = -0.05
        ini, _ = D.tramo(30, L)
        taps = tabla[torch.tensor(seq[ini:])].to(torch.bfloat16)
        D.escribir_muestra(captura, D.armar_muestra(
            item, ini, taps, {"top_ids": top_ids, "top_lp": top_lp}))


@pytest.fixture()
def mundo(tmp_path):
    datos = tmp_path / "datos"
    (datos / "t").mkdir(parents=True)
    _borrador(datos / "q4-dflash2")
    modelo, cabeza = _target(datos)
    _muestras(datos / "t" / "captura")
    return types.SimpleNamespace(datos=datos, modelo=modelo, cabeza=cabeza)


def test_zero_lora_keeps_the_draft_and_merge_is_w_plus_sba(mundo):
    m, _, _ = R.cargar_borrador(str(mundo.datos / "q4-dflash2"), dtype=torch.float32,
                                device="cpu")
    x = torch.randn(3, H)
    antes = m.layers[0].q_proj(x)
    loras = E.poner_lora(m, 4, 8.0, fc=False)
    assert torch.equal(m.layers[0].q_proj(x), antes)
    lo = loras["layers.0.self_attn.q_proj.weight"]
    lo.B.data.normal_()
    esperado = lo.base.weight + 2.0 * lo.B @ lo.A
    assert torch.allclose(lo.fusionado(), esperado)
    assert torch.allclose(m.layers[0].q_proj(x), x @ esperado.T, atol=1e-5)
    assert set(loras) <= set(R.formas_esperadas(_config()))


def test_tv_ce_loss():
    p = torch.tensor([[[0.75, 0.25]]])
    ids = torch.tensor([[[0, 1]]])
    logits = torch.full((1, 1, 4), -30.0)
    logits[0, 0, 0] = 0.0
    tot, tv, ce = E.perdida(logits, ids, p, torch.ones(1, 1, dtype=torch.bool),
                            torch.ones(1), 1.0, False)
    assert abs(float(tv) - 0.25) < 1e-4     # 0.5 * (|0.75-1| + 0.25 + 0)
    assert float(ce) > 5                    # 0.25 * 30


def test_sampling_transforms_of_the_offline_acceptance():
    """crudo = renormalised top-16; ficha keeps the nucleus up to 0.95; agente
    (T 0.35) sharpens it."""
    lp = torch.log(torch.tensor([[0.6, 0.3, 0.06, 0.04]]))
    assert torch.allclose(E.procesar(lp, 1.0, 1.0), torch.exp(lp))
    ficha = E.procesar(lp, 1.0, 0.95)
    assert ficha[0, 3] == 0 and torch.allclose(ficha[0, :3], torch.tensor(
        [0.6, 0.3, 0.06]) / 0.96)
    agente = E.procesar(lp, 0.35, 0.95)
    assert agente[0, 0] > 0.85 and agente[0, 2:].sum() == 0
    # min_p (vLLM order: after temperature, before top_p) drops what is below
    # min_p * max: 0.04 < 0.08 * 0.6
    con_min_p = E.procesar(lp, 1.0, 1.0, 0.08)
    assert con_min_p[0, 3] == 0 and con_min_p[0, 2] > 0
    # DECISIONES 67: the real opencode profiles are also evaluated, from the one table
    import perfiles_q4

    assert set(E.MUESTREOS) == {"crudo", "ficha", "agente", "coder", "primary"}
    for n in ("coder", "primary"):
        m = perfiles_q4.PERFILES_OPENCODE[n]["muestreo"]
        assert E.MUESTREOS[n] == (m["temperature"], m["top_p"], m["min_p"])


def test_anchors_start_at_the_first_generated_token(mundo):
    ruta = D.listar_muestras(mundo.datos / "t" / "captura")[1]
    mu = E.Muestra(ruta, "cpu")
    P = int(mu.meta["prompt"])
    assert int(mu.pos[mu.anclas[0]]) == P
    assert int(mu.pos[mu.anclas[-1]]) == int(mu.meta["fin"]) - 2


def test_output_folder_is_never_the_current_draft(mundo):
    d = mundo.datos
    for mala in (d / "q4-dflash2", d / "t" / "otro", d / "q4-dflash2-v2-x"):
        with pytest.raises(SystemExit):
            E.revisar_salida(mala, d / "q4-dflash2", d)
    E.revisar_salida(d / "t" / "q4-dflash2-v2-x", d / "q4-dflash2", d)


def test_a_tiny_draft_trains_and_the_merged_model_reloads(mundo, capsys):
    d = mundo.datos
    salida = d / "t" / "q4-dflash2-v2-prueba"
    E.main(["--borrador", str(d / "q4-dflash2"), "--captura", str(d / "t/captura"),
            "--modelo", str(mundo.modelo), "--cabeza", str(mundo.cabeza),
            "--salida", str(salida), "--datos", str(d), "--rango", "4",
            "--alfa", "8", "--lr", "3e-3", "--lote", "8", "--epocas", "6",
            "--fila-cada", "5", "--eval-cada", "1000", "--punto-cada", "20",
            "--min-libre", "0", "--dispositivo", "cpu", "--peso", "agente=2"])
    salida_txt = capsys.readouterr().out
    filas = [x[5:] for x in salida_txt.splitlines() if x.startswith("fila ")]
    assert any(x.startswith("datos") and "codigo 2 + 1 apartadas" in x for x in filas)
    assert any("modelo       ok" in x for x in filas), filas[-3:]
    info = json.loads((salida / "entrenamiento.json").read_text())
    h = info["historia"]
    assert len(h) >= 4 and h[-1]["perdida"] < h[0]["perdida"]
    cfg = json.loads((salida / "config.json").read_text())
    assert cfg["dflash_config"]["tap_hc"] == "attn_in_next"
    assert (salida / "punto.pt").is_file()
    m, _, _ = R.cargar_borrador(str(salida), dtype=torch.float32, device="cpu")
    assert m.layers[0].q_proj.weight.shape == (64, 64)



def test_repeat_oversamples_groups_with_a_fixed_seed():
    import random

    entreno = ["a", "b", "c", "d"]
    grupos = {"a": "agente", "b": "codigo", "c": "pensar_lcb", "d": "prosa"}
    # without --repetir: the order of before (one whole pass, same shuffle)
    viejo = list(entreno)
    random.Random(E.SEMILLA + 3).shuffle(viejo)
    assert E.plan_epoca(entreno, grupos, {}, 3) == [(r, 1.0) for r in viejo]
    rep = E.pesos_de("codigo=2.5,pensar=0,prosa=0.5")
    o = E.plan_epoca(entreno, grupos, rep, 0)
    assert o == E.plan_epoca(entreno, grupos, rep, 0)
    assert sorted(o, key=str) == sorted(
        [("a", 1.0), ("b", 1.0), ("b", 1.0), ("b", 0.5), ("d", 0.5)], key=str)
    metas = {r: {"grupo": grupos[r], "prompt": "10", "fin": str(10 + n)}
             for r, n in zip(entreno, (100, 40, 30, 20), strict=True)}
    sp = E.reparto(metas, entreno, rep)
    assert sp["agente"] == (100, 100.0) and sp["codigo"] == (40, 100.0)
    assert sp["pensar_lcb"] == (30, 0.0) and sp["prosa"] == (20, 10.0)


def test_data_rows_and_training_with_repeat(mundo, capsys):
    d = mundo.datos
    comun = ["--borrador", str(d / "q4-dflash2"), "--captura", str(d / "t/captura"),
             "--modelo", str(mundo.modelo), "--cabeza", str(mundo.cabeza),
             "--datos", str(d), "--dispositivo", "cpu", "--repetir", "codigo=1.5"]
    E.main(comun + ["--solo-datos"])
    filas = [x[5:] for x in capsys.readouterr().out.splitlines()
             if x.startswith("fila ")]
    assert any(x.startswith("reparto      training tokens with loss: agente")
               for x in filas), filas
    assert any(x.startswith("repetir      factors {'codigo': 1.5}") for x in filas)
    assert not any(x.startswith("cargado") for x in filas)
    salida = d / "t" / "q4-dflash2-v2-rep"
    E.main(comun + ["--salida", str(salida), "--rango", "4", "--alfa", "8",
                    "--lote", "8", "--pasos", "6", "--fila-cada", "2",
                    "--eval-cada", "1000", "--punto-cada", "1000",
                    "--min-libre", "0"])
    filas = [x[5:] for x in capsys.readouterr().out.splitlines()
             if x.startswith("fila ")]
    assert any("repetir {'codigo': 1.5}" in x for x in filas)
    assert any("modelo       ok" in x for x in filas), filas[-3:]


def _plan_agente(ruta: pathlib.Path):
    filas = []
    for k, (largo, aparte, grupo) in enumerate(
            [(50, True, "agente"), (10, True, "agente"), (30, False, "agente"),
             (70, True, "agente"), (5, True, "pensar_agente"), (40, True, "agente"),
             (20, True, "agente")]):
        filas.append({"id": f"oc-{k}", "grupo": grupo, "tarea": "t",
                      "prompt": list(range(largo)), "apartado": aparte})
    ruta.write_text("".join(json.dumps(x) + "\n" for x in filas))


class _Panel:
    def __init__(self):
        self.filas, self.prueba = [], ""

    def anotar(self, x):
        self.filas.append(x)

    def etapa(self, *_):
        pass


class _ServidorAgente:
    def __init__(self):
        self.panel, self.pedidos, self.n = _Panel(), [], 0

    def metricas(self):
        self.n += 1
        return {"vllm:spec_decode_num_drafts": [10.0 * self.n],
                "vllm:spec_decode_num_accepted_tokens": [25.0 * self.n],
                "vllm:spec_decode_num_accepted_tokens_per_pos": [8.0 * self.n,
                                                                 6.0 * self.n]}

    def generar(self, nombre, ids, max_tokens, limite, **extra):
        self.pedidos.append((list(ids), max_tokens, extra))
        return {"pp": 1000.0, "tg": 150.0, "generados": max_tokens,
                "cortado": False, "prompt": len(ids), "ids": [1] * max_tokens}


def test_served_agent_row_uses_held_out_plan_prompts(tmp_path):
    import pruebas_q4

    plan = tmp_path / "plan.jsonl"
    _plan_agente(plan)
    elegidos = pruebas_q4.agente_apartados(plan)
    # held-out agent only, shortest / middle / longest, fixed
    assert [x["id"] for x in elegidos] == ["oc-1", "oc-5", "oc-3"]
    assert elegidos == pruebas_q4.agente_apartados(plan)
    s, fila = _ServidorAgente(), {}
    a = types.SimpleNamespace(plan_agente=str(plan))
    pruebas_q4.velocidad_agente(s, a, fila, tmp_path)
    # the recorded chat ids as they are, greedy (no sampling), 600 tokens
    assert [p[0] for p in s.pedidos] == [x["prompt"] for x in elegidos]
    assert all(p[1] == 600 and not p[2] for p in s.pedidos)
    assert fila["tpp_agente"] == 3.5 and fila["acep_agente"] == "0.80,0.60"
    assert sum(x.startswith("agente       ok ") for x in s.panel.filas) == 3
    # without the capture the row is skipped with its reason, not MAL
    s2, fila2 = _ServidorAgente(), {}
    a2 = types.SimpleNamespace(plan_agente=str(tmp_path / "no.jsonl"))
    pruebas_q4.velocidad_agente(s2, a2, fila2, tmp_path)
    assert not s2.pedidos and not fila2
    assert s2.panel.filas == [
        f"agente       salteada: no hay plan de captura en {tmp_path / 'no.jsonl'}"]

# ----------------------------------------------------------------- servido


def test_borrador_option_picks_the_served_draft(tmp_path):
    import llaves_q4
    import pruebas_q4

    datos = tmp_path
    (datos / "t").mkdir()
    for nombre in ("q4-dflash2", "t/q4-dflash2-v2-x"):
        b = datos / nombre
        b.mkdir(parents=True)
        (b / "config.json").write_text(json.dumps({"dflash_config": {}}))
        (b / "model.safetensors").write_text("")
    a = types.SimpleNamespace(borrador=None, tap_hc="attn_in_next", modo="dflash")
    assert pruebas_q4.borrador_pedido(a, datos) == datos / "t/q4-dflash2-attn_in_next"
    a.borrador = str(datos / "t/q4-dflash2-v2-x")
    assert pruebas_q4.borrador_pedido(a, datos) == (
        datos / "t/q4-dflash2-v2-x-attn_in_next")
    a.tap_hc = None
    assert pruebas_q4.borrador_pedido(a, datos) == datos / "t/q4-dflash2-v2-x"
    a.modelo = None
    assert llaves_q4.configuracion(a).endswith("+borr_q4-dflash2-v2-x")
    llaves_q4.validar(a, False, datos)
    a.modo = "base"
    with pytest.raises(SystemExit, match="solo con dflash"):
        llaves_q4.validar(a, False, datos)
    # offered only where it is served; elsewhere argparse refuses it
    import argparse

    for con in (True, False):
        ap = argparse.ArgumentParser(exit_on_error=False)
        llaves_q4.agregar(ap, con_borrador=con)
        if con:
            assert ap.parse_args(["--borrador", "X"]).borrador == "X"
        else:
            with pytest.raises((argparse.ArgumentError, SystemExit)):
                ap.parse_args(["--borrador", "X"])
