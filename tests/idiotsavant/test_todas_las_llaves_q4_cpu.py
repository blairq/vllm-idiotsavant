# SPDX-License-Identifier: Apache-2.0
"""Las llaves de una tanda, todas a la vez, en el modelo chico (CPU).

Que garantiza
-------------
* El modelo chico se arma con las llaves de la tanda prendidas juntas, con las clases
  que arma ``model.py`` (la atencion con la forma por placa del real: 8 cabezas Q y 1
  KV de 256, para que entre la KV int8).
* ``process_weights_after_loading`` recorre los ``al_cargar`` en el orden del
  servidor. Cada uno, o arma, o corta por una razon de forma o de CPU que esta
  escrita en ``CORTES`` para esa llave (el modelo chico no es W4A8...). Nunca por no
  encontrar sus capas: eso paso el 07-12 con SK-61bf y la KV int8. Un corte esperado
  que no ocurre tambien falla, para que la tabla no quede vieja. Cada llave que corta
  aca tiene su ``al_cargar`` con la forma real en su propia prueba (``REAL``).
* Despues, un forward de 1 fila y uno de varias filas con todo eso armado. Lo que el
  forward NO ejercita en CPU, dicho: la atencion QSA (con y sin la KV int8) es la
  densa del arnes (``qsa_densa``), asi que SK-57/58 (``--qsa-prefill-sk``) no corren;
  sk59 (``--ple-conv-sk``) pasa por ``comprobar`` y, sin metadatos de decode, deja la
  conv de torch; SK-61bf no queda armado (corte de arriba). Esos caminos tienen su
  prueba con la forma real y su doble (test_qsa_prefill_q4_cpu, test_sk59,
  test_sig_q4_cpu).

    CUDA_VISIBLE_DEVICES= .venv/bin/python -m pytest -q \\
        --confcutdir=tests/idiotsavant -p no:cacheprovider \\
        tests/idiotsavant/test_todas_las_llaves_q4_cpu.py
"""

import os

os.environ.setdefault("VLLM_TARGET_DEVICE", "cpu")

import argparse  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]
                       / "tools/idiotsavant/qwen4"))

import llaves_q4  # noqa: E402

# Las tandas del TODO.md (07-12): la candidata y lo que se le suma.
# Las tandas del 07-12 se armaron sobre la candidata de ese dia (la de antes de la
# corrida final); la de hoy es la tanda B (test_la_candidata_es_la_tanda_b).
CANDIDATA_07_12 = ("a8", "kv_int8", "hc_int8", "gemm_juntas", "ar_moe_i8", "ple_sk",
                   "lm_head_bf16")
TANDAS = {
    "A": ("router_m", "gdn_sin_ceros", "ple_conv_sk", "ar_att", "suma_slots",
          "qsa_sig", "qsa_prefill_sk"),
}
# B: A + las que cambian numeros, sobre la tabla PLE int4g32m (q4-w4r368-ple4). La
# cabeza int8 excluye la bf16 de la candidata.
TANDAS["B"] = (*TANDAS["A"], "hc_a8", "gdn_sk71", "ple_int4", "lm_head_int8")
# C1: A, la HC a8, la cabeza int8 y las de C que van juntas sobre la tabla PLE FP8
# (q4-w4r368): --ple-proy-int8 (no va con --ple-int4) y --gdn-sk70 (no va con SK-71).
# --gemv salio (07-12, e2606a33f0): en TP1 corta al cargar por in_proj_ba de la capa 0
# sin juntar (N=32 con relleno de Marlin); el modelo chico no tiene esa lineal.
TANDAS["C1"] = (*TANDAS["A"], "hc_a8", "lm_head_int8", "ple_proy_int8", "gdn_sk70")
# C2: B con la rotacion fundida de SK-71 (VLLM_Q4_GDN_SK71_Q8; pide SK-71, que no va
# con la SK-70 de C1).
TANDAS["C2"] = (*TANDAS["B"], "gdn_sk71_q8")
# D: B (la candidata) con los expertos del MoE por SK-94 (VLLM_Q4_MOE_ENTERO, 08-12).
TANDAS["D"] = (*TANDAS["B"], "moe_entero")
SIN = {"B": ("lm_head_bf16",), "C1": ("lm_head_bf16",), "C2": ("lm_head_bf16",),
       "D": ("lm_head_bf16",)}
# La atencion QSA con la forma por placa del modelo real (qsa_kv_int8_q4: G, 1, QD).
FORMA = {"num_attention_heads": 8, "num_key_value_heads": 1, "head_dim": 256,
         "indexer_head_dim": 128, "indexer_n_heads": 2,
         "rope_parameters": {"mrope_interleaved": True, "mrope_section": [11, 11, 10],
                             "partial_rotary_factor": 0.25, "rope_theta": 1e7,
                             "rope_type": "default"}}
# Los al_cargar del servidor (model.py process_weights_after_loading), en su orden:
# (modulo, funcion, variable que lo prende o None si va siempre).
ORDEN = (("a8_q4", "al_cargar", None),
         ("gemm_juntas_q4", "juntar_modelo", "VLLM_Q4_GEMM_JUNTAS"),
         ("gdn_sk70_q4", "al_cargar", "VLLM_Q4_GDN_SIN_CEROS"),
         ("hc_int8_q4", "al_cargar", "VLLM_Q4_HC_INT8"),
         ("gemv_q4", "al_cargar", "VLLM_Q4_GEMV"),
         ("placas_q4", "al_cargar", "VLLM_Q4_AR_ATT"),
         ("sig_q4", "al_cargar", "VLLM_Q4_QSA_SIG"),
         ("suma_slots_q4", "al_cargar", "VLLM_Q4_SUMA_SLOTS"),
         ("moe_q4", "al_cargar_m", "VLLM_Q4_ROUTER_M"),
         ("moe_entero_q4", "al_cargar", "VLLM_Q4_MOE_ENTERO"),
         ("lm_head_int8_q4", "al_cargar", "VLLM_Q4_LM_HEAD_INT8"),
         ("ple_proy_int8_q4", "al_cargar", "VLLM_Q4_PLE_PROY_INT8"))
# Cortes esperados en el modelo chico, por al_cargar: patron del error. El de sig_q4
# nombra las capas QSA que encontro (con la KV int8 son Qwen4QSAKVInt8): el error del
# 07-12 era no encontrar ninguna.
CORTES = {
    "placas_q4": r"VLLM_Q4_AR_ATT=1 pide TP=2 \(TP=1\)",
    "sig_q4": r"2 capas QSA que SK-61bf no puede servir.*model\.layers\.3\.self_attn: "
              r"o_proj no es W4A8",
    # consecuencia de --ar-moe-i8, que con TP=1 deja la suma del runner
    "suma_slots_q4": r"8 capas MoE sin SK-24bfs.*no va por ar_q4",
    "moe_q4": r"No CUDA GPUs are available",
    # el MoE del modelo chico no va por el propio (ARMADO_CORTA): no hay capas A8
    "moe_entero_q4": r"ninguna capa MoE A8",
    # la cabeza del modelo chico es de 128: SK-42bf rota 2048
    "lm_head_int8_q4": r"hidden 128: SK-42bf rota 2048",
    # la PLE del modelo chico es de 128/512: las proyecciones reales son 8192 y 2048
    "ple_proy_int8_q4": r"se esperan \(8192, 2048\) y \(2048, 2048\)",
}
# Donde esta probado con la forma real cada al_cargar que corta aca.
REAL = {
    "placas_q4": "test_ar_att_q4_cpu.py",
    "sig_q4": "test_sig_q4_cpu.py",
    "suma_slots_q4": "test_suma_slots_q4_cpu.py",
    "moe_q4": "test_router_m_q4_cpu.py",
    "moe_entero_q4": "test_moe_entero_q4_cpu.py",
    "lm_head_int8_q4": "test_lm_head_int8_q4_cpu.py",
    "ple_proy_int8_q4": "test_ple_proy_int8_q4_cpu.py",
}
# Lo que el modelo chico no puede tomar al ARMARSE (avisa y sigue por el camino del
# fork; las filas del panel lo dan MAL en la placa): llave -> (que se mira, prueba con
# la forma real).
ARMADO_CORTA = {
    "VLLM_Q4_HC_SK": ("ninguna GatedResidual con hc_sk (forma)", "test_hc_q4.py"),
    "VLLM_Q4_HC_INT8": ("ninguna GatedResidual con hc_int8 (sin hc_sk)",
                        "test_hc_int8_q4_cpu.py"),
    "VLLM_Q4_ROUTER_SK": ("ningun MoE por SK-43bf (2048, 256 expertos, 8 por token)",
                          "test_moe_q4_aplica.py"),
    "VLLM_Q4_AR_MOE_I8": ("ninguna capa con la suma por ar_q4 (TP=1)",
                          "test_ar_q4_cpu.py"),
    "VLLM_Q4_PLE_SK": ("la PLE sin sk51 (cabeza de 8, SK-51 es de 128)",
                       "test_sk51.py"),
}


def variables(tanda: str) -> list[str]:
    ap = argparse.ArgumentParser()
    ap.add_argument("modo")
    llaves_q4.agregar(ap)
    a = ap.parse_args(["base"])
    sin = SIN.get(tanda, ())
    for s in (*(x for x in CANDIDATA_07_12 if x not in sin),
              *TANDAS[tanda]):
        setattr(a, llaves_q4.destino(next(ll for ll in llaves_q4.LLAVES
                                          if ll.sufijo == s)), True)
    return sorted(llaves_q4.esperadas(a))


def test_la_candidata_es_la_tanda_b():
    ap = argparse.ArgumentParser()
    ap.add_argument("modo")
    llaves_q4.agregar(ap)
    a = ap.parse_args(["base", "--candidata"])
    for s in llaves_q4.CANDIDATA["llaves"]:
        setattr(a, llaves_q4.destino(next(ll for ll in llaves_q4.LLAVES
                                          if ll.sufijo == s)), True)
    # B mas las que entraron el 08-12 (DECISIONES 55, 56, 62, 65 y 69) y el 17-12
    # (DECISIONES 83, top-k/top-p por SK-103); el armado del modelo chico sigue con B
    # (esas no se arman aca)
    nuevas = ["VLLM_Q4_AR_LL", "VLLM_Q4_LM_HEAD_SK56B", "VLLM_Q4_META_SIN_ESPERA",
              "VLLM_Q4_QSA_TOPK_ESTABLE", "VLLM_Q4_PLE_VRAM", "VLLM_Q4_SOLTAR_CARGA",
              "VLLM_Q4_EMB_P2P", "VLLM_Q4_PLE_P2P", "VLLM_Q4_BORRADOR_PENAL",
              "VLLM_Q4_BORRADOR_FILTROS", "VLLM_Q4_TOPK_SK"]
    assert sorted(llaves_q4.esperadas(a)) == sorted(variables("B") + nuevas)


def test_la_tanda_es_la_candidata_mas_siete():
    v = variables("A")
    assert {"VLLM_Q4_QSA_SIG", "VLLM_Q4_KV_INT8", "VLLM_Q4_ROUTER_M"} <= set(v)
    assert "VLLM_Q4_HC_A8" not in v and "VLLM_Q4_PLE_INT4" not in v


def _armar(tanda, monkeypatch):
    import importlib

    import test_q4_vllm_vs_hf as hf

    from vllm.model_executor.model_loader.utils import process_weights_after_loading

    for v in variables(tanda):
        monkeypatch.setenv(v, "1")
    forma = dict(FORMA)
    if "VLLM_Q4_PLE_INT4" in variables(tanda):
        from vllm.idiotsavant import ple_i4_q4

        # La PLE del modelo chico (cabeza de 8) no la toma SK-90: es error al armar
        # (test_sk90_no_sirve_al_modelo_chico). Para seguir con el resto de la tanda,
        # la busqueda de referencia en torch (ORACULO, la de test_ple_int4_q4).
        monkeypatch.setattr(ple_i4_q4, "ORACULO", True)
        forma["ple_formato"] = "int4g32m"
    vistos: list[tuple[str, str | None]] = []
    for mod, fn, _ in ORDEN:
        m = importlib.import_module(f"vllm.idiotsavant.{mod}")
        original = getattr(m, fn)

        def envuelta(*a, _o=original, _n=mod, **k):
            try:
                r = _o(*a, **k)
            except Exception as e:  # se anota y sigue: todos los al_cargar corren
                vistos.append((_n, f"{type(e).__name__}: {e}"))
                return None
            vistos.append((_n, None))
            return r

        monkeypatch.setattr(m, fn, envuelta)
    hf.sustituir(monkeypatch)
    from vllm.models.qwen4_exp.nvidia.qsa_kv_int8 import Qwen4QSAKVInt8

    # Doble del forward de la atencion con la KV int8 (sin cache en CPU): la QSA
    # densa del arnes, como en la clase base.
    monkeypatch.setattr(Qwen4QSAKVInt8, "_run_qsa", hf.qsa_densa)
    fork, vc = hf.armar_fork(**forma)
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for p in fork.parameters():
            if p.is_floating_point():
                p.copy_(torch.randn(p.shape, generator=g) * 0.02)
            elif p.dtype == torch.uint8:  # la tabla int4g32m: filas en cero
                p.zero_()
    process_weights_after_loading(fork, vc.model_config, torch.device("cpu"))
    return hf, fork, vc, vistos


@pytest.fixture(scope="module", params=sorted(TANDAS))
def tanda(request):
    mp = pytest.MonkeyPatch()
    try:
        yield (request.param, *_armar(request.param, mp))
    finally:
        mp.undo()


def test_clases_de_la_candidata(tanda):
    _, _, fork, _, _ = tanda
    from vllm.models.qwen4_exp.nvidia.qsa_kv_int8 import Qwen4QSAKVInt8

    assert any(isinstance(m, Qwen4QSAKVInt8) for m in fork.modules())


def test_al_cargar_en_orden_y_sin_cortes_fuera_de_la_tabla(tanda):
    nombre, _, _, _, vistos = tanda
    prendidas = set(variables(nombre))
    esperados = [mod for mod, _, var in ORDEN if var is None or var in prendidas]
    assert [n for n, _ in vistos] == esperados
    for n, error in vistos:
        if n in CORTES:
            assert (pathlib.Path(__file__).parent / REAL[n]).is_file(), REAL[n]
            assert error is not None and __import__("re").search(CORTES[n], error), (
                n, error)
        else:
            assert error is None, (n, error)


def test_lo_que_el_modelo_chico_no_toma_al_armarse(tanda):
    """Cada corte al armarse, dicho por llave (ARMADO_CORTA), con su prueba de forma
    real; si el modelo chico empieza a tomarla, esta prueba avisa."""
    _, _, fork, _, _ = tanda
    from vllm.models.qwen4_exp.nvidia.hyperconnection import GatedResidual

    hcs = [m for m in fork.modules() if isinstance(m, GatedResidual)]
    assert hcs and not any(getattr(m, "hc_sk", False) for m in hcs)
    assert not any(getattr(m, "hc_int8", False) for m in hcs)
    moes = [m for m in fork.modules() if hasattr(m, "q4_moe")]
    assert moes and not any(m.q4_moe for m in moes)
    capas = list(fork.model.layers)
    assert not any(c.q4_ar_moe or c.q4_ar_att for c in capas)
    ples = [m for m in fork.modules() if hasattr(m, "sk51")]
    assert ples and not any(m.sk51 for m in ples)
    for _, (_, prueba) in ARMADO_CORTA.items():
        assert (pathlib.Path(__file__).parent / prueba).is_file(), prueba


@pytest.mark.parametrize("filas", [1, 5])
def test_forward(tanda, filas):
    """Un forward de 1 fila (decode) y uno de varias, con todo lo de la tanda armado:
    sale el estado de cada token, finito."""
    _, hf, fork, vc, _ = tanda
    ids = torch.arange(3, 3 + filas)
    final, residuos = hf.correr_fork(fork, vc, ids)
    assert final.shape[0] == filas and torch.isfinite(final).all()
    assert len(residuos) == len(fork.model.layers)


def test_c1_sk70_no_toma_nada_del_modelo_chico(tanda):
    """En C1, gdn_sk70_q4 carga sin error porque el modelo chico no tiene GDN
    juntadas: no marca nada. La forma real la cubre test_gdn_sk70_q4_cpu.py."""
    nombre, _, fork, _, _ = tanda
    if nombre != "C1":
        pytest.skip("solo C1")
    assert not any(getattr(m, "_q4_sk70_par", None) is not None
                   for m in fork.modules())
    for prueba in ("test_gdn_sk70_q4_cpu.py",):
        assert (pathlib.Path(__file__).parent / prueba).is_file(), prueba


@pytest.mark.parametrize("filas", [1, 8])
def test_candidata_con_el_tap_attn_in_next(tanda, filas):
    """Fila 16 del TODO: la candidata (tanda B) con los taps del borrador DFlash2 en
    ``attn_in_next`` (la toma unida en 37de49cbfa): decode de 1 fila y verificacion de
    8; cada tap pedido sale, en orden, con la forma de una fila de ``hidden`` y finito.
    Lo que vale cada tap contra el oraculo es test_q4_taps.py."""
    nombre, hf, fork, vc, _ = tanda
    if nombre != "B":
        pytest.skip("solo la candidata")
    from vllm.forward_context import set_forward_context

    decoder = fork.get_submodule(hf.DECODER[type(fork)])
    taps = (1, 2, len(fork.model.layers))
    ids = torch.arange(3, 3 + filas)
    fork.set_aux_hidden_state_layers(taps)
    decoder.tap_hc = "attn_in_next"
    try:
        with torch.no_grad(), set_forward_context(None, vc):
            final, aux = fork(
                input_ids=ids,
                positions=torch.arange(filas),
                query_start_loc=torch.tensor([0, filas]),
                ngram_context=torch.full((1, 2), hf.EOS),
            )
    finally:
        fork.set_aux_hidden_state_layers(())
        decoder.tap_hc = "media"
    assert len(aux) == len(taps)
    for t in aux:
        assert t.shape == (filas, final.shape[-1]) and torch.isfinite(t).all()
