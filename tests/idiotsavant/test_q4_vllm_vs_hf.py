# SPDX-License-Identifier: Apache-2.0
"""El Qwen4 del fork (``vllm/models/qwen4_exp``) contra el de transformers.

Arma el modelo de texto del fork y ``Qwen4MoeForCausalLM`` con la misma configuracion
chica (4 flujos, capas GDN, capas QSA con indexador, MoE con experto compartido y una
capa con PLE) y los mismos pesos al azar, que el fork carga por ``load_weights`` con los
nombres del checkpoint real. Garantiza:

- los nombres que escribe transformers son los del indice de ``Qwen/Qwen4-35B-A3B``;
- ``load_weights`` consume todos los nombres de texto y no deja parametro sin llenar,
  salvo el relleno del GEMM de la hiperconexion;
- el residuo de 4 flujos despues de cada capa, el estado final y los logits coinciden.

**No prueba los kernels.** En CPU no hay Triton ni ``vllm._C``, y el arnes reemplaza,
solo aca (``sustituir``): los cinco kernels de ``nvidia/ops/hc.py`` (``norma_grupos``,
``hc_*``), el nucleo del GDN (``gdn_nucleo``), la transaccion de QSA (``qsa_densa``:
atencion causal densa, que es lo que da QSA mientras la secuencia entra en
``indexer_budget``; el indexador no corre), los expertos del MoE (``moe_expertos``; el
ruteo es del fork) y ``silu_and_mul``. Ademas: grupos de un solo rank, las opciones del
fork puestas a mano, sin ``torch.compile``, AVX512-BF16 declarado ausente (para que el
fork no elija los GEMM de C++) y el modelo pasado a fp32. El PLE corre con el codigo del
fork por su camino sin metadata (``_short_conv_fallback``). Los logits se comparan con
``lm_head`` como lo dejo la carga: ``compute_logits`` pasa por PN77 (FP8) y en CPU no
corre.

    VLLM_TARGET_DEVICE=cpu python -m pytest -q --noconftest -p no:cacheprovider \
        tests/idiotsavant/test_q4_vllm_vs_hf.py
"""

import os

os.environ.setdefault("VLLM_TARGET_DEVICE", "cpu")

import math  # noqa: E402
import re  # noqa: E402
import types  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

q4_hf = pytest.importorskip("transformers.models.qwen4_moe")

# nvidia.model va antes que nvidia.qsa: se importan en circulo y al reves falla
import vllm.models.qwen4_exp.nvidia.model as q4  # noqa: E402
from vllm.config import (  # noqa: E402
    CompilationMode,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed import parallel_state  # noqa: E402
from vllm.forward_context import get_forward_context, set_forward_context  # noqa: E402
from vllm.idiotsavant import opciones  # noqa: E402
from vllm.model_executor.layers.mamba.ops.cpu import gdn_attention  # noqa: E402
from vllm.model_executor.model_loader.default_loader import (  # noqa: E402
    DefaultModelLoader,
)
from vllm.model_executor.model_loader.utils import (  # noqa: E402
    process_weights_after_loading,
)
from vllm.models.qwen4_exp.config import (  # noqa: E402
    Qwen4ExpConfig,
    Qwen4ExpTextConfig,
)
from vllm.models.qwen4_exp.nvidia import hyperconnection, qsa  # noqa: E402

HC = 4
EOS = 96
TIPOS = ["linear_attention"] * 3 + ["full_attention"]

# Patrones de nombres de texto del indice real (model.safetensors.index.json de
# Qwen/Qwen4-35B-A3B), con el numero de capa en N y el de fragmento en K. Faltan los de
# ``model.visual.`` y ``mtp.``, que este modelo de texto no carga.
PATRONES_REALES = {
    "lm_head.weight",
    "model.language_model.embed_tokens.weight",
    "model.language_model.hyper_connection_mixer.hc_norm.weight",
    "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
    "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
    *(
        f"model.language_model.layers.N.{hc}_hyper_connection.{p}.weight"
        for hc in ("attn", "mlp")
        for p in (
            "block_inject_weight",
            "hc_norm",
            "input_mix_weight_down",
            "input_mix_weight_up",
        )
    ),
    *(
        f"model.language_model.layers.N.linear_attn.{p}"
        for p in (
            "A_log",
            "conv1d.weight",
            "dt_bias",
            "in_proj_a.weight",
            "in_proj_b.weight",
            "in_proj_qkv.weight",
            "in_proj_z.weight",
            "norm.weight",
            "out_proj.weight",
        )
    ),
    *(
        f"model.language_model.layers.N.mlp.{p}"
        for p in (
            "experts.down_proj",
            "experts.gate_up_proj",
            "gate.weight",
            "shared_expert.down_proj.weight",
            "shared_expert.gate_proj.weight",
            "shared_expert.up_proj.weight",
            "shared_expert_gate.weight",
        )
    ),
    *(
        f"model.language_model.layers.N.ple.{p}"
        for p in (
            "conv1d.weight",
            "key_proj.weight",
            "norm_conv.weight",
            "norm_key.weight",
            "norm_query.weight",
            "value_proj.weight",
            "ple_embedding.layer_multipliers",
            "ple_embedding.ngram_embedding.shard_K.weight",
            "ple_embedding.ngram_heads_offsets",
            "ple_embedding.ngram_heads_vocab_sizes",
        )
    ),
    *(
        f"model.language_model.layers.N.self_attn.{p}.weight"
        for p in (
            "indexer.index_qk_proj",
            "indexer.k_layernorm",
            "indexer.q_layernorm",
            "k_norm",
            "k_proj",
            "o_proj",
            "q_norm",
            "q_proj",
            "v_proj",
        )
    ),
}


def config_chica() -> dict:
    """La forma del modelo real, achicada. Las claves son las del config.json real."""
    return dict(
        vocab_size=97,
        hidden_size=32,
        num_hidden_layers=8,
        layer_types=TIPOS * 2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        hidden_act="silu",
        rms_norm_eps=1e-6,
        max_position_embeddings=8192,
        attention_bias=False,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        moe_intermediate_size=24,
        shared_expert_intermediate_size=24,
        num_experts=6,
        num_experts_per_tok=2,
        hc_count=HC,
        hc_lowrank=8,
        ple_layer_ids=[2],
        ple_embed_dim=32,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=8,
        ngram_vocab_size_base=1000,
        make_ngram_vocab_size_divisible_by=16,
        split_ngram_parts=4,
        output_gate_type="sigmoid",
        partial_rotary_factor=0.25,
        rope_parameters={
            "mrope_interleaved": True,
            "mrope_section": [1, 1, 0],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000.0,
            "rope_type": "default",
        },
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=8,
        indexer_budget=2048,
        indexer_compress_ratio=4,
        eos_token_id=EOS,
        tie_word_embeddings=False,
    )


# --- lo que el arnes pone en lugar de los kernels ----------------------------------


def _a32(x: torch.Tensor) -> torch.Tensor:
    """Los kernels calculan en fp32 y redondean al tipo de la salida."""
    return x.float() if x.dtype in (torch.bfloat16, torch.float16) else x


def norma_grupos(x, peso, eps, grupos):
    """``grouped_gemma_rmsnorm``: RMS por flujo y afin ``1 + w``."""
    y = _a32(x).unflatten(-1, (grupos, -1))
    y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps)
    w = _a32(peso)
    w = w.unflatten(-1, (grupos, -1)) if w.numel() == x.shape[-1] else w
    return (y + y * w).flatten(-2).to(x.dtype)


def hc_silu(x, hc):
    y = _a32(x) / hc
    return (y * torch.sigmoid(y)).to(x.dtype)


def hc_gate_mix(x, compuerta, hc):
    y = torch.sigmoid(_a32(compuerta)) * _a32(x)
    return y.unflatten(-1, (hc, -1)).mean(-2).to(x.dtype)


def hc_combine(residuo, bloque, inyeccion, hc):
    peso = 2.0 * torch.sigmoid(_a32(inyeccion) / hc)
    y = _a32(residuo).unflatten(-1, (hc, -1))
    y = y + _a32(bloque)[:, None, :] * peso[:, :, None]
    return y.flatten(-2).to(residuo.dtype)


def hc_combine_norm(residuo, bloque, inyeccion, peso, eps, hc):
    y = hc_combine(residuo, bloque, inyeccion, hc)
    return y, norma_grupos(y, peso, eps, hc)


def silu_and_mul(salida, x, *_):
    d = x.shape[-1] // 2
    salida.copy_(F.silu(x[..., :d]) * x[..., d:])


def moe_preparar(peso, salida, isa):
    salida.copy_(peso)


def moe_expertos(salida, x, w13, w2, b13, b2, pesos, ids, sin_pesar, act, isa):
    """Los expertos elegidos de cada token; el ruteo lo hace el fork antes."""
    assert b13 is None and b2 is None and act == "silu"
    compuerta, arriba = torch.einsum("tkoh,th->tko", w13[ids], x).chunk(2, dim=-1)
    y = torch.einsum("tkho,tko->tkh", w2[ids], F.silu(compuerta) * arriba)
    salida.copy_(y.sum(1) if sin_pesar else (y * pesos[..., None]).sum(1))


def gdn_nucleo(mixed_qkv, b, a, core_attn_out, layer_name):
    """Conv causal y regla delta con compuerta, token por token, de una secuencia."""
    capa = get_forward_context().no_compile_layers[qsa._resolve_layer_name(layer_name)]
    tokens = mixed_qkv.shape[0]
    w = capa.conv1d.weight
    x = F.conv1d(mixed_qkv.t()[None], w, padding=w.shape[-1] - 1, groups=w.shape[0])
    x = F.silu(x[0, :, :tokens]).t()
    q, k, v = x.split([capa.key_dim, capa.key_dim, capa.value_dim], dim=-1)
    q = q.reshape(tokens, capa.num_k_heads, -1)
    k = k.reshape(tokens, capa.num_k_heads, -1)
    v = v.reshape(tokens, capa.num_v_heads, -1)
    q = q * torch.rsqrt(q.pow(2).sum(-1, keepdim=True) + 1e-6) / math.sqrt(q.shape[-1])
    k = k * torch.rsqrt(k.pow(2).sum(-1, keepdim=True) + 1e-6)
    # cada cabeza de clave atiende a num_v_heads / num_k_heads cabezas de valor seguidas
    q = q.repeat_interleave(capa.num_v_heads // capa.num_k_heads, dim=1)
    k = k.repeat_interleave(capa.num_v_heads // capa.num_k_heads, dim=1)
    beta = torch.sigmoid(b)
    decae = torch.exp(-capa.A_log.exp() * F.softplus(a + capa.dt_bias))
    estado = v.new_zeros(capa.num_v_heads, k.shape[-1], v.shape[-1])
    for t in range(tokens):
        estado = estado * decae[t, :, None, None]
        memoria = (estado * k[t, :, :, None]).sum(-2)
        delta = (v[t] - memoria) * beta[t, :, None]
        estado = estado + k[t, :, :, None] * delta[:, None, :]
        core_attn_out[t] = (estado * q[t, :, :, None]).sum(-2)


def qsa_densa(self, hidden_states, positions, query, key, value, output):
    """Atencion causal densa de una secuencia: QSA cuando no hay nada que descartar."""
    tokens, cabezas, _ = query.shape
    assert tokens <= self.config.indexer_budget, "con mas tokens QSA ya no es densa"
    k = key.repeat_interleave(cabezas // key.shape[1], dim=1)
    v = value.repeat_interleave(cabezas // value.shape[1], dim=1)
    pesos = torch.einsum("thd,shd->hts", query, k) * self.scaling
    futuro = torch.ones(tokens, tokens, dtype=torch.bool).triu(1)
    pesos = pesos.masked_fill(futuro, float("-inf")).softmax(-1)
    output.copy_(torch.einsum("hts,shd->thd", pesos, v))


def _grupo():
    """Un grupo de un solo rank, para TP, PP, EP y los demas."""
    return types.SimpleNamespace(
        world_size=1,
        rank_in_group=0,
        local_rank=0,
        rank=0,
        is_first_rank=True,
        is_last_rank=True,
        all_reduce=lambda x: x,
        device_group=types.SimpleNamespace(size=lambda: 1, rank=lambda: 0),
    )


def sustituir(mp: pytest.MonkeyPatch) -> None:
    """Pone los reemplazos de CPU. Es todo lo que el arnes le cambia al fork."""
    for nombre in ("_TP", "_PP", "_DP", "_EP", "_DCP", "_PCP", "_WORLD"):
        mp.setattr(parallel_state, nombre, _grupo())
    mp.setattr(
        opciones,
        "_actual",
        opciones.Opciones(
            tree_drafting=False,
            draft_vocab_size=0,
            draft_residual_scale=0,
            max_num_seqs=4,
            max_model_len=4096,
            max_num_batched_tokens=4096,
            prefix_cache_retention_interval=0,
            kv_metric_agents=(),
        ),
    )
    mp.setattr(torch.ops._C, "silu_and_mul", silu_and_mul, raising=False)
    mp.setattr(torch.ops._C, "prepack_moe_weight", moe_preparar, raising=False)
    mp.setattr(torch.ops._C, "cpu_fused_moe", moe_expertos, raising=False)
    # sin vllm._C no hay conv ni GEMM de C++: que el fork no los elija
    mp.setattr(torch.cpu, "_is_avx512_bf16_supported", lambda: False)
    # el op tiene que estar registrado antes de taparlo en torch.ops
    gdn_attention.register_cpu_gdn_attention_ops()
    mp.setattr(torch.ops.vllm, "cpu_gdn_attention_core", gdn_nucleo)
    mp.setattr(hyperconnection, "grouped_gemma_rmsnorm", norma_grupos)
    mp.setattr(hyperconnection, "hc_silu", hc_silu)
    mp.setattr(hyperconnection, "hc_gate_mix", hc_gate_mix)
    mp.setattr(hyperconnection, "hc_combine", hc_combine)
    mp.setattr(hyperconnection, "hc_combine_norm", hc_combine_norm)
    mp.setattr(qsa, "is_flash_attn_varlen_func_available", lambda: True)
    mp.setattr(qsa.Qwen4ExpQSAAttention, "_run_qsa", qsa_densa)


# --- los dos modelos -----------------------------------------------------------------


def armar_fork(envuelto: bool = False, **cambios):
    """El modelo de texto del fork en fp32. Antes hay que llamar a ``sustituir``.

    Con ``envuelto`` arma ``Qwen4ExpForConditionalGeneration``, la clase que carga el
    checkpoint entero, sin la torre de vision.
    """
    vc = VllmConfig()
    vc.compilation_config.mode = CompilationMode.NONE
    vc.scheduler_config.max_num_batched_tokens = 4096
    vc.scheduler_config.max_num_seqs = 4
    texto = Qwen4ExpTextConfig(**(config_chica() | cambios))
    # QSA exige BF16 al construirse; despues todo el modelo pasa a fp32
    mm = types.SimpleNamespace(language_model_only=True, mm_encoder_only=False)
    vc.model_config = types.SimpleNamespace(
        hf_text_config=texto,
        hf_config=Qwen4ExpConfig(text_config=texto) if envuelto else texto,
        dtype=torch.bfloat16,
        head_dtype=torch.float32,
        multimodal_config=mm if envuelto else None,
        get_multimodal_config=lambda: mm,
        uses_mrope=False,
        quantization=None,
        word_embeddings_untied_by_checkpoint=False,
    )
    clase = q4.Qwen4ExpForConditionalGeneration if envuelto else q4.Qwen4ExpForCausalLM
    with set_current_vllm_config(vc):
        modelo = clase(vllm_config=vc)
    return modelo.float().eval(), vc


def armar_oraculo(semilla: int = 0, **cambios):
    """``Qwen4MoeForCausalLM`` con todos los parametros al azar, ninguno en cero."""
    texto = q4_hf.Qwen4MoeTextConfig(**(config_chica() | cambios))
    oraculo = q4_hf.Qwen4MoeForCausalLM(texto).float().eval()
    g = torch.Generator().manual_seed(semilla)
    with torch.no_grad():
        for nombre, p in oraculo.named_parameters():
            if nombre.endswith("A_log"):
                p.uniform_(-3.0, -0.5, generator=g)
            elif p.dim() >= 2:
                p.normal_(0.0, 1.0 / math.sqrt(p.shape[-1]), generator=g)
            else:
                p.normal_(0.0, 0.5, generator=g)
    return oraculo


# donde queda el decoder en cada una de las dos clases del fork
DECODER = {
    q4.Qwen4ExpForCausalLM: "model",
    q4.Qwen4ExpForConditionalGeneration: "language_model.model",
}


def pesos_como_checkpoint(oraculo):
    """Los tensores del oraculo con los nombres y la particion del checkpoint real."""
    partes = oraculo.config.split_ngram_parts
    for nombre, tensor in oraculo.state_dict().items():
        if nombre.startswith("model."):
            nombre = "model.language_model." + nombre[len("model.") :]
        if nombre.endswith("ngram_embedding.weight"):
            # transformers guarda la tabla con torch.chunk sobre las filas
            for k, parte in enumerate(torch.chunk(tensor, partes, dim=0)):
                yield nombre.replace(".weight", f".shard_{k}.weight"), parte
            continue
        yield nombre, tensor


def patron(nombre: str) -> str:
    return re.sub(r"\.\d+\.", ".N.", re.sub(r"shard_\d+", "shard_K", nombre))


def correr_fork(fork, vc, ids: torch.Tensor):
    """Devuelve el estado final y el residuo de 4 flujos despues de cada capa."""
    salidas = []
    ganchos = [
        capa.register_forward_hook(lambda m, e, s: salidas.append(s))
        for capa in fork.get_submodule(DECODER[type(fork)]).layers
    ]
    try:
        with torch.no_grad(), set_forward_context(None, vc):
            final = fork(
                input_ids=ids,
                positions=torch.arange(ids.numel()),
                query_start_loc=torch.tensor([0, ids.numel()]),
                ngram_context=torch.full((1, 2), EOS),
            )
    finally:
        for gancho in ganchos:
            gancho.remove()
    # la capa devuelve el combine pendiente; el residuo se materializa aca
    return final, [hc_combine(h, bloque, iny, HC) for h, bloque, iny in salidas]


def correr_oraculo(oraculo, ids: torch.Tensor):
    """Lo mismo que ``correr_fork``. ``hidden_states`` de transformers trae las
    entradas de las capas y el estado final, no la salida de la ultima capa."""
    salidas = []
    ganchos = [
        capa.register_forward_hook(lambda m, e, s: salidas.append(s[0]))
        for capa in oraculo.model.layers
    ]
    try:
        with torch.no_grad():
            final = oraculo.model(input_ids=ids[None]).last_hidden_state[0]
    finally:
        for gancho in ganchos:
            gancho.remove()
    return final, salidas


def diferencia(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    """Diferencia maxima absoluta, y relativa al mayor valor de la referencia."""
    d = (a.double() - b.double()).abs().max().item()
    return d, d / b.double().abs().max().item()


@pytest.fixture(scope="module")
def par():
    """El fork y el oraculo con los mismos pesos; el fork los carga del 'checkpoint'."""
    with pytest.MonkeyPatch.context() as mp:
        sustituir(mp)
        oraculo = armar_oraculo()
        fork, vc = armar_fork()
        with torch.no_grad():
            for p in fork.parameters():
                p.fill_(float("nan"))
        nombres = [n for n, _ in pesos_como_checkpoint(oraculo)]
        cargados = fork.load_weights(pesos_como_checkpoint(oraculo))
        # PN77 comprime lm_head a FP8 despues de la carga: se guarda como llego
        cabeza = fork.lm_head.weight.detach().clone()
        process_weights_after_loading(fork, vc.model_config, torch.device("cpu"))
        yield types.SimpleNamespace(
            fork=fork,
            vc=vc,
            oraculo=oraculo,
            nombres=nombres,
            cargados=cargados,
            cabeza=cabeza,
        )


def test_nombres_son_los_del_checkpoint_real(par):
    """El 'checkpoint' de la prueba tiene los patrones de nombres del indice real."""
    assert {patron(n) for n in par.nombres} == PATRONES_REALES


def test_la_carga_llena_todos_los_parametros(par):
    """Ningun parametro del fork queda sin pesos, salvo el relleno del GEMM de HC."""
    sin_llenar = {
        nombre: int(p.isnan().sum())
        for nombre, p in par.fork.named_parameters()
        if p.isnan().any()
    }
    assert set(map(patron, sin_llenar)) <= {
        f"model.layers.N.{hc}_hyper_connection.input_mix_weight_down_block_inject.weight"
        for hc in ("attn", "mlp")
    }
    # de esos solo falta el relleno: las filas que siguen a hc_lowrank + hc_count
    for nombre in sin_llenar:
        peso = par.fork.get_parameter(nombre)
        assert not peso[: 8 + HC].isnan().any() and peso[8 + HC :].isnan().all()
    # el control que hace el cargador de vLLM despues de load_weights
    DefaultModelLoader.track_weights_loading(None, par.fork, set(par.cargados))


def test_tablas_del_ple_iguales(par):
    """El fork calcula los multiplicadores y los primos del PLE igual que el oraculo."""
    f = par.fork.model.layers[1].ple.ple_embedding
    o = par.oraculo.model.layers[1].ple.ple_embedding
    for nombre in (
        "layer_multipliers",
        "ngram_heads_vocab_sizes",
        "ngram_heads_offsets",
    ):
        assert torch.equal(getattr(f, nombre), getattr(o, nombre)), nombre
    assert f.ngram_embedding.weight.shape[0] >= o.ngram_embedding.weight.shape[0]


@pytest.mark.parametrize("tokens", [1, 7, 48])
def test_estados_iguales(par, tokens):
    """Residuo despues de cada capa, estado final y logits, contra el oraculo."""
    ids = torch.randint(
        0, EOS, (tokens,), generator=torch.Generator().manual_seed(tokens)
    )
    final, residuos = correr_fork(par.fork, par.vc, ids)
    final_o, residuos_o = correr_oraculo(par.oraculo, ids)
    assert len(residuos) == len(residuos_o) == 8
    for capa, (r, r_o) in enumerate(zip(residuos, residuos_o)):
        absoluta, relativa = diferencia(r, r_o)
        print(f"T={tokens} capa {capa}: abs {absoluta:.3e} rel {relativa:.3e}")
        assert relativa < 1e-4, f"capa {capa}"
    absoluta, relativa = diferencia(final, final_o)
    print(f"T={tokens} final: abs {absoluta:.3e} rel {relativa:.3e}")
    assert relativa < 1e-4
    # con lm_head como lo cargo el fork; compute_logits pasa por PN77 (FP8)
    assert torch.equal(par.cabeza[:97], par.oraculo.lm_head.weight)
    absoluta, relativa = diferencia(
        final @ par.cabeza[:97].t(), par.oraculo.lm_head(final_o)
    )
    print(f"T={tokens} logits: abs {absoluta:.3e} rel {relativa:.3e}")
    assert relativa < 1e-4


def test_el_envoltorio_carga_el_checkpoint_entero(par):
    """``Qwen4ExpForConditionalGeneration`` sin vision: mismos nombres, mismo estado.

    Es la clase que le toca al checkpoint real. Lo que no es texto (``mtp.`` y, sin la
    torre, ``model.visual.``) lo descarta por nombre.
    """
    envuelto, vc = armar_fork(envuelto=True)
    with torch.no_grad():
        for p in envuelto.parameters():
            p.fill_(float("nan"))
    ajenos = ["mtp.fc_hidden.weight", "mtp.layers.0.mlp.experts.down_proj"]
    ajenos += ["model.visual.pos_embed.weight", "model.visual.blocks.0.norm1.bias"]
    cargados = envuelto.load_weights(
        [*pesos_como_checkpoint(par.oraculo), *((n, torch.zeros(1)) for n in ajenos)]
    )
    assert {"language_model." + n for n in par.cargados} == set(cargados)
    process_weights_after_loading(envuelto, vc.model_config, torch.device("cpu"))
    ids = torch.randint(0, EOS, (24,), generator=torch.Generator().manual_seed(9))
    final, residuos = correr_fork(envuelto, vc, ids)
    final_t, residuos_t = correr_fork(par.fork, par.vc, ids)
    assert torch.equal(final, final_t)
    assert all(torch.equal(r, r_t) for r, r_t in zip(residuos, residuos_t))


def test_con_eos_en_el_medio(par):
    """El EOS corta los n-gramas del PLE igual en los dos."""
    ids = torch.randint(0, EOS, (24,), generator=torch.Generator().manual_seed(5))
    ids[[6, 7, 15]] = EOS
    final, _ = correr_fork(par.fork, par.vc, ids)
    final_o, _ = correr_oraculo(par.oraculo, ids)
    assert diferencia(final, final_o)[1] < 1e-4
