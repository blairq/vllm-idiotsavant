#!/usr/bin/env python3
"""Que lee y que arma el fork de un borrador DFlash2, sin cargarlo (plan 5.2).

Toma el ``config.json`` y la cabecera del safetensors de un borrador y los contrasta
con el cargador del fork, modelado leyendo su codigo:

* la clase a la que llega (``architectures`` -> ``EAGLEConfig`` -> registro);
* cada clave que se lee, con su valor y de donde sale;
* las claves necesarias que faltan y las presentes que el fork ignora;
* los tensores que el modelo arma con ese config contra los del archivo;
* las capas del target que el runner pide (``target_layer_ids + 1``) y, si el target
  tiene hiperconexion, cual de sus senales se lee en cada una (``tap_hc``).

Por que mirar antes de cargar: la carga del borrador en el fork no es estricta.
``DFlashQwen3ForCausalLM.load_weights`` no devuelve los nombres que cargo y
``default_loader.py`` solo controla los faltantes cuando los recibe: un tensor que
falta queda sin inicializar y nadie avisa. Uno que sobra corta la carga
(``AutoWeightsLoader``) y una forma distinta tambien.

El fork no lee el JSON: lee un ``Qwen3Config`` de transformers (>= 5.10.4) envuelto en
``EAGLEConfig``, y transformers completa defectos y cambia valores antes. ``normalizar``
modela eso (contrastado con transformers 5.26); ``--transformers`` lo compara con el
transformers instalado.

Fuentes: ``qwen3_dflash.py``, ``qwen3_dflash2.py``, ``config/speculative.py``,
``spec_decode/eagle/eagle3_utils.py``, ``spec_decode/eagle/utils.py``,
``spec_decode/utils.py``, ``spec_decode/dflash*/speculator.py``,
``transformers_utils/configs/eagle.py``, ``models/registry.py`` e
``idiotsavant/{dcoco,opciones}.py``. Lo que solo lee SGLang sale de
``sglang/srt/models/dflash.py``.

Uso:

    python borrador_config.py DIR                 # config.json y model.safetensors
    python borrador_config.py config.json --cabecera cabecera.json
    python borrador_config.py DIR --num-speculative-tokens 7 --capas-target 40

Sale con 1 si hay algo que el fork cargaria mal o calcularia distinto.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys

DESLIZANTE = "sliding_attention"
CONFIG = "config"
DEF_TF = "defecto de transformers"
DER_TF = "derivado por transformers"
DEF_FORK = "defecto del fork"
FALTA = "FALTA"
_SIN = object()

# models/registry.py
REGISTRO = {
    "DFlashDraftModel": ("qwen3_dflash", "DFlashQwen3ForCausalLM"),
    "DFlash2DraftModel": ("qwen3_dflash2", "DFlash2Qwen3ForCausalLM"),
    "MuseGlimmerAssistantModel": ("qwen3_dflash", "DFlashQwen3ForCausalLM"),
    "DFlashMuseGlimmerAssistantModel": ("qwen3_dflash", "DFlashQwen3ForCausalLM"),
}

# Qwen3Config de transformers: lo que vale una clave que el config no trae.
QWEN3 = {
    "vocab_size": 151936,
    "hidden_size": 4096,
    "intermediate_size": 22016,
    "num_hidden_layers": 32,
    "num_attention_heads": 32,
    "num_key_value_heads": 32,
    "head_dim": 128,
    "hidden_act": "silu",
    "max_position_embeddings": 32768,
    "rms_norm_eps": 1e-6,
    "attention_bias": False,
    "use_sliding_window": False,
    "sliding_window": 4096,
    "max_window_layers": 28,
    "layer_types": None,
}
THETA_TF = 10000.0
# Con el defecto de Qwen3Config el modelo sale de otro tamano: tienen que estar.
DIMENSIONES = (
    "hidden_size",
    "vocab_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "intermediate_size",
)

_CAPA = "qwen3_dflash.py DFlashQwen3DecoderLayer"
_MODELO = "qwen3_dflash.py DFlashQwen3Model"
_LM = "qwen3_dflash.py DFlashQwen3ForCausalLM"
_ATENCION = "qwen3_dflash.py _resolve_layer_attention"
_CAUSAL = "qwen3_dflash.py _dflash_layer_causal"
_AUX = "eagle3_utils.py get_eagle3_aux_layers_from_config"
_CAPA2 = "qwen3_dflash2.py DFlash2Qwen3DecoderLayer"
_MODELO2 = "qwen3_dflash2.py DFlash2Qwen3Model"
_LM2 = "qwen3_dflash2.py DFlash2Qwen3ForCausalLM"
_TF = "transformers Qwen3Config"
_DCOCO = "idiotsavant/dcoco.py config_de (PN178)"
_TAP = "idiotsavant/opciones.py tap_hc (PN179)"

# Los candidatos de tap de un target con hiperconexion (opciones.py TAPS_HC).
TAPS_HC = ("media", "stream0", "stream1", "stream2", "stream3")
TAPS_HC += ("entrada", "bloque", "mezclador", "attn_in_next")

# (clave, defecto del fork o _SIN si la lee sin defecto, quien la lee)
ARRIBA = [
    ("model_type", _SIN, "transformers AutoConfig: elige Qwen3Config"),
    ("architectures", _SIN, "eagle.py EAGLEConfig y registry.py"),
    ("hidden_size", _SIN, f"{_CAPA}, {_MODELO}"),
    ("vocab_size", _SIN, f"{_MODELO} (embed_tokens); CandidateSelector"),
    ("draft_vocab_size", "vocab_size", f"{_LM} (lm_head, d2t)"),
    ("num_hidden_layers", _SIN, _MODELO),
    ("num_attention_heads", _SIN, _CAPA),
    ("num_key_value_heads", _SIN, _CAPA),
    ("head_dim", _SIN, _CAPA),
    ("intermediate_size", _SIN, _CAPA),
    ("hidden_act", _SIN, f"{_CAPA} (Qwen2MLP: solo silu)"),
    ("rms_norm_eps", _SIN, f"{_CAPA}, {_MODELO}"),
    ("max_position_embeddings", _SIN, f"{_CAPA} (tabla de RoPE)"),
    ("attention_bias", False, _CAPA),
    ("is_causal", None, _CAUSAL),
    ("layer_types", _SIN, f"{_ATENCION}, {_CAUSAL}"),
    ("sliding_window", _SIN, _ATENCION),
    ("rope_parameters", _SIN, f"{_CAPA} (get_rope)"),
    ("is_neox_style", True, _CAPA),
    ("add_swa_attention_sink_bias", False, _CAPA),
    ("use_aux_hidden_state", True, _MODELO),
    ("target_hidden_size", "hidden_size", "qwen3_dflash.py _get_dflash_fc_input_size"),
    ("mask_token_id", None, f"{_MODELO}; spec_decode/utils.py"),
    ("logit_scale", 1.0, _LM),
    ("eagle_config", {}, _MODELO),
    ("eagle_aux_hidden_state_layer_ids", None, _AUX),
    ("dspark_target_layer_ids", None, _AUX),
    ("target_layer_ids", None, _AUX),
    ("n_predict", None, "speculative.py (num_speculative_tokens por defecto)"),
    ("residual_rotation", None, "idiotsavant/opciones.py rotacion (PN149)"),
    ("genesis_rotacion", None, "idiotsavant/opciones.py rotacion (PN149)"),
    ("quantization_config", None, "models/utils.py get_draft_quant_config"),
    ("tap_hc", None, _TAP),
]
# Las consume transformers antes de que el fork vea el config.
DE_TRANSFORMERS = [
    ("use_sliding_window", f"{_TF}: sin esto sliding_window queda en null"),
    ("max_window_layers", f"{_TF}: solo para generar layer_types si falta"),
    ("rope_scaling", f"{_TF}: si no esta vacio reemplaza a rope_parameters"),
    ("rope_theta", f"{_TF}: rope_parameters.rope_theta si no viene adentro"),
    ("partial_rotary_factor", f"{_TF}: idem partial_rotary_factor"),
]
ABAJO = [
    ("target_layer_ids", None, f"{_AUX}; _get_dflash_fc_input_size"),
    ("mask_token_id", "mask_token_id de arriba", f"{_MODELO}; spec_decode/utils.py"),
    ("conv_kernel_size", _SIN, _CAPA2),
    ("conv_group_size", _SIN, _CAPA2),
    ("selector_rank", _SIN, _MODELO2),
    ("selector_top_k", _SIN, f"{_MODELO2}; dflash2/speculator.py"),
    ("input_embedding_scale", 1.0, _MODELO2),
    ("output_multiplier", 1.0, _LM2),
    ("final_logit_softcapping", None, _LM2),
    ("use_swa", False, _ATENCION),
    ("swa_window_size", "sliding_window", _ATENCION),
    ("causal", None, _CAUSAL),
    ("attention_sink_bias", "add_swa_attention_sink_bias", _CAPA),
    ("use_aux_hidden_state", "use_aux_hidden_state de arriba", _MODELO),
    ("sample_from_anchor", False, "dflash/speculator.py (tiene que ser falso)"),
    ("layer_ids", None, _AUX),
    ("dcoco_emb_dim", None, _DCOCO),
    ("dcoco_state_dim", None, _DCOCO),
    ("dcoco_mlp_dim", None, _DCOCO),
    ("dcoco_candidate_topk", "selector_top_k", _DCOCO),
    ("dcoco_escala_arbol", None, _DCOCO),
    ("dcoco_estado", "pares", "idiotsavant/dcoco.py crear (PN178)"),
    ("tap_hc", "eagle_config.tap_hc", _TAP),
]
SOLO_DFLASH2 = (
    "conv_kernel_size",
    "conv_group_size",
    "selector_rank",
    "selector_top_k",
)

# Claves que el fork ignora y SGLang lee: (valor que no cambia nada, que hace SGLang).
_BLOQUE = "SGLang arma la conv con esto; el fork con 1 + num_speculative_tokens"
SOLO_SGLANG = {
    "use_gemma_norm": (False, "SGLang cambia RMSNorm por GemmaRMSNorm"),
    "attention_sink_bias": (
        False,
        "el fork lee dflash_config.attention_sink_bias o add_swa_attention_sink_bias",
    ),
    "dflash_config.attention_value_scale": (None, "SGLang multiplica V por esto"),
    "dflash_config.projector_type": (None, "SGLang arma otro proyector (domino)"),
}


def leer_cabecera(ruta):
    """Nombre -> (dtype, forma) de un .safetensors o de su cabecera guardada en JSON."""
    with open(ruta, "rb") as f:
        if str(ruta).endswith(".json"):
            cab = json.load(f)
        else:
            (largo,) = struct.unpack("<Q", f.read(8))
            if largo > os.path.getsize(ruta):
                raise ValueError(f"{ruta} no es un safetensors")
            cab = json.loads(f.read(largo))
    cab.pop("__metadata__", None)
    return {k: (v["dtype"], tuple(v["shape"])) for k, v in cab.items()}


def normalizar(crudo):
    """El config como llega al fork despues de Qwen3Config: (valores, origen)."""
    cfg = dict(crudo)
    origen = dict.fromkeys(crudo, CONFIG)
    for k, v in QWEN3.items():
        if k not in cfg:
            cfg[k], origen[k] = v, DEF_TF

    def derivar(k, v):
        if cfg.get(k) != v:
            cfg[k], origen[k] = v, DER_TF

    if not cfg["use_sliding_window"]:
        derivar("sliding_window", None)
    if cfg["num_key_value_heads"] is None:
        derivar("num_key_value_heads", cfg["num_attention_heads"])
    if cfg["layer_types"] is None:
        desde = cfg["max_window_layers"]
        hay = cfg["sliding_window"] is not None
        tipos = [
            DESLIZANTE if hay and i >= desde else "full_attention"
            for i in range(cfg["num_hidden_layers"])
        ]
        derivar("layer_types", tipos)
    rp = dict(cfg.pop("rope_scaling", None) or cfg.get("rope_parameters") or {})
    rp.setdefault("rope_theta", crudo.get("rope_theta", THETA_TF))
    if crudo.get("partial_rotary_factor") is not None:
        rp.setdefault("partial_rotary_factor", crudo["partial_rotary_factor"])
    rp.setdefault("rope_type", rp.get("type", "default"))
    derivar("rope_parameters", rp)
    return cfg, origen


def clase_del_fork(arquitecturas):
    """EAGLEConfig con method dflash y el registro: [(nombre final, modulo, clase)]."""
    salida = []
    for a in arquitecturas or []:
        final = a if a.startswith("DFlash") or a.endswith("DFlash") else "DFlash" + a
        salida.append((final, *REGISTRO.get(final, (None, None))))
    return salida


def atencion_de_capas(cfg):
    """(ventana, causal) por capa: _resolve_layer_attention sobre el config normal."""
    dc = cfg.get("dflash_config") or {}
    tipos = cfg.get("layer_types")
    usa_swa = dc.get("use_swa", False)
    alguna = bool(tipos) and any(t == DESLIZANTE for t in tipos)
    if tipos is not None and len(tipos) < cfg["num_hidden_layers"]:
        raise ValueError(
            f"layer_types tiene {len(tipos)} entradas y hay "
            f"{cfg['num_hidden_layers']} capas"
        )
    capas = []
    for i in range(cfg["num_hidden_layers"]):
        if tipos is None or (usa_swa and not alguna):
            desliza = bool(usa_swa)
        else:
            desliza = tipos[i] == DESLIZANTE
        ventana = None
        if desliza:
            ventana = dc.get("swa_window_size", cfg.get("sliding_window"))
            if ventana is None:
                raise ValueError(
                    f"la capa {i} es de ventana deslizante y no hay tamano: falta "
                    "dflash_config.swa_window_size, o sliding_window con "
                    "use_sliding_window en true"
                )
        if cfg.get("is_causal") is not None:
            causal = bool(cfg["is_causal"])
        elif dc.get("causal") is not None:
            causal = bool(dc["causal"])
        else:
            causal = bool(tipos) and tipos[i] == DESLIZANTE
        capas.append((ventana, causal))
    return capas


def capas_pedidas(cfg):
    """Las capas que el runner le pide al target y de que clave salen.

    El id n es el estado despues de n capas: ``target_layer_ids`` cuenta desde 0 la
    capa cuya salida se toma, y por eso se le suma 1.
    """
    dc = cfg.get("dflash_config")
    dc = dc if isinstance(dc, dict) else {}
    ec = cfg.get("eagle_config")
    ec = ec if isinstance(ec, dict) else {}
    intentos = [
        (
            "eagle_aux_hidden_state_layer_ids",
            cfg.get("eagle_aux_hidden_state_layer_ids"),
        ),
        ("dflash_config.target_layer_ids + 1", _mas_uno(dc.get("target_layer_ids"))),
        ("dspark_target_layer_ids + 1", _mas_uno(cfg.get("dspark_target_layer_ids"))),
        ("target_layer_ids + 1", _mas_uno(cfg.get("target_layer_ids"))),
        ("dflash_config.layer_ids", dc.get("layer_ids")),
        ("eagle_config.layer_ids", ec.get("layer_ids")),
    ]
    for de, ids in intentos:
        if ids and isinstance(ids, (list, tuple)):
            return tuple(ids), de
    return None, "ninguna: el target usa sus capas por defecto"


def _mas_uno(ids):
    return [i + 1 for i in ids] if ids else None


def usa_aux(cfg):
    drafter = dict(cfg.get("eagle_config") or {})
    drafter.update(cfg.get("dflash_config") or {})
    return bool(
        drafter.get("use_aux_hidden_state", cfg.get("use_aux_hidden_state", True))
    )


def id_mascara(cfg):
    """get_parallel_drafting_token_id del fork: (id, clave) o (None, None)."""
    dc = cfg.get("dflash_config") or {}
    if "mask_token_id" in dc:
        return dc["mask_token_id"], "dflash_config.mask_token_id"
    for clave in (
        "mask_token_id",
        "dspark_noise_token_id",
        "pard_token",
        "ptd_token_id",
    ):
        if cfg.get(clave) is not None:
            return cfg[clave], clave
    return None, None


def tap_del_target(cfg):
    """tap_hc del fork: (candidato, clave de la que sale). Sin clave vale el primero."""
    for bloque in (None, "dflash_config", "eagle_config"):
        c = cfg if bloque is None else cfg.get(bloque)
        if isinstance(c, dict) and c.get("tap_hc") is not None:
            return c["tap_hc"], f"{bloque}.tap_hc" if bloque else "tap_hc"
    return TAPS_HC[0], "defecto del fork: ningun tap_hc en el config"


def entrada_fc(cfg):
    pedidas, _ = capas_pedidas(cfg)
    n = len(pedidas) if pedidas else cfg["num_hidden_layers"]
    return n * (cfg.get("target_hidden_size") or cfg["hidden_size"])


def tensores_del_fork(cfg, modulo):
    """(obligatorios, opcionales): nombre en el checkpoint -> forma que arma el fork."""
    dc = cfg.get("dflash_config") or {}
    H, inter = cfg["hidden_size"], cfg["intermediate_size"]
    nh, nkv = cfg["num_attention_heads"], cfg["num_key_value_heads"]
    hd = cfg.get("head_dim") or H // nh
    V = cfg["vocab_size"]
    Vd = cfg.get("draft_vocab_size") or V
    por_capa = {
        "self_attn.q_proj.weight": (nh * hd, H),
        "self_attn.k_proj.weight": (nkv * hd, H),
        "self_attn.v_proj.weight": (nkv * hd, H),
        "self_attn.o_proj.weight": (H, nh * hd),
        "self_attn.q_norm.weight": (hd,),
        "self_attn.k_norm.weight": (hd,),
        "mlp.gate_proj.weight": (inter, H),
        "mlp.up_proj.weight": (inter, H),
        "mlp.down_proj.weight": (H, inter),
        "input_layernorm.weight": (H,),
        "post_attention_layernorm.weight": (H,),
    }
    if cfg.get("attention_bias"):
        por_capa["self_attn.q_proj.bias"] = (nh * hd,)
        por_capa["self_attn.k_proj.bias"] = (nkv * hd,)
        por_capa["self_attn.v_proj.bias"] = (nkv * hd,)
        por_capa["self_attn.o_proj.bias"] = (H,)
    sumidero = cfg.get("add_swa_attention_sink_bias", False)
    if dc.get("attention_sink_bias", sumidero):
        por_capa["self_attn.attention_sink_bias"] = (nh,)
    es2 = modulo == "qwen3_dflash2"
    if es2:
        taps, gs = int(dc["conv_kernel_size"]), int(dc["conv_group_size"])
        for conv in ("attention_conv", "mlp_conv"):
            por_capa[f"{conv}.base_kernel"] = (2, taps, H)
            por_capa[f"{conv}.kernel_projection.weight"] = (2 * taps * (H // gs), H)
    pide = {
        f"layers.{i}.{nombre}": forma
        for i in range(cfg["num_hidden_layers"])
        for nombre, forma in por_capa.items()
    }
    pide["hidden_norm.weight"] = (H,)
    pide["norm.weight"] = (H,)
    if usa_aux(cfg):
        pide["fc.weight"] = (H, entrada_fc(cfg))
    if es2:
        r = int(dc["selector_rank"])
        pide["candidate_selector.hidden_projection.weight"] = (r, H)
        pide["candidate_selector.predecessor_codebook"] = (V, r)
        pide["candidate_selector.successor_codebook"] = (V, r)
    opcionales = {
        "embed_tokens.weight": (V, H),
        "lm_head.weight": (Vd, H),
        "d2t": (Vd,),
    }
    return pide, opcionales


_ALIAS = (
    ("midlayer.", "layers.0."),
    ("encoder.output_norm_enc.", "hidden_norm."),
    ("encoder.fc.", "fc."),
)


def nombre_del_fork(nombre, cfg):
    """Nombre con el que el cargador busca el tensor; None si lo descarta callado."""
    dc = cfg.get("dflash_config") or {}
    if "t2d" in nombre or "mask_embedding" in nombre:
        return None
    if nombre.startswith("dcoco.") and "dcoco_emb_dim" not in dc:
        return None
    for viejo, nuevo in _ALIAS:
        nombre = nombre.replace(viejo, nuevo)
    if nombre.startswith("fc.") and not usa_aux(cfg):
        return None
    return nombre


def comparar(cfg, modulo, cabecera):
    """Tensores del archivo contra los del fork: dict con faltan, sobran, etc."""
    pide, opcionales = tensores_del_fork(cfg, modulo)
    dc = cfg.get("dflash_config") or {}
    hay, descartados, dcoco = {}, [], []
    for nombre, (_, forma) in cabecera.items():
        final = nombre_del_fork(nombre, cfg)
        if final is None:
            descartados.append(nombre)
        elif final.startswith("dcoco.") and "dcoco_emb_dim" in dc:
            dcoco.append(nombre)
        else:
            hay[final] = forma
    conocidos = {**opcionales, **pide}
    return {
        "pide": pide,
        "faltan": sorted(set(pide) - set(hay)),
        "sobran": sorted(set(hay) - set(conocidos)),
        "distintas": sorted(
            f"{k}: archivo {list(hay[k])}, el fork arma {list(conocidos[k])}"
            for k in set(hay) & set(conocidos)
            if tuple(hay[k]) != tuple(conocidos[k])
        ),
        "opcionales": sorted(set(hay) & set(opcionales)),
        "descartados": sorted(descartados),
        "dcoco": sorted(dcoco),
        "prohibidos": sorted(k for k in cabecera if "mask_hidden" in k),
    }


def lecturas(crudo, cfg, origen, modulo):
    """Filas (clave, valor, origen, quien la lee) de todo lo que se lee del config."""
    filas = []
    for clave, defecto, lector in ARRIBA:
        if clave in cfg:
            filas.append((clave, cfg[clave], origen[clave], lector))
        elif defecto is _SIN:
            filas.append((clave, None, FALTA, lector))
        else:
            filas.append((clave, defecto, DEF_FORK, lector))
    for clave, lector in DE_TRANSFORMERS:
        if clave in crudo:
            filas.append((clave, crudo[clave], CONFIG, lector))
    dc = cfg.get("dflash_config")
    for clave, defecto, lector in ABAJO:
        nombre = f"dflash_config.{clave}"
        if isinstance(dc, dict) and clave in dc:
            filas.append((nombre, dc[clave], CONFIG, lector))
        elif defecto is _SIN and modulo != "qwen3_dflash":
            filas.append((nombre, None, FALTA, lector))
        elif defecto is not _SIN:
            filas.append((nombre, defecto, DEF_FORK, lector))
    return filas


def ignoradas(crudo):
    """Claves del config que el fork no lee: [(nombre, valor)]."""
    leidas = {c for c, _, _ in ARRIBA} | {c for c, _ in DE_TRANSFORMERS}
    leidas.add("dflash_config")
    fuera = [(k, v) for k, v in crudo.items() if k not in leidas]
    abajo = {c for c, _, _ in ABAJO}
    dc = crudo.get("dflash_config")
    if isinstance(dc, dict):
        fuera += [(f"dflash_config.{k}", v) for k, v in dc.items() if k not in abajo]
    return fuera


def revisar(crudo, cabecera=None, n_espec=None, capas_target=None, oculto_target=None):
    """Informe completo: (lineas, errores). Los errores tambien estan en las lineas."""
    lineas, errores, notas = [], [], []

    def titulo(t):
        lineas.extend(["", f"== {t} =="])

    def error(t):
        errores.append(t)

    cfg, origen = normalizar(crudo)
    dc = cfg.get("dflash_config")
    dc = dc if isinstance(dc, dict) else {}

    titulo("clase")
    if crudo.get("model_type") != "qwen3":
        error(
            f"model_type={crudo.get('model_type')!r}: este verificador modela "
            "Qwen3Config y no sabe que haria transformers con otro tipo"
        )
    clases = clase_del_fork(crudo.get("architectures"))
    modulo = next((m for _, m, _ in clases if m), None)
    for final, mod, clase in clases:
        destino = f"{mod}.{clase}" if mod else "no esta en el registro del fork"
        lineas.append(f"  architectures -> {final} -> {destino}")
    if modulo is None:
        error("ninguna arquitectura llega a una clase DFlash del fork")
        modulo = "qwen3_dflash2"
    es2 = modulo == "qwen3_dflash2"
    lineas.append(
        "  metodo: se detecta solo si el nombre o la ruta del borrador contiene "
        '"dflash" (speculative.py); si no, hay que pasar "method": "dflash"'
    )

    titulo("claves que se leen")
    filas = lecturas(crudo, cfg, origen, modulo)
    sin_usar = [(c, v) for c, v, de, _ in filas if de == DEF_FORK]
    for clave, valor, de, lector in filas:
        if de == DEF_FORK:
            continue
        lineas.append(f"  {clave} = {json.dumps(valor)}  [{de}]  <- {lector}")
    lineas.append("  no estan y vale el defecto del fork:")
    lineas.extend(f"    {c} = {json.dumps(v)}" for c, v in sin_usar)

    titulo("claves necesarias que faltan")
    antes = len(errores)
    for clave, _, de, lector in filas:
        if de == FALTA:
            error(f"falta {clave}: el fork la lee sin defecto ({lector})")
    if es2 and "dflash_config" not in crudo:
        error("falta dflash_config (qwen3_dflash2.py lo lee como atributo)")
    for clave in DIMENSIONES:
        if origen[clave] == DEF_TF:
            error(f"falta {clave}: entra el defecto de Qwen3Config ({QWEN3[clave]})")
        elif cfg[clave] is None and clave != "num_key_value_heads":
            error(f"{clave} es null: transformers rechaza el config")
    if cfg["head_dim"] is None:
        error("head_dim es null: transformers rechaza el config")
    en_rope = crudo.get("rope_scaling") or crudo.get("rope_parameters") or {}
    if "rope_theta" not in en_rope and "rope_theta" not in crudo:
        error(
            f"falta rope_theta (arriba o en rope_parameters): entra {THETA_TF} de "
            "transformers y el defecto 1e6 del fork no llega a aplicarse"
        )
    mascara, de_mascara = id_mascara(cfg)
    if mascara is None:
        error(
            "falta el id de la mascara (dflash_config.mask_token_id): "
            "get_parallel_drafting_token_id falla"
        )
    elif not 0 <= int(mascara) < cfg["vocab_size"]:
        error(f"{de_mascara}={mascara} fuera del vocabulario ({cfg['vocab_size']})")
    pedidas, de_pedidas = capas_pedidas(cfg)
    if pedidas is None and usa_aux(cfg):
        error(
            "faltan las capas del target (dflash_config.target_layer_ids): fc saldria "
            "de num_hidden_layers entradas y el target daria sus capas por defecto"
        )
    if len(errores) == antes:
        lineas.append("  ninguna")
    lineas.extend(f"  ERROR {e}" for e in errores[antes:])

    titulo("valores que el fork no sirve")
    antes = len(errores)
    try:
        capas = atencion_de_capas(cfg)
    except ValueError as e:
        capas = None
        error(str(e))
    if cfg["hidden_act"] != "silu":
        error(f"hidden_act={cfg['hidden_act']!r}: Qwen2MLP solo acepta silu")
    if dc.get("sample_from_anchor"):
        error("dflash_config.sample_from_anchor: DFlashSpeculator lo rechaza")
    if es2 and dc.get("conv_group_size") and cfg["hidden_size"] % dc["conv_group_size"]:
        error("conv_group_size no divide a hidden_size")
    if "dcoco_emb_dim" in dc and dc.get("dcoco_estado", "pares") != "pares":
        error('dcoco_estado distinto de "pares": solo se sirve con "dcoco": false')
    tap, de_tap = tap_del_target(cfg)
    if tap not in TAPS_HC:
        error(f"{de_tap}={json.dumps(tap)}: opciones.tap_hc solo acepta {TAPS_HC}")
    for nombre, valor in ignoradas(crudo):
        neutro, que = SOLO_SGLANG.get(nombre, (valor, ""))
        if valor != neutro:
            error(f"{nombre}={json.dumps(valor)} y el fork no la lee: {que}")
    neox = crudo.get("rope_is_neox_style")
    if neox is not None and bool(neox) != bool(cfg.get("is_neox_style", True)):
        error(
            f"rope_is_neox_style={json.dumps(neox)} (la que lee SGLang) no coincide "
            "con is_neox_style (la que lee el fork)"
        )
    bloque = dc.get("block_size", crudo.get("block_size"))
    if n_espec is not None and bloque is not None and bloque != 1 + n_espec:
        otro = (
            f"block_size={bloque} y num_speculative_tokens={n_espec}: el fork arma "
            f"la conv con bloque {1 + n_espec}"
        )
        if capas and all(causal for _, causal in capas):
            notas.append(
                f"{otro}; con todas las capas causales las primeras propuestas no "
                "cambian, y las que pasan de block_size - 1 no se entrenaron"
            )
        else:
            error(otro)
    if capas_target is not None and pedidas and max(pedidas) > capas_target:
        error(f"se pide la capa {max(pedidas)} y el target tiene {capas_target}")
    if oculto_target is not None and usa_aux(cfg):
        n = len(pedidas) if pedidas else cfg["num_hidden_layers"]
        if n * oculto_target != entrada_fc(cfg):
            error(
                f"el target entrega {n} x {oculto_target} y fc espera {entrada_fc(cfg)}"
                " (target_hidden_size)"
            )
    if len(errores) == antes:
        lineas.append("  ninguno")
    lineas.extend(f"  ERROR {e}" for e in errores[antes:])

    titulo("claves presentes que el fork ignora")
    for nombre, valor in ignoradas(crudo):
        que = SOLO_SGLANG.get(nombre, (None, ""))[1]
        if nombre.endswith("block_size"):
            que = _BLOQUE
        if nombre == "rope_is_neox_style":
            que = "SGLang lee esta antes que is_neox_style"
        if nombre in ("torch_dtype", "dtype"):
            que = "el borrador corre en el dtype del target (speculative.py)"
        lineas.append(
            f"  {nombre} = {json.dumps(valor)}" + (f"  ({que})" if que else "")
        )

    titulo("atencion por capa")
    for i, (ventana, causal) in enumerate(capas or []):
        modo = "causal" if causal else "no causal"
        donde = f"ventana {ventana}" if ventana else "completa"
        lineas.append(f"  capa {i}: {donde}, {modo}")
    if capas and len({v is None for v, _ in capas}) > 1:
        notas.append("capas con y sin ventana: hace falta VLLM_USE_V2_MODEL_RUNNER=1")

    titulo("capas del target")
    lineas.append(
        f"  el runner pide {list(pedidas) if pedidas else None}  <- {de_pedidas}"
    )
    if usa_aux(cfg):
        lineas.append(f"  fc espera {entrada_fc(cfg)} de entrada")
    lineas.append(
        f"  de un target con hiperconexion (Qwen4) se lee el tap {json.dumps(tap)}"
        f"  <- {de_tap}"
    )
    lineas.append(
        "  el target tiene que implementar la interfaz EAGLE3 "
        "(set_aux_hidden_state_layers); si no, el runner corta con "
        "'Model does not support EAGLE3 interface'"
    )

    titulo("tensores")
    antes = len(errores)
    if cabecera is None:
        pide, _ = (
            tensores_del_fork(cfg, modulo) if not _faltan_formas(cfg, es2) else ({}, 0)
        )
        lineas.append(f"  sin cabecera: el fork arma {len(pide)} tensores obligatorios")
    elif _faltan_formas(cfg, es2):
        lineas.append("  no se comparan: faltan claves para saber las formas")
    else:
        r = comparar(cfg, modulo, cabecera)
        total = sum(_cuenta(f) for _, f in cabecera.values())
        tipos = sorted({d for d, _ in cabecera.values()})
        lineas.append(
            f"  archivo: {len(cabecera)} tensores, {total} parametros, dtype {tipos}"
        )
        lineas.append(f"  el fork arma {len(r['pide'])} obligatorios")
        for k in r["faltan"]:
            error(f"falta el tensor {k} {list(r['pide'][k])}: queda sin inicializar")
        for k in r["sobran"]:
            error(f"sobra el tensor {k}: AutoWeightsLoader corta la carga")
        for k in r["distintas"]:
            error(f"forma distinta en {k}")
        for k in r["prohibidos"]:
            error(f"{k}: load_weights no acepta mask_hidden")
        if r["opcionales"]:
            lineas.append(
                f"  propios del borrador (no se comparten): {r['opcionales']}"
            )
        if r["descartados"]:
            lineas.append(f"  el cargador los descarta sin avisar: {r['descartados']}")
        if r["dcoco"]:
            lineas.append(
                f"  cabeza DCOCO: {len(r['dcoco'])} tensores, formas sin mirar"
            )
        if len(errores) == antes:
            lineas.append("  no falta ni sobra ninguno y las formas coinciden")
    lineas.extend(f"  ERROR {e}" for e in errores[antes:])
    if cfg.get("quantization_config"):
        notas.append("borrador cuantizado: aca solo se modelan tensores densos")

    titulo("notas")
    if n_espec is None and bloque is not None:
        notas.append(
            f"block_size={bloque}: servir con num_speculative_tokens={bloque - 1} "
            "(el fork arma la conv con 1 + num_speculative_tokens)"
        )
    hd = cfg["head_dim"] or 0
    tabla = cfg["max_position_embeddings"] * hd * 2
    notas.append(
        f"tabla de RoPE: max_position_embeddings x head_dim = {tabla / 2**20:.0f} MiB "
        "en bf16 (el doble en fp32 mientras se arma)"
    )
    if cabecera is not None and "embed_tokens.weight" not in cabecera:
        propio = cfg["vocab_size"] * cfg["hidden_size"] * 2
        notas.append(
            "embed_tokens y lm_head: el fork los arma, no los carga y los cambia por "
            "los del target (eagle/utils.py); mientras tanto ocupan "
            f"{propio / 2**20:.0f} MiB cada uno en bf16"
        )
    notas.append(
        "mask_embedding.pt: si esta en la carpeta del borrador reemplaza al embedding "
        "de la mascara (no se ve desde la cabecera)"
    )
    lineas.extend(f"  {n}" for n in notas)
    lineas.extend(["", f"== {len(errores)} errores =="])
    return lineas, errores


def _faltan_formas(cfg, es2):
    dc = cfg.get("dflash_config") or {}
    return es2 and any(k not in dc for k in SOLO_DFLASH2)


def _cuenta(forma):
    n = 1
    for d in forma:
        n *= d
    return n


def contra_transformers(crudo):
    """Diferencias entre normalizar() y el Qwen3Config del transformers instalado."""
    import transformers
    from transformers import AutoConfig

    real = AutoConfig.for_model(**crudo)
    cfg, _ = normalizar(crudo)
    claves = [c for c, _, _ in ARRIBA if c != "model_type"] + ["dflash_config"]
    distintas = [
        f"{k}: modelo {cfg.get(k)!r}, transformers {getattr(real, k, None)!r}"
        for k in claves
        if cfg.get(k) != getattr(real, k, None)
    ]
    return transformers.__version__, distintas


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("origen", help="carpeta del borrador o ruta de su config.json")
    ap.add_argument("--cabecera", help=".safetensors o su cabecera en .json")
    ap.add_argument("--num-speculative-tokens", type=int, dest="n_espec")
    ap.add_argument("--capas-target", type=int, help="capas del target")
    ap.add_argument("--oculto-target", type=int, help="ancho de cada tap del target")
    ap.add_argument(
        "--transformers", action="store_true", help=contra_transformers.__doc__
    )
    a = ap.parse_args(argv)

    ruta_config, ruta_cab = a.origen, a.cabecera
    if os.path.isdir(a.origen):
        ruta_config = os.path.join(a.origen, "config.json")
        pesos = os.path.join(a.origen, "model.safetensors")
        if ruta_cab is None and os.path.exists(pesos):
            ruta_cab = pesos
    with open(ruta_config) as f:
        crudo = json.load(f)
    cabecera = leer_cabecera(ruta_cab) if ruta_cab else None
    lineas, errores = revisar(
        crudo, cabecera, a.n_espec, a.capas_target, a.oculto_target
    )
    print(f"config: {ruta_config}")
    print(f"cabecera: {ruta_cab}")
    print("\n".join(lineas))
    if a.transformers:
        version, distintas = contra_transformers(crudo)
        print(f"\n== contra transformers {version} ==")
        print("\n".join(f"  {d}" for d in distintas) or "  el modelo coincide")
        errores = errores + distintas
    return 1 if errores else 0


if __name__ == "__main__":
    sys.exit(main())
