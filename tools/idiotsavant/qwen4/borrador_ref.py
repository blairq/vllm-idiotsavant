"""Borrador DFlash2 de Qwen4-35B-A3B en torch puro: la referencia de la puerta G4.

Es el borrador entero (taps -> fc -> K/V de contexto -> 5 capas con conv agrupada ->
norma -> lm_head del target -> candidatos y tabla del selector), sin vLLM, en CPU o GPU.
Sirve para medir offline que senal de 2048 es el tap (evaluar_taps.py, plan 5.1) y es la
base sobre la que se va a portar el entrenador del borrador.

De donde sale cada cosa
-----------------------
La fuente de las convenciones es ``entrenamiento/dflash2/dflash2_torch.py`` de
genesis-vllm-patches (el DFlash2 en torch del 27B, del mismo autor): de ahi vienen
``rms``, ``rope``, ``conv_bloque``, la clase ``Capa`` con sus nombres de atributos, la
firma de ``DFlash2.forward`` y la de ``cargar_borrador``. ``Selector``, ``procesador``,
``candidatos`` y ``cadena`` siguen a ``entrenamiento/dflash2-dcoco/selector.py`` y
``evaluacion.py``. La cuenta se contrasto linea por linea con el fork
(``qwen3_dflash.py``, ``qwen3_dflash2.py``, ``dflash/speculator.py``,
``dflash2/speculator.py``) y con ``sglang/srt/models/dflash.py``.

Lo que ``entrenar.py`` usa de ``dflash2_torch`` sigue valiendo aca: ``m.layers[i]`` con
las 7 lineales y las dos ``*_conv_proj`` como ``nn.Linear``, ``m.embed``, ``m.lm_head``,
``m.mask_id``, ``m(b_ids, b_pos, feat, fpos, idx)``, ``m.logits(h)`` y
``m, c, _ = cargar_borrador(dir, device=...)``.

Que cambia contra dflash2_torch.py (27B: no causal, 9 queries, oculto 5120)
--------------------------------------------------------------------------
1. Causalidad y ventana por capa, leidas del config como el fork
   (``_resolve_layer_attention`` y ``_dflash_layer_causal``). dflash2_torch arma la
   mascara del bloque con unos (no causal); aca sale de ``mascara``. El ejemplo de
   Qwen4 tiene ``is_causal: true`` y las 5 capas con ventana 2048.
2. Carga estricta: se consumen todos los tensores del safetensors, no puede faltar ni
   sobrar ninguno y se comparan las formas. dflash2_torch descarta ``fc`` y el
   selector; aca se cargan (``proyectar`` y ``proponer``).
3. ``forward`` acepta ``kv=``: los K/V del contexto ya calculados (``kv_contexto``).
   dflash2_torch los recalcula en cada llamada, que es lo que hace falta al entrenar.
4. La atencion agrupa las queries por cabeza KV en vez de repetir K y V con
   ``repeat_interleave``: misma cuenta, 8 veces menos memoria con contexto de 2048.
5. ``input_embedding_scale`` de ``dflash_config``: lo lee el fork
   (qwen3_dflash2.py:255) y no dflash2_torch ni el dflash.py de SGLang. Falta en el
   ejemplo: vale 1.
6. ``ids_lm_head`` e ``ids_embed``: filas del target de un vocabulario recortado con
   sus ids globales (como PN159). Los codigos del selector se indexan siempre por id
   global.
7. Sin autocast, todo corre en el dtype del modelo (fp32 por defecto en CPU); las
   normas y RoPE van en fp32 por dentro, igual que en dflash2_torch.

Donde difieren el fork, SGLang y dflash2_torch
----------------------------------------------
* Tamano de bloque de la conv: el fork usa ``1 + num_speculative_tokens`` del servidor
  (qwen3_dflash2.py:135); SGLang, ``dflash_config.block_size`` (defecto 16) y despues
  el del worker (dflash.py:1213 y 1346). Aca el bloque es una dimension del tensor
  (como en dflash2_torch): no hay parametro que pueda quedar distinto.
  ``conv_aplanada`` es la del fork, para probar que dan lo mismo.
* ``attention_value_scale`` (dflash.py:608 y 651) y ``use_gemma_norm`` (dflash.py:425,
  1073 y 1195) solo los lee SGLang. El ejemplo trae null y false. Con otro valor el
  fork daria otra cuenta sin avisar: ``validar_config`` lo rechaza.
* RoPE: el fork lee ``is_neox_style`` y ``rope_parameters`` (qwen3_dflash.py:215 y
  307); SGLang, ``rope_is_neox_style`` y despues ``is_neox_style`` (dflash.py:443). El
  fork guarda cos y sin en el dtype del modelo, en una tabla de
  ``max_position_embeddings`` filas (qwen3_dflash.py:312; 2**20 en el ejemplo); aca
  se calculan al vuelo en fp32.
* Sesgo de sumidero: el fork lee ``dflash_config.attention_sink_bias`` y, si falta,
  ``add_swa_attention_sink_bias`` de arriba (qwen3_dflash.py:293); SGLang, el de
  ``dflash_config`` y, solo para Nemotron, ``attention_sink_bias`` de arriba
  (dflash.py:474 y 491). El ejemplo trae false en los dos y aca no se implementa.
* Ventana: en el fork una capa causal con ventana W ve las claves a distancia < W,
  o sea W contando la propia (flash_attn.py:862, triton_unified_attention.py:584);
  dflash2_torch hace lo mismo. En SGLang el valor sale de
  ``get_dflash_attention_sliding_window_size`` (dflash_utils.py, que no esta en este
  arbol): no se pudo comprobar si es W o W + 1.
* ``hidden_norm``: SGLang la aplica en ``project_target_hidden`` (dflash.py:1400); el
  fork, dentro de ``_project_context_kv`` con el eps de ``q_norm``
  (qwen3_dflash.py:553 y 576). Misma cuenta con un solo ``rms_norm_eps``.
* ``logits``: dflash2_torch devuelve el producto con el lm_head a secas. El fork
  escala ``compute_logits`` por ``logit_scale`` y los candidatos por
  ``output_multiplier`` y ``final_logit_softcapping`` (primero el top-k, despues la
  escala y el tope, igual que SGLang en ``_transform_unary_logits``). Todo vale 1 o
  null en el ejemplo.
* Solo del fork y fuera de esta referencia: DCOCO (PN178), arbol de candidatos,
  escala del residuo (PN144), rotacion (PN149), Marlin (PN157) y el muestreo con
  temperatura del recorrido. ``validar_config`` rechaza un config que los pida.

Lo que hubo que elegir
----------------------
* El config se lee del JSON crudo, como dflash2_torch. El fork lo lee a traves de
  ``Qwen3Config`` de transformers, que completa defectos y cambia valores. Lo que
  toca a la atencion se hace igual aca (``sliding_window`` nulo sin
  ``use_sliding_window``, ``layer_types`` generado si falta); dflash2_torch usa
  ``sliding_window`` siempre. Las dimensiones, ``head_dim`` y
  ``rope_parameters.rope_theta`` son obligatorios en vez de tomar el defecto de
  transformers, y ``rope_scaling`` (que en transformers reemplaza a
  ``rope_parameters``) tiene que ser igual o no estar. Todo eso lo detalla
  borrador_config.py.
* Empates del top-k: ``torch.topk``. El fork usa el radix top-k de flashinfer en CUDA.
* La tabla del selector se calcula en fp32 (como selector.py); el fork multiplica los
  codigos en el dtype del modelo y suma el unario en fp32.

Uso:

    from borrador_ref import cargar_borrador, cargar_target
    m, c, _ = cargar_borrador(dir_borrador, dtype=torch.float32, device="cpu")
    m.embed, m.lm_head = cargar_target(dir_target, device="cpu", dtype=torch.float32)
    feat = m.proyectar(taps)                     # [n, 5, 2048] -> [n, 2048]
    kv = m.kv_contexto(feat, pos)
    h = m(b_ids, b_pos, None, pos, idx, kv=kv)   # [B, 8, 2048]
    p = m.proponer(h[:, 1:], b_ids[:, 0])        # candidatos, tabla y camino
"""

from __future__ import annotations

import glob
import json
import os
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

DESLIZANTE = "sliding_attention"
TROZO_VOCAB = 16384


def rms(x, w, eps):
    """RMSNorm de Qwen3 (peso multiplicativo), en fp32 por dentro."""
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (xf * w.float()).to(x.dtype)


def rope(x, pos, theta, head_dim):
    """RoPE estilo neox (mitades). x [..., n, hd], pos [...]."""
    half = head_dim // 2
    paso = torch.arange(0, half, device=x.device, dtype=torch.float32) / half
    ang = pos.float().unsqueeze(-1) * (1.0 / (theta**paso))
    cos, sin = ang.cos().unsqueeze(-2), ang.sin().unsqueeze(-2)
    x1, x2 = x[..., :half].float(), x[..., half:].float()
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1).to(x.dtype)


def conv_bloque(h, delta, base, taps, G, gs):
    """Conv agrupada con el bloque como dimension: h [B, T, H], delta [B, T, taps, G].

    La salida en la posicion t del bloque mezcla la entrada en t y en t - tap, con un
    coeficiente por canal (``base``) mas uno por grupo que depende de la entrada
    (``delta``). El corrimiento no cruza bloques por construccion.
    """
    B, T, H = h.shape
    blocks = h.view(B, T, G, gs)
    coef = base.view(1, 1, taps, G, gs) + delta.unsqueeze(-1)
    out = coef[:, :, 0] * blocks
    for tap in range(1, taps):
        shifted = F.pad(blocks[:, :-tap], (0, 0, 0, 0, tap, 0))
        out = out + coef[:, :, tap] * shifted
    return out.view(B, T, H)


def conv_aplanada(h, delta, base, bloque, G, gs, taps):
    """``_grouped_conv`` del fork tal cual: h [N, H] con los bloques uno tras otro.

    La posicion dentro del bloque sale de ``idx % bloque`` y enmascara el corrimiento
    que cruzaria al bloque anterior. Esta para comprobar que ``conv_bloque`` da lo
    mismo; el modelo usa ``conv_bloque``.
    """
    blocks = h.unflatten(-1, (G, gs))
    coef = base.view(1, taps, G, gs) + delta.unsqueeze(-1)
    out = coef[:, 0] * blocks
    pos = torch.arange(h.shape[0], device=h.device) % bloque
    for tap in range(1, taps):
        shifted = F.pad(blocks[:-tap], (0, 0, 0, 0, tap, 0))
        out = out + coef[:, tap] * shifted * (pos >= tap).view(-1, 1, 1)
    return out.flatten(-2)


def mascara(bloque_pos, pos_ctx, valido, ventana, causal):
    """Que claves ve cada query: [B, T, W + T], contexto primero y bloque despues.

    Regla del backend de atencion del fork: distancia menor que la ventana y, si la
    capa es causal, clave en la posicion de la query o antes.
    """
    pos = torch.cat([pos_ctx, bloque_pos], 1)
    hay = torch.cat([valido, torch.ones_like(bloque_pos, dtype=torch.bool)], 1)
    dist = bloque_pos[:, :, None] - pos[:, None, :]
    m = hay[:, None, :].expand_as(dist)
    if ventana is not None:
        m = m & (dist < ventana) & (dist > -ventana)
    if causal:
        m = m & (dist >= 0)
    return m


def atencion_de_capas(c):
    """(ventana, causal) de cada capa, como el fork lo resuelve del config.

    El fork lee un ``Qwen3Config`` de transformers, que antes anula ``sliding_window``
    si no esta ``use_sliding_window`` y genera ``layer_types`` si falta; despues
    aplica ``_resolve_layer_attention`` y ``_dflash_layer_causal``.
    """
    dc = c.get("dflash_config") or {}
    capas_n = c["num_hidden_layers"]
    de_tf = c.get("sliding_window", 4096) if c.get("use_sliding_window") else None
    tipos = c.get("layer_types")
    if tipos is None:
        desde = c.get("max_window_layers", 28)
        tipos = [
            DESLIZANTE if de_tf is not None and i >= desde else "full_attention"
            for i in range(capas_n)
        ]
    usa_swa = dc.get("use_swa", False)
    alguna = any(t == DESLIZANTE for t in tipos)
    capas = []
    for i in range(capas_n):
        desliza = bool(usa_swa) if usa_swa and not alguna else tipos[i] == DESLIZANTE
        ventana = None
        if desliza:
            ventana = dc.get("swa_window_size", de_tf)
            if ventana is None:
                raise ValueError("capa con ventana deslizante y sin tamano de ventana")
        if c.get("is_causal") is not None:
            causal = bool(c["is_causal"])
        elif dc.get("causal") is not None:
            causal = bool(dc["causal"])
        else:
            causal = tipos[i] == DESLIZANTE
        capas.append((ventana, causal))
    return capas


def validar_config(c):
    """Rechaza lo que esta referencia no calcula igual que el fork."""
    dc = c.get("dflash_config") or {}
    rp = c.get("rope_parameters") or {}
    rs = c.get("rope_scaling")
    vocab = c["vocab_size"]
    malas = [
        ("rope_scaling distinto de rope_parameters", bool(rs) and rs != rp),
        ("hidden_act", c.get("hidden_act", "silu") != "silu"),
        ("attention_bias", bool(c.get("attention_bias"))),
        ("use_gemma_norm (solo SGLang)", bool(c.get("use_gemma_norm"))),
        (
            "dflash_config.attention_value_scale (solo SGLang)",
            dc.get("attention_value_scale") is not None,
        ),
        ("dflash_config.attention_sink_bias", bool(dc.get("attention_sink_bias"))),
        ("add_swa_attention_sink_bias", bool(c.get("add_swa_attention_sink_bias"))),
        ("dflash_config.sample_from_anchor", bool(dc.get("sample_from_anchor"))),
        ("use_aux_hidden_state", dc.get("use_aux_hidden_state", True) is not True),
        ("dflash_config.projector_type", dc.get("projector_type") is not None),
        ("dflash_config.dcoco_emb_dim (PN178)", "dcoco_emb_dim" in dc),
        ("rope_type", rp.get("rope_type", "default") != "default"),
        ("partial_rotary_factor", rp.get("partial_rotary_factor", 1.0) != 1.0),
        ("rope_dim", bool(rp.get("rope_dim"))),
        ("mrope_section", "mrope_section" in rp),
        ("use_fope", bool(rp.get("use_fope"))),
        ("is_neox_style", c.get("is_neox_style", True) is not True),
        ("logit_scale", c.get("logit_scale", 1.0) != 1.0),
        ("draft_vocab_size", c.get("draft_vocab_size") not in (None, vocab)),
        ("genesis_rotacion (PN149)", bool(c.get("genesis_rotacion"))),
        ("residual_rotation (PN149)", bool(c.get("residual_rotation"))),
    ]
    fuera = [nombre for nombre, mala in malas if mala]
    if fuera:
        raise NotImplementedError(f"config fuera de la referencia: {fuera}")


class Capa(nn.Module):
    def __init__(self, c, ventana=None, causal=False):
        super().__init__()
        H, inter = c["hidden_size"], c["intermediate_size"]
        self.nh, self.nkv = c["num_attention_heads"], c["num_key_value_heads"]
        self.hd = c["head_dim"]
        self.eps = c["rms_norm_eps"]
        self.ventana, self.causal = ventana, causal
        self.q_proj = nn.Linear(H, self.nh * self.hd, bias=False)
        self.k_proj = nn.Linear(H, self.nkv * self.hd, bias=False)
        self.v_proj = nn.Linear(H, self.nkv * self.hd, bias=False)
        self.o_proj = nn.Linear(self.nh * self.hd, H, bias=False)
        self.q_norm = nn.Parameter(torch.ones(self.hd))
        self.k_norm = nn.Parameter(torch.ones(self.hd))
        self.gate_proj = nn.Linear(H, inter, bias=False)
        self.up_proj = nn.Linear(H, inter, bias=False)
        self.down_proj = nn.Linear(inter, H, bias=False)
        self.input_layernorm = nn.Parameter(torch.ones(H))
        self.post_attention_layernorm = nn.Parameter(torch.ones(H))
        dc = c["dflash_config"]
        self.taps, self.gs = int(dc["conv_kernel_size"]), int(dc["conv_group_size"])
        if H % self.gs:
            raise ValueError(f"conv_group_size={self.gs} no divide a hidden_size={H}")
        self.G = H // self.gs
        for nom in ("attention_conv", "mlp_conv"):
            base = torch.zeros(2, self.taps, H)
            base[:, 0] = 1.0
            setattr(self, nom + "_base", nn.Parameter(base))
            proj = nn.Linear(H, 2 * self.taps * self.G, bias=False)
            setattr(self, nom + "_proj", proj)

    def _conv_prep(self, nom, h):
        B, T, _ = h.shape
        co = getattr(self, nom + "_proj")(h).view(B, T, 2, self.taps, self.G)
        base = getattr(self, nom + "_base")
        entrada = conv_bloque(h, co[:, :, 0], base[0], self.taps, self.G, self.gs)
        return entrada, (co[:, :, 1], base[1])

    def _conv_fin(self, h, estado):
        delta, base = estado
        return conv_bloque(h, delta, base, self.taps, self.G, self.gs)

    def kv_contexto(self, feat_normed, pos, theta):
        """K/V del contexto desde hidden_norm(feat): [N, nkv, hd] cada uno."""
        N = feat_normed.shape[0]
        k = self.k_proj(feat_normed).view(N, self.nkv, self.hd)
        v = self.v_proj(feat_normed).view(N, self.nkv, self.hd)
        k = rope(rms(k, self.k_norm, self.eps), pos, theta, self.hd)
        return k, v

    def _atender(self, q, K_, V_, mask):
        """q [B, T, nh, hd], K_/V_ [B, S, nkv, hd], mask [B, T, S] -> [B, T, nh*hd].

        La cabeza de query h lee la cabeza KV h // rep: las rep queries de cada
        cabeza KV van juntas en el eje de las queries.
        """
        B, T = q.shape[:2]
        rep = self.nh // self.nkv
        qg = q.view(B, T, self.nkv, rep, self.hd).permute(0, 2, 3, 1, 4)
        att = F.scaled_dot_product_attention(
            qg.reshape(B, self.nkv, rep * T, self.hd),
            K_.transpose(1, 2),
            V_.transpose(1, 2),
            attn_mask=mask[:, None].repeat(1, 1, rep, 1),
            scale=self.hd**-0.5,
        )
        att = att.view(B, self.nkv, rep, T, self.hd).permute(0, 3, 1, 2, 4)
        return att.reshape(B, T, self.nh * self.hd)

    def forward(self, h, residual, pos, ctx_k, ctx_v, mask, theta):
        """h [B, T, H]; ctx_k/v [B, W, nkv, hd]; mask [B, T, W+T] (True = la ve)."""
        B, T, _ = h.shape
        if residual is None:
            residual = h
            x = rms(h, self.input_layernorm, self.eps)
        else:
            residual = h + residual
            x = rms(residual, self.input_layernorm, self.eps)
        x, est = self._conv_prep("attention_conv", x)
        q = self.q_proj(x).view(B, T, self.nh, self.hd)
        k = self.k_proj(x).view(B, T, self.nkv, self.hd)
        v = self.v_proj(x).view(B, T, self.nkv, self.hd)
        q = rope(rms(q, self.q_norm, self.eps), pos, theta, self.hd)
        k = rope(rms(k, self.k_norm, self.eps), pos, theta, self.hd)
        K_ = torch.cat([ctx_k.to(k.dtype), k], 1)
        V_ = torch.cat([ctx_v.to(v.dtype), v], 1)
        x = self.o_proj(self._atender(q, K_, V_, mask))
        x = self._conv_fin(x, est)
        residual = x + residual
        x = rms(residual, self.post_attention_layernorm, self.eps)
        x, est = self._conv_prep("mlp_conv", x)
        x = self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
        x = self._conv_fin(x, est)
        return x, residual


class Selector(nn.Module):
    """CandidateSelector congelado.

    tabla[b, l, p, c] = unario[b, l, c] + <pred[p] * W h[l], succ[c]>

    p recorre los candidatos de la posicion anterior (el ancla para l = 0) y c los de
    la posicion l. Los codigos se indexan por id de token del target.
    """

    def __init__(self, pred, succ, w_hidden, top_k):
        super().__init__()
        self.top_k = top_k
        self.register_buffer("pred", pred)
        self.register_buffer("succ", succ)
        self.register_buffer("w_hidden", w_hidden)

    @torch.no_grad()
    def forward(self, cand, unario, hidden, ancla):
        """cand y unario [B, S, K], hidden [B, S, H], ancla [B] -> [B, S, K, K]."""
        h = F.linear(hidden.to(self.w_hidden.dtype), self.w_hidden)
        primero = ancla[:, None, None].expand(-1, 1, self.top_k)
        previos = torch.cat((primero, cand[:, :-1]), 1)
        p = self.pred[previos].float() * h.float()[:, :, None]
        s = self.succ[cand].float()
        return unario.float()[:, :, None] + torch.einsum("blpr,blcr->blpc", p, s)


def procesador(config):
    """(escala, soft_cap): output_multiplier y final_logit_softcapping."""
    dc = config["dflash_config"]
    softcap = float(dc.get("final_logit_softcapping") or 0.0)
    return float(dc.get("output_multiplier", 1.0)), (softcap if softcap > 0 else None)


def candidatos(logits, k, escala, soft_cap):
    """logits [.., V] -> ids [.., k] y valores [.., k] fp32, como get_top_k_tokens:
    primero el top-k, despues la escala y el tope (monotonos: misma seleccion)."""
    v, ids = logits.topk(k, -1)
    v = v.float()
    if escala != 1.0:
        v = v * escala
    if soft_cap is not None:
        v = torch.tanh(v / soft_cap) * soft_cap
    return ids, v


def cadena(tabla, cand):
    """Recorrido goloso de la tabla, como el servidor con temperatura 0.

    Sale del ancla (fila 0 de la posicion 0) y en cada posicion toma el mejor
    candidato dado el que eligio en la anterior. Devuelve tokens [B, S] e indices.
    """
    B, S, _ = cand.shape
    filas = torch.arange(B, device=cand.device)
    i = tabla[:, 0, 0].argmax(-1)
    idx = [i]
    for s in range(1, S):
        i = tabla[filas, s, i].argmax(-1)
        idx.append(i)
    idx = torch.stack(idx, 1)
    return cand.gather(2, idx[..., None]).squeeze(-1), idx


class Propuesta(NamedTuple):
    cand: torch.Tensor
    unario: torch.Tensor
    tabla: torch.Tensor
    camino: torch.Tensor
    indices: torch.Tensor


class DFlash2(nn.Module):
    def __init__(self, c, con_selector=True, con_fc=True):
        super().__init__()
        validar_config(c)
        self.c = c
        H = c["hidden_size"]
        dc = c["dflash_config"]
        self.eps = c["rms_norm_eps"]
        self.theta = float(c["rope_parameters"]["rope_theta"])
        self.mask_id = int(dc["mask_token_id"])
        self.escala_embed = float(dc.get("input_embedding_scale", 1.0))
        self.top_k = int(dc["selector_top_k"])
        self.escala_cand, self.soft_cap = procesador(c)
        self.layers = nn.ModuleList(
            [Capa(c, ventana, causal) for ventana, causal in atencion_de_capas(c)]
        )
        self.hidden_norm = nn.Parameter(torch.ones(H))
        self.norm = nn.Parameter(torch.ones(H))
        self.fc = None
        if con_fc:
            self.fc = nn.Linear(_entrada_fc(c), H, bias=False)
        self.selector = None
        if con_selector:
            V, r = c["vocab_size"], int(dc["selector_rank"])
            self.selector = Selector(
                torch.zeros(V, r), torch.zeros(V, r), torch.zeros(r, H), self.top_k
            )
        # Del target: no son del borrador. ids_* son los ids globales de sus filas
        # cuando el vocabulario esta recortado (None = fila i es el token i).
        self.embed = None
        self.lm_head = None
        self.ids_embed = None
        self.ids_lm_head = None

    def proyectar(self, taps):
        """Taps del target [N, n_taps, H_target] (o ya concatenados) -> fc -> [N, H].

        Es lo que el fork llama combine_hidden_states; hidden_norm va despues.
        """
        x = taps.reshape(taps.shape[0], -1)
        return self.fc(x.to(self.fc.weight.dtype))

    def kv_contexto(self, feat, feat_pos):
        """K y V del contexto de cada capa: lista de (k, v), cada uno [N, nkv, hd]."""
        fn = rms(feat.to(self.norm.dtype), self.hidden_norm, self.eps)
        return [capa.kv_contexto(fn, feat_pos, self.theta) for capa in self.layers]

    def embeber(self, ids):
        if self.ids_embed is not None:
            fila = torch.searchsorted(self.ids_embed, ids)
            fila = fila.clamp(max=self.ids_embed.numel() - 1)
            if not torch.equal(self.ids_embed[fila], ids):
                raise KeyError("hay tokens del bloque fuera del embedding recortado")
            ids = fila
        e = F.embedding(ids, self.embed).to(self.norm.dtype)
        return e * self.escala_embed if self.escala_embed != 1.0 else e

    def forward(self, bloque_ids, bloque_pos, feat, feat_pos, idx_ctx, kv=None):
        """Un pedido, varias anclas.

        bloque_ids/pos [B, T]: [ancla, mask x K] de cada ancla y sus posiciones.
        feat [N, H], feat_pos [N]: salida de fc de todo el tramo y sus posiciones.
        idx_ctx [B, W]: indices en feat del contexto de cada ancla (-1 = nada).
        kv: salida de kv_contexto(feat, feat_pos) si ya esta calculada.

        Devuelve el oculto final del bloque [B, T, H] (antes del lm_head).
        """
        valido = idx_ctx >= 0
        idx = idx_ctx.clamp(min=0)
        if kv is None:
            kv = self.kv_contexto(feat, feat_pos)
        pos_ctx = feat_pos[idx]
        mascaras = {}
        h = self.embeber(bloque_ids)
        residual = None
        for capa, (k, v) in zip(self.layers, kv):
            clave = (capa.ventana, capa.causal)
            if clave not in mascaras:
                mascaras[clave] = mascara(bloque_pos, pos_ctx, valido, *clave)
            h, residual = capa(
                h, residual, bloque_pos, k[idx], v[idx], mascaras[clave], self.theta
            )
        return rms(h + residual, self.norm, self.eps)

    def logits(self, hidden):
        """Oculto [.., H] -> logits fp32 sobre las filas de lm_head."""
        w = self.lm_head
        if w.dtype == hidden.dtype and (w.is_cuda or w.dtype == torch.float32):
            return F.linear(hidden, w).float()
        # Por tramos: pasar el lm_head entero a otro dtype duplica 1 a 2 GB.
        trozos = [
            F.linear(hidden.float(), w[i : i + TROZO_VOCAB].float())
            for i in range(0, w.shape[0], TROZO_VOCAB)
        ]
        return torch.cat(trozos, -1)

    @torch.no_grad()
    def proponer(self, hidden, ancla):
        """Lo que el servidor hace con el oculto de las K mascaras.

        hidden [B, K, H] (el bloque sin el ancla), ancla [B] (id del token ancla).
        Devuelve los top-k candidatos por posicion (ids globales), sus logits
        unarios, la tabla de transiciones [B, K, k, k] y el camino goloso.
        """
        ids, unario = candidatos(
            self.logits(hidden), self.top_k, self.escala_cand, self.soft_cap
        )
        if self.ids_lm_head is not None:
            ids = self.ids_lm_head[ids]
        tabla = self.selector(ids, unario, hidden, ancla)
        camino, indices = cadena(tabla, ids)
        return Propuesta(ids, unario, tabla, camino, indices)


# ------------------------------ carga de pesos ------------------------------

_MAPA = {
    "self_attn.q_proj.weight": "q_proj.weight",
    "self_attn.k_proj.weight": "k_proj.weight",
    "self_attn.v_proj.weight": "v_proj.weight",
    "self_attn.o_proj.weight": "o_proj.weight",
    "self_attn.q_norm.weight": "q_norm",
    "self_attn.k_norm.weight": "k_norm",
    "mlp.gate_proj.weight": "gate_proj.weight",
    "mlp.up_proj.weight": "up_proj.weight",
    "mlp.down_proj.weight": "down_proj.weight",
    "input_layernorm.weight": "input_layernorm",
    "post_attention_layernorm.weight": "post_attention_layernorm",
    "attention_conv.base_kernel": "attention_conv_base",
    "mlp_conv.base_kernel": "mlp_conv_base",
    "attention_conv.kernel_projection.weight": "attention_conv_proj.weight",
    "mlp_conv.kernel_projection.weight": "mlp_conv_proj.weight",
}
_MAPA_GLOBAL = {
    "hidden_norm.weight": "hidden_norm",
    "norm.weight": "norm",
    "fc.weight": "fc.weight",
    "candidate_selector.predecessor_codebook": "selector.pred",
    "candidate_selector.successor_codebook": "selector.succ",
    "candidate_selector.hidden_projection.weight": "selector.w_hidden",
}


def _entrada_fc(c):
    capas = (c.get("dflash_config") or {}).get("target_layer_ids")
    n = len(capas) if capas else c["num_hidden_layers"]
    return n * (c.get("target_hidden_size") or c["hidden_size"])


def nombre_interno(clave):
    """Nombre del tensor del checkpoint en el state_dict de DFlash2, o None."""
    if clave in _MAPA_GLOBAL:
        return _MAPA_GLOBAL[clave]
    partes = clave.split(".", 2)
    if len(partes) == 3 and partes[0] == "layers" and partes[2] in _MAPA:
        return f"layers.{partes[1]}.{_MAPA[partes[2]]}"
    return None


def formas_esperadas(c):
    """Nombre en el checkpoint -> forma, para todos los tensores que pide el config."""
    H, inter = c["hidden_size"], c["intermediate_size"]
    nh, nkv, hd = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
    dc = c["dflash_config"]
    taps, gs = int(dc["conv_kernel_size"]), int(dc["conv_group_size"])
    V, r = c["vocab_size"], int(dc["selector_rank"])
    f = {
        "fc.weight": (H, _entrada_fc(c)),
        "hidden_norm.weight": (H,),
        "norm.weight": (H,),
        "candidate_selector.hidden_projection.weight": (r, H),
        "candidate_selector.predecessor_codebook": (V, r),
        "candidate_selector.successor_codebook": (V, r),
    }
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
        "attention_conv.base_kernel": (2, taps, H),
        "mlp_conv.base_kernel": (2, taps, H),
        "attention_conv.kernel_projection.weight": (2 * taps * (H // gs), H),
        "mlp_conv.kernel_projection.weight": (2 * taps * (H // gs), H),
    }
    for i in range(c["num_hidden_layers"]):
        for nombre, forma in por_capa.items():
            f[f"layers.{i}.{nombre}"] = forma
    return f


def comparar_cabecera(esperadas, formas):
    """Diferencias entre lo que pide el config y lo que trae el archivo."""
    faltan = sorted(set(esperadas) - set(formas))
    sobran = sorted(set(formas) - set(esperadas))
    distintas = sorted(
        f"{k}: archivo {tuple(formas[k])}, config {tuple(esperadas[k])}"
        for k in set(esperadas) & set(formas)
        if tuple(formas[k]) != tuple(esperadas[k])
    )
    return faltan, sobran, distintas


def _dispositivo(device, dtype):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if dtype is None:
        es_cuda = torch.device(device).type == "cuda"
        dtype = torch.bfloat16 if es_cuda else torch.float32
    return device, dtype


def cargar_borrador(dir_bf16, dtype=None, device=None, con_selector=True, con_fc=True):
    """Carga estricta de ``config.json`` y ``model.safetensors`` de un borrador DFlash2.

    Falla si al archivo le falta o le sobra un tensor contra lo que pide el config, o
    si una forma no coincide. ``con_selector`` y ``con_fc`` en False dejan esos
    tensores sin leer (la cabecera se valida igual), para entrenar con menos memoria.
    Sin ``dtype`` ni ``device``: bf16 en cuda si hay, fp32 en cpu.

    Devuelve (modelo, config, informe).
    """
    from safetensors import safe_open

    device, dtype = _dispositivo(device, dtype)
    with open(os.path.join(dir_bf16, "config.json")) as f:
        c = json.load(f)
    esperadas = formas_esperadas(c)
    with torch.device("meta"):
        m = DFlash2(c, con_selector=con_selector, con_fc=con_fc)
    destino = m.state_dict()
    nuevo, leidos = {}, 0
    ruta = os.path.join(dir_bf16, "model.safetensors")
    with safe_open(ruta, "pt", device="cpu") as f:
        claves = list(f.keys())
        formas = {k: tuple(f.get_slice(k).get_shape()) for k in claves}
        faltan, sobran, distintas = comparar_cabecera(esperadas, formas)
        if faltan or sobran or distintas:
            raise ValueError(
                f"{ruta} no es el borrador que describe su config: faltan {faltan}, "
                f"sobran {sobran}, formas distintas {distintas}"
            )
        for clave in esperadas:
            interno = nombre_interno(clave)
            if interno is None:
                raise KeyError(f"tensor sin destino en la referencia: {clave}")
            if interno in destino:
                nuevo[interno] = f.get_tensor(clave).to(dtype)
                leidos += 1
    sin_peso = sorted(set(destino) - set(nuevo))
    if sin_peso:
        raise KeyError(f"parametros de la referencia sin tensor: {sin_peso}")
    m.load_state_dict(nuevo, assign=True, strict=True)
    informe = {
        "tensores_archivo": len(formas),
        "tensores_cargados": leidos,
        "parametros_archivo": sum(_cuenta(s) for s in formas.values()),
        "parametros_cargados": sum(t.numel() for t in nuevo.values()),
    }
    for p in m.parameters():
        p.requires_grad_(False)
    return m.to(device), c, informe


def _cuenta(forma):
    n = 1
    for d in forma:
        n *= d
    return n


def _buscar_tensor(archivos, sufijo, clave):
    """(archivo, clave) del unico tensor de dos ejes cuyo nombre es o termina en eso."""
    from safetensors import safe_open

    hallados = []
    for ruta in archivos:
        with safe_open(ruta, "pt", device="cpu") as f:
            for k in list(f.keys()):
                es = k == sufijo or k.endswith("." + sufijo)
                if clave:
                    es = k == clave
                if es and len(f.get_slice(k).get_shape()) == 2:
                    hallados.append((ruta, k))
    if len(hallados) != 1:
        pedido = clave or f"*{sufijo}"
        raise KeyError(f"se esperaba un solo tensor {pedido!r}: {hallados[:6]}")
    return hallados[0]


def _leer_matriz(ruta, clave, device, dtype):
    """Lee por tramos de filas: no quedan dos copias enteras de 1 GB a la vez."""
    from safetensors import safe_open

    with safe_open(ruta, "pt", device="cpu") as f:
        sl = f.get_slice(clave)
        N, D = sl.get_shape()
        w = torch.empty(N, D, dtype=dtype, device=device)
        for lo in range(0, N, TROZO_VOCAB):
            w[lo : lo + TROZO_VOCAB] = sl[lo : lo + TROZO_VOCAB].to(device, dtype)
    return w


def cargar_target(origen, device=None, dtype=None, clave_embed=None, clave_lm=None):
    """Embedding y lm_head del target: (embed, lm_head), cada uno [vocab, oculto].

    ``origen`` es una carpeta con los safetensors del target, un archivo o una lista.
    Sin claves explicitas se busca el unico tensor ``*embed_tokens.weight`` y el
    unico ``*lm_head.weight``. Si no hay lm_head y el config del target declara
    ``tie_word_embeddings``, se usa el embedding. No simula el lm_head int4 ni la
    rotacion del 27B: la puerta G4 es BF16 contra BF16 y en Qwen4 el residuo no rota.
    """
    device, dtype = _dispositivo(device, dtype)
    atado = False
    if isinstance(origen, (list, tuple)):
        archivos = list(origen)
    elif os.path.isdir(origen):
        archivos = sorted(glob.glob(os.path.join(origen, "*.safetensors")))
        ruta_config = os.path.join(origen, "config.json")
        if os.path.exists(ruta_config):
            with open(ruta_config) as f:
                cfg = json.load(f)
            texto = cfg.get("text_config") or {}
            atado = cfg.get("tie_word_embeddings")
            if atado is None:
                atado = texto.get("tie_word_embeddings")
    else:
        archivos = [origen]
    if not archivos:
        raise FileNotFoundError(f"no hay safetensors en {origen}")
    embed = _leer_matriz(
        *_buscar_tensor(archivos, "embed_tokens.weight", clave_embed), device, dtype
    )
    try:
        donde = _buscar_tensor(archivos, "lm_head.weight", clave_lm)
    except KeyError:
        if not atado or clave_lm:
            raise
        return embed, embed
    return embed, _leer_matriz(*donde, device, dtype)
