# SPDX-License-Identifier: Apache-2.0
"""Modelo del ajuste LoRA para dos RTX 3090 (``entrenar_ajuste_q4.py --modo
repartido``).

Lo que entra y de dónde:

- Las capas son los módulos de transformers (``Qwen4MoeTextDecoderLayer``) armados como
  en ``referencia.Modelo``, con los pesos bf16 de la base (``--base``) salvo:
  - los expertos enrutados (``ExpertosW4``): los W4 del checkpoint servido (``--w4``,
    ``capa_NN.safetensors``), empaquetados en la placa y decuantizados experto por
    experto en cada pasada, congelados; están en la base rotada (``residual_rotation``
    del config: familia ``moe`` para gate_up y ``down_proj`` para down), así que su
    entrada se rota igual (``Rotacion``, la cuenta de ``cuant.rotar``);
  - la tabla de n-gramas de la PLE (``PleInt4``): la ``int4g32m`` de ``--ple4`` por
    mmap, solo las filas consultadas, con el decodificador del servidor
    (``vllm/idiotsavant/ple_int4g32m.int8_de``).
- El enrutador, el compartido, la atención, el GDN, la HC, el embedding y el lm_head son
  los de la base (bf16, congelados); la LoRA va en las 10 lineales de la receta.
- Atención dispersa sin máscara densa L×L (``atencion_rala``): la selección del
  indexador (la del servidor, ``topk_q4``) se convierte en máscara por trozos de
  consultas y cada trozo va por ``sdpa_attention_forward`` con recálculo.
- Recálculo capa por capa con entradas guardadas: una pasada sin gradiente guarda la
  entrada de cada capa (``--entradas cpu``: en la RAM), la pérdida (solo posiciones con
  máscara 1, lm_head por tandas) da el gradiente del estado final, y de la última capa
  a la primera se recalcula esa capa con gradiente y se propaga. Solo vive el grafo de
  una capa a la vez.
- Reparto: las capas ``[0, corte)`` en la primera placa, el resto y la cabeza (mezclador
  final y lm_head) en la segunda.
"""

from __future__ import annotations

import functools
import json
import math
import pathlib
import re
import sys

AQUI = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
# el vllm del árbol desde el que se lanza (como simular_w4a8.py)
sys.path.insert(1, str(AQUI.parents[2]))

import numpy as np  # noqa: E402
import referencia  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from safetensors import safe_open  # noqa: E402
from torch import nn  # noqa: E402
from torch.utils.checkpoint import checkpoint  # noqa: E402
from transformers import AttentionInterface  # noqa: E402
from transformers.activations import ACT2FN  # noqa: E402
from transformers.integrations import sdpa_attention  # noqa: E402
from transformers.masking_utils import (  # noqa: E402
    build_selection_mask,
    create_compression_mask,
)
from transformers.models.qwen4_moe import modeling_qwen4_moe as q4  # noqa: E402

G = 128  # grupo de las escalas W4 (cuant.G)
ATENCION = "rala_q4"
TROZO_ATENCION = 512


# ------------------------------------------------------------------ expertos W4


def signos_de_hex(texto: str, n: int) -> torch.Tensor:
    """Signos +-1 (int8) del ``residual_rotation`` (como ``simular_w4a8``)."""
    b = np.frombuffer(bytes.fromhex(texto), np.uint8)
    bits = np.unpackbits(b, bitorder="little")[:n].astype(np.int8)
    return torch.from_numpy(bits * 2 - 1)


def rotacion_de_familia(f: dict) -> tuple[int, torch.Tensor | None]:
    sg = None if f["signos"] is None else signos_de_hex(f["signos"], f["ancho"])
    return int(f["bloque"]), sg


class Rotacion(nn.Module):
    """``cuant.rotar`` (signos y Hadamard por bloques sobre la última dimensión) con
    la Hadamard guardada; la cuenta en fp32 (fp64 si x lo está) y vuelve al dtype de
    x."""

    def __init__(self, bloque: int, sg: torch.Tensor | None):
        super().__init__()
        import cuant

        self.bloque = bloque
        self.register_buffer("H", cuant.hadamard(bloque, dt=torch.float64),
                             persistent=False)
        self.register_buffer("sg", None if sg is None else sg.to(torch.float64),
                             persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = torch.promote_types(x.dtype, torch.float32)
        y = x.to(dt)
        if self.sg is not None:
            y = y * self.sg.to(dt)
        forma = y.shape
        y = y.reshape(*forma[:-1], -1, self.bloque) @ self.H.to(dt)
        return y.reshape(forma).to(x.dtype)


def decuant_w4(p: torch.Tensor, s: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """``cuant.decuant(cuant.desempaquetar(p), s)`` en la placa: [out, in] en dtype
    (la cuenta en fp32, o fp64 si dtype lo es)."""
    out = p.shape[0]
    sh = torch.arange(0, 32, 4, dtype=torch.int32, device=p.device)
    q = (((p.unsqueeze(-1) >> sh) & 0xF).reshape(out, -1).to(torch.int8) - 8)
    dt = torch.promote_types(dtype, torch.float32)
    w = q.to(dt).unflatten(-1, (-1, G)) * s.to(dt).unsqueeze(-1)
    return w.flatten(-2).to(dtype)


class _LinealW4(torch.autograd.Function):
    """y = x W^T con W decuantizado de (p, s); el peso congelado no se guarda: el
    gradiente de x lo vuelve a decuantizar."""

    @staticmethod
    def forward(ctx, x, p, s):
        ctx.save_for_backward(p, s)
        return F.linear(x, decuant_w4(p, s, x.dtype))

    @staticmethod
    def backward(ctx, g):
        p, s = ctx.saved_tensors
        return g @ decuant_w4(p, s, g.dtype), None, None


class ExpertosW4(nn.Module):
    """Ocupa el lugar de ``Qwen4MoeTextExperts``: la misma cuenta (orden de expertos y
    de filas, ``index_add_``) con los pesos W4 en la base rotada y la entrada rotada."""

    def __init__(self, gu_p, gu_s, d_p, d_s, rot_moe, rot_down, act: str):
        super().__init__()
        for n, t in (("gu_p", gu_p), ("gu_s", gu_s), ("d_p", d_p), ("d_s", d_s)):
            self.register_buffer(n, t, persistent=False)
        self.num_experts = gu_p.shape[0]
        self.rot_moe = Rotacion(*rot_moe)
        self.rot_down = Rotacion(*rot_down)
        self.act_fn = ACT2FN[act]

    @classmethod
    def leer(cls, w4: pathlib.Path, i: int, cfg, rot_moe, rot_down, dev):
        ruta = w4 / f"capa_{i:02d}.safetensors"
        with safe_open(str(ruta), "pt") as f:
            claves = [k for k in f.keys()  # noqa: SIM118
                      if re.search(rf"layers\.{i}\.mlp\.experts\.\d+\.", k)]
            pref = claves[0][: claves[0].index(".mlp.experts.")] + ".mlp.experts."
            E = cfg.num_experts
            gu_p, gu_s, d_p, d_s = [], [], [], []
            for e in range(E):
                b = f"{pref}{e}."
                gu_p.append(torch.cat([f.get_tensor(b + "gate_proj.weight_packed"),
                                       f.get_tensor(b + "up_proj.weight_packed")]))
                gu_s.append(torch.cat([f.get_tensor(b + "gate_proj.weight_scale"),
                                       f.get_tensor(b + "up_proj.weight_scale")]))
                d_p.append(f.get_tensor(b + "down_proj.weight_packed"))
                d_s.append(f.get_tensor(b + "down_proj.weight_scale"))
                for n, forma in (("gate_proj", (cfg.moe_intermediate_size,
                                                cfg.hidden_size)),
                                 ("up_proj", (cfg.moe_intermediate_size,
                                              cfg.hidden_size)),
                                 ("down_proj", (cfg.hidden_size,
                                                cfg.moe_intermediate_size))):
                    if tuple(f.get_tensor(b + n + ".weight_shape").tolist()) != forma:
                        raise ValueError(f"{ruta}: {b}{n} no es {forma}")
        return cls(torch.stack(gu_p).to(dev), torch.stack(gu_s).to(dev),
                   torch.stack(d_p).to(dev), torch.stack(d_s).to(dev),
                   rot_moe, rot_down, cfg.hidden_act).to(dev)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        salida = torch.zeros_like(hidden_states)
        xr = self.rot_moe(hidden_states)
        with torch.no_grad():
            mascara = F.one_hot(top_k_index, num_classes=self.num_experts + 1)
            mascara = mascara.permute(2, 1, 0)
            tocados = torch.greater(mascara.sum(dim=(-1, -2)), 0).nonzero()
        for e in tocados[:, 0].tolist():
            if e == self.num_experts:
                continue
            lugar, fila = torch.where(mascara[e])
            gu = _LinealW4.apply(xr[fila], self.gu_p[e], self.gu_s[e])
            gate, up = gu.chunk(2, -1)
            medio = self.rot_down(self.act_fn(gate) * up)
            y = _LinealW4.apply(medio, self.d_p[e], self.d_s[e])
            y = y * top_k_weights[fila, lugar, None]
            salida.index_add_(0, fila, y.to(salida.dtype))
        return salida


# ------------------------------------------------------------------ PLE int4g32m


class PleInt4(nn.Module):
    """Ocupa el lugar de ``ngram_embedding``: las filas de la tabla ``int4g32m`` de la
    capa, por mmap (solo las consultadas), decodificadas con ``int8_de`` del servidor;
    el valor es ``q8 * S'`` en fp32 (la escala global ya está en S') y pasa al dtype
    del modelo, como ``Qwen4ExpPLEInt4g32mMethod.embedding``."""

    def __init__(self, d4: pathlib.Path, capa: int, filas: int, dim: int,
                 dtype: torch.dtype):
        super().__init__()
        from vllm.idiotsavant import ple_int4g32m as fmt

        self.fmt, self.dim, self.dtype = fmt, dim, dtype
        man = json.loads((d4 / "ple_int4g32m.json").read_text())
        if man.get("formato") != fmt.FORMATO:
            raise ValueError(f"{d4}: formato {man.get('formato')}, no {fmt.FORMATO}")
        trozos = sorted(((int(k), t) for k, t in man["trozos"].items()
                         if f"layers.{capa}." in t["clave"]), key=lambda x: x[0])
        if [k for k, _ in trozos] != list(range(len(trozos))) or not trozos:
            raise ValueError(f"{d4}: trozos de la capa {capa} incompletos")
        self.mm = []
        for _, t in trozos:
            ruta = d4 / t["archivo"]
            cab, base = referencia._cabecera(str(ruta))
            e = cab[t["clave"]]
            forma = tuple(e["shape"])
            if (e["dtype"] != "U8" or forma != (t["filas"], fmt.bytes_fila(dim))
                    or t["dim"] != dim):
                raise ValueError(f"{ruta}: {t['clave']} {e['dtype']} {forma}")
            self.mm.append(np.memmap(ruta, np.uint8, "r", base + e["data_offsets"][0],
                                     forma))
        self.ini = np.cumsum([0] + [m.shape[0] for m in self.mm])
        if int(self.ini[-1]) != filas:
            raise ValueError(f"{d4}: {int(self.ini[-1])} filas, el modelo pide {filas}")
        self.register_buffer("weight", torch.empty(0), persistent=False)

    def crudas(self, ids: torch.Tensor) -> torch.Tensor:
        """u8 [*ids.shape, bytes_fila] de las filas pedidas."""
        plano = ids.reshape(-1).cpu().numpy().astype(np.int64)
        if plano.size and (plano.min() < 0 or plano.max() >= self.ini[-1]):
            raise IndexError(f"fila fuera de la tabla de {int(self.ini[-1])}")
        out = np.empty((plano.size, self.mm[0].shape[1]), np.uint8)
        parte = np.searchsorted(self.ini, plano, side="right") - 1
        for p in np.unique(parte):
            sel = np.nonzero(parte == p)[0]
            out[sel] = self.mm[p][plano[sel] - self.ini[p]]
        return torch.from_numpy(out).reshape(*ids.shape, -1)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        q8, esc = self.fmt.int8_de(self.crudas(ids), self.dim)
        return (q8.float() * esc[..., None]).to(ids.device, self.dtype)


# ------------------------------------------------------------------ atención rala


def atencion_rala(module, query, key, value, attention_mask, dropout=0.0,
                  scaling=None, indices=None, **kwargs):
    """La atención de ``sdpa`` con la máscara de la selección, por trozos de consultas
    (``module._trozo_rala``) y con recálculo de cada trozo: nunca hay una máscara
    ni unos pesos de L×L. Cada fila es la misma cuenta que con la máscara entera."""
    if indices is None:
        raise ValueError("atencion_rala: sin índices del indexador")
    largo = key.shape[-2]
    trozo = getattr(module, "_trozo_rala", TROZO_ATENCION)

    def uno(q, k, v, idx):
        m = build_selection_mask(idx, largo)
        if m.ndim == 3:
            m = m.unsqueeze(1)
        return sdpa_attention.sdpa_attention_forward(
            module, q, k, v, m, dropout=dropout, scaling=scaling, is_causal=False)[0]

    con_grad = torch.is_grad_enabled() and any(
        t.requires_grad for t in (query, key, value))
    salidas = []
    for c0 in range(0, query.shape[2], trozo):
        args = (query[:, :, c0:c0 + trozo], key, value, indices[:, c0:c0 + trozo])
        salidas.append(checkpoint(uno, *args, use_reentrant=False) if con_grad
                       else uno(*args))
    return torch.cat(salidas, 1), None


_MASCARA_ORIGINAL = q4.build_attention_mask_from_topk


def _mascara_desde_topk(config, topk_indices, query_states, kv_length):
    if config._attn_implementation == ATENCION:
        return None  # la arma atencion_rala por trozos
    return _MASCARA_ORIGINAL(config, topk_indices, query_states, kv_length)


def instalar_atencion() -> str:
    AttentionInterface.register(ATENCION, atencion_rala)
    q4.build_attention_mask_from_topk = _mascara_desde_topk
    return descripcion_atencion()


def atencion_instalada() -> bool:
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    return (q4.build_attention_mask_from_topk is _mascara_desde_topk
            and ALL_ATTENTION_FUNCTIONS.get(ATENCION) is atencion_rala)


def descripcion_atencion() -> str:
    return (f"{ATENCION}: máscara de la selección por trozos de consultas con "
            "recálculo, sin máscara L×L")


def _sin_gradiente(forward, *a, **k):
    with torch.no_grad():
        return forward(*a, **k)


# ------------------------------------------------------------------ modelo


def _dtype_nombre(dtype: torch.dtype) -> str:
    return {torch.bfloat16: "bf16", torch.float32: "fp32",
            torch.float64: "fp64"}[dtype]


class ModeloRepartido:
    """Capas en ``placas`` (``corte`` separa la primera de la segunda), LoRA puesta por
    quien lo usa sobre ``raiz`` (los nombres son los del checkpoint)."""

    def __init__(self, base, w4, ple4, placas, dtype=torch.bfloat16, corte=None,
                 entradas="cpu", trozo_atencion=TROZO_ATENCION, avance=None):
        self.base, self.w4, self.ple4 = (pathlib.Path(base), pathlib.Path(w4),
                                         pathlib.Path(ple4))
        self.placas = [torch.device(p) for p in placas]
        self.dtype = dtype
        cfg = json.loads((self.base / "config.json").read_text())
        self.cfg = q4.Qwen4MoeTextConfig.from_dict(cfg.get("text_config", cfg))
        self.cfg._attn_implementation = ATENCION
        rot = json.loads((self.w4 / "config.json").read_text())["residual_rotation"]
        fam = rot["familias"]
        self.rot_moe = rotacion_de_familia(fam["moe"])
        self.rot_down = rotacion_de_familia(fam["down_proj"])
        self.P = referencia.Pesos(self.base)
        n = self.cfg.num_hidden_layers
        self.corte = n if len(self.placas) == 1 else (corte or n // 2 + 1)
        self.dev_capa = [self.placas[0] if i < self.corte else self.placas[-1]
                         for i in range(n)]
        self.dev_final = self.placas[-1]
        self.entradas = entradas
        # inv_freq queda en fp32 (como en transformers) salvo en la verdad en fp64
        doble = torch.float64 if dtype == torch.float64 else None
        self.rotarias = {d: q4.Qwen4MoeTextRotaryEmbedding(self.cfg).to(d, doble)
                         for d in set(self.placas)}
        capas = []
        for i in range(n):
            capas.append(self._capa(i, self.dev_capa[i], trozo_atencion))
            if avance:
                avance(i)
        # raíz con los nombres del checkpoint ("model.language_model.layers.N...")
        self.raiz = nn.Module()
        nodo = self.raiz
        partes = self.P.pref.rstrip(".").split(".")
        for p in partes:
            nuevo = nn.Module()
            setattr(nodo, p, nuevo)
            nodo = nuevo
        nodo.layers = nn.ModuleList(capas)
        self.capas = nodo.layers
        self.final = self._final()
        self._emb = None
        for p in self.final.parameters():
            p.requires_grad_(False)

    # -- armado

    def _capa(self, i: int, dev, trozo: int) -> nn.Module:
        with torch.device("meta"):
            capa = q4.Qwen4MoeTextDecoderLayer(self.cfg, i)
        capa.mlp.experts = ExpertosW4.leer(self.w4, i, self.cfg, self.rot_moe,
                                           self.rot_down, dev)
        if capa.ple is not None:
            emb = capa.ple.ple_embedding
            ng = emb.ngram_embedding
            emb.ngram_embedding = PleInt4(self.ple4, i, ng.num_embeddings,
                                          ng.embedding_dim, self.dtype)
        pref = f"{self.P.pref}layers.{i}."
        sd = {k[len(pref):]: self.P.get(k, dev, self.dtype) for k in self.P.claves(pref)
              if ".mlp.experts." not in k and ".ngram_embedding." not in k}
        falta, sobra = capa.load_state_dict(sd, assign=True, strict=False)
        falta = [k for k in falta if not k.startswith("mlp.experts.")
                 and ".ngram_embedding." not in k]
        if falta or sobra:
            raise ValueError(f"capa {i}: faltan {falta[:5]}, sobran {sobra[:5]}")
        meta = [n for n, t in list(capa.named_parameters()) + list(capa.named_buffers())
                if t.device.type == "meta"]
        if meta:
            raise ValueError(f"capa {i}: quedaron en meta {meta[:5]}")
        if capa.layer_type != "linear_attention":
            att = capa.self_attn
            att._trozo_rala = trozo
            idx = att.indexer
            idx.forward = functools.partial(_sin_gradiente, idx.forward)
        return capa

    def _final(self) -> nn.Module:
        with torch.device("meta"):
            fin = referencia.Final(self.cfg)
        mezcla = f"{self.P.pref}hyper_connection_mixer."
        sd = {"hyper_connection_mixer." + k[len(mezcla):]:
              self.P.get(k, self.dev_final, self.dtype)
              for k in self.P.claves(mezcla)}
        cabeza = "lm_head.weight"
        if cabeza not in self.P.mapa:
            cabeza = self.P.pref + "embed_tokens.weight"
        sd["lm_head.weight"] = self.P.get(cabeza, self.dev_final, self.dtype)
        fin.load_state_dict(sd, assign=True, strict=True)
        return fin

    # -- pasadas

    def embeber(self, ids: torch.Tensor) -> torch.Tensor:
        if self._emb is None:
            k = self.P.pref + "embed_tokens.weight"
            self._emb = referencia.Tabla([(self.P.ruta(k), k)])
        e = self._emb.filas(ids.cpu().numpy())
        if self.dtype == torch.float64:
            e = e.astype(np.float64)
        e = torch.from_numpy(e)
        return e.to(self.placas[0], self.dtype).repeat(1, 1, self.cfg.hc_count)

    def contexto(self, ids: torch.Tensor, dev) -> dict:
        B, L = ids.shape
        pos = torch.arange(L, device=dev).view(1, 1, -1).expand(3, B, -1)
        vacio = torch.empty(B, L, 0, device=dev, dtype=self.dtype)
        return {"position_embeddings": self.rotarias[dev](vacio, pos),
                "attention_mask": create_compression_mask(
                    config=self.cfg, inputs_embeds=vacio, attention_mask=None,
                    cache=None),
                "conv_mask": None, "cache": None, "ple_input_ids": ids.to(dev)}

    def adelante(self, ids: torch.Tensor, guardar: bool):
        """(estado final en la placa de la cabeza, entradas de cada capa si
        ``guardar``, contextos por placa)."""
        ctx = {d: self.contexto(ids, d) for d in set(self.placas)}
        h = self.embeber(ids)
        entradas = []
        for i, capa in enumerate(self.capas):
            d = self.dev_capa[i]
            h = h.to(d)
            if guardar:
                entradas.append(h.to("cpu") if self.entradas == "cpu" else h)
            h = capa(h, **ctx[d])
        return h.to(self.dev_final), entradas, ctx

    def cabeza(self, h: torch.Tensor, v, tanda: int, con_acierto: bool = False):
        import entrenar_ajuste_q4 as ea

        hm = self.final.hyper_connection_mixer(h)[0]
        pos, tgt = v.pos.to(h.device), v.tgt.to(h.device)
        return ea.ce_por_tandas(hm.index_select(0, pos), tgt, self.final.lm_head.weight,
                                tanda, con_acierto)

    def perdida_y_gradiente(self, v, escala: float, tanda: int) -> float:
        """Suma la entropía cruzada de la ventana; deja en la LoRA el gradiente de
        ``escala`` por esa suma. Devuelve la suma."""
        ids = v.ids[None]
        with torch.no_grad():
            h, entradas, ctx = self.adelante(ids, guardar=True)
        hf = h.detach().requires_grad_(True)
        s, _ = self.cabeza(hf, v, tanda)
        (s * escala).backward()
        g = hf.grad
        del hf, h
        for i in reversed(range(len(self.capas))):
            d = self.dev_capa[i]
            x = entradas[i].to(d).detach()
            entradas[i] = None
            if i > 0:
                x.requires_grad_(True)
            y = self.capas[i](x, **ctx[d])
            y.backward(g.to(d))
            g = x.grad if i > 0 else None
            del x, y
        return float(s.detach())

    @torch.no_grad()
    def perdida(self, v, tanda: int, con_acierto: bool = False):
        h, _, _ = self.adelante(v.ids[None], guardar=False)
        return self.cabeza(h, v, tanda, con_acierto)

    def train(self, modo: bool = True) -> None:
        self.raiz.train(modo)
        self.final.train(modo)


# ------------------------------------------------------------------ cuenta de memoria


def _bytes_de(d: pathlib.Path, claves_archivo: dict[str, list[str]]) -> dict[str, int]:
    tam = {"BF16": 2, "F16": 2, "F32": 4, "I32": 4, "I64": 8, "U8": 1, "F64": 8,
           "F8_E4M3": 1}
    out = {}
    for archivo, claves in claves_archivo.items():
        cab, _ = referencia._cabecera(str(d / archivo))
        for k in claves:
            e = cab[k]
            out[k] = math.prod(e["shape"]) * tam[e["dtype"]]
    return out


def cuenta_memoria(base, w4, ple4, n_placas: int, corte: int | None, largo: int,
                   rango: int, tanda: int, entradas: str) -> dict:
    """Pesos por placa (exactos, de las cabeceras) y activaciones (ESTIMADAS, con la
    fórmula de abajo) del modo repartido. GiB."""
    import adaptador_q4 as ad

    base, w4, ple4 = pathlib.Path(base), pathlib.Path(w4), pathlib.Path(ple4)
    P = referencia.Pesos(base)
    cfg = json.loads((base / "config.json").read_text())
    tc = cfg.get("text_config", cfg)
    n = tc["num_hidden_layers"]
    corte = n if n_placas == 1 else (corte or n // 2 + 1)
    por_arch: dict[str, list[str]] = {}
    for k, a in P.mapa.items():
        por_arch.setdefault(a, []).append(k)
    tam = _bytes_de(base, {a: ks for a, ks in por_arch.items()
                           if (base / a).exists()})
    capa_b = [0] * n
    lora = [0] * n
    rex = re.compile(re.escape(P.pref) + r"layers\.(\d+)\.(.+)$")
    for k, b in tam.items():
        m = rex.match(k)
        if not m or ".mlp.experts." in k or ".ngram_embedding." in k:
            continue
        i = int(m.group(1))
        capa_b[i] += b
        nombre = m.group(2)
        if nombre.endswith(".weight") and any(nombre[:-7] == mm or nombre[:-7].endswith(
                "." + mm) for mm in ad.MODULOS):
            cab, _ = referencia._cabecera(str(base / P.mapa[k]))
            out, inn = cab[k]["shape"]
            lora[i] += rango * (out + inn)
    exp_b = []
    for i in range(n):
        cab, _ = referencia._cabecera(str(w4 / f"capa_{i:02d}.safetensors"))
        exp_b.append(sum(math.prod(e["shape"]) * {"I32": 4, "F16": 2, "BF16": 2,
                                                   "I64": 8}[e["dtype"]]
                         for k, e in cab.items() if ".mlp.experts." in k
                         and not k.endswith("weight_shape")))
    mezcla = sum(b for k, b in tam.items()
                 if k.startswith(P.pref + "hyper_connection_mixer."))
    cabeza = tam.get("lm_head.weight", tam.get(P.pref + "embed_tokens.weight", 0))
    man = json.loads((ple4 / "ple_int4g32m.json").read_text())
    tabla = sum(t["filas"] * t["bytes_fila"] for t in man["trozos"].values())
    H, hc = tc["hidden_size"], tc["hc_count"]
    k_exp, inter = tc["num_experts_per_tok"], tc["moe_intermediate_size"]
    b = 2  # bf16
    L = largo
    # ESTIMADO, por capa recalculada con gradiente: entrada, salida y gradiente del
    # estado de 4 flujos (3 L 4H b); internos de las dos HC (4 L 4H b); MoE con k
    # expertos por token: filas rotadas, gate_up, act, intermedia rotada y salida
    # pesada (k L (2H + 2I + 3I) b); GDN o atención: la mayor de (proyecciones de
    # entrada L 6H b + regla delta de torch en fp32 ~ 12 L H 4) y (q con compuerta,
    # k, v L 6H b + puntajes del indexador en fp32 heads L (L/4) 4, transitorios).
    estado = 3 * L * hc * H * b
    hcs = 4 * L * hc * H * b
    moe = k_exp * L * (2 * H + 5 * inter) * b
    gdn = L * 6 * H * b + 12 * L * H * 4
    idx = tc.get("indexer_n_heads", 4) * L * (L // tc.get("indexer_compress_ratio", 4)
                                              ) * 4
    att = L * 6 * H * b + idx
    act = (estado + hcs + moe + max(gdn, att)) * 1.2  # 20 % de fragmentación
    cab_act = tanda * tc["vocab_size"] * (4 + 4 + 2)  # logits fp32, su grad, bf16
    gib = 2**30
    placas = []
    for r in range(n_placas):
        capas = range(0, corte) if r == 0 else range(corte, n)
        if n_placas == 1:
            capas = range(n)
        pesos = sum(capa_b[i] + exp_b[i] for i in capas)
        lora_b = sum(lora[i] for i in capas) * 4 * 4  # A,B fp32; grad; m y v de Adam
        ultima = r == n_placas - 1
        extra = (mezcla + cabeza) if ultima else 0
        guardadas = len(capas) * L * hc * H * b if entradas == "placa" else 0
        pico_act = max(act, cab_act if ultima else 0)
        total = pesos + extra + lora_b + guardadas + pico_act
        placas.append({"capas": f"{capas.start}-{capas.stop - 1}",
                       "pesos_gib": (pesos + extra) / gib, "lora_gib": lora_b / gib,
                       "entradas_gib": guardadas / gib,
                       "activaciones_gib": pico_act / gib, "total_gib": total / gib})
    ram = {"tabla_ple_mmap_gib": tabla / gib,
           "entradas_gib": (n * L * hc * H * b / gib) if entradas == "cpu" else 0.0}
    return {"placas": placas, "ram": ram, "corte": corte, "largo": L,
            "lora_parametros": sum(lora) // 1, "expertos_gib": sum(exp_b) / gib,
            "resto_capas_gib": sum(capa_b) / gib, "cabeza_gib": (mezcla + cabeza) / gib}
