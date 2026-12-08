"""El adaptador LoRA del ajuste del Qwen4: el módulo, qué lineales lleva y su formato.

Formato en disco (el de peft, para poder compararlo o cargarlo con peft/vLLM):

- ``adapter_config.json``: ``peft_type`` LORA, ``r``, ``lora_alpha``, ``lora_dropout``
  0, ``bias`` none, ``target_modules`` (los nombres completos de las lineales) y
  ``base_model_name_or_path``;
- ``adapter_model.safetensors``: por lineal ``base_model.model.<lineal>.lora_A.weight``
  [r, entrada] y ``...lora_B.weight`` [salida, r], en fp32.

``<lineal>`` es el nombre del módulo en el modelo de transformers y, con ``.weight``,
la clave del tensor en el checkpoint (``model.language_model.layers.N.self_attn.q_proj``
en el publicado). La salida de una lineal con adaptador es ``W x + (alfa / r) B A x``,
como peft: A con ``kaiming_uniform_(a=sqrt(5))``, B en cero, la cuenta del adaptador en
fp32 (peft sube a fp32 los adaptadores de un modelo bf16) y sumada en el dtype de W.
"""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
import re

import torch
import torch.nn.functional as F
from torch import nn

# Las 10 lineales de la receta (omp-lora, ``train/train.py`` TARGETS): atención
# completa, atención lineal y el experto compartido, de cada capa del modelo de texto.
MODULOS = (
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    "linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj",
    "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj",
    "mlp.shared_expert.down_proj",
)
_BLANCO = re.compile(
    r"^model\.(?:language_model\.)?layers\.\d+\.(?:"
    + "|".join(re.escape(m) for m in MODULOS) + r")$")
PREFIJO = "base_model.model."
CONFIG = "adapter_config.json"
PESOS = "adapter_model.safetensors"


def es_blanco(nombre: str) -> bool:
    """Si la lineal ``nombre`` (nombre de módulo del modelo de texto) lleva LoRA."""
    return bool(_BLANCO.match(nombre))


def _generador(semilla: int, nombre: str) -> torch.Generator:
    """Un generador por lineal: el inicio no depende del orden ni de la placa."""
    h = hashlib.sha256(f"{semilla}:{nombre}".encode()).digest()
    return torch.Generator().manual_seed(int.from_bytes(h[:8], "little") >> 1)


class LoRA(nn.Module):
    """Una lineal congelada con su adaptador: ``base(x) + escala * B(A(x))``."""

    def __init__(self, base: nn.Linear, rango: int, alfa: float, semilla: int,
                 nombre: str) -> None:
        super().__init__()
        if base.bias is not None:
            raise ValueError(f"{nombre}: lineal con sesgo")
        self.base, self.nombre = base, nombre
        self.escala = alfa / rango
        A = torch.empty(rango, base.in_features, dtype=torch.float32)
        nn.init.kaiming_uniform_(A, a=math.sqrt(5),
                                 generator=_generador(semilla, nombre))
        dev = base.weight.device
        self.lora_A = nn.Parameter(A.to(dev))
        self.lora_B = nn.Parameter(
            torch.zeros(base.out_features, rango, dtype=torch.float32, device=dev))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        z = F.linear(F.linear(x.to(self.lora_A.dtype), self.lora_A), self.lora_B)
        return y + (z * self.escala).to(y.dtype)


def poner(modelo: nn.Module, rango: int, alfa: float, semilla: int) -> dict[str, LoRA]:
    """Congela todo el modelo y cambia cada lineal blanco por su ``LoRA``."""
    for p in modelo.parameters():
        p.requires_grad_(False)
    blancos = [(n, m) for n, m in modelo.named_modules()
               if es_blanco(n) and isinstance(m, nn.Linear)]
    if not blancos:
        raise SystemExit("el modelo no tiene ninguna de las lineales de la receta")
    out = {}
    for nombre, lineal in blancos:
        padre, _, hijo = nombre.rpartition(".")
        lo = LoRA(lineal, rango, alfa, semilla, nombre)
        setattr(modelo.get_submodule(padre), hijo, lo)
        out[nombre] = lo
    return out


def parametros(loras: dict[str, LoRA]) -> list[nn.Parameter]:
    return [p for n in sorted(loras) for p in (loras[n].lora_A, loras[n].lora_B)]


def tensores(loras: dict[str, LoRA]) -> dict[str, torch.Tensor]:
    out = {}
    for n in sorted(loras):
        out[f"{PREFIJO}{n}.lora_A.weight"] = loras[n].lora_A.detach().cpu().contiguous()
        out[f"{PREFIJO}{n}.lora_B.weight"] = loras[n].lora_B.detach().cpu().contiguous()
    return out


def config(loras: dict[str, LoRA], rango: int, alfa: float, base: str) -> dict:
    return {"peft_type": "LORA", "task_type": "CAUSAL_LM", "r": rango,
            "lora_alpha": alfa, "lora_dropout": 0.0, "bias": "none",
            "target_modules": sorted(loras), "base_model_name_or_path": base,
            "fan_in_fan_out": False, "inference_mode": True}


def guardar(d: pathlib.Path, loras: dict[str, LoRA], rango: int, alfa: float,
            base: str) -> None:
    from safetensors.torch import save_file

    d.mkdir(parents=True, exist_ok=True)
    save_file(tensores(loras), str(d / PESOS), metadata={"format": "pt"})
    (d / CONFIG).write_text(json.dumps(config(loras, rango, alfa, base), indent=1,
                                       sort_keys=True) + "\n")


def leer(d: pathlib.Path) -> tuple[dict, dict[str, tuple[torch.Tensor, torch.Tensor]]]:
    """(config, {lineal: (A, B)}) de un adaptador en formato peft."""
    from safetensors.torch import load_file

    cfg = json.loads((d / CONFIG).read_text())
    if cfg.get("peft_type") != "LORA" or cfg.get("bias", "none") != "none":
        raise SystemExit(f"{d}: no es un LoRA sin sesgo de peft")
    t = load_file(str(d / PESOS))
    pares: dict[str, list] = {}
    patron = re.escape(PREFIJO) + r"(.+)\.lora_([AB])(?:\.default)?\.weight"
    for k, v in t.items():
        m = re.fullmatch(patron, k)
        if not m:
            raise SystemExit(f"{d}: clave inesperada {k}")
        pares.setdefault(m.group(1), [None, None])["AB".index(m.group(2))] = v
    out = {}
    for n, (A, B) in pares.items():
        if A is None or B is None or A.shape[0] != B.shape[1] or A.shape[0] != cfg["r"]:
            raise SystemExit(f"{d}: {n} sin A o B, o con rango distinto de {cfg['r']}")
        out[n] = (A, B)
    return cfg, out


def cargar_en(loras: dict[str, LoRA], d: pathlib.Path) -> None:
    """Pone en ``loras`` los pesos del adaptador ``d`` (mismos nombres y formas)."""
    _, pares = leer(d)
    if sorted(pares) != sorted(loras):
        raise SystemExit(f"{d}: el adaptador no tiene las mismas lineales")
    with torch.no_grad():
        for n, (A, B) in pares.items():
            loras[n].lora_A.copy_(A)
            loras[n].lora_B.copy_(B)
