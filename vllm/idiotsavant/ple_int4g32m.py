# SPDX-License-Identifier: Apache-2.0
"""[qwen4] Tabla PLE en int4g32m (DECISIONES fila 32): formato, conversion y carga.

Fila de ``bytes_fila(d)`` bytes (72 con d = 128), grupos de ``grupo(d)`` columnas:

- ``[0, d/2)``: nibbles en complemento a 2, el bajo es la columna par (byte j =
  v[2j] | v[2j+1] << 4), v en [-7, 7];
- ``[d/2, d/2 + G)``: m_g en u8, uno por grupo;
- 2 bytes: S' en fp16 little-endian, la escala de salida de la fila;
- relleno en cero hasta un multiplo de 8.

Cuentas, en fp32 y en este orden: s_g = max(|x_g|, 1e-30) / 7, S = max_g s_g,
v = round(x / s_g) en [-7, 7], m_g = round(255 s_g / S) en [0, 255],
S' = fp16(16 S / 255). Fila toda cero: m y S' en cero. La busqueda entrega
int8 = (v m_g + 8) >> 4 (corrimiento aritmetico) con la escala S' por fila.

Con ``VLLM_Q4_PLE_INT4=1`` el servidor carga la tabla asi (en RAM fijada con
``ple_en_ram``); el checkpoint lo dice ``text_config.ple_formato``. Si no coinciden
es error al cargar. La busqueda de aca es la de referencia en torch; SK-51 int4 la
reemplaza.
"""

from __future__ import annotations

import pathlib

import torch
from torch import nn

from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.parameter import ModelWeightParameter
from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

FORMATO = "int4g32m"
_FP16_NORMAL_MIN = 2.0**-14


def grupo(d: int) -> int:
    return min(32, d)


def bytes_fila(d: int) -> int:
    n = d // 2 + d // grupo(d) + 2
    return (n + 7) // 8 * 8


def empaquetar(x: torch.Tensor) -> tuple[torch.Tensor, int]:
    """x [n, d] fp32 -> (filas u8 [n, bytes_fila(d)], filas en cero). Error si una
    fila no nula tiene S' en cero o subnormal."""
    if x.dtype != torch.float32 or x.dim() != 2 or x.shape[1] % 2:
        raise ValueError(f"empaquetar: fp32 [n, d par], no {x.dtype} {tuple(x.shape)}")
    n, d = x.shape
    G = d // grupo(d)
    g = x.reshape(n, G, -1)
    a = g.abs().amax(-1)
    s = a.clamp_min(1e-30) / 7
    S = s.amax(-1)
    v = (g / s[..., None]).round().clamp(-7, 7).to(torch.int8).reshape(n, d)
    m = (255 * s / S[:, None]).round().clamp(0, 255)
    cero = a.amax(-1) == 0
    m[cero] = 0
    sp = (16 * S / 255).half()
    sp[cero] = 0
    malas = int(((sp.float() < _FP16_NORMAL_MIN) & ~cero).sum())
    if malas:
        raise ValueError(
            f"int4g32m: {malas} de {n} filas no nulas con S' en cero o subnormal "
            "de fp16"
        )
    u = v.view(torch.uint8) & 0xF
    out = torch.zeros(n, bytes_fila(d), dtype=torch.uint8)
    out[:, : d // 2] = u[:, 0::2] | (u[:, 1::2] << 4)
    out[:, d // 2 : d // 2 + G] = m.to(torch.uint8)
    out[:, d // 2 + G : d // 2 + G + 2] = sp.contiguous().view(torch.uint8).view(n, 2)
    return out, int(cero.sum())


def desempaquetar(f: torch.Tensor, d: int):
    """filas u8 [..., B] -> (v int8 [..., d], m u8 [..., G], S' fp16 [...])."""
    G = d // grupo(d)
    b = f[..., : d // 2]
    lo = (b & 0xF).to(torch.int16)
    hi = (b >> 4).to(torch.int16)
    v = torch.stack((lo, hi), -1).flatten(-2)
    v = torch.where(v >= 8, v - 16, v).to(torch.int8)
    m = f[..., d // 2 : d // 2 + G]
    sp = f[..., d // 2 + G : d // 2 + G + 2].contiguous().view(torch.float16)[..., 0]
    return v, m, sp


def int8_de(f: torch.Tensor, d: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Lo que entrega la busqueda: (int8 [..., d], escala fp32 [...])."""
    v, m, sp = desempaquetar(f, d)
    G = m.shape[-1]
    q = v.reshape(*v.shape[:-1], G, -1).to(torch.int32)
    q8 = (q * m.to(torch.int32)[..., None] + 8) >> 4
    return q8.reshape(v.shape).to(torch.int8), sp.float()


def validar(f: torch.Tensor, d: int) -> str | None:
    """None si las filas son int4g32m bien formadas; si no, que falla."""
    if f.dtype != torch.uint8 or f.dim() != 2 or f.shape[1] != bytes_fila(d):
        return f"se esperaba u8 [n, {bytes_fila(d)}], llego {f.dtype} {tuple(f.shape)}"
    G = d // grupo(d)
    fin = d // 2 + G + 2
    if fin < f.shape[1] and bool(f[:, fin:].any()):
        return "relleno distinto de cero"
    b = f[:, : d // 2]
    if bool(((b & 0xF) == 8).any() | ((b >> 4) == 8).any()):
        return "nibble -8 (fuera de [-7, 7])"
    sp = f[:, d // 2 + G : fin].contiguous().view(torch.float16)[:, 0].float()
    if not bool(torch.isfinite(sp).all()) or bool((sp < 0).any()):
        return "S' negativa o no finita"
    nula = (b == 0).all(-1)
    mala = (sp < _FP16_NORMAL_MIN) & ~nula
    if bool(mala.any()):
        return f"{int(mala.sum())} filas no nulas con S' en cero o subnormal"
    return None


class Qwen4ExpPLEInt4g32mMethod(QuantizeMethodBase):
    """Tabla PLE int4g32m: u8 [filas, bytes_fila]; con ``en_ram`` en RAM fijada,
    leida por UVA como la FP8."""

    int4g32m = True

    def __init__(self, en_ram: bool = False, lugar: str | None = None) -> None:
        # [qwen4] lugar: 'ram', 'placa' o 'disco' (ple_lugar_q4, DECISIONES 62); sin
        # lugar, lo de antes (en_ram).
        self.lugar = lugar or ("ram" if en_ram else "placa")
        if self.lugar not in ("ram", "placa", "disco"):
            raise ValueError(f"tabla PLE {FORMATO}: lugar {self.lugar!r}")
        self.en_ram = self.lugar == "ram"

    def create_weights(
        self,
        layer: nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        del input_size, output_size, params_dtype
        d = input_size_per_partition
        filas = sum(output_partition_sizes)
        layer.ple_dim = d
        cargar = extra_weight_attrs.get("weight_loader")

        def cargar_validado(param, loaded_weight, *args, **kwargs):
            motivo = validar(loaded_weight, d)
            if motivo is not None:
                raise ValueError(f"tabla PLE {FORMATO}: {motivo}")
            cargar(param, loaded_weight, *args, **kwargs)

        forma = (filas, bytes_fila(d))
        if self.lugar == "disco":
            self._crear_en_disco(layer, d, forma, cargar)
            return
        if self.en_ram:
            # [qwen4] fijada con el tamano justo: pin_memory=True redondea a la potencia
            # de 2 siguiente (5,36 -> 8 GiB por rango; DECISIONES 62).
            from vllm.idiotsavant.ple_lugar_q4 import fijada_exacta

            layer.ple_en_ram = fijada_exacta(forma)
            datos = get_accelerator_view_from_cpu_tensor(layer.ple_en_ram)
        else:
            datos = torch.zeros(forma, dtype=torch.uint8)
        weight = ModelWeightParameter(
            data=datos, input_dim=1, output_dim=0, weight_loader=cargar_validado
        )
        if self.en_ram:
            weight._vllm_is_uva_offloaded = True
        layer.register_parameter("weight", weight)
        from vllm.logger import init_logger

        init_logger(__name__).info(
            "[PLE int4g32m] tabla de este rango: %d filas de %d B (%s)",
            filas,
            forma[1],
            "RAM fijada" if self.en_ram else "placa",
        )

    def _crear_en_disco(self, layer, d, forma, cargar) -> None:
        """VLLM_Q4_PLE_DISCO: el parametro es un marcador [0, B] en la placa (SK-90 lee
        ``layer.ple_disco``); cada trozo del checkpoint se valida y va al archivo
        plano del rango (``ple_lugar_q4.TablaEnDisco``)."""
        del cargar
        from vllm.config import get_current_vllm_config
        from vllm.idiotsavant import ple_lugar_q4

        mc = get_current_vllm_config().model_config
        modelo = mc.model if mc is not None else ""

        def cargar_en_disco(param, loaded_weight, *args, checkpoint_start=None,
                            **kwargs):
            del param, args, kwargs
            if checkpoint_start is None:
                raise ValueError("VLLM_Q4_PLE_DISCO: la tabla PLE llega entera, no "
                                 "por trozos del checkpoint")
            motivo = validar(loaded_weight, d)
            if motivo is not None:
                raise ValueError(f"tabla PLE {FORMATO}: {motivo}")
            if getattr(layer, "ple_disco_tabla", None) is None:
                si = layer.shard_indices
                layer.ple_disco_tabla = ple_lugar_q4.TablaEnDisco(
                    pathlib.Path(modelo), si.org_vocab_start_index,
                    si.org_vocab_end_index, forma[1])
            layer.ple_disco_tabla.trozo(checkpoint_start, loaded_weight)

        weight = ModelWeightParameter(
            data=torch.empty((0, forma[1]), dtype=torch.uint8), input_dim=1,
            output_dim=0, weight_loader=cargar_en_disco)
        layer.register_parameter("weight", weight)
        layer.ple_disco_tabla = None
        layer.ple_disco = None
        from vllm.logger import init_logger

        init_logger(__name__).info(
            "[PLE int4g32m] tabla de este rango: %d filas de %d B (disco)", *forma)

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        if self.lugar != "disco":
            return
        t = getattr(layer, "ple_disco_tabla", None)
        if t is None:
            raise ValueError("VLLM_Q4_PLE_DISCO: no llego ningun trozo de la tabla PLE")
        t.terminar()
        layer.ple_disco = t.mapear()

    def apply(self, layer, x, bias=None):
        raise NotImplementedError("PLE int4g32m weights only support embedding lookup")

    def embedding(self, layer: nn.Module, input_: torch.Tensor) -> torch.Tensor:
        """Referencia en torch: el int8 de la busqueda por su escala, en fp32 (la
        capa PLE lo pasa al dtype del modelo)."""
        tabla = getattr(layer, "ple_disco", None)
        if tabla is None:
            tabla = layer.weight
        q8, esc = int8_de(tabla[input_.to(tabla.device)].to(input_.device),
                          layer.ple_dim)
        return q8.float() * esc[..., None]
