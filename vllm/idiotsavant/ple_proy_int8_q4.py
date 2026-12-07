# SPDX-License-Identifier: Apache-2.0
"""Qwen4: las proyecciones de la PLE (key_proj y value_proj) en int8 x int8 con
``VLLM_Q4_PLE_PROY_INT8=1``.

Las dos leen la misma entrada (la fila de la tabla de n-gramas, [T, 2048]): juntas son
una matriz [10.240, 2.048] (8.192 de key y 2.048 de value). Al cargar se convierte
(con cache en disco, como la HC int8) a

    W'   = [Wk; Wv] . diag(sg) . H2048   sg = signos(2048), semilla del proyecto
    q, s = RTN simetrico por fila: s = absmax / 127, q = round(W' / s) en +-127
    s   <- fp32(s * g)                   g = escala global de la tabla FP8 (doblada)

y en el forward, con e la busqueda de la tabla (FP8 sin escalar, o bf16 si la tabla no
es FP8: g = 1):

    x       = bf16(e)                          exacto desde e4m3
    xq, sx  = int8 por token de H2048 (sg x)   SK-42bf (la misma de A8 y del lm_head)
    [k | v] = bf16((fp32(xq @ q^T) * sx) * s)  SK-56 (el kernel del lm_head int8)

La cuenta sin la placa (``emular``) es la de ``lm_head_int8_q4.emular``; la entrada
emulada de SK-42bf es ``tools/idiotsavant/qwen4_looped/sk42bf_emu.py``. La aritmetica
de la conversion vive SOLO aca: la usan el arranque de vLLM y el simulador
(``simular_w4a8.py --ple-proy int8r``, con g = 1 porque la referencia ya escala las
filas). Al nivel del modulo solo importa hc_int8_q4, que
tampoco importa vllm.

Pendiente (sin implementar, ver ESTADO.md): la tabla PLE en int8 por fila (decision
del duenio) llega con una escala por fila de 128 (una por cabeza de n-grama, 16 por
token); con esa entrada SK-42bf sobra si la rotacion es por cabeza (H128), y SK-56
necesita la escala de entrada por bloque de K.
"""

from __future__ import annotations

import hashlib

import torch

from vllm.idiotsavant import hc_int8_q4 as _hc

SEMILLA = _hc.SEMILLA
HS = 2048  # ancho de la entrada (ple_embed_dim) y de la rotacion de SK-42bf
KEY, VALUE = 4 * HS, HS  # filas de key_proj (hc_count * hidden) y de value_proj
FILAS = KEY + VALUE
VERSION = 1  # de la receta de conversion: entra en la huella de la cache
PREFIJO = "[Q4 PLE proy int8]"


class ErrorPleProy(RuntimeError):
    pass


def signos(n: int = HS) -> torch.Tensor:
    """Los n signos +-1 (int8) de cuant.signos y de A8 (a8_q4.signos_semilla)."""
    return _hc.signos(n, SEMILLA)


def convertir(wk: torch.Tensor, wv: torch.Tensor, g: float = 1.0) -> dict:
    """q int8 [Nk + Nv, K] y s fp32 [Nk + Nv] de key_proj [Nk, K] y value_proj [Nv, K]
    (en el 35B, [8192, 2048] y [2048, 2048]), con la escala global g de la tabla
    doblada en s. Rotacion H_K con signos(K) (K potencia de 2), en float64; fp32 antes
    de cuantizar."""
    K = wk.shape[1]
    if wv.shape[1] != K or K & (K - 1):
        raise ErrorPleProy(f"{PREFIJO} formas {tuple(wk.shape)} y {tuple(wv.shape)}")
    W = torch.cat([wk.float(), wv.float()])
    q, s = _hc.rtn_filas(_hc.rotar(W, K, signos(K)))
    s = s.reshape(-1).float() * torch.tensor(float(g), dtype=torch.float32)
    return {"q": q.to(torch.int8).contiguous(), "s": s.contiguous()}


def peso_efectivo(d: dict) -> torch.Tensor:
    """fp32 [10240, 2048]: q * s, en la base rotada (la entrada se rota igual)."""
    return d["q"].float() * d["s"].reshape(-1, 1)


def huella(wk: torch.Tensor, wv: torch.Tensor, g: float) -> str:
    """sha256 de los bytes de los dos pesos, de la escala doblada y de la receta."""
    h = hashlib.sha256(f"ple_proy_int8_q4 v{VERSION} semilla {SEMILLA} g {float(g)!r}"
                       .encode())
    for t in (wk, wv):
        h.update(str((tuple(t.shape), str(t.dtype))).encode())
        h.update(t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


# ------------------------------------------------------------------ cuenta

def emular(xq: torch.Tensor, sx: torch.Tensor, d: dict) -> torch.Tensor:
    """bf16 [T, 10240] con la cuenta de SK-56 (``lm_head_int8_q4.emular``) desde la
    salida de SK-42bf (en CPU: ``tools/.../sk42bf_emu.py``)."""
    from vllm.idiotsavant import lm_head_int8_q4

    return lm_head_int8_q4.emular(xq, sx, d["q"].to(xq.device), d["s"].to(xq.device))


def partir(y: torch.Tensor, nk: int = KEY) -> tuple[torch.Tensor, torch.Tensor]:
    """(key [T, nk], value [T, resto]) de la salida junta (vistas)."""
    return y[:, :nk], y[:, nk:]


# ------------------------------------------------------------------ placa

def adelante_cuda(x, q, s, sg, gscale) -> torch.Tensor:
    from vllm.idiotsavant import a8_q4, lm_head_int8_q4

    xq, sx = a8_q4.q8_cuda(x, sg, gscale)
    return lm_head_int8_q4.sk56(xq, sx, q, s)


@torch.library.custom_op("idiotsavant::q4_ple_proy_i8", mutates_args=())
def adelante(x: torch.Tensor, q: torch.Tensor, s: torch.Tensor, sg: torch.Tensor,
             gscale: torch.Tensor) -> torch.Tensor:
    """bf16 [T, 10240] de x bf16 [T, 2048]: SK-42bf y SK-56."""
    return adelante_cuda(x, q, s, sg, gscale)


@adelante.register_fake
def _adelante_fake(x, q, s, sg, gscale):
    return x.new_empty((x.shape[0], q.shape[0]), dtype=torch.bfloat16)


def proyectar(capa, e: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(key, value) de la busqueda e de la tabla, en lugar de _dequantize_embeddings,
    key_proj y value_proj de Qwen4ExpPLELayer."""
    fp8 = e.dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz)
    if fp8 != capa.q4_proy_fp8:
        raise ErrorPleProy(f"{PREFIJO} busqueda en {e.dtype} y pesos convertidos para "
                           f"{'FP8' if capa.q4_proy_fp8 else 'bf16'}")
    x = e.to(torch.bfloat16) if fp8 else e
    y = torch.ops.idiotsavant.q4_ple_proy_i8(
        x.reshape(-1, HS), capa.q4_proy_q, capa.q4_proy_s, capa.q4_proy_signos,
        capa.q4_proy_gscale)
    return partir(y)


def ruta_cache():
    import pathlib

    from vllm import envs

    return pathlib.Path(envs.VLLM_CACHE_ROOT) / "idiotsavant" / "ple_proy_int8"


def _de_cache(ruta, hue: str) -> dict | None:
    if not ruta.exists():
        return None
    try:
        d = torch.load(ruta, map_location="cpu", weights_only=True)
    except Exception:
        return None
    formas = {"q": ((FILAS, HS), torch.int8), "s": ((FILAS,), torch.float32)}
    if d.get("huella") != hue or d.get("version") != VERSION:
        return None
    for k, (forma, tipo) in formas.items():
        t = d.get(k)
        if (not isinstance(t, torch.Tensor) or tuple(t.shape) != forma
                or t.dtype != tipo):
            return None
    return {k: d[k] for k in formas}


def convertir_con_cache(wk, wv, g: float, carpeta=None):
    """(q, s en el dispositivo de wk, 'cache' o 'convertido'), como
    hc_int8_q4.convertir_con_cache: un archivo por huella, escrito a un temporal y
    renombrado."""
    import os

    carpeta = ruta_cache() if carpeta is None else carpeta
    hue = huella(wk, wv, g)
    ruta = carpeta / f"{hue}.pt"
    d = _de_cache(ruta, hue)
    origen = "cache"
    if d is None:
        origen = "convertido"
        d = {k: v.cpu() for k, v in convertir(wk, wv, g).items()}
        carpeta.mkdir(parents=True, exist_ok=True)
        tmp = ruta.with_name(f"{ruta.name}.{os.getpid()}.tmp")
        torch.save({**d, "huella": hue, "version": VERSION}, tmp)
        os.replace(tmp, ruta)
    return {k: v.to(wk.device).contiguous() for k, v in d.items()}, origen


def al_cargar(modelo: torch.nn.Module, carpeta=None) -> str | None:
    """Con VLLM_Q4_PLE_PROY_INT8=1, despues de cargar: cada Qwen4ExpPLELayer suma q, s,
    signos y gscale como buffers, libera key_proj y value_proj bf16 y queda con
    q4_proy_i8 = True. Devuelve la linea del registro (None sin capa PLE)."""
    from vllm.models.qwen4_exp.nvidia.ple_layer import Qwen4ExpPLELayer

    capas = [m for m in modelo.modules() if isinstance(m, Qwen4ExpPLELayer)]
    if not capas:
        return None
    partes = []
    for capa in capas:
        wk, wv = capa.key_proj.weight, capa.value_proj.weight
        if (tuple(wk.shape) != (KEY, HS) or tuple(wv.shape) != (VALUE, HS)
                or wk.dtype != torch.bfloat16 or wv.dtype != torch.bfloat16):
            raise ErrorPleProy(f"{PREFIJO} {capa.prefix}: key {tuple(wk.shape)} "
                               f"{wk.dtype}, value {tuple(wv.shape)} {wv.dtype}: se "
                               f"esperan ({KEY}, {HS}) y ({VALUE}, {HS}) en bf16")
        escala = capa._get_embedding_weight_scale()
        g = 1.0 if escala is None else float(escala.float().reshape(-1)[0])
        d, origen = convertir_con_cache(wk.data, wv.data, g, carpeta)
        dev = wk.device
        capa.register_buffer("q4_proy_q", d["q"], persistent=False)
        capa.register_buffer("q4_proy_s", d["s"], persistent=False)
        capa.register_buffer("q4_proy_signos", signos().to(dev, torch.int32),
                             persistent=False)
        capa.register_buffer("q4_proy_gscale",
                             torch.ones(1, dtype=torch.float32, device=dev),
                             persistent=False)
        capa.q4_proy_fp8 = escala is not None
        libre = sum(w.numel() * w.element_size() for w in (wk, wv))
        for w in (wk, wv):
            w.data = torch.empty((0, HS), dtype=w.dtype, device=dev)
        capa.q4_proy_i8 = True
        if dev.type == "cuda":
            from vllm.idiotsavant import a8_q4, lm_head_int8_q4

            a8_q4._kernel("sk42bf_had_q8.cu", "sk42bf_had_q8", 8)
            lm_head_int8_q4._kernel("sk56_cabeza_i8_m1")
            lm_head_int8_q4._kernel("sk56_cabeza_i8_m2")
            torch.cuda.empty_cache()
        usa = d["q"].numel() + d["s"].numel() * 4
        tabla = "tabla FP8" if escala is not None else "tabla sin escala"
        partes.append(f"{capa.prefix}: [{FILAS}, {HS}] int8 ({origen}), escala {g!r} "
                      f"doblada en s ({tabla}), {usa / 2**20:.1f} MiB, bf16 liberado "
                      f"({libre / 2**20:.1f} MiB)")
    return (f"{PREFIJO} {len(capas)} capa(s) PLE con key_proj + value_proj en int8 "
            f"(SK-42bf + SK-56; cache {ruta_cache() if carpeta is None else carpeta}): "
            + "; ".join(partes))
