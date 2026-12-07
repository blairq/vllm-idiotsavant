# SPDX-License-Identifier: Apache-2.0
"""HC int8 del Qwen4 (variante w8fh de G-HC): pesos down/inject y up en int8 por fila,
rotados; activaciones bf16.

La aritmetica de la conversion vive SOLO aca: la usan el arranque de vLLM (cache en
disco), el estudio y el simulador (tools/idiotsavant/qwen4_looped/estudio_hc_int8.py
la carga por ruta, sin importar vllm) y las emulaciones de los kernels. Sin imports de
vllm al nivel del modulo.

    Wd' = Wd . diag(sg_d) . H2048 por bloques   [R, 8192]  R = 272 (260 usadas) o 256
    Wu' = Wu . diag(sg_u) . H256                 [8192, 256]
    q, s = RTN simetrico por fila: s = absmax / 127, q = round(W' / s) en [-127, 127]

con sg_d = signos(8192) y sg_u = signos(256) de la semilla del proyecto (los de
cuant.signos). La rotacion se hace en float64 (el resultado no depende del dispositivo
ni del orden de las sumas) y se pasa a fp32 antes de cuantizar.

En la lectura, con xn la entrada normada (bf16) y a = silu(z / 4):

    z  = s_d * (q_d @ (H sg_d xn))         la rotacion de xn en fp32, sin redondear
    lg = s_u * (q_u @ (H sg_u a))
"""

from __future__ import annotations

import hashlib

import torch

SEMILLA = 20260924
HS, HC, RANGO = 2048, 4, 256
QMAX = 127
VERSION = 1  # de la receta de conversion: entra en la huella de la cache


def signos(n: int, semilla: int = SEMILLA) -> torch.Tensor:
    """Los n signos +-1 (int8) de cuant.signos, con generador de CPU."""
    g = torch.Generator(device="cpu").manual_seed(int(semilla))
    return (torch.randint(0, 2, (n,), generator=g, device="cpu") * 2 - 1).to(torch.int8)


def _hadamard64(n: int, dev) -> torch.Tensor:
    h = torch.ones(1, 1, dtype=torch.float64, device=dev)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / n**0.5


def rotar(W: torch.Tensor, bloque: int, sg: torch.Tensor) -> torch.Tensor:
    """W . diag(sg) . H por bloques sobre la ultima dimension, en float64; fp32."""
    x = W.double() * sg.to(W.device, torch.float64)
    H = _hadamard64(bloque, W.device)
    x = (x.reshape(*x.shape[:-1], -1, bloque) @ H).reshape(x.shape)
    return x.float()


def rtn_filas(W: torch.Tensor, bits: int = 8, grupo: int | None = None):
    """RTN simetrico, escala absmax / qmax por fila (o por fila y grupo de columnas).
    (q en fp32 con valores enteros, s fp32 [filas, grupos, 1] o [filas, 1])."""
    qmax = 2 ** (bits - 1) - 1
    Wg = W if grupo is None else W.reshape(W.shape[0], -1, grupo)
    s = Wg.abs().amax(-1, keepdim=True).clamp_min(1e-30) / qmax
    q = torch.round(Wg / s).clamp(-qmax, qmax)
    return q, s


def convertir(wd: torch.Tensor, wu: torch.Tensor) -> dict:
    """Pesos de una lectura (wd [R, 8192], wu [8192, 256], bf16) a w8fh:
    qd int8 [R, 8192], sd fp32 [R], qu int8 [8192, 256], su fp32 [8192]."""
    assert wd.shape[1] == HC * HS and tuple(wu.shape) == (HC * HS, RANGO)
    qd, sd = rtn_filas(rotar(wd.float(), HS, signos(HC * HS)))
    qu, su = rtn_filas(rotar(wu.float(), RANGO, signos(RANGO)))
    return {
        "qd": qd.to(torch.int8), "sd": sd.reshape(-1).float(),
        "qu": qu.to(torch.int8), "su": su.reshape(-1).float(),
    }


def huella(wd: torch.Tensor, wu: torch.Tensor) -> str:
    """sha256 de los bytes de los pesos fuente y de la receta (VERSION, semilla)."""
    h = hashlib.sha256(f"hc_int8_q4 v{VERSION} semilla {SEMILLA}".encode())
    for t in (wd, wu):
        h.update(str((tuple(t.shape), str(t.dtype))).encode())
        h.update(t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


# ------------------------------------------------------------------ kernels (placa)

FILAS_MAX = 4  # hasta cuantas filas de token va la lectura int8 (SK-53 + SK-54)
COL_PASO = 272  # paso por stream de los parciales de SK-53 (fp32)
_sg: dict = {}


def signos_placa(dev: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """(sg_d [8192], sg_u [256]) int8 en la placa. Se crean en vivo, no al capturar."""
    clave = dev.index
    if clave not in _sg:
        assert not torch.cuda.is_current_stream_capturing(), (
            "hc_int8_q4: los signos se crean dentro de una captura de grafo"
        )
        _sg[clave] = (signos(HC * HS).to(dev), signos(RANGO).to(dev))
    return _sg[clave]


def lectura_cuda(h, y, iny, w, qd, sd, qu, su, eps):
    """SK-53 + SK-54 sobre T <= FILAS_MAX filas: (ho, xn, entrada, z de inject o None).
    qd int8 [272|256, 8192], sd fp32, qu int8 [8192, 256], su fp32 [8192]."""
    from vllm.idiotsavant import hc_q4

    T = h.shape[0]
    assert 0 < T <= FILAS_MAX, T
    assert h.dtype == torch.bfloat16 and h.shape[1] == HC * HS and h.is_contiguous()
    assert w.dtype == torch.bfloat16 and w.numel() == HC * HS and w.is_contiguous()
    assert qd.dtype == torch.int8 and qd.shape[1] == HC * HS and qd.is_contiguous()
    assert qd.shape[0] in (RANGO, 272) and sd.dtype == torch.float32
    assert qu.dtype == torch.int8 and tuple(qu.shape) == (HC * HS, RANGO)
    assert qu.is_contiguous() and su.dtype == torch.float32 and su.numel() == HC * HS
    for t in (h, w, qd, qu):
        assert t.data_ptr() % 16 == 0
    C = 260 if qd.shape[0] >= 260 else RANGO
    if y is None:
        assert iny is None
        y = iny = hc_q4._cero(h.device)
        sy = si = 0
    else:
        assert y.dtype == torch.bfloat16 and y.shape == (T, HS) and y.stride(1) == 1
        assert y.stride(0) % 8 == 0 and y.data_ptr() % 16 == 0
        assert iny.dtype == torch.bfloat16 and iny.shape == (T, HC)
        assert iny.stride(1) == 1
        sy, si = y.stride(0), iny.stride(0)
    sg_d, sg_u = signos_placa(h.device)
    ho = torch.empty_like(h)
    xn = torch.empty_like(h)
    p = torch.empty((T, HC, COL_PASO), dtype=torch.float32, device=h.device)
    ent = h.new_empty((T, HS))
    zi = h.new_empty((T, HC)) if C > RANGO else None
    k53 = hc_q4._kernel("sk53_hc_norma_down_i8.cu", "sk53_hc_norma_down_i8", 8)
    k53.lanzar(((C + 9) // 10, HC),
               [h, ho, xn, y, iny, w, qd, sg_d, p, sy, si, HC * COL_PASO, COL_PASO, C,
                float(eps), T])
    k54 = hc_q4._kernel("sk54_hc_compuerta_i8.cu", "sk54_hc_compuerta_i8", 4)
    k54.lanzar((HS // 8, 1),
               [p, sd, qu, su, sg_u, xn, ent, zi if zi is not None else ent,
                HC * COL_PASO, COL_PASO, HC, C, T])
    return ho, xn, ent, zi


# SK-55: la misma lectura en UN lanzamiento persistente, solo para 1 fila de token.
BLOQUES_SK55 = 128  # = NB del .cu: 104 unidades de SK-53 en la fase A, 2 de SK-54 por bloque en la B
_sk55: dict = {}  # placa -> (kernel o None si no entra, contador u64 [1], error int32 [1])


def _sk55_placa(dev: torch.device, defs=()):
    """Kernel, contador de la barrera y palabra de error de la placa. Se crean en vivo.
    El kernel queda en None (y se avisa una vez) si los 128 bloques no entran a la vez."""
    clave = (dev.index, tuple(defs))
    if clave not in _sk55:
        assert not torch.cuda.is_current_stream_capturing(), (
            "hc_int8_q4: SK-55 se prepara dentro de una captura de grafo"
        )
        import ctypes

        from vllm.idiotsavant.kernels.ptx_lab import Kernel, libcuda

        k = Kernel("sk55_hc_lectura_i8.cu", "sk55_hc_lectura_i8", defs=list(defs), warps=8)
        with torch.cuda.device(dev):
            k.cargar()
            n = ctypes.c_int()
            r = libcuda().cuOccupancyMaxActiveBlocksPerMultiprocessor(
                ctypes.byref(n), k._fn, ctypes.c_int(256), ctypes.c_size_t(0))
            sms = torch.cuda.get_device_properties(dev).multi_processor_count
        lugares = n.value * sms if r == 0 else 0
        if lugares < BLOQUES_SK55:
            from vllm.logger import init_logger

            init_logger(__name__).warning(
                "hc_int8_q4: SK-55 no entra en la placa %s (%d lugares, ocupacion %d por SM, "
                "error %d); la lectura de 1 fila sigue con SK-53 + SK-54", dev, lugares, n.value, r)
            k = None
        ctr = torch.zeros(1, dtype=torch.int64, device=dev)
        err = torch.zeros(1, dtype=torch.int32, device=dev)
        _sk55[clave] = (k, ctr, err, lugares)
    return _sk55[clave]


def error_sk55(dev: torch.device) -> int:
    """Palabra de error de SK-55 en la placa (sincroniza; para pruebas y depuracion).
    Bit 0: la barrera llego al tope de vueltas y esa lectura no vale."""
    clave = (dev.index, ())
    return int(_sk55[clave][2].item()) if clave in _sk55 else 0


def lectura_cuda1(h, y, iny, w, qd, sd, qu, su, eps, defs=()):
    """La lectura de 1 fila en un lanzamiento (SK-55); mismas entradas y salidas que
    lectura_cuda, bit a bit iguales. Sin lugar para los 128 bloques, SK-53 + SK-54."""
    from vllm.idiotsavant import hc_q4

    assert h.shape[0] == 1, h.shape
    k, ctr, err, _ = _sk55_placa(h.device, defs)
    if k is None:
        return lectura_cuda(h, y, iny, w, qd, sd, qu, su, eps)
    assert h.dtype == torch.bfloat16 and h.shape[1] == HC * HS and h.is_contiguous()
    assert w.dtype == torch.bfloat16 and w.numel() == HC * HS and w.is_contiguous()
    assert qd.dtype == torch.int8 and qd.shape[1] == HC * HS and qd.is_contiguous()
    assert qd.shape[0] in (RANGO, 272) and sd.dtype == torch.float32
    assert sd.numel() >= qd.shape[0] and sd.is_contiguous()
    assert qu.dtype == torch.int8 and tuple(qu.shape) == (HC * HS, RANGO)
    assert qu.is_contiguous() and su.dtype == torch.float32 and su.numel() == HC * HS
    assert su.is_contiguous()
    for t in (h, w, qd, qu, sd, su):
        assert t.data_ptr() % 16 == 0
    C = 260 if qd.shape[0] >= 260 else RANGO
    if y is None:
        assert iny is None
        y = iny = hc_q4._cero(h.device)
        pendiente = 0
    else:
        assert y.dtype == torch.bfloat16 and y.shape == (1, HS) and y.stride(1) == 1
        assert y.data_ptr() % 16 == 0
        assert iny.dtype == torch.bfloat16 and iny.shape == (1, HC) and iny.stride(1) == 1
        pendiente = 1
    sg_d, sg_u = signos_placa(h.device)
    ho = torch.empty_like(h)
    xn = torch.empty_like(h)
    p = torch.empty((1, HC, COL_PASO), dtype=torch.float32, device=h.device)
    ent = h.new_empty((1, HS))
    zi = h.new_empty((1, HC)) if C > RANGO else None
    k.lanzar((BLOQUES_SK55, 1),
             [h, ho, xn, y, iny, w, qd, sg_d, p, sd, qu, su, sg_u, ent,
              zi if zi is not None else ent, ctr, err, pendiente, C, float(eps)])
    return ho, xn, ent, zi
