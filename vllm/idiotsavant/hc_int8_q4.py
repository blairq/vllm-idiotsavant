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
# placa -> (kernel o None si no entra, contadores u64 [RANURAS_SK55], error int32 [1], lugares)
_sk55: dict = {}
# Un contador de barrera por stream (ranura): dos lecturas que se pisen en streams distintos
# no mezclan sus tickets. Se reservan al cargar; dentro de una captura solo se asigna una
# ranura (el puntero queda en el grafo), sin reservar memoria.
RANURAS_SK55 = 16
_ranuras: dict = {}  # (placa, defs) -> {stream: ranura}
_lleno: set = set()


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
        ctr = torch.zeros(RANURAS_SK55, dtype=torch.int64, device=dev)
        err = torch.zeros(1, dtype=torch.int32, device=dev)
        _sk55[clave] = (k, ctr, err, lugares)
    return _sk55[clave]


def _capturando() -> bool:
    """Si el stream actual captura un grafo (False sin CUDA: los tests de CPU)."""
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def ranura_sk55(clave, stream: int, capturando: bool, n: int = RANURAS_SK55) -> int | None:
    """La ranura (contador) del stream para la placa y build ``clave``; la primera vez
    que aparece un stream le da la siguiente libre y lo avisa. None si no quedan: esa
    lectura va por SK-53 + SK-54 (avisado una vez por clave)."""
    from vllm.logger import init_logger

    tabla = _ranuras.setdefault(clave, {})
    if stream in tabla:
        return tabla[stream]
    if len(tabla) >= n:
        if clave not in _lleno:
            _lleno.add(clave)
            init_logger(__name__).warning(
                "[HC int8] placa %s: las %d ranuras de SK-55 estan usadas; las lecturas de "
                "1 fila de streams nuevos van por SK-53 + SK-54", clave[0], n)
        return None
    tabla[stream] = len(tabla)
    init_logger(__name__).info(
        "[HC int8] placa %s: SK-55 en un stream nuevo (%#x, ranura %d, %s)", clave[0],
        stream, tabla[stream], "capturando" if capturando else "en vivo")
    return tabla[stream]


def error_sk55(dev: torch.device) -> int:
    """Palabra de error de SK-55 en la placa (sincroniza; para pruebas y depuracion).
    Bit 0: la barrera llego al tope de espera; desde ahi SK-55 arma los parciales sin
    barrera (lento, correcto) y el proceso deja de lanzarlo fuera de los grafos."""
    clave = (dev.index, ())
    return int(_sk55[clave][2].item()) if clave in _sk55 else 0


def lectura_cuda1(h, y, iny, w, qd, sd, qu, su, eps, defs=()):
    """La lectura de 1 fila en un lanzamiento (SK-55); mismas entradas y salidas que
    lectura_cuda, bit a bit iguales. Sin lugar para los 128 bloques, SK-53 + SK-54."""
    from vllm.idiotsavant import hc_q4

    assert h.shape[0] == 1, h.shape
    k, ctr, err, _ = _sk55_placa(h.device, defs)
    if k is None or _sin_sk55[0] or _vigilar(h.device, err):
        return lectura_cuda(h, y, iny, w, qd, sd, qu, su, eps)
    r = ranura_sk55((h.device.index, tuple(defs)),
                    torch.cuda.current_stream(h.device).cuda_stream,
                    _capturando())
    if r is None:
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
              zi if zi is not None else ent, ctr[r : r + 1], err, pendiente, C, float(eps)])
    return ho, xn, ent, zi


# Vigilancia de la palabra de error de SK-55 (solo en vivo: dentro de una captura no corre
# Python en cada paso). Cada VIGILAR_CADA lanzamientos en vivo se copia la palabra a memoria
# fijada del host sin sincronizar y se mira la copia anterior cuando su evento termino. Con el
# bit 0 el proceso deja SK-55 por SK-53 + SK-54 en todo lo que lanza en vivo y lo avisa una
# vez; en los grafos ya capturados SK-55 ve el error al entrar y va por el camino sin barrera.
VIGILAR_CADA = 64
_sin_sk55 = [False]  # con dos microlotes en streams propios (DBO), SK-55 no se lanza
_vig: dict = {}  # placa -> [copia fijada int32 [1], evento o None, cuenta, caido]


def _vigilar(dev: torch.device, err: torch.Tensor, cual: str = "SK-55") -> bool:
    """True si esta placa ya dejo SK-55 (o SK-80 con cual) por la barrera en el tope."""
    clave = dev.index if cual == "SK-55" else (dev.index, cual)
    if _capturando():
        v = _vig.get(clave)
        return bool(v and v[3])
    v = _vig.setdefault(clave, [torch.zeros(1, dtype=torch.int32).pin_memory(), None,
                                0, False])
    if v[3]:
        return True
    if v[1] is not None and v[1].query():
        v[1] = None
        if int(v[0][0]) & 1:
            from vllm.logger import init_logger

            init_logger(__name__).warning(
                "hc_int8_q4: la barrera de %s llego al tope en la placa %s; desde ahora "
                "la lectura de 1 fila va por SK-53 + SK-54 (los grafos ya capturados siguen "
                "con %s por su camino sin barrera, mas lento)", cual, dev, cual)
            v[3] = True
            return True
    v[2] += 1
    if v[1] is None and v[2] % VIGILAR_CADA == 0:
        v[0].copy_(err, non_blocking=True)
        v[1] = torch.cuda.Event()
        v[1].record()
    return False


# SK-80 (VLLM_Q4_HC_A8=1): la lectura de 1 fila con entrada entera (receta w8a8h16 del
# estudio: xn int8 rotada con una escala por stream, a int16 rotada por token), los mismos
# pesos w8fh, la grilla y la barrera de SK-55 con contadores y error propios. Nunca cae a
# otra receta: si no entra en la placa (o con DBO, o sin ranuras) es ErrorHcA8. Si la
# barrera llega al tope, el mismo SK-80 sigue por su camino sin barrera (misma receta, mas
# lento) y lo cuenta: pone en 1 una palabra en memoria fijada del host (UVA), que un hilo
# del proceso mira y avisa en el registro ("la barrera de SK-80 llego al tope"); la fila
# "barreras" de pruebas_q4.py da MAL en cualquier corrida que lo tenga.
_sk80: dict = {}
_a8 = [False]  # VLLM_Q4_HC_A8, fijado en al_cargar
_avisos: dict = {}  # placa -> palabra fijada int32 [1]
_avisado: set = set()
MIRAR_CADA_S = 0.5


class ErrorHcA8(RuntimeError):
    pass


def mirar_aviso(placa, aviso: torch.Tensor) -> bool:
    """True (y lo avisa una vez por placa) si SK-80 llego al tope de la barrera en la
    placa: la palabra la escribe el kernel en memoria fijada, sin sincronizar."""
    if int(aviso[0]) == 0:
        return False
    if placa not in _avisado:
        _avisado.add(placa)
        from vllm.logger import init_logger

        init_logger(__name__).warning(
            "hc_int8_q4: la barrera de SK-80/81 llego al tope en la placa %s; desde ahora la "
            "lectura sigue por su camino sin barrera (misma receta, mas lento). La corrida "
            "no vale como medida de velocidad", placa)
    return True


def _centinela(placa, aviso: torch.Tensor) -> None:
    import time

    while not mirar_aviso(placa, aviso):
        time.sleep(MIRAR_CADA_S)


_PERSISTENTES = {"SK-80": ("sk80_hc_lectura_a8.cu", "sk80_hc_lectura_a8")}


def _sk80_placa(dev: torch.device, defs=(), cual: str = "SK-80"):
    """(kernel, contadores, error, lugares, aviso) de SK-80. Error al no entrar los 128
    bloques."""
    clave = (dev.index, tuple(defs), cual)
    if clave not in _sk80:
        assert not torch.cuda.is_current_stream_capturing(), (
            f"hc_int8_q4: {cual} se prepara dentro de una captura de grafo"
        )
        import ctypes
        import threading

        from vllm.idiotsavant.kernels.ptx_lab import Kernel, libcuda

        cu, entrada = _PERSISTENTES[cual]
        k = Kernel(cu, entrada, defs=list(defs), warps=8)
        with torch.cuda.device(dev):
            k.cargar()
            n = ctypes.c_int()
            r = libcuda().cuOccupancyMaxActiveBlocksPerMultiprocessor(
                ctypes.byref(n), k._fn, ctypes.c_int(256), ctypes.c_size_t(0))
            sms = torch.cuda.get_device_properties(dev).multi_processor_count
        lugares = n.value * sms if r == 0 else 0
        if lugares < BLOQUES_SK55:
            raise ErrorHcA8(
                f"VLLM_Q4_HC_A8=1: {cual} no entra en la placa {dev} ({lugares} lugares, "
                f"ocupacion {n.value} por SM, error {r}; pide {BLOQUES_SK55} bloques a la "
                f"vez). Sin {cual} no hay receta w8a8h16: apagar --hc-a8")
        ctr = torch.zeros(RANURAS_SK55, dtype=torch.int64, device=dev)
        err = torch.zeros(1, dtype=torch.int32, device=dev)
        if dev.index not in _avisos:
            _avisos[dev.index] = torch.zeros(1, dtype=torch.int32).pin_memory()
            threading.Thread(target=_centinela, args=(dev.index, _avisos[dev.index]),
                             daemon=True, name=f"sk80-aviso-{dev.index}").start()
        _sk80[clave] = (k, ctr, err, lugares, _avisos[dev.index])
    return _sk80[clave]


def error_sk80(dev: torch.device) -> int:
    clave = (dev.index, (), "SK-80")
    return int(_sk80[clave][2].item()) if clave in _sk80 else 0


def lectura_cuda80(h, y, iny, w, qd, sd, qu, su, eps, defs=(), rep=False):
    """La lectura de 1 fila con entrada entera (SK-80): (ho, xn, entrada, z de inject o
    None), bit a bit la de tools/idiotsavant/qwen4_looped/sk80_emu.py. Con rep, h es
    [1, 2048] y vale para los 4 streams. Sin otro camino: lo que no se puede es error."""
    from vllm.idiotsavant import hc_q4

    assert h.shape[0] == 1, h.shape
    if _sin_sk55[0]:
        raise ErrorHcA8("VLLM_Q4_HC_A8=1 no va con DBO (una lectura a la vez por placa)")
    k, ctr, err, _, aviso = _sk80_placa(h.device, defs)
    r = ranura_sk55((h.device.index, ("sk80",) + tuple(defs)),
                    torch.cuda.current_stream(h.device).cuda_stream, _capturando())
    if r is None:
        raise ErrorHcA8(f"VLLM_Q4_HC_A8=1: sin ranuras de SK-80 en la placa {h.device} "
                        f"({RANURAS_SK55} streams ya la usan)")
    assert h.dtype == torch.bfloat16 and h.is_contiguous()
    assert h.shape[1] == (HS if rep else HC * HS)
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
    ho = h.new_empty((1, HC * HS))
    xn = torch.empty_like(ho)
    p = torch.empty(HC * COL_PASO + HC, dtype=torch.int32, device=h.device)
    ent = h.new_empty((1, HS))
    zi = h.new_empty((1, HC)) if C > RANGO else None
    k.lanzar((BLOQUES_SK55, 1),
             [h, ho, xn, y, iny, w, qd, sg_d, p, sd, qu, su, sg_u, ent,
              zi if zi is not None else ent, ctr[r : r + 1], err, aviso, pendiente, C,
              float(eps), int(rep)])
    return ho, xn, ent, zi


# ------------------------------------------------------------------ en el modelo

FILAS_SK55 = 1  # filas que van por la lectura int8; con mas, el camino bf16 de hc_q4
_aviso_filas = [False]


def lectura_op_cuda(h, y, iny, w, wd, up, qd, sd, qu, su, eps):
    from vllm.idiotsavant import hc_q4

    T = h.shape[0]
    C = 260 if wd.shape[0] >= 260 else RANGO
    if T == FILAS_SK55:
        ho, _, ent, zi = lectura_cuda1(h, y, iny, w, qd, sd, qu, su, eps)
        return ho, ent, zi if zi is not None else h.new_empty((T, 0))
    if T and not _aviso_filas[0] and not _capturando():
        _aviso_filas[0] = True
        from vllm.logger import init_logger

        init_logger(__name__).info(
            "[HC int8] lecturas de %d filas (y toda lectura de mas de %d) por el camino "
            "bf16 de hoy (SK-40bbf + cuBLAS + SK-41bfm)", T, FILAS_SK55)
    ho, xn = hc_q4.norma_cuda(h, y, iny, w, eps)
    z = torch.nn.functional.linear(xn, wd)
    ent = hc_q4.compuerta_cuda(z, xn, up)
    zi = z[:, RANGO : RANGO + HC].contiguous() if C > RANGO else h.new_empty((T, 0))
    return ho, ent, zi


@torch.library.custom_op("idiotsavant::q4_hc_lectura_i8", mutates_args=())
def lectura_op(
    h: torch.Tensor,
    y: torch.Tensor | None,
    iny: torch.Tensor | None,
    w: torch.Tensor,
    wd: torch.Tensor,
    up: torch.Tensor,
    qd: torch.Tensor,
    sd: torch.Tensor,
    qu: torch.Tensor,
    su: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(residuo, entrada de la subcapa, z de inject [T, 4] o [T, 0]). 1 fila: SK-55 con los
    pesos int8; mas filas: el camino bf16 con wd y up."""
    return lectura_op_cuda(h, y, iny, w, wd, up, qd, sd, qu, su, eps)


@lectura_op.register_fake
def _lectura_fake(h, y, iny, w, wd, up, qd, sd, qu, su, eps):
    T = h.shape[0]
    return (torch.empty_like(h), h.new_empty((T, HS)),
            h.new_empty((T, HC if wd.shape[0] >= 260 else 0)))


# SK-81 (VLLM_Q4_HC_A8=1): la misma receta para 2 a FILAS_A8 filas (verificacion de
# DFlash2) en tres lanzamientos comunes (norma, down, up), cada peso leido una vez para
# las T filas, sin barreras de grilla ni cuBLAS. _sk81_sirve: con SK-81 apagado, 2 o mas
# filas van por el camino bf16 y se anota en el registro ("varias filas por bf16").
# Medido 2026-12-07 (frio, us): T=2 16,7, T=4 17,4, T=8 21,5 contra SK-40bbf + cuBLAS
# 20,2, 22,1, 23,1; con T=16 pierde (28,2 contra 24,5): SK-81 hasta FILAS_SK81 filas.
FILAS_A8 = 16
FILAS_SK81 = 8
_sk81_sirve = [True]
_CU81 = "sk81_hc_lectura_a8_filas.cu"
_ENTRADAS81 = ("sk81_norma", "sk81_down", "sk81_up", "sk81_a16", "sk81_up_aq")
# Hasta FILAS_PRO filas, a int16 va en el prologo de up (cada bloque la rehace: sin
# lanzamiento aparte); con mas, sk81_a16 la hace una vez por fila y up la lee.
FILAS_PRO = 1
TAREAS_DOWN81 = 68
SHARED_DOWN81 = 69632
_sk81: dict = {}


def _sk81_placa(dev: torch.device, defs=()):
    """Los tres kernels de SK-81 cargados en la placa (fuera de la captura de grafos)."""
    clave = (dev.index, tuple(defs))
    if clave not in _sk81:
        assert not torch.cuda.is_current_stream_capturing(), (
            "hc_int8_q4: SK-81 se prepara dentro de una captura de grafo"
        )
        from vllm.idiotsavant.kernels.ptx_lab import Kernel

        ks = [Kernel(_CU81, e, defs=list(defs), warps=8) for e in _ENTRADAS81]
        with torch.cuda.device(dev):
            for k in ks:
                k.cargar()
        _sk81[clave] = ks
    return _sk81[clave]


class _Arg81(__import__("ctypes").Structure):
    """Los argumentos de SK-81 (struct Arg del .cu, mismo orden y alineacion)."""
    _fields_ = ([(n, __import__("ctypes").c_uint64) for n in (
        "h", "ho", "xn", "y", "iny", "w", "qd", "sg_d", "xq", "ex", "acc", "sd", "qu", "su",
        "sg_u", "aq", "ea", "ent", "zi")]
        + [(n, __import__("ctypes").c_int32) for n in ("sy", "si", "R", "C", "T", "rep")]
        + [("eps", __import__("ctypes").c_float)])


def lectura_cuda81(h, y, iny, w, qd, sd, qu, su, eps, rep=False, defs=(), fases=(0, 1, 2),
                   pro=None):
    """(ho, xn, entrada, z de inject o None) de 1 a FILAS_A8 filas en tres lanzamientos
    (norma, down, up con a int16 en el prologo: pro) o cuatro (norma, down, a16, up),
    SK-81, bit a bit sk80_emu.sk80 con T filas. Con rep, h es [T, 2048] para los 4
    streams. pro None: hasta FILAS_PRO filas. fases (0 norma, 1 down, 2 up con su a16):
    solo para medir cada lanzamiento por separado."""
    from vllm.idiotsavant import hc_q4

    T = h.shape[0]
    assert 1 <= T <= FILAS_A8, T
    kn, kd, ku, ka, kua = _sk81_placa(h.device, defs)
    if pro is None:
        pro = T <= FILAS_PRO
    assert h.dtype == torch.bfloat16 and h.is_contiguous()
    assert h.shape[1] == (HS if rep else HC * HS)
    assert w.dtype == torch.bfloat16 and w.numel() == HC * HS and w.is_contiguous()
    assert qd.dtype == torch.int8 and qd.shape[1] == HC * HS and qd.is_contiguous()
    assert qd.shape[0] in (RANGO, 272) and sd.dtype == torch.float32
    assert sd.numel() >= qd.shape[0] and sd.is_contiguous()
    assert qu.dtype == torch.int8 and tuple(qu.shape) == (HC * HS, RANGO)
    assert qu.is_contiguous() and su.dtype == torch.float32 and su.numel() == HC * HS
    assert su.is_contiguous()
    for t in (h, w, qd, qu, su, sd):
        assert t.data_ptr() % 16 == 0
    C = 260 if qd.shape[0] >= 260 else RANGO
    if y is None:
        assert iny is None
        y = iny = hc_q4._cero(h.device)
        sy = si = 0
    else:
        assert y.dtype == torch.bfloat16 and y.shape == (T, HS) and y.stride(1) == 1
        assert y.stride(0) % 8 == 0 and y.data_ptr() % 16 == 0
        assert iny.dtype == torch.bfloat16 and iny.shape == (T, HC) and iny.stride(1) == 1
        assert iny.stride(0) > 0 or T == 1
        sy, si = y.stride(0), max(iny.stride(0), 1)
    sg_d, sg_u = signos_placa(h.device)
    dev = h.device
    ho = h.new_empty((T, HC * HS))
    xn = torch.empty_like(ho)
    xq = torch.empty((T, HC * HS), dtype=torch.int8, device=dev)
    ex = torch.empty((T, HC), dtype=torch.float32, device=dev)
    acc = torch.empty((T, HC, COL_PASO), dtype=torch.int32, device=dev)
    aq = torch.empty((T, RANGO), dtype=torch.int16, device=dev)
    ea = torch.empty(T, dtype=torch.float32, device=dev)
    ent = h.new_empty((T, HS))
    zi = h.new_empty((T, HC)) if C > RANGO else None
    p = [x.data_ptr() for x in (h, ho, xn, y, iny, w, qd, sg_d, xq, ex, acc, sd, qu, su, sg_u,
                                aq, ea, ent, zi if zi is not None else ent)]
    arg = _Arg81(*p, sy, si, qd.shape[0], C, T, int(rep), float(eps))
    if 0 in fases:
        kn.lanzar((HC * T, 1), [arg])
    if 1 in fases:
        kd.lanzar((TAREAS_DOWN81, 1), [arg], shared=SHARED_DOWN81)
    if 2 in fases and pro:
        ku.lanzar((BLOQUES_SK55, 1), [arg])
    elif 2 in fases:
        ka.lanzar((T, 1), [arg])
        kua.lanzar((BLOQUES_SK55, 1), [arg])
    return ho, xn, ent, zi


def lectura_a8_op_cuda(h, y, iny, w, wd, up, qd, sd, qu, su, eps):
    T = h.shape[0]
    rep = h.shape[1] == HS
    if 1 <= T <= FILAS_SK81 and _sk81_sirve[0]:
        ho, _, ent, zi = lectura_cuda81(h, y, iny, w, qd, sd, qu, su, eps, rep=rep)
    elif T == 1:
        ho, _, ent, zi = lectura_cuda80(h, y, iny, w, qd, sd, qu, su, eps, rep=rep)
    else:
        if rep:
            h = h.repeat(1, HC)
        ho, ent, zi = lectura_op_cuda(h, y, iny, w, wd, up, qd, sd, qu, su, eps)
        return ho, ent, zi
    return ho, ent, zi if zi is not None else h.new_empty((T, 0))


@torch.library.custom_op("idiotsavant::q4_hc_lectura_a8", mutates_args=())
def lectura_a8_op(
    h: torch.Tensor,
    y: torch.Tensor | None,
    iny: torch.Tensor | None,
    w: torch.Tensor,
    wd: torch.Tensor,
    up: torch.Tensor,
    qd: torch.Tensor,
    sd: torch.Tensor,
    qu: torch.Tensor,
    su: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """La lectura con VLLM_Q4_HC_A8=1: 1 a FILAS_SK81 filas por SK-81 (receta w8a8h16; con
    _sk81_sirve apagado, 1 fila por SK-80), el resto por el camino bf16 de hoy. h [T, 2048] es el repeat de la primera lectura, adentro: ho
    sale [T, 8192]."""
    return lectura_a8_op_cuda(h, y, iny, w, wd, up, qd, sd, qu, su, eps)


@lectura_a8_op.register_fake
def _lectura_a8_fake(h, y, iny, w, wd, up, qd, sd, qu, su, eps):
    T = h.shape[0]
    return (h.new_empty((T, HC * HS)), h.new_empty((T, HS)),
            h.new_empty((T, HC if wd.shape[0] >= 260 else 0)))


def lectura(hc, hidden_states, prev_block_output, prev_injection):
    """mix / combine_and_mix de un GatedResidual convertido (hc.hc_int8)."""
    lin = (hc.input_mix_weight_down_block_inject if hc.use_combine
           else hc.input_mix_weight_down)
    op = (torch.ops.idiotsavant.q4_hc_lectura_a8 if _a8[0]
          else torch.ops.idiotsavant.q4_hc_lectura_i8)
    ho, entrada, zi = op(
        hidden_states, prev_block_output, prev_injection, hc.hc_norm.weight, lin.weight,
        hc.input_mix_weight_up.weight, hc.hc_i8_qd, hc.hc_i8_sd, hc.hc_i8_qu,
        hc.hc_i8_su, float(hc.config.rms_norm_eps))
    if prev_block_output is None and hidden_states.shape[1] == HC * HS:
        ho = hidden_states
    return ho, entrada, zi if hc.use_combine else None


# ------------------------------------------------------------------ al cargar

def ruta_cache() -> "pathlib.Path":
    import pathlib

    from vllm import envs

    return pathlib.Path(envs.VLLM_CACHE_ROOT) / "idiotsavant" / "hc_int8"


def _de_cache(ruta, hue: str, wd: torch.Tensor) -> dict | None:
    """Los pesos convertidos guardados, si el archivo esta entero y es de esta huella y
    de esta forma; si no, None (y se rehace)."""
    if not ruta.exists():
        return None
    try:
        d = torch.load(ruta, map_location="cpu", weights_only=True)
    except Exception:
        return None
    R = wd.shape[0]
    formas = {"qd": ((R, HC * HS), torch.int8), "sd": ((R,), torch.float32),
              "qu": ((HC * HS, RANGO), torch.int8), "su": ((HC * HS,), torch.float32)}
    if d.get("huella") != hue or d.get("version") != VERSION:
        return None
    for k, (forma, tipo) in formas.items():
        t = d.get(k)
        if not isinstance(t, torch.Tensor) or tuple(t.shape) != forma or t.dtype != tipo:
            return None
    return {k: d[k] for k in formas}


def convertir_con_cache(wd: torch.Tensor, wu: torch.Tensor, carpeta=None):
    """(pesos w8fh en el dispositivo de wd, 'cache' o 'convertido'). La cache es un
    archivo por huella (bytes fuente + VERSION + semilla); se escribe a un temporal y se
    renombra (atomico; dos procesos con el mismo archivo escriben lo mismo)."""
    import os

    carpeta = ruta_cache() if carpeta is None else carpeta
    hue = huella(wd, wu)
    ruta = carpeta / f"{hue}.pt"
    d = _de_cache(ruta, hue, wd)
    origen = "cache"
    if d is None:
        origen = "convertido"
        d = {k: v.cpu() for k, v in convertir(wd, wu).items()}
        carpeta.mkdir(parents=True, exist_ok=True)
        tmp = ruta.with_name(f"{ruta.name}.{os.getpid()}.tmp")
        torch.save({**d, "huella": hue, "version": VERSION}, tmp)
        os.replace(tmp, ruta)
    return {k: v.to(wd.device).contiguous() for k, v in d.items()}, origen


def _rep_adentro(modelo: torch.nn.Module, log) -> None:
    """Con VLLM_Q4_HC_A8=1: si la capa 0 lee el residuo con la HC int8 y sin PLE antes,
    el modelo deja de hacer el repeat de los embeddings (hc_rep) y lo hace la lectura."""
    for m in modelo.modules():
        capas = getattr(m, "layers", None)
        if capas is None or not hasattr(m, "embed_input_ids") or not hasattr(m, "start_layer"):
            continue
        c0 = capas[0] if m.start_layer == 0 and len(capas) else None
        hc = getattr(c0, "attn_hyper_connection", None)
        if hc is not None and getattr(hc, "hc_int8", False) and getattr(c0, "ple", 1) is None:
            m.hc_rep = True
            log.info("[HC a8] el repeat de los embeddings va dentro de la primera lectura")
        else:
            log.info("[HC a8] el repeat de los embeddings queda afuera (la capa 0 no lee "
                     "por la HC int8 o tiene PLE)")


def al_cargar(modelo: torch.nn.Module, carpeta=None) -> None:
    """Con VLLM_Q4_HC_INT8=1, despues de cargar: cada GatedResidual que va por los
    kernels propios (hc_sk) suma sus pesos w8fh como buffers (hc_i8_qd, _sd, _qu, _su)
    y queda con hc_int8 = True. Los pesos bf16 quedan (las lecturas de mas de 1 fila)."""
    from vllm.logger import init_logger
    from vllm.models.qwen4_exp.nvidia.hyperconnection import GatedResidual

    log = init_logger(__name__)
    try:
        from vllm.config import get_current_vllm_config

        dbo = bool(getattr(get_current_vllm_config().parallel_config, "enable_dbo", False))
    except Exception:
        dbo = False
    from vllm import envs

    _a8[0] = bool(envs.VLLM_Q4_HC_A8)
    if dbo and _a8[0] and not _sk81_sirve[0]:
        raise ErrorHcA8("VLLM_Q4_HC_A8=1 no va con DBO: SK-80 pide una lectura a la vez por "
                        "placa y no hay otro camino con la receta w8a8h16")
    if dbo:
        _sin_sk55[0] = True
        log.warning("[HC int8] con DBO (dos microlotes en streams propios) la lectura de 1 "
                    "fila va por SK-53 + SK-54: SK-55 pide una lectura a la vez por placa")
    hcs = [m for m in modelo.modules() if isinstance(m, GatedResidual)]
    sin = [m for m in hcs if not getattr(m, "hc_sk", False)]
    if sin:
        log.warning("[HC int8] VLLM_Q4_HC_INT8=1: %d de %d GatedResidual no van por los "
                    "kernels propios (falta VLLM_Q4_HC_SK=1 o la forma): quedan en bf16",
                    len(sin), len(hcs))
    n = {"cache": 0, "convertido": 0}
    extra = 0
    for m in hcs:
        if not getattr(m, "hc_sk", False):
            continue
        lin = (m.input_mix_weight_down_block_inject if m.use_combine
               else m.input_mix_weight_down)
        pw, origen = convertir_con_cache(lin.weight.data, m.input_mix_weight_up.weight.data,
                                         carpeta)
        n[origen] += 1
        for k, v in pw.items():
            m.register_buffer(f"hc_i8_{k}", v, persistent=False)
            extra += v.numel() * v.element_size()
        m.hc_int8 = True
        dev = lin.weight.device
    if n["cache"] + n["convertido"] and dev.type == "cuda":
        # en vivo, antes de los grafos: kernel, ocupacion, contador, signos y fila de ceros
        from vllm.idiotsavant import hc_q4

        _sk55_placa(dev)
        if _a8[0] and _sk81_sirve[0]:
            _sk81_placa(dev)
        elif _a8[0]:
            _sk80_placa(dev)
        signos_placa(dev)
        hc_q4._cero(dev)
    if _a8[0]:
        _rep_adentro(modelo, log)
        log.info("[HC a8] %s", f"varias filas por SK-81 (1 a {FILAS_SK81}; mas por bf16)"
                 if _sk81_sirve[0] else
                 "varias filas por bf16 (SK-81 no le gana a SK-40bbf + cuBLAS)")
    if n["cache"] + n["convertido"]:
        try:
            from vllm.distributed import get_tensor_model_parallel_rank

            rango = get_tensor_model_parallel_rank()
        except Exception:
            rango = 0
        k = (_sk55.get((dev.index, ()), (None,))[0]
             if dev.type == "cuda" and not _sin_sk55[0] else None)
        uno = ("SK-81 (entrada int8, w8a8h16)" if _a8[0] and _sk81_sirve[0]
               else "SK-80 (entrada int8, w8a8h16)" if _a8[0]
               else "SK-55" if k is not None else "SK-53 + SK-54")
        log.info("[HC int8] rango %d: %d lecturas con pesos w8fh (%d de la cache %s, %d "
                 "convertidas); %.1f MiB mas por placa (los bf16 quedan para mas de 1 "
                 "fila); 1 fila por %s", rango, n["cache"] + n["convertido"], n["cache"],
                 ruta_cache() if carpeta is None else carpeta, n["convertido"],
                 extra / 2**20, uno)
