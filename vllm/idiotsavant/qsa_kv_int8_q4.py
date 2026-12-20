# SPDX-License-Identifier: Apache-2.0
"""KV int8 de la QSA de Qwen4 (``VLLM_Q4_KV_INT8=1``): lanzamientos y datos de arranque.

Formato y kernels en docs/idiotsavant/qwen4/FORMATO_KV.md. Por capa QSA y paso:

- ``escribir``: sk47_qsa_escribir, un lanzamiento: K y V del lote al caché int8
  (516 B por token y cabeza KV) y la q rotada en int8 con su ``mqb`` para el lector.
- ``atender``: sk46_qsa_partes (sk45 partido en P piezas por token; mismos bits para
  cualquier P). Con pocos tokens, dos lanzamientos (maximos por pieza y pasada B con
  la union entera); desde ``sms // 2`` tokens, P = 1 y un solo lanzamiento.
- ``atender_prefill`` (con ``VLLM_Q4_QSA_PREFILL_SK=1``, solo cuando sk46 iria con
  P = 1): sk57_qsa_causal en las filas con pos <= 2050 (el indexador elige todo lo
  anterior: 4 tokens por bloque, cada tile de KV una vez) y sk58_qsa_prefill (sk46 con
  las direcciones resueltas al principio y dos bloques por SM) en las otras. Mismos bits
  que ``atender``.

Lo que se calcula una vez y no por paso:

- ``ek`` de cada capa, de los pesos de su ``k_norm`` (``ek_de_knorm``), guardado en
  disco con clave = sha256(pesos + version del formato) y validado al releerlo
  (``ek_capa``).
- Los multiplicadores magicos de BS (``magias``), al ligar el caché.
- Los espacios de trabajo (q8, mqb, maximos por pieza, sumas y contadores), una vez por
  placa; las sumas y contadores quedan en cero despues de cada lanzamiento.

Solo lo usa el modelo qwen4_exp (models/qwen4_exp/nvidia/qsa_kv_int8.py). No lo toca el
27B.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
import threading

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

FORMATO_QSA_KV = "sk47-v1"
"""K y V rotadas H256 (semilla 126), int8 por token y cabeza, skf int16 relativa a
2^ek de la k_norm, escala de V en bits fp16; bloque K [BS][256] | V [BS][256] |
esc [BS][2]."""
BYTES_TOKEN = 516
QD, G = 256, 8
NIDX = 2051
TK, NT = 64, 33
SHARED_LECTOR = 73744
POS_MAX = 1 << 20
CAUSAL_MAX = NIDX - 1
"""Hasta esta posicion el indexador elige todo lo anterior (VLLM_Q4_QSA_PREFILL_SK)."""
NTB_CAUSAL = 4
SHARED_CAUSAL = 79968
SHARED_PREFILL = 95136
BS_MAX_PREFILL = 4096
NB_MAX_PREFILL = 1 << 19
MARGEN_EK = 1 + 2.0**-6
"""Holgura de la cota de ek por el redondeo bf16 de la k normalizada."""

_lock = threading.Lock()
_kernels: dict[str, object] = {}
_espacios: dict[tuple[int, int], dict] = {}


def _kernel(nombre: str):
    with _lock:
        if nombre not in _kernels:
            from vllm.idiotsavant.kernels.ptx_lab import Kernel

            if nombre == "escritor":
                _kernels[nombre] = Kernel(
                    "sk47_qsa_escribir.cu", "sk47_qsa_escribir", warps=10
                )
            elif nombre == "causal":
                _kernels[nombre] = Kernel(
                    "sk57_qsa_causal.cu", "sk57_qsa_causal", warps=4 * NTB_CAUSAL
                )
            elif nombre == "prefill":
                _kernels[nombre] = Kernel(
                    "sk58_qsa_prefill.cu", "sk58_qsa_prefill", warps=4
                )
            elif nombre == "prefill_sig":
                _kernels[nombre] = Kernel(
                    "sk58_qsa_prefill.cu", "sk58_qsa_prefill_sig",
                    defs=["-DCON_SIG=1"], warps=4,
                )
            elif nombre == "lector_sig":
                _kernels[nombre] = Kernel(
                    "sk46_qsa_partes.cu", "sk46_qsa_partes_sig",
                    defs=["-DCON_SIG=1"], warps=4,
                )
            else:
                _kernels[nombre] = Kernel(
                    "sk46_qsa_partes.cu", "sk46_qsa_partes", warps=4
                )
        return _kernels[nombre]


def elegir_piezas(tokens: int, sms: int) -> tuple[int, int]:
    """(TP, P): tiles por pieza y piezas por token.

    Tantas piezas como entren con un bloque por SM (la shared del lector deja uno):
    P0 = clamp(sms // tokens, 1, 33), TP = ceil(33 / P0), P = ceil(33 / TP). Con
    P = 1 el lector es un lanzamiento (sk45 tal cual). El resultado no depende de P
    (union entera), solo el tiempo.
    """
    if tokens < 1 or sms < 1:
        raise ValueError("tokens y sms >= 1")
    p0 = max(1, min(NT, sms // tokens))
    tp = -(-NT // p0)
    return tp, -(-NT // tp)


def tokens_partidos(sms: int) -> int:
    """El mayor T con P > 1: hasta ahi hacen falta las sumas por token."""
    return max(1, sms // 2)


def ek_de_knorm(peso: torch.Tensor) -> int:
    """ek de la capa desde ``k_norm.weight`` (GemmaRMSNorm: factor 1 + gamma).

    ||k||_2 <= 16 max|1 + gamma| y H/16 es ortonormal, asi que la escala de K rotada
    (max|y| / 127) no pasa de 16 max|1 + gamma| / 127; ek = ceil(log2(cota * MARGEN_EK))
    y skf = round(escala 32767 / 2^ek) no satura.
    """
    g = peso.detach().float().cpu()
    if g.ndim != 1 or g.numel() != QD or not torch.isfinite(g).all():
        raise ValueError(f"k_norm.weight inesperado: {tuple(g.shape)}")
    cota = 16.0 * float((1.0 + g).abs().max()) / 127.0 * MARGEN_EK
    if cota <= 0:
        raise ValueError("k_norm con 1 + gamma = 0 en todas las dims")
    return math.ceil(math.log2(cota))


def spec_int8(spec):
    """El spec de la KV principal de la QSA en int8: mismo bloque, 516 B por token.

    Convierte solo un ``FullAttentionSpec`` exacto, bf16, de 1 cabeza KV de 256 (el de
    la QSA de una placa con TP=2 y el de un token que arma la alineacion de la hibrida);
    cualquier otro spec vuelve igual, y uno ya convertido tambien.
    """
    from dataclasses import replace

    from vllm.v1.kv_cache_interface import FullAttentionSpec

    if (
        type(spec) is FullAttentionSpec
        and spec.dtype == torch.bfloat16
        and spec.num_kv_heads == 1
        and spec.head_size == QD
        and spec.head_size_v == QD
        and spec.num_head_slots is None
        and spec.state_content_bytes is None
        and spec.page_size_padded is None
        and spec.tokens_per_state == 1
    ):
        return replace(spec, dtype=torch.int8, state_content_bytes=BYTES_TOKEN)
    return spec


def _dir_cache() -> pathlib.Path:
    d = pathlib.Path(
        os.environ.get(
            "VLLM_Q4_KV_INT8_CACHE",
            os.path.expanduser("~/.cache/vllm/idiotsavant/qsa_kv_int8"),
        )
    )
    d.mkdir(parents=True, exist_ok=True)
    return d


def clave_ek(peso: torch.Tensor) -> str:
    g = peso.detach().cpu().contiguous()
    h = hashlib.sha256()
    h.update(FORMATO_QSA_KV.encode())
    h.update(str(g.dtype).encode())
    h.update(g.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def ek_capa(peso: torch.Tensor, directorio: pathlib.Path | None = None):
    """(ek, origen): del disco si la clave y el contenido validan, si no lo calcula y lo
    guarda. Se valida: clave (sha256 de pesos + formato) en el nombre y dentro, formato,
    y que el ek guardado sea el de la cuenta (es barata; un archivo que no coincide se
    reescribe y se avisa)."""
    d = directorio or _dir_cache()
    clave = clave_ek(peso)
    ruta = d / f"ek-{clave[:32]}.json"
    ek = ek_de_knorm(peso)
    if ruta.is_file():
        try:
            dato = json.loads(ruta.read_text())
        except ValueError:
            dato = {}
        if (
            dato.get("clave") == clave
            and dato.get("formato") == FORMATO_QSA_KV
            and dato.get("ek") == ek
        ):
            return ek, "disco"
        logger.warning("[Q4 KV int8] %s no valida: se reescribe", ruta)
    tmp = ruta.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps({"clave": clave, "formato": FORMATO_QSA_KV, "ek": ek}))
    tmp.replace(ruta)
    return ek, "calculado"


def magias(bs: int) -> tuple[int, int]:
    """(MBS, M64): pagina = (pos * MBS) >> 32 en el lector (pos < 2^20, comprobado) y
    (slot * M64) >> 64 en el escritor."""
    if bs < 2:
        raise ValueError("BS >= 2")
    mbs = (1 << 32) // bs + 1
    pos = torch.arange(POS_MAX, dtype=torch.int64)
    if mbs >= 1 << 32 or not torch.equal((pos * mbs) >> 32, pos // bs):
        raise ValueError(f"sin multiplicador magico de 32 bits para BS={bs}")
    return mbs, (1 << 64) // bs + 1


def espacio(device: torch.device, max_tokens: int) -> dict:
    """Buferes compartidos por las capas QSA de la placa (corren en orden)."""
    clave = (device.index or 0, max_tokens)
    with _lock:
        if clave not in _espacios:
            sms = torch.cuda.get_device_properties(device).multi_processor_count
            tp = tokens_partidos(sms)
            _espacios[clave] = {
                "q8": torch.empty((max_tokens, G, QD), dtype=torch.int8, device=device),
                "mqb": torch.empty((max_tokens, G), dtype=torch.int32, device=device),
                "mx": torch.empty((tp, NT, 16), dtype=torch.int32, device=device),
                "acc": torch.zeros((tp, G * QD + G), dtype=torch.int64, device=device),
                "cont": torch.zeros(tp, dtype=torch.int32, device=device),
                "sms": sms,
            }
        return _espacios[clave]


def bloque(kv_cache: torch.Tensor) -> tuple[int, int, int]:
    """(BS, BLK, NB) de la vista [NB, 1, BS, 516] int8 del caché de la capa."""
    if (
        kv_cache.dtype != torch.int8
        or kv_cache.ndim != 4
        or kv_cache.shape[1] != 1
        or kv_cache.shape[3] != BYTES_TOKEN
    ):
        raise ValueError(f"caché KV int8 inesperado: {tuple(kv_cache.shape)}")
    nb, _, bs, _ = kv_cache.shape
    blk = kv_cache.stride(0)
    if blk < bs * BYTES_TOKEN or blk % 16 or kv_cache.data_ptr() % 16:
        raise ValueError(f"bloque KV int8 desalineado: BLK={blk}, BS={bs}")
    if kv_cache.stride(2) != BYTES_TOKEN or kv_cache.stride(3) != 1:
        raise ValueError("la pagina KV int8 no es densa")
    return bs, blk, nb


def escribir(q, k, v, slot, kv_cache, ek, esp, m64):
    """sk47: K y V de los tokens de ``slot`` al caché, q8 y mqb de las mismas filas."""
    t = slot.shape[0]
    if t == 0:
        return
    for x in (q, k, v):
        if x.dtype != torch.bfloat16 or x.stride(-1) != 1 or x.stride(-2) != QD:
            raise ValueError("q, k, v bf16 [T, cabezas, 256] con cabezas contiguas")
    if q.shape[1:] != (G, QD) or k.shape[1:] != (1, QD) or v.shape[1:] != (1, QD):
        raise ValueError("forma de una placa con TP=2: 8 cabezas Q y 1 KV")
    if slot.dtype != torch.int64 or slot.stride(0) != 1:
        raise ValueError("slot_mapping int64 contiguo")
    bs, blk, _ = bloque(kv_cache)
    _kernel("escritor").lanzar(
        (t, 1),
        [q, k, v, slot, kv_cache, esp["q8"], esp["mqb"], q.stride(0), k.stride(0),
         v.stride(0), ek, bs, _u64(m64), blk],
    )


def atender(t, kv_cache, idx, t2r, bt, out, esp, mbs):
    """sk46 sobre las primeras ``t`` filas de q8/mqb: bits bf16 a ``out[:t]``."""
    if t == 0:
        return
    if idx.dtype != torch.int32 or idx.shape[1] != NIDX or idx.stride() != (NIDX, 1):
        raise ValueError("topk int32 [T, 2051]")
    if t2r.dtype != torch.int32 or bt.dtype != torch.int32:
        raise ValueError("token_to_req y block_table int32")
    if bt.stride(1) != 1 or bt.stride(0) != bt.shape[1]:
        raise ValueError("block_table con filas contiguas")
    if out.dtype != torch.bfloat16 or not out[:t].is_contiguous():
        raise ValueError("salida bf16 [T, 8, 256] contigua")
    bs, blk, nb = bloque(kv_cache)
    tp, p = elegir_piezas(t, esp["sms"])
    if p > 1 and t > esp["mx"].shape[0]:
        raise RuntimeError(f"{t} tokens partidos y espacio para {esp['mx'].shape[0]}")
    args = [esp["q8"], esp["mqb"], kv_cache, idx, t2r, bt, out, esp["mx"],
            esp["acc"], esp["cont"], bs, mbs, blk, bt.shape[1], bt.shape[0], nb, tp, p]
    k = _kernel("lector")
    if p > 1:
        k.lanzar((t, p), [*args, 0], shared=SHARED_LECTOR)
    k.lanzar((t, p), [*args, 1], shared=SHARED_LECTOR)


def atender_sig(t, kv_cache, idx, t2r, bt, gate, signos_bits, q_out, esc_out, gscale, esp, mbs):
    """sk46_qsa_partes_sig: fusiona sk46 fase 1 + sk61bf (sigmoide + H2048 + Q8) en 1 lanzamiento.
    Bit-exact contra atender() + sk61bf_sig_had_q8(); +13.3..13.7% en T=1..8."""
    if t == 0:
        return
    bs, blk, nb = bloque(kv_cache)
    tp, p = elegir_piezas(t, esp["sms"])
    args = [esp["q8"], esp["mqb"], kv_cache, idx, t2r, bt, esp["q8"], esp["mx"],
            esp["acc"], esp["cont"], bs, mbs, blk, bt.shape[1], bt.shape[0], nb, tp, p]
    if p > 1:
        _kernel("lector").lanzar((t, p), [*args, 0], shared=SHARED_LECTOR)
    _kernel("lector_sig").lanzar(
        (t, p), [*args, 1, gate, signos_bits, q_out, esc_out, gscale, gate.stride(0)],
        shared=SHARED_LECTOR,
    )


def usa_prefill(t: int, esp: dict) -> bool:
    """Con VLLM_Q4_QSA_PREFILL_SK, el prefill (P = 1 en sk46) va por sk57 y sk58; el
    decode y la verificacion corta (P > 1) siguen por sk46."""
    return t > tokens_partidos(esp["sms"])


def causales_al_menos(t: int, max_seq_len: int) -> int:
    """Cota de abajo de las filas con pos <= CAUSAL_MAX en un trozo de ``t`` tokens
    cuyas secuencias terminan a lo sumo en ``max_seq_len`` (exacta con un pedido: el
    trozo son las posiciones max_seq_len - t .. max_seq_len - 1)."""
    return max(0, min(t, CAUSAL_MAX + 1 - (max_seq_len - t)))


def corte_causales() -> int:
    """VLLM_Q4_QSA_PREFILL_CORTE: con menos filas causales que esto (y lista), sk58
    atiende todas y sk57 no se lanza. 228 por defecto: el cruce lineal entre los dos
    tramos medidos (3 causales: sk58 sola -139 us; 1.027: sk57 + sk58 -495 us)."""
    import vllm.envs as envs

    return envs.VLLM_Q4_QSA_PREFILL_CORTE


def atender_prefill(t, kv_cache, idx, t2r, bt, pos, out, esp, mbs, lista=True,
                    causales: int | None = None, corte: int | None = None):
    """sk57 en las filas con pos <= CAUSAL_MAX y, con ``lista``, sk58 en las otras.

    ``lista=False`` solo si ninguna fila pasa CAUSAL_MAX (``max_seq_len`` <= NIDX): el
    indexador no eligio nada e ``idx`` no se lee. Con ``lista`` y ``causales`` (cota de
    abajo, ``causales_al_menos``) menor que ``corte`` (``corte_causales``), sk58
    atiende todas las filas con su lista (``causal_max`` = -1; la del indexador en una
    fila causal es 0..pos) y las de pos < 0 quedan en cero como con sk57. Medido (T =
    2048, frio): con 3 causales sk58 sola gana 139 us; con 1.027, sk57 + sk58 gana
    495 us; el cruce lineal es ~228 (ESTADO). Mismos bits que
    ``atender`` en los dos caminos.
    """
    if t == 0:
        return
    if lista and (idx.dtype != torch.int32 or idx.shape[1] != NIDX
                  or idx.stride() != (NIDX, 1)):
        raise ValueError("topk int32 [T, 2051]")
    if t2r.dtype != torch.int32 or bt.dtype != torch.int32:
        raise ValueError("token_to_req y block_table int32")
    if pos.dtype != torch.int64 or pos.shape[0] < t or pos.stride(0) != 1:
        raise ValueError("posiciones int64 [T] contiguas")
    if bt.stride(1) != 1 or bt.stride(0) != bt.shape[1]:
        raise ValueError("block_table con filas contiguas")
    if out.dtype != torch.bfloat16 or not out[:t].is_contiguous():
        raise ValueError("salida bf16 [T, 8, 256] contigua")
    bs, blk, nb = bloque(kv_cache)
    comunes = [bs, mbs, blk, bt.shape[1], bt.shape[0], nb]
    corte = corte_causales() if corte is None else corte
    solo58 = lista and causales is not None and causales < corte
    if solo58:
        if bs > BS_MAX_PREFILL or nb >= NB_MAX_PREFILL:
            raise RuntimeError(f"sk58: BS {bs} o {nb} bloques fuera de su tabla")
        _kernel("prefill").lanzar(
            (t, 1),
            [esp["q8"], esp["mqb"], kv_cache, idx, t2r, bt, pos, out, *comunes, -1],
            shared=SHARED_PREFILL)
        o = out[:t]
        o.masked_fill_((pos[:t] < 0).view(-1, 1, 1), 0)
        return
    _kernel("causal").lanzar(
        (-(-t // NTB_CAUSAL), 1),
        [esp["q8"], esp["mqb"], kv_cache, pos, t2r, bt, out, t, *comunes],
        shared=SHARED_CAUSAL)
    if not lista:
        return
    if bs > BS_MAX_PREFILL or nb >= NB_MAX_PREFILL:
        raise RuntimeError(f"sk58: BS {bs} o {nb} bloques fuera de su tabla")
    _kernel("prefill").lanzar(
        (t, 1),
        [esp["q8"], esp["mqb"], kv_cache, idx, t2r, bt, pos, out, *comunes,
         CAUSAL_MAX],
        shared=SHARED_PREFILL)


def atender_prefill_sig(t, kv_cache, idx, t2r, bt, pos, gate, signos, signos_bits,
                        q_out, esc_out, gscale, esp, mbs, *, lista=True,
                        causales=None, corte=None):
    """Fusión #4 (prefill QSA): cuando solo corre sk58 (pos > 2050, todo chunk largo
    despues de los primeros 2048 tokens), escribe directo (q_out, esc_out) sin buffer
    tmp_out ni lanzamiento sk61bf. En filas causales/mixtas usa sk57+sk58 y sk61bf
    directo a (q_out, esc_out) sin copias extra."""
    if t == 0:
        return
    bs, blk, nb = bloque(kv_cache)
    corte = corte_causales() if corte is None else corte
    solo58 = lista and causales is not None and causales < corte
    if solo58:
        if bs > BS_MAX_PREFILL or nb >= NB_MAX_PREFILL:
            raise RuntimeError(f"sk58_sig: BS {bs} o {nb} bloques fuera de su tabla")
        comunes = [bs, mbs, blk, bt.shape[1], bt.shape[0], nb]
        _kernel("prefill_sig").lanzar(
            (t, 1),
            [esp["q8"], esp["mqb"], kv_cache, idx, t2r, bt, pos,
             gate, gate.stride(0), signos_bits, q_out, esc_out, gscale,
             *comunes, -1],
            shared=SHARED_PREFILL)
        neg = (pos[:t] < 0).view(-1, 1)
        q_out[:t].masked_fill_(neg, 0)
        esc_out[:t].masked_fill_(neg, 0)
        return
    tmp_out = torch.empty((t, 8, QD), dtype=gate.dtype, device=gate.device)
    atender_prefill(t, kv_cache, idx, t2r, bt, pos, tmp_out, esp, mbs,
                    lista=lista, causales=causales, corte=corte)
    from vllm.idiotsavant import a8_q4

    a8_q4._kernel("sk61bf_sig_had_q8.cu", "sk61bf_sig_had_q8", 8,
                  defs=("-DSIGNOS_BITS=1",)).lanzar(
        (t, 1),
        [tmp_out.view(t, -1), gate, signos_bits, q_out, esc_out, gscale,
         8 * QD, gate.stride(0)],
    )


def _u64(x: int):
    import ctypes

    return ctypes.c_uint64(x)
