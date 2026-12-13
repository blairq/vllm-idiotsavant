"""Emulacion entera de sk47_qsa_escribir: la especificacion bit a bit del kernel.

sk47_qsa_escribir (vllm/idiotsavant/kernels/cuda/sk47_qsa_escribir.cu) escribe la KV
int8 de una capa QSA de Qwen4 y prepara la q del decode, en UN lanzamiento por capa.
Forma de una placa con TP=2: 1 cabeza KV y 8 cabezas Q de 256 por placa.

Por token, diez vectores de 256 (K, V y las 8 q), cada uno igual:

1. bf16 -> punto fijo por bloque: E = max(exponente) del vector (los subnormales
   cuentan con exponente 1, inf y nan con 254); x = (significando << 24) >> (E - e)
   (truncado; un elemento 2^-32 veces menor que el maximo queda en 0).
2. signos y Hadamard: u = H (s * x) en enteros (Sylvester, orden natural); exacto,
   |u| < 2^40. La normalizacion 1/16 de H/16 no toca los enteros: va en la escala.
3. int8 = round(127 |u| / umax), el medio lejos de cero, con el signo de u. El kernel
   lo saca bit a bit sin dividir (como sk42_had_q8); aca, floor((254|u| + umax) /
   (2 umax)), que es lo mismo (umax >= 1).
4. Escala real del vector: umax / 127 * 2^(E - 162). Por vector:
   - K: skf int16 lineal relativo a 2^ek de la capa: round(escala * 32767 / 2^ek),
     satura en 32767 (ek se fija una vez al arrancar, ver FORMATO_KV.md).
   - V: los bits de la escala como fp16 positivo (11 bits de significando, con
     subnormales; satura en 65504). No depende de ninguna referencia.
   - q: mqb = unidades de z del lector -> exponente en base 2 en Q8, por 2^16 (lo que
     sk44_emu.preparar_q llama mqb), en [1, 2^31 - 1].
   Las divisiones por 127 son por literal.

Escritura en el bloque de la KV (BLK bytes, una cabeza KV por placa):
    K int8 [BS][256] | V int8 [BS][256] | escalas int16 [BS][2] (skf, bits fp16 de V)
pagina y offset del slot con la multiplicacion magica de 64 bits (`magia64`); un slot
< 0 no escribe K/V (la q se escribe siempre).
"""

import numpy as np

QD = 256
HQ = 8
MQ = 1561327149
SEMILLA_SIGNOS = 126


def signos() -> np.ndarray:
    """Signos +-1 de la rotacion de q, K y V (los de sk44_emu.signos_defecto)."""
    return np.random.default_rng(SEMILLA_SIGNOS).integers(0, 2, QD).astype(
        np.int64) * 2 - 1


def mascara_signos() -> list[int]:
    """Los 8 enteros de 32 bits del fuente: bit d prendido = signo negativo."""
    s = signos()
    return [sum(1 << b for b in range(32) if s[32 * w + b] < 0) for w in range(8)]


def magia64(bs: int) -> int:
    """M con slot // bs == (slot * M) >> 64 para 0 <= slot < 2^64 / bs."""
    if bs < 2:
        raise ValueError("BS >= 2")
    return (1 << 64) // bs + 1


def pagina(slot: int, bs: int) -> tuple[int, int]:
    pag = (slot * magia64(bs)) >> 64
    return pag, slot - pag * bs


def fwht(x: np.ndarray) -> np.ndarray:
    """H x en enteros sobre el ultimo eje (Sylvester, orden natural)."""
    y = x.astype(np.int64)
    largo = 1
    n = y.shape[-1]
    while largo < n:
        y = y.reshape(*y.shape[:-1], n // (2 * largo), 2, largo)
        y = np.stack([y[..., 0, :] + y[..., 1, :], y[..., 0, :] - y[..., 1, :]], -2)
        y = y.reshape(*y.shape[:-3], n)
        largo *= 2
    return y


def bloque_fijo(bits: np.ndarray):
    """bf16 (bits) [..., 256] -> (x int64 con signo, E por vector)."""
    b = bits.astype(np.int64)
    e = np.minimum((b >> 7) & 255, 254)
    sig = np.where(e > 0, 128 | (b & 127), b & 127)
    ex = np.maximum(e, 1)
    E = ex.max(-1)
    dsh = np.minimum(E[..., None] - ex, 63)
    mag = np.where(dsh >= 40, 0, (sig << 24) >> dsh)
    return np.where((b >> 15) & 1, -mag, mag), E


def rotar_int8(bits: np.ndarray):
    """(q int8, umax, E) de vectores bf16 [..., 256]: pasos 1 a 3."""
    x, E = bloque_fijo(bits)
    u = fwht(x * signos())
    a = np.abs(u)
    umax = a.max(-1)
    um1 = np.maximum(umax, 1)[..., None]
    q = (254 * a + um1) // (2 * um1)
    return np.where(u < 0, -q, q).astype(np.int8), umax, E


def escala_k(umax, E, ek):
    """skf int16: round(umax * 32767 / 127 * 2^(E - 162 - ek)), satura en 32767."""
    out = np.empty(np.shape(umax), np.int64)
    for i, (u, e) in enumerate(zip(np.ravel(umax), np.ravel(E))):
        r = (int(u) * 32767 << 8) // 127
        s2 = 170 + ek - int(e)
        if s2 < 0:
            v = 32767 if r else 0
        elif s2 == 0:
            v = r
        elif s2 >= 64:
            v = 0
        else:
            v = (r + (1 << (s2 - 1))) >> s2
        out.flat[i] = min(v, 32767)
    return out


def escala_v(umax, E):
    """Bits fp16 de umax / 127 * 2^(E - 162): medio punto, subnormales, satura."""
    out = np.empty(np.shape(umax), np.int64)
    for i, (u, e) in enumerate(zip(np.ravel(umax), np.ravel(E))):
        r = (int(u) << 8) // 127
        if r == 0:
            out.flat[i] = 0
            continue
        p = r.bit_length() - 1
        e16 = p + int(e) - 170 + 15
        if e16 >= 1:
            sh = p - 10
            mant = r << -sh if sh <= 0 else (r + (1 << (sh - 1))) >> sh
            sube = mant >> 11
            e16 += sube
            mant >>= sube
            v = 0x7BFF if e16 >= 31 else (e16 << 10) | (mant & 1023)
        else:
            sh = max(146 - int(e), 1)  # valor / 2^-24 = r * 2^(E - 146); sh >= 22
            v = 0 if sh >= 64 else (r + (1 << (sh - 1))) >> sh
        out.flat[i] = v
    return out


def escala_q(umax, E, ek):
    """mqb int32: umax * MQ * 2^(E + ek - 181) truncado, en [1, 2^31 - 1]."""
    out = np.empty(np.shape(umax), np.int64)
    tope = (1 << 31) - 1
    for i, (u, e) in enumerate(zip(np.ravel(umax), np.ravel(E))):
        u = int(u)
        dsh = max(u.bit_length() - 32, 0)
        sh = 181 - int(e) - ek - dsh
        p = (u >> dsh) * MQ
        if sh < 0:
            v = tope if p else 0
        else:
            v = 0 if sh >= 64 else p >> sh
        out.flat[i] = min(max(v, 1), tope)
    return out


def sk47_emu(q, k, v, slots, ek, pool, bs, blk):
    """Escribe la KV en `pool` (int8 plano, se modifica) y devuelve (q8, mqb).

    Args:
        q: bits bf16 uint16 [T, 8, 256], q despues de q_norm y RoPE.
        k, v: bits bf16 uint16 [T, 256], la cabeza KV de la placa.
        slots: int64 [T], slot de cada token; < 0 no escribe K/V.
        ek: referencia 2^ek de la escala de K de la capa.
        pool: int8, bloques fisicos de `blk` bytes.
        bs: tokens por bloque.
        blk: bytes por bloque (>= bs * 516, multiplo de 16).
    Returns:
        q8 int8 [T, 8, 256] y mqb int32 [T, 8].
    """
    pool = pool.view(np.int8).reshape(-1)
    q8, uq, Eq = rotar_int8(q)
    mqb = escala_q(uq, Eq, ek)
    k8, uk, Ek = rotar_int8(k)
    v8, uv, Ev = rotar_int8(v)
    skf = escala_k(uk, Ek, ek)
    svf = escala_v(uv, Ev)
    koff = bs * QD
    for t, sl in enumerate(np.asarray(slots, np.int64).tolist()):
        if sl < 0:
            continue
        pag, o = pagina(sl, bs)
        base = pag * blk
        pool[base + o * QD: base + (o + 1) * QD] = k8[t]
        pool[base + koff + o * QD: base + koff + (o + 1) * QD] = v8[t]
        esc = np.array([skf[t], svf[t]], "<u2").view(np.int8)
        pool[base + 2 * koff + 4 * o: base + 2 * koff + 4 * o + 4] = esc
    return q8, mqb.astype(np.int32)


def a_bf16(x) -> np.ndarray:
    """float -> bits bf16 (redondeo al par, como torch)."""
    import torch

    t = torch.as_tensor(np.asarray(x, np.float32)).bfloat16()
    return t.view(torch.int16).numpy().view(np.uint16)


def decuantizar_kv(pool, slots, ek, bs, blk):
    """K y V en float64 en la base rotada, desde el pool: [n, 256] cada una."""
    pool = pool.view(np.int8).reshape(-1)
    koff = bs * QD
    ks, vs = [], []
    for sl in np.asarray(slots, np.int64).tolist():
        pag, o = pagina(sl, bs)
        base = pag * blk
        k8 = pool[base + o * QD: base + (o + 1) * QD].astype(np.float64)
        v8 = pool[base + koff + o * QD: base + koff + (o + 1) * QD].astype(np.float64)
        e = pool[base + 2 * koff + 4 * o: base + 2 * koff + 4 * o + 4]
        skf, svb = np.ascontiguousarray(e).view("<u2").astype(np.int64)
        ks.append(k8 * (skf * 2.0**ek / 32767))
        vs.append(v8 * float(np.array(svb, np.uint16).view(np.float16)))
    return np.array(ks), np.array(vs)
