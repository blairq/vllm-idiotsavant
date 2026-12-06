"""Emulacion entera de sk45_qsa_decode: la especificacion bit a bit del kernel.

sk45_qsa_decode (vllm/idiotsavant/kernels/cuda/sk45_qsa_decode.cu) es el sucesor de
sk44 para Qwen4 con TP=2 (1 cabeza KV y 8 Q por placa), sobre la KV que escribe
sk47_qsa_escribir (formato en docs/idiotsavant/qwen4_looped/FORMATO_KV.md). Igual que
sk44 en las direcciones, Q.K, el maximo exacto en dos pasadas y el recorrido de la
lista; cambia lo que el estudio sk45_estudio.py midio sobre activaciones reales:

- Peso del softmax de 23 bits: w = (TAB[f] + 2^(n-1)) >> n con t = 256 n + f el
  exponente en base 2 en Q8, TAB[f] = round(WCAP * 2^(-f/256)) (literal en el fuente),
  WCAP = 127 * 2^16, y 0 desde 24 octavas. El peso Q15 truncado de sk44 sesgaba los
  pesos chicos (es la mayor perdida de sk44 en las capas 3 y 39).
- Escala de V en bits fp16, sin referencia de capa, y producto peso x escala con un
  desplazamiento POR FILA: XM = el mayor exponente de la escala de V entre las keys
  validas del token (se junta en la pasada A, junto con el maximo de z), y
  wp = (w * sig + 2^(sh-1)) >> sh con sh = XM - ex + 11, en tres planos s8 (24 bits).
  El desplazamiento fijo de sk44 dejaba ~9 bits al peso en la capa 19 (su 5,7x).
- V rotada: la salida se des-rota en el epilogo con una Hadamard entera sobre O
  (int64, exacta) y los signos, antes de pasar a bf16.
- Suma de pesos en 64 bits; 1/S con el mismo Newton de sk44 sobre los 32 bits altos.
- Sin dcap: t se recorta despues del producto en 64 bits (da lo mismo que sk44).
- Salida en bf16 (lo que consume la compuerta), medio punto, sin subnormales.

Bloque fisico (BLK bytes, una cabeza KV):
    K int8 [BS][256] | V int8 [BS][256] | escalas uint16 [BS][2] (skf, bits fp16 de V)
"""

import decimal

import numpy as np

QD, G = 256, 8
NIDX = 2051
ZSH = 13
WCAP = 127 << 16
OCT = 24
TMAX = OCT * 256
MINIT = -(1 << 30)
REC_C1, REC_C2 = 3031741621, 2021161081
POS_MAX = 1 << 20
BYTES_TOKEN = 520
M64 = (1 << 64) - 1


def _tabla() -> np.ndarray:
    decimal.getcontext().prec = 60
    ln2 = decimal.Decimal(2).ln()
    t = []
    for f in range(256):
        x = decimal.Decimal(WCAP) * (-(ln2 * f) / 256).exp()
        t.append(int((x + decimal.Decimal("0.5")).to_integral_value(
            rounding=decimal.ROUND_FLOOR)))
    return np.array(t, np.int64)


TAB = _tabla()


def magia_bs(bs: int) -> int:
    """m con tok // bs == (tok * m) >> 32 para 0 <= tok < POS_MAX (se comprueba)."""
    m = (1 << 32) // bs + 1
    tok = np.arange(POS_MAX, dtype=np.int64)
    if bs < 2 or m >= 1 << 32 or not np.array_equal((tok * m) >> 32, tok // bs):
        raise ValueError(f"sin multiplicador magico de 32 bits para BS={bs}")
    return m


def signos() -> np.ndarray:
    return np.random.default_rng(126).integers(0, 2, QD).astype(np.int64) * 2 - 1


def reciproco_q30(sn: int) -> int:
    """~2^62 / sn para sn en [2^31, 2^32) (el de sk44)."""
    y = REC_C1 - ((REC_C2 * sn) >> 32)
    for _ in range(3):
        e = (1 << 31) - ((sn * y) >> 32)
        y = ((y * e) >> 30) & 0xFFFFFFFF
    return y


def a_bf16(a: int, e0: int, neg: bool) -> int:
    """a * 2^e0 (a < 2^63) -> bits bf16: medio punto, satura, sin subnormales."""
    if a == 0:
        return 0
    p = a.bit_length() - 1
    sh = p - 7
    mant = (a + (1 << (sh - 1))) >> sh
    sube = mant >> 8
    e = p + e0 + 127 + sube
    mant >>= sube
    r = 0x7F7F if e >= 255 else (0 if e <= 0 else (e << 7) | (mant & 127))
    return r | (int(neg) << 15)


def fwht(x: np.ndarray) -> np.ndarray:
    y = x.astype(np.int64)
    largo = 1
    while largo < QD:
        y = y.reshape(*y.shape[:-1], QD // (2 * largo), 2, largo)
        y = np.stack([y[..., 0, :] + y[..., 1, :], y[..., 0, :] - y[..., 1, :]], -2)
        y = y.reshape(*y.shape[:-3], QD)
        largo *= 2
    return y


def _direcciones(tok, pedido, bt, bs, blk, nb, mbs):
    nreq, bts = bt.shape
    tok = tok.astype(np.int64)
    toks = np.maximum(tok, 0)
    pag = (toks * mbs) >> 32
    off = toks - pag * bs
    pb = bt[min(max(int(pedido), 0), nreq - 1), np.minimum(pag, bts - 1)]
    pb = pb.astype(np.int64)
    val = (tok >= 0) & (0 <= pedido < nreq) & (pag < bts) & (off >= 0) & (off < bs)
    val &= (pb >= 0) & (pb < nb)
    return val, np.where(val, pb * blk, 0), np.where(val, off, 0)


def _juntar(pool, val, base, off, bs):
    """K y V int8 [n, 256] y escalas (skf, bits de V); ceros sin key."""
    koff = bs * QD
    d = np.arange(QD)
    ini = base + off * QD
    k = np.where(val[:, None], pool[ini[:, None] + d], 0).astype(np.int64)
    v = np.where(val[:, None], pool[ini[:, None] + koff + d], 0).astype(np.int64)
    e = base + 2 * koff + off * 4
    esc = np.where(val[:, None], pool[e[:, None] + np.arange(4)], 0).astype(np.int8)
    esc = np.ascontiguousarray(esc).view("<u2").astype(np.int64)
    return k, v, esc[:, 0], esc[:, 1]


def pesos(q8, mq, k, skf, val):
    """(z, w) de las 8 filas contra las keys: z de sk44 y peso de 23 bits."""
    acc = q8.astype(np.int64) @ k.T
    if np.abs(acc).max(initial=0) >= 1 << 31:
        raise OverflowError("Q.K no entra en int32")
    z = np.where(val[None], (acc * skf[None]) >> ZSH, MINIT)
    m = z.max(1)
    t = np.clip(((m[:, None] - z) * mq[:, None] + 32768) >> 16, 0, TMAX)
    n, f = t >> 8, t & 255
    nn = np.minimum(n, 62)
    w = (TAB[f] + ((1 << nn) >> 1)) >> nn
    return z, np.where(val[None] & (n < OCT), w, 0)


def _atencion(q8, mq, k, v, skf, svb, val):
    """Las 8 filas de un token: bits bf16 [8, 256]."""
    _, w = pesos(q8, mq, k, skf, val)
    s = w.sum(1)
    e = svb >> 10
    sig = np.where(e > 0, 1024 | (svb & 1023), svb & 1023)
    ex = np.where(val, np.maximum(e, 1), 0)
    xm = int(ex.max(initial=0))
    sh = np.minimum(xm - ex + 11, 63)
    wp = (w * sig[None] + (1 << (sh[None] - 1))) >> sh[None]
    hi = (wp + 0x8080) >> 16
    if hi.max(initial=0) > 127 or wp.min(initial=0) < 0:
        raise OverflowError("wp no entra en tres planos s8")
    o = wp @ v
    if np.abs(o).max(initial=0) >= 1 << 42:
        raise OverflowError("O fuera de la cota")
    u = fwht(o) * signos()[None]
    bits = np.empty((G, QD), np.uint16)
    for r in range(G):
        sx = max(int(s[r]), 1)
        L = 64 - sx.bit_length()
        sn = (sx << L) >> 32
        y = reciproco_q30(sn)
        for dd in range(QD):
            a = abs(int(u[r, dd]))
            if a == 0:
                bits[r, dd] = 0
                continue
            p = 64 - a.bit_length()
            prod = ((a << p) * y) >> 32
            bits[r, dd] = a_bf16(prod, xm + L - p - 80, u[r, dd] < 0)
    return bits


def sk45_emu(q8, mqb, pool, idx, t2r, bt, bs, blk, nb=None):
    """Bits bf16 [T, 8, 256] que escribe sk45_qsa_decode.

    Args:
        q8: int8 [T, 8, 256], q rotada y cuantizada por fila (de sk47).
        mqb: int32 [T, 8] (de sk47).
        pool: int8, bloques de `blk` bytes con el formato de la cabecera.
        idx: int32 [T, 2051], posiciones logicas del pedido; -1 es sin key.
        t2r: int32 [T], pedido de cada token.
        bt: int32 [pedidos, paginas], tabla de bloques.
        bs: tokens por bloque.
        blk: bytes por bloque fisico.
        nb: bloques del pool (por defecto, los que entran).
    """
    pool = np.ascontiguousarray(pool).view(np.int8).reshape(-1)
    nb = pool.size // blk if nb is None else nb
    mbs = magia_bs(bs)
    t_tot = q8.shape[0]
    if idx.shape != (t_tot, NIDX) or q8.shape[1:] != (G, QD):
        raise ValueError("formas: q8 [T, 8, 256], idx [T, 2051]")
    mqb = mqb.astype(np.int64)
    out = np.zeros((t_tot, G, QD), np.uint16)
    for t in range(t_tot):
        val, base, off = _direcciones(idx[t], int(t2r[t]), bt, bs, blk, nb, mbs)
        k, v, skf, svb = _juntar(pool, val, base, off, bs)
        out[t] = _atencion(q8[t], mqb[t], k, v, skf, svb, val)
    return out


def decuantizar(q8, mqb, pool, idx, t2r, bt, bs, blk):
    """Lo que el kernel ve, en float64: por token (logits en nats [8, n], V en la base
    rotada [n, 256], validez [n]) para comparar contra una atencion en float."""
    pool = np.ascontiguousarray(pool).view(np.int8).reshape(-1)
    mbs, nb = magia_bs(bs), pool.size // blk
    res = []
    for t in range(q8.shape[0]):
        val, base, off = _direcciones(idx[t], int(t2r[t]), bt, bs, blk, nb, mbs)
        k, v, skf, svb = _juntar(pool, val, base, off, bs)
        acc = (q8[t].astype(np.int64) @ k.T).astype(np.float64)
        paso = mqb[t].astype(np.float64) * np.log(2) / 2.0 ** (ZSH + 24)
        logits = acc * skf[None] * paso[:, None]
        esc = np.array(svb, np.uint16).view(np.float16).astype(np.float64)
        res.append((logits, v * esc[:, None], val))
    return res
