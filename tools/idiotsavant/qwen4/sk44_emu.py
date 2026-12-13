"""Emulacion entera de sk44_qsa_decode: la especificacion bit a bit del kernel.

sk44_qsa_decode (vllm/idiotsavant/kernels/cuda/sk44_qsa_decode.cu) es la atencion de
decode de la QSA de Qwen4 sobre una KV int8, entera de punta a punta. Esta emulacion
hace las mismas cuentas con numpy en int64/uint64: lo que devuelve `sk44_emu` son los
bits fp16 que tiene que escribir el kernel. Todas las sumas son enteras y sin
saturacion (las cotas estan en la cabecera del .cu), asi que el orden de las keys y
de los tiles no cambia el resultado; el unico orden que importa es el de las dos
pasadas (el maximo de la fila se conoce antes de pesar).

Paso de la emulacion                 Parte del .cu
-----------------------------------  ------------------------------------------------
`_direcciones`                       `cargar_k`: posicion logica -> pagina y offset con
                                     la multiplicacion magica (`magia_bs`), tabla de
                                     bloques, validez por aritmetica
`_juntar`                            `cargar_k`, `cargar_kv`: cp.async de K, V y escalas
                                     de las keys validas (las demas quedan en cero)
`acc = Q @ K^T`                      `qk`: ldmatrix + mma s8 -> s32
`z = acc*skf >> 13`                  `sk44_z`: escala de la key, MINIT si no vale
`m = max(z)`                         pasada A (maximo exacto por fila, entre warps)
`pot2neg_q15`, `w`, `S`, `wp`        pasada B, pesos: `sk44_pot2neg`, exponente en base
                                     2 en Q8, peso Q15, planos hi/lo de `wp`
`oh = hi @ V`, `ol = lo @ V`         pasada B, P.V: mma s8 -> s32 por plano
`reciproco_q30`, `q_a_fp16`          epilogo: `sk44_reciproco` (Newton entero, sin
                                     dividir) y `sk44_fp16` (clz y desplazamientos)

Las ayudas `preparar_q`, `escribir_kv`, `referencias` y `caso_sintetico` arman las
entradas enteras desde q/k/v en float con las convenciones de sk18h_prep2 y
sk18h_escribir2 (misma cuenta, entera, sobre los bits fp16). No son el kernel fundido
de escritura, que es otro.
El softmax entero y sus formatos salen de sk18h_batch2.cu y de su emulador offline
(tests/proto/pn131_batch2.py del repo de prototipos).

Formato del bloque de KV (BLK bytes, NH = 2 cabezas, dim 256):
    K int8 [BS][NH][256] | V int8 [BS][NH][256] | escalas int16 [BS][NH][2] (skf, svf)
La V va por token y no traspuesta como en SK-18h: ver la cabecera del .cu.
"""

import math

import numpy as np

QD, NH, G = 256, 2, 8
HQ = NH * G
NIDX = 2051
RAZON = 4
ZSH, VSH, WCAP = 13, 11, 32639
QA, QB = 22474, 6090
TMAX = 16 * 256
MINIT = -(1 << 30)
REC_C1, REC_C2 = 3031741621, 2021161081
MQ, MESC = 1561327149, 16908804
MARGEN_K, MARGEN = 16.0, 64.0
POS_MAX = 1 << 20
BYTES_TOKEN_CABEZA = 520
_POT = np.uint64(1) << np.arange(64, dtype=np.uint64)


def magia_bs(bs: int) -> int:
    """m con tok // bs == (tok * m) >> 32 para 0 <= tok < POS_MAX (se comprueba)."""
    m = (1 << 32) // bs + 1
    tok = np.arange(POS_MAX, dtype=np.int64)
    if bs < 2 or m >= 1 << 32 or not np.array_equal((tok * m) >> 32, tok // bs):
        raise ValueError(f"sin multiplicador magico de 32 bits para BS={bs}")
    return m


def pot2neg_q15(t):
    """2^-(t/256) en Q15 (32768 = 1); 0 desde t = 16 * 256."""
    n, f = t >> 8, t & 255
    g = 32768 - ((f * QA + 128) >> 8) + ((f * f * QB + 32768) >> 16)
    nn = np.minimum(n, 15)
    return np.where(n >= 16, 0, (2 * g + (1 << nn)) >> (nn + 1))


def reciproco_q30(sn: int) -> int:
    """~2^62 / sn para sn en [2^31, 2^32): tres pasos de Newton en 32 x 32 -> 64."""
    y = REC_C1 - ((REC_C2 * sn) >> 32)
    for _ in range(3):
        e = (1 << 31) - ((sn * y) >> 32)
        y = ((y * e) >> 30) & 0xFFFFFFFF
    return y


def q_a_fp16(u, e0, neg):
    """u (uint64) * 2^e0 -> bits fp16: medio punto, satura a 65504, subflujo a 0."""
    p = np.searchsorted(_POT, u, side="right").astype(np.int64) - 1
    sh = (np.maximum(p, 11) - 10).astype(np.uint64)
    mant = ((u + (np.uint64(1) << (sh - np.uint64(1)))) >> sh).astype(np.int64)
    e = p + e0 + 15 + (mant >> 11)
    mant >>= mant >> 11
    r = np.where(e >= 31, 0x7BFF, np.where(e <= 0, 0, (e << 10) | (mant & 1023)))
    return (np.where(u == 0, 0, r) | (neg.astype(np.int64) << 15)).astype(np.uint16)


def _direcciones(tok, pedido, bt, bs, blk, nb, mbs):
    """Validez, byte del bloque fisico y offset en el bloque de cada key."""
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


def _juntar(pool, val, base, off, h, bs):
    """K y V int8 [n, 256] y escalas (skf, svf) de la cabeza h; ceros sin key."""
    koff = bs * NH * QD
    d = np.arange(QD)
    ini = base + (off * NH + h) * QD
    k = np.where(val[:, None], pool[ini[:, None] + d], 0).astype(np.int64)
    v = np.where(val[:, None], pool[ini[:, None] + koff + d], 0).astype(np.int64)
    e = base + 2 * koff + (off * NH + h) * 4
    esc = np.where(val[:, None], pool[e[:, None] + np.arange(4)], 0).astype(np.int8)
    esc = np.ascontiguousarray(esc).view("<i2").astype(np.int64)
    return k, v, esc[:, 0], esc[:, 1]


def _atencion(q, mq, dc, k, v, skf, svf, val, ev):
    """Las 8 filas de un (token, cabeza KV) contra sus keys: bits fp16 [8, 256]."""
    acc = q.astype(np.int64) @ k.T
    z = np.where(val[None], (acc * skf[None]) >> ZSH, MINIT)
    m = z.max(1)
    d = np.minimum(m[:, None] - z, dc[:, None])
    t = np.clip((d * mq[:, None] + 32768) >> 16, 0, TMAX)
    w = np.where(val[None], (pot2neg_q15(t) * WCAP) >> 15, 0)
    s = w.sum(1)
    sv = np.where(val, np.clip(svf, 0, 1 << VSH), 0)
    wp = (w * sv[None] + (1 << (VSH - 1))) >> VSH
    hi = (wp + 128) >> 8
    lo = wp - (hi << 8)
    oh, ol = hi @ v, lo @ v
    cota = 1 << 31
    if max(np.abs(acc).max(), np.abs(oh).max(), np.abs(ol).max(), s.max()) >= cota:
        raise OverflowError("un acumulador no entra en int32")
    o = oh * 256 + ol
    bits = np.empty((G, QD), np.uint16)
    for r in range(G):
        sx = max(int(s[r]), 1)
        ls = 32 - sx.bit_length()
        y = reciproco_q30(sx << ls)
        u = np.abs(o[r]).astype(np.uint64) * np.uint64(y >> 1)
        u = u + (u >> np.uint64(15))
        bits[r] = q_a_fp16(u, ev + ls - 65, o[r] < 0)
    return bits


def sk44_emu(q8, mqb, dcap, pool, idx, t2r, bt, refs, bs, blk, nb=None):
    """Bits fp16 [T, 16, 256] que escribe sk44_qsa_decode.

    Args:
        q8: int8 [T, 16, 256], q rotada y cuantizada por fila (cabeza Q = kvh*8 + g).
        mqb: int32 [T, 16], unidades de z -> exponente en base 2 Q8, por 2^16.
        dcap: int32 [T, 16], tope de la distancia al maximo en unidades de z.
        pool: int8, bloques fisicos de `blk` bytes con el formato de la cabecera.
        idx: int32 [T, 2051], posiciones logicas del pedido; -1 es sin key.
        t2r: int32 [T], pedido de cada token.
        bt: int32 [pedidos, paginas], tabla de bloques.
        refs: (ek, ev), referencias de escala de la capa.
        bs: tokens por bloque.
        blk: bytes por bloque fisico.
        nb: bloques del pool (por defecto, los que entran).
    """
    pool = np.ascontiguousarray(pool).view(np.int8).reshape(-1)
    nb = pool.size // blk if nb is None else nb
    mbs = magia_bs(bs)
    t_tot = q8.shape[0]
    if idx.shape != (t_tot, NIDX) or q8.shape[1:] != (HQ, QD):
        raise ValueError("formas: q8 [T, 16, 256], idx [T, 2051]")
    mqb, dcap = mqb.astype(np.int64), dcap.astype(np.int64)
    out = np.zeros((t_tot, HQ, QD), np.uint16)
    for t in range(t_tot):
        val, base, off = _direcciones(idx[t], int(t2r[t]), bt, bs, blk, nb, mbs)
        for h in range(NH):
            f = slice(h * G, (h + 1) * G)
            k, v, skf, svf = _juntar(pool, val, base, off, h, bs)
            out[t, f] = _atencion(
                q8[t, f], mqb[t, f], dcap[t, f], k, v, skf, svf, val, int(refs[1])
            )
    return out


# Ayudas: entradas enteras desde q/k/v en float (convenciones de prep2 y escribir2).


def signos_defecto() -> np.ndarray:
    """Signos +-1 de la rotacion Hadamard de q y k (cualquiera sirve, fijos)."""
    return np.random.default_rng(126).integers(0, 2, QD).astype(np.int64) * 2 - 1


def _fp16_a_q32(x):
    """|x| en Q32 y signo desde los bits fp16 (fp16_a_q32 de sk18h_comun.cuh)."""
    bits = np.asarray(x, np.float16).view(np.uint16).astype(np.int64)
    e, m = np.minimum((bits >> 10) & 31, 30), bits & 1023
    return np.where(e > 0, (1024 | m) << (e + 7), m << 8), (bits >> 15) & 1


def _q8_rotado(x, signos, redondeo):
    """H (s * x) / 16 en Q8: Walsh-Hadamard entero sobre el ultimo eje."""
    mag, neg = _fp16_a_q32(x)
    y = np.where(neg == 1, -1, 1) * np.minimum(mag >> 24, 8388607) * signos
    largo = 1
    while largo < QD:
        y = y.reshape(*y.shape[:-1], -1, 2, largo)
        y = np.stack([y[..., 0, :] + y[..., 1, :], y[..., 0, :] - y[..., 1, :]], -2)
        y = y.reshape(*y.shape[:-3], QD)
        largo *= 2
    return (y + redondeo) >> 4


def _a_int8(mag, rec, medio, corr):
    return np.minimum((mag * rec + medio) >> corr, 127)


def preparar_q(q, ek, signos=None):
    """q float [T, 16, 256] -> (Q int8, mqb, dcap) como sk18h_prep2."""
    x = _q8_rotado(q, signos_defecto() if signos is None else signos, 8)
    mx = np.abs(x).max(-1)
    rec = np.where(mx > 0, (127 << 24) // np.maximum(mx, 1), 0)
    q8 = np.sign(x) * _a_int8(np.abs(x), rec[..., None], 1 << 23, 24)
    sh = 56 - (ZSH + 8) - ek - 8
    m = (mx * MQ) >> sh if sh > 0 else (mx * MQ) << -sh
    m = np.clip(m, 1, (1 << 31) - 1)
    dc = np.minimum(((1 << 28) + m - 1) // m, 1 << 30)
    return q8.astype(np.int8), m.astype(np.int32), dc.astype(np.int32)


def cuantizar_kv(k, v, refs, signos=None):
    """k, v float [n, 2, 256] -> (K int8, V int8, skf, svf) como sk18h_escribir2."""
    ek, ev = refs
    xk = _q8_rotado(k, signos_defecto() if signos is None else signos, 0)
    mk = np.abs(xk).max(-1)
    rec = np.where(mk > 0, (127 << 24) // np.maximum(mk, 1), 0)
    k8 = np.sign(xk) * _a_int8(np.abs(xk), rec[..., None], 1 << 23, 24)
    skf = np.minimum((mk * MESC + (1 << (23 + ek))) >> (24 + ek), 32767)
    mag, neg = _fp16_a_q32(v)
    mv = np.minimum(mag >> 16, 0xFFFFFFFF).max(-1)
    rec = np.where(mv > 0, (127 << 24) // np.maximum(mv, 1), 0)
    v8 = np.where(neg == 1, -1, 1) * _a_int8(mag, rec[..., None], 1 << 39, 40)
    svf = np.minimum((mv * MESC + (1 << (31 + ev))) >> (32 + ev), 1 << VSH)
    return k8.astype(np.int8), v8.astype(np.int8), skf, svf


def referencias(k, v, signos=None):
    """(ek, ev): potencias de 2 holgadas sobre la primera escritura (sk18_attn)."""
    xk = _q8_rotado(k, signos_defecto() if signos is None else signos, 0)
    sk = np.abs(xk).max() / 256 / 127
    sv = np.abs(np.asarray(v, np.float16).astype(np.float64)).max() / 127
    ek = math.ceil(math.log2(sk * MARGEN_K))
    return ek, math.ceil(math.log2(sv * MARGEN))


def escribir_kv(pool, k, v, slots, refs, bs, blk, signos=None):
    """Escribe k, v [n, 2, 256] en `pool` (int8 plano) en los slots dados."""
    k8, v8, skf, svf = cuantizar_kv(k, v, refs, signos)
    koff = bs * NH * QD
    esc = np.stack([skf, svf], -1).astype("<i2").view(np.int8)
    for i, slot in enumerate(np.asarray(slots, np.int64)):
        base, o = (slot // bs) * blk, slot % bs
        pool[base + o * NH * QD : base + (o + 1) * NH * QD] = k8[i].reshape(-1)
        ini = base + koff + o * NH * QD
        pool[ini : ini + NH * QD] = v8[i].reshape(-1)
        ini = base + 2 * koff + o * NH * 4
        pool[ini : ini + NH * 4] = esc[i].reshape(-1)


def lista_qsa(bloques, pos, seq_len):
    """Fila de indices como la arma la QSA: bloques de 4 tokens, cola y -1.

    Misma cuenta que `_expand_qsa_indices_kernel` (ops/qsa.py): `bloques` son los
    grupos elegidos por el top-k y `pos` la posicion del token que consulta.
    """
    tope = (NIDX - RAZON + 1) // RAZON
    completos = min((pos + 1) // RAZON, seq_len // RAZON, tope)
    fila = np.full(NIDX, -1, np.int32)
    b = np.asarray(bloques[:completos], np.int64)
    n = RAZON * len(b)
    fila[:n] = (b[:, None] * RAZON + np.arange(RAZON)).reshape(-1)
    ini = (pos + 1) // RAZON * RAZON
    cola = np.arange(ini, min(pos + 1, ini + RAZON - 1))
    fila[n : n + len(cola)] = cola
    fila[(fila >= seq_len) | (fila < 0)] = -1
    return fila


def decuantizar(q8, mqb, pool, idx, t2r, bt, refs, bs, blk):
    """Lo que el kernel ve, en float64: logits (nats) y V por (token, cabeza KV).

    Devuelve una lista de (logits [8, n], v [n, 256], validez [n]) para comparar la
    emulacion contra una atencion en float sobre la misma KV decuantizada.
    """
    pool = np.ascontiguousarray(pool).view(np.int8).reshape(-1)
    mbs, nb = magia_bs(bs), pool.size // blk
    res = []
    for t in range(q8.shape[0]):
        val, base, off = _direcciones(idx[t], int(t2r[t]), bt, bs, blk, nb, mbs)
        for h in range(NH):
            f = slice(h * G, (h + 1) * G)
            k, v, skf, svf = _juntar(pool, val, base, off, h, bs)
            acc = (q8[t, f].astype(np.int64) @ k.T).astype(np.float64)
            paso = mqb[t, f].astype(np.float64) * math.log(2) / 2.0 ** (ZSH + 24)
            logits = acc * skf[None] * paso[:, None]
            vf = v * (svf[:, None] * 2.0 ** refs[1] / 32767)
            res.append((logits, vf, val))
    return res


def caso_sintetico(semilla, tokens=2, seq=300, bs=16, temp=1.0, keys=None):
    """Caso de prueba: KV al azar en un pool desordenado y listas de keys al azar.

    Args:
        semilla: semilla del generador.
        tokens: tokens de query (bloques en x).
        seq: tokens escritos en la KV del pedido.
        bs: tokens por bloque.
        temp: desvio de q (el de los logits en nats es 0.8 * temp).
        keys: keys validas por token (por defecto, todas las que entran).

    Returns:
        dict con q, k, v en float, `args` (los argumentos de `sk44_emu`, en orden) y
        `blk`, `nb`.
    """
    rng = np.random.default_rng(semilla)
    blk = bs * NH * BYTES_TOKEN_CABEZA
    npag = -(-seq // bs)
    nb = npag + 3
    k = rng.standard_normal((seq, NH, QD)) * 0.8
    v = rng.standard_normal((seq, NH, QD)) * 1.5
    q = rng.standard_normal((tokens, HQ, QD)) * temp
    refs = referencias(k, v)
    pool = np.zeros(nb * blk, np.int8)
    fisico = rng.permutation(nb)[:npag]
    escribir_kv(
        pool,
        k,
        v,
        fisico[np.arange(seq) // bs] * bs + np.arange(seq) % bs,
        refs,
        bs,
        blk,
    )
    q8, mqb, dcap = preparar_q(q, refs[0])
    n = min(seq, NIDX) if keys is None else keys
    idx = np.full((tokens, NIDX), -1, np.int32)
    for t in range(tokens):
        idx[t, rng.choice(NIDX, n, replace=False)] = rng.choice(seq, n, replace=False)
    bt = np.full((2, npag + 1), -1, np.int32)
    bt[1, :npag] = fisico
    t2r = np.ones(tokens, np.int32)
    args = (q8, mqb, dcap, pool, idx, t2r, bt, np.array(refs, np.int32), bs, blk)
    return {"q": q, "k": k, "v": v, "args": args, "blk": blk, "nb": nb}
