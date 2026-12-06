"""Emulacion numpy de sk23m: la especificacion del kernel.

sk23m (vllm/idiotsavant/kernels/cuda/sk23m_silu_had_q8.cu) va entre los dos
lanzamientos Marlin del MoE de Qwen4: de la salida de gate_up de una fila (token,
experto) saca la entrada de down rotada con la Hadamard de 512 y en int8, con su
escala. Esta emulacion hace las mismas operaciones en el mismo orden.

Paso de la emulacion   Paso del .cu   Precision
---------------------  -------------  -------------------------------------------------
`silu_mul`             1              fp32: t = g * -log2(e); e = 2^t; d = e + 1;
                                      s = g * (1 / d); y = s * u. El kernel usa ex2 y
                                      rcp aproximadas: ahi difiere en unos pocos ulp
`a_entero`             2              E = exponente del maximo de |y| (entero, sobre
                                      los bits); v = rni(y * 2^(20-E)): int32 de 21
                                      bits. El producto por la potencia de 2 es exacto
`fwht512`              3              entero exacto: h = H512 v sin normalizar,
                                      |h| <= 2^30. Dada v, BIT A BIT igual al kernel
`cuantizar`            4 y 5          hm = max |h|; rq = rni(127 * (1 / fp32(hm)) *
                                      2^S) en fp32; q = signo * min((|h| * rq +
                                      2^(S-1)) >> S, 127) en entero de 64 bits
`sk23m` (escala)       6              fp32: fp32(hm) * 1/(127 sqrt(512)) * 2^(E-20) *
                                      gscale, en ese orden

Signos de la Hadamard: los de rot_down.hadamard() (Sylvester), H[i][j] =
(-1)^popcount(i & j), normalizada con 1/sqrt(512) (que aca va en la escala).

Que puede diferir del kernel: solo lo que nace en ex2 y rcp aproximadas (paso 1 y el
reciproco del paso 4). Un ulp de y mueve v en 1 cuando cae cerca de un medio; despues
todo es entero. En int8 eso es a lo sumo un paso, y solo donde h * 127 / hm queda a
menos de ~1e-3 de un medio. La escala difiere en la misma proporcion (TOL_ESC).

Contra la referencia en punto flotante (silu(g) * u, producto por H, int8 por fila
como per_token_quant_int8) la diferencia es la de v: redondear y a 21 bits relativos
al maximo de la fila. Mismo criterio: a lo sumo un paso de int8, cerca de un medio.

Fuera de contrato: filas con inf o NaN (la emulacion las rechaza; el kernel no accede
fuera de rango pero deja basura). Una fila toda menor que 2^-107 sale con escala 0.
"""

import numpy as np

N = 512
NEG_LOG2E = np.uint32(0xBFB8AA3B).view(np.float32)
K_ESC = np.uint32(0x39B671D7).view(np.float32)  # 1 / (127 sqrt(512))
C127 = np.float32(127)
UNO = np.float32(1)
MIN_NORMAL = np.float32(2.0**-126)
# Cota relativa del desacuerdo kernel-emulacion en la escala de la fila. Estimada, no
# medida en GPU: el fuente corrido en CPU (otra libm, division exacta) queda a 8e-7.
TOL_ESC = 5e-5


def _ftz(a):
    """Lo que hace .ftz con un resultado subnormal: cero."""
    return np.where(np.abs(a) < MIN_NORMAL, np.float32(0), a).astype(np.float32)


def _pot2(exp_sesgado):
    """fp32 con ese exponente sesgado y mantisa 0 (0 si el exponente es 0)."""
    return (np.asarray(exp_sesgado, dtype=np.uint32) << np.uint32(23)).view(np.float32)


def silu_mul(x):
    """Paso 1. x fp16 [R][1024] (gate | up) -> y fp32 [R][512]."""
    x = np.ascontiguousarray(x, dtype=np.float16)
    if x.ndim != 2 or x.shape[1] != 2 * N:
        raise ValueError(f"forma {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("inf o NaN en la entrada: fuera de contrato")
    g = x[:, :N].astype(np.float32)
    u = x[:, N:].astype(np.float32)
    with np.errstate(over="ignore", under="ignore"):
        e = _ftz(np.exp2(g * NEG_LOG2E))
        s = _ftz(g * _ftz(UNO / (e + UNO)))
        return _ftz(s * u)


def a_entero(y):
    """Paso 2. y fp32 [R][512] -> (v int32 [R][512], exponente sesgado se [R])."""
    y = np.ascontiguousarray(y, dtype=np.float32)
    mx = (y.view(np.uint32) & np.uint32(0x7FFFFFFF)).max(axis=1).astype(np.int64)
    se = np.minimum(274 - (mx >> 23), 254)
    with np.errstate(under="ignore"):
        v = np.rint(y * _pot2(se)[:, None]).astype(np.int32)
    return v, se


def fwht512(v):
    """Paso 3. Hadamard de Sylvester sin normalizar sobre el ultimo eje (512)."""
    v = np.asarray(v, dtype=np.int64)
    r = v.shape[0]
    for b in range(9):
        a = v.reshape(r, -1, 2, 1 << b)
        v = np.stack([a[:, :, 0] + a[:, :, 1], a[:, :, 0] - a[:, :, 1]], axis=2)
    return v.reshape(r, N)


def cuantizar(h):
    """Pasos 4 y 5. h entero [R][512] -> (q int8 [R][512], hm1 fp32 [R])."""
    h = np.asarray(h, dtype=np.int64)
    a = np.abs(h)
    hm1 = np.maximum(a.max(axis=1), 1)
    if hm1.max() > 1 << 30:
        raise ValueError("|h| > 2^30: fuera de contrato")
    nb = np.frexp(hm1.astype(np.float64))[1].astype(np.int64)
    s = (nb + 23).astype(np.uint64)
    hmf = hm1.astype(np.float32)
    rq = np.rint(C127 * (UNO / hmf) * _pot2(s + np.uint64(127))).astype(np.uint64)
    medio = np.uint64(1) << (s - np.uint64(1))
    qa = (a.astype(np.uint64) * rq[:, None] + medio[:, None]) >> s[:, None]
    qa = np.minimum(qa, np.uint64(127)).astype(np.int64)
    return np.where(h < 0, -qa, qa).astype(np.int8), hmf


def sk23m(x, gscale=1.0):
    """Lo que escribe el kernel: (q int8 [R][512], esc fp32 [R])."""
    v, se = a_entero(silu_mul(x))
    q, hmf = cuantizar(fwht512(v))
    with np.errstate(under="ignore"):
        esc = _ftz(_ftz(_ftz(hmf * K_ESC) * _pot2(254 - se)) * np.float32(gscale))
    return q, esc
