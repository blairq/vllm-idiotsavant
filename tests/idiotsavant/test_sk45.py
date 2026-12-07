# SPDX-License-Identifier: Apache-2.0
"""sk45_qsa_decode (atencion de decode de Qwen4 sobre la KV int8 rotada) contra su
emulacion, y la ida y vuelta sk47 -> sk45 sobre activaciones reales.

Que garantiza:

- Los bits bf16 que escribe el kernel son los de `sk45_emu`, bit a bit, con listas de
  1, 300 y 2051 indices, 9 tokens de decode, bloque que no es potencia de dos, un solo
  pico, fila plana, un sumidero de V 40 veces mayor, keys que no valen y una fila sin
  keys (da +0). No escribe fuera de su salida y repetir el lanzamiento da los mismos
  bits.
- La emulacion contra una atencion en float64 sobre la misma KV decuantizada.
- La tabla de 2^-f y los signos literales del fuente son los de la emulacion; la shared
  del lanzamiento es la del fuente; contrato `PTX-FP 0` y `SASS-FP 0`.
- Ida y vuelta en la placa sobre la capa 19 real (la del 5,7x de sk44; captura del
  estudio A8): sk47 y sk45 dan los bits de sus emulaciones, y el error de la salida
  contra la atencion exacta en fp32 queda dentro de 1,2 veces el del mismo formato en
  float (escalas exactas, q exacta, softmax en float64, salida bf16) en las mismas
  filas.

Como correr:
    PATH=/usr/local/cuda/bin:$PATH .venv/bin/python -m pytest -q --noconftest \
        -p no:cacheprovider tests/idiotsavant/test_sk45.py
Con `-s` se ven los errores medidos.
"""

import ctypes
import importlib.util
import math
import pathlib
import re
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch
import candado_gpu  # noqa: E402

RAIZ = pathlib.Path(__file__).resolve().parents[2]
FUENTE = RAIZ / "vllm/idiotsavant/kernels/cuda/sk45_qsa_decode.cu"
CAPTURA = candado_gpu.datos() / "t/estudio_a8/cap_c19.pt"
SHARED = 73744
CENTINELA = 0x5A5A

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita GPU")
toolkit = pytest.mark.skipif(
    not all(shutil.which(x) for x in ("nvcc", "ptxas", "cuobjdump")),
    reason="necesita nvcc, ptxas y cuobjdump",
)


def _cargar(nombre):
    ruta = RAIZ / f"tools/idiotsavant/qwen4_looped/{nombre}.py"
    spec = importlib.util.spec_from_file_location(nombre, ruta)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R = _cargar("sk45_emu")
W = _cargar("sk47_emu")


def _macro(nombre):
    defs = dict(re.findall(r"^#define (\w+) (.+)$", FUENTE.read_text(), re.M))

    def valor(n):
        return eval(re.sub(r"\b[A-Za-z_]\w*\b", lambda m: str(valor(m[0])), defs[n]))

    return valor(nombre)


def test_literales_y_shared_del_fuente():
    texto = FUENTE.read_text()
    cuerpo = texto[texto.index("SK45_TAB[256] = {"):].split("};")[0]
    tab = [int(x) for x in re.findall(r"\b\d+\b", cuerpo.split("{", 1)[1])]
    assert tab == R.TAB.tolist()
    lit = dict(re.findall(r"#define SK45_SG(\d) (0x[0-9a-f]+)u", texto))
    assert [int(lit[str(i)], 16) for i in range(8)] == W.mascara_signos()
    assert _macro("SK45_SHARED") == SHARED
    assert _macro("NT") * _macro("TK") >= R.NIDX


@toolkit
def test_contrato_sin_punto_flotante():
    orden = [sys.executable, str(RAIZ / "tools/idiotsavant/ptx_sin_fp.py"), str(FUENTE)]
    r = subprocess.run(orden + ["--estricto"], capture_output=True, text=True, cwd=RAIZ)
    assert r.returncode == 0, r.stdout + r.stderr
    fila = next(x for x in r.stdout.splitlines() if x.startswith("sk45_qsa_decode"))
    assert fila.split()[1:11] == ["0"] * 10 and "ptx ok, sass ok" in fila


def _ek(kbits):
    _, umax, E = W.rotar_int8(kbits)
    esc = umax.astype(np.float64) / 127 * 2.0 ** (E.astype(np.float64) - 162)
    return math.ceil(math.log2(esc.max() * 16))


def caso(semilla, tokens=2, seq=300, bs=16, temp=1.0, keys=None, sumidero=False):
    """KV escrita con sk47_emu en un pool desordenado, listas de keys al azar."""
    rng = np.random.default_rng(semilla)
    blk = bs * R.BYTES_TOKEN
    npag = -(-seq // bs)
    nb = npag + 3
    k = rng.standard_normal((seq, 256)) * 0.8
    v = rng.standard_normal((seq, 256)) * 1.5
    if sumidero:
        v[0] *= 40
        k[0] *= 3
    q = rng.standard_normal((tokens, 8, 256)) * temp
    kb, vb, qb = W.a_bf16(k), W.a_bf16(v), W.a_bf16(q)
    pool = np.zeros(nb * blk, np.int8)
    fisico = rng.permutation(nb)[:npag]
    slots = fisico[np.arange(seq) // bs] * bs + np.arange(seq) % bs
    ek = _ek(kb)
    W.sk47_emu(qb[:0], kb, vb, slots, ek, pool, bs, blk)
    q8, mqb = W.sk47_emu(qb, kb[:0], vb[:0], np.zeros(0, np.int64), ek, pool, bs, blk)
    n = min(seq, R.NIDX) if keys is None else keys
    idx = np.full((tokens, R.NIDX), -1, np.int32)
    for t in range(tokens):
        idx[t, rng.choice(R.NIDX, n, replace=False)] = rng.choice(seq, n, replace=False)
    bt = np.full((2, npag + 1), -1, np.int32)
    bt[1, :npag] = fisico
    t2r = np.ones(tokens, np.int32)
    return (q8, mqb, pool, idx, t2r, bt, bs, blk), nb


def _caso(nombre):
    if nombre == "una_key":
        return caso(24, tokens=2, seq=400, keys=1)[0]
    if nombre == "300":
        return caso(20, tokens=2, seq=300)[0]
    if nombre == "2051":
        return caso(21, tokens=2, seq=3000)[0]
    if nombre == "decode_9_tokens":
        return caso(22, tokens=9, seq=2600, temp=2.0)[0]
    if nombre == "bloque_528":
        return caso(23, tokens=2, seq=1500, bs=528, keys=1200)[0]
    if nombre == "un_pico":
        return caso(25, tokens=2, seq=500, temp=64.0)[0]
    if nombre == "sumidero":
        return caso(26, tokens=3, seq=2051, sumidero=True)[0]
    args, nb = caso(27, tokens=4, seq=2500, temp=2.0)
    q8, mqb, pool, idx, t2r, bt, bs, blk = args
    if nombre == "plano":
        return np.zeros_like(q8), mqb, pool, idx, t2r, bt, bs, blk
    assert nombre == "keys_que_no_valen"
    idx, t2r, bt = idx.copy(), t2r.copy(), bt.copy()
    idx[1, 40:] = -1
    idx[1, 7:10] = [1 << 30, (bt.shape[1] - 1) * bs + 1, -5]
    bt[1, 3] = nb
    t2r[2] = 5
    idx[3] = -1
    return q8, mqb, pool, idx, t2r, bt, bs, blk


CASOS = ["una_key", "300", "2051", "decode_9_tokens", "bloque_528", "un_pico",
         "sumidero", "plano", "keys_que_no_valen"]


def _flotante(bits):
    return torch.from_numpy(bits.view(np.int16)).view(torch.bfloat16).double().numpy()


def _referencia(args):
    """Atencion en float64 sobre la KV decuantizada, des-rotada: [T, 8, 256]."""
    q8, mqb, pool, idx, t2r, bt, bs, blk = args
    h = W.fwht(np.eye(256, dtype=np.int64)).astype(np.float64) / 16
    filas = []
    for logits, v, val in R.decuantizar(q8, mqb, pool, idx, t2r, bt, bs, blk):
        if not val.any():
            filas.append(np.zeros((8, 256)))
            continue
        lg = np.where(val[None], logits, -np.inf)
        p = np.exp(lg - lg.max(1, keepdims=True))
        o = (p / p.sum(1, keepdims=True)) @ v
        filas.append((o @ h) * R.signos()[None])
    return np.array(filas)


@pytest.mark.parametrize("nombre", ["300", "2051", "decode_9_tokens", "sumidero"])
def test_emulacion_contra_float_sobre_la_misma_kv(nombre):
    """Lo que agrega la ruta entera sobre la KV ya cuantizada (incluye la salida en
    bf16): medido 1,8e-3 de media y 2,2e-3 de maximo por fila; tope 3e-3."""
    args = _caso(nombre)
    o = _flotante(R.sk45_emu(*args))
    ref = _referencia(args)
    err = np.linalg.norm(o - ref, axis=-1) / np.linalg.norm(ref, axis=-1)
    print(f"\n{nombre}: error por fila max {err.max():.2e}, medio {err.mean():.2e}")
    assert err.max() < 3e-3


def test_fila_sin_keys_da_cero():
    args = _caso("keys_que_no_valen")
    o = R.sk45_emu(*args)
    assert (o[3] == 0).all()


@pytest.fixture(scope="module")
def kernel():
    from vllm.idiotsavant.kernels.ptx_lab import Kernel

    return Kernel("sk45_qsa_decode.cu", "sk45_qsa_decode", defs=[], warps=4)


@pytest.fixture(scope="module")
def escritor():
    from vllm.idiotsavant.kernels.ptx_lab import Kernel

    return Kernel("sk47_qsa_escribir.cu", "sk47_qsa_escribir", defs=[], warps=10)


def _lanzar(kernel, args, pool_gpu=None, q8=None, mqb=None):
    """Bits que escribe el kernel, [T, 8, 256]; comprueba las filas centinela."""
    q8n, mqbn, pool, idx, t2r, bt, bs, blk = args
    q8 = torch.from_numpy(q8n).cuda() if q8 is None else q8
    mqb = torch.from_numpy(mqbn).cuda() if mqb is None else mqb
    if pool_gpu is None:
        pool_gpu = torch.from_numpy(pool).cuda()
    tens = [torch.from_numpy(np.ascontiguousarray(a)).cuda() for a in (idx, t2r, bt)]
    tokens = q8.shape[0]
    out = torch.full((tokens + 2, 8, 256), CENTINELA, dtype=torch.int16).cuda()
    enteros = [bs, R.magia_bs(bs), blk, bt.shape[1], bt.shape[0], pool.size // blk]
    kernel.lanzar((tokens, 1), [q8, mqb, pool_gpu, *tens, out[1:], *enteros],
                  shared=SHARED, sync=True)
    bits = out.cpu().numpy().view(np.uint16)
    assert (bits[0] == CENTINELA).all() and (bits[-1] == CENTINELA).all()
    return bits[1:-1]


@gpu
@pytest.mark.parametrize("nombre", CASOS)
def test_bit_a_bit_contra_la_emulacion(kernel, nombre):
    args = _caso(nombre)
    esperado = R.sk45_emu(*args)
    bits = _lanzar(kernel, args)
    distintos = np.argwhere(bits != esperado)
    assert distintos.size == 0, f"{len(distintos)} distintos, el primero {distintos[0]}"


@gpu
def test_lanzamientos_repetidos_dan_los_mismos_bits(kernel):
    args = _caso("keys_que_no_valen")
    esperado = R.sk45_emu(*args)
    for _ in range(30):
        assert np.array_equal(_lanzar(kernel, args), esperado)


@gpu
@pytest.mark.skipif(not CAPTURA.exists(), reason="falta la captura del estudio A8")
@pytest.mark.parametrize("cabeza", [0, 1])
def test_ida_y_vuelta_sobre_la_capa_19_real(kernel, escritor, cabeza):
    cap = torch.load(CAPTURA, weights_only=False)
    _, q, k, v, _ = cap["att"][1]
    kc = cap["att"][0][2]
    q = q[0, 8 * cabeza: 8 * cabeza + 8].transpose(0, 1)       # [L, 8, 256]
    k, v, kc = k[0, cabeza], v[0, cabeza], kc[0, cabeza]
    L = k.shape[0]
    filas = np.linspace(L // 2, L - 1, 16).astype(np.int64)
    qb, kb, vb = W.a_bf16(q.numpy()), W.a_bf16(k.numpy()), W.a_bf16(v.numpy())
    ek = _ek(W.a_bf16(kc.numpy()))      # la referencia sale de la ventana 0
    bs = 16
    blk = bs * R.BYTES_TOKEN
    npag = L // bs
    slots = np.arange(L, dtype=np.int64)

    pool_g = torch.zeros(npag * blk, dtype=torch.int8, device="cuda")
    q8_g = torch.zeros((L, 8, 256), dtype=torch.int8, device="cuda")
    mqb_g = torch.zeros((L, 8), dtype=torch.int32, device="cuda")
    tq = torch.from_numpy(qb.reshape(L, -1).view(np.int16)).cuda()
    tk = torch.from_numpy(kb.view(np.int16)).cuda()
    tv = torch.from_numpy(vb.view(np.int16)).cuda()
    escritor.lanzar((L, 1), [tq, tk, tv, torch.from_numpy(slots).cuda(), pool_g, q8_g,
                             mqb_g, 2048, 256, 256, ek, bs,
                             ctypes.c_uint64(W.magia64(bs)), blk], sync=True)
    pool = np.zeros(npag * blk, np.int8)
    q8, mqb = W.sk47_emu(qb, kb, vb, slots, ek, pool, bs, blk)
    assert np.array_equal(pool_g.cpu().numpy(), pool)
    assert np.array_equal(q8_g.cpu().numpy(), q8)
    assert np.array_equal(mqb_g.cpu().numpy(), mqb)

    idx = np.full((len(filas), R.NIDX), -1, np.int32)
    for j, p in enumerate(filas):
        idx[j, : p + 1] = np.arange(p + 1)
    args = (q8[filas], mqb[filas], pool, idx, np.zeros(len(filas), np.int32),
            np.arange(npag, dtype=np.int32)[None], bs, blk)
    bits = _lanzar(kernel, args, pool_gpu=pool_g, q8=q8_g[filas].contiguous(),
                   mqb=mqb_g[filas].contiguous())
    assert np.array_equal(bits, R.sk45_emu(*args))

    # Error contra la atencion exacta en fp32 y el del formato en float.
    def atencion(qq, kk, vv):
        s = torch.einsum("rgd,ld->rgl", qq, kk) / 16
        m = torch.arange(L)[None, None] > torch.from_numpy(filas)[:, None, None]
        return torch.einsum("rgl,ld->rgd", s.masked_fill(m, -torch.inf).softmax(-1), vv)

    qf = q[filas].double()
    ref = atencion(qf, k.double(), v.double())
    h = torch.from_numpy(W.fwht(np.eye(256, dtype=np.int64))).double() / 16
    sg = torch.from_numpy(W.signos()).double()

    def formato_float(bits_):
        b = torch.from_numpy(bits_.view(np.int16)).view(torch.bfloat16).double()
        y = (b * sg) @ h
        esc = y.abs().amax(-1, keepdim=True) / 127
        return (torch.sign(y) * torch.floor((y / esc).abs() + 0.5) * esc) @ h * sg

    flo = atencion(torch.from_numpy(_flotante(qb[filas])), formato_float(kb),
                   formato_float(vb)).bfloat16().double()
    o = torch.from_numpy(_flotante(bits))
    e_int = float((o - ref).norm() / ref.norm())
    e_flo = float((flo - ref).norm() / ref.norm())
    print(f"\ncabeza {cabeza}: sk47 -> sk45 {e_int:.3e}, formato en float {e_flo:.3e}, "
          f"razon {e_int / e_flo:.2f}")
    assert e_int <= 1.2 * e_flo
