# SPDX-License-Identifier: Apache-2.0
"""sk44_qsa_decode en la GPU contra su emulacion entera, bit a bit.

ESTE TEST NO SE PUDO CORRER DONDE SE ESCRIBIO: la sesion no tenia GPU. Las pruebas
marcadas `gpu` nunca se ejecutaron; lo unico corrido de este archivo es el contrato de
punto flotante y el tamano de la shared, que no necesitan GPU. Hasta que alguien lo
corra en una RTX 3090, el kernel esta comprobado solo en CPU (test_sk44_emu.py: el
fuente con el tramo PTX emulado) y no en el hardware.

Que garantiza cuando corre:

- Los bits fp16 que escribe el kernel, cargado con ptx_lab, son los de `sk44_emu` en
  listas llenas, cortas, con keys que no valen, con un pedido inexistente, con bloque
  que no es potencia de dos, con un solo pico, con fila plana y con la geometria de
  decode (9 tokens x 2 cabezas KV).
- No escribe fuera de su salida (filas centinela antes y despues).
- Lanzamientos repetidos dan los mismos bits (una carrera en el pipeline de carga o en
  las barreras se veria aca como diferencias al azar).
- Contrato `PTX-FP 0` y `SASS-FP 0` con el auditor en modo estricto (sin GPU).

Como correr:
    .venv/bin/python -m pytest -q --noconftest -p no:cacheprovider \
        tests/idiotsavant/test_sk44.py
"""

import importlib.util
import pathlib
import re
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch

RAIZ = pathlib.Path(__file__).resolve().parents[2]
FUENTE = RAIZ / "vllm/idiotsavant/kernels/cuda/sk44_qsa_decode.cu"
SHARED = 71936
CENTINELA = 0x5A5A

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita GPU")
toolkit = pytest.mark.skipif(
    not all(shutil.which(x) for x in ("nvcc", "ptxas", "cuobjdump")),
    reason="necesita nvcc, ptxas y cuobjdump",
)


def _cargar():
    ruta = RAIZ / "tools/idiotsavant/qwen4_looped/sk44_emu.py"
    spec = importlib.util.spec_from_file_location("sk44_emu", ruta)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


E = _cargar()


def _macro(nombre):
    defs = dict(re.findall(r"^#define (\w+) (.+)$", FUENTE.read_text(), re.M))

    def valor(n):
        return eval(re.sub(r"\b[A-Za-z_]\w*\b", lambda m: str(valor(m[0])), defs[n]))

    return valor(nombre)


def test_shared_del_lanzamiento_es_la_del_fuente():
    assert _macro("SK44_SHARED") == SHARED
    assert (_macro("NIDX"), _macro("NT") * _macro("TK")) == (E.NIDX, 2112)


@toolkit
def test_contrato_sin_punto_flotante():
    """Ni una instruccion flotante ni una division, en el PTX y en el SASS."""
    orden = [sys.executable, str(RAIZ / "tools/idiotsavant/ptx_sin_fp.py"), str(FUENTE)]
    r = subprocess.run(orden + ["--estricto"], capture_output=True, text=True, cwd=RAIZ)
    assert r.returncode == 0, r.stdout + r.stderr
    fila = next(x for x in r.stdout.splitlines() if x.startswith("sk44_qsa_decode"))
    assert fila.split()[1:11] == ["0"] * 10 and "ptx ok, sass ok" in fila


@pytest.fixture(scope="module")
def kernel():
    from vllm.idiotsavant.kernels.ptx_lab import Kernel

    return Kernel("sk44_qsa_decode.cu", "sk44_qsa_decode", defs=[], warps=4)


def _lanzar(kernel, args):
    """Bits que escribe el kernel, [T, 16, 256]; comprueba las filas centinela."""
    q8, mqb, dcap, pool, idx, t2r, bt, refs, bs, blk = args
    entradas = (q8, mqb, dcap, pool, idx, t2r, bt, refs)
    tens = [torch.from_numpy(np.ascontiguousarray(a)).cuda() for a in entradas]
    tokens = q8.shape[0]
    out = torch.full((tokens + 2, E.HQ, E.QD), CENTINELA, dtype=torch.int16).cuda()
    enteros = [bs, E.magia_bs(bs), blk, bt.shape[1], bt.shape[0], pool.size // blk]
    kernel.lanzar((tokens, E.NH), [*tens, out[1:], *enteros], shared=SHARED, sync=True)
    bits = out.cpu().numpy().view(np.uint16)
    assert (bits[0] == CENTINELA).all() and (bits[-1] == CENTINELA).all()
    return bits[1:-1]


def _caso(nombre):
    if nombre == "lleno":
        return E.caso_sintetico(20, tokens=2, seq=3000)["args"]
    if nombre == "decode_9_tokens":
        return E.caso_sintetico(21, tokens=9, seq=2600, temp=2.0)["args"]
    if nombre == "bloque_24":
        return E.caso_sintetico(22, tokens=2, seq=700, bs=24, keys=600)["args"]
    if nombre == "un_pico":
        return E.caso_sintetico(23, tokens=2, seq=500, temp=64.0)["args"]
    if nombre == "una_key":
        return E.caso_sintetico(24, tokens=2, seq=400, keys=1)["args"]
    caso = E.caso_sintetico(25, tokens=3, seq=2500, temp=2.0)
    q8, mqb, dcap, pool, idx, t2r, bt, refs, bs, blk = caso["args"]
    if nombre == "plano":
        return np.zeros_like(q8), mqb, dcap, pool, idx, t2r, bt, refs, bs, blk
    assert nombre == "keys_que_no_valen"
    idx, t2r, bt = idx.copy(), t2r.copy(), bt.copy()
    idx[1, 40:] = -1
    idx[1, 7:10] = [1 << 30, (bt.shape[1] - 1) * bs + 1, -5]
    bt[1, 3] = caso["nb"]
    t2r[2] = 5
    return q8, mqb, dcap, pool, idx, t2r, bt, refs, bs, blk


CASOS = ["lleno", "decode_9_tokens", "bloque_24", "un_pico", "una_key", "plano"]


@gpu
@pytest.mark.parametrize("nombre", CASOS + ["keys_que_no_valen"])
def test_bit_a_bit_contra_la_emulacion(kernel, nombre):
    args = _caso(nombre)
    esperado = E.sk44_emu(*args)
    bits = _lanzar(kernel, args)
    distintos = np.argwhere(bits != esperado)
    assert distintos.size == 0, f"{len(distintos)} distintos, el primero {distintos[0]}"


@gpu
def test_lanzamientos_repetidos_dan_los_mismos_bits(kernel):
    args = _caso("keys_que_no_valen")
    esperado = E.sk44_emu(*args)
    for _ in range(50):
        assert np.array_equal(_lanzar(kernel, args), esperado)
