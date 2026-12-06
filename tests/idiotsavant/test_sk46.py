# SPDX-License-Identifier: Apache-2.0
"""sk46_qsa_partes (sk45 partido en P piezas por token) contra sk45.

Que garantiza:

- En CPU: `sk46_emu`, que hace la cuenta pieza por pieza (maximos por pieza, m y XM del
  token, sumas enteras de O y S), da los bits de `sk45_emu` con TP = 1, 2, 3, 4, 5, 11,
  17 y 33 (P = 33 ... 1) sobre los casos de test_sk45; la suma de las S de las piezas es
  la S de sk45 (pesos de la lista entera); una pieza sin keys aporta (MINIT, 0, 0, 0).
- Fuente: tabla y signos literales iguales a los de la emulacion, shared y offsets de
  sk45, contrato `PTX-FP 0` y `SASS-FP 0` (sin GPU, con el toolkit).
- En la placa (pendiente con la restriccion de GPU): el kernel con cada TP da los bits
  de sk45_emu y los mismos que el kernel sk45; repetirlo deja acc y cont en cero y da
  los mismos bits; T = 1, 9 y 64 tokens (64 va sin partir: un lanzamiento).

    CUDA_VISIBLE_DEVICES= .venv/bin/python -m pytest -q --noconftest \\
        -p no:cacheprovider tests/idiotsavant/test_sk46.py          # solo CPU
    PATH=/usr/local/cuda/bin:$PATH .venv/bin/python -m pytest -q --noconftest \\
        -p no:cacheprovider tests/idiotsavant/test_sk46.py          # con la placa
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
FUENTE = RAIZ / "vllm/idiotsavant/kernels/cuda/sk46_qsa_partes.cu"
FUENTE45 = RAIZ / "vllm/idiotsavant/kernels/cuda/sk45_qsa_decode.cu"
CENTINELA = 0x5A5A

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita GPU")
toolkit = pytest.mark.skipif(
    not all(shutil.which(x) for x in ("nvcc", "ptxas", "cuobjdump")),
    reason="necesita nvcc, ptxas y cuobjdump",
)


def _cargar(nombre, ruta):
    spec = importlib.util.spec_from_file_location(nombre, ruta)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


Q4 = RAIZ / "tools/idiotsavant/qwen4_looped"
R = _cargar("sk45_emu", Q4 / "sk45_emu.py")
W = _cargar("sk47_emu", Q4 / "sk47_emu.py")
E = _cargar("sk46_emu", Q4 / "sk46_emu.py")
T45 = _cargar("test_sk45_casos", RAIZ / "tests/idiotsavant/test_sk45.py")

TPS = [1, 2, 3, 4, 5, 11, 17, 33]


def _macros(fuente):
    defs = dict(re.findall(r"^#define (\w+) (.+)$", fuente.read_text(), re.M))

    def valor(n):
        return eval(re.sub(r"\b[A-Za-z_]\w*\b", lambda m: str(valor(m[0])), defs[n]))

    return valor


@pytest.mark.parametrize("nombre", ["una_key", "300", "2051", "decode_9_tokens",
                                    "sumidero", "keys_que_no_valen"])
def test_emulacion_partida_da_los_bits_de_sk45(nombre):
    args = T45._caso(nombre)
    esperado = R.sk45_emu(*args)
    for tp in TPS:
        assert np.array_equal(E.sk46_emu(*args, tp), esperado), f"TP={tp}"


def test_sumas_de_las_piezas():
    args = T45._caso("una_key")
    _, det = E.sk46_emu(*args, 1, sumas=True)
    for piezas in det:
        con_keys = [p for p in piezas if p[1] > 0]
        assert len(con_keys) == 1           # una sola key: una pieza con XM > 0
        for m, xm, o, s in piezas:
            if xm == 0:
                assert (m == R.MINIT).all() and not o.any() and not s.any()
    args = T45._caso("2051")
    _, det = E.sk46_emu(*args, 3, sumas=True)
    pool = np.ascontiguousarray(args[2]).view(np.int8).reshape(-1)
    for t, piezas in enumerate(det):
        val, base, off = R._direcciones(args[3][t], int(args[4][t]), args[5], args[6],
                                        args[7], pool.size // args[7],
                                        R.magia_bs(args[6]))
        k, _, skf, _ = R._juntar(pool, val, base, off, args[6])
        _, w = R.pesos(args[0][t], args[1][t].astype(np.int64), k, skf, val)
        assert np.array_equal(sum(p[3] for p in piezas), w.sum(1))


def test_piezas():
    assert [E.piezas(tp) for tp in TPS] == [33, 17, 11, 9, 7, 3, 2, 1]


def test_fuente_igual_a_sk45_en_lo_compartido():
    v46, v45 = _macros(FUENTE), _macros(FUENTE45)
    for n in ("QD", "G", "NIDX", "TK", "NT", "KST", "WST", "ZSH", "OCT", "OFF_V",
              "OFF_E", "OFF_F", "OFF_W", "OFF_M", "OFF_X", "OFF_S", "OFF_T"):
        assert v46(n) == v45(n), n
    assert v46("SK46_SHARED") == v45("SK45_SHARED") == 73744
    texto = FUENTE.read_text()
    cuerpo = texto[texto.index("SK46_TAB[256] = {"):].split("};")[0]
    assert [int(x) for x in re.findall(r"\b\d+\b", cuerpo.split("{", 1)[1])] == \
        R.TAB.tolist()
    lit = dict(re.findall(r"#define SK46_SG(\d) (0x[0-9a-f]+)u", texto))
    assert [int(lit[str(i)], 16) for i in range(8)] == W.mascara_signos()
    assert v46("NT") == E.NT and v46("TK") == E.TK


@toolkit
def test_contrato_sin_punto_flotante():
    orden = [sys.executable, str(RAIZ / "tools/idiotsavant/ptx_sin_fp.py"), str(FUENTE)]
    r = subprocess.run(orden + ["--estricto"], capture_output=True, text=True, cwd=RAIZ)
    assert r.returncode == 0, r.stdout + r.stderr
    fila = next(x for x in r.stdout.splitlines() if x.startswith("sk46_qsa_partes"))
    assert fila.split()[1:11] == ["0"] * 10 and "ptx ok, sass ok" in fila


@pytest.fixture(scope="module")
def kernels():
    from vllm.idiotsavant.kernels.ptx_lab import Kernel

    return (Kernel("sk46_qsa_partes.cu", "sk46_qsa_partes", defs=[], warps=4),
            Kernel("sk45_qsa_decode.cu", "sk45_qsa_decode", defs=[], warps=4))


def _lanzar46(k46, args, tp, esp=None):
    q8, mqb, pool, idx, t2r, bt, bs, blk = args
    tokens = q8.shape[0]
    P = E.piezas(tp)
    t = [torch.from_numpy(np.ascontiguousarray(a)).cuda()
         for a in (q8, mqb, pool, idx, t2r, bt)]
    if esp is None:
        esp = (torch.full((tokens, E.NT, 16), -7, dtype=torch.int32).cuda(),
               torch.zeros((tokens, 8 * 256 + 8), dtype=torch.int64).cuda(),
               torch.zeros(tokens, dtype=torch.int32).cuda())
    out = torch.full((tokens + 2, 8, 256), CENTINELA, dtype=torch.int16).cuda()
    enteros = [bs, R.magia_bs(bs), blk, bt.shape[1], bt.shape[0], pool.size // blk,
               tp, P]
    todos = [*t, out[1:], *esp, *enteros]
    if P > 1:
        k46.lanzar((tokens, P), [*todos, 0], shared=T45.SHARED)
    k46.lanzar((tokens, P), [*todos, 1], shared=T45.SHARED, sync=True)
    bits = out.cpu().numpy().view(np.uint16)
    assert (bits[0] == CENTINELA).all() and (bits[-1] == CENTINELA).all()
    assert not esp[1].any() and not esp[2].any(), "acc y cont tienen que quedar en cero"
    return bits[1:-1], esp


@gpu
@pytest.mark.parametrize("nombre", T45.CASOS)
def test_bit_a_bit_con_cada_tp(kernels, nombre):
    args = T45._caso(nombre)
    esperado = R.sk45_emu(*args)
    assert np.array_equal(T45._lanzar(kernels[1], args), esperado)
    for tp in TPS:
        bits, _ = _lanzar46(kernels[0], args, tp)
        distintos = np.argwhere(bits != esperado)
        assert distintos.size == 0, f"TP={tp}: {len(distintos)} distintos"


@gpu
def test_repetido_y_tokens(kernels):
    args = T45._caso("keys_que_no_valen")
    esperado = R.sk45_emu(*args)
    esp = None
    for _ in range(20):
        bits, esp = _lanzar46(kernels[0], args, 1, esp)
        assert np.array_equal(bits, esperado)
    for tokens, tp in ((1, 1), (9, 4), (64, 33)):
        a = T45.caso(40 + tokens, tokens=tokens, seq=2600, temp=2.0)[0]
        assert np.array_equal(_lanzar46(kernels[0], a, tp)[0], R.sk45_emu(*a))
