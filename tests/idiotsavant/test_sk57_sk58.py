# SPDX-License-Identifier: Apache-2.0
"""sk57_qsa_causal y sk58_qsa_prefill (VLLM_Q4_QSA_PREFILL_SK) contra sk46 y sk45_emu.

Que garantiza:

- En CPU: la seleccion del indexador (top-k trivial + expansion, portados en sk57_emu)
  es 0..pos para toda pos <= 2050 y deja de serlo en 2051; ``sk57_emu`` / ``sk58_emu``
  dan los bits de ``sk45_emu`` sobre la lista del indexador en las filas que tocan y no
  tocan las otras; fuente: tabla, signos y constantes de sk46, shared de los offsets,
  contrato ``PTX-FP 0`` / ``SASS-FP 0`` y sin derrames (con el toolkit, sin placa).
- En la placa: test_sk57_sk58_gpu.py (este modulo no pide el candado de la GPU).

    PATH=/usr/local/cuda/bin:$PATH .venv/bin/python -m pytest -q \\
        --confcutdir=tests/idiotsavant -p no:cacheprovider \\
        tests/idiotsavant/test_sk57_sk58.py
"""

import importlib.util
import pathlib
import re
import shutil
import subprocess
import sys

import numpy as np
import pytest

RAIZ = pathlib.Path(__file__).resolve().parents[2]
CUDA = RAIZ / "vllm/idiotsavant/kernels/cuda"
F57 = CUDA / "sk57_qsa_causal.cu"
F58 = CUDA / "sk58_qsa_prefill.cu"
F46 = CUDA / "sk46_qsa_partes.cu"
CENTINELA = 0x5A5A
CAUSAL_MAX = 2050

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
C = _cargar("sk57_emu", Q4 / "sk57_emu.py")
T45 = _cargar("test_sk45_casos", RAIZ / "tests/idiotsavant/test_sk45.py")
T46 = _cargar("test_sk46_casos", RAIZ / "tests/idiotsavant/test_sk46.py")


def _macros(fuente):
    defs = dict(re.findall(r"^#define (\w+) (.+)$", fuente.read_text(), re.M))

    def valor(n):
        return eval(re.sub(r"\b[A-Za-z_]\w*\b", lambda m: str(valor(m[0])), defs[n]))

    return valor


def caso_prefill(semilla, posiciones, seq, dos_pedidos=False):
    """Un trozo de prefill: la KV 0..seq-1 escrita, la fila t en posiciones[t] con la
    lista que da el indexador (0..pos hasta 2050; al azar dentro de 0..pos despues).
    Con ``dos_pedidos`` las filas impares van al pedido 0, con otra tabla de bloques
    sobre el mismo pool."""
    pos = np.asarray(posiciones, np.int64)
    args, _ = T45.caso(semilla, tokens=len(pos), seq=seq)
    q8, mqb, pool, _, t2r, bt, bs, blk = args
    rng = np.random.default_rng(semilla + 1000)
    idx = np.full((len(pos), R.NIDX), -1, np.int32)
    for t, p in enumerate(pos):
        if p <= C.CAUSAL_MAX:
            idx[t] = C.seleccion_del_indexador(int(p), seq)
        else:
            elegidas = rng.choice(int(p) + 1, R.NIDX - 3, replace=False)
            idx[t, rng.permutation(R.NIDX)[: R.NIDX - 3]] = elegidas
    t2r = t2r.copy()
    if dos_pedidos:
        bt = bt.copy()
        npag = int((bt[1] >= 0).sum())
        bt[0, :npag] = bt[1, :npag][::-1]
        t2r[1::2] = 0
    return (q8, mqb, pool, idx, t2r, bt, bs, blk), pos


# --- CPU ------------------------------------------------------------------------------


def test_el_indexador_elige_todo_hasta_2050():
    for p in range(C.CAUSAL_MAX + 1):
        for seq in (p + 1, p + 7, 40000):
            sel = C.seleccion_del_indexador(p, seq)
            assert np.array_equal(sel, C.lista_causal(p)), p
    with pytest.raises(ValueError):
        C.seleccion_del_indexador(C.CAUSAL_MAX + 1, 40000)   # 513 grupos: elige
    with pytest.raises(ValueError):
        C.lista_causal(C.CAUSAL_MAX + 1)


def test_emulacion_es_sk45_sobre_la_lista_del_indexador():
    args, pos = caso_prefill(5, [0, 1, 2, 3, -1, 4, 700, 2049, 2050, 2051, 2400], 2600,
                             dos_pedidos=True)
    esperado = R.sk45_emu(*args)
    q8, mqb, pool, idx, t2r, bt, bs, blk = args
    previo = np.full_like(esperado, CENTINELA)
    s57 = C.sk57_emu(q8, mqb, pool, pos, t2r, bt, bs, blk, previo=previo)
    causal = pos <= C.CAUSAL_MAX
    assert np.array_equal(s57[causal], esperado[causal])
    assert (s57[~causal] == CENTINELA).all()
    s58 = C.sk58_emu(q8, mqb, pool, idx, t2r, bt, pos, bs, blk, C.CAUSAL_MAX,
                     previo=previo)
    assert np.array_equal(s58[~causal], esperado[~causal])
    assert (s58[causal] == CENTINELA).all()
    assert np.array_equal(C.prefill_emu(q8, mqb, pool, idx, t2r, bt, pos, bs, blk),
                          esperado)
    assert not esperado[pos < 0].any()          # relleno del lote: ceros, como sk46


@pytest.mark.parametrize("fuente,pre", [(F57, "SK57"), (F58, "SK58")])
def test_fuente_tabla_signos_y_constantes_de_sk46(fuente, pre):
    v, v46 = _macros(fuente), _macros(F46)
    for n in ("QD", "G", "NIDX", "KST", "ZSH", "OCT", "MINIT"):
        assert v(n) == v46(n), n
    texto, t46 = fuente.read_text(), F46.read_text()
    for n in ("REC_C1", "REC_C2"):
        linea = re.compile(rf"^#define {n} .+$", re.M)
        assert linea.search(texto)[0] == linea.search(t46)[0], n

    def tabla(t, p):
        cuerpo = t[t.index(f"{p}_TAB[256] = {{"):].split("};")[0]
        return [int(x) for x in re.findall(r"\b\d+\b", cuerpo.split("{", 1)[1])]

    assert tabla(texto, pre) == tabla(t46, "SK46") == R.TAB.tolist()
    sg = dict(re.findall(rf"#define {pre}_SG(\d) (0x[0-9a-f]+)u", texto))
    sg46 = dict(re.findall(r"#define SK46_SG(\d) (0x[0-9a-f]+)u", t46))
    assert sg == sg46 and len(sg) == 8


def test_shared_de_los_offsets():
    from vllm.idiotsavant import qsa_kv_int8_q4 as q4

    v57, v58 = _macros(F57), _macros(F58)
    assert v57("SK57_SHARED") == q4.SHARED_CAUSAL
    assert v57("NTB") == q4.NTB_CAUSAL and v57("CAUSAL_MAX") == q4.CAUSAL_MAX
    # el epilogo de las 4 ranuras (int64 [4][8][256]) entra antes de las escalas
    assert v57("NTB") * 8 * 256 * 8 <= v57("OFF_E")
    assert v58("SK58_SHARED") == q4.SHARED_PREFILL
    assert v58("NT") * v58("TK") >= v58("NIDX") and v58("TK") == 32
    assert v58("OFF_E") >= 8 * 256 * 8
    # WST de sk58: tres planos de TK y relleno; los pesos de 8 filas entran
    assert v58("WST") >= 3 * v58("TK")
    # dos bloques de sk58 por SM en SM86 (100 KB, 1 KB reservado por bloque)
    assert 2 * (q4.SHARED_PREFILL + 1024) <= 100 * 1024


@toolkit
@pytest.mark.parametrize("fuente,entrada,warps,tope", [
    (F57, "sk57_qsa_causal", 16, 128), (F58, "sk58_qsa_prefill", 4, 255)])
def test_contrato_y_recursos(fuente, entrada, warps, tope):
    orden = [sys.executable, str(RAIZ / "tools/idiotsavant/ptx_sin_fp.py"), str(fuente)]
    r = subprocess.run(orden + ["--estricto"], capture_output=True, text=True, cwd=RAIZ)
    assert r.returncode == 0, r.stdout + r.stderr
    fila = next(x for x in r.stdout.splitlines() if x.startswith(entrada))
    assert fila.split()[1:11] == ["0"] * 10 and "ptx ok, sass ok" in fila
    from vllm.idiotsavant.kernels.ptx_lab import Kernel

    rec = Kernel(fuente.name, entrada, warps=warps).recursos()
    assert rec["registros"] <= tope
    assert rec["derrame_st"] == rec["derrame_ld"] == rec["stack"] == 0, rec
