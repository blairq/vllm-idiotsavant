# SPDX-License-Identifier: Apache-2.0
"""SK-90 (la busqueda de la tabla PLE en int4g32, VLLM_Q4_PLE_I4) en CPU.

Que garantiza:

* La cuenta de la fila es la de ``int4g32m`` del simulador (``int4g32_partes`` y
  ``int4g32_entero`` de estudio_ple.py en el commit c06d758296, leidos del repo):
  empaquetar sus nibbles y multiplicadores en la fila de 72 B y desempaquetar como el
  kernel da el mismo int8 bit a bit, y S' en fp16 es su escala por fila (a 1 ulp de
  fp16). Filas con ceros, valores en -8..7 y m de 0 a 255.
* Ids: sin ``padre``, los de SK-51; con ``padre`` de lista (fila anterior), los mismos;
  en arbol, cada fila da los ids que daria la lista de su camino (padre y abuelo).
* Por rango: filas de otro rango dan int8 0 y S' 0, y la suma de los dos rangos es la
  tabla entera; una cabeza con un codigo de formato sin kernel da S' NaN.
* Fuente y host: constantes por defecto iguales a las de SK-51, contrato sin punto
  flotante y sin derrames (con el toolkit); ``formatos`` rechaza un formato sin kernel,
  ``exigir`` da error sin la tabla int4g32, el buffer del all-reduce; con la llave
  prendida el modelo chico no arma (error, no FP8 callado).

    CUDA_VISIBLE_DEVICES= .venv/bin/python -m pytest -q \\
        --confcutdir=tests/idiotsavant -p no:cacheprovider \\
        tests/idiotsavant/test_sk90.py
"""

import ast
import pathlib
import re
import shutil
import subprocess
import sys
import types

import numpy as np
import pytest
import torch

RAIZ = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "tools/idiotsavant/qwen4_looped"))
import sk51_emu  # noqa: E402
import sk90_emu as emu  # noqa: E402

FUENTE = RAIZ / "vllm/idiotsavant/kernels/cuda/sk90_ple_i4.cu"
SIMULADOR = ("c06d758296", "tools/idiotsavant/qwen4_looped/estudio_ple.py")
K = sk51_emu.Constantes.qwen4()
VOCAB = 248320
toolkit = pytest.mark.skipif(
    not all(shutil.which(x) for x in ("nvcc", "ptxas", "cuobjdump")),
    reason="necesita nvcc, ptxas y cuobjdump")


@pytest.fixture(scope="module")
def simulador():
    """int4g32_partes e int4g32_entero tal cual estan en el commit del simulador."""
    r = subprocess.run(["git", "show", f"{SIMULADOR[0]}:{SIMULADOR[1]}"], cwd=RAIZ,
                       capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip(f"sin el commit {SIMULADOR[0]} del simulador: {r.stderr.strip()}")
    arbol = ast.parse(r.stdout)
    fuente = "\n\n".join(ast.get_source_segment(r.stdout, n) for n in arbol.body
                         if isinstance(n, ast.FunctionDef)
                         and n.name in ("int4g32_partes", "int4g32_entero"))
    ns = {"torch": torch}
    exec(fuente, ns)
    return types.SimpleNamespace(**{k: ns[k] for k in ("int4g32_partes",
                                                       "int4g32_entero")})


def _filas_reales(rng, n=4096):
    x = rng.standard_normal((n, 128)).astype(np.float32)
    x *= np.exp(rng.normal(0, 1.5, (n, 4, 1))).repeat(32, 1).reshape(n, 4, 32
                                                                    ).reshape(n, 128)
    x[:8] = 0                                       # filas en cero
    x[8:16, :32] = 0                                # un grupo en cero
    x[16:24, 32:64] *= 1e-4                         # un grupo chico: m de 0 o 1
    return torch.from_numpy(x)


def test_igual_a_int4g32m_del_simulador(simulador):
    x = _filas_reales(np.random.default_rng(0))
    q, m, S = simulador.int4g32_partes(x, "int4g32m")
    q8_sim, esc_sim = simulador.int4g32_entero(x, "int4g32m")
    sp = (S.float() * 16 / 255).half()              # S' que escribe el conversor
    filas = emu.empaquetar(q.numpy(), m.numpy(), sp.view(torch.int16).numpy()
                           .view(np.uint16))
    q8, sp_bits = emu.desempaquetar(filas)
    np.testing.assert_array_equal(q8, q8_sim.numpy())
    assert (m.numpy() == 0).any() and (m.numpy() == 255).any()
    got = torch.from_numpy(sp_bits.view(np.int16)).view(torch.float16).float()
    np.testing.assert_allclose(got.numpy(), esc_sim.numpy(), rtol=2 ** -10)


def test_toda_la_cuenta_entera():
    """Todos los v en -8..7 con todos los m: (v m + 8) >> 4 y cabe en int8."""
    v = np.repeat(np.arange(-8, 8), 256)
    m = np.tile(np.arange(256), 16)
    n = len(v) // 128
    q = v.reshape(n, 128)
    mm = m.reshape(n, 4, 32)[:, :, 0]
    filas = emu.empaquetar(q, mm, np.zeros(n))
    q8, _ = emu.desempaquetar(filas)
    esperado = (q.astype(np.int32) * np.repeat(mm, 32, 1).astype(np.int32) + 8) >> 4
    np.testing.assert_array_equal(q8, esperado)
    assert esperado.min() >= -127 and esperado.max() <= 112


def _lote(rng, largos, eos_frac=0.05):
    n = sum(largos)
    ids = rng.integers(0, VOCAB, n).astype(np.int32)
    ids[rng.random(n) < eos_frac] = K.eos
    qsl = np.concatenate([[0], np.cumsum(largos)]).astype(np.int32)
    ctx = rng.integers(0, VOCAB, (len(largos), 2)).astype(np.int32)
    ctx[rng.random(ctx.shape) < 0.3] = K.eos
    return ids, qsl, ctx


def _padre_lista(qsl):
    return np.concatenate([np.arange(-1, b - a - 1) for a, b in zip(qsl, qsl[1:])])


def test_ids_lista_igual_a_sk51():
    ids, qsl, ctx = _lote(np.random.default_rng(1), [8, 1, 5, 8])
    ref = sk51_emu.ids_emu(K, ids, qsl, ctx)
    np.testing.assert_array_equal(emu.ids_emu(K, ids, qsl, ctx), ref)
    np.testing.assert_array_equal(emu.ids_emu(K, ids, qsl, ctx, _padre_lista(qsl)), ref)


def test_ids_arbol_por_camino():
    rng = np.random.default_rng(2)
    padre = np.array([-1, 0, 1, 0, 3, 1, 5, 2])
    ids, qsl, ctx = _lote(rng, [8])
    ids[3] = K.eos                                   # un EOS en una rama
    got = emu.ids_emu(K, ids, qsl, ctx, padre)
    for i in range(8):
        c = [i]
        while padre[c[-1]] >= 0:
            c.append(padre[c[-1]])
        c = c[::-1]
        ref = sk51_emu.ids_emu(K, ids[c], np.array([0, len(c)], np.int32), ctx)
        np.testing.assert_array_equal(got[i], ref[-1], err_msg=str(i))


def test_salida_por_rango_suma_y_formato():
    ids, qsl, ctx = _lote(np.random.default_rng(3), [40, 25])
    th = sk51_emu.ids_emu(K, ids, qsl, ctx)
    corte = K.desp[8] + 37
    total = K.desp[-1] + K.primos[-1]
    q8s, sps = [], []
    for inicio, fin in ((0, corte), (corte, total)):
        q8, sp = emu.salida_emu(th, lambda f, i=inicio: emu.fila_sintetica(f + i),
                                inicio, fin)
        q8s.append(q8.astype(np.int64))
        sps.append(sp.astype(np.int64))
    entero, sp_e = emu.desempaquetar(emu.fila_sintetica(th))
    np.testing.assert_array_equal(q8s[0] + q8s[1], entero)
    np.testing.assert_array_equal(sps[0] + sps[1], sp_e)
    q8, sp = emu.salida_emu(th, emu.fila_sintetica, 0, total, formatos=1 << 6)
    assert (sp[:, 3] == emu.ESC_NAN).all() and not q8[:, 3].any()
    assert (sp[:, 2] != emu.ESC_NAN).any()


def test_constantes_iguales_a_sk51():
    a = (RAIZ / "vllm/idiotsavant/kernels/cuda/sk51_ple_ids.cu").read_text()
    b = FUENTE.read_text()
    patron = r"#define ([MPO]\d+|EOS) (\d+)(?:ULL|LL)"
    assert dict(re.findall(patron, a)) == dict(re.findall(patron, b))


@toolkit
def test_contrato_y_recursos():
    orden = [sys.executable, str(RAIZ / "tools/idiotsavant/ptx_sin_fp.py"), str(FUENTE)]
    r = subprocess.run(orden + ["--estricto"], capture_output=True, text=True, cwd=RAIZ)
    assert r.returncode == 0, r.stdout + r.stderr
    from vllm.idiotsavant.kernels.ptx_lab import Kernel

    for d in ([], ["-DIDS64=1", "-DCTX64=1"]):
        rec = Kernel("sk90_ple_i4.cu", "sk90_ple_i4", defs=d, warps=4).recursos()
        assert rec["derrame_st"] == rec["derrame_ld"] == 0, rec


def test_host():
    from vllm.idiotsavant import ple_i4_q4 as H

    assert H.formatos(["int4g32m"] * 16) == 0
    with pytest.raises(NotImplementedError, match="cabeza 8"):
        H.formatos(["int4g32m"] * 8 + ["int8f"] * 8)
    falsa = types.SimpleNamespace(ngram_embedding=types.SimpleNamespace(
        weight=torch.zeros(4, 128, dtype=torch.uint8), quant_method=None))
    assert "no es int4g32m" in H.acepta(falsa)
    with pytest.raises(ValueError, match="VLLM_Q4_PLE_INT4=1 y SK-90 no sirve"):
        H.exigir(falsa)
    buf, sal, esc = H.salida_y_escala(3, "cpu")
    assert buf.numel() == 3 * 16 * 130 and sal.shape == (3, 16, 128)
    assert esc.shape == (3, 16) and esc.data_ptr() == buf.data_ptr() + 3 * 16 * 128


def test_modelo_chico_con_la_llave(monkeypatch):
    import test_q4_vllm_vs_hf as hf

    # Con la llave y la tabla int4g32m del modelo chico (head_dim 8, en CPU): SK-90 no
    # le sirve y es error al armar la capa, sin repliegue a la busqueda en torch.
    monkeypatch.setenv("VLLM_Q4_PLE_INT4", "1")
    with pytest.MonkeyPatch.context() as mp:
        hf.sustituir(mp)
        with pytest.raises(ValueError, match="SK-90 no sirve"):
            hf.armar_fork(ple_formato="int4g32m")
