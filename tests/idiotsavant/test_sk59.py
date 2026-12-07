# SPDX-License-Identifier: Apache-2.0
"""sk59_ple_conv (VLLM_Q4_PLE_CONV_SK): la conv corta de la PLE con 1 a 8 filas, en CPU.

Que garantiza:

* ``sk59_emu`` da lo de upstream (``_short_conv_dilated_spec_batched`` y
  ``_short_conv_dilated_decode_batched`` de ple_layer.py, en CPU): el estado nuevo bit a
  bit y la salida a 1 ulp de bf16 (torch suma la conv en otro orden), con bloque nulo,
  sin estado inicial y la vuelta atras de los rechazos.
* Verificar T filas y aceptar 0, 1, k o todas da, en las filas aceptadas, los mismos
  bits que pasos de una fila; y el estado del paso siguiente lee la misma ventana.
* Arbol (segunda etapa, solo emulacion): con ``padre`` cada fila da lo mismo que pasos
  de una fila por su camino, y despues de aceptar un camino la ``ventana`` compactada
  sigue igual que la cadena de ese camino.
* Fuente y host: FMAX = 8 en el kernel, la emulacion y ple_conv_q4; contrato de punto
  flotante y sin derrames (con el toolkit); ``ple_conv_q4`` da error (no repliega) con
  mas de 7 borradores o un lote mezclado, y deja el prefill a torch; la fila del panel.

    CUDA_VISIBLE_DEVICES= .venv/bin/python -m pytest -q \\
        --confcutdir=tests/idiotsavant -p no:cacheprovider \\
        tests/idiotsavant/test_sk59.py
"""

import importlib.util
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
Q4 = RAIZ / "tools/idiotsavant/qwen4_looped"
FUENTE = RAIZ / "vllm/idiotsavant/kernels/cuda/sk59_ple_conv.cu"
sys.path.insert(0, str(Q4))
import llave_ple_conv_q4 as llave  # noqa: E402

_spec = importlib.util.spec_from_file_location("sk59_emu", Q4 / "sk59_emu.py")
E = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E)

toolkit = pytest.mark.skipif(
    not all(shutil.which(x) for x in ("nvcc", "ptxas", "cuobjdump")),
    reason="necesita nvcc, ptxas y cuobjdump",
)
D = 48
MAXL = 8
CAP = E.VEN + MAXL - 1


def _bits(t):
    return t.contiguous().view(torch.int16).numpy().view(np.uint16)


def _tensor(bits):
    return torch.from_numpy(np.ascontiguousarray(bits).view(np.int16)).view(
        torch.bfloat16)


def _azar(rng, forma, escala=1.0):
    return E.bf16((rng.standard_normal(forma) * escala).astype(np.float32))


def _ulp(a, b):
    fa, fb = E.f32(a).astype(np.float64), E.f32(b).astype(np.float64)
    ulp = np.maximum(np.abs(fb), 2.0 ** -126) * 2.0 ** -7
    return np.max(np.abs(fa - fb) / ulp)


def _upstream():
    from vllm.models.qwen4_exp.nvidia.ple_layer import Qwen4ExpPLELayer

    return Qwen4ExpPLELayer, types.SimpleNamespace(conv_state_len=E.VEN,
                                                   short_conv_dilation=E.DIL)


def test_igual_a_upstream_en_verificacion():
    rng = np.random.default_rng(1)
    capa, falso = _upstream()
    largos, nacc, sidx = [8, 5, 3], [3, 1, 8], [1, 0, 2]   # el pedido 1: bloque nulo
    qsl = np.concatenate([[0], np.cumsum(largos)]).astype(np.int32)
    x = _azar(rng, (qsl[-1], D))
    w = _azar(rng, (D, 4), 0.5)
    estado = _azar(rng, (3, D, CAP))
    out, nuevo = E.sk59_emu(x, estado, w, sidx, qsl=qsl, nacc=nacc, maxl=MAXL)
    est_t = _tensor(estado).clone()
    ref = capa._short_conv_dilated_spec_batched(
        falso, _tensor(x), est_t, _tensor(w), torch.tensor(sidx, dtype=torch.int32),
        torch.tensor(qsl, dtype=torch.int32), torch.tensor(nacc, dtype=torch.int32),
        MAXL)
    assert _ulp(out, _bits(ref)) <= 1.0
    assert np.array_equal(nuevo, _bits(est_t))


def test_igual_a_upstream_en_decode():
    rng = np.random.default_rng(2)
    capa, falso = _upstream()
    sidx, inicial = [1, 0, 2, 3], [True, True, False, True]
    x = _azar(rng, (4, D))
    w = _azar(rng, (D, 4), 0.5)
    estado = _azar(rng, (4, D, CAP))
    out, nuevo = E.sk59_emu(x, estado, w, sidx, inicial=inicial)
    est_t = _tensor(estado).clone()
    ref = capa._short_conv_dilated_decode_batched(
        falso, _tensor(x), est_t, _tensor(w), torch.tensor(sidx, dtype=torch.int32),
        torch.tensor(inicial))
    assert _ulp(out, _bits(ref)) <= 1.0
    assert not out[1].any()                       # bloque nulo en decode: salida 0
    assert np.array_equal(nuevo, _bits(est_t))


def _de_a_uno(estado, w, xs, s=1):
    """Pasos de una fila (nacc = 1: la fila anterior se acepto)."""
    salidas = []
    for x in xs:
        out, estado = E.sk59_emu(x[None], estado, w, [s], qsl=np.array([0, 1]),
                                 nacc=[1], maxl=MAXL)
        salidas.append(out[0])
    return np.array(salidas), estado


@pytest.mark.parametrize("aceptados", [[0, 0, 0], [1, 2, 0], [7, 7, 7], [3, 0, 5]])
def test_verificar_y_rechazar_da_lo_mismo_que_de_a_uno(aceptados):
    rng = np.random.default_rng(sum(aceptados))
    w = _azar(rng, (D, 4), 0.5)
    estado = _azar(rng, (2, D, CAP))
    ref_estado = estado.copy()
    nacc = 1
    for j in aceptados:
        x = _azar(rng, (MAXL, D))
        out, estado = E.sk59_emu(x, estado, w, [1], qsl=np.array([0, MAXL]),
                                 nacc=[nacc], maxl=MAXL)
        ref_out, ref_estado = _de_a_uno(ref_estado, w, x[: j + 1])
        assert np.array_equal(out[: j + 1], ref_out)
        nacc = j + 1
    # la ventana que lee el paso siguiente es la de los pasos de a uno
    assert np.array_equal(estado[1][:, nacc - 1:nacc - 1 + E.VEN],
                          ref_estado[1][:, :E.VEN])


def test_arbol_cada_fila_por_su_camino():
    """padre: 0 <- 1 <- 2 <- 4 <- 6, 0 <- 3 <- 5, 1 <- 7 (orden topologico)."""
    rng = np.random.default_rng(5)
    w = _azar(rng, (D, 4), 0.5)
    estado = _azar(rng, (2, D, CAP))
    padre = np.array([-1, 0, 1, 0, 2, 3, 4, 1])
    x = _azar(rng, (MAXL, D))
    out, nuevo = E.sk59_emu(x, estado, w, [1], qsl=np.array([0, MAXL]), nacc=[1],
                            padre=padre, maxl=MAXL)

    def camino(i):
        c = [i]
        while padre[c[-1]] >= 0:
            c.append(padre[c[-1]])
        return c[::-1]

    for i in range(MAXL):
        ref, _ = _de_a_uno(estado.copy(), w, x[camino(i)])
        assert np.array_equal(out[i], ref[-1]), i
    # aceptar el camino 0-1-2-4 y seguir con la ventana compactada
    acept = camino(4)
    ven = np.array([E.ventana_siguiente(acept)])
    x2 = _azar(rng, (3, D))
    out2, _ = E.sk59_emu(x2, nuevo, w, [1], qsl=np.array([0, 3]), ventana=ven,
                         maxl=MAXL)
    ref2, _ = _de_a_uno(estado.copy(), w, np.concatenate([x[acept], x2]))
    assert np.array_equal(out2, ref2[len(acept):])
    # en lista la ventana compactada es la de upstream (r = nacc - 1)
    assert E.ventana_siguiente(range(4)) == list(range(3, 12))


def test_fmax_igual_en_kernel_emulacion_y_host():
    from vllm.idiotsavant import ple_conv_q4

    fmax = int(re.search(r"^#define FMAX (\d+)$", FUENTE.read_text(), re.M)[1])
    assert fmax == E.FMAX == ple_conv_q4.FMAX == 8


@toolkit
def test_contrato_y_recursos():
    orden = [sys.executable, str(RAIZ / "tools/idiotsavant/ptx_sin_fp.py"), str(FUENTE)]
    r = subprocess.run(orden + ["--estricto"], capture_output=True, text=True, cwd=RAIZ)
    assert r.returncode == 0, r.stdout + r.stderr
    from vllm.idiotsavant.kernels.ptx_lab import Kernel

    rec = Kernel("sk59_ple_conv.cu", "sk59_ple_conv", warps=4).recursos()
    assert rec["derrame_st"] == rec["derrame_ld"] == 0, rec


def _capa(spec=7):
    return types.SimpleNamespace(conv_kernel_size=4, short_conv_dilation=3,
                                 num_spec_tokens=spec, prefix="model.layers.1.ple")


def test_host_errores_y_prefill(monkeypatch):
    from vllm import forward_context
    from vllm.idiotsavant import ple_conv_q4

    with pytest.raises(NotImplementedError, match="hasta 8 filas"):
        ple_conv_q4.comprobar(_capa(spec=8))
    md = types.SimpleNamespace(num_prefills=1, spec_sequence_masks=None, num_decodes=0)
    ctx = types.SimpleNamespace(attn_metadata={"model.layers.1.ple": md})
    monkeypatch.setattr(forward_context, "get_forward_context", lambda: ctx)
    x = torch.zeros(4, D, dtype=torch.bfloat16)
    assert ple_conv_q4.conv(_capa(), x, x) is False          # prefill: torch
    md.num_prefills, md.spec_sequence_masks, md.num_decodes = 0, object(), 1
    with pytest.raises(NotImplementedError, match="a la vez"):
        ple_conv_q4.conv(_capa(), x, x)


@pytest.mark.parametrize("texto, ok", [
    ("".join(f"(Worker_TP{r} pid=3) INFO [ple_conv_q4.py:60] [Q4 PLE conv] "
             f"model.layers.1.ple: sk59 en decode y verificacion (hasta 8 filas por "
             f"pedido, 7 borradores); prefill por torch\n" for r in (0, 1)), True),
    ("(Worker_TP0 pid=3) INFO [Q4 PLE conv] model.layers.1.ple: sk59 en decode y "
     "verificacion (hasta 8 filas por pedido, 7 borradores)\n", False),
    ("NotImplementedError: VLLM_Q4_PLE_CONV_SK=1: sk59 verifica hasta 8 filas\n",
     False),
])
def test_fila_del_panel(texto, ok):
    assert llave.revisar_texto(texto, 1)[0] is ok


def test_host_rechaza_formas(monkeypatch):
    """Salida de otro dtype o forma, o pesos de otro D: error, no repliegue."""
    from vllm import forward_context
    from vllm.idiotsavant import ple_conv_q4
    from vllm.model_executor.layers.mamba import mamba_utils

    md = types.SimpleNamespace(num_prefills=0, spec_sequence_masks=None, num_decodes=1)
    ctx = types.SimpleNamespace(attn_metadata={"model.layers.1.ple": md})
    monkeypatch.setattr(forward_context, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(mamba_utils, "is_conv_state_dim_first", lambda: True)
    capa = _capa()
    capa.conv_state_len = E.VEN
    capa.kv_cache = [torch.zeros(2, D, CAP, dtype=torch.bfloat16)]
    capa.conv1d = types.SimpleNamespace(weight=torch.zeros(D, 1, 4,
                                                           dtype=torch.bfloat16))
    x = torch.zeros(1, D, dtype=torch.bfloat16)
    for malo in (x.float(), torch.zeros(2, D, dtype=torch.bfloat16)):
        with pytest.raises(NotImplementedError, match="salida"):
            ple_conv_q4.conv(capa, x, malo)
    capa.conv1d.weight = torch.zeros(D + 1, 1, 4, dtype=torch.bfloat16)
    with pytest.raises(NotImplementedError, match="pesos"):
        ple_conv_q4.conv(capa, x, x.clone())
