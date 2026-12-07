"""Las dos llaves de diagnostico del determinismo (fila 17 del TODO), en CPU:

- ``topk_estable`` (VLLM_Q4_QSA_TOPK_ESTABLE): la misma seleccion que persistent_topk
  (los k mayores de las primeras ``lengths[r]`` columnas; con ``lengths[r] <= k``,
  0..len-1 y -1) como conjunto, contra una referencia en numpy; determinista con
  empates (indice menor) y en orden creciente; el despacho de
  ``qsa_select_paged_tokens`` la usa con la llave y no llama a persistent_topk.
- las filas del panel de las dos llaves.
"""

import pathlib
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]
                       / "tools" / "idiotsavant" / "qwen4_looped"))
import llave_determinismo_q4 as ld  # noqa: E402
import llaves_q4  # noqa: E402

from vllm.models.qwen4_exp.nvidia.ops import qsa as Q  # noqa: E402


def _ref(logits, lengths, k):
    out = []
    for fila, n in zip(logits, lengths):
        n = int(n)
        if n <= k:
            sel = list(range(n))
        else:
            # mayor primero, empate por indice menor
            sel = sorted(sorted(range(n), key=lambda i: (-fila[i], i))[:k])
        out.append(sel + [-1] * (k - len(sel)))
    return np.array(out, dtype=np.int32)


@pytest.mark.parametrize("semilla", [0, 1, 2])
def test_igual_a_la_referencia_con_empates_y_largos(semilla):
    g = torch.Generator().manual_seed(semilla)
    rows, cols, k = 7, 300, 32
    # valores en pocos niveles: muchos empates en el umbral
    logits = torch.randint(0, 6, (rows, cols), generator=g).float()
    lengths = torch.tensor([0, 5, 32, 33, 100, 299, 300], dtype=torch.int32)
    out = torch.empty((rows, k), dtype=torch.int32)
    Q.topk_estable(logits, lengths, k, out)
    assert np.array_equal(out.numpy(), _ref(logits.numpy(), lengths.numpy(), k))
    # las columnas fuera de largo no cuentan aunque sean las mayores
    logits2 = logits.clone()
    logits2[:, 250:] = 1e9
    out2 = torch.empty_like(out)
    Q.topk_estable(logits2, lengths, k, out2)
    assert np.array_equal(out2[:5].numpy(), out[:5].numpy())


def test_menos_columnas_que_k():
    logits = torch.tensor([[3.0, 1.0, 2.0]])
    out = torch.empty((1, 5), dtype=torch.int32)
    Q.topk_estable(logits, torch.tensor([3], dtype=torch.int32), 5, out)
    assert out.tolist() == [[0, 1, 2, -1, -1]]


def test_el_despacho_usa_la_estable_con_la_llave():
    """qsa_select_paged_tokens pide CUDA y Triton: se mira el despacho en la fuente
    (con la llave, topk_estable y no el kernel; sin ella, el kernel de siempre)."""
    import inspect

    fuente = inspect.getsource(Q.qsa_select_paged_tokens)
    llave = fuente.index("if envs.VLLM_Q4_QSA_TOPK_ESTABLE:")
    assert llave < fuente.index("topk_estable(") < fuente.index("else:", llave)
    assert fuente.index("else:", llave) < fuente.index("topk_op(")


_LOG = ("(Worker_TP0 pid=1) INFO 12-07 [qsa.py:800] [Q4 QSA topk] rango 0: seleccion "
        "estable por torch.sort (primera con 1502 filas, 640 columnas, k 128)\n"
        "(Worker_TP1 pid=2) INFO 12-07 [qsa.py:800] [Q4 QSA topk] rango 1: seleccion "
        "estable por torch.sort (primera con 1502 filas, 640 columnas, k 128)\n"
        "(Worker_TP0 pid=1) INFO [force_first_config.py:77] [triton-autotune-disabled] "
        "kernel=chunk_fwd_kernel_o configs=16 picked_index=0 picked=BK: 32\n"
        "(Worker_TP0 pid=1) INFO [force_first_config.py:77] [triton-autotune-disabled] "
        "kernel=l2norm_fwd_kernel configs=4 picked_index=0 picked=num_warps: 1\n"
        "(Worker_TP1 pid=2) INFO [force_first_config.py:77] [triton-autotune-disabled] "
        "kernel=chunk_fwd_kernel_o configs=16 picked_index=0 picked=BK: 32\n")


def test_filas_del_panel():
    ok, fila = ld.revisar_texto_topk(_LOG)
    assert ok and fila.startswith("llave QSA topk ok ")
    assert "r1: primera con 1502" in fila
    ok, fila = ld.revisar_texto_fijo(_LOG)
    assert ok and "r0: 2 kernels; r1: 1 kernels" in fila
    solo0 = "\n".join(ln for ln in _LOG.splitlines() if "TP1" not in ln)
    assert not ld.revisar_texto_topk(solo0)[0]
    assert not ld.revisar_texto_fijo(solo0)[0]
    vacio = ld.revisar_texto_fijo("")[1]
    assert vacio.endswith("ninguna linea [triton-autotune-disabled]")


def test_llaves_registradas_y_fuera_de_la_candidata():
    sufijos = {ll.sufijo: ll for ll in llaves_q4.LLAVES}
    assert sufijos["qsa_topk_estable"].variable == "VLLM_Q4_QSA_TOPK_ESTABLE"
    assert sufijos["triton_fijo"].variable == "VLLM_TRITON_FORCE_FIRST_CONFIG"
    assert not {"qsa_topk_estable", "triton_fijo"} & set(llaves_q4.CANDIDATA["llaves"])
