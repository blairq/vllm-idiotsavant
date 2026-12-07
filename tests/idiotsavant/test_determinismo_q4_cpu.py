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


# ───────────── volcado por capa (VLLM_Q4_VOLCADO_CAPAS) ─────────────
def _prefill(vc, dest, t, semilla, capas=3, tocar=None):
    """Un prefill de ``t`` filas: ``capas`` llamadas y el cierre; ``tocar`` = capa
    desde la que el estado cambia."""
    g = torch.Generator().manual_seed(semilla)
    h = torch.randn(t + 2, 8, generator=g).bfloat16()  # 2 filas de relleno
    qsl = torch.tensor([0, t])
    testigo = torch.zeros(1)
    for c in range(capas):
        hc = h.clone()
        if tocar is not None and c >= tocar:
            hc[t - 1, 0] += 0.5
        vc.volcar(hc, None if c == 0 else hc[:, :4], qsl, c, testigo, str(dest))
    return vc.volcar(h, None, qsl, -1, testigo, str(dest))


def test_volcado_guarda_la_ultima_fila_real_por_capa(tmp_path, monkeypatch):
    from vllm.idiotsavant import volcado_capas_q4 as vc

    monkeypatch.setattr(vc, "_n", [0])
    monkeypatch.setattr(vc, "_filas", {})
    ruta = _prefill(vc, tmp_path, 5, 0)
    assert ruta.name == "r0_00000_T5.npz"
    with np.load(ruta) as z:
        assert z["capas"].tolist() == [0, 1, 2] and int(z["T"]) == 5
        assert z["h"].shape == (3, 8) and z["b"].shape == (3, 4)
        assert not z["b"][0].any()  # capa 0 sin bloque pendiente: ceros
    # decode (una fila): no hace nada
    h1 = torch.zeros(1, 8)
    assert vc.volcar(h1, None, torch.tensor([0, 1]), 0, torch.zeros(1), "x") is None
    assert vc.volcar(h1, None, torch.tensor([0, 1]), -1, torch.zeros(1), "x") is None
    monkeypatch.setattr(vc, "_n", [vc.TOPE])
    with pytest.raises(RuntimeError, match="mas de"):
        _prefill(vc, tmp_path, 5, 0)


def test_comparar_volcados_dice_la_capa(tmp_path, monkeypatch):
    from vllm.idiotsavant import volcado_capas_q4 as vc

    monkeypatch.setattr(vc, "_n", [0])
    monkeypatch.setattr(vc, "_filas", {})
    _prefill(vc, tmp_path, 7, 1)            # otro largo: no cuenta
    for semilla, tocar in ((0, None), (0, None), (0, 2)):
        _prefill(vc, tmp_path, 5, semilla, tocar=tocar)
    # el rango 1 sin volcados
    p = PanelFalso()
    filas = ld.comparar_volcados(tmp_path, 5, p)
    assert filas[0].startswith("volcado      MAL r0 3 prefills de 5: 1 vs 0: iguales; "
                               "2 vs 0: capa 2 (h, 0.5)")
    assert filas[1].startswith("volcado      MAL r1: 0 prefills")


def test_volcado_en_el_modelo_y_fila_de_carga():
    import inspect

    from vllm.models.qwen4_exp.nvidia import model as M

    fuente = inspect.getsource(M.Qwen4ExpModel.forward)
    assert fuente.count("torch.ops.vllm.q4_volcado_capa(") == 2
    assert fuente.count("if self._q4_volcado:") == 2
    log = "".join(f"(Worker_TP{r} pid=1) INFO [model.py:490] [Q4 volcado] por capa, "
                  "ultimo token de cada prefill, en /d/t/adj/S_volcado\n"
                  for r in (0, 1))
    ok, fila = ld.revisar_texto_volcado(log)
    assert ok and "rangos [0, 1] en /d/t/adj/S_volcado" in fila
    assert not ld.revisar_texto_volcado(log.splitlines()[0])[0]


class PanelFalso:
    def __init__(self):
        self.filas = []

    def anotar(self, texto):
        self.filas.append(texto)
