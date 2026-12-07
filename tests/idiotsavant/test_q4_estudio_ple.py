"""estudio_ple.py: la cuenta de las filas de n-gramas y las medidas de la tabla."""

import importlib.util
import pathlib

import numpy as np
import pytest
import torch

pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")

_AQUI = pathlib.Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "q4_ref", _AQUI / "test_q4_referencia.py")
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)
est = base.herramienta("estudio_ple")


class _Capturar(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("weight", torch.empty(0), persistent=False)

    def forward(self, ids):
        self.ids = ids.clone()
        return torch.zeros(*ids.shape, 1)


def test_filas_iguales_a_las_de_transformers():
    """ids_ngram da las filas que busca la capa de transformers, con EOS adentro (el
    corte de segmento) y al principio (contexto sin cache)."""
    modelo = base.modelo_chico()
    cfg = modelo.config
    emb = modelo.model.layers[1].ple.ple_embedding
    ids = base.ventanas().copy()
    ids[0, 7] = ids[1, 20] = base.EOS
    cap = _Capturar()
    emb.ngram_embedding = cap
    emb(torch.from_numpy(ids), None)
    disp = {
        "layer_multipliers": emb.layer_multipliers.numpy(),
        "ngram_heads_vocab_sizes": emb.ngram_heads_vocab_sizes.numpy(),
        "ngram_heads_offsets": emb.ngram_heads_offsets.numpy(),
        "eos": base.EOS, "ngram_size": cfg.ngram_size,
        "heads_per_ngram": cfg.heads_per_ngram,
    }
    np.testing.assert_array_equal(est.ids_ngram(ids, disp), cap.ids.numpy())
    g2, g3 = est.ngramas(ids, disp)
    assert g2.shape == (ids.size, 2) and g3.shape == (ids.size, 3)
    assert (g3[:, 0] == ids.reshape(-1)).all()


def test_choques_cuenta_ngramas_distintos_en_la_misma_fila():
    filas = np.array([5, 5, 5, 9])
    grams = np.array([[1, 2], [1, 2], [3, 4], [1, 2]])
    assert est.choques(filas, grams) == (2, 2, 1)


def test_bytes_e4m3():
    b = torch.tensor([0.0, -0.0, 448.0, -448.0, 2.0**-9, 1.0, -1.5]).to(
        torch.float8_e4m3fn).view(torch.uint8).numpy()
    c = est.bytes_e4m3(np.append(b, [0x7F]))
    assert (c["cero"], c["saturado"], c["subnormal"], c["nan"]) == (2, 2, 1, 1)
    assert c["exponente"][7] == 2 and sum(c["exponente"]) == 8


def test_int8_rotada_baja_el_error_con_un_pico_y_fp8_global():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(64, 128, generator=g)
    x[:, 3] *= 40
    sg = est.cuant.signos(128)
    e = lambda y: float((y - x).norm() / x.norm())  # noqa: E731
    assert e(est.int8_fila_rotada(x, sg)) < 0.5 * e(est.int8_fila(x))
    esc = float(x.abs().max()) / 448
    f8 = est.fp8_global(x, esc)
    assert torch.equal(est.fp8_global(f8, esc), f8)
    err = est.Errores()
    err.agregar(x, {"a": x, "b": f8})
    r = err.resumen()
    assert r["a"]["rel_total"] == 0 and 0 < r["b"]["rel_total"] < 0.05


def test_pq_estructura_y_compresion():
    """k-means/PQ: con subvectores mas cortos (mas bits) baja el error y los codigos
    salen de los centros; la estructura ve una fila de rango bajo; zstd y lzma
    comprimen bytes repetidos."""
    g = torch.Generator().manual_seed(0)
    x = torch.randn(4096, 16, generator=g)
    e = {}
    for sub in (8, 4):
        cb = est.ajustar_pq(x, sub, k=64, iters=5)
        assert cb.shape == (16 // sub, 64, sub)
        y = est.pq(x, cb)
        assert all(torch.isin(y[:, p * sub], cb[p, :, 0]).all() for p in range(len(cb)))
        e[sub] = float((y - x).norm() / x.norm())
    assert e[4] < e[8] < 1
    bajo = torch.randn(2048, 2, generator=g) @ torch.randn(2, 16, generator=g)
    r = est.estructura(bajo + 1e-3 * torch.randn(2048, 16, generator=g))
    assert r["centrada"]["dims_90_99_999"][1] <= 2
    c = est.comprimir(bytes(10_000))
    assert c["zstd19"] < 100 and c["lzma9"] < 200
