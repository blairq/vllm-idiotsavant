# SPDX-License-Identifier: Apache-2.0
"""Sin placa: VLLM_Q4_EMB_P2P y VLLM_Q4_PLE_P2P (vllm/idiotsavant/cruces_q4.py).

La cuenta de SK-96 (sk96_emu.py: la formula de 4 bytes por registro contra la suma
uint8 con vuelta, todos los pares de bytes en las cuatro posiciones), sus lineas, y el
cableado: con 1 a 63 filas el cruce va por P2P propio, con 64 o mas por el camino de
hoy, sin P2P es error, y las filas del panel. El kernel contra esta cuenta y contra NCCL
se prueba en test_cruces_q4.py (dos placas).
"""

import pathlib
import shutil
import subprocess
import sys
import types

import numpy as np
import pytest
import torch

RAIZ = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "tools/idiotsavant/qwen4_looped"))

import llave_rapidas_q4 as ll  # noqa: E402
import sk96_emu as emu  # noqa: E402

from vllm.idiotsavant import ar_int8, ar_ll_q4, ar_q4, cruces_q4  # noqa: E402

FILA = cruces_q4.FILA_PLE


def test_la_formula_del_registro_es_la_suma_de_bytes():
    """Todos los pares (a, b) de un byte, en cada posicion del registro y con los
    otros tres bytes en valores que darian acarreo si pasara de un byte al otro."""
    a, b = np.meshgrid(np.arange(256, dtype=np.uint32), np.arange(256, dtype=np.uint32))
    a, b = a.reshape(-1), b.reshape(-1)
    for pos in range(4):
        for va, vb in ((0xFF, 0xFF), (0x80, 0x80), (0x7F, 0x01), (0x00, 0x00)):
            ra = np.full(a.shape, va * 0x01010101, np.uint32)
            rb = np.full(b.shape, vb * 0x01010101, np.uint32)
            mascara = np.uint32(~(0xFF << (8 * pos)) & 0xFFFFFFFF)
            ra = (ra & mascara) | (a << np.uint32(8 * pos))
            rb = (rb & mascara) | (b << np.uint32(8 * pos))
            assert np.array_equal(emu.sumar_registros(ra, rb).view(np.uint8),
                                  emu.sumar_bytes(ra, rb))
    r = np.random.default_rng(0)
    x0 = r.integers(0, 256, 3 * FILA, dtype=np.uint8)
    x1 = r.integers(0, 256, 3 * FILA, dtype=np.uint8)
    assert np.array_equal(emu.suma(x0, x1), emu.sumar_bytes(x0, x1))
    assert np.array_equal(emu.suma(x0, x1), emu.suma(x1, x0))


def test_la_fila_es_multiplo_de_16_bytes():
    from vllm.idiotsavant import ple_i4_q4

    assert FILA == ple_i4_q4.NH * (ple_i4_q4.FILA_SALIDA + 2) == 2080
    assert FILA % 16 == 0
    assert cruces_q4.FILAS * FILA // 16 <= ar_ll_q4._maxn16()
    assert cruces_q4.FILAS < ar_q4._FILAS_I8


def test_lineas_de_bytes():
    r = np.random.default_rng(1)
    x = r.integers(0, 256, 2 * FILA, dtype=np.uint8)
    lin = emu.lineas(x, 9)
    assert lin.shape == (2 * FILA // 8, 4) and emu.aceptar(lin, 9).all()
    assert np.array_equal(emu.datos(lin), x)
    vieja = emu.lineas(r.integers(0, 256, 2 * FILA, dtype=np.uint8), 7)
    for mitad in (0, 1):
        assert not emu.aceptar(emu.partir(lin, vieja, mitad), 9).any()


def test_con_un_solo_dueno_por_fila_queda_la_parte_del_dueno():
    r = np.random.default_rng(2)
    T = 8
    todo = r.integers(0, 256, (T, FILA), dtype=np.uint8)
    dueno = r.integers(0, 2, T)
    partes = [np.where((dueno == k)[:, None], todo, 0).astype(np.uint8)
              for k in range(2)]
    assert np.array_equal(emu.suma(partes[0], partes[1]), todo.reshape(-1))


def _ple(monkeypatch):
    llamadas = []
    monkeypatch.setattr(ar_ll_q4, "asegurar_inicializado", lambda: None)
    monkeypatch.setitem(ar_ll_q4._estado, "rank", 0)
    monkeypatch.setattr(cruces_q4, "suma_bytes",
                        lambda b: llamadas.append(("sk96", b.numel())) or b + 0)
    import vllm.distributed.communication_op as co

    monkeypatch.setattr(co, "tensor_model_parallel_all_reduce",
                        lambda b: llamadas.append(("generico", b.numel())) or b + 0)
    return llamadas


@pytest.mark.parametrize("filas, camino", [(1, "sk96"), (8, "sk96"), (63, "sk96"),
                                           (64, "generico"), (2048, "generico")])
def test_la_tabla_va_por_sk96_con_menos_de_64_filas(monkeypatch, filas, camino):
    llamadas = _ple(monkeypatch)
    buf = torch.zeros(filas * FILA, dtype=torch.int8)
    out = torch.ops.vllm.idiotsavant_q4_ple_p2p(buf)
    assert out.shape == buf.shape and llamadas == [(camino, filas * FILA)]


def test_la_tabla_sin_p2p_es_error(monkeypatch):
    _ple(monkeypatch)

    def sin_armar():
        raise RuntimeError("[Q4 AR LL] solo TP=2 (w=1)")

    monkeypatch.setattr(ar_ll_q4, "asegurar_inicializado", sin_armar)
    with pytest.raises(RuntimeError, match="AR LL"):
        cruces_q4._impl_ple(torch.zeros(FILA, dtype=torch.int8))


def _emb(monkeypatch, listo=True):
    llamadas = []
    monkeypatch.setattr(ar_q4, "asegurar_inicializado", lambda ancho: listo)
    monkeypatch.setattr(ar_q4, "sirve", lambda x: x.dtype == torch.bfloat16)
    monkeypatch.setitem(ar_q4._estado, "maxbytes", 1 << 30)
    monkeypatch.setitem(ar_q4._estado, "rank", 1)
    monkeypatch.setattr(ar_ll_q4, "pedido", lambda: False)
    monkeypatch.setattr(ar_q4, "all_reduce_exacto",
                        lambda x: llamadas.append(("p2p", tuple(x.shape))) or x + 0)
    monkeypatch.setattr(ar_int8, "_impl_exacto",
                        lambda x: llamadas.append(("hoy", tuple(x.shape))) or x + 0)
    return llamadas


@pytest.mark.parametrize("filas, camino", [(1, "p2p"), (16, "p2p"), (63, "p2p"),
                                           (64, "hoy"), (2048, "hoy")])
def test_el_embedding_va_por_p2p_con_menos_de_64_filas(monkeypatch, filas, camino):
    llamadas = _emb(monkeypatch)
    x = torch.zeros(filas, 2048, dtype=torch.bfloat16)
    out = torch.ops.vllm.idiotsavant_q4_emb_p2p(x)
    assert out.shape == x.shape and llamadas == [(camino, (filas, 2048))]


def test_el_embedding_sin_p2p_o_con_otra_forma_es_error(monkeypatch):
    _emb(monkeypatch, listo=False)
    with pytest.raises(RuntimeError, match="no esta armado"):
        cruces_q4._impl_emb(torch.zeros(2, 2048, dtype=torch.bfloat16))
    _emb(monkeypatch)
    with pytest.raises(RuntimeError, match="no entra"):
        cruces_q4._impl_emb(torch.zeros(2, 2048, dtype=torch.float16))


def _capa_emb(**cambios):
    base = dict(tp_size=2, use_fused_embedding=True, embedding_dim=2048,
                weight=torch.zeros(4, 2048, dtype=torch.bfloat16))
    return types.SimpleNamespace(**{**base, **cambios})


def test_exigir_al_armar():
    assert cruces_q4.exigir_emb(_capa_emb()) is True
    assert cruces_q4.exigir_emb(_capa_emb(tp_size=1)) is False
    for cambios, motivo in ((dict(tp_size=4), "TP=4"),
                            (dict(use_fused_embedding=False), "fundido"),
                            (dict(weight=torch.zeros(4, 2048)), "no bf16"),
                            (dict(embedding_dim=100), "ancho 100")):
        with pytest.raises(ValueError, match=motivo):
            cruces_q4.exigir_emb(_capa_emb(**cambios))

    def ple(tp, sk90=True):
        return types.SimpleNamespace(
            sk90=sk90, ngram_embedding=types.SimpleNamespace(tp_size=tp))

    assert cruces_q4.exigir_ple(ple(2)) is True
    assert cruces_q4.exigir_ple(ple(1)) is False
    with pytest.raises(ValueError, match="SK-90"):
        cruces_q4.exigir_ple(ple(2, sk90=False))
    with pytest.raises(ValueError, match="TP=4"):
        cruces_q4.exigir_ple(ple(4))


def test_buscar_suma_por_el_op_de_la_tabla(monkeypatch):
    """``ple_i4_q4.buscar`` con ``ple_p2p``: la suma es el op de SK-96 y no el
    all-reduce generico; apagada, el generico como siempre."""
    import vllm.distributed as dist
    import vllm.models.qwen4_exp.nvidia.ple_layer  # noqa: F401  (registra el op)
    from vllm.idiotsavant import ple_i4_q4

    llamadas = _ple(monkeypatch)
    monkeypatch.setattr(dist, "tensor_model_parallel_all_reduce",
                        lambda b: llamadas.append(("generico", b.numel())) or b + 0)

    def llenar(x, qsl, ctx, buf, nombre):
        buf.fill_(1)
        buf[x.shape[0] * 16 * 128:].view(torch.float16).fill_(0.5)

    monkeypatch.setattr(torch.ops.vllm, "qwen4_exp_compute_ple_ngram_ids", llenar)
    ids = torch.zeros(3, dtype=torch.int64)
    for p2p, camino in ((True, "sk96"), (False, "generico")):
        emb = types.SimpleNamespace(
            ple_p2p=p2p, layer_name="capa",
            ngram_embedding=types.SimpleNamespace(tp_size=2))
        del llamadas[:]
        out = ple_i4_q4.buscar(emb, ids, None, None)
        assert llamadas == [(camino, 3 * FILA)]
        assert out.shape == (3, 16 * 128) and bool((out == 0.5).all())


def test_filas_del_panel_y_llaves():
    import llaves_q4

    ok, fila = ll.revisar_emb_p2p_texto(
        "[Q4 EMB P2P] rango 0: primera suma del embedding por P2P (8 filas)\n"
        "[Q4 EMB P2P] rango 1: primera suma del embedding por P2P (8 filas)\n")
    assert ok and fila.startswith("llave emb p2p ok "), fila
    ok, fila = ll.revisar_emb_p2p_texto(
        "[Q4 EMB P2P] rango 0: primera suma del embedding por P2P (8 filas)\n")
    assert not ok and "MAL" in fila
    ok, fila = ll.revisar_ple_p2p_texto(
        "[Q4 PLE P2P] rango 1: primera suma de la tabla por SK-96 (1 filas)\n"
        "[Q4 PLE P2P] rango 0: primera suma de la tabla por SK-96 (1 filas)\n")
    assert ok and fila.startswith("llave ple p2p ok "), fila
    assert not ll.revisar_ple_p2p_texto("")[0]
    por_variable = {x.variable: x for x in llaves_q4.LLAVES}
    assert por_variable["VLLM_Q4_EMB_P2P"].pide == ("ar_moe_i8",)
    assert por_variable["VLLM_Q4_PLE_P2P"].pide == ("ple_int4",)
    # DECISIONES 65 (08-12): mismos bits y mas rapidas en la placa, entran.
    assert {"emb_p2p", "ple_p2p"} <= set(llaves_q4.CANDIDATA["llaves"])


@pytest.mark.skipif(shutil.which("nvcc") is None, reason="sin nvcc")
def test_sk96_sin_punto_flotante():
    r = subprocess.run(
        [sys.executable, str(RAIZ / "tools/idiotsavant/ptx_sin_fp.py"),
         str(RAIZ / "vllm/idiotsavant/kernels/cuda/sk96_suma_u8.cu"), "--estricto"],
        capture_output=True, text=True, cwd=RAIZ)
    assert r.returncode == 0, r.stdout + r.stderr
    assert sum("ptx ok, sass ok" in x for x in r.stdout.splitlines()) == 1, r.stdout
