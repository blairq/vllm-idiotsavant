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
@pytest.fixture
def vc(monkeypatch, tmp_path):
    from vllm.idiotsavant import volcado_capas_q4 as m

    monkeypatch.setattr(m, "_estado", {"T": None, "n": 0, "destino": ""})
    monkeypatch.setattr(m, "_reg", {})
    monkeypatch.setenv("VLLM_Q4_VOLCADO_CAPAS", str(tmp_path))
    return m


def _paso(vc, t, semilla, tocar=None, filas_relleno=2):
    """Un paso de ``t`` filas con dos capas y tres etapas; ``tocar`` = (capa, etapa,
    fila) donde se suma 0,5."""
    g = torch.Generator().manual_seed(semilla)
    vc.abrir(torch.tensor([0, t]), t + filas_relleno)
    for capa in range(2):
        for etapa in ("lect_att", "router_ids", "moe"):
            if etapa == "router_ids":
                x = torch.randint(0, 9, (t + filas_relleno, 3), generator=g)
            else:
                x = torch.randn(t + filas_relleno, 8, generator=g).bfloat16()
            if tocar is not None and tocar[:2] == (capa, etapa):
                x = x.clone()
                x[tocar[2]] += 1 if etapa == "router_ids" else 0.5
            vc.registrar(capa, etapa, x)
    return vc.cerrar()


def test_volcado_guarda_etapas_huella_y_ultima_fila(vc, tmp_path, monkeypatch):
    ruta = _paso(vc, 5, 0)
    assert ruta.name == "r0_00000_T5.npz"
    d = ld.leer_volcado(ruta)
    assert set(d) == {(c, e) for c in range(2) for e in ("lect_att", "router_ids",
                                                          "moe")}
    assert d[(0, "moe")]["fila"].shape == (8,) and d[(0, "moe")]["suma"].shape == (5,)
    assert d[(1, "router_ids")]["fila"].dtype == np.int64
    # decode (una fila): nada
    vc.abrir(torch.tensor([0, 1]), 1)
    vc.registrar(0, "moe", torch.zeros(1, 8))
    assert vc.cerrar() is None
    # en una captura de grafo CUDA: nada, sin tocar la placa
    monkeypatch.setattr(vc, "_capturando", lambda: True)
    vc.abrir(torch.tensor([0, 5]), 5)
    vc.registrar(0, "moe", torch.zeros(5, 8))
    assert vc.cerrar() is None
    monkeypatch.setattr(vc, "_capturando", lambda: False)
    vc._estado["n"] = vc.TOPE
    with pytest.raises(RuntimeError, match="mas de"):
        _paso(vc, 5, 0)


def test_comparar_dice_capa_etapa_y_posicion(vc, tmp_path):
    _paso(vc, 7, 1)                                  # otro largo: no cuenta
    _paso(vc, 5, 0)
    _paso(vc, 5, 0)
    _paso(vc, 5, 0, tocar=(1, "lect_att", 2))        # nace en la fila 2, no la ultima
    p = PanelFalso()
    textos = {}
    filas = ld.comparar_volcados(tmp_path, 5, p,
                                 adjunto=lambda s, x: textos.setdefault(s, x) and None)
    assert filas[0] == "volcado      ok  r0 1v0: sin diferencia"
    assert filas[1] == ("volcado      MAL r0 2v0: capa 1 lect_att: ultimo token igual, "
                        "nace en pos 2/5 (1 pos)")
    assert filas[2].startswith("volcado      MAL r1: 0 prefills")
    assert filas[3] == "volcado      primera: r0 2v0 capa 1 lect_att"
    assert "capa 1 lect_att" in textos["volcado"]


def test_detalle_con_expertos_y_lugar_en_el_bloque(vc, tmp_path):
    """El adjunto dice los expertos del token donde nace y en que bloque y lugar del
    orden por experto cae cada slot."""
    t = 6
    ids = torch.tensor([[k % 4, 256] for k in range(t)])        # 2 slots
    orden = torch.tensor([0, 4, 8, 99, 2, 6, 10, 99, 1, 3, 5, 7, 9, 11, 99, 99])
    for tocar in (None, 0.5):
        vc.abrir(torch.tensor([0, t]), t)
        vc.registrar(0, "router_ids", ids)
        vc.registrar(0, "router_pesos", torch.full((t, 2), 0.25))
        vc.registrar(0, "moe_orden", orden.view(1, -1))
        x = torch.zeros(t, 4)
        if tocar:
            x[4, 0] = tocar
        vc.registrar(0, "moe_c3", x)
        vc.cerrar()
    textos = {}
    ld.comparar_volcados(tmp_path, t, PanelFalso(), n=2,
                         adjunto=lambda s, x: textos.setdefault(s, x) and None)
    assert "capa 0 moe_c3: ultimo token igual, nace en pos 4/6" in textos["volcado"]
    # bloque_marlin(6) = 16: el slot 0 del token 4 (fila 8) esta en el lugar 2
    assert ("token 4 capa 0: expertos [0, 256] pesos ['0.25', '0.25']; bloque 16, "
            "bloque:lugar de cada slot ['0:2', '0:12']") in textos["volcado"]


def test_comparar_dice_si_son_ids(vc, tmp_path):
    _paso(vc, 5, 0)
    _paso(vc, 5, 0, tocar=(0, "router_ids", 4))
    p = PanelFalso()
    filas = ld.comparar_volcados(tmp_path, 5, p, n=2)
    assert filas[0] == ("volcado      MAL r0 1v0: capa 0 router_ids (ids): ultimo "
                        "token 3 ids distintos, nace en pos 4/5 (1 pos)")


def _correr_chico(hf, fork, vc_, ids):
    with torch.no_grad(), hf.set_forward_context(None, vc_):
        fork(input_ids=ids, positions=torch.arange(ids.numel()),
             query_start_loc=torch.tensor([0, ids.numel()]),
             ngram_context=torch.full((1, 2), hf.EOS))


def test_modelo_chico_dos_pasadas_y_una_perturbacion(vc, tmp_path, monkeypatch):
    """El modelo chico con la llave: dos pasadas iguales no difieren; sumar algo en la
    fila 3 de la salida del MoE de la capa 1 se ubica ahi (capa 1, moe, pos 3), con
    todo lo anterior igual."""
    import test_q4_vllm_vs_hf as hf

    from vllm.model_executor.model_loader.utils import process_weights_after_loading

    monkeypatch.setattr(vc, "ACTIVO", True)
    with pytest.MonkeyPatch.context() as mp:
        hf.sustituir(mp)
        oraculo = hf.armar_oraculo()
        fork, vc_ = hf.armar_fork()
        fork.load_weights(hf.pesos_como_checkpoint(oraculo))
        process_weights_after_loading(fork, vc_.model_config, torch.device("cpu"))
        ids = torch.randint(0, 200, (9,), generator=torch.Generator().manual_seed(0))
        _correr_chico(hf, fork, vc_, ids)
        _correr_chico(hf, fork, vc_, ids)
        mlp = fork.model.layers[1].mlp
        original = mlp.forward

        def tocado(x, *a, **k):
            y = original(x, *a, **k).clone()
            y[3] += 1e-3
            return y

        mp.setattr(mlp, "forward", tocado)
        _correr_chico(hf, fork, vc_, ids)
    a, b, c = (ld.leer_volcado(r) for r in sorted(tmp_path.glob("r0_*_T9.npz")))
    etapas = {e for _, e in a}
    assert {"lect_att", "att", "lect_moe", "moe", "salida_h", "salida_b"} <= etapas
    assert ld.diferencias(a, b) == []
    d = ld.diferencias(a, c)
    assert (d[0]["capa"], d[0]["etapa"], d[0]["pos"]) == (1, "moe", 3)
    assert not d[0]["ultima"]


def test_volcado_en_el_modelo_y_fila_de_carga():
    import inspect

    from vllm.models.qwen4_exp.nvidia import model as M

    capa = inspect.getsource(M.Qwen4ExpDecoderLayer.forward)
    for etapa in ("ple", "lect_att", "att", "lect_moe", "moe_pre", "moe"):
        assert f'"{etapa}"' in capa, etapa
    assert inspect.getsource(M.Qwen4ExpForCausalLM.forward).count("_volcado.") == 4
    log = "".join(f"(Worker_TP{r} pid=1) INFO [model.py:490] [Q4 volcado] por capa y "
                  "etapa, cada prefill, en /d/t/adj/S_volcado\n" for r in (0, 1))
    ok, fila = ld.revisar_texto_volcado(log)
    assert ok and "rangos [0, 1] en /d/t/adj/S_volcado" in fila
    assert not ld.revisar_texto_volcado(log.splitlines()[0])[0]


class PanelFalso:
    def __init__(self):
        self.filas = []

    def anotar(self, texto):
        self.filas.append(texto)


# ───────────── orden por experto estable (VLLM_Q4_MOE_ORDEN_ESTABLE) ─────────────
def _alinear(ids: np.ndarray, bloque: int, expertos: int, rng, largo_extra: int = 7):
    """Lo que deja moe_align_block_size: por experto (creciente) un tramo de bloques
    seguidos con sus ids planos en un orden cualquiera (``rng``) y el relleno
    (centinela = ids.size) al final; ``eids`` el experto de cada bloque; mas alla de
    npp, centinela y eids con basura."""
    plano = ids.reshape(-1)
    c = plano.size
    orden, eids = [], []
    for e in range(expertos):
        mios = np.flatnonzero(plano == e)
        if not mios.size:
            continue
        rng.shuffle(mios)
        nb = -(-mios.size // bloque)
        orden += mios.tolist() + [c] * (nb * bloque - mios.size)
        eids += [e] * nb
    npp = len(orden)
    orden += [c] * largo_extra
    eids += [int(x) for x in rng.integers(0, expertos, 3)]
    return (np.array(orden, np.int32), np.array(eids, np.int32), npp)


def _referencia(orden, eids, npp, bloque, c):
    salida = orden.copy()
    # por experto: los ids reales en orden creciente, el relleno al final del tramo
    inicio = 0
    while inicio < npp:
        e = eids[inicio // bloque]
        fin = inicio
        while fin < npp and eids[fin // bloque] == e:
            fin += bloque
        reales = np.sort(salida[inicio:fin][salida[inicio:fin] != c])
        salida[inicio:fin] = np.concatenate(
            [reales, np.full(fin - inicio - reales.size, c, np.int32)])
        inicio = fin
    return salida


@pytest.mark.parametrize("semilla", [0, 1, 2])
def test_orden_estable_contra_numpy(semilla):
    from vllm.idiotsavant import moe_q4

    rng = np.random.default_rng(semilla)
    T, k, expertos, bloque = 37, 3, 9, 16
    ids = np.stack([rng.choice(expertos, k, replace=False) for _ in range(T)])
    salidas = []
    for _ in range(2):                    # dos ordenes de atomicAdd distintos
        orden, eids, npp = _alinear(ids, bloque, expertos, rng)
        ref = _referencia(orden, eids, npp, bloque, ids.size)
        got = moe_q4.orden_estable(torch.from_numpy(orden), torch.from_numpy(eids),
                                   torch.tensor([npp], dtype=torch.int32), bloque,
                                   ids.size).numpy()
        np.testing.assert_array_equal(got, ref)
        np.testing.assert_array_equal(got[npp:], orden[npp:])
        salidas.append(got)
    np.testing.assert_array_equal(salidas[0], salidas[1])


def test_llave_moe_orden_y_su_fila(monkeypatch):
    from vllm.idiotsavant import moe_q4

    sufijos = {ll.sufijo: ll for ll in llaves_q4.LLAVES}
    assert sufijos["moe_orden_estable"].variable == "VLLM_Q4_MOE_ORDEN_ESTABLE"
    assert "moe_orden_estable" not in llaves_q4.CANDIDATA["llaves"]
    import inspect

    fuente = inspect.getsource(moe_q4.router_fork)
    assert "if envs.VLLM_Q4_MOE_ORDEN_ESTABLE:" in fuente
    log = "".join(f"(Worker_TP{r} pid=1) INFO [moe_q4.py:3] [Q4 MoE orden] rango {r}: "
                  "orden por experto estable (primera con 18496 posiciones, bloque "
                  "64)\n" for r in (0, 1))
    ok, fila = ld.revisar_texto_orden(log)
    assert ok and fila.startswith("llave MoE orden ok ")
    assert not ld.revisar_texto_orden(log.splitlines()[0])[0]


def test_fila_orden_exige_igual_con_la_llave(vc, tmp_path):
    t = 4
    for orden in ([1, 0, 2, 3], [0, 1, 2, 3], [0, 1, 2, 3]):
        vc.abrir(torch.tensor([0, t]), t)
        vc.registrar(0, "moe_orden", torch.tensor(orden).view(1, -1))
        vc.registrar(1, "moe_orden", torch.tensor([0, 1, 2, 3]).view(1, -1))
        vc.registrar(0, "moe", torch.zeros(t, 2))
        vc.cerrar()
    p = PanelFalso()
    filas = ld.comparar_volcados(tmp_path, t, p, exigir_orden=True)
    assert filas[0] == ("volcado      orden MAL r0: moe_orden distinto en 1 de 2 capas "
                        "(primera 0)")
    p = PanelFalso()
    filas = ld.comparar_volcados(tmp_path, t, p, n=2, exigir_orden=True)
    assert filas[0] == "volcado      orden ok  r0: moe_orden igual en las 2 capas"


# ───────────── SK-91 (VLLM_Q4_MOE_ORDEN_SK): emulacion y cableado ─────────────
def _ids8(T, rng, expertos=256):
    return np.stack([rng.choice(expertos, 8, replace=False) for _ in range(T)])


@pytest.mark.parametrize("T,b", [(1, 16), (5, 16), (36, 16), (36, 48), (17, 16)])
def test_sk91_emu_igual_a_la_fase_3_de_sk43bf(T, b):
    """Con las filas que entran en SK-43bf (<= 36) y bloque 16, SK-91 da lo mismo que su
    fase 3 (la del decode y la verificacion); con 48, el mismo formato."""
    import sk43bf_emu
    import sk91_emu

    rng = np.random.default_rng(T)
    ids8 = _ids8(T, rng)
    orden, eids, npp = sk91_emu.sk91(ids8, b)
    if b == 16:
        topk = np.concatenate([ids8, np.full((T, 1), 256)], axis=1)
        o2, e2, n2 = sk43bf_emu.indices(topk, 4)
        assert npp == n2
        np.testing.assert_array_equal(orden, o2)
        np.testing.assert_array_equal(eids, e2)
    assert npp % b == 0 and len(eids) == npp // b
    assert npp <= sk91_emu.capacidad(T, b)[0]


@pytest.mark.parametrize("semilla", [0, 1])
def test_sk91_emu_igual_al_orden_estable_de_moe_align(semilla):
    """Lo que deja moe_align_block_size (cualquier orden dentro del experto) ordenado
    por experto e id es SK-91."""
    import sk91_emu

    rng = np.random.default_rng(semilla)
    T, b = 1502, 64
    ids8 = _ids8(T, rng)
    topk = np.concatenate([ids8, np.full((T, 1), 256)], axis=1)
    orden, eids, npp = _alinear(topk, b, 257, rng)
    ref = _referencia(orden, eids, npp, b, topk.size)
    o91, e91, n91 = sk91_emu.sk91(ids8, b)
    assert n91 == npp
    np.testing.assert_array_equal(o91, ref[:npp])
    np.testing.assert_array_equal(e91, eids[: npp // b])


def test_llave_moe_orden_sk_y_su_fila(monkeypatch):
    import inspect

    from vllm.idiotsavant import moe_q4

    sufijos = {ll.sufijo: ll for ll in llaves_q4.LLAVES}
    ll = sufijos["moe_orden_sk"]
    assert ll.variable == "VLLM_Q4_MOE_ORDEN_SK" and ll.pide == ("router_sk",)
    assert "moe_orden_estable" in ll.excluye
    assert "moe_orden_sk" not in llaves_q4.CANDIDATA["llaves"]
    fuente = inspect.getsource(moe_q4.router_fork)
    assert fuente.index("VLLM_Q4_MOE_ORDEN_SK") < fuente.index("moe_align_block_size(")
    assert moe_q4.capacidad_sk91(1502, 64) == (1502 * 9 + 257 * 63,
                                               -(-(1502 * 9 + 257 * 63) // 64))
    log = "".join(f"(Worker_TP{r} pid=1) INFO [moe_q4.py:3] [Q4 MoE orden SK] rango "
                  f"{r}: SK-91 para el orden por experto con mas de 16 filas\n"
                  for r in (0, 1))
    ok, fila = ld.revisar_texto_orden_sk(log)
    assert ok and fila.startswith("llave MoE orden SK ok ")
    assert not ld.revisar_texto_orden_sk(log.splitlines()[0])[0]
    # sin --router-sk o con el sort: error al cargar, sin repliegue
    monkeypatch.setenv("VLLM_Q4_MOE_ORDEN_SK", "1")
    monkeypatch.setenv("VLLM_Q4_ROUTER_SK", "0")
    with pytest.raises(ValueError, match="pide"):
        moe_q4.al_cargar_91()
    monkeypatch.setenv("VLLM_Q4_ROUTER_SK", "1")
    monkeypatch.setenv("VLLM_Q4_MOE_ORDEN_ESTABLE", "1")
    with pytest.raises(ValueError, match="excluyentes"):
        moe_q4.al_cargar_91()


# ───────────── kernel_q4.py: lanzador de pruebas de kernel por el panel ─────────────
def test_kernel_q4_resumen_y_veredicto():
    import kernel_q4 as kq

    texto = "fila sk91 T=1 ...\n..F.\n2 failed, 9 passed, 1 skipped in 3.1s\n"
    c = kq.resumen(texto)
    assert c == {"passed": 9, "failed": 2, "skipped": 1, "error": 0}
    bien, fila = kq.veredicto("test_sk91.py", c, 1)
    assert not bien and fila == ("kernel test_sk91.py MAL 9 passed, 2 failed, "
                                 "1 skipped")
    bien, fila = kq.veredicto("test_sk91.py", kq.resumen("11 passed in 2s"), 0)
    assert bien and fila.startswith("kernel test_sk91.py ok  11 passed")
    assert not kq.veredicto("x", kq.resumen("1 skipped in 1s"), 0)[0]   # nada paso
    assert kq.veredicto("x", kq.resumen("3 passed"), 124)[1].endswith("(paso el tope)")
    assert kq.resumen("1 passed, 2 errors in 1s")["error"] == 2


def test_kernel_q4_sin_fondo_no_corre(monkeypatch):
    import kernel_q4 as kq

    monkeypatch.delenv("Q4_KERNEL_FONDO", raising=False)
    monkeypatch.setattr(sys, "argv", ["kernel_q4.py", "test_sk91.py"])
    with pytest.raises(SystemExit, match="--fondo"):
        kq.main()
    monkeypatch.setattr(sys, "argv", ["kernel_q4.py", "no_existe.py", "--fondo"])
    with pytest.raises(SystemExit, match="no existe"):
        kq.main()
