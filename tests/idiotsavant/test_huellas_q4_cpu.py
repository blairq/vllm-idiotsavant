"""--diag-huellas (vllm/idiotsavant/huellas_q4.py) en CPU: la huella contra una cuenta
independiente en enteros de Python, que cambie con un bit o con un cambio de lugar,
que no dependa de como se parte en tramos, el anillo, el volcado y la comparacion de
dos arranques, y la fila de la llave."""

import pathlib
import sys

import pytest
import torch

from vllm.idiotsavant import huellas_q4 as hq

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]
                       / "tools" / "idiotsavant" / "qwen4_looped"))

import llave_rapidas_q4  # noqa: E402
import llaves_q4  # noqa: E402


def _referencia(t: torch.Tensor) -> list[int]:
    """s1 (int64 con vuelta), s2 y palabras, palabra por palabra en Python."""
    ancho = t.element_size()
    crudo = t.contiguous().reshape(-1).view(torch.uint8).tolist()
    s1 = s2 = 0
    n = len(crudo) // ancho
    for i in range(n):
        w = int.from_bytes(bytes(crudo[i * ancho:(i + 1) * ancho]), "little",
                           signed=True)
        s1 += w
        s2 += (w % hq.P) * i % hq.P
    s1 = (s1 + 2**63) % 2**64 - 2**63
    return [s1, s2 % hq.P, n]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.int64,
                                   torch.int32, torch.int8, torch.bool])
def test_huella_igual_a_la_cuenta_en_python(dtype):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(37, 11, generator=g) * 1e3
    t = (x > 0) if dtype == torch.bool else x.to(dtype)
    assert hq.huella(t).tolist() == _referencia(t)


def test_huella_cambia_con_un_bit_y_con_un_cambio_de_lugar():
    t = torch.arange(64, dtype=torch.int32)
    h = hq.huella(t).tolist()
    bit = t.clone()
    bit[17] ^= 1 << 20
    assert hq.huella(bit).tolist()[:2] != h[:2]
    lugar = t.clone()
    lugar[[3, 40]] = lugar[[40, 3]]
    hl = hq.huella(lugar).tolist()
    assert hl[0] == h[0] and hl[1] != h[1]  # la suma sola no lo ve; s2 si


def test_huella_no_depende_de_los_tramos(monkeypatch):
    t = torch.randn(1000, generator=torch.Generator().manual_seed(1)).to(torch.bfloat16)
    entera = hq.huella(t).tolist()
    monkeypatch.setattr(hq, "TRAMO", 7)
    assert hq.huella(t).tolist() == entera == _referencia(t)


@pytest.fixture
def limpio(monkeypatch, tmp_path):
    monkeypatch.setenv("VLLM_Q4_DIAG_HUELLAS", "1")
    monkeypatch.setenv(hq.CARPETA, str(tmp_path))
    monkeypatch.setattr(hq, "_anillos", {})
    monkeypatch.setattr(hq, "_relojes", {})
    monkeypatch.setattr(hq, "_declarados", [])
    monkeypatch.setattr(hq, "_estado", {"pasos": 0, "copia": None, "visto": False,
                                        "stream": None})
    return tmp_path


def _arranque(puntos_por_paso, pasos, cambio=None):
    """Anota ``pasos`` pasos en CPU y devuelve lo que leeria la herramienta.
    ``cambio`` = (paso, punto): ahi el tensor lleva un bit distinto."""
    hq._anillos.clear()
    hq._relojes.clear()
    hq._preparar(torch.device("cpu"))
    for k in range(pasos):
        for p in puntos_por_paso:
            t = torch.full((4,), k, dtype=torch.int32)
            if cambio == (k, p):
                t[2] ^= 1
            hq.anotar(p, t)
        hq._relojes[None].add_(1)
    copia = {p: hq._anillos[(None, p)] for p in hq.PUNTOS}
    return {p: d for p, d in _leer(copia).items()}


def _leer(copia):
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        ruta = pathlib.Path(d) / "rango0.pt"
        hq._escribir(copia, ruta)
        return hq.leer(ruta)


def test_anillo_volcado_y_comparacion(limpio):
    puntos = ("tronco.lm_logits", "tronco.hidden", "borrador.propuestos")
    a = _arranque(puntos, 10)
    assert a["tronco.hidden"]["total"] == 10
    assert a["tronco.hidden"]["filas"][:, 3].tolist() == list(range(10))  # reloj
    assert hq.comparar(a, _arranque(puntos, 10))[0] is None
    b = _arranque(puntos, 10, cambio=(6, "tronco.hidden"))
    assert hq.comparar(a, b)[0] == (6, "tronco.hidden")
    # dos puntos distintos en el mismo paso: el primero en el orden de PUNTOS
    c = _arranque(puntos, 10, cambio=(6, "borrador.propuestos"))
    assert hq.comparar(b, c)[0] == (6, "tronco.hidden")
    # el paso manda sobre el orden: lm_head (antes en PUNTOS) distinto en el 8
    e = _arranque(puntos, 10, cambio=(8, "tronco.lm_logits"))
    assert hq.comparar(b, e)[0] == (6, "tronco.hidden")
    # un punto en un solo arranque
    d = _arranque(puntos[:2], 10)
    assert hq.comparar(a, d)[0][1] == "borrador.propuestos"


def test_anillo_da_la_vuelta(limpio, monkeypatch):
    monkeypatch.setattr(hq, "PASOS", 4)
    a = _arranque(("tronco.hidden",), 10)["tronco.hidden"]
    assert (a["total"], a["desde"]) == (10, 6)
    assert a["filas"][:, 3].tolist() == [6, 7, 8, 9]


def test_apagada_no_anota(monkeypatch):
    monkeypatch.delenv("VLLM_Q4_DIAG_HUELLAS", raising=False)
    monkeypatch.setattr(hq, "_anillos", {})
    hq.anotar("tronco.hidden", torch.zeros(3))
    assert hq._anillos == {}


def test_punto_desconocido_es_error(limpio):
    with pytest.raises(KeyError):
        hq.anotar("tronco.otro", torch.zeros(3))


def test_fila_y_llave_diag_huellas():
    linea = ("(Worker_TP{r} pid=1) INFO 12-08 12:00:00 [huellas_q4.py:1] [Q4 DIAG "
             "HUELLAS] dispositivo cuda:{r}: huellas por paso en /d/t/adj/x_huellas")
    dos = "\n".join(linea.format(r=r) for r in range(2))
    assert llave_rapidas_q4.revisar_diag_huellas_texto(dos)[0]
    assert not llave_rapidas_q4.revisar_diag_huellas_texto(linea.format(r=0))[0]
    assert not llave_rapidas_q4.revisar_diag_huellas_texto("")[0]
    ll = next(x for x in llaves_q4.LLAVES if x.sufijo == "diag_huellas")
    assert ll.variable == "VLLM_Q4_DIAG_HUELLAS" and ll.modos == ("dflash",)
    assert dict(ll.entorno) == {"Q4_DIAG_HUELLAS_DIR": "{adjuntos}/{sello}_huellas"}


def test_la_carpeta_no_entra_en_la_clave_de_torch_compile(monkeypatch):
    """Cada corrida tiene su sello: la carpeta va en Q4_DIAG_HUELLAS_DIR (fuera de
    VLLM_*) y no entra en compile_factors; la llave en 1 si entra, como toda
    VLLM_Q4_* prendida (test_huella_27b.py)."""
    import vllm.envs as envs

    monkeypatch.setenv("VLLM_Q4_DIAG_HUELLAS", "1")
    monkeypatch.setenv(hq.CARPETA, "/d/t/adj/a_huellas")
    a = envs.compile_factors()
    monkeypatch.setenv(hq.CARPETA, "/d/t/adj/b_huellas")
    assert envs.compile_factors() == a
    assert "VLLM_Q4_DIAG_HUELLAS" in a and hq.CARPETA not in a
    monkeypatch.delenv("VLLM_Q4_DIAG_HUELLAS")
    assert "VLLM_Q4_DIAG_HUELLAS" not in envs.compile_factors()


def test_prendida_sin_carpeta_es_error(monkeypatch):
    monkeypatch.setenv("VLLM_Q4_DIAG_HUELLAS", "1")
    monkeypatch.delenv(hq.CARPETA, raising=False)
    with pytest.raises(RuntimeError, match="Q4_DIAG_HUELLAS_DIR"):
        hq.carpeta()


def _total(punto):
    return int(hq._anillos[(None, punto)][1][0])


@pytest.mark.parametrize("n", [0, 1, 9])
def test_ganchos_con_las_formas_del_modelo(limpio, n):
    """Las formas que reciben los ganchos en el servidor (corrida del 08-12 12:20:
    ``last_sampled`` es [max_num_reqs, 1] y se juntaba con ``num_sampled``
    [max_num_reqs] en un cat: RuntimeError al arrancar). Rango mixto, filas vacias y
    una fila; ancho chico (la forma importa por el rango, no por el tamano)."""
    hq._preparar(torch.device("cpu"))
    H, R, K = 16, 4, 8
    bf = torch.bfloat16
    hq.entrada_borrador(
        estado=torch.zeros(64, H, dtype=bf),
        last_hidden_states=torch.ones(max(n, 1) + 3, H, dtype=bf),
        aux_hidden_states=[torch.ones(max(n, 1) + 3, H, dtype=bf) for _ in range(3)],
        num_sampled=torch.ones(R, dtype=torch.int32),
        num_rejected=torch.zeros(R, dtype=torch.int32),
        last_sampled=torch.zeros(R, 1, dtype=torch.int64),
        num_reqs=1, num_target_tokens=n)
    hq.entrada_borrador(torch.zeros(64, H, dtype=bf), torch.ones(4, H, dtype=bf), None,
                        torch.ones(R, dtype=torch.int32),
                        torch.zeros(R, dtype=torch.int32),
                        torch.zeros(R, 1, dtype=torch.int64), 1, n)
    with hq.como_borrador():
        hq.lm_head(torch.zeros(K, H, dtype=torch.int8), torch.ones(K, 1),
                   torch.zeros(K, 32, dtype=bf))
    hq.lm_head(torch.zeros(max(n, 1), H, dtype=torch.int8), torch.ones(max(n, 1)),
               torch.zeros(max(n, 1), 32, dtype=bf))
    hq.cabeza_borrador(torch.zeros(1, K, H, dtype=bf),
                       torch.zeros(K, 5, dtype=torch.int64), torch.zeros(K, 5))
    hq.anotar("borrador.propuestos", torch.zeros(1, K, dtype=torch.int64))
    for p in ("tronco.num_muestreados", "tronco.muestreado", "tronco.rechazados",
              "tronco.hidden", "borrador.estado"):
        assert _total(p) == 2, p
    assert [_total(f"tronco.tap{i}") for i in range(4)] == [1, 1, 1, 0]
    for p in ("tronco.lm_xq", "tronco.lm_sx", "tronco.lm_logits", "borrador.lm_xq",
              "borrador.lm_sx", "borrador.lm_logits", "borrador.cabeza_in",
              "borrador.candidatos", "borrador.candidatos_val", "borrador.propuestos"):
        assert _total(p) == 1, p
    filas = hq._anillos[(None, "tronco.hidden")][0]
    assert filas[0, 2].item() == n * H  # palabras: las filas pedidas, aunque sean 0
    # un solo tap como tensor (no lista): un punto, sin evaluar el tensor como bool
    hq.entrada_borrador(torch.zeros(64, H, dtype=bf), torch.ones(4, H, dtype=bf),
                        torch.ones(4, H, dtype=bf), torch.ones(R, dtype=torch.int32),
                        torch.zeros(R, dtype=torch.int32),
                        torch.zeros(R, 1, dtype=torch.int64), 1, n)
    assert [_total(f"tronco.tap{i}") for i in range(2)] == [2, 1]


def test_herramienta_todo_el_paso_y_prefills(limpio):
    """comparar_huellas --todo-el-paso N-M y --prefills ANCHO: todos los puntos de un
    paso con = o DISTINTO, y los pasos de lectura de prompt."""
    import comparar_huellas_q4 as ch

    puntos = ("tronco.lm_xq", "tronco.hidden", "borrador.estado")
    a = _arranque(puntos, 6)
    b = _arranque(puntos, 6, cambio=(4, "tronco.hidden"))
    lineas = ch.todo_el_paso(a, b, 3, 4, hq.PUNTOS)
    assert lineas[0] == ("paso 3: tronco.lm_xq 4 =; tronco.hidden 4 =; "
                         "borrador.estado 4 =")
    assert lineas[1] == ("paso 4: tronco.lm_xq 4 =; tronco.hidden 4 DISTINTO; "
                         "borrador.estado 4 =")
    assert ch.todo_el_paso(a, b, 9, 9, hq.PUNTOS) == ["paso 9: sin anotaciones"]
    # un prefill: el paso 2 con 20 filas de ancho 1 en el hidden
    hq._anillos.clear()
    hq._relojes.clear()
    hq._preparar(torch.device("cpu"))
    for k in range(4):
        hq.anotar("tronco.hidden", torch.zeros(20 if k == 2 else 3, dtype=torch.int32))
        hq._relojes[None].add_(1)
    c = _leer({p: hq._anillos[(None, p)] for p in hq.PUNTOS})
    assert ch.prefills(c, c, 1) == ["prefill paso 2: 20 filas ="]


# ------------------------------------------------- --diag-huellas-capas (segundo par)


def _todos():
    """Lo que leeria la herramienta de todos los anillos (no solo ``PUNTOS``)."""
    return _leer({p: a for (_, p), a in hq._anillos.items()})


class _Capa(torch.nn.Module):
    """Lo que ``volcado_capas_q4.preparar`` mira de Qwen4ExpDecoderLayer."""

    def __init__(self, idx, tipo, ple):
        super().__init__()
        self.layer_idx, self.layer_type = idx, tipo
        self.mlp = torch.nn.Identity()
        self.ple = torch.nn.Identity() if ple else None


def test_capas_por_el_op_opaco(limpio, monkeypatch):
    """Con VLLM_Q4_DIAG_HUELLAS_CAPAS: preparar declara ple/qsa_ids/att/moe segun la
    capa; marcar anota att, moe y ple por ``vllm::q4_huella`` (no las otras etapas);
    el indexador anota qsa_ids; una capa no declarada es error."""
    from vllm.idiotsavant import volcado_capas_q4 as vc
    from vllm.utils import torch_utils

    # en la placa el op va con la clave de la plataforma; aca, tensores de CPU
    real = torch_utils.direct_register_custom_op
    monkeypatch.setattr(torch_utils, "direct_register_custom_op",
                        lambda **k: real(**{**k, "dispatch_key": "CPU"}))
    monkeypatch.setattr(vc, "HUELLAS", True)
    qsa, gdn =_Capa(3, "full_attention", True), _Capa(4, "linear_attention", False)
    vc.preparar(qsa)
    vc.preparar(gdn)
    vc.preparar(torch.nn.Linear(2, 2))  # un modulo que no es capa: no declara
    assert hq._declarados == [
        "tronco.capa03.ple", "tronco.capa03.qsa_ids", "tronco.capa03.att",
        "tronco.capa03.moe", "tronco.capa04.att", "tronco.capa04.moe"]
    x = torch.randn(8, 32).to(torch.bfloat16)
    ids = torch.arange(16, dtype=torch.int32).view(8, 2)
    for etapa in ("ple", "lect_att", "att", "lect_moe", "moe_pre", "moe"):
        vc.marcar(qsa, 3, etapa, x)
    vc.marcar(gdn, 4, "att", None)
    vc.huella(3, "qsa_ids", ids)
    d = _todos()
    for p in ("tronco.capa03.ple", "tronco.capa03.att", "tronco.capa03.moe"):
        assert d[p]["filas"][:, :3].tolist() == [hq.huella(x).tolist()], p
    assert d["tronco.capa03.qsa_ids"]["filas"][:, :3].tolist() == [
        hq.huella(ids).tolist()]
    assert "tronco.capa04.att" not in d  # x None: nada
    with pytest.raises(KeyError):
        vc.huella(5, "att", x)
    with pytest.raises(KeyError):
        hq.punto_capa(3, "lect_att")


def test_capas_sin_la_llave_base_es_error(limpio, monkeypatch):
    from vllm.idiotsavant import volcado_capas_q4 as vc

    monkeypatch.setattr(vc, "HUELLAS", True)
    monkeypatch.delenv("VLLM_Q4_DIAG_HUELLAS")
    with pytest.raises(RuntimeError, match="sin VLLM_Q4_DIAG_HUELLAS=1"):
        vc.preparar(_Capa(0, "linear_attention", False))


def test_capas_apagada_no_toca_el_modulo(limpio, monkeypatch):
    """Sin VLLM_Q4_DIAG_HUELLAS_CAPAS ni volcado: ni testigo ni declaraciones."""
    from vllm.idiotsavant import volcado_capas_q4 as vc

    monkeypatch.setattr(vc, "HUELLAS", False)
    monkeypatch.setattr(vc, "ACTIVO", False)
    c = _Capa(0, "full_attention", True)
    vc.preparar(c)
    vc.marcar(c, 0, "att", torch.zeros(2))
    assert not hasattr(c, "q4_testigo") and hq._declarados == [] and not hq._anillos


def test_orden_y_primera_diferencia_en_una_capa(limpio):
    """Las capas van antes que el lm_head en el paso y el estado al final: con la
    capa 2 y el lm_head distintos en el mismo paso, la primera es la capa 2."""
    assert (hq.orden("tronco.capa02.moe") < hq.orden("tronco.capa03.ple")
            < hq.orden("tronco.lm_xq") < hq.orden("borrador.propuestos")
            < hq.orden("estado.x.0"))
    for p in ("tronco.capa02.att", "tronco.capa02.moe"):
        hq.declarar(p)

    def arranque(cambio):
        hq._anillos.clear()
        hq._relojes.clear()
        hq._preparar(torch.device("cpu"))
        for k in range(4):
            for p in ("tronco.capa02.att", "tronco.capa02.moe", "tronco.lm_xq",
                      "estado.seq_len"):
                t = torch.full((3,), k, dtype=torch.int32)
                if k == 2 and p in cambio:
                    t[0] += 1
                hq.anotar(p, t)
            hq._relojes[None].add_(1)
        return _todos()

    a = arranque(())
    b = arranque(("tronco.capa02.moe", "tronco.lm_xq", "estado.seq_len"))
    assert hq.comparar(a, b)[0] == (2, "tronco.capa02.moe")
    import comparar_huellas_q4 as ch

    assert ch.todo_el_paso(a, b, 2, 2, None) == [
        "paso 2: tronco.capa02.att 3 =; tronco.capa02.moe 3 DISTINTO; "
        "tronco.lm_xq 3 DISTINTO; estado.seq_len 3 DISTINTO"]


def test_todo_el_paso_da_el_valor_de_una_palabra(limpio):
    import comparar_huellas_q4 as ch

    def arranque(v):
        hq._anillos.clear()
        hq._relojes.clear()
        hq._preparar(torch.device("cpu"))
        hq.anotar("tronco.num_muestreados", torch.tensor([v], dtype=torch.int32))
        return _todos()

    assert ch.todo_el_paso(arranque(5), arranque(5), 0, 0, None) == [
        "paso 0: tronco.num_muestreados 1 v=5 ="]
    assert ch.todo_el_paso(arranque(5), arranque(3), 0, 0, None) == [
        "paso 0: tronco.num_muestreados 1 v=5 vs 3 DISTINTO"]


def _kv(n_bloques=6):
    """Un tronco chico con las clases reales de vLLM: un grupo de atencion completa
    (cache logica (bloques, cabezas, tokens, bytes) de
    ``compute_layer_kv_cache_shape_bytes``) y uno con MambaSpec (dos tensores por
    capa, ranura primero), y la tabla de bloques de una peticion."""
    import types

    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVCacheConfig,
        KVCacheGroupSpec,
        MambaSpec,
        compute_layer_kv_cache_shape_bytes,
    )

    att = FullAttentionSpec(block_size=16, num_kv_heads=2, head_size=8,
                            dtype=torch.bfloat16)
    mam = MambaSpec(block_size=4096, shapes=((3, 4), (2, 4, 4)),
                    dtypes=(torch.bfloat16, torch.float32))
    cfg = KVCacheConfig(num_blocks=n_bloques, kv_cache_tensors=[], kv_cache_groups=[
        KVCacheGroupSpec(["m.layers.3.attn"], att),
        KVCacheGroupSpec(["m.layers.0.gdn"], mam)])
    g = torch.Generator().manual_seed(3)
    forma = compute_layer_kv_cache_shape_bytes(att, n_bloques)
    capas = {
        "m.layers.3.attn": types.SimpleNamespace(kv_cache=torch.randint(
            0, 255, forma, dtype=torch.uint8, generator=g)),
        "m.layers.0.gdn": types.SimpleNamespace(kv_cache=[
            torch.randn(n_bloques, 3, 4, generator=g).to(torch.bfloat16),
            torch.randn(n_bloques, 2, 4, 4, generator=g)]),
    }
    tablas = types.SimpleNamespace(
        kernel_block_sizes=[16, 4096],
        input_block_tables=[torch.tensor([[4, 1, 5, 0, 0, 0]], dtype=torch.int32),
                            torch.tensor([[2, 0, 0, 0, 0, 0]], dtype=torch.int32)])
    return capas, cfg, tablas


def test_estado_del_tronco_con_formas_reales(limpio, monkeypatch, caplog):
    """KV hasta la longitud valida (seq_len - rechazados) por tabla de bloques, el
    relleno del ultimo bloque aparte, la ranura de la GDN; solo en la ventana (salvo
    seq_len), y un byte fuera de la peticion no cambia nada."""
    capas, cfg, tablas = _kv()
    seq, rech = torch.tensor([40], dtype=torch.int32), torch.tensor([3])
    hq.estado_tronco(capas, cfg, tablas, seq, rech, 1)  # sin ventana: nada
    assert not hq._anillos
    monkeypatch.setenv(hq.VENTANA, "1-2")
    hq.estado_tronco(capas, cfg, tablas, seq, rech, 1)  # paso 0: solo seq_len
    hq._estado["pasos"] = 1
    hq.estado_tronco(capas, cfg, tablas, seq, rech, 1)
    d = _todos()
    assert d["estado.seq_len"]["filas"][:, 0].tolist() == [37, 37]
    kv = capas["m.layers.3.attn"].kv_cache
    # 37 tokens: bloques 4 y 1 enteros y 5 tokens del bloque 5; el resto es relleno
    real = torch.cat([kv[[4, 1]].reshape(-1), kv[5][:, :5].reshape(-1)])
    assert d["estado.m.layers.3.attn.0"]["filas"][:, :3].tolist() == [
        hq.huella(real).tolist()]
    assert d["relleno.m.layers.3.attn.0"]["filas"][:, :3].tolist() == [
        hq.huella(kv[5][:, 5:]).tolist()]
    for i, t in enumerate(capas["m.layers.0.gdn"].kv_cache):
        assert d[f"estado.m.layers.0.gdn.{i}"]["filas"][:, :3].tolist() == [
            hq.huella(t[[2]]).tolist()]
    assert d["estado.m.layers.3.attn.0"]["total"] == 1  # el paso 0 no estaba
    # un byte en el relleno solo mueve el relleno; uno en un bloque ajeno, nada
    antes = {p: hq.huella(x).tolist() for p, x in (("r", real), ("f", kv[5][:, 5:]))}
    kv[5][1, 9, 0] ^= 1
    kv[3][0, 0, 0] ^= 1
    real2 = torch.cat([kv[[4, 1]].reshape(-1), kv[5][:, :5].reshape(-1)])
    assert hq.huella(real2).tolist() == antes["r"]
    assert hq.huella(kv[5][:, 5:]).tolist() != antes["f"]


def test_estado_con_forma_inesperada_es_error(limpio, monkeypatch):
    capas, cfg, tablas = _kv()
    capas["m.layers.3.attn"].kv_cache = capas["m.layers.3.attn"].kv_cache.transpose(
        1, 2)  # tokens en la dimension 1: no es la forma logica
    monkeypatch.setenv(hq.VENTANA, "0-9")
    with pytest.raises(RuntimeError, match="dimension 2"):
        hq.estado_tronco(capas, cfg, tablas, torch.tensor([40]), torch.tensor([0]), 1)
    monkeypatch.setenv(hq.VENTANA, "9-3")
    with pytest.raises(ValueError):
        hq.ventana()


def test_fila_y_llave_diag_huellas_capas():
    cap = ("(Worker_TP{r} pid=1) INFO [huellas_q4.py:1] [Q4 DIAG HUELLAS CAPAS] "
           "dispositivo cuda:{r}: 120 puntos por capa")
    est = ("(Worker_TP{r} pid=1) INFO [huellas_q4.py:1] [Q4 DIAG HUELLAS ESTADO] "
           "dispositivo cuda:{r} paso 600: 10 capas de atencion y 31 de estado "
           "(mamba), ventana 600-700")
    bien = "\n".join(x.format(r=r) for r in range(2) for x in (cap, est))
    assert llave_rapidas_q4.revisar_diag_huellas_capas_texto(bien)[0]
    sin_estado = "\n".join(cap.format(r=r) for r in range(2))
    assert not llave_rapidas_q4.revisar_diag_huellas_capas_texto(sin_estado)[0]
    cero = bien.replace(" y 31 de estado", " y 0 de estado")
    assert not llave_rapidas_q4.revisar_diag_huellas_capas_texto(cero)[0]
    assert not llave_rapidas_q4.revisar_diag_huellas_capas_texto("")[0]
    ll = next(x for x in llaves_q4.LLAVES if x.sufijo == "diag_huellas_capas")
    assert ll.variable == "VLLM_Q4_DIAG_HUELLAS_CAPAS" and ll.pide == ("diag_huellas",)
    assert dict(ll.entorno) == {"Q4_DIAG_HUELLAS_VENTANA": "600-700"}


def test_capas_entra_en_la_clave_y_la_ventana_no(monkeypatch):
    """VLLM_Q4_DIAG_HUELLAS_CAPAS cambia la traza: entra en compile_factors; la
    ventana solo toca lo que corre fuera del grafo: no entra."""
    import vllm.envs as envs

    monkeypatch.setenv("VLLM_Q4_DIAG_HUELLAS_CAPAS", "1")
    monkeypatch.setenv(hq.VENTANA, "600-700")
    a = envs.compile_factors()
    monkeypatch.setenv(hq.VENTANA, "1-2")
    assert envs.compile_factors() == a
    assert "VLLM_Q4_DIAG_HUELLAS_CAPAS" in a and hq.VENTANA not in a
