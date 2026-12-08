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
