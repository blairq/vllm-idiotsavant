# SPDX-License-Identifier: Apache-2.0
"""Las cuentas y lecturas de pruebas_q4.py, en CPU y con entradas armadas a mano.

Que garantiza
-------------
* ``especulacion``: tokens por paso y aceptacion por posicion entre dos lecturas de
  /metrics; None sin borradores (modo base).
* ``ms_paso`` = 1000 * tokens_por_paso / tg, y ``medido`` lo arma por pedido con su
  propia lectura de /metrics (1 token por paso sin especular).
* ``huella``: sale igual para los mismos 300 primeros ids y distinto si cambia uno.
* ``ultimo_error`` saltea los reintentos del tokenizer y prefiere Worker/EngineCore.
* ``revisar_hc_sk``: sin MTP un rechazo es MAL; con mtpN hasta 3 por rango (la cabeza
  MTP) es ok con aviso, y 4 en un rango es MAL; sin la linea de SK-40bbf, MAL.
"""

import json
import pathlib
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(
    0,
    str(pathlib.Path(__file__).resolve().parents[2] / "tools/idiotsavant/qwen4"),
)
import pruebas_q4 as pq  # noqa: E402
import candado_gpu  # noqa: E402

D = "vllm:spec_decode_num_drafts"
A = "vllm:spec_decode_num_accepted_tokens"
P = "vllm:spec_decode_num_accepted_tokens_per_pos"


class PanelFalso:
    def __init__(self):
        self.filas = []

    def anotar(self, texto):
        self.filas.append(texto)


def test_especulacion():
    antes = {D: [10.0], A: [12.0], P: [8.0, 4.0]}
    despues = {D: [110.0], A: [162.0], P: [88.0, 74.0]}
    tpp, acep = pq.especulacion(antes, despues)
    assert tpp == pytest.approx(2.5)
    assert acep == pytest.approx([0.8, 0.7])
    assert pq.especulacion({}, {}) is None
    assert pq.especulacion(antes, antes) is None


def test_ms_paso():
    assert pq.ms_paso(1.0, 142.0) == pytest.approx(7.0423, rel=1e-4)
    assert pq.ms_paso(2.5, 250.0) == pytest.approx(10.0)
    assert pq.ms_paso(1.0, None) is None


def test_huella():
    ids = list(range(1000))
    assert pq.huella(ids) == pq.huella(ids[:300] + [7] * 50)
    assert pq.huella(ids) != pq.huella([1] + ids[1:])
    assert len(pq.huella(ids)) == 10


class ServidorFalso:
    def __init__(self, lecturas, tg):
        self.lecturas = list(lecturas)
        self.tg = tg

    def metricas(self):
        return self.lecturas.pop(0)

    def generar(self, nombre, ids, max_tokens, limite):
        return {"tg": self.tg, "ids": [1, 2, 3], "pp": 1.0}


def test_medido_base_y_mtp():
    r = pq.medido(ServidorFalso([{}, {}], 140.0), "x", [1], 10, 0.0)
    assert r["tpp"] == 1.0 and r["acep"] == []
    assert r["ms_paso"] == pytest.approx(1000 / 140)
    lecturas = [
        {D: [0.0], A: [0.0], P: [0.0, 0.0]},
        {D: [100.0], A: [150.0], P: [90.0, 60.0]},
    ]
    r = pq.medido(ServidorFalso(lecturas, 200.0), "x", [1], 10, 0.0)
    assert r["tpp"] == pytest.approx(2.5) and r["acep"] == pytest.approx([0.9, 0.6])
    assert r["ms_paso"] == pytest.approx(12.5)
    assert "tok/paso 2.50 (acep 0.90,0.60)  ms/paso 12.50" in pq.texto_paso(r)


class ServidorDeBateria:
    """Anota cada pedido (nombre, ids, max_tokens) y devuelve un pedido terminado."""

    def __init__(self):
        self.panel = SimpleNamespace(etapa=lambda *a: None, prueba="", filas=[])
        self.panel.anotar = self.panel.filas.append
        self.pedidos = []

    def metricas(self):
        return {}

    def generar(self, nombre, ids, max_tokens, limite, logprobs=None):
        self.pedidos.append((nombre, list(ids), max_tokens))
        top = [{5: -0.1, 6: -3.0}] * max_tokens if logprobs else []
        return {"texto": "", "ids": [5] * max_tokens, "prompt": len(ids),
                "generados": max_tokens, "cortado": False, "pp": 3000.0, "tg": 150.0,
                "top": top}

    def no_argmax(self, prompt, gen, limite):
        return 0


class TokenizerFalso:
    def apply_chat_template(self, mensajes, **kw):
        return [ord(c) for c in mensajes[0]["content"]]


def test_bateria_calienta_cada_pedido_de_velocidad_con_otro_prompt_del_mismo_largo():
    """El pp de 1,5k medido en frio salia ~3.000 o ~5.500 segun la corrida: antes de
    cada pedido medido va uno sin medir del mismo largo en tokens y con otro contenido
    (con el mismo prompt podia esconder un costo que dependa de haber visto esos ids).
    Su tiempo queda en la fila del panel (dentro de los 140 caracteres que muestra) y
    en calentamiento_1k5; su pp, en pp_calentamiento."""
    s, fila = ServidorDeBateria(), {}
    pq.bateria(s, TokenizerFalso(),
               SimpleNamespace(segundos=60, max_tokens=8, segundos_largo=60), fila)
    velocidad = [p for p in s.pedidos if p[0].startswith("velocidad")]
    # despues de los dos de velocidad, el de prosa otra vez (fila repite)
    rep = [p for p in s.pedidos if p[0].startswith("repite prosa")]
    med = next(p for p in s.pedidos if p[0] == "velocidad prosa")
    assert len(rep) == 2 and all(x[1] == med[1] and x[2] == 300 for x in rep)
    assert s.pedidos.index(rep[0]) > s.pedidos.index(
        next(p for p in s.pedidos if p[0] == "velocidad codigo"))
    assert [p[0] for p in velocidad] == [
        "velocidad prosa: calentamiento", "velocidad prosa",
        "velocidad codigo: calentamiento", "velocidad codigo"]
    for cal, med in zip(velocidad[::2], velocidad[1::2]):
        assert len(cal[1]) == len(med[1]) and cal[1] != med[1]
        assert cal[2] == 1 and med[2] == 8
    assert fila["pp_prosa"] == 3000 and fila["pp_codigo"] == 3000
    assert len(fila["calentamiento_1k5"].split("/")) == 2
    assert fila["pp_calentamiento"] == "3000/3000"
    filas = [f for f in s.panel.filas if f.startswith("velocidad")]
    assert len(filas) == 2
    assert all("(calentamiento " in f[:140] for f in filas)


def test_velocidad_larga_suma_el_pp_de_su_calentamiento():
    s, fila = ServidorDeBateria(), {"pp_calentamiento": "3000/3000"}
    a = SimpleNamespace(segundos_largo=60)
    pq.velocidad_larga(s, a, fila, [7] * 9600, [8] * 9600)
    assert [p[2] for p in s.pedidos] == [1, pq.TOKENS_LARGO]
    assert fila["pp_calentamiento"] == "3000/3000/3000"
    assert "calentamiento " in s.panel.filas[-1][:140]


def test_mismo_largo_deja_el_principio_y_la_cola():
    assert pq.mismo_largo(list(range(20)), 12, cola=3) == list(range(9)) + [17, 18, 19]
    with pytest.raises(SystemExit, match="DOCUMENTO_CALENTAR"):
        pq.mismo_largo(list(range(5)), 12)


TOKENIZER = candado_gpu.datos() / "q4-tok-oficial"


@pytest.mark.skipif(not TOKENIZER.exists(), reason="sin datos/q4-tok-oficial")
def test_el_calentamiento_tiene_otro_contenido_y_el_mismo_largo():
    """Con el tokenizer de verdad: DOCUMENTO_CALENTAR alcanza para los tres pedidos y
    comparte con el medido menos de un tercio de los 2-gramas (las filas de la PLE son
    de 2 y 3-gramas; lo comun es castellano, markdown y la plantilla). El 07-12 dio
    0,23 de 2-gramas y 0,14 de 3-gramas a 1,5k y 0,27 / 0,17 a 10k."""
    from transformers import AutoTokenizer

    tk = AutoTokenizer.from_pretrained(TOKENIZER, trust_remote_code=True)

    def comunes(a, b, n):
        g = lambda x: {tuple(x[i:i + n]) for i in range(len(x) - n + 1)}  # noqa: E731
        return len(g(a) & g(b)) / len(g(b))

    medidos = [pq.prompt_ids(tk, pq.DOCUMENTO + "\n---\n\n" + p)
               for p in pq.PEDIDOS.values()]
    pares = [(pq.prompt_calentar(tk, m), m) for m in medidos]
    largo = pq.prompt_largo(tk, "medida")
    pares.append((pq.prompt_calentar(tk, largo, largo=True), largo))
    for cal, med in pares:
        assert len(cal) == len(med)
        assert comunes(cal, med, 2) < 1 / 3 and comunes(cal, med, 3) < 1 / 4
    # Los largos nuevos no son ninguno de los que la bateria ya pidio: prosa, codigo,
    # la relectura de la consistencia (prompt + 300) y los trozos de 2048 del de 10k.
    vistos = {len(m) for m in medidos} | {len(medidos[0]) + 300, 2048,
                                         len(largo) % 2048}
    assert not vistos & set(pq.LARGOS_NUEVOS), vistos


def test_el_servidor_va_sin_cache_de_prefijos():
    """La KL servida y los pedidos de velocidad cuentan con que el medido hace el
    prefill entero: con cache de prefijos no lo haria."""
    sh = pathlib.Path(pq.__file__).with_name("servir_q4.sh").read_text()
    assert "--no-enable-prefix-caching" in sh


def test_ultimo_error(tmp_path):
    log = tmp_path / "s.log"
    log.write_text(
        "(APIServer pid=1) ERROR x [repo_utils.py:119] Error parsing config for "
        "/d/q4-tok-oficial: Unrecognized model in /d/q4-tok-oficial.\n"
        "(Worker_TP1 pid=3) ERROR RuntimeError: CUDA error: out of memory\n"
        "(APIServer pid=1) ERROR RuntimeError: Engine core initialization failed\n"
        "ERROR x Error parsing config for /d/q4-tok-oficial: retrying 1 of 2\n"
        "INFO fin\n"
    )
    assert "CUDA error: out of memory" in pq.ultimo_error(log)
    log.write_text(
        "(APIServer pid=1) ERROR RuntimeError: algo\n"
        "ERROR Unrecognized model in /d/q4-tok-oficial\n"
    )
    assert pq.ultimo_error(log).endswith("RuntimeError: algo")
    log.write_text("ERROR Error parsing config for /d/q4-tok-oficial\nINFO ultima\n")
    assert pq.ultimo_error(log) == "INFO ultima"


OK = "(Worker_TP0 pid=1) INFO [hc_q4.py:168] [PLAN 4.1] HC por SK-40bbf + SK-41bf\n"
# El texto de hoy (hc_q4.py:181): el prefijo que busca la fila no cambio.
OKM = ("(Worker_TP0 pid=1) INFO [hc_q4.py:181] [PLAN 4.1] HC por SK-40bbf + SK-41bfm "
       "(VLLM_Q4_HC_SK=1)\n")


def _rechazos(tp: int, n: int) -> str:
    return (
        f"(Worker_TP{tp} pid=2) WARNING [hc_q4.py:171] [PLAN 4.1] "
        "VLLM_Q4_HC_SK=1 pero GatedResidual no tiene la forma de los kernels: "
        "camino del fork\n"
    ) * n


@pytest.mark.parametrize(
    "modo, texto, ok",
    [
        ("base", OK, True),
        ("base", OK + _rechazos(0, 1), False),
        ("dflash", OK + _rechazos(1, 1), False),
        ("mtp2", OK, True),
        ("mtp2", OK + _rechazos(0, 3) + _rechazos(1, 3), True),
        ("mtp2", OK + _rechazos(0, 4), False),
        ("mtp2", _rechazos(0, 0), False),
    ],
)
def test_revisar_hc_sk(tmp_path, modo, texto, ok):
    log = tmp_path / "s.log"
    log.write_text(texto)
    panel = PanelFalso()
    if ok:
        pq.revisar_hc_sk(log, panel, modo)
        assert panel.filas[-1].startswith("llave HC     ok ")
        assert ("aviso" in panel.filas[-1]) == ("pero" in texto)
    else:
        with pytest.raises(SystemExit):
            pq.revisar_hc_sk(log, panel, modo)
        assert "MAL" in panel.filas[-1]


@pytest.mark.parametrize("spec, aviso", [(None, False), (1, False), (3, False),
                                         (4, True), (7, True)])
def test_revisar_hc_sk_avisa_la_verificacion_por_cublas(tmp_path, monkeypatch, spec,
                                                       aviso):
    """Con mas filas de verificacion que FILAS_SK41M la compuerta del tronco va por
    cuBLAS: la fila sigue ok y lo avisa (el modelo no lo escribe en el registro)."""
    monkeypatch.setattr(pq, "filas_sk41_del_codigo", lambda: ("FILAS_SK41M", 4))
    texto = OKM
    if spec is not None:
        texto += ("(APIServer pid=1) INFO args: speculative_config={'method': 'mtp', "
                  f"'num_speculative_tokens': {spec}}}\n")
    log = tmp_path / "s.log"
    log.write_text(texto)
    panel = PanelFalso()
    pq.revisar_hc_sk(log, panel, "mtp2" if spec else "base")
    fila = panel.filas[-1]
    assert fila.startswith("llave HC     ok ")
    assert ("cuBLAS" in fila) == aviso
    assert "SK-40bbf + SK-41bfm si" in fila
    if aviso:
        assert f"verificacion de {spec + 1} filas > FILAS_SK41M=4" in fila
        assert "SK-41bfm solo hasta 4 filas" in fila


def test_filas_sk41_se_leen_del_fuente(tmp_path):
    fuente = tmp_path / "hc_q4.py"
    fuente.write_text("HS = 2048\n# comentario\nFILAS_SK41 = 5\n")
    assert pq.filas_sk41_del_codigo(fuente) == ("FILAS_SK41", 5)
    fuente.write_text("FILAS_SK41M = 4\nFILAS_BLOQUE = 16\n")
    assert pq.filas_sk41_del_codigo(fuente) == ("FILAS_SK41M", 4)
    assert pq.filas_sk41_del_codigo(tmp_path / "no_esta.py") is None
    assert pq.filas_sk41_del_codigo() == ("FILAS_SK41M", 4)  # el hc_q4.py de hoy


def _datos_falsos(tmp_path):
    origen = tmp_path / "q4-dflash2"
    origen.mkdir()
    (origen / "config.json").write_text('{"dflash_config": {"block_size": 8}}')
    (origen / "model.safetensors").write_bytes(b"pesos")
    (origen / "README.md").write_text("leeme")
    (tmp_path / "t").mkdir()
    return tmp_path, origen


def test_borrador_con_tap(tmp_path):
    import json

    datos, origen = _datos_falsos(tmp_path)
    # el origen por defecto es el borrador publicado (55c00feb5d): aca el falso
    d = pq.borrador_con_tap(datos, "entrada", origen)
    assert d == datos / "t" / "q4-dflash2-entrada"
    cfg = json.loads((d / "config.json").read_text())
    assert cfg["dflash_config"] == {"block_size": 8, "tap_hc": "entrada"}
    assert pq.tap_del_config(SimpleNamespace(**cfg)) == "entrada"
    for x in ("model.safetensors", "README.md"):
        assert (d / x).is_symlink() and (d / x).resolve() == (origen / x).resolve()
    assert json.loads((origen / "config.json").read_text()) == {
        "dflash_config": {"block_size": 8}
    }
    # Sin cambios no se rehace; con el config de origen cambiado, si.
    antes = (d / "config.json").stat().st_mtime_ns
    assert pq.borrador_con_tap(datos, "entrada", origen) == d
    assert (d / "config.json").stat().st_mtime_ns == antes
    (origen / "config.json").write_text('{"dflash_config": {"block_size": 16}}')
    pq.borrador_con_tap(datos, "entrada", origen)
    assert json.loads((d / "config.json").read_text())["dflash_config"] == {
        "block_size": 16,
        "tap_hc": "entrada",
    }
    with pytest.raises(SystemExit):
        pq.borrador_con_tap(datos, "nada", origen)


TAP = "(Worker_TP{r} pid=9) INFO 12-06 17:30:00 [model.py:463] [PN179] tap_hc={t}\n"
RUTA = "(EngineCore pid=8) INFO speculative_config=SpeculativeConfig(model='{b}')\n"


@pytest.mark.parametrize(
    "rangos, ruta, ok",
    [
        ({"0": "entrada", "1": "entrada"}, True, True),
        ({"0": "entrada"}, True, False),
        ({"0": "entrada", "1": "media"}, True, False),
        ({"0": "entrada", "1": "entrada"}, False, False),
    ],
)
def test_revisar_tap_hc(tmp_path, rangos, ruta, ok):
    borrador = tmp_path / "t" / "q4-dflash2-entrada"
    texto = "".join(TAP.format(r=r, t=t) for r, t in rangos.items())
    texto += RUTA.format(b=borrador if ruta else tmp_path / "q4-dflash2")
    log = tmp_path / "s.log"
    log.write_text(texto)
    panel = PanelFalso()
    if ok:
        pq.revisar_tap_hc(log, panel, "entrada", borrador)
        assert panel.filas[-1].startswith("llave tap    ok ")
    else:
        with pytest.raises(SystemExit):
            pq.revisar_tap_hc(log, panel, "entrada", borrador)
        assert "MAL" in panel.filas[-1]


ATTN = ("(Worker_TP{r} pid=9) INFO 12-07 18:00:00 [model.py:900] [PN179] attn_in_next: "
        "HC int8 en {n} de 20 lecturas de atencion; la toma es releida en bf16\n")


@pytest.mark.parametrize(
    "por_rango, hc_int8, ok",
    [
        ((20, 20), True, True),
        ((0, 0), False, True),
        ((20, 20), False, False),
        ((0, 0), True, False),
        ((20,), True, False),
        ((20, 19), True, False),
    ],
)
def test_revisar_attn_in_next(tmp_path, monkeypatch, por_rango, hc_int8, ok):
    """La fila ``toma attn``: con la HC int8 la toma se relee en bf16 en todas las
    lecturas de cada rango; sin ella sale la servida."""
    borrador = tmp_path / "t" / "q4-dflash2-attn_in_next"
    texto = "".join(TAP.format(r=r, t="attn_in_next") for r in range(2))
    texto += "".join(ATTN.format(r=r, n=n) for r, n in enumerate(por_rango))
    texto += RUTA.format(b=borrador)
    log = tmp_path / "s.log"
    log.write_text(texto)
    monkeypatch.setenv("VLLM_Q4_HC_INT8", "1" if hc_int8 else "0")
    panel = PanelFalso()
    if ok:
        pq.revisar_tap_hc(log, panel, "attn_in_next", borrador)
        assert panel.filas[-1].startswith("toma attn    ok ")
    else:
        with pytest.raises(SystemExit):
            pq.revisar_tap_hc(log, panel, "attn_in_next", borrador)
        assert panel.filas[-1].startswith("toma attn    MAL")


PLE_TP0 = ("(Worker_TP0 pid=1) INFO 12-06 20:00:00 [ple_layer.py:389] [SK-51] PLE "
           "model.language_model.layers.1.ple por sk51: filas 0-80001792 de este rango")
PLE_TP1 = ("(Worker_TP1 pid=2) INFO 12-06 20:00:00 [ple_layer.py:389] [SK-51] PLE "
           "model.language_model.layers.1.ple por sk51: filas 80001792-160003584 de "
           "este rango")


@pytest.mark.parametrize("lineas,ok", [
    ([PLE_TP0, PLE_TP1], True),
    ([PLE_TP0], False),
    ([PLE_TP0, PLE_TP1.replace("80001792-", "0-")], False),
    ([PLE_TP0, PLE_TP1, "(Worker_TP1 pid=2) WARNING VLLM_Q4_PLE_SK=1 pero "
      "model.layers.1.ple va por el fork: head_dim=64"], False),
    ([PLE_TP0, PLE_TP1.replace("layers.1.ple", "layers.2.ple")], False),
])
def test_revisar_ple_sk(tmp_path, lineas, ok):
    """llave PLE: los dos rangos con sus filas, la capa 1 y nada por el fork."""
    log = tmp_path / "servidor.log"
    log.write_text("\n".join(["(APIServer pid=0) INFO arrancando", *lineas]) + "\n")
    panel = PanelFalso()
    if ok:
        pq.revisar_ple_sk(log, panel)
    else:
        with pytest.raises(SystemExit):
            pq.revisar_ple_sk(log, panel)
    assert panel.filas[-1].startswith("llave PLE    " + ("ok " if ok else "MAL"))


def _gemm_log(tmp_path, por_rango, extra=()):
    lineas = [f"(Worker_TP{r} pid=1) INFO [gemm_juntas_q4.py:164] [PLAN 4.3] GEMM "
              f"juntas (VLLM_Q4_GEMM_JUNTAS=1): GDN {g} capas, QSA {q} capas"
              for r, (g, q) in por_rango.items()]
    log = tmp_path / "servidor.log"
    log.write_text("\n".join([*extra, *lineas]) + "\n")
    return log


def _datos(tmp_path):
    """La carpeta datos falsa con el config del checkpoint servido sin --modelo (el
    de la candidata: q4-w4 se borro el 08-12)."""
    servido = tmp_path / pq.llaves_q4.CANDIDATA["modelo"]
    servido.mkdir(exist_ok=True)
    tipos = (["linear_attention"] * 3 + ["full_attention"]) * 10
    (servido / "config.json").write_text(
        json.dumps({"text_config": {"layer_types": tipos}}))
    return tmp_path


def _a8(r, nombres):
    return (f"(Worker_TP{r} pid=1) INFO [a8_q4.py:540] [Q4 A8] rango {r}: checkpoint "
            "entrada_q4 v1 validado (signos de la semilla 7); int8 rotado en "
            "in_proj_qkvz=30 moe=40; escalas unificadas, cambio maximo 1.00e-03; sin "
            f"unificar: {len(nombres)} " + " ".join(f"{n} (3.1e-02)" for n in nombres))


def _no_se_juntan(r, motivo):
    return (f"(Worker_TP{r} pid=1) WARNING [gemm_juntas_q4.py:118] [PLAN 4.3] GEMM "
            f"juntas: no se juntan ({motivo})")


GDN0 = "model.language_model.layers.0.linear_attn"


@pytest.mark.parametrize("rangos,extra,ok", [
    ({0: (30, 10), 1: (30, 10)}, [], True),
    ({0: (30, 10)}, [], False),
    ({0: (29, 10), 1: (30, 10)}, [], False),
    # A8: la capa 0 GDN sin escala unificada en los dos rangos -> 29 de 30.
    ({0: (29, 10), 1: (29, 10)},
     [_a8(0, [GDN0]), _a8(1, [GDN0]),
      _no_se_juntan(0, "input_global_scale distinto"),
      _no_se_juntan(1, "input_global_scale distinto")], True),
    ({0: (30, 10), 1: (30, 10)}, [_a8(0, [GDN0]), _a8(1, [GDN0])], False),
    ({0: (29, 10), 1: (29, 10)},
     [_a8(0, [GDN0]), _a8(1, [GDN0]), _no_se_juntan(0, "K distinto"),
      _no_se_juntan(1, "input_global_scale distinto")], False),
    ({0: (30, 10), 1: (30, 10)}, [_a8(0, []), _a8(1, [])], True),
])
def test_revisar_gemm_juntas(tmp_path, rangos, extra, ok):
    """llave GEMM: (30, 10) por rango, menos lo que A8 dejo sin unificar."""
    log = _gemm_log(tmp_path, rangos, extra)
    panel = PanelFalso()
    if ok:
        pq.revisar_gemm_juntas(log, panel, _datos(tmp_path))
    else:
        with pytest.raises(SystemExit):
            pq.revisar_gemm_juntas(log, panel, _datos(tmp_path))
    assert panel.filas[-1].startswith("llave GEMM   " + ("ok " if ok else "MAL"))


def test_revisar_gemm_juntas_registro_real():
    log = candado_gpu.datos() / "t/servidor_dflash.log"
    texto = log.read_text(errors="replace") if log.exists() else ""
    if "GEMM juntas (VLLM_Q4_GEMM_JUNTAS=1)" not in texto:
        pytest.skip("sin un registro real con --gemm-juntas")
    panel = PanelFalso()
    pq.revisar_gemm_juntas(log, panel, log.parents[1])
    assert panel.filas[-1].startswith("llave GEMM   ok ")


def _traceback(rango, mensaje="Expected a 'cuda' device type for generator but "
               "found 'cpu'", linea=131):
    p = (f"(Worker_TP{rango} pid=1{rango}) ERROR 12-06 20:21:03 "
         "[multiproc_executor.py:7]")
    return [
        f"{p} WorkerProc failed to start.",
        f"{p} Traceback (most recent call last):",
        f'{p}   File "/r/vllm-idiotsavant/vllm/v1/executor/multiproc_executor.py", '
        "line 700, in worker_main",
        f"{p}     worker = WorkerProc(*args, **kwargs)",
        f'{p}   File "/r/vllm-idiotsavant/vllm/idiotsavant/a8_q4.py", line {linea}, '
        "in signos",
        f"{p}     g = torch.Generator()",
        f'{p}   File "/r/.venv/lib/python3.12/site-packages/torch/random.py", line 9, '
        "in manual_seed",
        f"{p} RuntimeError: {mensaje}",
    ]


ENVOLTURA = ["(EngineCore pid=9) ERROR 12-06 20:21:04 [core.py:1] Exception: "
             "WorkerProc initialization failed due to an exception in a background "
             "process. See stack trace for root cause.",
             "(APIServer pid=8) ERROR RuntimeError: Engine core initialization failed"]
RUIDO = ["(APIServer pid=8) ERROR 12-06 20:20:00 [repo_utils.py:119] Error parsing "
         "config for /d/q4-w4r/../q4-tok-oficial: Unrecognized model in /d"]


def test_ultimo_error_va_a_la_causa_en_el_worker(tmp_path):
    """La causa del worker, no la envoltura de EngineCore; una vez si los dos rangos
    dan lo mismo, con el ultimo marco de vllm/ antes de la excepcion."""
    log = tmp_path / "s.log"
    log.write_text("\n".join(RUIDO + _traceback(0) + _traceback(1) + ENVOLTURA))
    assert pq.ultimo_error(log) == (
        "Worker_TP0: vllm/idiotsavant/a8_q4.py:131 signos -> RuntimeError: Expected "
        "a 'cuda' device type for generator but found 'cpu' (rangos 0,1)")
    log.write_text("\n".join(_traceback(1) + _traceback(0, "otra", 99) + ENVOLTURA))
    assert pq.ultimo_error(log) == ("Worker_TP0: vllm/idiotsavant/a8_q4.py:99 signos "
                                    "-> RuntimeError: otra")
    log.write_text("\n".join(RUIDO + ENVOLTURA[:1] + ["INFO fin"]))
    assert "WorkerProc initialization failed" in pq.ultimo_error(log)


_W41 = "(Worker pid=41) ERROR 12-06 21:49:55 [multiproc_executor.py:944]"
ANTES_DEL_RANGO = [
    "(Worker pid=41) INFO 12-06 21:49:50 [parallel_state.py:1775] world_size=2 rank=0 "
    "local_rank=0 distributed_init_method=file:///tmp/x backend=nccl",
    "(Worker pid=42) INFO 12-06 21:49:54 [parallel_state.py:1775] world_size=2 rank=1 "
    "local_rank=1 distributed_init_method=file:///tmp/x backend=nccl",
    _W41 + " WorkerProc failed to start.",
    _W41 + " Traceback (most recent call last):",
    _W41 + '   File "/r/vllm/v1/worker/utils.py", line 526, in request_memory',
    _W41 + "     raise ValueError(",
    _W41 + " ValueError: Free memory on device cuda:0 (21.36/23.56 GiB) on startup is "
    "less than desired GPU memory utilization (0.96, 22.62 GiB).",
]


def test_ultimo_error_con_el_worker_antes_de_saber_su_rango(tmp_path):
    """En init_device el proceso todavia se llama "(Worker pid=N)": el rango sale de su
    linea world_size=2 rank=R, y el corte guarda la cabeza (rango y archivo)."""
    log = tmp_path / "s.log"
    log.write_text("\n".join(RUIDO + ANTES_DEL_RANGO + ENVOLTURA))
    assert pq.ultimo_error(log) == (
        "Worker_TP0: vllm/v1/worker/utils.py:526 request_memory -> ValueError: Free "
        "memory on device cuda:0 (21.36/23.56 GiB) on startup is less than desired GPU "
        "memory utilization (0.96, 22.62 GiB).")


def test_soltar_checkpoint_con_vllm_arriba(tmp_path, monkeypatch):
    """Toma la carpeta de la linea de argumentos de vLLM, suelta sus safetensors (y
    los del borrador) y anota fila cache y fila scope; sin checkpoint en el registro
    no hace nada y no corta."""
    import candado_gpu

    ck, bo = tmp_path / "q4-w4r368", tmp_path / "borr"
    for c in (ck, bo):
        c.mkdir()
        (c / "x.safetensors").write_bytes(b"\0" * 4096)
    log = tmp_path / "servidor.log"
    log.write_text("(APIServer pid=1) INFO [utils.py:1] non-default args: "
                   f"{{'model_tag': '{ck}', 'tensor_parallel_size': 2}}\n")
    assert pq.checkpoint_servido(log.read_text()) == ck
    vistas = []
    monkeypatch.setattr(candado_gpu, "soltar_cache",
                        lambda r: (vistas.append(r), (2, 0.5))[1])
    panel = PanelFalso()
    pq.soltar_checkpoint(log, panel, bo)
    assert vistas == [[ck, bo]]
    assert panel.filas[0].startswith("cache        ok  DONTNEED sobre 2 safetensors")
    assert panel.filas[1].startswith("scope        ")
    log.write_text("sin argumentos\n")
    panel = PanelFalso()
    pq.soltar_checkpoint(log, panel)
    assert len(vistas) == 1 and panel.filas[0].startswith("cache        -   ")


LM_PN139 = ("(Worker_TP{r} pid=1) INFO 12-07 20:00:00 [model.py:820] [Q4 lm_head] "
            "clase ParallelLMHead, metodo INT4LMHeadEmbeddingMethod, peso [7760, 2048] "
            "torch.int32, PN139 si, entrada int8 por token")
LM_BF16 = ("(Worker_TP{r} pid=1) INFO 12-07 20:00:00 [model.py:820] [Q4 lm_head] "
           "clase ParallelLMHeadQ4Bf16, metodo UnquantizedEmbeddingMethod, peso "
           "[124160, 2048] torch.bfloat16, PN139 no, entrada en el dtype del modelo")


@pytest.mark.parametrize("lineas,bf16,ok", [
    # PN77/PN139 cerrados para el Qwen4: con o sin --lm-head-bf16 se espera bf16.
    ([LM_PN139.format(r=0), LM_PN139.format(r=1)], False, False),
    ([LM_BF16.format(r=0), LM_BF16.format(r=1)], True, True),
    ([LM_PN139.format(r=0), LM_PN139.format(r=1)], True, False),
    ([LM_BF16.format(r=0), LM_BF16.format(r=1)], False, True),
    ([LM_BF16.format(r=0)], True, False),
    ([], False, False),
])
def test_revisar_lm_head(tmp_path, lineas, bf16, ok):
    """fila lm_head: los dos rangos escribieron lo que quedo y es lo pedido; con la
    llave, una cabeza que no quedo en bf16 corta."""
    log = tmp_path / "servidor.log"
    log.write_text("\n".join(["(APIServer pid=0) INFO arrancando", *lineas]) + "\n")
    panel = PanelFalso()
    assert pq.revisar_lm_head(log, panel, bf16) is ok
    assert len(panel.filas) == 2 and all(len(f) <= 140 for f in panel.filas)
    assert panel.filas[-1].startswith("lm_head      " + ("ok " if ok else "MAL"))
    if ok:
        assert all(f.startswith("lm_head      ok ") for f in panel.filas)
    if bf16 and not ok:
        with pytest.raises(SystemExit):
            pq.revisar_lm_head_bf16(log, panel)


LM_I8 = ("(Worker_TP{r} pid=1) INFO 12-07 20:00:00 [model.py:820] [Q4 lm_head] "
         "clase ParallelLMHeadQ4Int8, metodo MetodoLmHeadInt8, peso int8rg "
         "[124160, 2048] torch.int8 + escala torch.float32 por fila, PN139 no, entrada "
         "int8 rotada por token (SK-42bf + SK-56)")
LM_I8_CARGA = ("(Worker_TP{r} pid=1) INFO 12-07 20:00:00 [model.py:815] [Q4 lm_head "
               "int8] int8rg de /d/q4-w4r368-cabeza (fuente a29b3d574cd7, hessiana "
               "fa44025b9616): filas [0, 124160) de 248320, 243.0 MiB por placa, peso "
               "bf16 liberado (485.0 MiB); entrada SK-42bf (H2048 con signos, int8 por "
               "token) + SK-56 m1 hasta 16 filas, m2 desde 17")


@pytest.mark.parametrize("lineas,ok", [
    ([LM_I8_CARGA.format(r=r) for r in (0, 1)] + [LM_I8.format(r=r) for r in (0, 1)],
     True),
    ([LM_I8.format(r=r) for r in (0, 1)], False),
    ([LM_I8_CARGA.format(r=r) for r in (0, 1)] + [LM_BF16.format(r=r) for r in (0, 1)],
     False),
    ([LM_I8_CARGA.format(r=r) for r in (0, 1)] + [LM_PN139.format(r=r) for r in (0, 1)],
     False),
])
def test_revisar_lm_head_int8(tmp_path, lineas, ok):
    """con --lm-head-int8 la fila lm_head es ok solo si los dos rangos dicen int8rg
    con la entrada int8 rotada y escribieron su linea de carga; si no, corta."""
    log = tmp_path / "servidor.log"
    log.write_text("\n".join(["(APIServer pid=0) INFO arrancando", *lineas]) + "\n")
    panel = PanelFalso()
    assert pq.revisar_lm_head(log, panel, False, int8=True) is (
        all("int8rg [" in x for x in lineas[-2:]))
    panel = PanelFalso()
    if ok:
        pq.revisar_lm_head_int8(log, panel)
        assert all(" ok " in f for f in panel.filas) and len(panel.filas) == 4
    else:
        with pytest.raises(SystemExit):
            pq.revisar_lm_head_int8(log, panel)
    assert all(len(f) <= 140 for f in panel.filas)


def test_lm_head_bf16_e_int8_se_excluyen():
    import argparse

    import llaves_q4

    ap = argparse.ArgumentParser()
    ap.add_argument("modo")
    llaves_q4.agregar(ap)
    a = ap.parse_args(["base", "--lm-head-bf16", "--lm-head-int8"])
    with pytest.raises(SystemExit, match="no va con"):
        llaves_q4.prender(a, False)
    a = ap.parse_args(["base", "--lm-head-int8"])
    assert llaves_q4.configuracion(a) == "base+lm_head_int8"


def test_ple_int4_y_ple_proy_int8_se_excluyen():
    """SK-90 (tabla int4g32m) entrega fp32 sin escala global; --ple-proy-int8 esta
    hecha para la busqueda FP8: no van juntas hasta adaptarla."""
    import argparse

    import llaves_q4

    ap = argparse.ArgumentParser()
    ap.add_argument("modo")
    llaves_q4.agregar(ap)
    a = ap.parse_args(["base", "--ple-int4", "--ple-proy-int8"])
    with pytest.raises(SystemExit, match="no va con"):
        llaves_q4.prender(a, False)


S16 = ("(Worker_TP{r} pid=1) INFO 12-07 20:00:00 [model.py:830] [Q4 marlin_s16] "
       "cargada {v} (/x/kernels/marlin_s16/build)")
FALTA = ("[PN130] falta la extension compilada en /x/build (se compila en el build de "
         "la imagen): Marlin W4A8 corre sin escalas int16, unos 11% mas lento en "
         "prefill")


@pytest.mark.parametrize("lineas,ok", [
    ([S16.format(r=0, v="si"), S16.format(r=1, v="si")], True),
    ([FALTA, FALTA, FALTA, S16.format(r=0, v="no"), S16.format(r=1, v="no")], False),
    ([S16.format(r=0, v="si")], False),
    ([FALTA], False),
    ([FALTA, S16.format(r=0, v="si"), S16.format(r=1, v="si")], False),
])
def test_revisar_marlin_s16(tmp_path, lineas, ok):
    """fila marlin_s16: cargada en los dos rangos y ningun aviso de que falta (el
    registro de los quince arranques del 06-07/12: falta=3 y ninguna cargada)."""
    log = tmp_path / "servidor.log"
    log.write_text("\n".join(["(APIServer pid=0) INFO arrancando", *lineas]) + "\n")
    panel = PanelFalso()
    assert pq.revisar_marlin_s16(log, panel) is ok
    assert panel.filas[-1].startswith("marlin_s16   " + ("ok " if ok else "MAL"))
    assert f"falta={sum('falta la extension' in x for x in lineas)}" in panel.filas[-1]


def test_largos_nuevos_un_pedido_por_largo_sin_calentar_y_el_primero_otra_vez():
    """Si el primer pedido de cada largo paga un costo fijo, los tres largos nuevos lo
    pagan y la repeticion no: un pedido por largo, sin calentamiento, de max_tokens 1,
    y el primero repetido al final. El pp de cada uno en pp_largos_nuevos."""
    s, fila = ServidorDeBateria(), {}
    pq.largos_nuevos(s, SimpleNamespace(segundos_largo=60), fila, TokenizerFalso())
    largos = [len(p[1]) for p in s.pedidos]
    assert largos == [*pq.LARGOS_NUEVOS, pq.LARGOS_NUEVOS[0]]
    assert all(p[2] == 1 for p in s.pedidos)
    assert not any("calentamiento" in p[0] for p in s.pedidos)
    assert fila["pp_largos_nuevos"] == "3000/3000/3000/3000"
    fila_panel = s.panel.filas[-1]
    assert fila_panel.startswith("largos nuevos ok ") and len(fila_panel) <= 140


def test_revisar_jit_cuenta_por_kernel(tmp_path):
    w = ("(Worker_TP0 pid=1) WARNING 12-07 12:56:30 [jit_monitor.py:141] Triton kernel "
         "JIT compilation during inference: {}. This causes a latency spike")
    log = tmp_path / "servidor.log"
    log.write_text("\n".join([w.format("chunk_o_kernel"), w.format("chunk_o_kernel"),
                              w.format("_qsa_mqa_paged_kernel"), "otra linea"]))
    panel = PanelFalso()
    pq.revisar_jit(log, panel, True)
    assert panel.filas == ["jit          3 durante la prueba (cada una): "
                           "chunk_o_kernel x2, _qsa_mqa_paged_kernel x1"]


def test_revisar_jit_con_el_formato_detallado(tmp_path):
    """Con --jit-detalle el nombre va seguido de " (constexprs=...)": la primera version
    de la fila no lo contaba y dio "jit 0" con 12 compilaciones en el registro."""
    log = tmp_path / "servidor.log"
    log.write_text(
        "(Worker_TP1 pid=4055341) WARNING 12-07 13:03:58 [jit_monitor.py:138] Triton "
        "kernel JIT compilation during inference: _expand_qsa_indices_kernel "
        "(constexprs={BLOCK_TOPK=512, COLUMN_BLOCK=256}; signature={rows='i32'})\n")
    panel = PanelFalso()
    pq.revisar_jit(log, panel, True)
    assert panel.filas == ["jit          1 durante la prueba (cada una): "
                           "_expand_qsa_indices_kernel x1"]


def _carga_hc(r, uno):
    return (f"[HC int8] rango {r}: 81 lecturas con pesos w8fh (81 de la cache /c, 0 "
            f"convertidas); 337.0 MiB mas por placa (los bf16 quedan para mas de 1 fila); "
            f"1 fila por {uno}\n")


_VARIAS = "[HC a8] varias filas por SK-81 (1 a 48; mas por bf16)\n"


@pytest.mark.parametrize("uno,extra,ok", [
    ("SK-81 (entrada int8, w8a8h16)", _VARIAS, True),
    ("SK-81 (entrada int8, w8a8h16)", "", False),
    ("SK-81 (entrada int8, w8a8h16)", "[HC a8] varias filas por SK-81 (1 a 16; mas por bf16)\n",
     False),
    ("SK-55", _VARIAS, False),
    ("SK-53 + SK-54", _VARIAS, False),
])
def test_revisar_hc_a8(uno, extra, ok):
    import llave_hc_int8_q4 as l8

    texto = _carga_hc(0, uno) + _carga_hc(1, uno) + extra
    bien, fila = l8.revisar_texto_a8(texto)
    assert bien is ok and fila.startswith(f"llave HC a8   {'ok ' if ok else 'MAL'}")
    assert len(fila) <= 140
    assert ("1 a 48 filas por SK-81" in fila) is (extra == _VARIAS)
    # la fila de HC int8 pide SK-81 con --hc-a8 y SK-55 sin ella
    carga = _carga_hc(0, uno) + _carga_hc(1, uno)
    assert l8.revisar_texto(carga, a8=True)[0] is uno.startswith("SK-81")
    assert l8.revisar_texto(carga, a8=False)[0] is (uno == "SK-55")


def test_hc_a8_prende_hc_int8_y_hc_sk():
    import argparse

    import llaves_q4

    ap = argparse.ArgumentParser()
    ap.add_argument("modo")
    llaves_q4.agregar(ap)
    a = ap.parse_args(["base", "--hc-a8"])
    assert llaves_q4.configuracion(a) == "base+hc_sk+hc_int8+hc_a8"
    a = ap.parse_args(["base", "--hc-int8"])
    assert llaves_q4.configuracion(a) == "base+hc_sk+hc_int8"


@pytest.mark.parametrize("texto,ok", [
    ("todo bien\n", True),
    ("W hc_int8_q4: la barrera de SK-55 llego al tope en la placa 1; desde ahora\n", False),
    ("W hc_int8_q4: la barrera de SK-55 llego al tope en la placa cuda:0; desde\n", False),
])
def test_revisar_barreras(tmp_path, texto, ok):
    log = tmp_path / "s.log"
    log.write_text(texto)
    panel = PanelFalso()
    assert pq.revisar_barreras(log, panel) is ok
    assert panel.filas[0].startswith(f"barreras     {'ok ' if ok else 'MAL'}")
    assert len(panel.filas[0]) <= 140


def test_igual_que_elige_una_fila_y_compara_hashes_y_consistencia(tmp_path):
    """--igual-que: la fila de referencia es la de esa fecha o la unica de ese commit
    (si no hay una sola, error antes de levantar); la fila igual-que es ok con los
    mismos hashes y la misma consistencia, MAL si uno difiere."""
    reg = tmp_path / "pruebas.tsv"
    cab = ["fecha", "modo", "no_argmax_300", "hash_prosa", "hash_codigo", "commit"]
    filas = [["2026-12-07 19:47:04", "base+x", "15", "6df5d0ffeb", "bd2f4427fc",
              "88b0b83131"],
             ["2026-12-07 13:02:02", "base+x", "8", "c4655acd10", "3437405fb9",
              "3c12cbc5ef"],
             ["2026-12-07 13:30:00", "base+x", "8", "aaaa", "bbbb", "3c12cbc5ef"]]
    reg.write_text("\n".join("\t".join(f) for f in [cab, *filas]) + "\n")
    ref = pq.fila_de_referencia(reg, "2026-12-07 19:47:04")
    assert ref["hash_prosa"] == "6df5d0ffeb"
    assert pq.fila_de_referencia(reg, "88b0b8")["fecha"] == "2026-12-07 19:47:04"
    with pytest.raises(SystemExit, match="2 filas"):
        pq.fila_de_referencia(reg, "3c12cbc5ef")
    with pytest.raises(SystemExit, match="0 filas"):
        pq.fila_de_referencia(reg, "no-esta")
    p = PanelFalso()
    igual = {"hash_prosa": "6df5d0ffeb", "hash_codigo": "bd2f4427fc",
             "no_argmax_300": 15}
    assert pq.comparar_respuestas(ref, igual, p)
    assert p.filas[-1].startswith("igual-que    ok ")
    assert not pq.comparar_respuestas(ref, igual | {"hash_codigo": "ffff"}, p)
    assert p.filas[-1].startswith("igual-que    MAL")
    assert "(ref bd2f4427fc)" in p.filas[-1]
    assert not pq.comparar_respuestas(ref, igual | {"no_argmax_300": 16}, p)


def test_igual_que_compara_cada_perfil_de_opencode():
    """Con ``--muestreo opencode`` cada perfil (coder, coder_pp0, primary sobre el
    prompt de codigo) es un caso de igual-que, con su huella completa: el 17-12 la
    fila decia «4 casos» y los perfiles se comparaban a mano. Uno distinto es MAL y
    lo nombra; una referencia sin perfiles los deja «sin referencia»."""
    base = {"fecha": "f", "commit": "c", "modo": "dflash", "no_argmax_300": 7,
            "hash_prosa": "a1", "hash_codigo": "b2"}
    hashes = {"coder": "9150e3fa14", "coder_pp0": "e8b3675fcb",
              "primary": "162de200f6"}
    perf = {}
    for n, h in hashes.items():
        perf[f"hash_oc_{n}_codigo"] = h
        perf[f"hash_oc_{n}_codigo_todo"] = f"{h[::-1]}/1200"
    assert set(hashes) == set(pq.PERFILES_OPENCODE)
    p = PanelFalso()
    assert pq.comparar_respuestas(base | perf, base | perf, p)
    assert "5 casos" in p.filas[-1]
    for n in hashes:
        assert any(f.startswith("igual-que    ok  opencode " + n) and "completa"
                   in f for f in p.filas)
    otro = perf | {"hash_oc_coder_pp0_codigo_todo": "ffff/1200"}
    p = PanelFalso()
    assert not pq.comparar_respuestas(base | perf, base | otro, p)
    assert "opencode coder_pp0 ffff/1200" in p.filas[-1]
    p = PanelFalso()
    assert pq.comparar_respuestas(base, base | perf, p)
    assert sum("sin referencia" in f for f in p.filas) == 3


def test_igual_que_con_otro_numero_de_tokens_del_borrador():
    """--tokens 4 contra una corrida de 7 (o una fila de dflash sin la columna, que
    iba con 7): los casos greedy se comparan por hash igual que siempre; el de sorteo
    (opencode) se informa sin contar como MAL, porque la muestra depende de los
    pasos. Con los mismos tokens el sorteo distinto sigue siendo MAL."""
    ref = {"fecha": "f", "commit": "c", "modo": "dflash+topk_sk", "no_argmax_300": 7,
           "hash_prosa": "a1", "hash_codigo": "b2", "hash_opencode": "o1",
           "hash_opencode_todo": "o1todo/2000"}
    cuatro = ref | {"tokens_borrador": "4", "hash_opencode": "o9",
                    "hash_opencode_todo": "o9todo/2000"}
    p = PanelFalso()
    assert pq.comparar_respuestas(ref, cuatro, p)
    assert any("sorteo, borrador 4 contra 7" in f and "distinto, esperable" in f
               for f in p.filas)
    assert "borrador 4 (ref 7)" in p.filas[-1]
    assert all(len(f) <= 140 for f in p.filas)
    p = PanelFalso()
    assert not pq.comparar_respuestas(ref, cuatro | {"hash_codigo": "ff"}, p)
    assert not pq.comparar_respuestas(ref | {"tokens_borrador": "4"}, cuatro, p)


def test_tokens_del_borrador_solo_con_dflash():
    ap = pq.parser()
    for linea in (["base", "--tokens", "4"], ["dflash", "--tokens", "8"],
                  ["dflash", "--tokens", "0"]):
        with pytest.raises(SystemExit):
            pq.revisar_args(ap, ap.parse_args(linea))


def test_motivo_de_la_coherencia_de_codigo():
    assert pq.por_que_no_compila("```python\ndef f(): pass\n```") == "compila"
    assert pq.por_que_no_compila("```python\ndef f(:\n```").startswith(
        "SyntaxError linea 1")
    assert pq.por_que_no_compila("```python\ndef f():\n    return 1\n") == (
        "sin bloque ```python cerrado")


def test_modelo_sin_barra_es_una_carpeta_de_datos(tmp_path, monkeypatch):
    """--modelo q4-w4r368 es datos/q4-w4r368 (la A1 del 07-12 corto con
    vllm-idiotsavant/q4-w4r368: no hay config.json); con barra, la ruta tal cual."""
    import llaves_q4

    (tmp_path / "q4-w4r368").mkdir()
    (tmp_path / "q4-w4r368" / "config.json").write_text("{}")
    a = SimpleNamespace(modelo="q4-w4r368", modo="base", tap_hc=None)
    assert llaves_q4.modelo_pedido(a, tmp_path) == (tmp_path / "q4-w4r368").resolve()
    monkeypatch.setattr(candado_gpu, "datos", lambda: tmp_path)
    assert llaves_q4.modelo_pedido(a) == (tmp_path / "q4-w4r368").resolve()
    monkeypatch.chdir(tmp_path)
    a.modelo = "./q4-w4r368"
    assert llaves_q4.modelo_pedido(a, tmp_path / "otra") == (
        tmp_path / "q4-w4r368").resolve()
    # --candidata con --modelo por nombre: es la misma carpeta, no corta
    propio = llaves_q4.CANDIDATA["modelo"]
    (tmp_path / propio).mkdir(exist_ok=True)
    c = SimpleNamespace(candidata=True, modelo=propio)
    llaves_q4.aplicar_candidata(c, tmp_path)
    assert pathlib.Path(c.modelo) == tmp_path / propio


_AUTOTUNE = """\
(Worker_TP0 pid=11) INFO 12-07 20:03:05 [model.py:490] otra cosa
(Worker_TP0 pid=11) Triton autotuning for function chunk_fwd_kernel_o,
(Worker_TP0 pid=11) with key as (16, 128, 128, 64),
(Worker_TP1 pid=12) Triton autotuning for function chunk_fwd_kernel_o,
(Worker_TP0 pid=11) finished after 1.23s,
(Worker_TP0 pid=11) best config selected: BK: 64, BV: 64, num_warps: 4, num_stages: 2;
(Worker_TP1 pid=12) with key as (16, 128, 128, 64),
(Worker_TP1 pid=12) finished after 1.20s,
(Worker_TP1 pid=12) best config selected: BK: 32, BV: 64, num_warps: 2, num_stages: 3;
(Worker_TP0 pid=11) Triton autotuning for function l2norm_fwd_kernel,
with key as (128,),
finished after 0.10s,
best config selected: num_warps: 8;
"""


def test_leer_autotune_por_rango_y_con_lineas_sin_prefijo():
    e = pq.leer_autotune(_AUTOTUNE)
    assert e == [
        ("0", "chunk_fwd_kernel_o", "(16, 128, 128, 64)",
         "BK: 64, BV: 64, num_warps: 4, num_stages: 2"),
        ("1", "chunk_fwd_kernel_o", "(16, 128, 128, 64)",
         "BK: 32, BV: 64, num_warps: 2, num_stages: 3"),
        ("0", "l2norm_fwd_kernel", "(128,)", "num_warps: 8"),
    ]
    assert pq.leer_autotune("nada que ver\n") == []


def test_fila_autotune_huella_y_adjunto(tmp_path):
    log = tmp_path / "servidor.log"
    log.write_text(_AUTOTUNE)
    a = SimpleNamespace(sello="20261207-200000", adjuntos=tmp_path / "adj")
    p, fila = PanelFalso(), {}
    pq.revisar_autotune(log, p, a, fila)
    assert p.filas[-1].startswith("autotune     ok huella ")
    assert "r0 2 r1 1 elecciones" in p.filas[-1]
    adj = tmp_path / "adj" / "20261207-200000_autotune.txt"
    assert adj.read_text().count("\n") == 3
    h = fila["huella_autotune"]
    # otra eleccion en un rango cambia la huella
    log.write_text(_AUTOTUNE.replace("BK: 32", "BK: 64"))
    pq.revisar_autotune(log, p, a, fila2 := {})
    assert fila2["huella_autotune"] != h
    log.write_text("sin autotune\n")
    pq.revisar_autotune(log, p, a, {})
    assert p.filas[-1].startswith("autotune     MAL")


class _Repetidor:
    """Devuelve una pasada por pedido, en orden."""

    def __init__(self, *pasadas):
        self.pasadas = list(pasadas)
        self.pedidos = []

    def generar(self, nombre, ids, max_tokens, limite, logprobs=None):
        self.pedidos.append((nombre, list(ids), max_tokens, logprobs))
        return self.pasadas.pop(0)


def _pasada(ids, top=None, generados=300, cortado=False):
    top = top if top is not None else [{t: -0.1, t + 1: -2.5} for t in ids]
    return {"ids": ids, "generados": generados, "cortado": cortado, "texto": "",
            "top": top}


def test_repite_dos_pasadas_con_logprobs(tmp_path):
    ids = list(range(300))
    a = SimpleNamespace(segundos_largo=60, sello="S", adjuntos=tmp_path)
    p = PanelFalso()
    fila = {"hash_prosa": pq.huella(ids), "_ids_prosa": ids}
    s = _Repetidor(_pasada(ids), _pasada(ids))
    pq.repetir_prosa(s, a, fila, [1, 2, 3], p)
    assert [x[2:] for x in s.pedidos] == [(300, 20), (300, 20)]
    assert p.filas[-2].startswith("repite       ok ")
    assert p.filas[-1].startswith("repite lp    ok ")
    assert "1.er token igual;" in p.filas[-1]
    assert fila["hash_prosa_repite"] == fila["hash_prosa"]
    guardado = json.loads((tmp_path / "S_prosa_repite.txt").read_text())
    assert guardado["pasadas"][1]["ids"] == ids
    # el decode se separa en 15: casi empate ahi
    otro = ids[:15] + [7] + ids[16:]
    tb = [dict(d) for d in _pasada(ids)["top"]]
    tb[3] = {3: -0.1 + 1e-3, 4: -2.5}
    tb[15] = {7: -0.7, 15: -0.71}
    p = PanelFalso()
    pq.repetir_prosa(_Repetidor(_pasada(ids), _pasada(otro, tb)), a, fila, [1], p)
    assert p.filas[-2].startswith("repite       MAL")
    lp = p.filas[-1]
    assert lp.startswith("repite lp    MAL decode: 1.er token igual;")
    assert "1.o distinto 15" in lp and "dif max 0.001 (pos 3)" in lp
    assert lp.endswith("margen 1-2 ahi 2.4/0.01")
    assert fila["repite_lp"].startswith("decode|0|2/2|15|0.001|")
    # el primer token ya difiere: es el prefill
    tb2 = [dict(d) for d in _pasada(ids)["top"]]
    tb2[0] = {0: -0.1000001, 1: -2.5}
    p = PanelFalso()
    pq.repetir_prosa(_Repetidor(_pasada(ids), _pasada(ids, tb2)), a, fila, [1], p)
    assert p.filas[-1].startswith(
        "repite lp    MAL prefill: 1.er token dif 1e-07 en 2/2 comunes")
    # top distintos en el 1.er token (como C1 del 07-12): se compara en los comunes
    tb3 = [dict(d) for d in _pasada(ids)["top"]]
    tb3[0] = {0: -0.066, 1: -3.566, 99: -3.691}
    p = PanelFalso()
    pq.repetir_prosa(_Repetidor(_pasada(ids), _pasada(ids, tb3)), a, fila, [1], p)
    assert "1.er token dif 1.07 en 2/2 comunes" in p.filas[-1]
    sin_comunes = [dict(d) for d in _pasada(ids)["top"]]
    sin_comunes[0] = {50: -0.1, 51: -2.0}
    c = pq.comparar_pasadas(_pasada(ids), _pasada(ids, sin_comunes))
    assert c["dif_primero"] == float("inf") and c["comunes_primero"] == 0
    # cortado y sin logprobs
    p = PanelFalso()
    cortas = (_pasada(ids[:100], [], 100), _pasada(ids[:100], [], 100))
    pq.repetir_prosa(_Repetidor(*cortas), a, fila, [1], p)
    assert "cortado" in p.filas[-2] and p.filas[-1].startswith("repite lp    MAL el")
    # sin hash de prosa (sin tiempo): no hay fila
    p = PanelFalso()
    pq.repetir_prosa(_Repetidor(), a, {}, [1], p)
    assert p.filas == []


def test_adjunto_con_sello(tmp_path):
    a = SimpleNamespace(sello="S", adjuntos=tmp_path / "adj")
    assert pq.adjunto(a, "coherencia3", "texto").read_text() == "texto"
    assert pq.adjunto(SimpleNamespace(), "x", "y") is None


def test_generar_lee_los_logprobs_del_stream():
    """Con logprobs pide return_tokens_as_token_ids y arma {id: logprob} por token."""
    import io

    s = pq.Servidor("http://x", PanelFalso())
    vistos = {}
    trozos = [{"choices": [{"text": "a", "token_ids": [7],
                            "logprobs": {"top_logprobs": [{"token_id:7": -0.1,
                                                           "token_id:9": -2.0}]}}]},
              {"choices": [{"text": "b", "token_ids": [9],
                            "logprobs": {"top_logprobs": [{"token_id:9": -0.3}]}}]}]

    def post(ruta, cuerpo, timeout, stream=False):
        vistos.update(cuerpo)
        lineas = [f"data: {json.dumps(t)}\n".encode() for t in trozos]
        return io.BytesIO(b"".join(lineas + [b"data: [DONE]\n"]))

    s._post = post
    r = s.generar("x", [1, 2], 2, 1e18, logprobs=20)
    assert vistos["logprobs"] == 20 and vistos["return_tokens_as_token_ids"]
    assert r["ids"] == [7, 9] and r["top"] == [{7: -0.1, 9: -2.0}, {9: -0.3}]
    r = s.generar("x", [1, 2], 2, 1e18)
    assert r["top"] == []


def test_la_ficha_es_la_de_pensar_q4():
    """Una sola fuente de la ficha del Qwen4: la de pruebas_q4 (DFlash2) es la de
    pensar_q4 con pensamiento, con la misma semilla."""
    import pensar_q4

    assert pq.FICHA == pensar_q4.FICHA["pensando"]
    assert pq.SEMILLA_FICHA == pensar_q4.SEMILLA


def test_muestreo_ficha_va_en_el_pedido_y_en_la_fila():
    """--muestreo ficha (DECISIONES fila 42): los pedidos de velocidad otra vez con
    T=1.0, top_p 0.95, top_k 20 y la semilla fija en el cuerpo del pedido; sin
    muestreo, el cuerpo sigue en greedy. Tokens por paso, tg y hash por pedido en la
    fila, y una fila ok por pedido en el panel."""
    import io

    s = pq.Servidor("http://x", PanelFalso())
    cuerpos = []

    def post(ruta, cuerpo, timeout, stream=False):
        cuerpos.append(dict(cuerpo))
        trozos = [{"choices": [{"text": "a", "token_ids": [7]}]},
                  {"choices": [{"text": "b", "token_ids": [9]}]}]
        lineas = [f"data: {json.dumps(t)}\n".encode() for t in trozos]
        return io.BytesIO(b"".join(lineas + [b"data: [DONE]\n"]))

    s._post = post
    s.generar("x", [1], 2, 1e18)
    assert cuerpos[-1]["temperature"] == 0 and "seed" not in cuerpos[-1]
    s.generar("x", [1], 2, 1e18, muestreo={**pq.FICHA, "seed": pq.SEMILLA_FICHA})
    c = cuerpos[-1]
    assert (c["temperature"], c["top_p"], c["top_k"]) == (1.0, 0.95, 20)
    assert c["seed"] == pq.SEMILLA_FICHA and c["stream"]

    class ConMetricas(ServidorDeBateria):
        def __init__(self):
            super().__init__()
            self.n, self.muestreos = 0, []

        def metricas(self):
            self.n += 1
            return {D: [10.0 * self.n], A: [20.0 * self.n], P: [9.0 * self.n]}

        def generar(self, nombre, ids, max_tokens, limite, logprobs=None,
                    muestreo=None):
            self.muestreos.append(muestreo)
            return super().generar(nombre, ids, max_tokens, limite, logprobs)

    falso, fila = ConMetricas(), {}
    try:
        pq.usar_textos("en")
        pq.muestreo_ficha(falso, TokenizerFalso(),
                          SimpleNamespace(segundos=60, max_tokens=8), fila)
        tipos = [*pq.PEDIDOS, *pq.SUELTOS]
    finally:
        pq.usar_textos("es")
    assert [p[0] for p in falso.pedidos] == [f"ficha {t}" for t in tipos]
    assert all(m == {**pq.FICHA, "seed": pq.SEMILLA_FICHA} for m in falso.muestreos)
    for t in tipos:
        assert fila[f"tpp_ficha_{t}"] == 3.0 and fila[f"hash_ficha_{t}"]
    assert "seed=20261207" in fila["muestreo"]
    filas = [f for f in falso.panel.filas if f.startswith("ficha")]
    assert len(filas) == len(tipos) and all(f[13:16] == "ok " for f in filas)


def test_perfiles_opencode_son_los_de_opencode_q4():
    """--muestreo opencode: perfiles genericos (sin nombres de la configuracion del
    dueño) con top_k 20; la presencia de los perfiles con pensamiento es la de
    opencode_q4 (DECISIONES 51), coder_pp0 es coder sin ella, y el esfuerzo de primary
    es el que opencode_q4 manda para "medium"."""
    import opencode_q4

    P = pq.PERFILES_OPENCODE
    assert set(P) == {"coder", "coder_pp0", "primary"}
    assert all(d["muestreo"]["top_k"] == 20 for d in P.values())
    for perfil in ("coder", "primary"):
        assert P[perfil]["muestreo"]["presence_penalty"] == \
            opencode_q4.PRESENCIA_PENSANDO
    assert P["coder_pp0"]["muestreo"] == {**P["coder"]["muestreo"],
                                          "presence_penalty": 0.0}
    assert P["primary"]["esfuerzo"] == opencode_q4.mapear_esfuerzo(True, "medium")[1]
    assert P["coder"]["esfuerzo"] == "low"


def test_muestreo_opencode_filas_por_caso_repite_y_comparacion(tmp_path):
    """--muestreo opencode: cada perfil sobre el prompt de codigo (con el esfuerzo del
    perfil) y los 3 de agente, con la semilla fija en el pedido; una fila por caso, la
    repeticion con su hash y, por prompt, tok/paso y ms/paso de greedy (de la bateria)
    contra cada perfil."""
    class ConMetricas(ServidorDeBateria):
        def __init__(self):
            super().__init__()
            self.n, self.muestreos = 0, []

        def metricas(self):
            self.n += 1
            return {D: [10.0 * self.n], A: [20.0 * self.n], P: [9.0 * self.n]}

        def generar(self, nombre, ids, max_tokens, limite, logprobs=None,
                    muestreo=None):
            self.muestreos.append(muestreo)
            return super().generar(nombre, ids, max_tokens, limite, logprobs)

    plan = tmp_path / "plan.jsonl"
    plan.write_text("".join(
        json.dumps({"id": f"oc-{k}", "grupo": "agente", "apartado": True,
                    "prompt": list(range(k * 10))}) + "\n" for k in (1, 2, 3)))
    falso = ConMetricas()
    fila = {"tpp_codigo": 3.35, "ms_paso_codigo": 10.11, "tpp_agente_1": 3.6,
            "_ms_paso_agente_1": 10.6}
    a = SimpleNamespace(max_tokens=8, plan_agente=str(plan))
    pq.muestreo_opencode(falso, TokenizerFalso(), a, fila, tmp_path)
    perfiles = list(pq.PERFILES_OPENCODE)
    casos = ["codigo", "agente 1", "agente 2", "agente 3"]
    assert [p[0] for p in falso.pedidos] == (
        [f"opencode {pf} {c}" for pf in perfiles for c in casos]
        + ["opencode coder codigo otra vez"])
    assert [p[2] for p in falso.pedidos[:4]] == [8, *[pq.TOKENS_AGENTE] * 3]
    for m, pf in zip(falso.muestreos, [pf for pf in perfiles for _ in casos]):
        assert m == {**pq.PERFILES_OPENCODE[pf]["muestreo"],
                     "seed": pq.SEMILLA_OPENCODE}
    filas = falso.panel.filas
    por_caso = [f for f in filas if f.startswith("opencode     ")]
    assert len(por_caso) == 12 and all(f[13:16] == "ok " for f in por_caso)
    assert any(f.startswith("opencode repite ok  coder codigo") for f in filas)
    assert ("opencode cmp codigo   tok/paso greedy | coder | coder_pp0 | primary: "
            "3.35 | 3.00 | 3.00 | 3.00") in filas
    assert ("opencode cmp agente 2 tok/paso greedy | coder | coder_pp0 | primary: "
            "- | 3.00 | 3.00 | 3.00") in filas
    assert any(f.startswith("opencode cmp agente 1 ms/paso  greedy | coder | "
                            "coder_pp0 | primary: 10.60 | ") for f in filas)
    assert f"seed={pq.SEMILLA_OPENCODE}" in fila["muestreo"]


class PorSemilla(ServidorDeBateria):
    """Servidor falso cuyo tok/paso depende de la semilla del pedido: 3 con la base,
    2 con la base + 1000, 4 con la base + 2000 (1 + aceptados / borradores)."""
    K = {0: 2, 1000: 1, 2000: 3}

    def __init__(self):
        super().__init__()
        self.d = self.acep = 0.0
        self.muestreos = []

    def metricas(self):
        return {D: [self.d], A: [self.acep], P: [self.acep]}

    def generar(self, nombre, ids, max_tokens, limite, logprobs=None, muestreo=None):
        self.muestreos.append(muestreo)
        self.d += 10
        self.acep += 10 * self.K[muestreo["seed"] - pq.SEMILLA_OPENCODE]
        return super().generar(nombre, ids, max_tokens, limite, logprobs)


def _opencode_con(tmp_path, **kw):
    plan = tmp_path / "plan.jsonl"
    plan.write_text("".join(
        json.dumps({"id": f"oc-{k}", "grupo": "agente", "apartado": True,
                    "prompt": list(range(k * 10))}) + "\n" for k in (1, 2, 3)))
    falso = PorSemilla()
    fila = {"tpp_codigo": 3.35, "ms_paso_codigo": 10.11}
    a = SimpleNamespace(max_tokens=8, plan_agente=str(plan), **kw)
    pq.muestreo_opencode(falso, TokenizerFalso(), a, fila, tmp_path)
    return falso, fila


def test_semillas_1_es_lo_de_siempre_y_3_agrega(tmp_path):
    """--semillas 1 (por defecto) no cambia nada: mismos pedidos, misma semilla,
    mismas filas que sin la opcion. --semillas 3: cada perfil y caso con las 3
    semillas fijas; cmp con la media y 'opencode agg' con media, desvio, tokens,
    pasos, tok/paso agregado (tokens / pasos) y ms/paso medio."""
    sin, fila_sin = _opencode_con(tmp_path)
    uno, fila_uno = _opencode_con(tmp_path, semillas=1)
    assert sin.pedidos == uno.pedidos and sin.muestreos == uno.muestreos
    assert sin.panel.filas == uno.panel.filas and fila_sin == fila_uno
    assert {m["seed"] for m in uno.muestreos} == {pq.SEMILLA_OPENCODE}
    assert not any(f.startswith("opencode agg") for f in uno.panel.filas)

    tres, fila = _opencode_con(tmp_path, semillas=3)
    semillas = pq.semillas_opencode(3)
    assert semillas == [pq.SEMILLA_OPENCODE + 1000 * i for i in range(3)]
    por_caso = 4 * len(pq.PERFILES_OPENCODE) * 3
    assert [m["seed"] for m in tres.muestreos[:por_caso]] == semillas * (por_caso // 3)
    assert tres.muestreos[-1]["seed"] == pq.SEMILLA_OPENCODE     # repite: la base
    filas = tres.panel.filas
    assert len([f for f in filas if f.startswith("opencode     ok")]) == por_caso
    assert any(f.startswith("opencode repite ok  coder codigo") for f in filas)
    assert ("opencode cmp codigo   tok/paso greedy | coder | coder_pp0 | primary: "
            "3.35 | 3.00 | 3.00 | 3.00 (media de las semillas)") in filas
    # tok/paso 3, 2, 4 con 8 tokens cada uno: pasos 8/3 + 4 + 2 = 8.67, agregado
    # 24 / 8.67 = 2.77; ms/paso 1000 * tpp / 150 = 20, 13.33, 26.67 -> 20.00
    assert ("opencode agg codigo   coder     3 semillas: tok/paso media 3.00 desvio "
            "1.00; tokens 24, pasos 9, tok/paso agregado 2.77; ms/paso medio "
            "20.00") in filas
    assert len([f for f in filas if f.startswith("opencode agg")]) == 4 * 3
    assert "3 semillas" in fila["muestreo"]


def test_semillas_solo_con_muestreo_opencode():
    for args in (["dflash", "--semillas", "3"],
                 ["dflash", "--muestreo", "ficha", "--semillas", "2"],
                 ["dflash", "--muestreo", "opencode", "--semillas", "0"]):
        ap = pq.parser()
        with pytest.raises(SystemExit):
            pq.revisar_args(ap, ap.parse_args(args), pathlib.Path("/d"))


# ───────────── registro_servidor: prefijos de rango cruzados ─────────────
def test_registro_servidor_atribuye_los_prefijos_cruzados():
    """Renglones reales de C2 (07-12): el texto va con el primer prefijo y el renglon
    sin prefijo que sigue, con el que sobro."""
    import registro_servidor as rs

    crudo = ("(Worker_TP0 pid=1) (Worker_TP1 pid=2) INFO 12-07 21:32:28 [a.py:1] uno\n"
             "INFO 12-07 21:32:28 [a.py:2] dos\n"
             "(Worker_TP0 pid=1) INFO 12-07 21:32:28 [a.py:3] tres\n"
             "Traceback (most recent call last):\n"
             "INFO 12-07 21:32:29 [a.py:4] suelto\n")
    assert rs.con_rangos(crudo).splitlines() == [
        "(Worker_TP0 pid=1) INFO 12-07 21:32:28 [a.py:1] uno",
        "(Worker_TP1 pid=2) INFO 12-07 21:32:28 [a.py:2] dos",
        "(Worker_TP0 pid=1) INFO 12-07 21:32:28 [a.py:3] tres",
        "Traceback (most recent call last):",
        "INFO 12-07 21:32:29 [a.py:4] suelto",
    ]


def test_todos_los_lectores_de_filas_leen_con_registro_servidor():
    """Ningun lector de filas por rango lee el registro del servidor a mano: todos
    pasan por registro_servidor.leer (el MAL falso de C2 del 07-12)."""
    carpeta = pathlib.Path(pq.__file__).parent
    lectores = [p for p in carpeta.glob("*.py")
                if "Worker_TP" in p.read_text() and p.name != "registro_servidor.py"]
    assert lectores
    for p in lectores:
        assert "log.read_text(" not in p.read_text(), p.name


# ───────────── DFlash2 en ingles (DECISIONES fila 42) ─────────────
def test_idioma_de_la_bateria():
    """dflash va en ingles salvo --es; base y mtpN, en castellano (los hashes de la
    candidata)."""
    assert pq.idioma(SimpleNamespace(modo="dflash", es=False)) == "en"
    assert pq.idioma(SimpleNamespace(modo="dflash", es=True)) == "es"
    assert pq.idioma(SimpleNamespace(modo="base")) == "es"


def test_usar_textos_y_volver():
    import textos_en_q4 as en

    antes = (pq.DOCUMENTO, pq.PEDIDOS, pq.COHERENCIA, pq.COPIAS_LARGO)
    try:
        pq.usar_textos("en")
        assert pq.DOCUMENTO is en.DOCUMENTO and pq.SUELTOS is en.SUELTOS
        assert "Paris" in pq.COHERENCIA[0][1] and pq.COPIAS_LARGO == en.COPIAS_LARGO
        import re

        texto = pq.DOCUMENTO + "".join(pq.PEDIDOS.values())
        assert not re.search(r"[áéíóúñ¿¡]", texto)
    finally:
        pq.usar_textos("es")
    despues = (pq.DOCUMENTO, pq.PEDIDOS, pq.COHERENCIA, pq.COPIAS_LARGO)
    assert despues == antes
    assert pq.SUELTOS == {}


def test_textos_en_largos():
    """Con el tokenizer de verdad, en ingles: el de ~10k pasa MINIMO_LARGO, el
    calentamiento alcanza para cada pedido (tambien la funcion sin documento) con
    pocos n-gramas en comun, y los largos nuevos no son de la bateria."""
    from transformers import AutoTokenizer

    tk = AutoTokenizer.from_pretrained(TOKENIZER, trust_remote_code=True)

    def comunes(a, b, n):
        g = lambda x: {tuple(x[i:i + n]) for i in range(len(x) - n + 1)}  # noqa: E731
        return len(g(a) & g(b)) / len(g(b))

    try:
        pq.usar_textos("en")
        medidos = [pq.prompt_ids(tk, pq.DOCUMENTO + "\n---\n\n" + p)
                   for p in pq.PEDIDOS.values()]
        sueltos = [pq.prompt_ids(tk, p) for p in pq.SUELTOS.values()]
        largo = pq.prompt_largo(tk, "medida")
        cal_largo = pq.prompt_calentar(tk, largo, largo=True)
        assert min(len(largo), len(cal_largo)) >= pq.MINIMO_LARGO, len(largo)
        for m in (*medidos, *sueltos):
            cal = pq.prompt_calentar(tk, m)
            assert len(cal) == len(m)
            if m in medidos:
                assert comunes(cal, m, 2) < 1 / 3 and comunes(cal, m, 3) < 1 / 4
        fuente = pq.prompt_ids(tk, f"{pq.DOCUMENTO_CALENTAR}\n\n{pq.DOCUMENTO}\n---\n\n"
                                   f"{pq.PEDIDO_CALENTAR}")
        assert len(fuente) >= max(pq.LARGOS_NUEVOS)
        vistos = {len(m) for m in (*medidos, *sueltos)} | {
            len(medidos[0]) + 300, 2048, len(largo) % 2048}
        assert not vistos & set(pq.LARGOS_NUEVOS), vistos
        print(f"fila textos en: prosa {len(medidos[0])}, codigo {len(medidos[1])}, "
              f"funcion {len(sueltos[0])}, largo {len(largo)} tokens")
    finally:
        pq.usar_textos("es")


def test_esfuerzo_en_la_plantilla():
    """--esfuerzo llega a la plantilla (high y low dan otros ids) y la coherencia va
    con low aunque se pida high."""
    from transformers import AutoTokenizer

    tk = AutoTokenizer.from_pretrained(TOKENIZER, trust_remote_code=True)
    bajo = pq.prompt_ids(tk, "hi", "low")
    alto = pq.prompt_ids(tk, "hi", "high")
    assert bajo != alto
    viejo = pq.ESFUERZO
    try:
        pq.ESFUERZO = "high"
        assert pq.prompt_ids(tk, "hi") == alto
    finally:
        pq.ESFUERZO = viejo
    assert "prompt_ids(tk, pregunta, \"low\")" in __import__("inspect").getsource(
        pq.bateria)


def test_esfuerzo_por_defecto_high_con_dflash():
    """DECISIONES fila 42: dflash va con high si no se pide otro (tambien con --es);
    base y mtpN siguen en low (los hashes de la candidata); --esfuerzo manda. Las dos
    herramientas lo toman de ``esfuerzo(a)`` y lo anotan en la fila ``textos``."""
    import inspect
    from types import SimpleNamespace as N

    import verif_exacta_q4

    assert pq.esfuerzo(N(modo="dflash", esfuerzo=None)) == "high"
    assert pq.esfuerzo(N(modo="dflash", esfuerzo=None, es=True)) == "high"
    assert pq.esfuerzo(N(modo="dflash", esfuerzo="low")) == "low"
    assert pq.esfuerzo(N(modo="base", esfuerzo=None)) == "low"
    assert pq.esfuerzo(N(modo="mtp3", esfuerzo="high")) == "high"
    for m in (pq, verif_exacta_q4):
        fuente = inspect.getsource(m.main)
        assert "esfuerzo(a)" in fuente and "reasoning_effort " in fuente
        assert m.parser().parse_args(["dflash"]).esfuerzo is None


# ───────────── el comando exacto, antes de gastar un lanzamiento ─────────────
CANDIDATA_SERVIDA = [
    "base --candidata --igual-que 790bbf2c2b --exigir-limpio --fondo",
    "base --candidata --exigir-limpio --fondo",
    "dflash --candidata --tap-hc attn_in_next --muestreo ficha --exigir-limpio --fondo",
    "dflash --candidata --tap-hc attn_in_next --muestreo opencode --exigir-limpio "
    "--fondo",
    "dflash --candidata --tap-hc attn_in_next --exigir-limpio --fondo",
    "dflash --candidata --exigir-limpio --fondo",
    "dflash --candidata --es --esfuerzo low --exigir-limpio --fondo",
]


def _datos_con_la_candidata(tmp_path):
    import llaves_q4

    (tmp_path / llaves_q4.CANDIDATA["modelo"]).mkdir()
    (tmp_path / llaves_q4.CANDIDATA["modelo"] / "config.json").write_text("{}")
    return tmp_path


@pytest.mark.parametrize("linea", CANDIDATA_SERVIDA)
def test_el_comando_con_la_candidata_se_acepta(linea, tmp_path):
    """El 07-12 la corrida DFlash2 con --candidata corto al segundo (``--a8 va solo
    con base``) despues de lanzarla: cada linea de comandos de la candidata que se
    lanza pasa por el parser real y por todo lo que corta por argumentos
    (``revisar_args``: --candidata y ``llaves_q4.validar``), sin panel ni placa."""
    import llaves_q4

    datos = _datos_con_la_candidata(tmp_path)
    ap = pq.parser()
    a = ap.parse_args(linea.split())
    pq.revisar_args(ap, a, datos)
    assert {ll.sufijo for ll in llaves_q4.prendidas(a)} >= set(
        llaves_q4.candidata_para(a.modo))


def test_candidata_sin_una_llave(tmp_path):
    """``--candidata-sin topk_sk``: la candidata entera menos esa llave (para medirla
    con y sin ella); una que no es de la candidata, o sin --candidata, corta."""
    import llaves_q4

    datos = _datos_con_la_candidata(tmp_path)
    ap = pq.parser()
    a = ap.parse_args("dflash --candidata --candidata-sin topk_sk --fondo".split())
    pq.revisar_args(ap, a, datos)
    prendidas = {ll.sufijo for ll in llaves_q4.prendidas(a)}
    assert "topk_sk" not in prendidas
    assert prendidas >= set(llaves_q4.candidata_para(a.modo)) - {"topk_sk"}
    for linea in ("dflash --candidata --candidata-sin arbol --fondo",
                  "dflash --candidata-sin topk_sk --fondo"):
        with pytest.raises(SystemExit):
            pq.revisar_args(ap, ap.parse_args(linea.split()), datos)


def test_verif_exacta_con_la_candidata_se_acepta(tmp_path):
    import llaves_q4
    import verif_exacta_q4

    datos = _datos_con_la_candidata(tmp_path)
    a = verif_exacta_q4.parser().parse_args(
        "dflash --candidata --tap-hc attn_in_next --exigir-limpio --fondo".split())
    llaves_q4.aplicar_candidata(a, datos)
    llaves_q4.validar(a, False, datos)


@pytest.mark.parametrize("linea, motivo", [
    ("mtp3 --candidata --fondo", "solo con base, dflash"),
    ("base --candidata --tap-hc attn_in_next --fondo", "--tap-hc va solo con dflash"),
    ("base --candidata --muestreo ficha --fondo", "--muestreo ficha"),
    ("base --candidata --muestreo opencode --fondo", "--muestreo opencode"),
    ("dflash --candidata --kl --fondo", "--muestreo ficha|--kl solo con base"),
])
def test_el_comando_que_no_se_puede_servir_corta_antes(linea, motivo, tmp_path,
                                                       capsys):
    """Lo que no se puede servir corta en ``revisar_args``, antes del panel: mtpN con
    la candidata A8 (falta q4-w4r-mtp), el tap fuera de dflash, la ficha fuera de
    dflash, --kl con especulacion."""
    import re

    datos = _datos_con_la_candidata(tmp_path)
    ap = pq.parser()
    with pytest.raises(SystemExit) as e:
        pq.revisar_args(ap, ap.parse_args(linea.split()), datos)
    assert re.search(motivo, f"{e.value} {capsys.readouterr().err}")
