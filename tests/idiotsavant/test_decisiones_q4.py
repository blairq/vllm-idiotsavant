"""Guardas de lo decidido para el Qwen4 (docs/idiotsavant/qwen4/DECISIONES.md).

- La tabla ``llaves_q4.CANDIDATA`` y el bloque ``candidata`` del .md son lo mismo.
- ``--candidata`` prende esas llaves y ese checkpoint; sin ella nada cambia.
- La fila ``receta`` lee bien un registro de servidor de la candidata y marca MAL lo
  que no es lo decidido (PN139, otro checkpoint, llaves de mas o de menos).
- Ningun gancho nuevo por nombre de clase entra al codigo propio sin anotarse en el
  bloque ``ganchos`` del .md (el caso PN139: ``*LMHead`` agarraba el lm_head del Qwen4).
"""

import argparse
import difflib
import pathlib
import re
import sys

import pytest

RAIZ = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "tools" / "idiotsavant" / "qwen4"))
import llaves_q4  # noqa: E402
import receta_q4  # noqa: E402

DECISIONES = RAIZ / "docs" / "idiotsavant" / "qwen4" / "DECISIONES.md"


def _bloque(nombre: str) -> list[str]:
    m = re.search(rf"```{nombre}\n(.*?)```", DECISIONES.read_text(), re.S)
    assert m, f"DECISIONES.md no tiene el bloque ```{nombre}"
    return [x for x in m.group(1).splitlines() if x.strip()]


def test_candidata_igual_en_el_codigo_y_en_decisiones():
    md = {}
    for linea in _bloque("candidata"):
        clave, valor = linea.split(":", 1)
        md[clave.strip()] = valor.strip()
    codigo = {k: " ".join(v) if isinstance(v, tuple) else v
              for k, v in llaves_q4.CANDIDATA.items()}
    assert md == codigo
    sufijos = {ll.sufijo for ll in llaves_q4.LLAVES}
    assert set(llaves_q4.CANDIDATA["llaves"]) <= sufijos


def _args(*extra):
    ap = argparse.ArgumentParser()
    ap.add_argument("modo")
    llaves_q4.agregar(ap)
    a = ap.parse_args(["base", *extra])
    return a


def test_candidata_prende_sus_llaves_y_su_checkpoint(tmp_path):
    sin = _args()
    llaves_q4.aplicar_candidata(sin, tmp_path)
    assert llaves_q4.prendidas(sin) == [] and sin.modelo is None
    a = _args("--candidata")
    llaves_q4.aplicar_candidata(a, tmp_path)
    assert a.modelo == str(tmp_path / "q4-w4r368-ple4")
    pedidas = {ll.sufijo for ll in llaves_q4.prendidas(a)}
    # --hc-int8 pide --hc-sk y --a8 el router
    # en base no van --meta-sin-espera ni --borrador-penal/--borrador-filtros (solo
    # DFlash2)
    base = llaves_q4.candidata_para("base")
    assert set(base) == set(llaves_q4.CANDIDATA["llaves"]) - {
        "meta_sin_espera", "borrador_penal", "borrador_filtros"}
    assert set(llaves_q4.candidata_para("dflash")) == set(llaves_q4.CANDIDATA["llaves"])
    assert pedidas == set(base) | {"hc_sk", "router_sk"}
    a_mano = _args(*(f"--{s.replace('_', '-')}" for s in base),
                   "--modelo", a.modelo)
    assert llaves_q4.configuracion(a) == llaves_q4.configuracion(a_mano)
    with pytest.raises(SystemExit):
        llaves_q4.aplicar_candidata(_args("--candidata", "--modelo", "/otro"), tmp_path)


LM_BF16 = ("clase ParallelLMHeadQ4Bf16, metodo UnquantizedEmbeddingMethod, peso "
           "[124160, 2048] torch.bfloat16, PN139 no, entrada en el dtype del modelo")


def _registro(lm="clase ParallelLMHeadQ4Int8, metodo MetodoLmHeadInt8, peso int8rg "
              "[124160, 2048] torch.int8 + escala torch.float32 por fila, PN139 no, "
              "entrada int8 rotada por token (SK-42bf + SK-56)",
              modelo="/d/q4-w4r368-ple4", hc="SK-81 (entrada int8, w8a8h16)",
              ple_k="sk90"):
    """Las lineas que mira la receta, como salen en servidor_*.log (07-12)."""
    filas = [f"(APIServer pid=1) INFO 12-07 [api_utils.py:286] non-default args: "
             f"{{'model_tag': '{modelo}', 'port': 8010}}"]
    for r in range(2):
        filas += [
            f"(Worker_TP{r} pid=2) INFO [ple_layer.py:389] [SK-{ple_k[2:]}] PLE "
            f"language_model.model.layers.1.ple por {ple_k}: filas 0-80001792 de este "
            "rango",
            f"(Worker_TP{r} pid=2) INFO [hc_int8_q4.py:488] [HC int8] rango {r}: 81 "
            "lecturas con pesos w8fh (81 de la cache /c, 0 convertidas); 336.6 MiB "
            f"mas por placa (los bf16 quedan para mas de 1 fila); 1 fila por {hc}",
            f"(Worker_TP{r} pid=2) INFO [qsa_kv_int8.py:95] [Q4 KV int8] "
            f"language_model.model.layers.11.self_attn.attn rank {r}: KV int8 516 B "
            "por token (BS 2080, BLK 12064000, 1 bloques)",
            f"(Worker_TP{r} pid=2) INFO [model.py:819] [Q4 lm_head] {lm}",
        ]
    return "\n".join(filas) + "\n"


def _receta(texto, entorno=None, huella=None, ple="int4g32m"):
    c = llaves_q4.CANDIDATA
    esperadas = llaves_q4.esperadas(_args(*(f"--{s.replace('_', '-')}"
                                            for s in c["llaves"])))
    entorno = {k: "1" for k in esperadas} if entorno is None else entorno
    return receta_q4.revisar_texto(texto, entorno, c, esperadas,
                                   huella or c["huella"], ple)


def test_receta_de_la_candidata_de_hoy():
    """La corrida final del 07-12 (790bbf2c2b): todo ok, sin AVISO."""
    filas = _receta(_registro())
    assert [m for m, _ in filas] == ["ok "] * 6
    assert "lm_head int8rg, decidido int8rg" in filas[0][1]
    assert not receta_q4.PENDIENTES


# Las de la corrida de confirmacion (d285824848, 07-12 21:56): la tabla int4g32m por
# SK-90 en los dos rangos; la receta pedia SK-51 y dio MAL.
SK90_REAL = (
    "(Worker_TP0 pid=1769887) INFO 12-07 21:56:15 [ple_layer.py:408] [SK-90] PLE "
    "language_model.model.layers.1.ple por sk90: filas 0-80001792 de este rango\n"
    "(Worker_TP1 pid=1769888) INFO 12-07 21:56:15 [ple_layer.py:408] [SK-90] PLE "
    "language_model.model.layers.1.ple por sk90: filas 80001792-160003584 de este "
    "rango\n"
)


def test_receta_ple_int4_por_sk90_en_los_dos_rangos():
    sin_ple = "\n".join(ln for ln in _registro().splitlines() if "[SK-9" not in ln)
    filas = _receta(sin_ple + "\n" + SK90_REAL)
    assert filas[4] == ("ok ", "PLE int4g32m por sk90 en los rangos [0, 1], decidida "
                               "int4g32m")
    # un rango sin SK-90, o la tabla int4 por SK-51: MAL
    solo_r0 = SK90_REAL.splitlines()[0]
    assert _receta(sin_ple + "\n" + solo_r0)[4][0] == "MAL"
    assert _receta(_registro(ple_k="sk51"))[4][0] == "MAL"
    # fp8 se mira con SK-51
    assert "por sk51 en los rangos [0, 1]" in _receta(_registro(ple_k="sk51"),
                                                       ple="fp8")[4][1]


def test_receta_lo_servido_antes_es_mal():
    """lm_head bf16, HC w8fh (SK-55) y tabla fp8 ya no son AVISO: son MAL."""
    assert _receta(_registro(lm=LM_BF16))[0][0] == "MAL"
    assert _receta(_registro(hc="SK-55"))[1][0] == "MAL"
    assert _receta(_registro(), ple="fp8")[4][0] == "MAL"


@pytest.mark.parametrize("cambio, fila", [
    ({"lm": "clase ParallelLMHead, metodo INT4LMHeadEmbeddingMethod, peso [124160, "
      "1024] torch.int32, PN139 si, entrada int8 por token"}, 0),
    ({"modelo": "/d/q4-w4r"}, 2),
])
def test_receta_marca_mal_lo_que_no_es_lo_decidido(cambio, fila):
    filas = _receta(_registro(**cambio))
    assert filas[fila][0] == "MAL"


def test_receta_marca_mal_otra_huella_y_las_llaves_de_mas_o_de_menos():
    assert _receta(_registro(), huella="000000000000")[2][0] == "MAL"
    entorno = {"VLLM_Q4_A8": "1", "VLLM_Q4_GEMV": "1"}
    marca, fila = _receta(_registro(), entorno=entorno)[5]
    assert marca == "MAL" and "VLLM_Q4_GEMV" in fila and "VLLM_Q4_KV_INT8" in fila


def test_receta_ve_las_llaves_de_vllm_que_no_son_q4():
    """--candidata --triton-fijo (08-12 11:52): la llave pone
    VLLM_TRITON_FORCE_FIRST_CONFIG=1 pero la receta solo miraba VLLM_Q4_* y daba MAL
    "faltan". Puesta: ok; ausente o en 0: MAL; una no pedida en 1 no cuenta."""
    c = llaves_q4.CANDIDATA
    pedidas = [f"--{s.replace('_', '-')}" for s in c["llaves"]]
    esperadas = llaves_q4.esperadas(_args(*pedidas, "--triton-fijo"))
    assert "VLLM_TRITON_FORCE_FIRST_CONFIG" in esperadas

    def llaves(entorno):
        return receta_q4.revisar_texto(_registro(), entorno, c, esperadas,
                                       c["huella"], "int4g32m")[5]

    puestas = {k: "1" for k in esperadas}
    assert llaves(puestas)[0] == "ok "
    sin = {k: v for k, v in puestas.items() if k != "VLLM_TRITON_FORCE_FIRST_CONFIG"}
    for entorno in (sin, {**sin, "VLLM_TRITON_FORCE_FIRST_CONFIG": "0"}):
        marca, fila = llaves(entorno)
        assert marca == "MAL" and "VLLM_TRITON_FORCE_FIRST_CONFIG" in fila
    # sin --triton-fijo, la variable puesta en el entorno no es "de mas" de la receta
    assert _receta(_registro(), entorno={**{k: "1" for k in llaves_q4.esperadas(
        _args(*pedidas))}, "VLLM_TRITON_FORCE_FIRST_CONFIG": "1"})[5][0] == "ok "


def test_receta_llave_con_carpeta_exige_el_valor_exacto():
    """--volcado-capas pone VLLM_Q4_VOLCADO_CAPAS=DIR (no "1"): cuenta solo con ese DIR
    exacto; con "1" o con otra carpeta falta; una carpeta puesta sin pedir la llave es
    de mas."""
    c = llaves_q4.CANDIDATA
    pedidas = [f"--{s.replace('_', '-')}" for s in c["llaves"]]
    a = _args(*pedidas, "--volcado-capas")
    a.adjuntos, a.sello = pathlib.Path("/d/t/adj"), "20261208-120000"
    valores = llaves_q4.valores_propios(a)
    assert valores == {"VLLM_Q4_VOLCADO_CAPAS": "/d/t/adj/20261208-120000_volcado"}
    esperadas = llaves_q4.esperadas(a)
    base = {k: "1" for k in esperadas} | valores

    def llaves(entorno, esp=esperadas, val=valores):
        return receta_q4.revisar_texto(_registro(), entorno, c, esp, c["huella"],
                                       "int4g32m", val)[5]

    assert llaves(base)[0] == "ok "
    for otro in ("1", "/d/t/adj/otro_volcado", ""):
        marca, fila = llaves(base | {"VLLM_Q4_VOLCADO_CAPAS": otro})
        assert marca == "MAL" and "faltan ['VLLM_Q4_VOLCADO_CAPAS']" in fila
    # sin pedirla, la carpeta puesta es de mas
    sin = llaves_q4.esperadas(_args(*pedidas))
    marca, fila = llaves({k: "1" for k in sin} | valores, sin, {})
    assert marca == "MAL" and "de mas ['VLLM_Q4_VOLCADO_CAPAS']" in fila
    # --diag-huellas deja su llave en "1" (la carpeta va en Q4_DIAG_HUELLAS_DIR)
    assert llaves_q4.valores_propios(_args(*pedidas, "--diag-huellas")) == {}


def test_receta_corta_la_corrida_si_algo_es_mal(tmp_path):
    log = tmp_path / "servidor.log"
    log.write_text(_registro(modelo=str(tmp_path / "otro")))

    from panel_q4 import Panel

    p = Panel("receta", tmp_path / "avance.log")
    with pytest.raises(SystemExit, match="lo servido no es lo decidido"):
        receta_q4.revisar(log, p, tmp_path, {}, llaves_q4.CANDIDATA, {"VLLM_Q4_A8"})
    assert len(p.resultados) == 6
    assert all(f.startswith("receta ") for f in p.resultados)
    assert not p.avisos


def test_pendientes_de_la_receta_con_fecha_y_quien_los_cierra():
    """Un pendiente dice desde cuando y que lo cierra; si lo que lo cierra ya esta en
    el arbol (se unio su rama), lo servido viejo pasa a MAL: hay que sacarlo de aca."""
    for pieza, por_servido in receta_q4.PENDIENTES.items():
        for servido, (desde, cierra, archivo) in por_servido.items():
            assert re.fullmatch(r"\d{4}-\d\d-\d\d", desde) and cierra, (pieza, servido)
            ruta = RAIZ / archivo
            if archivo.startswith("datos/"):
                import candado_gpu

                ruta = candado_gpu.datos().parent / archivo
            assert not (archivo and ruta.exists()), (
                f"{archivo} ya esta: {pieza}={servido} deja de ser AVISO (sacarlo de "
                "receta_q4.PENDIENTES y actualizar DECISIONES.md)")
    # La HC w8fh la cierra --hc-a8 en la candidata (SK-81 ya esta unida, apagada) y
    # la PLE fp8, --ple-int4 (tabla convertida y SK-90 unido).
    for llave, pieza, servido in (("hc_a8", "hc", "w8fh"), ("ple_int4", "ple", "fp8")):
        assert not (llave in llaves_q4.CANDIDATA["llaves"]
                    and servido in receta_q4.PENDIENTES.get(pieza, {})), (
            f"--{llave.replace('_', '-')} entro en la candidata: {pieza}={servido} "
            "deja de ser AVISO (sacarlo de receta_q4.PENDIENTES y actualizar "
            "DECISIONES.md)")


def test_huella_cambia_con_la_cabecera(tmp_path):
    import json
    import struct

    (tmp_path / "config.json").write_text("{}")

    def escribir(forma):
        cab = json.dumps({"w": {"dtype": "I8", "shape": forma,
                                "data_offsets": [0, 4]}}).encode()
        (tmp_path / "a.safetensors").write_bytes(struct.pack("<Q", len(cab)) + cab
                                                 + b"\0" * 4)
        (tmp_path / "model.safetensors.index.json").write_text(json.dumps(
            {"weight_map": {"x.ngram_embedding.shard_0.weight": "a.safetensors"}}))

    escribir([4])
    h1 = receta_q4.huella_checkpoint(tmp_path)
    escribir([2, 2])
    assert receta_q4.huella_checkpoint(tmp_path) != h1
    # formato_ple lee el dtype del primer trozo
    cab = json.dumps({"x.ngram_embedding.shard_0.weight": {
        "dtype": "F8_E4M3", "shape": [4], "data_offsets": [0, 4]}}).encode()
    (tmp_path / "a.safetensors").write_bytes(struct.pack("<Q", len(cab)) + cab)
    assert receta_q4.formato_ple(tmp_path) == "fp8"


# Comparaciones por nombre de clase en el codigo propio (vllm/idiotsavant,
# vllm/models/qwen4_exp) o en lineas de parches del fork (_gNN, PNNN) fuera de el.
_NOMBRE = re.compile(r"(__name__|cls_name|class_name)\s*(==|!=|\bin\b)"
                     r"|__name__\)?\.(endswith|startswith)\("
                     r"|[\"'][A-Za-z_]+[\"']\s+in\s+type\("
                     # por la jerarquia: {c.__name__ for c in type(m).__mro__}
                     r"|\.__name__\s+for\s+\w+\s+in\s+type\(")


def _ganchos_por_nombre() -> set[str]:
    vistos = set()
    for f in sorted((RAIZ / "vllm").rglob("*.py")):
        rel = f.relative_to(RAIZ).as_posix()
        if "third_party" in rel:
            continue
        propio = rel.startswith(("vllm/idiotsavant/", "vllm/models/qwen4_exp/"))
        for linea in f.read_text(errors="replace").splitlines():
            if "__main__" in linea or linea.lstrip().startswith("#"):
                continue
            if _NOMBRE.search(linea) and (propio or re.search(r"_g\d+|PN\d+", linea)):
                vistos.add(rel)
    return vistos


def test_ganchos_por_nombre_de_clase_anotados_en_decisiones():
    anotados = {x.split()[0] for x in _bloque("ganchos")}
    assert _ganchos_por_nombre() == anotados


@pytest.mark.parametrize("llaves", [{}, {"VLLM_Q4_LM_HEAD_BF16": "1"},
                                    {"VLLM_Q4_LM_HEAD_INT8": "1"}])
def test_pn77_y_pn139_cerrados_para_el_qwen4(monkeypatch, llaves):
    """PN77 (y por el PN139) elige por nombre: ``*LMHead``. El Qwen4 usa siempre una
    clase propia que no termina asi, con o sin llaves (paso 1b del plan de union), y
    su cabeza MTP tambien; el 27B (``ParallelLMHead``) la sigue tomando como antes."""
    import inspect

    from vllm.idiotsavant import lm_head_q4
    from vllm.idiotsavant.kernels_legacy.lm_head_fp8_method import _is_lm_head
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
    from vllm.models.qwen4_exp.nvidia import mtp

    for k, v in llaves.items():
        monkeypatch.setenv(k, v)
    clase = lm_head_q4.clase()
    assert clase is not ParallelLMHead and issubclass(clase, ParallelLMHead)
    assert not _is_lm_head(object.__new__(clase))
    assert _is_lm_head(object.__new__(ParallelLMHead))
    assert "ParallelLMHeadQ4Bf16(" in inspect.getsource(mtp)


# --- Embudo de kernels (DECISIONES.md, «Embudo de kernels») ---

CUDA = RAIZ / "vllm" / "idiotsavant" / "kernels" / "cuda"
ETAPAS = ("escrito", "placa", "aislado", "enchufado", "modelo", "candidata", "perfil")


def _embudo() -> dict[str, dict]:
    filas = {}
    for linea in _bloque("embudo"):
        partes = [x.strip() for x in linea.split("|")]
        assert len(partes) == 4 + len(ETAPAS), linea
        nombre, donde, filas_admitidas, *etapas, decision = partes
        m = re.fullmatch(r"(\d+|\d+-\d+|\*|\?)/(si|no|\?|-)", filas_admitidas)
        assert m, linea
        filas_admitidas = m.group(1)
        assert all(e in ("si", "no", "?") for e in etapas), linea
        assert re.search(r"\d\d-\d\d$", decision), f"decision sin fecha: {linea}"
        filas[nombre] = {"donde": donde, "filas": filas_admitidas,
                         **dict(zip(ETAPAS, etapas))}
    return filas


def _id(stem: str) -> str:
    if not stem.startswith("sk") or stem == "sk_fwht":
        return stem
    return stem.split("_")[0]


def _excepciones() -> set[str]:
    return {x.split("|")[0].strip() for x in _bloque("excepciones")}


def _kernels_q4() -> dict[str, pathlib.Path]:
    del27b = set(" ".join(_bloque("kernels_27b")).split())
    return {_id(f.stem): f for f in sorted(CUDA.glob("*.cu"))
            if f.stem not in del27b and _id(f.stem) not in del27b}


def _llamados() -> set[str]:
    """Stems de .cu nombrados en algun .py de vllm/ (fuera de kernels/cuda)."""
    texto = "\n".join(f.read_text(errors="replace")
                      for f in (RAIZ / "vllm").rglob("*.py")
                      if "third_party" not in f.parts)
    return {f.stem for f in CUDA.glob("*.cu") if re.search(rf"\b{f.stem}\b", texto)}


DFLASH = (1, 8)  # lista de filas del objetivo con DFlash2 (DECISIONES, fila 28)
FORMA_Q4 = r"// FORMA-Q4: tp=(\S+) filas=(\S+) entrada=(\S+) estado=(\S+)"


def _formas() -> dict[str, re.Match]:
    """La forma de los kernels sin cabecera FORMA-Q4, del bloque ``formas`` de
    DECISIONES (fila 43: el codigo de la candidata no se toca, ni comentarios)."""
    out = {}
    for linea in _bloque("formas"):
        nombre, forma, origen = (x.strip() for x in linea.split("|"))
        m = re.fullmatch(FORMA_Q4.removeprefix("// FORMA-Q4: "), forma)
        assert m and origen, linea
        assert nombre not in out, linea
        out[nombre] = m
    return out


def _cubre(filas: str, desde: int, hasta: int) -> bool:
    if filas == "*":
        return True
    if filas == "?":
        return False
    a, _, b = filas.partition("-")
    return int(a) <= desde and int(b or a) >= hasta


def _faltas() -> set[str]:
    """Todo lo que las reglas del embudo marcan hoy, como en el bloque excepciones."""
    filas, kernels, llamados = _embudo(), _kernels_q4(), _llamados()
    registro = _formas()
    c = llaves_q4.CANDIDATA
    faltas = set()
    for n in set(registro) - set(kernels):
        faltas.add(f"forma_sin_archivo {n}")
    principal = {n for n, f in filas.items()
                 if f["donde"] == "principal" and not n.startswith("marlin_")}
    for n in set(kernels) - principal:
        faltas.add(f"sin_renglon {n}")
    for n in principal - set(kernels):
        faltas.add(f"sin_archivo {n}")
    for n in principal & set(kernels):
        f, cu = filas[n], kernels[n]
        if (f["enchufado"] == "si") != (cu.stem in llamados):
            faltas.add(f"enchufado_mal {n}")
        fuente = cu.read_text(errors="replace")
        if f["enchufado"] == "si" and "// PTX-FP" not in fuente:
            faltas.add(f"sin_ptx_fp {n}")
        cabecera = re.search(FORMA_Q4 + r"\s*$", fuente, re.M)
        if cabecera is not None and n in registro:
            faltas.add(f"forma_doble {n}")
        if f["candidata"] == "si":
            m = cabecera or registro.get(n)
            if (m is None or m.group(1) not in ("*", c["tp"])
                    or m.group(3) not in (c["activaciones"], "int8", "ids")
                    or m.group(4) not in ("-", c["kv"])
                    or not _cubre(m.group(2), 1, 1)):
                faltas.add(f"forma {n}")
            elif not _cubre(m.group(2), *DFLASH) or not _cubre(f["filas"], *DFLASH):
                faltas.add(f"no_aplica_dflash {n}")
            if m is not None and m.group(2) != f["filas"]:
                faltas.add(f"filas_distintas {n}")
    variables = {ll.variable for ll in llaves_q4.LLAVES}
    envs = set(re.findall(r'"(VLLM_Q4_[A-Z0-9_]+)":', (RAIZ / "vllm" / "envs.py")
                          .read_text()))
    for v in envs - variables:
        faltas.add(f"llave_sin_entrada {v}")
    import perfil_analisis_q4 as an

    for cat, _ in an.CATEGORIAS:
        for grupo in re.findall(r"SK-([\w/]+)", cat):
            for k in grupo.split("/"):
                f = filas.get(f"sk{k}")
                if f is None or f["enchufado"] != "si" or f["donde"] != "principal":
                    faltas.add(f"categoria {cat}: sk{k}")
    return faltas


def test_embudo_sin_faltas_fuera_de_las_excepciones():
    """Un .cu del Qwen4 sin renglon, un renglon sin .cu, `enchufado` que no coincide
    con las llamadas de vllm/, uno enchufado sin // PTX-FP, uno de la candidata sin
    FORMA-Q4 compatible, una VLLM_Q4_* sin llave o una categoria del analizador que
    nombra un SK no enchufado: falla, salvo que este en el bloque excepciones. Y una
    excepcion que ya no hace falta tambien falla (hay que borrarla)."""
    faltas, excepciones = _faltas(), _excepciones()
    assert faltas - excepciones == set(), "nuevas"
    assert excepciones - faltas == set(), "excepciones que ya no hacen falta"


def test_excepciones_con_fecha_y_quien_las_cierra():
    for linea in _bloque("excepciones"):
        _, fecha, cierra = (x.strip() for x in linea.split("|"))
        assert re.fullmatch(r"\d{4}-\d\d-\d\d", fecha) and cierra, linea


def test_todo_tiene_las_18_filas_y_ningun_funciona_sin_registro():
    """TODO.md (orden del duenio del 07-12): la fila 0, las 16 piezas y la 17
    (determinismo entre arranques), en orden,
    con un estado valido; FUNCIONA solo con el registro de la corrida citado."""
    texto = (RAIZ / "docs/idiotsavant/qwen4/TODO.md").read_text()
    filas = [[c.strip() for c in ln.strip().strip("|").split("|")]
             for ln in texto.splitlines() if re.match(r"\|\s*\d+\s*\|", ln)]
    assert [int(f[0]) for f in filas] == list(range(18))
    for f in filas:
        assert len(f) == 7, f
        assert f[3] in ("pendiente", "en la placa", "FUNCIONA", "FALLA"), f
        if f[3] == "FUNCIONA":
            assert re.search(r"datos/t/\S+\.log", f[4]), f"FUNCIONA sin registro: {f}"


def test_toda_prueba_por_el_panel():
    """Fila 40: "todo todo todo test va siempre por el panel"; "y todo proceso largo
    tambien siempre por el panel". COMO_PROBAR.md tiene la regla escrita y ningun
    comando con pytest suelto; la fila esta en el registro."""
    como = (DECISIONES.parent / "COMO_PROBAR.md").read_text()
    plano = " ".join(como.split())
    assert "todo todo todo test va siempre por el panel" in plano
    assert "y todo proceso largo tambien siempre por el panel" in plano
    sueltos = [c for c in re.findall(r"`([^`]*)`", como)
               if re.search(r"(-m pytest|^pytest (-|tests/)|\bpytest -)", c)]
    assert not sueltos, f"pytest suelto en COMO_PROBAR.md: {sueltos}"
    assert "lanzar_q4.py pruebas" in como
    fila = [x for x in DECISIONES.read_text().splitlines() if x.startswith("| 40 |")]
    assert fila and "todo todo todo test va siempre por el panel" in fila[0]


def test_sin_empujon_fijo_por_defecto():
    """Fila 75 (16-12): el empujon fijo de la lista ya no va en el servicio; la
    memoria arranca en beta 0 y ``vivo_engine`` (``tasas``, ``opencode --lista``) va
    por defecto con beta 0/0/0."""
    ve = (RAIZ / "tools" / "idiotsavant" / "qwen4" / "vivo_engine.py").read_text()
    assert re.search(r'"--beta-lista", default="0,0,0"', ve)
    mem = (RAIZ / "vllm" / "idiotsavant" / "vivo" / "memoria.py").read_text()
    assert re.search(r"self\.beta = np\.zeros\(", mem)
    assert re.search(r"self\.beta_pares = np\.zeros\(", mem)
    fila = [x for x in DECISIONES.read_text().splitlines() if x.startswith("| 75 |")]
    assert fila and "no se usaba mas eso" in fila[0]


def test_entrenador_solo_con_el_arranque_en_curso():
    """Fila 79 (16-12): el entrenador en vivo no lee capturas de arranques
    anteriores (ni la opcion ni carpetas hermanas) y la orden ``cero`` deja su
    marca con la credencial de administracion."""
    cv = (RAIZ / "tools" / "idiotsavant" / "qwen4" / "vivo" / "corrector_vivo.py"
          ).read_text()
    assert "--arranques-previos" not in cv
    assert not re.search(r"\.parent\.iterdir\(\)", cv)
    rutas = (RAIZ / "vllm" / "idiotsavant" / "vivo" / "rutas.py").read_text()
    assert re.search(r'"/corrector", _corrector,[^)]*dependencies=_ADMIN', rutas)
    assert '"cero.json"' in rutas
    fila = [x for x in DECISIONES.read_text().splitlines() if x.startswith("| 79 |")]
    assert fila and "al iniciar que arranque de cero" in fila[0]
    assert "mantenga la capa que tenia en cache" in fila[0]


def _cuerpo(texto: str, nombre: str) -> str:
    """El cuerpo de la funcion ``nombre`` (de primer nivel o metodo): desde su
    ``def`` hasta la proxima linea con su sangria o menos."""
    m = re.search(rf"^( *)def {nombre}\(", texto, re.M)
    assert m, nombre
    sangria = len(m.group(1))
    lineas = texto[m.start():].splitlines()
    fin = next((i for i, x in enumerate(lineas[1:], 1)
                if x.strip() and len(x) - len(x.lstrip()) <= sangria
                and not x.lstrip().startswith(")")), len(lineas))
    return "\n".join(lineas[:fin])


def test_senales_sin_puesto_entre_los_16():
    """Fila 80 (16-12): ninguna senal de la capa usa el puesto entre los 16. Mira
    los nombres de ``SENALES_VIVO`` y el codigo que arma las senales (los dos
    kernels, la referencia en torch y las candidatas fuera de linea N1..N5 de
    ``corrector_nuevas``): sin ordenar (argmax, argsort, sort, topk) y sin comparar
    un vector con su propio maximo. ``largo`` (version 3): contexto exacto en j = 0
    y 1, solo prev en j >= 2, sin camino (ni ``lg`` ni ``cam``) y un solo
    lanzamiento de ``senales_prev_kernel`` por (pedido, j, prev).
    """
    sys.path.insert(0, str(RAIZ))
    from vllm.idiotsavant.vivo import corrector_formato as F

    nombres = list(F.SENALES_VIVO)
    # version 4 (17-12, poda aprobada por el dueno): las 6 senales con peso;
    # ``largo`` sigue con el contexto de la version 3. Version 5 (18-12): y la
    # copia con tokens literales (``copia``, ``copia_hay``). Version 6 (18-12, orden
    # del dueno): sin la copia y con la cola del Qwen4, tambien con tokens
    # literales (``qw_*``; ``qw_top`` es el mas probable de todo el vocabulario del
    # Qwen4, no un puesto entre los 16)
    assert nombres == ["lq_sin", "par", "largo", "sig_qmax", "sig_ent", "sig_lse",
                       "qw_prev", "qw_prev_hay", "qw_top"]
    assert len(nombres) == F.D == 9 and F.ENTRADA == 19
    assert F.SENALES_VERSION == 6 and F.D_POR_VERSION[5] != F.D
    assert not hasattr(F, "CAMINO") and "solo p" in F.CONTEXTO_LARGO
    assert not [x for x in nombres if re.search(r"pri|puesto|rank|orden", x)]
    viv = RAIZ / "vllm" / "idiotsavant" / "vivo"
    ker = (viv / "corrector_kernels.py").read_text()
    ref = (viv / "corrector.py").read_text()
    cuerpos = {n: _cuerpo(ker, n) for n in ("senales_pos_kernel",
                                            "senales_prev_kernel")}
    cuerpos.update({n: _cuerpo(ref, n) for n in ("_fila_ref", "_senales_ref",
                                                 "aplicar")})
    nue = RAIZ / "tools" / "idiotsavant" / "qwen4" / "vivo" / "corrector_nuevas.py"
    cuerpos["senales_nuevas"] = _cuerpo(nue.read_text(), "senales_nuevas")
    for n, c in cuerpos.items():
        assert not re.search(r"arg(max|min|sort)|\bsort(ed)?\(|topk|\brank",
                             c), n
        # un vector contra su propio maximo: ninguno
        maximos = dict(re.findall(r"(\w+) = (?:tl\.)?max\((\w+)", c))
        maximos.update(re.findall(r"(\w+) = (\w+)\.max\(\)", c))
        for a, b in re.findall(r"(\w+) == (\w+)", c):
            assert b not in maximos, (n, a, b)
        assert not re.search(r"(\w+) == \1\.max\(|== tl\.max\(", c), n
    # sin camino: ni los buffers ni la funcion; j sale de la grilla, un lanzamiento
    # ``self.cam`` como nombre entero: ``self.cambios`` (los cambios de ranura, desde
    # ca91d4d281) calzaba por subcadena
    assert "_caminos" not in ref and not re.search(r"self\.(lg|cam)\b", ref)
    prev = cuerpos["senales_prev_kernel"]
    assert not re.search(r"\blg_ptr|\bcam_ptr|\bJ\b", prev)
    assert "j = tl.program_id(1)" in prev
    assert "for jj in range(P)" not in cuerpos["aplicar"]
    assert "senales_prev_kernel[(num_reqs, P, K)]" in cuerpos["aplicar"]
    fila = [x for x in DECISIONES.read_text().splitlines() if x.startswith("| 80 |")]
    assert fila and "el puesto entre los 16" in fila[0]
    assert "CONTEXTO_LARGO" in fila[0] and "versión 3" in fila[0]


# --- Codigo congelado (DECISIONES, fila 43) ---


def _git(*args: str) -> str:
    import subprocess

    return subprocess.run(["git", "-C", str(RAIZ), *args], check=True,
                          capture_output=True, text=True).stdout


def test_el_codigo_de_la_candidata_no_cambio():
    """Fila 43: nada bajo vllm/ cambia (ni comentarios) sin orden del dueno. Falla con
    el nombre de cada archivo de vllm/ que difiere del commit del bloque ``congelado``
    (cambiado, borrado o nuevo sin ignorar), y si ese commit no lo nombra una fila del
    registro (cambiar la huella pide su fila)."""
    bloque = dict(x.split(":", 1) for x in _bloque("congelado"))
    commit, fila = bloque["commit"].strip(), bloque["fila"].strip()
    registro = DECISIONES.read_text().splitlines()
    filas = [x for x in registro if x.startswith(f"| {fila} |")]
    assert filas and commit in filas[0], f"la fila {fila} no nombra {commit}"
    _git("cat-file", "-e", f"{commit}^{{commit}}")
    # una sola rama de desarrollo puede quedar afuera, con fecha y su fila (orden
    # del dueno); en cualquier otra rama (main incluida) la guarda aplica
    if "sin_aplicar_en" in bloque:
        rama_dev, fecha, fila_dev = (x.strip() for x in
                                     bloque["sin_aplicar_en"].split("|"))
        assert rama_dev not in ("main", "master", "HEAD"), rama_dev
        assert re.fullmatch(r"\d{4}-\d\d-\d\d", fecha), fecha
        n = fila_dev.removeprefix("fila ").strip()
        dev = [x for x in registro if x.startswith(f"| {n} |")]
        assert dev and rama_dev in dev[0], f"la fila {n} no nombra {rama_dev}"
        rama = _git("rev-parse", "--abbrev-ref", "HEAD").strip()
        if rama == rama_dev:
            pytest.skip(f"rama de desarrollo {rama_dev}: guarda sin aplicar desde "
                        f"{fecha} (fila {n}); vuelve a aplicar al fusionar")
    cambiados = _git("diff", "--name-only", commit, "--", "vllm/").split()
    nuevos = _git("ls-files", "--others", "--exclude-standard", "--", "vllm/").split()
    assert not cambiados + nuevos, (
        f"vllm/ cambio desde {commit} (fila {fila}: sin orden del dueno no se toca): "
        f"{', '.join(cambiados + nuevos)}")


# --- Arbol reducido del Qwen4 (fila 81) ---

ARBOL_BASE = "37a986e934"
ARBOL_27B = ("arbol_borrador", "arbol_runner", "arbol_conv", "arbol_logprobs",
             "arbol_bad_words", "arbol_min_tokens", "gdn_cinta", "sk18_attn", "dcoco")
# los kernels que hoy sirven la cadena del Qwen4: (su copia de arbol, el cambio de
# nombre que lleva el original a la copia)
ARBOL_COPIAS = {
    "sk71_gdn_verif": ("sk97_gdn_arbol", "sk71_gdn_verif", "sk97_gdn_arbol"),
    "sk59_ple_conv": ("sk98_ple_conv", "sk59_", "sk98_"),
    "sk90_ple_i4": ("sk99_ple_i4", "sk90_ple_i4", "sk99_ple_i4")}
# las unicas lineas de codigo que cambian en una copia (marcadas [arbol]): el salto y
# la ventana relativa, para que la opcion pase siempre sus buffers sin ramas por paso
ARBOL_LINEAS = {
    "sk59_ple_conv": [
        ("const int col = ventana ? ventana[r * VEN + j] : off + j;",
         "const int col = off + (ventana ? ventana[r * VEN + j] : j);  "
         "// [arbol] relativa"),
        ("h = h > VEN ? VEN + padre[q0 + h - VEN] : max(h - 1, 0);",
         "h = h > VEN ? h - padre[q0 + h - VEN] : max(h - 1, 0);  // [arbol] salto")],
    "sk90_ple_i4": [
        ("const int p1 = padre[t];", "const int p1 = c - padre[t];  // [arbol] salto"),
        ("const int p2 = p1 >= 0 ? padre[q0 + p1] : -1;",
         "const int p2 = p1 >= 0 ? p1 - padre[q0 + p1] : -1;")]}


def test_arbol_q4_apagado_y_sin_tocar_el_27b():
    """Fila 81 (16-12): el arbol del Qwen4 va con ``VLLM_Q4_ARBOL``, desactivada por
    defecto; desde ``ARBOL_BASE`` no cambian los archivos del 27B ni los kernels que
    cargan, ni los que sirven la cadena del Qwen4; los del 27B no nombran el codigo
    nuevo; cada copia de arbol es su original con otro nombre (mas su cabecera) y
    el engine solo la carga con la opcion."""
    py = RAIZ / "vllm" / "idiotsavant"
    arbol = (py / "arbol_q4.py").read_text()
    assert 'os.environ.get("VLLM_Q4_ARBOL", "0") == "1"' in arbol
    assert "lleno" not in arbol  # nada de banderas de Python por paso (grafos CUDA)
    kernels = set(ARBOL_COPIAS)
    for n in ARBOL_27B:
        texto = (py / f"{n}.py").read_text()
        copias = [c[0] for c in ARBOL_COPIAS.values()]
        for nuevo in ("arbol_q4", "arbol_runner_q4", "VLLM_Q4_ARBOL", *copias):
            assert nuevo not in texto, (n, nuevo)
        kernels |= set(re.findall(r"(\w+)\.cu\b", texto))
    cambiados = _git("diff", "--name-only", ARBOL_BASE).split()
    tocados = [c for c in cambiados
               if pathlib.Path(c).stem in ARBOL_27B and c.startswith("vllm/")
               or pathlib.Path(c).suffix == ".cu" and pathlib.Path(c).stem in kernels]
    assert not tocados, tocados
    cuda = py / "kernels" / "cuda"
    for viejo, (nuevo, de, a_) in ARBOL_COPIAS.items():
        original = (cuda / f"{viejo}.cu").read_text()
        for antes, despues in ARBOL_LINEAS.get(viejo, []):
            assert original.count(antes) == 1, (viejo, antes)
            original = original.replace(antes, despues)
        a = original.splitlines()
        b = (cuda / f"{nuevo}.cu").read_text().replace(a_, de).splitlines()
        # la copia es el original con otro nombre y lineas de comentario agregadas
        ops = difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
        for op, i1, i2, j1, j2 in ops:
            assert op in ("equal", "insert"), (nuevo, op, a[i1:i2], b[j1:j2])
            assert op == "equal" or all(x.startswith("//") for x in b[j1:j2]), nuevo
    gdn = (py / "gdn_sk70_q4.py").read_text()
    carga = gdn[gdn.index('d["arbol"] = arbol_q4.reservar('):]
    assert re.match(r'd\["arbol"\] = arbol_q4\.reservar\(pedidos, dev, filas\)\n'
                    r' +if d\["arbol"\] is not None:\n +k97 = Kernel\("sk97_gdn_arbol',
                    carga)
    assert gdn.count("sk97_gdn_arbol") == 2
    ple = (py / "ple_conv_q4.py").read_text()
    assert ple.count("sk98_ple_conv") == 2
    cuerpo = _cuerpo(ple, "_arbol")
    assert re.search(r"a = arbol_q4\.placa\(dev\) if spec else None\n +if a is None:\n"
                     r" +return _k\(\), ctypes\.c_uint64\(0\), ctypes\.c_uint64\(0\)",
                     cuerpo)
    i4 = _cuerpo((py / "ple_i4_q4.py").read_text(), "_arbol")
    assert re.search(r"a = arbol_q4\.placa\(dev\)\n +if a is None:\n +return \{\}", i4)
    # QSA (sirve la cadena del Qwen4): una sola bifurcacion bajo la opcion en cada
    # llamador; apagada, los mismos argumentos y la expansion de siempre
    q4 = RAIZ / "vllm" / "models" / "qwen4_exp"
    qsa = (q4 / "nvidia" / "ops" / "qsa.py").read_text()
    sel = _cuerpo(qsa, "qsa_select_paged_tokens")
    assert qsa.count("qsa_arbol_q4") == 3 and sel.count("qsa_arbol_q4") == 3
    assert re.search(r"        if propio is None:\n            "
                     r"expand_qsa_block_indices_cuda\(\n", sel)
    assert sel.index("if propio is None:") < sel.index("qsa_arbol_q4.expandir(")
    assert "propio: torch.Tensor | None = None," in sel
    indexer = (q4 / "nvidia" / "indexer_qsa.py").read_text()
    assert "self.arbol_q4 = arbol_q4.activo()  # [arbol del Qwen4]" in indexer
    assert "propio=_propio_arbol(q) if self.arbol_q4 else None," in indexer
    # apagada, sin costo nuevo por paso: el entorno se lee una vez al importar y
    # cada llamador por paso decide con esa constante, con los argumentos de hoy
    assert re.search(r'^ACTIVO = os\.environ\.get\("VLLM_Q4_ARBOL", "0"\) == "1"$',
                     arbol, re.M)
    assert re.search(r"def activo\(\) -> bool:\n    return ACTIVO\n", arbol)
    assert ("(_arbol(spec, R, inputs.device) if arbol_q4.ACTIVO\n"
            "                         else (_k(), ctypes.c_uint64(0), "
            "ctypes.c_uint64(0)))") in ple
    assert ("**(_arbol(T, input_ids.device) if arbol_q4.ACTIVO else {})"
            in (py / "ple_i4_q4.py").read_text())
    assert ('(_kernel_verif(d, spec) if d["arbol"] is not None\n'
            '                        else (d["k"], ctypes.c_uint64(0), '
            'ctypes.c_uint64(0)))') in gdn
    assert re.search(r"a = placa\(dev\)\n +return None if a is None else ",
                     _cuerpo(arbol, "propio_qsa"))
    assert re.search(r"if not activo\(\):\n +return None", _cuerpo(arbol, "placa"))
    cache = (q4 / "common" / "qsa_cache.py").read_text()
    # 6 desde 2578fe2951: import y atributo al armar (la linea del atributo lo
    # nombra dos veces) y la unica rama ``if self.arbol_q4`` con su import y llamada
    assert cache.count("arbol_q4") == 6
    assert cache.count("if self.arbol_q4") == 1
    assert "self.arbol_q4 = arbol_q4.activo()" in cache
    assert "        if self.arbol_q4:  # [arbol del Qwen4]" in cache
    # la expansion del arbol es la de siempre mas las lineas declaradas
    viejo = _cuerpo(qsa, "_expand_qsa_indices_kernel").replace(
        "_expand_qsa_indices_kernel", "_expandir_arbol_kernel").replace(
        "token = tl.where(is_expanded, expanded, tail_start + tail_offset)",
        "token = tl.where(is_expanded, expanded, cola)").splitlines()
    nuevo = _cuerpo((py / "qsa_arbol_q4.py").read_text(),
                    "_expandir_arbol_kernel").splitlines()
    agregadas = {"    propio_ptr,", "    propio = tl.load(propio_ptr + row)",
                 "    # [arbol] el token propio (la ultima de la cola) va a su ranura: "
                 "la de su fila",
                 "    cola = tl.where(tail_offset == tail_count - 1, propio, "
                 "tail_start + tail_offset)"}
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(
            None, viejo, nuevo, autojunk=False).get_opcodes():
        assert op == "equal" or (op == "insert" and set(nuevo[j1:j2]) <= agregadas), (
            op, viejo[i1:i2], nuevo[j1:j2])
    # el runner del arbol del Qwen4: instalado solo al cargar SK-97 (con la opcion) y
    # sin pasar por opciones.py ni arbol_runner.py (los del 27B)
    assert "arbol_runner_q4.instalar()" in carga.split("\n\n\n")[0]
    runner = (py / "arbol_runner_q4.py").read_text()
    assert re.search(r"def instalar\(\) -> None:\n    if not arbol_q4\.ACTIVO", runner)
    assert "arbol_runner_q4" not in (py / "opciones.py").read_text()
    fila = [x for x in DECISIONES.read_text().splitlines() if x.startswith("| 81 |")]
    assert fila and "desactivada por defecto" in fila[0]
    assert "no romper el codigo que hace funcionar al 27b" in fila[0]
    # fila 82: con hojas, toda capa GDN por SK-71/97 (la sin juntar tambien)
    _hojas_piden_la_suelta()
    # la regla del grupo de QSA se decide con la posicion real (la de la placa)
    assert "pos.view(R, T)[:, 0])" in _cuerpo(runner, "_rejection_sample")
    assert ("cierra = (base.long()[:, None] + padre + 2) % arbol_q4.RATIO == 0"
            in _cuerpo(runner, "aceptar"))
    # etapa B (17-12): la forma elegida en la placa y su recalibracion, desactivadas
    # por defecto; no van con la forma a mano; SK-101 elige con la base de la placa
    assert ('FORMA = os.environ.get("VLLM_Q4_ARBOL_FORMA", "0") == "1"' in runner)
    assert ('RECALIBRAR = os.environ.get("VLLM_Q4_ARBOL_FORMA_RECALIBRAR", "0") == "1"'
            in runner)
    assert "num_computed_tokens.gpu" in _cuerpo(runner, "_elegir_forma")
    llaves = {ll.sufijo: ll for ll in llaves_q4.LLAVES}
    for s in ("arbol_forma", "arbol_forma_recalibrar"):
        assert "arbol_hojas" in llaves[s].excluye, s
    assert re.search(r"if FORMA and HOJAS:\n +raise ValueError",
                     _cuerpo(runner, "instalar"))
    # la forma a mano y la capa en vivo no van juntas (17-12): error al arrancar y
    # llave excluyente; con la forma elegida va la capa (fila 84, guarda
    # ``test_capa_en_vivo_con_el_arbol_fila_84``); la recalibracion no la prende
    # --arbol-forma
    assert re.search(r"if HOJAS and _vivo\.ACTIVO:\n +raise ValueError",
                     _cuerpo(runner, "instalar"))
    assert "vivo" in llaves["arbol_hojas"].excluye
    assert "arbol_forma_recalibrar" not in llaves["arbol_forma"].pide
    # T1 (17-12): la aceptacion por coincidencia es un diagnostico desactivado por
    # defecto; la produccion sigue con el bloque; penalidades por rama en un kernel
    # nuevo (el de upstream no cambia); el sorteo con la posicion real (fila - retro)
    assert ('COINCIDENCIA = os.environ.get("VLLM_Q4_ARBOL_COINCIDENCIA", "0") == "1"'
            in runner)
    assert "aceptar_coincidencia" not in str(
        [ll.pide for ll in llaves_q4.LLAVES])
    assert "vivo" in llaves["aceptar_coincidencia"].excluye
    assert "pos_real = pos - a.retro" in _cuerpo(runner, "_rejection_sample")
    assert "penal_arbol_q4" in _cuerpo(runner, "_instalar_coincidencia")
    pen = (RAIZ / "vllm" / "v1" / "worker" / "gpu" / "sample" / "penalties.py"
           ).read_text()
    assert "arbol" not in pen
    # T2 (17-12): la hoja contra el residuo del bloque, desactivada por defecto; la
    # cadena sigue por el bloque de upstream (sin tocar); SK-101 con la regla medible
    assert 'RESIDUO = os.environ.get("VLLM_Q4_ARBOL_RESIDUO", "0") == "1"' in runner
    for s in ("aceptar_coincidencia", "vivo_captura"):
        assert s in llaves["arbol_residuo"].excluye, s
    assert "arbol_forma" in llaves["arbol_residuo"].pide
    assert "medible=RESIDUO" in _cuerpo(runner, "_elegir_forma")
    rsu = (RAIZ / "vllm" / "v1" / "worker" / "gpu" / "spec_decode"
           / "rejection_sampler_utils.py").read_text()
    assert "residuo_q4" not in rsu and "arbol" not in rsu


def _hojas_piden_la_suelta():
    llaves = {ll.sufijo: ll for ll in llaves_q4.LLAVES}
    for s in ("arbol_hojas", "arbol_sin_aceptar", "arbol_espejo", "arbol_forma",
              "arbol_forma_recalibrar", "arbol_residuo"):
        assert "gdn_suelta_sk71" in llaves[s].pide, s
    assert "gdn_suelta_sk71" not in llaves["arbol"].pide
    gdn = (RAIZ / "vllm" / "idiotsavant" / "gdn_sk70_q4.py").read_text()
    prep = _cuerpo(gdn, "preparar_sueltas")
    assert re.search(r"if hojas_pedidas\(\) and not suelta:\n +raise ValueError",
                     prep)


def test_gdn_suelta_por_sk71():
    """Fila 82 (17-12): ``VLLM_Q4_GDN_SUELTA_SK71`` desactivada por defecto; apagada y
    sin hojas no toca ninguna capa; ``_q4_suelta`` solo lo pone ``preparar_sueltas``
    y el forward arma [qkvz | ba] de las dos proyecciones solo bajo esa marca."""
    envs = (RAIZ / "vllm" / "envs.py").read_text()
    assert ('"VLLM_Q4_GDN_SUELTA_SK71": lambda: os.getenv("VLLM_Q4_GDN_SUELTA_SK71", '
            '"0")\n    == "1",') in envs
    py = RAIZ / "vllm" / "idiotsavant"
    gdn = (py / "gdn_sk70_q4.py").read_text()
    prep = _cuerpo(gdn, "preparar_sueltas")
    # apagada: sale antes de tocar capas
    assert prep.index("if not suelta:\n        return 0") < prep.index("_q4_juntas =")
    assert "por71 = preparar_sueltas(modelo, capas, sueltas, sk71)" in gdn
    usos = [p for p in (RAIZ / "vllm").rglob("*.py")
            if "_q4_suelta = " in p.read_text()]
    assert [p.name for p in usos] == ["gdn_sk70_q4.py"], usos
    juntas = (RAIZ / "vllm" / "models" / "qwen4_exp" / "nvidia" /
              "gdn_juntas.py").read_text()
    fwd = _cuerpo(juntas, "forward_cuda")
    assert re.search(r"        if self\._q4_suelta:\n.*\n"
                     r" +qkvz = _g156\.lineal\(self\.in_proj_qkvz, hidden_states, "
                     r"_q156\)\n +ba, _ = self\.in_proj_ba\(hidden_states\)\n"
                     r" +juntas = gdn_sk70_q4\.juntas_suelta\(qkvz, ba\)\n +else:\n.*\n"
                     r" +juntas = _g156\.lineal\(self\.in_proj_qkvz, hidden_states, "
                     r"_q156\)", fwd)
    assert "_q4_suelta: bool = False" in juntas
    _hojas_piden_la_suelta()
    fila = [x for x in DECISIONES.read_text().splitlines() if x.startswith("| 82 |")]
    assert fila and "desactivada por defecto" in fila[0]


def test_topk_sk103_en_la_candidata():
    """Fila 83 (17-12): ``--topk-sk`` en la candidata; ``VLLM_Q4_TOPK_SK`` desactivada
    por defecto en el codigo y el instalador sale sin ella; el top-k/top-p de upstream
    sin tocar; lo que no entra (top_k fuera de 1..64, menos de 8 filas, no fp32) va
    entero a upstream."""
    assert "topk_sk" in llaves_q4.CANDIDATA["llaves"]
    sk = (RAIZ / "vllm" / "idiotsavant" / "topk_sk103_q4.py").read_text()
    assert 'ACTIVO = os.environ.get("VLLM_Q4_TOPK_SK", "0") == "1"' in sk
    assert "if not ACTIVO or _instalado:\n        return" in _cuerpo(sk, "instalar")
    assert re.search(r"^KMAX = 64\b", sk, re.M) and re.search(r"^FILAS_MIN = 8\b", sk,
                                                             re.M)
    alcance = _cuerpo(sk, "en_alcance")
    for cond in ("logits.dtype == torch.float32", "logits.shape[0] >= FILAS_MIN",
                 "(k_np > 0).all()", "(k_np <= KMAX).all()"):
        assert cond in alcance, cond
    assert "sst.apply_top_k_top_p(logits, top_k, top_p)" in _cuerpo(sk, "instalar")
    assert not _git("diff", "--name-only", ARBOL_BASE, "--",
                    "vllm/v1/sample/ops/topk_topp_sampler.py",
                    "vllm/v1/sample/ops/topk_topp_triton.py",
                    "vllm/v1/worker/gpu/sample/states.py").split()
    fila = [x for x in DECISIONES.read_text().splitlines() if x.startswith("| 83 |")]
    assert fila and "desactivada por defecto" in fila[0]


def test_capa_en_vivo_con_el_arbol_fila_84():
    """Fila 84 (17-12): la capa en vivo con la forma elegida del arbol, desactivada
    por defecto (pide ``VLLM_Q4_VIVO`` y ``VLLM_Q4_ARBOL_FORMA``). La captura
    completa no va con el arbol (al arrancar y por la orden); la forma a mano y la
    coincidencia siguen excluidas. Sin el arbol, la captura liviana no tiene parte
    del arbol y el rechazo liviano no cambia; el rechazo liviano usa los kernels de
    siempre (el paso de cada fila cambia, no el kernel); upstream sin tocar."""
    viv = RAIZ / "vllm" / "idiotsavant" / "vivo"
    av = (viv / "arbol_vivo.py").read_text()
    assert re.search(r'^ACTIVO = \(opciones\.activo\(\) and os\.environ\.get\('
                     r'"VLLM_Q4_ARBOL", "0"\) == "1"\n +and os\.environ\.get\('
                     r'"VLLM_Q4_ARBOL_FORMA", "0"\) == "1"\)', av, re.M)
    runner = (RAIZ / "vllm" / "idiotsavant" / "arbol_runner_q4.py").read_text()
    inst = _cuerpo(runner, "instalar")
    assert re.search(r"if FORMA and _vivo\.ACTIVO:\n.*\n\n +if _opc\.nivel_captura\(\) "
                     r"!= 0:\n +raise ValueError", inst)
    assert re.search(r"if COINCIDENCIA and _vivo\.ACTIVO:\n +raise ValueError", inst)
    assert "if arbol_vivo.ACTIVO:" in _cuerpo(runner, "_anotar_vivo")
    ctl = (viv / "control.py").read_text()
    assert re.search(r"if arbol_vivo\.ACTIVO:\n +raise RuntimeError",
                     _cuerpo(ctl, "_captura"))
    cor = (viv / "corrector.py").read_text()
    assert "if arbol_vivo.ACTIVO and self.cuda else None)" in cor
    assert "paso_lp = paso\n        if arbol is not None:" in _cuerpo(cor,
                                                                    "rechazo_vocab")
    llaves = {ll.sufijo: ll for ll in llaves_q4.LLAVES}
    for s in ("arbol_forma", "arbol_forma_recalibrar", "arbol_residuo"):
        assert "vivo" not in llaves[s].excluye and "vivo_captura" in llaves[s].excluye
    for s in ("arbol_hojas", "aceptar_coincidencia"):
        assert "vivo" in llaves[s].excluye, s
    assert "vivo_corrector" not in llaves_q4.CANDIDATA["llaves"]
    # el entrenador no entrena fuera de camino: la opcion (desactivada por defecto)
    # se saco el 17-12 con ``s_hoja``/``x_hoja``/``g_hoja`` de la captura (a disco
    # va ``lp_hoja``; la fila de la hoja queda en la placa para el cambio de BONO)
    cv = (RAIZ / "tools" / "idiotsavant" / "qwen4" / "vivo" / "corrector_vivo.py"
          ).read_text()
    assert "fuera-de-camino" not in cv and "fuera_de_camino" not in cv
    sys.path.insert(0, str(RAIZ))
    from vllm.idiotsavant.vivo import corrector_formato as F

    assert "lp_hoja" in F.CAMPOS_ARBOL
    assert not {"s_hoja", "x_hoja", "g_hoja"} & set(F.CAMPOS_ARBOL)
    assert not _git("diff", "--name-only", ARBOL_BASE, "--",
                    "vllm/v1/worker/gpu/spec_decode/rejection_sampler.py",
                    "vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py"
                    ).split()
    # los kernels de la captura y del rechazo liviano, los de siempre; las senales
    # (``senales_pos_kernel``/``senales_prev_kernel``) cambiaron con la version 4
    # (17-12, la poda a 6 senales), que no toca el rechazo ni la captura
    ck = "vllm/idiotsavant/vivo/corrector_kernels.py"
    antes = _git("show", f"{ARBOL_BASE}:{ck}")
    ahora = (RAIZ / ck).read_text()
    for n in ("_mezcla", "_buscar", "ngramas_kernel", "captura_propuesta_kernel",
              "captura_emitido_kernel", "_fila_borrador", "rechazo_lp_kernel"):
        assert _cuerpo(ahora, n) == _cuerpo(antes, n), n
    # ``rechazo_lse_kernel`` cambio con la fila 95 (f49b8c5b01, 18-12): suma
    # ``arg_ptr`` y ``ARG: tl.constexpr = False`` (el mas probable para qwprev);
    # fuera de los bloques ``if ARG`` las lineas son las de antes
    lse = _cuerpo(ahora, "rechazo_lse_kernel")
    assert "ARG: tl.constexpr = False" in lse
    viejas = [x.strip() for x in _cuerpo(antes, "rechazo_lse_kernel").splitlines()]
    nuevas = [x.strip() for x in lse.splitlines()]
    faltan = [x for x in viejas if x and x not in nuevas
              and not x.startswith(("def rechazo_lse_kernel", "P: tl.constexpr",
                                    "BV: tl.constexpr", "exp en float32 del tramo"))]
    assert not faltan, f"rechazo_lse_kernel: lineas de antes que ya no estan {faltan}"
    fila = [x for x in DECISIONES.read_text().splitlines() if x.startswith("| 84 |")]
    assert fila and "salvo `rechazo_lse_kernel`, que desde f49b8c5b01" in fila[0]
    fila = [x for x in DECISIONES.read_text().splitlines() if x.startswith("| 84 |")]
    assert fila and "desactivada por defecto" in fila[0]


def test_hoja_unica_fila_85():
    """Fila 85 (17-12): la hoja determinista con un solo candidato
    (``VLLM_Q4_ARBOL_HOJA_UNICA``), desactivada por defecto. Apagada, el recorrido
    del borrador, SK-101 y SK-104 son los de siempre: el segundo candidato y la
    correccion de ``alt`` solo se lanzan con la opcion, SK-104 la lleva como
    constante de compilacion (apagada, el mismo PTX) y la captura marca la hoja solo
    con la opcion; ``sk101_arbol_forma.cu`` sin tocar."""
    py = RAIZ / "vllm" / "idiotsavant"
    hu = (py / "hoja_unica_q4.py").read_text()
    assert 'ACTIVA = os.environ.get("VLLM_Q4_ARBOL_HOJA_UNICA", "0") == "1"' in hu
    runner = (py / "arbol_runner_q4.py").read_text()
    assert 'HOJA_UNICA = os.environ.get("VLLM_Q4_ARBOL_HOJA_UNICA", "0") == "1"' \
        in runner
    assert re.search(r"if HOJA_UNICA:\n.*\n\n +hoja_unica_q4\.corregir\(",
                     _cuerpo(runner, "_elegir_forma"))
    bm = (py / "borrador_muestreo_q4.py").read_text()
    assert "if st.alt2 is not None:" in bm and "self.alt2: torch.Tensor | None = None" \
        in bm
    assert "if hoja_unica_q4.activa():" in bm
    sk = (py / "residuo_sk104_q4.py").read_text()
    assert "UNICA: tl.constexpr = False):" in sk
    assert "// PTX-FP _sk104_paso: aritmetica=613 conversion=41 comparacion=188" in sk
    av = (py / "vivo" / "arbol_vivo.py").read_text()
    assert 'HOJA_UNICA = (ACTIVO and os.environ.get("VLLM_Q4_ARBOL_HOJA_UNICA", "0")' \
        in av
    assert "UNICA: tl.constexpr = False):" in av
    llaves = {ll.sufijo: ll for ll in llaves_q4.LLAVES}
    assert "arbol_residuo" in llaves["arbol_hoja_unica"].pide
    assert "arbol_forma_recalibrar" in llaves["arbol_hoja_unica"].pide
    assert "if HOJA_UNICA and not RECALIBRAR:" in _cuerpo(runner, "instalar")
    prep = _cuerpo(runner, "_preparar_forma")
    assert "E.G[:, 0] = hoja_unica_q4.G_TRAMO0" in prep and "E.G0[:, 0]" not in prep
    assert "// PTX-FP _sk104_paso_unica:" in sk
    assert "arbol_hoja_unica" not in llaves_q4.CANDIDATA["llaves"]
    assert not _git("diff", "--name-only", "9dfe276992", "--",
                    "vllm/idiotsavant/kernels/cuda/sk101_arbol_forma.cu").split()
    fila = [x for x in DECISIONES.read_text().splitlines() if x.startswith("| 85 |")]
    assert fila and "desactivada por defecto" in fila[0]


def test_cola_conjunta_fila_86():
    """Fila 86 (17-12): con RESIDUO, ``_recalibrar`` pone la cola de ``E.F`` a la
    tasa conjunta de la posicion (``_cola_conjunta``); sin RESIDUO, igual que
    antes; ``E.F0`` y el kernel sin tocar."""
    runner = (RAIZ / "vllm" / "idiotsavant" / "arbol_runner_q4.py").read_text()
    recal = _cuerpo(runner, "_recalibrar")
    assert "if RESIDUO:\n        _cola_conjunta(pf, af, cola_antes)" in recal
    cola = _cuerpo(runner, "_cola_conjunta")
    assert "E.F0" not in cola and "E.G" not in cola
    assert "COLA = 4" in runner
    assert not _git("diff", "--name-only", "9dfe276992", "--",
                    "vllm/idiotsavant/kernels/cuda/sk101_arbol_forma.cu").split()
    fila = [x for x in DECISIONES.read_text().splitlines() if x.startswith("| 86 |")]
    assert fila and "Hallazgo aparte" in fila[0]


def test_sin_cola_constante_fila_88():
    """Fila 88 (17-12, medido y descartado): el camino por defecto no usa una cola
    constante: sin RECALIBRAR, SK-101 recibe ``E.F0``/``E.G0`` y ``E.F`` nace como
    copia de ``E.F0`` (solo la hoja unica toca ``E.G``); kernel sin tocar."""
    runner = (RAIZ / "vllm" / "idiotsavant" / "arbol_runner_q4.py").read_text()
    assert "F_COLA" not in runner
    prep = _cuerpo(runner, "_preparar_forma")
    assert "E.F, E.G = E.F0.clone(), E.G0.clone()" in prep
    assert not re.search(r"\bE\.F\[", prep)
    tab = _cuerpo(runner, "_tablas_del_lote")
    assert "if RECALIBRAR and E.todo_sorteo:" in tab and "RESIDUO" not in \
        tab.split('"""')[-1]
    assert "return E.F0, E.G0" in tab
    assert "F, G = _tablas_del_lote()" in _cuerpo(runner, "_elegir_forma")
    assert not _git("diff", "--name-only", "9dfe276992", "--",
                    "vllm/idiotsavant/kernels/cuda/sk101_arbol_forma.cu").split()
    fila = [x for x in DECISIONES.read_text().splitlines() if x.startswith("| 88 |")]
    assert fila and "Medido y descartado" in fila[0] and "294a1d9b22" in fila[0]


def test_arbol_presupuesto_fila_89():
    """Fila 89 (17-12): ``thinking_token_budget`` por camino en los pasos con arbol
    (``VLLM_Q4_ARBOL_PRESUPUESTO``), desactivada por defecto: apagada no se instala el
    gancho y ``_no_elegible`` sigue mandando esos pasos a la cadena; el
    ``thinking_budget.py`` de upstream no lo nombra; fuera de la candidata."""
    runner = (RAIZ / "vllm" / "idiotsavant" / "arbol_runner_q4.py").read_text()
    assert ('PRESUPUESTO = os.environ.get("VLLM_Q4_ARBOL_PRESUPUESTO", "0") == "1"'
            in runner)
    assert "if PRESUPUESTO:\n        _instalar_presupuesto()" in _cuerpo(
        runner, "instalar")
    assert "if not PRESUPUESTO and tb.enabled" in _cuerpo(runner, "_no_elegible")
    gancho = _cuerpo(runner, "_instalar_presupuesto")
    assert ("if PRESUPUESTO and E.en_arbol and logits.shape[0] == E.filas == R * T:"
            in gancho)
    tb = (RAIZ / "vllm" / "v1" / "worker" / "gpu" / "sample" / "thinking_budget.py"
          ).read_text()
    assert "arbol_runner_q4" not in tb
    llaves = {ll.sufijo: ll for ll in llaves_q4.LLAVES}
    assert "arbol_forma" in llaves["arbol_presupuesto"].pide
    assert "arbol_presupuesto" not in llaves_q4.CANDIDATA["llaves"]
    fila = [x for x in DECISIONES.read_text().splitlines() if x.startswith("| 89 |")]
    assert fila and "desactivada por defecto" in fila[0] and "793b73cc5d" in fila[0]


def test_poda_a_seis_senales_fila_90():
    """Fila 90 (17-12): la capa correctora con las 6 senales con peso (version 4,
    entrada 16; la 5, del 18-12, suma detras la copia: 8 senales, entrada 18),
    detras de ``VLLM_Q4_VIVO_CORRECTOR`` (desactivada por defecto). Los kernels
    de senales no leen lo sacado (veces, correcciones, sucesores, sig_n, sig_hay;
    4 filas de ``senales_pos_kernel`` a ``senales_prev_kernel``) y la
    captura del arbol no lleva la fila de la hoja salvo ``lp_hoja``."""
    sys.path.insert(0, str(RAIZ))
    from vllm.idiotsavant.vivo import corrector_formato as F

    # las 6 de la poda siguen primero; la version 5 (18-12) sumaba la copia detras;
    # la 6 (18-12) la saca y suma la cola del Qwen4 (fila 95)
    assert F.SENALES_VIVO[:6] == ("lq_sin", "par", "largo", "sig_qmax", "sig_ent",
                                  "sig_lse")
    assert F.D_POR_VERSION[4] == 6 and F.D_POR_VERSION[5] == 8
    assert F.SENALES_VERSION == 6 and F.D_POR_VERSION[6] == F.D == 9
    assert F.ENTRADA == 19
    assert set(F.NORMALIZACION) == set(F.SENALES_VIVO)
    assert not {"s_hoja", "x_hoja", "g_hoja"} & set(F.CAMPOS_ARBOL)
    viv = RAIZ / "vllm" / "idiotsavant" / "vivo"
    ker = (viv / "corrector_kernels.py").read_text()
    assert "FA = tl.constexpr(4)" in ker
    for n in ("senales_pos_kernel", "senales_prev_kernel"):
        c = _cuerpo(ker, n)
        assert not re.search(r"\b(veces_ptr|corr_ptr|pkey_ptr|psuc_ptr|s_n|s_hay|"
                             r"x_suc|enf)\b", c), n
    cor = (viv / "corrector.py").read_text()
    assert re.search(r"^FA = 4 ", cor, re.M)
    assert "mem.veces3" not in _cuerpo(cor, "aplicar")
    envs = (RAIZ / "vllm" / "envs.py").read_text()
    assert ('"VLLM_Q4_VIVO_CORRECTOR": lambda: os.getenv("VLLM_Q4_VIVO_CORRECTOR", '
            '"0")' in envs)
    fila = [x for x in DECISIONES.read_text().splitlines() if x.startswith("| 90 |")]
    assert fila and "desactivada por defecto" in fila[0] and "3.929 B" in fila[0]


def test_contadores_copia_fila_91():
    """Fila 91 (17-12): los contadores de la copia, desactivados por defecto, solo
    cuentan: los kernels escriben solo en sus propios bufferes (tabla, anillo,
    cuentas, ultimo token y la copia del paso que viene, ``cont``, ``lc``, que
    leia la capa en la version 5), nunca en los tokens, lo muestreado ni la
    propuesta, y el borrador no los nombra; el Vivo los instala solo con la
    opcion, en todos los rangos, con el bloque de lineas del registro solo en el
    principal; cada rango publica su control en ``/vivo/estado`` y
    ``subir``/``carga`` lo comparan. Desde el 18-12 (orden del dueno y la
    ablacion) la capa no lee la copia ni la pide."""
    envs = (RAIZ / "vllm" / "envs.py").read_text()
    assert ('"VLLM_Q4_VIVO_COPIA": lambda: os.getenv("VLLM_Q4_VIVO_COPIA", "0")\n'
            '    not in ("", "0"),' in envs)
    viv = RAIZ / "vllm" / "idiotsavant" / "vivo"
    ker = (viv / "copia_kernels.py").read_text()
    destinos = re.findall(r"tl\.(?:store|atomic_\w+)\(\s*(\w+)", ker)
    assert destinos and set(destinos) <= {"tabla_ptr", "ultimo_ptr", "base",
                                          "cuenta_ptr", "pasos_ptr", "glob_ptr", "b",
                                          "cont_ptr", "lc_ptr", "capa_ptr"}
    assert re.findall(r"\bbase = (\w+)", ker) == ["anillo_ptr"] * len(
        re.findall(r"\bbase = ", ker))
    assert "b = cel_ptr" in _cuerpo(ker, "_contar")
    for f in (RAIZ / "vllm" / "idiotsavant" / "borrador_muestreo_q4.py",
              RAIZ / "vllm" / "v1" / "worker" / "gpu" / "spec_decode" / "dflash2"
              / "speculator.py"):
        assert not re.search(r"\bcopia\b|VIVO_COPIA", f.read_text()), f
    ctl = (viv / "control.py").read_text()
    assert "if opciones.copia():" in ctl
    assert "copia.instalar(max_num_reqs, P, device, rango=self.rango)" in ctl
    # cada rango publica su control y vivo_engine los compara
    assert '"copia": self.copia.control() if self.copia is not None else None' in ctl
    ve = (RAIZ / "tools" / "idiotsavant" / "qwen4" / "vivo_engine.py").read_text()
    assert ve.count("filas_copia_rangos(http(") == 2
    # 18-12: la capa no recibe la copia
    assert "copia=self.copia" not in ctl
    fila = [x for x in DECISIONES.read_text().splitlines() if x.startswith("| 91 |")]
    assert fila and "desactivada por defecto" in fila[0] and "desfases 0" in fila[0]
    assert "salieron de la capa el 18-12" in fila[0]


def test_ciclos_doble_fila_92():
    """Fila 92 (17-12): ``--ciclos doble`` del entrenador es una opcion; por defecto
    ``cada`` (un ciclo cada ``--cada`` filas, ventana de ``--ventana`` filas)."""
    cv = (RAIZ / "tools" / "idiotsavant" / "qwen4" / "vivo" / "corrector_vivo.py"
          ).read_text()
    assert ('ap.add_argument("--ciclos", choices=("cada", "doble"), default="cada",'
            in cv)
    assert "CICLOS_PRIMERO = 50_000" in cv and "CICLOS_MEMORIA_MB = 2048.0" in cv
    assert "return pendientes >= self.a.cada" in _cuerpo(cv, "toca")
    fila = [x for x in DECISIONES.read_text().splitlines() if x.startswith("| 92 |")]
    assert fila and "por defecto `cada`" in fila[0] and "20735a4977" in fila[0]


def test_empujon_aplicado_fila_93():
    """Fila 93 (18-12): el empujon lo pone la herramienta (``subir --lista ...
    --beta-lista ... --beta-pares ...`` y el modo ``empujon``) y queda puesto; sin
    ``--lista`` no se manda nada y los valores por defecto del engine siguen en 0
    (fila 75); ``carga`` dice con que beta corrio. Desde el 17-12 a las 23:05 (orden
    del dueno) queda apagado en el engine de prueba: ``subir`` sin ``--lista`` lo
    muestra leido de ``/vivo/estado`` y corta si no esta en cero."""
    ve = (RAIZ / "tools" / "idiotsavant" / "qwen4" / "vivo_engine.py").read_text()
    assert 'ap.add_argument("--lista", type=int,' in ve
    assert 'ap.add_argument("--beta-lista", default="0,0,0",' in ve
    assert 'ap.add_argument("--beta-pares", type=float,' in ve
    sub = _cuerpo(ve, "subir")
    assert 'if getattr(a, "lista", None):' in sub and "poner_empujon(" in sub
    assert "revisar_empujon(a)" in sub
    assert '"empujon": modo_empujon' in ve
    assert "fila_empujon(http(\"/vivo/estado\", k))" in _cuerpo(ve, "carga")
    pon = _cuerpo(ve, "poner_empujon")
    # sin orden de vuelta a neutro (``/vivo/neutro`` o ``neutro(``)
    assert not re.search(r"/vivo/neutro|\bneutro\(", pon) and "/vivo/estado" in pon
    fila = [x for x in DECISIONES.read_text().splitlines() if x.startswith("| 93 |")]
    assert fila and "falto sumar el empujon de tokens" in fila[0]
    assert "fila 75" in fila[0] and "d12838998b" in fila[0]
    # 17-12 23:05, orden del dueno: disponible y APAGADO en el engine de prueba
    # mientras se trabaja la capa; subir sin --lista lo muestra leido del estado
    assert "saca el empujon del test" in fila[0] and "APAGADO" in fila[0]
    assert "fila_empujon_apagado(http(" in sub
    apag = _cuerpo(ve, "fila_empujon_apagado")
    assert "MAL no esta apagado" in apag and "empujon      ok  apagado" in apag


def test_senales_v5_copia_fila_94():
    """Fila 94 (18-12): senales version 5 con la copia (tokens literales), la copia
    en todos los rangos con su control comparado por ``subir`` y ``carga``. Desde
    la version 6 (18-12, orden del dueno; la ablacion dio que no aportaban) las
    entradas de la copia salieron de la capa: la capa no lee ``cont``/``lc`` ni
    pide ``VLLM_Q4_VIVO_COPIA``, y ``subir --corrector`` no pide ``--copia``."""
    sys.path.insert(0, str(RAIZ))
    from vllm.idiotsavant.vivo import corrector_formato as F

    # la 5 tenia 8 senales; la 6 (fila 95) saca la copia
    assert F.D_POR_VERSION[5] == 8 and F.SENALES_VERSION >= 6
    assert not {"copia", "copia_hay"} & set(F.SENALES_VIVO)
    viv = RAIZ / "vllm" / "idiotsavant" / "vivo"
    cor = (viv / "corrector.py").read_text()
    assert "VLLM_Q4_VIVO_COPIA" not in cor and "copia" not in _cuerpo(cor, "aplicar")
    ker = _cuerpo((viv / "corrector_kernels.py").read_text(), "senales_prev_kernel")
    assert "cont_ptr" not in ker and "lc_ptr" not in ker
    ctl = (viv / "control.py").read_text()
    assert "if opciones.copia():" in ctl and "copia=self.copia" not in ctl
    ve = (RAIZ / "tools" / "idiotsavant" / "qwen4" / "vivo_engine.py").read_text()
    assert ve.count("filas_copia_rangos(http(") == 2
    assert "--corrector pide --copia" not in ve
    fila = [x for x in DECISIONES.read_text().splitlines() if x.startswith("| 94 |")]
    assert fila and "copia rangos ok" in fila[0] and "c7cba6fe4b" in fila[0]
    assert "salieron de la capa el 18-12" in fila[0]
    f91 = [x for x in DECISIONES.read_text().splitlines() if x.startswith("| 91 |")]
    assert f91 and "desde la fila 94" in f91[0]


def test_senales_v6_qwprev_fila_95():
    """Fila 95 (18-12): senales version 6, las 6 de la fila 90 y la cola del Qwen4
    (``qw_prev``, ``qw_prev_hay``, ``qw_top``), que va con la capa (sin opcion
    nueva: sin la capa no se instala); el guardado y el rechazo en todos los
    rangos (``rechazo_liviano`` cierto con la capa), el mas probable en la misma
    pasada de ``rechazo_lse_kernel`` y la fila ``qwprev rangos`` en ``subir`` y
    ``carga``."""
    sys.path.insert(0, str(RAIZ))
    from vllm.idiotsavant.vivo import corrector_formato as F

    assert F.SENALES_VERSION == 6 and F.D_POR_VERSION[6] == F.D == 9
    assert F.SENALES_VIVO[6:] == ("qw_prev", "qw_prev_hay", "qw_top")
    viv = RAIZ / "vllm" / "idiotsavant" / "vivo"
    cor = (viv / "corrector.py").read_text()
    assert "self.qwp = QwPrev(" in cor and "self.qwp.entrar(r)" in cor
    ctl = (viv / "control.py").read_text()
    assert "self.corr.qwp.verificado(" in ctl and '"qwprev":' in ctl
    assert "VIVO_QWPREV" not in (RAIZ / "vllm" / "envs.py").read_text()
    ker = _cuerpo((viv / "corrector_kernels.py").read_text(), "rechazo_lse_kernel")
    assert "ARG: tl.constexpr = False" in ker and "arg_ptr" in ker
    ve = (RAIZ / "tools" / "idiotsavant" / "qwen4" / "vivo_engine.py").read_text()
    assert ve.count("filas_qwprev_rangos(") >= 3
    from vllm.idiotsavant.vivo import qwprev

    assert qwprev.linea_control({"rango": 1, "llamadas": 2, "filas": 3,
                                 "suma_tokens": 4, "suma_lp": 5, "suma_top": 6}) == (
        "rango 1 llamadas 2: filas guardadas 3, suma de tokens 4, suma de log p (en "
        "entero, cuantizada) 5, top 6")
    fila = [x for x in DECISIONES.read_text().splitlines() if x.startswith("| 95 |")]
    assert fila and "qwprev rangos ok|MAL" in fila[0] and "D 9, entrada 19" in fila[0]


def test_cabeza_i8_fila_96():
    """Fila 96 (18-12): la capa int8 de la cabeza del borrador, desactivada por
    defecto y solo con la opcion; entre SK-42bf y SK-56 solo en la cabeza del
    borrador (el gancho del Qwen4 en ``borrador_w8_q4.preparar``), int8 a int8 con
    la misma escala, sin punto flotante en el kernel; ranura 0 en cero; la orden
    ``cabeza`` con la vuelta a 0; la captura de ``xq``/``sx``; ``subir --cabeza``
    y la fila de rangos."""
    sys.path.insert(0, str(RAIZ))
    envs = (RAIZ / "vllm" / "envs.py").read_text()
    assert ('"VLLM_Q4_VIVO_CABEZA": lambda: os.getenv("VLLM_Q4_VIVO_CABEZA", "0")\n'
            '    not in ("", "0"),') in envs
    viv = RAIZ / "vllm" / "idiotsavant" / "vivo"
    w8 = _cuerpo((RAIZ / "vllm" / "idiotsavant" / "borrador_w8_q4.py").read_text(),
                 "preparar")
    assert "_vivo_op.cabeza()" in w8 and "cabeza_i8.instalar(speculator)" in w8
    assert w8.index("cabeza_i8.instalar") < w8.index("if not pedido()")
    ker = (viv / "cabeza_i8_kernels.py").read_text()
    cuerpo = ker[ker.index("@triton.jit"):]
    for prohibido in ("float", "tl.exp", "tl.log", "/ "):
        assert prohibido not in cuerpo, prohibido
    assert "tl.minimum(tl.maximum(x + e, -127), 127)" in cuerpo
    cab = (viv / "cabeza_i8.py").read_text()
    assert "lm_head_int8_q4.sk56(y8, sx, q, s)" in cab
    assert "a8_q4.q8_cuda(x, sg, gscale)" in cab
    # SK-42bf y SK-56 sin tocar: el op nuevo llama a los de siempre
    assert "q4_lm_head_i8" in (RAIZ / "vllm" / "idiotsavant" /
                               "lm_head_int8_q4.py").read_text()
    from vllm.idiotsavant.vivo import cabeza_i8_formato as CF

    import numpy as np

    x = np.resize(np.arange(-127, 128, dtype=np.int8), (2, CF.HS))
    assert np.array_equal(CF.emular(x, CF.cero()), x)
    assert CF.RANURAS == 3 and CF.R == 32
    ctl = (viv / "control.py").read_text()
    assert '"cabeza": self.cabeza.control()' in ctl and 'tipo == "cabeza"' in ctl
    rutas = (viv / "rutas.py").read_text()
    assert '"/cabeza", _cabeza' in rutas and "_cabeza_a_cero" in rutas
    cor = (viv / "corrector.py").read_text()
    assert "cab.cap_xq[:n * P]" in cor and "F.CAMPOS_CABEZA" in cor
    ve = (RAIZ / "tools" / "idiotsavant" / "qwen4" / "vivo_engine.py").read_text()
    assert ve.count("filas_cabeza_rangos(") >= 4
    assert 'env["Q4_VIVO_CABEZA"] = "1"' in ve
    assert (RAIZ / "tools" / "idiotsavant" / "qwen4" / "vivo" /
            "cabeza_i8_entrenar.py").exists()
    fila = [x for x in DECISIONES.read_text().splitlines() if x.startswith("| 96 |")]
    assert fila and "cabeza rangos ok|MAL" in fila[0]
    assert "la capa int8 se mide vs dflash2 original" in fila[0]
    assert "no me rompas la regla int8" in fila[0]


def test_tabla_r2_fila_97():
    """Fila 97 (18-12): R2 (tabla de pares de valores de token con el token
    anterior) registrada como metodo bueno, sin mas variantes; el estudio existe y
    deja sacar solo R2."""
    fila = [x for x in DECISIONES.read_text().splitlines() if x.startswith("| 97 |")]
    assert fila and "**R2**" in fila[0] and "B[x, t_k]" in fila[0]
    assert "no se prueba mas nada de esa tabla" in fila[0]
    assert "estudio_capa_por_valor_20261218.md" in fila[0]
    abl = (RAIZ / "tools" / "idiotsavant" / "qwen4" / "vivo" /
           "corrector_ablacion.py").read_text()
    assert '("R2", "R1 + B[x, t_k] (token anterior real)"' in abl
    assert '"--variantes"' in abl and '"--estudio", choices=("tokens",)' in abl


def test_cabeza_vivo_fila_98():
    """Fila 98 (18-12): la capa int8 de la cabeza entrenada en vivo; carga 3/5/10."""
    assert "CARGA_VIVO_MAX = 10 " in (RAIZ / "tools" / "idiotsavant" / "qwen4" /
                                      "vivo_engine.py").read_text()


def test_tabla_r2_fila_99():
    """Fila 99 (18-12): R2 en el engine, desactivada por defecto."""
    assert '"VLLM_Q4_VIVO_TABLA": lambda: os.getenv("VLLM_Q4_VIVO_TABLA", "0")' in (
        RAIZ / "vllm" / "envs.py").read_text()
