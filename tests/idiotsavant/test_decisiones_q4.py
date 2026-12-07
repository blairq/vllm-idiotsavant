"""Guardas de lo decidido para el Qwen4 (docs/idiotsavant/qwen4_looped/DECISIONES.md).

- La tabla ``llaves_q4.CANDIDATA`` y el bloque ``candidata`` del .md son lo mismo.
- ``--candidata`` prende esas llaves y ese checkpoint; sin ella nada cambia.
- La fila ``receta`` lee bien un registro de servidor de la candidata y marca MAL lo
  que no es lo decidido (PN139, otro checkpoint, llaves de mas o de menos).
- Ningun gancho nuevo por nombre de clase entra al codigo propio sin anotarse en el
  bloque ``ganchos`` del .md (el caso PN139: ``*LMHead`` agarraba el lm_head del Qwen4).
"""

import argparse
import pathlib
import re
import sys

import pytest

RAIZ = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "tools" / "idiotsavant" / "qwen4_looped"))
import llaves_q4  # noqa: E402
import receta_q4  # noqa: E402

DECISIONES = RAIZ / "docs" / "idiotsavant" / "qwen4_looped" / "DECISIONES.md"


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
    assert a.modelo == str(tmp_path / "q4-w4r368")
    pedidas = {ll.sufijo for ll in llaves_q4.prendidas(a)}
    # --hc-int8 pide --hc-sk y --a8 el router
    assert pedidas == set(llaves_q4.CANDIDATA["llaves"]) | {"hc_sk", "router_sk"}
    a_mano = _args(*(f"--{s.replace('_', '-')}" for s in llaves_q4.CANDIDATA["llaves"]),
                   "--modelo", a.modelo)
    assert llaves_q4.configuracion(a) == llaves_q4.configuracion(a_mano)
    with pytest.raises(SystemExit):
        llaves_q4.aplicar_candidata(_args("--candidata", "--modelo", "/otro"), tmp_path)


def _registro(lm="clase ParallelLMHeadQ4Bf16, metodo UnquantizedEmbeddingMethod, peso "
              "[124160, 2048] torch.bfloat16, PN139 no, entrada en el dtype del modelo",
              modelo="/d/q4-w4r368", hc="SK-55"):
    """Las lineas que mira la receta, como salen en servidor_*.log (07-12)."""
    filas = [f"(APIServer pid=1) INFO 12-07 [api_utils.py:286] non-default args: "
             f"{{'model_tag': '{modelo}', 'port': 8010}}"]
    for r in range(2):
        filas += [
            f"(Worker_TP{r} pid=2) INFO [ple_layer.py:389] [SK-51] PLE "
            "language_model.model.layers.1.ple por sk51: filas 0-80001792 de este "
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


def _receta(texto, entorno=None, huella=None, ple="fp8"):
    c = llaves_q4.CANDIDATA
    esperadas = llaves_q4.esperadas(_args(*(f"--{s.replace('_', '-')}"
                                            for s in c["llaves"])))
    entorno = {k: "1" for k in esperadas} if entorno is None else entorno
    return receta_q4.revisar_texto(texto, entorno, c, esperadas,
                                   huella or c["huella"], ple)


def test_receta_de_la_candidata_de_hoy():
    filas = _receta(_registro())
    assert [m for m, _ in filas] == ["ok ", "AVISO", "ok ", "ok ", "AVISO", "ok "]
    assert "w8fh, decidida w8a8h16" in filas[1][1]
    assert not any(re.search(r"\b(MAL|fallo|Error)\b", f) for _, f in filas)


def test_receta_con_hc_a8_e_int8_no_avisa():
    filas = _receta(_registro(hc="SK-80 (entrada int8, w8a8h16)"), ple="int8")
    assert [m for m, _ in filas] == ["ok "] * 6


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


def test_receta_corta_la_corrida_si_algo_es_mal(tmp_path):
    log = tmp_path / "servidor.log"
    log.write_text(_registro(modelo=str(tmp_path / "otro")))

    class Panel:
        filas: list = []

        def anotar(self, x):
            self.filas.append(x)

    p = Panel()
    with pytest.raises(SystemExit, match="lo servido no es lo decidido"):
        receta_q4.revisar(log, p, tmp_path, {}, llaves_q4.CANDIDATA, {"VLLM_Q4_A8"})
    assert len(p.filas) == 6 and all(f.startswith("receta ") for f in p.filas)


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
                     r"|[\"'][A-Za-z_]+[\"']\s+in\s+type\(")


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


def test_el_lm_head_del_qwen4_con_la_llave_escapa_de_pn77_y_pn139():
    """PN77 (y por el PN139) elige por nombre: ``*LMHead``. Con --lm-head-bf16 el
    Qwen4 usa una clase cuyo nombre no termina asi; sin la llave usa ParallelLMHead y
    el recorrido del cargador le pone PN139 (riesgo anotado en DECISIONES.md)."""
    from vllm.idiotsavant import lm_head_q4
    from vllm.idiotsavant.kernels_legacy.lm_head_fp8_method import _is_lm_head
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

    propia = object.__new__(lm_head_q4.ParallelLMHeadQ4Bf16)
    assert not _is_lm_head(propia)
    assert _is_lm_head(object.__new__(ParallelLMHead))
