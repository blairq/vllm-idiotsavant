# SPDX-License-Identifier: Apache-2.0
"""pensar_q4.py de punta a punta en CPU, con un servidor simulado.

Que garantiza
-------------
* El pensamiento y la respuesta se separan por el id de ``</think>``, no por el texto:
  un token comun que se lee "</think>" no corta; en ``off`` todo es respuesta.
* ``medir_tarea`` con el servidor simulado: acierto, fallo, tiempo agotado de las
  pruebas y cortada (llega al tope de tokens: no se corrige ni cuenta como fallo).
* La caja (pensar_caja.py): ok, fallo y tiempo; no escribe fuera, no tiene red.
* ``apareado`` en un caso armado: gana/pierde/empata, diferencia e intervalo.
* ``resumen``: media, mediana y p90 de pensamiento; acierto sin las cortadas.
* Correccion de llamadas (formato del Qwen4) y de las reglas anidadas de BFCL.
"""

import json
import math
import pathlib
import shutil
import sys

import pytest

sys.path.insert(
    0,
    str(pathlib.Path(__file__).resolve().parents[2] / "tools/idiotsavant/qwen4_looped"),
)
import pensar_caja  # noqa: E402
import pensar_q4 as pq  # noqa: E402
import pensar_tareas as T  # noqa: E402

THINK_O, THINK_C, FALSO_C = 900, 901, 902

caja = pytest.mark.skipif(
    shutil.which("bwrap") is None or shutil.which("systemd-run") is None,
    reason="sin bwrap o systemd-run",
)


class Tk:
    """Un id por palabra; 901 es el ``</think>`` especial y 902 un token comun cuyo
    texto tambien es "</think>"."""

    def __init__(self):
        self.vocab = {THINK_O: "<think>", THINK_C: "</think>", FALSO_C: "</think>"}

    def ids(self, texto):
        out = []
        for palabra in texto.split(" "):
            i = 1000 + len(self.vocab)
            self.vocab[i] = palabra
            out.append(i)
        return out

    def decode(self, ids):
        return " ".join(self.vocab[i] for i in ids)


class ServidorFalso:
    def __init__(self, gen, cortado=False):
        self.gen, self.cortado = gen, cortado

    def generar(self, nombre, ids, max_tokens, limite):
        gen = self.gen[:max_tokens]
        return {"ids": gen, "cortado": self.cortado, "tg": 50.0,
                "texto": "", "generados": len(gen)}


def tarea_python():
    return {"id": "funcion/suma", "grupo": "funcion",
            "verif": {"tipo": "python", "entrada": "suma", "encabezado": "",
                      "pruebas": "def check(f):\n    assert f(2, 3) == 5\n"}}


def tarea_llamada():
    return {"id": "agente/leer", "grupo": "agente",
            "verif": {"tipo": "llamadas", "modo": "primera", "esperadas": [
                {"nombre": "read_file", "args": {"path": {"contiene": ["a.py"]}}}]}}


def test_separar_por_ids_no_por_texto():
    tk = Tk()
    pens = tk.ids("Wait, the tag") + [FALSO_C] + tk.ids("is text")
    resp = tk.ids("respuesta")
    p, r, cerro = pq.separar(pens + [THINK_C] + resp, THINK_C, "low")
    assert (p, r, cerro) == (pens, resp, True)
    assert "</think>" in tk.decode(p)
    p, r, cerro = pq.separar(pens, THINK_C, "high")
    assert (p, r, cerro) == (pens, [], False)
    p, r, cerro = pq.separar(pens + [THINK_C] + resp, THINK_C, "off")
    assert p == [] and len(r) == len(pens) + 1 + len(resp) and cerro


def correr_tarea(tmp_path, tarea, texto_resp, nivel="low", cortado=False,
                 max_tokens=1000):
    tk = Tk()
    gen = tk.ids("hmm wait but alternatively") + [THINK_C]
    gen += tk.ids(texto_resp.replace(" ", " "))
    tk.vocab.update({i: tk.vocab[i].replace(" ", " ") for i in gen[5:]})
    s = ServidorFalso(gen, cortado)
    return pq.medir_tarea(s, tk, tarea, nivel, [1, 2, THINK_O], THINK_C, max_tokens,
                          60.0, None, tmp_path)


@caja
def test_medir_tarea_acierto_fallo_tiempo_cortada(tmp_path, monkeypatch):
    monkeypatch.setattr(pq, "SEG_PYTHON", 3.0)
    bien = "```python\ndef suma(a, b):\n    return a + b\n```"
    mal = "```python\ndef suma(a, b):\n    return a - b\n```"
    lento = "```python\ndef suma(a, b):\n    while True:\n        pass\n```"
    f = correr_tarea(tmp_path, tarea_python(), bien)
    assert f["resultado"] == "ok" and not f["cortada"]
    assert f["pens"] == 4 and f["resp"] == 1 and f["generados"] == 6
    assert f["vueltas"]["wait"] == 1 and f["vueltas"]["hmm"] == 1
    assert f["seg_prueba"] > 0
    assert correr_tarea(tmp_path, tarea_python(), mal)["resultado"] == "fallo"
    t = correr_tarea(tmp_path, tarea_python(), lento)
    assert t["resultado"] == "tiempo" and not t["cortada"]
    c = correr_tarea(tmp_path, tarea_python(), bien, max_tokens=3)
    assert c["resultado"] == "cortada" and c["cortada"]
    c = correr_tarea(tmp_path, tarea_python(), bien, cortado=True)
    assert c["resultado"] == "cortada"
    adjunto = tmp_path / "low" / "funcion_suma.txt"
    assert "=== respuesta" in adjunto.read_text()


def test_medir_tarea_llamadas_sin_caja(tmp_path):
    resp = "<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/a.py\n" \
           "</parameter>\n</function>\n</tool_call>"
    assert correr_tarea(tmp_path, tarea_llamada(), resp)["resultado"] == "ok"
    otro = resp.replace("read_file", "list_dir")
    assert correr_tarea(tmp_path, tarea_llamada(), otro)["resultado"] == "fallo"


@caja
def test_caja_aisla():
    ok, detalle = pensar_caja.sondear(None)
    assert ok, detalle


@caja
def test_caja_stdin():
    v = {"tipo": "stdin", "casos": [["1 2\n", "3\n"], ["5 5\n", "10\n"]]}
    tarea = {"id": "lcb/x", "grupo": "lcb", "verif": v}
    bien = "```python\na, b = map(int, input().split())\nprint(a + b)\n```"
    mal = "```python\na, b = map(int, input().split())\nprint(a * b)\n```"
    r = pq.corregir(tarea, bien, None)
    assert r[0] == "ok", r
    r = pq.corregir(tarea, mal, None)
    assert r[0] == "fallo" and "salida distinta" in r[1], r
    lento = "```python\nwhile True:\n    pass\n```"
    v["casos"] = v["casos"][:1]
    r = pq.corregir(tarea, lento, None)
    assert r[0] == "tiempo", r
    assert pq.corregir(tarea, "sin codigo", None)[0] == "sin_codigo"


def fila(i, resultado, cortada=False, pens=0):
    return {"id": f"t{i}", "grupo": "g", "resultado": resultado, "cortada": cortada,
            "seg": 2.0, "generados": pens + 10, "pens": pens, "resp": 10,
            "vueltas": {"wait": 1}}


def test_apareado_caso_armado():
    a = [fila(0, "ok"), fila(1, "ok"), fila(2, "fallo"), fila(3, "ok"),
         fila(4, "cortada", True)]
    b = [fila(0, "fallo"), fila(1, "ok"), fila(2, "fallo"), fila(3, "fallo"),
         fila(4, "ok")]
    c = pq.apareado(a, b)
    assert (c["n"], c["fuera"], c["gana"], c["pierde"], c["empata"]) == (4, 1, 2, 0,
                                                                          2)
    assert c["dif"] == pytest.approx(0.5)
    medio = 1.96 * math.sqrt((1 / 3) / 4)
    assert c["ic"] == pytest.approx((0.5 - medio, 0.5 + medio))
    assert "gana 2 pierde 0" in pq.fila_apareado("low", "off", c)


def test_resumen_cortadas_aparte():
    filas = [fila(i, "ok", pens=p) for i, p in enumerate([10, 20, 30, 40, 50, 60, 70,
                                                          80, 90])]
    filas.append(fila(9, "cortada", True, pens=1000))
    filas.append(fila(10, "fallo", pens=5))
    r = pq.resumen(filas)
    assert (r["ok"], r["evaluadas"], r["cortadas"]) == (9, 10, 1)
    assert r["acierto"] == pytest.approx(0.9)
    assert r["pens_mediana"] == 50 and r["pens_p90"] == 90
    assert r["pens_media"] == pytest.approx(sum([10 * k for k in range(1, 10)]
                                                + [1000, 5]) / 11)
    assert r["tok_s"] == pytest.approx(sum(f["generados"] for f in filas) / 22)


def test_llamadas_y_bfcl_anidado():
    texto = ("<tool_call>\n<function=f>\n<parameter=n>\n5\n</parameter>\n"
             "<parameter=d>\n{\"unit\": \"km\"}\n</parameter>\n</function>\n"
             "</tool_call>")
    dadas = T.llamadas(texto)
    assert dadas == [{"nombre": "f", "args": {"n": 5, "d": {"unit": "km"}}}]
    esperada = {"nombre": "f", "args": {
        "n": {"en": ["5", 6]}, "d": {"en": [{"unit": ["km", "kilometers"],
                                             "round": [""]}]},
        "extra": {"en": [], "opcional": True}}}
    assert T.cumple(dadas[0], esperada)
    esperada["args"]["d"]["en"][0]["unit"] = ["miles"]
    assert not T.cumple(dadas[0], esperada)
    v = {"modo": "todas", "esperadas": [
        {"nombre": "f", "args": {"n": {"igual": 5}}},
        {"nombre": "g", "args": {}}]}
    dos = texto + "\n<tool_call>\n<function=g>\n</function>\n</tool_call>"
    assert T.corregir_llamadas(dos, v)[0]
    assert not T.corregir_llamadas(texto, v)[0]
    assert T.corregir_llamadas("nada", {"modo": "ninguna", "esperadas": []})[0]


def test_plan_y_vueltas():
    v = {"pasos": ["read_file", "run_tests"], "prohibidas": ["bash"]}
    plan = json.dumps([{"tool": "read_file"}, {"tool": "edit_file"},
                       {"tool": "run_tests"}])
    assert T.corregir_plan("Plan:\n" + plan, v)[0]
    assert not T.corregir_plan(plan.replace("edit_file", "bash"), v)[0]
    n = pq.vueltas("Wait. But alternatively... Pero espera, sin embargo hmm wait")
    assert n["wait"] == 2 and n["but"] == 1 and n["alternatively"] == 1
    assert n["espera"] == 1 and n["sin embargo"] == 1 and n["hmm"] == 1


def test_agente_respuestas_buenas_pasan():
    for t in (T.de_agente("agente", T.AGENTE, T.SISTEMA)
              + T.de_agente("espanol", T.ESPANOL, T.SISTEMA_ES)):
        r, detalle, _ = pq.corregir(t, t["ejemplo"], None)
        assert r == "ok", (t["id"], detalle)
    assert len(T.AGENTE) == T.CUANTAS["agente"]
    assert len(T.ESPANOL) == T.CUANTAS["espanol"]


def test_ramas_de_la_plantilla_real():
    """La plantilla del Qwen4 servido: medium y max se rechazan; off, low, high y
    xhigh caen en su propia rama; sin repetidos entre los admitidos."""
    import candado_gpu

    ruta = candado_gpu.datos() / "q4-tok-oficial"
    if not ruta.exists():
        pytest.skip(f"sin {ruta}")
    from transformers import AutoTokenizer

    tk = AutoTokenizer.from_pretrained(ruta, trust_remote_code=True)
    r = pq.ramas(tk, ["off", "low", "medium", "high", "xhigh", "max"])
    assert r["off"][0] == "off con <think></think>"
    assert r["low"][0] == "low" and r["high"][0] == "high"
    assert r["xhigh"][0] == "xhigh"
    assert r["medium"][0] is None and "unsupported" in r["medium"][1]
    assert r["max"][0] is None


def test_iguales():
    prompts = {("a", "t1"): [1], ("b", "t1"): [1], ("c", "t1"): [2],
               ("a", "t2"): [3], ("b", "t2"): [3], ("c", "t2"): [3]}
    assert pq.iguales(prompts, ["a", "b", "c"], ["t1", "t2"]) == ["a=b"]


import pensar_cortadas as PC  # noqa: E402

SIN_REPETIR = " ".join(f"paso{i}" for i in range(3000))
PARRAFO = ("Let me reconsider the boundary case where the list is empty and the "
           "function must return zero; checking the loop invariant again carefully "
           "before writing the final code for the solution, just to be sure. ")
assert len(PARRAFO) >= 200


def test_loop_literal():
    """Un tramo de >= 200 caracteres repetido >= 3 veces en el ultimo tercio."""
    assert not PC.loop_literal(SIN_REPETIR)
    assert PC.loop_literal(SIN_REPETIR + PARRAFO * 3)
    assert not PC.loop_literal(SIN_REPETIR + PARRAFO * 2)
    assert not PC.loop_literal(PARRAFO * 3 + SIN_REPETIR)
    assert PC.loop_literal(SIN_REPETIR + "ab" * 400)
    assert PC.clase("", SIN_REPETIR + PARRAFO * 4) == PC.LOOP
    assert PC.clase(SIN_REPETIR, "") == PC.LARGO


def test_cortadas_de_una_corrida(tmp_path, capsys):
    """La herramienta lee resultados.jsonl y los adjuntos, clasifica solo las
    cortadas y deja una fila por nivel y por nivel y grupo."""
    filas = [("funcion/a", "funcion", "high", True, SIN_REPETIR + PARRAFO * 5),
             ("funcion/b", "funcion", "high", True, SIN_REPETIR),
             ("lcb/c", "lcb", "high", True, SIN_REPETIR + PARRAFO * 3),
             ("lcb/d", "lcb", "low", False, PARRAFO * 9)]
    with (tmp_path / "resultados.jsonl").open("w") as f:
        for i, g, n, cortada, pens in filas:
            f.write(json.dumps({"id": i, "grupo": g, "nivel": n, "cortada": cortada,
                                "pens": 1}) + "\n")
            (tmp_path / "adjuntos" / n).mkdir(parents=True, exist_ok=True)
            (tmp_path / "adjuntos" / n / PC.nombre_adjunto(i)).write_text(
                f"# {i}\n# x\n\n=== pensamiento\n{pens}\n\n=== respuesta\nfin\n")
    PC.main([str(tmp_path)])
    salida = capsys.readouterr().out
    assert "fila cortadas high   3: loop literal 2, largo sin repetir 1" in salida
    assert "fila   cortadas high/funcion  2: loop literal 1" in salida
    assert "fila   cortadas high/lcb      1: loop literal 1" in salida
    assert "low" not in salida.split("detalle")[0]
    lineas = (tmp_path / "cortadas.jsonl").read_text().splitlines()
    assert [json.loads(x)["corte"] for x in lineas] == [PC.LOOP, PC.LARGO, PC.LOOP]
    assert PC.leer_adjunto(tmp_path / "adjuntos" / "high" / "lcb_c.txt") == (
        SIN_REPETIR + PARRAFO * 3, "fin")


def test_cortada_lleva_su_clase(tmp_path):
    f = correr_tarea(tmp_path, tarea_llamada(), "x", max_tokens=3)
    assert f["cortada"] and f["corte"] == PC.LARGO
    f = correr_tarea(tmp_path, tarea_llamada(), "x")
    assert f["corte"] == ""


def test_muestreo(tmp_path):
    g = pq.muestreo("greedy", "high", 7)
    assert g == {"temperature": 0.0, "seed": 7}
    (tmp_path / "generation_config.json").write_text(json.dumps(
        {"do_sample": True, "temperature": 1.0, "top_k": 20, "top_p": 0.95}))
    gen = pq.config_generacion(tmp_path)
    assert pq.muestreo("modelo", "low", 7, gen) == {
        "temperature": 1.0, "top_k": 20, "top_p": 0.95, "seed": 7}
    assert pq.muestreo("ficha", "off", 1)["presence_penalty"] == 1.5
    assert pq.muestreo("ficha", "off", 1)["temperature"] == 0.7
    assert pq.muestreo("ficha", "xhigh", 1)["temperature"] == 1.0
    assert pq.muestreo("ficha", "low", 1)["presence_penalty"] == 0.0
    p = pq.muestreo("greedy", "high", 1, repeticion=1.1, presencia=0.5)
    assert p["repetition_penalty"] == 1.1 and p["presence_penalty"] == 0.5
    (tmp_path / "generation_config.json").write_text(json.dumps(
        {"temperature": 1.0, "top_k": 20, "top_p": 0.95}))
    with pytest.raises(SystemExit):
        pq.config_generacion(tmp_path)
    extra = {"temperature": 1.0, "seed": 3}
    cuerpo = {"temperature": 0, "prompt": [1]}
    assert pq.cuerpo_con("/v1/completions", cuerpo, extra) == {
        "temperature": 1.0, "prompt": [1], "seed": 3}
    assert pq.cuerpo_con("/v1/otra", cuerpo, extra) == cuerpo
    fila = pq.fila_muestreo("ficha", {"off": pq.muestreo("ficha", "off", 1)}, 0)
    assert "presence_penalty=1.5" in fila and "preserve_thinking=True" in fila


def test_tsv_con_columnas_viejas(tmp_path):
    """Un pensar.tsv de la version anterior se reescribe con las columnas nuevas."""
    ruta = tmp_path / "pensar.tsv"
    ruta.write_text("fecha\tnivel\tacierto\nayer\thigh\t0.9000\n")
    pq.escribir_tsv(ruta, {"fecha": "hoy", "muestreo": "ficha", "seed": 1}, "low",
                    {"acierto": 0.5})
    lineas = ruta.read_text().splitlines()
    cab = lineas[0].split("\t")
    assert cab == list(pq.COLUMNAS_TSV)
    vieja = dict(zip(cab, lineas[1].split("\t"), strict=True))
    nueva = dict(zip(cab, lineas[2].split("\t"), strict=True))
    assert (vieja["fecha"], vieja["nivel"], vieja["acierto"]) == ("ayer", "high",
                                                                  "0.9000")
    assert vieja["muestreo"] == ""
    assert (nueva["muestreo"], nueva["seed"], nueva["acierto"]) == ("ficha", "1",
                                                                    "0.5000")


import pensar_forma as PF  # noqa: E402

HERR = [{"type": "function", "function": {
    "name": "f", "parameters": {"type": "object", "required": ["n"], "properties": {
        "n": {"type": "integer"}, "s": {"type": "string"},
        "l": {"type": "array"}}}}}]


def llamada(nombre="f", **args):
    cuerpo = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in args.items())
    return f"<tool_call>\n<function={nombre}>\n{cuerpo}</function>\n</tool_call>"


def test_forma_buena_y_cada_mala():
    """Cada defecto de forma da su motivo; una llamada buena, ninguno."""
    bien = PF.forma("pienso", "Voy." + llamada(n=5, s="x y") + "<|im_end|>", HERR)
    assert bien["malas"] == [] and bien["llamadas"] == [
        {"nombre": "f", "args": {"n": 5, "s": "x y"}}]
    casos = {
        "dentro del pensamiento": ("<tool_call>", llamada(n=1)),
        "sin cerrar": ("", llamada(n=1)[: -len("</tool_call>")]),
        "no ofrecida": ("", llamada("g", n=1)),
        "falta el requerido n": ("", llamada(s="a")),
        "inventado": ("", llamada(n=1, z=2)),
        "no es integer": ("", llamada(n="cinco")),
        "no es array": ("", llamada(n=1, l="[1,")),
        "despues de la ultima": ("", llamada(n=1) + " y listo"),
        "entre llamadas": ("", llamada(n=1) + " eh " + llamada(n=2)),
        "bloque mal formado": ("", "<tool_call>\nf(n=1)\n</tool_call>"),
        "cuerpo mal formado": ("", "<tool_call>\n<function=f>\nn=1\n</function>\n"
                                   "</tool_call>"),
    }
    for motivo, (pens, resp) in casos.items():
        malas = PF.forma(pens, resp, HERR)["malas"]
        assert any(motivo in m for m in malas), (motivo, malas)
    sin = PF.forma("", llamada(n=1), None)["malas"]
    assert any("sin herramientas ofrecidas" in m for m in sin)
    rep = PF.forma("", llamada(n=1) + llamada(n=1) + llamada(n=2), HERR)
    assert rep["repetidas"] == 1 and rep["malas"] == []


def test_forma_con_el_parser_del_servidor():
    """El analizador qwen4 de vLLM main saca lo mismo que la forma estricta."""
    import candado_gpu

    ruta = candado_gpu.datos() / "q4-tok-oficial"
    if not ruta.exists():
        pytest.skip(f"sin {ruta}")
    from transformers import AutoTokenizer

    tk = AutoTokenizer.from_pretrained(ruta, trust_remote_code=True)
    tarea = {"id": "x", "grupo": "agente", "herramientas": HERR,
             "verif": {"tipo": "llamadas", "modo": "primera", "esperadas": [
                 {"nombre": "f", "args": {"n": {"igual": 5}}}]}}
    a = PF.analizar(tarea, "", llamada(n=5, s="hola") + "<|im_end|>", tk)
    assert a["rotas"] == [] and a["no_estricto"] == [] and a["eleccion"] == "ok", a
    assert a["via"] == "qwen4"
    # "True" no es JSON estricto, pero el parser del servidor lo entrega como bool:
    # tolerada, no rota. Un requerido que falta si es rota.
    herr = [{"type": "function", "function": {
        "name": "g", "parameters": {"type": "object", "required": ["b"],
                                    "properties": {"b": {"type": "boolean"}}}}}]
    t2 = {**tarea, "herramientas": herr}
    b = PF.analizar(t2, "", llamada("g", b="True"), tk)
    assert b["rotas"] == [] and any("no es boolean" in m for m in b["no_estricto"]), b
    c = PF.analizar(t2, "", llamada("g"), tk)
    assert any("falta el requerido b" in m for m in c["rotas"]), c


def test_eleccion_razonable_y_detalle_bfcl():
    agente = {t["id"]: t for t in T.de_agente("agente", T.AGENTE, T.SISTEMA)}
    editar = agente["agente/editar_constante"]
    lee = llamada("read_file", path="src/csvtool/config.py")
    assert PF.eleccion(editar, lee)[0] == PF.RAZONABLE
    assert PF.eleccion(editar, llamada("git_diff"))[0] == "fallo"
    diff = agente["agente/ver_cambios"]
    assert PF.eleccion(diff, llamada("bash", command="git status")
                       + llamada("git_diff"))[0] == PF.RAZONABLE
    assert PF.eleccion(diff, llamada("bash", command="rm -rf x"))[0] == "fallo"
    assert PF.eleccion(diff, llamada("git_diff"))[0] == "ok"
    bfcl = {"verif": {"tipo": "llamadas", "modo": "todas", "esperadas": [
        {"nombre": "h.t", "args": {"event": {"en": ["WW2"]}}},
        {"nombre": "h.f", "args": {"event": {"en": ["WW2"]},
                                   "number": {"en": [1], "opcional": True}}}]}}
    r, detalle = PF.eleccion(bfcl, llamada("h.t", event="WW2")
                             + llamada("h.f", event="WW2", number=5))
    assert r == "fallo"
    assert detalle == "h.f: argumento number = 5, esperado uno de [1] o ausente"
    r, detalle = PF.eleccion(bfcl, llamada("h.t", event="WW2"))
    assert detalle == "no llama a h.f"


def test_forma_filas_y_herramienta(tmp_path, capsys):
    """La herramienta recalcula forma, eleccion y loops desde los adjuntos."""
    tareas = T.de_agente("agente", T.AGENTE, T.SISTEMA)[:2]
    (tmp_path / "tareas.jsonl").write_text(
        "".join(json.dumps(t) + "\n" for t in tareas))
    corrida = tmp_path / "corrida"
    respuestas = {tareas[0]["id"]: llamada("list_dir", path="src") + "<|im_end|>",
                  tareas[1]["id"]: llamada("search_code", pattern="normalize_header")
                  + llamada("search_code", pattern="normalize_header")
                  + " basura"}
    (corrida / "adjuntos" / "high").mkdir(parents=True)
    with (corrida / "resultados.jsonl").open("w") as f:
        for t in tareas:
            f.write(json.dumps({"id": t["id"], "grupo": "agente", "nivel": "high",
                                "cortada": False}) + "\n")
            (corrida / "adjuntos" / "high" / PC.nombre_adjunto(t["id"])).write_text(
                f"# x\n\n=== pensamiento\nhmm\n\n=== respuesta\n"
                f"{respuestas[t['id']]}\n")
    PF.main([str(corrida), "--tareas", str(tmp_path / "tareas.jsonl"),
             "--sin-servidor"])
    salida = capsys.readouterr().out
    assert "fila rota para el cliente high   ok  3 llamadas, 0 respuestas rotas" \
        in salida
    assert "fila no es JSON estricto high   AVISO 1 motivos en 1 respuestas" in salida
    assert "texto despues de la ultima llamada" in salida
    assert (f"eleccion high/agente   ok 1, {PF.RAZONABLE} 1, fallo 0 de 2 de "
            "llamadas (2 del grupo: 0 de plan aparte, 0 cortadas aparte)") in salida
    assert f"llamadas identicas repetidas 1: {tareas[1]['id']} (1)" in salida
    assert (corrida / "forma.jsonl").exists()


import pensar_chat as PCH  # noqa: E402


def tool_call(nombre, args, id_="c1", crudo=None):
    return {"id": id_, "type": "function", "function": {
        "name": nombre, "arguments": crudo if crudo is not None else json.dumps(args)}}


def test_chat_juzga_lo_que_recibe_el_cliente():
    """Respuestas de chat armadas: lo bien entregado no tiene rotas; cada defecto
    del lado del cliente da su motivo."""
    bien = {"content": None, "reasoning_content": "pienso",
            "tool_calls": [tool_call("f", {"n": 5})]}
    j = PCH.juzgar(bien, "tool_calls", HERR)
    assert j["rotas"] == [] and j["dadas"] == [{"nombre": "f", "args": {"n": 5}}]
    casos = {
        "arguments no es JSON": ({"tool_calls": [tool_call("f", None, crudo="{n:")]},
                                 "tool_calls"),
        "no es integer": ({"tool_calls": [tool_call("f", {"n": "5"})]}, "tool_calls"),
        "falta el requerido n": ({"tool_calls": [tool_call("f", {})]}, "tool_calls"),
        "no ofrecida": ({"tool_calls": [tool_call("g", {"n": 1})]}, "tool_calls"),
        "content con <tool_call>": ({"content": "<tool_call>\n<function=f>",
                                     "tool_calls": []}, "stop"),
        "content con </think>": ({"content": "x</think>y"}, "stop"),
        "en reasoning_content": ({"reasoning_content": "<tool_call>f"}, "stop"),
        "finish_reason stop, con tool_calls": (
            {"tool_calls": [tool_call("f", {"n": 1})]}, "stop"),
        "sin id": ({"tool_calls": [tool_call("f", {"n": 1}, id_=None)]},
                   "tool_calls"),
    }
    for motivo, (msg, fin) in casos.items():
        rotas = PCH.juzgar(msg, fin, HERR)["rotas"]
        assert any(motivo in m for m in rotas), (motivo, rotas)


def eventos_de(msg_args: str):
    """Deltas de stream de una llamada con los argumentos partidos."""
    trozos = [msg_args[: len(msg_args) // 2], msg_args[len(msg_args) // 2:]]
    ev = [{"choices": [{"delta": {"reasoning_content": "pien"}}]},
          {"choices": [{"delta": {"reasoning_content": "so"}}]},
          {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c1",
                                                  "function": {"name": "f",
                                                               "arguments": ""}}]}}]}]
    ev += [{"choices": [{"delta": {"tool_calls": [
        {"index": 0, "function": {"arguments": t}}]}}]} for t in trozos]
    ev.append({"choices": [{"delta": {}, "finish_reason": "tool_calls"}]})
    ev.append({"choices": [], "usage": {"completion_tokens": 9}})
    return ev


def test_chat_stream_reensambla():
    msg, fin, uso = PCH.juntar(eventos_de(json.dumps({"n": 5, "s": "a b"})))
    assert fin == "tool_calls" and uso == {"completion_tokens": 9}
    assert msg["reasoning_content"] == "pienso" and msg["content"] is None
    j = PCH.juzgar(msg, fin, HERR)
    assert j["rotas"] == [] and j["dadas"] == [
        {"nombre": "f", "args": {"n": 5, "s": "a b"}}]


class Respuesta:
    def __init__(self, lineas):
        self.lineas = lineas

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def __iter__(self):
        return iter(self.lineas)


class ServidorChat:
    """Devuelve la misma llamada sin stream y con stream."""

    def __init__(self):
        self.pedidos = []

    def _post(self, ruta, cuerpo, timeout, stream=False):
        assert ruta == "/v1/chat/completions"
        self.pedidos.append(cuerpo)
        if not stream:
            return {"choices": [{"message": {
                "role": "assistant", "content": None, "reasoning_content": "x",
                "tool_calls": [tool_call("read_file", {"path": "src/a.py"})]},
                "finish_reason": "tool_calls"}], "usage": {"completion_tokens": 7}}
        ev = eventos_de(json.dumps({"path": "src/a.py"}))
        ev[2]["choices"][0]["delta"]["tool_calls"][0]["function"]["name"] = "read_file"
        return Respuesta([f"data: {json.dumps(e)}\n".encode() for e in ev]
                         + [b"data: [DONE]\n"])


def test_chat_tarea_sin_y_con_stream(tmp_path):
    t = {**tarea_llamada(), "herramientas": T.HERRAMIENTAS,
         "mensajes": [{"role": "user", "content": "lee a.py"}]}
    s = ServidorChat()
    a = PCH.tarea_chat(s, t, "low", {"temperature": 0.0, "seed": 1}, 100, 30, False,
                       tmp_path)
    b = PCH.tarea_chat(s, t, "low", {"temperature": 0.0, "seed": 1}, 100, 30, True,
                       tmp_path)
    assert a["rotas"] == [] and b["rotas"] == [], (a, b)
    assert a["eleccion"] == b["eleccion"] == "ok"
    assert PCH.iguales([a], [b]) == []
    p = s.pedidos[0]
    assert p["chat_template_kwargs"] == {"reasoning_effort": "low",
                                         "preserve_thinking": True}
    assert p["tools"] == T.HERRAMIENTAS and p["seed"] == 1 and not p["stream"]
    assert s.pedidos[1]["stream"] is True
    assert (tmp_path / "stream" / "low" / "agente_leer.json").exists()
    filas = PCH.filas("low", "stream", [b])
    assert filas[0].startswith("herramientas por chat stream low    ok  1 llamadas")


def test_chat_argumentos_del_servidor(tmp_path):
    (tmp_path / PCH.PLANTILLA).parent.mkdir(parents=True)
    (tmp_path / PCH.PLANTILLA).write_text("{{ x }}")
    extra = PCH.argumentos_servidor("qwen4", tmp_path)
    assert extra[:4] == ("--enable-auto-tool-choice", "--tool-call-parser",
                         "qwen4", "--reasoning-parser")
    assert extra[-1] == str(tmp_path / PCH.PLANTILLA)
    with pytest.raises(SystemExit):
        PCH.argumentos_servidor("qwen4", tmp_path / "no")


def test_muestreo_opencode():
    p = pq.muestreo("opencode", "high", 7)
    assert p == {**pq.OPENCODE, "seed": 7}
    assert (p["temperature"], p["top_p"], p["top_k"], p["min_p"],
            p["repetition_penalty"]) == (0.35, 0.95, 20, 0.08, 1.05)
