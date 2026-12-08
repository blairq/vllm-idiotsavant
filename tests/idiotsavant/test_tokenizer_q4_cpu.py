"""tokenizer_q4.py en CPU: cuentas, lectura y elección de pedidos grabados y, con el
tokenizer real, que el camino del servidor (``ChatCompletionRequest`` y
``Qwen4Renderer._apply_chat_template``) entregue al codificador lo que se cree, que el
camino por segmentos dé sus mismos ids y que la herramienta entera corra contra pedidos
armados. Corre por el panel:
``lanzar_q4.py pruebas test_tokenizer_q4_cpu.py --cpu --fondo``.
"""

import json
import pathlib
import sys

import pytest

AQUI = pathlib.Path(__file__).resolve().parents[2] / "tools/idiotsavant/qwen4_looped"
sys.path.insert(0, str(AQUI))

import candado_gpu  # noqa: E402
import tokenizer_q4 as tq  # noqa: E402

TOK = candado_gpu.datos() / "q4-tok-oficial"
HERRAMIENTAS = [{"type": "function", "function": {
    "name": "read", "description": "Read a file",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}},
                   "required": ["path"]}}}]


def test_cuentas():
    assert tq.mediana([3, 1, 2]) == 2 and tq.mediana([4, 1, 2, 3]) == 2.5
    xs = list(range(1, 21))
    assert tq.percentil(xs, 90) == 18 and tq.percentil(xs, 100) == 20
    assert tq.percentil([7], 90) == 7
    assert tq.prefijo_comun([1, 2, 3], [1, 2, 4, 5]) == 2
    assert tq.prefijo_comun([], [1]) == 0


def test_fila_ok_mal_y_aviso_p69():
    base = {"tokens": 100, "igual": True, "servidor": [1.0, 2.0, 3.0],
            "render": [0.1] * 3, "tokenizar": [0.5] * 3, "bpe": [0.4] * 3}
    assert tq.fila_caso("a", dict(base), 8900.0)[1].startswith("fila tok a ok ")
    mal = dict(base, cuenta_ok=False)
    assert tq.fila_caso("a", mal, 8900.0) == (False, tq.fila_caso(
        "a", dict(mal), 8900.0)[1]) and " MAL " in tq.fila_caso("a", mal, 8900.0)[1]
    aviso = dict(base, cuenta_ok=False, aviso="P69")
    bien, fila = tq.fila_caso("a", aviso, 8900.0)
    assert bien and fila.startswith("fila tok a AVISO ")
    bien, fila = tq.fila_caso("a", dict(aviso, igual=False), 8900.0)
    assert not bien and " MAL " in fila


def _pedido(mensajes, tokens, ruta=tq.RUTA_CHAT, estado=200):
    return {"ruta": ruta, "estado": estado,
            "pedido": {"model": "q4", "messages": mensajes, "tools": HERRAMIENTAS,
                       "chat_template_kwargs": {"enable_thinking": True,
                                                "reasoning_effort": "high"}},
            "respuesta": {"usage": {"prompt_tokens": tokens}}}


def _grabar(raiz: pathlib.Path, sesion: str, registros) -> None:
    d = raiz / "corrida" / "sesiones" / sesion
    d.mkdir(parents=True)
    (d / "pedidos.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in registros) + "no es json\n")


def test_leer_y_elegir(tmp_path):
    _grabar(tmp_path, "a", [_pedido([], 10), _pedido([], 30, estado=500)])
    _grabar(tmp_path, "b", [_pedido([], 5), _pedido([], 50, ruta="/v1/models"),
                            _pedido([], 20)])
    pedidos = tq.leer_pedidos(tmp_path)
    assert sorted(p["tokens"] for p in pedidos) == [5, 10, 20]
    assert [p["tokens"] for p in tq.elegir(pedidos)] == [5, 10, 20]
    with pytest.raises(SystemExit, match="hacen falta 3"):
        tq.elegir(pedidos[:2])


def test_ids_grabados_del_sse():
    sse = ("data: " + json.dumps({"choices": [{"delta": {}}],
                                  "prompt_token_ids": [5, 6, 7]}) + "\n\n"
           "data: " + json.dumps({"choices": [{"delta": {"content": "x"}}]})
           + "\n\ndata: [DONE]\n")
    assert tq.ids_grabados({"sse": sse}) == [5, 6, 7]
    anidado = "data: " + json.dumps({"choices": [{"prompt_token_ids": [1]}]})
    assert tq.ids_grabados({"sse": anidado}) == [1]
    assert tq.ids_grabados({"sse": "data: [DONE]\n"}) is None
    assert tq.ids_grabados({}) is None


@pytest.fixture(scope="module")
def tk():
    if not (TOK / "tiktoken.model").is_file():
        pytest.skip(f"sin tokenizer en {TOK}")
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(TOK, trust_remote_code=True)


def _conversacion(n: int) -> list:
    m = [{"role": "system", "content": "You are an agent."},
         {"role": "user", "content": "Lee el archivo."}]
    for i in range(n):
        m += [{"role": "assistant", "content": "", "reasoning": f"pienso {i}",
               "tool_calls": [{"id": f"c{i}", "type": "function", "function": {
                   "name": "read", "arguments": json.dumps({"path": f"a{i}.py"})}}]},
              {"role": "tool", "tool_call_id": f"c{i}", "content": f"x = {i}\n" * 20}]
    return m


def test_argumentos_como_el_servidor(tk):
    pedido = {"model": "q4", "reasoning_effort": "none",
              "messages": [{"role": "user", "content": "hola"}]}
    ids, mensajes, tools, kw = tq.camino_servidor(tk, pedido)
    assert kw == {"add_generation_prompt": True, "enable_thinking": False,
                  "reasoning_effort": "off"}
    assert tools is None and mensajes == [{"role": "user", "content": "hola"}]
    assert ids and ids[-1] != ids[0]
    con = tq.camino_servidor(tk, _pedido(_conversacion(1), 0)["pedido"])
    assert con[2][0]["function"]["name"] == "read"   # tools por model_dump


def test_segmentos_igual_que_el_servidor(tk):
    cod = sys.modules[type(tk).__module__].Qwen4ChatEncoder
    caso = tq.Caso("chico", _pedido(_conversacion(2), 0)["pedido"])
    r = tq.medir(tk, cod, caso, 3)
    assert r["igual"] and r["tokens"] > 50
    assert len(r["render"]) == len(r["servidor"]) == 3
    bien, fila = tq.fila_caso("chico", r, 8900.0)
    assert bien and fila.startswith("fila tok chico ok ")
    otro = r["ids"][:10] + [r["ids"][10] + 1] + r["ids"][11:]
    i, nuestro, suyo = tq.donde_difieren(tk, r["ids"], otro)
    assert i == 10 and nuestro != suyo


def test_herramienta_entera(tk, tmp_path, capsys):
    regs = []
    for n in (1, 2, 3, 4):
        reg = _pedido(_conversacion(n), 0)
        reg["respuesta"]["usage"]["prompt_tokens"] = len(
            tq.camino_servidor(tk, reg["pedido"])[0])
        regs.append(reg)
    _grabar(tmp_path / "oc", "s", regs)
    salida = tmp_path / "r.json"
    tq.main(["--rep", "3", "--hilos", "2", "--opencode", str(tmp_path / "oc"),
             "--salida", str(salida)])
    out = capsys.readouterr().out
    assert "fila tokenizer ok " in out and " MAL" not in out
    assert out.count("(= usage del servidor)") == 3
    assert "con el pedido anterior de la sesion" in out
    r = json.loads(salida.read_text())
    assert set(r["casos"]) >= {"sintetico 1,5k", "sintetico 10k", "sintetico 31k"}
    assert r["hilos"]["n"] == 2 and r["rss_mb"] > 0
