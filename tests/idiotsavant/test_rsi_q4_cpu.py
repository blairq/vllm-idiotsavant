# SPDX-License-Identifier: Apache-2.0
"""rsi_q4.py de punta a punta en CPU (``--simular``): filas e imágenes de un espejo
local, servidor falso (operador e informe), resultados de las etapas del modelo
según el escenario, entrenamiento y fusión REALES con el modelo chico,
cuantización simulada. Garantiza:

- arranque en frío con el operador (filas, imágenes, exportación) y validación;
  una vuelta que mejora y se adopta y la siguiente que no mejora y para, con
  resumen, informe del modelo y linaje; ninguna conexión salvo al servidor local;
- un corte a mitad de etapa y la reanudación sin rehacer lo hecho;
- la parada por disco y la de imágenes que faltan;
- órdenes prohibidas rechazadas con su motivo (borrar fuera de la corrida, bajar
  fuera de la lista, cruzar el piso de disco), y una sesión que pasa su tope;
- el operador que resuelve una falta de espacio limpiando lo regenerable, sin
  romper los enlaces de la vuelta vigente.

No prueba el modelo, la placa, opencode ni la cuantización real.
"""

import contextlib
import http.client
import http.server
import json
import os
import pathlib
import shutil
import socket
import sys
import threading
import types

import pytest

pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")

RAIZ_REPO = pathlib.Path(__file__).resolve().parents[2]
HERR = RAIZ_REPO / "tools/idiotsavant/qwen4_looped"
sys.path.insert(0, str(HERR))

import panel_q4  # noqa: E402
import rsi_q4 as rsi  # noqa: E402

CHICO = RAIZ_REPO / "tests/idiotsavant/datos/q4_chico"
IMAGENES = ("sim/img-a", "sim/img-b")
ARRANQUE = [("bajar", "filas:sim"), ("bajar", "imagen:sim/img-a"),
            ("bajar", "imagen:sim/img-b"), ("exportar-imagen", "imagen:sim/img-a"),
            ("exportar-imagen", "imagen:sim/img-b"), ("seguir", "")]
CONFIG = """
[parametros]
piloto_tareas = 20
max_imagenes = 2
semillas_medida = 3
min_pares = 10
min_descubiertas = 3
min_trayectorias = 8
operador_ordenes = 8
vueltas = 3
"""


class Falso:
    """El servidor del Qwen4 en el escenario: el operador contesta las órdenes de
    ``cola`` (después, ``seguir``); el informe, un texto fijo."""

    def __init__(self, cola):
        self.cola = [json.dumps({"orden": o, "arg": a}) for o, a in cola]
        self.pedidos = []
        falso = self

        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                b = json.dumps({"data": [{"id": "qwen4"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_POST(self):  # noqa: N802
                n = int(self.headers["Content-Length"])
                cuerpo = json.loads(self.rfile.read(n))
                texto = cuerpo["messages"][0]["content"]
                falso.pedidos.append(cuerpo)
                if "operator of an unattended" in texto:
                    r = falso.cola.pop(0) if falso.cola else \
                        '{"orden": "seguir", "arg": ""}'
                else:
                    r = "## Qué mejoró\nSimulado."
                b = json.dumps({"choices": [{"message": {"content": r}}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def log_message(self, *a):
                pass

        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"


@pytest.fixture
def entorno(tmp_path, monkeypatch):
    """Estados del panel en tmp, sin red de HF en los subprocesos, y registro de
    cada conexión del proceso."""
    monkeypatch.setattr(panel_q4, "ESTADOS", tmp_path / "estado")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    conexiones = []
    original = socket.socket.connect

    def connect(self, direccion):
        conexiones.append(direccion)
        return original(self, direccion)

    monkeypatch.setattr(socket.socket, "connect", connect)
    espejo = tmp_path / "espejo"
    espejo.mkdir()
    filas = []
    for i in range(20):
        filas.append({
            "instance_id": f"t{i:02d}", "image_name": IMAGENES[i % 2],
            "repo": "sim/repo", "problem_statement": f"fix {i}",
            "patch": ("diff --git a/x.py b/x.py\n--- a/x.py\n+++ b/x.py\n"
                      "@@ -1 +1 @@\n-a\n+b\n"),
            "FAIL_TO_PASS": ["tests/test_x.py::test_a"], "PASS_TO_PASS": []})
    (espejo / "filas.jsonl").write_text("".join(json.dumps(f) + "\n"
                                                for f in filas))
    (tmp_path / "rsi.toml").write_text(CONFIG)
    yield types.SimpleNamespace(tmp=tmp_path, espejo=espejo, conexiones=conexiones)


def escenario(e, falso, **cambios):
    d = {"espejo": str(e.espejo), "url": falso.url, "libre_gb": 500,
         "medir": {"m0": 0.34, "v01": 0.67, "v02": 0.67},
         "descubrir": [3, 1], "aceptados": 4, "trayectorias": 8,
         "imagenes_en_espejo": list(IMAGENES), "modelo_chico": str(CHICO),
         "pasos": 6, "gb_imagen": 1.0, **cambios}
    ruta = e.tmp / f"escenario{len(list(e.tmp.glob('escenario*')))}.json"
    ruta.write_text(json.dumps(d))
    return ruta


def correr(e, esc, *extra):
    return rsi.main(["correr", "c", "--raiz", str(e.tmp / "rsi"), "--simular",
                     str(esc), "--config", str(e.tmp / "rsi.toml"), *extra])


def raiz(e):
    return e.tmp / "rsi" / "c"


def estado(e):
    return json.loads((raiz(e) / "estado.json").read_text())


def operador(e):
    return [json.loads(x) for x in (raiz(e) / "operador.jsonl").read_text()
            .splitlines()]


def test_arranque_en_frio_mejora_y_despues_para(entorno):
    e = entorno
    falso = Falso(ARRANQUE)
    assert correr(e, escenario(e, falso)) == 0
    est = estado(e)
    assert est["vueltas"] == {"1": "adoptada", "2": "descartada"}
    assert est["parado"]["codigo"] == "NO_MEJORA"
    assert est["vigente"]["nombre"] == "v01"
    lin = est["linaje"]
    assert [(x["padre"], x["candidato"], x["decision"]) for x in lin] == [
        ("m0", "v01", "adoptada"), ("v01", "v02", "descartada")]
    assert all(x["huella"] for x in lin)
    ordenes = [(x["orden"], x["arg"], x["ok"]) for x in operador(e) if "orden" in x]
    assert ordenes == [(o, a, True) for o, a in ARRANQUE]
    conf = json.loads((raiz(e) / "rsi.json").read_text())
    apart = set(conf["particion"]["apartadas"])
    assert apart and not apart & set(conf["particion"]["entrenamiento"])
    for n in (1, 2):
        v = raiz(e) / f"vuelta_{n:02d}"
        assert len(list((v / "etapas").glob("*.json"))) == 9
        tareas = {json.loads(x)["meta"]["tarea"] for x in
                  (v / "exportado" / "trayectorias.jsonl").read_text().splitlines()}
        assert tareas and not tareas & apart
        assert "OPINIÓN DEL MODELO" in (v / "informe_q4.md").read_text()
        r = json.loads((v / "etapas" / "06_entrenar.json").read_text())
        assert r["validacion"][-1][1] < r["validacion"][0][1]
    dec = json.loads((raiz(e) / "vuelta_01/etapas/09_decidir.json").read_text())
    assert dec["adoptado"] and dec["empiezan"] and not dec["dejan"]
    res = json.loads((raiz(e) / "resumen.json").read_text())
    assert [f["decision"] for f in res["vueltas"]] == ["adoptada", "descartada"]
    md = (raiz(e) / "resumen.md").read_text()
    assert "| 1 | 6/18 -> 12/18 |" in md and "NO_MEJORA" in md
    registro = (raiz(e) / "avance.log").read_text()
    # el panel junta los espacios de cada fila (panel_q4.plano)
    for linea in ("v01 1/9 medir", "v01 6/9 entrenar ok pérdida",
                  "v01 9/9 decidir ok ADOPTADO", "v02 9/9 decidir ok descartado",
                  "rsi parada fin NO_MEJORA"):
        assert linea in registro, linea
    hosts = {d[0] for d in e.conexiones if isinstance(d, tuple)}
    assert hosts == {"127.0.0.1"}, hosts
    print(f"fila rsi prueba frio ok vueltas {est['vueltas']}; operador "
          f"{len(ordenes)} órdenes; conexiones {len(e.conexiones)} solo a "
          f"127.0.0.1; {dec['fila']}")


def test_corte_a_mitad_de_etapa_y_reanudacion(entorno):
    e = entorno
    falso = Falso(ARRANQUE)
    esc = escenario(e, falso, cortar=[1, "reejecutar"])
    with pytest.raises(rsi.CorteSimulado):
        correr(e, esc, "--hasta", "reejecutar")
    antes = (raiz(e) / "sim" / "motor.jsonl").read_text().splitlines()
    assert correr(e, esc, "--hasta", "reejecutar") == 0
    items = [json.loads(x) for x in (raiz(e) / "sim" / "motor.jsonl").read_text()
             .splitlines()]
    hechos = [(x["que"], x["item"]) for x in items if x["que"] != "servidor"]
    assert len(hechos) == len(set(hechos)), "algo se rehízo"
    reej = [x for x in hechos if x[0] == "reejecutar"]
    assert len(reej) == 4 * 2
    assert sum('"reejecutar"' in x for x in antes) == 4
    assert (raiz(e) / "vuelta_01/etapas/04_reejecutar.json").is_file()
    assert not (raiz(e) / "vuelta_01/etapas/05_exportar.json").exists()
    print(f"fila rsi prueba corte ok cortada en reejecutar 4/8 y retomada: "
          f"{len(hechos)} ítems, ninguno repetido")


def test_parada_por_disco(entorno):
    e = entorno
    falso = Falso(ARRANQUE)
    assert correr(e, escenario(e, falso, libre_gb=100)) == 1
    p = estado(e)["parado"]
    assert p["codigo"] == "DISCO" and "piso 60" in p["motivo"]
    assert p["que_hacer"] == rsi.QUE_HACER["DISCO"]
    assert not (raiz(e) / "vuelta_01" / "etapas").exists()
    print(f"fila rsi prueba disco ok {p['motivo']}")


def test_ordenes_prohibidas_e_imagenes_que_faltan(entorno):
    e = entorno
    afuera = e.tmp / "afuera.txt"
    afuera.write_text("no tocar")
    falso = Falso([("bajar", "filas:sim"), ("limpiar", "../../afuera.txt"),
                   ("limpiar", str(afuera)), ("bajar", "https://evil.example/x"),
                   ("bajar", "imagen:sim/img-a"), ("rm", "-rf /"),
                   ("seguir", "")])
    esc = escenario(e, falso, libre_gb=115, gb_imagen=50,
                    imagenes_en_espejo=["sim/img-a"])
    assert correr(e, esc, "--permitir-limpiar") == 1
    p = estado(e)["parado"]
    assert p["codigo"] == "IMAGENES", p
    assert afuera.read_text() == "no tocar"
    ops = [x for x in operador(e) if "orden" in x]
    rech = {(x["orden"], x["arg"]): x["resultado"] for x in ops if not x["ok"]}
    assert "no es un artefacto regenerable" in rech[("limpiar", "../../afuera.txt")]
    assert "no es un artefacto regenerable" in rech[("limpiar", str(afuera))]
    assert "no está en la lista" in rech[("bajar", "https://evil.example/x")]
    assert "menos que el piso" in rech[("bajar", "imagen:sim/img-a")]
    assert "orden desconocida" in rech[("rm", "-rf /")]
    assert not (raiz(e) / "sim" / "docker").exists()
    print(f"fila rsi prueba barandas ok {len(rech)} órdenes rechazadas con motivo; "
          f"parada {p['codigo']}")


def test_sesion_del_operador_con_tope(entorno):
    e = entorno
    falso = Falso([("espacio", "")] * 30)
    assert correr(e, escenario(e, falso)) == 1
    p = estado(e)["parado"]
    assert p["codigo"] == "OPERADOR_TOPE"
    ops = [x for x in operador(e) if "orden" in x]
    assert len(ops) == 8 and all(x["orden"] == "espacio" for x in ops)
    assert any(x.get("fin") == "tope" for x in operador(e))
    print(f"fila rsi prueba tope ok {len(ops)} órdenes y parada {p['codigo']}")


def test_el_operador_limpia_lo_regenerable(entorno):
    e = entorno
    falso = Falso(ARRANQUE + [("limpiar", "vuelta_02/servible"),
                              ("limpiar", "vuelta_01/fusion"),
                              ("limpiar", "vuelta_01/servible"), ("seguir", "")])
    esc = escenario(e, falso, libre_gb=152,
                    medir={"m0": 0.17, "v01": 0.5, "v02": 0.84, "v03": 0.84})
    assert correr(e, esc, "--permitir-limpiar") == 0
    est = estado(e)
    assert est["vueltas"] == {"1": "adoptada", "2": "adoptada", "3": "descartada"}
    ops = {(x["orden"], x["arg"]): x for x in operador(e) if "orden" in x}
    assert not ops[("limpiar", "vuelta_02/servible")]["ok"]
    assert ops[("limpiar", "vuelta_01/servible")]["ok"]
    assert not (raiz(e) / "vuelta_01" / "servible").exists()
    for d in ("vuelta_02/fusion", "vuelta_02/servible", "vuelta_03/fusion"):
        for f in (raiz(e) / d).iterdir():
            assert os.path.exists(f), f"enlace roto {f}"
    fus = ops[("limpiar", "vuelta_01/fusion")]
    print(f"fila rsi prueba limpiar ok vuelta_01/servible borrada; vuelta_02 "
          f"rechazada (vigente); vuelta_01/fusion "
          f"{'borrada' if fus['ok'] else 'rechazada: ' + fus['resultado'][:80]}; "
          f"sin enlaces rotos; vueltas {est['vueltas']}")


def test_reglas_sueltas(tmp_path, monkeypatch):
    a, b = rsi.partir([f"t{i}" for i in range(10)], 5, 0.3)
    assert (a, b) == rsi.partir([f"t{i}" for i in reversed(range(10))], 5, 0.3)
    assert len(b) == 3 and not set(a) & set(b)
    with pytest.raises(ValueError):
        rsi.ClienteLocal("http://example.com:80", "x")
    with pytest.raises(SystemExit):
        rsi.Parametros.de({"no_existe": 1})
    p = rsi.Parametros()
    assert rsi.revisar_hardware({"placas": 2, "memoria_placa_gib": 24,
                                 "ram_gib": 64}, p) == []
    malos = rsi.revisar_hardware({"placas": 1, "memoria_placa_gib": 80,
                                  "ram_gib": 64}, p)
    assert malos and "cubre 2" in malos[0]
    env = tmp_path / ".env"
    env.write_text("OTRA=no\nLA_CLAVE='secreto'\nPUNTERO=x\n")
    monkeypatch.delenv("LA_CLAVE", raising=False)
    assert rsi.leer_clave({"clave_env": "LA_CLAVE",
                           "clave_archivo": str(env)}) == "secreto"
    c = rsi.ClienteLocal("http://127.0.0.1:9", "x", clave="secreto")
    assert "secreto" not in repr(c) and "secreto" not in str(vars(c).get("url"))
    raiz_c = tmp_path / "c"
    rsi.permitir(raiz_c)
    (raiz_c / "vuelta_01" / "fusion").mkdir(parents=True)
    (raiz_c / "vuelta_02" / "fusion").mkdir(parents=True)
    base = tmp_path / "base.bin"
    base.write_text("x")
    (raiz_c / "vuelta_01" / "fusion" / "a").symlink_to(base)
    (raiz_c / "vuelta_02" / "fusion" / "a").symlink_to(
        raiz_c / "vuelta_01" / "fusion" / "a")
    assert rsi.enlaces_hacia(raiz_c, raiz_c / "vuelta_01" / "fusion") == [
        "vuelta_02/fusion/a"]
    rsi.apuntar(raiz_c / "actual", raiz_c / "vuelta_02" / "fusion")
    rsi.apuntar(raiz_c / "actual", raiz_c / "vuelta_01" / "fusion")
    assert os.readlink(raiz_c / "actual") == str(
        (raiz_c / "vuelta_01" / "fusion").resolve())
    ctx = types.SimpleNamespace(corrida=rsi.Corrida(raiz_c))
    motor = types.SimpleNamespace(a=types.SimpleNamespace(url="http://x", servido="s"))
    with pytest.raises(SystemExit, match="dirección local"):
        rsi.ServidorEngine(ctx, motor, {"url": "http://10.1.2.3:8000"})
    srv = rsi.ServidorEngine(ctx, motor, {"url": "http://127.0.0.1:9",
                                          "env_engine": str(env),
                                          "variable_puntero": "PUNTERO"})
    ok, texto = srv.revisar_puntero()
    assert not ok and "secreto" not in texto and str(raiz_c / "actual") in texto
    env.write_text(f"LA_CLAVE=secreto\nPUNTERO={raiz_c / 'actual'}\n")
    assert srv.revisar_puntero()[0]
    guia = (RAIZ_REPO / "docs/idiotsavant/qwen4_looped/RSI.md").read_text()
    faltan = [c for c in rsi.QUE_HACER if f"`{c}`" not in guia]
    assert not faltan, f"RSI.md no dice qué hacer ante {faltan}"
    print("fila rsi prueba reglas ok partición, cliente local, parámetros, "
          f"hardware, clave, enlaces, puntero del engine; {len(rsi.QUE_HACER)} "
          f"paradas en RSI.md")


class _ConUnix(http.client.HTTPConnection):
    def __init__(self, ruta: str) -> None:
        super().__init__("localhost", timeout=10)
        self.ruta = ruta

    def connect(self) -> None:
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.connect(self.ruta)


def test_clave_del_engine_solo_en_la_cabecera(tmp_path, monkeypatch):
    """Un servidor que exige clave (el engine): el relevo de opencode y el cliente
    del RSR la ponen solo en la cabecera hacia el servidor; sin clave, 401; la
    clave no queda en ningún archivo escrito."""
    import fabrica_rsr_q4 as RSR
    import opencode_red as red

    clave = "clave-real-" + os.urandom(8).hex()
    vistas: list = []

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a) -> None:
            pass

        def _resp(self, cod: int, cuerpo: dict) -> None:
            b = json.dumps(cuerpo).encode()
            self.send_response(cod)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_POST(self) -> None:
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            vistas.append(self.headers.get("Authorization"))
            if vistas[-1] != f"Bearer {clave}":
                return self._resp(401, {"error": "sin clave"})
            self._resp(200, {"choices": [{"message": {"content": "hola"}}],
                             "usage": {}})

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_port}"
    env = tmp_path / "engine.env"
    env.write_text(f"OTRA=x\nVLLM_API_KEY={clave}\n")
    monkeypatch.delenv("VLLM_API_KEY", raising=False)
    monkeypatch.setattr(red, "_CLAVE", [])
    conf = {"clave_env": "VLLM_API_KEY", "env_engine": str(env)}
    assert rsi.leer_clave(conf) == clave
    assert rsi.leer_clave({"clave_env": "VLLM_API_KEY"}) is None

    def por_el_relevo(sock: str) -> int:
        c = _ConUnix(sock)
        c.request("POST", "/v1/chat/completions",
                  body=json.dumps({"model": "q4", "messages": []}),
                  headers={"Authorization": "Bearer CLAVE_FICTICIA",
                           "Content-Type": "application/json"})
        r = c.getresponse()
        r.read()
        c.close()
        return r.status

    sal = tmp_path / "sal"
    sal.mkdir()
    sock = str(sal / "s")
    cli = RSR.Cliente(url, "q4", sal / "llamadas.jsonl")
    try:
        with red.Grabador(sock, url, str(sal / "pedidos.jsonl"), con_ids=False):
            assert por_el_relevo(sock) == 401
            with pytest.raises(RuntimeError, match="401"):
                cli.pedir("prueba", "hola", {}, 1)
            red.poner_clave(rsi.leer_clave(conf))
            assert por_el_relevo(sock) == 200
            assert cli.pedir("prueba", "hola", {}, 1)["content"] == "hola"
    finally:
        srv.shutdown()
        red.poner_clave(None)
    assert vistas == ["Bearer CLAVE_FICTICIA", "Bearer fabrica-local",
                      f"Bearer {clave}", f"Bearer {clave}"]
    escritos = [f for f in sal.rglob("*") if f.is_file()]
    assert len(escritos) == 2
    assert all(clave not in f.read_text(errors="replace") for f in escritos)
    print("fila rsi prueba clave ok el relevo y el cliente la ponen en la cabecera, "
          f"401 sin ella, ausente de {len(escritos)} archivos escritos")


def _listado(d: pathlib.Path) -> list[str]:
    return sorted(str(p.relative_to(d)) for p in d.rglob("*"))


def test_ensayo_no_escribe_nada_fuera_del_temporal(entorno, monkeypatch, capsys):
    """``ensayo`` recorre las etapas con filas y deja la carpeta de datos y la de
    corridas como estaban; su temporal se borra."""
    import candado_gpu

    e = entorno
    datos = e.tmp / "datos"
    (datos / "t" / "rsi").mkdir(parents=True)
    (datos / "t" / "rsi" / "otra.txt").write_text("x")
    monkeypatch.setattr(candado_gpu, "datos", lambda: datos)
    antes = _listado(e.tmp)
    falso = Falso([])
    codigo = rsi.main(["ensayo", "c", "--raiz", str(e.tmp / "rsi"), "--simular",
                       str(escenario(e, falso)), "--config", str(e.tmp / "rsi.toml")])
    salida = capsys.readouterr().out
    filas = [x[len("fila rsi ensayo "):] for x in salida.splitlines()
             if x.startswith("fila rsi ensayo ")]
    assert [x for x in _listado(e.tmp) if not x.startswith("escenario")] == [
        x for x in antes if not x.startswith("escenario")]
    tmp = pathlib.Path(filas[0].split()[2])
    assert not tmp.exists() and filas[-1].startswith("temporal ok ")
    estados = {x.split()[0]: x.split(":")[0].split(" ", 1)[1] for x in filas
               if x.split()[0] in ("base", "servidor", "medir", "planificar",
                                   "entrenar",
                                   "cuantizar", "engine", "decidir")}
    assert estados == {"base": "ok", "servidor": "ok", "medir": "NO SE PUDO PROBAR",
                       "planificar": "NO SE PUDO PROBAR", "entrenar": "MAL",
                       "cuantizar": "MAL", "engine": "ok", "decidir": "ok"}, filas
    resumen = next(x for x in salida.splitlines() if x.startswith("fila rsi ensayo:"))
    assert "MAL" in resumen and codigo == 1
    assert any(x.startswith("qué hacer cuantizar:") for x in filas)
    operador = [p for p in falso.pedidos
                if "operator of an unattended" in p["messages"][0]["content"]]
    assert len(operador) == 1 and len(falso.pedidos) == 3
    assert {d[0] for d in e.conexiones if isinstance(d, tuple)} == {"127.0.0.1"}
    print(f"fila rsi prueba ensayo ok {resumen[len('fila rsi '):]}; 3 pedidos al "
          f"servidor (relevo, cliente, operador); datos y corridas sin cambios; "
          f"temporal borrado")


def test_crear_deja_el_puntero_y_las_cuentas_de_chequear(entorno, monkeypatch):
    """Con el engine, crear deja el puntero en el servible inicial antes de que
    nadie reinicie el engine; las cuentas sueltas de chequear."""
    e = entorno
    falso = Falso([])
    conf = e.tmp / "engine.toml"
    conf.write_text(CONFIG + '\n[servidor]\ntipo = "engine"\n'
                    'url = "http://127.0.0.1:1"\n')
    assert rsi.main(["crear", "g", "--raiz", str(e.tmp / "rsi"), "--simular",
                     str(escenario(e, falso)), "--config", str(conf)]) == 0
    puntero = e.tmp / "rsi" / "g" / "actual"
    assert puntero.is_symlink() and puntero.resolve() == CHICO.resolve()
    assert rsi.memoria_docker("18.5GiB / 32GiB")[0] == pytest.approx(19.86, 0.01)
    assert rsi.memoria_docker("basura")[0] is None
    assert rsi.desde_rfc3339("1970-01-01T00:01:00.123456789Z") == pytest.approx(
        60.123456)
    p = rsi.Parametros()
    fila = ("ajuste cuenta ram ok  entradas de capa 12.50 GiB + tabla PLE por mmap "
            "10.70 GiB (caché de páginas, solo las filas leídas) (estimado)")
    assert rsi.fila_ram_entrenar(p, [fila]).startswith("ok  RAM de entrenar: la "
                                                       "cuenta da 24.9 GB")
    assert rsi.ram_mayor(p) == 2 * p.ram_cuantizar_gb
    print("fila rsi prueba crear ok puntero en el servible inicial; RAM del engine "
          "por docker stats, arranque del contenedor, RAM de entrenar de la cuenta "
          f"(24.9 GB), etapa más grande {rsi.ram_mayor(p):.0f} GB")


# ------------------------------------------------- la base no se toca nunca

@pytest.fixture
def base(tmp_path):
    """Una base como la de casa: archivos de solo lectura que comparten inodo con
    otra carpeta (``datos/q4-*`` y el repo del modelo). Los permisos vuelven al
    final para que pytest pueda borrar el temporal."""
    orig, b = tmp_path / "orig", tmp_path / "base"
    shutil.copytree(CHICO, orig)
    b.mkdir()
    for f in orig.iterdir():
        os.link(f, b / f.name)
        os.chmod(b / f.name, 0o444)
    os.chmod(b, 0o555)
    yield b
    os.chmod(b, 0o755)
    for f in b.iterdir():
        os.chmod(f, 0o644)


def _mtimes(d: pathlib.Path) -> dict:
    return {f.name: (f.stat().st_mtime_ns, f.stat().st_ino) for f in d.iterdir()}


def test_corridas_dejan_la_base_identica_aunque_sea_de_solo_lectura(entorno, base):
    """Una vuelta adoptada y otra descartada, con la base de solo lectura y con
    enlaces duros: misma huella, mismos mtime e inodos."""
    e = entorno
    huella = rsi.huella_base({"b": str(base)})
    mt = _mtimes(base)
    falso = Falso(ARRANQUE)
    assert correr(e, escenario(e, falso, modelo_chico=str(base))) == 0
    est = estado(e)
    assert est["vueltas"] == {"1": "adoptada", "2": "descartada"}
    assert rsi.huella_base({"b": str(base)}) == huella and _mtimes(base) == mt
    guardada = json.loads((raiz(e) / "base_huella.json").read_text())
    assert guardada and all(k.startswith("vigente_inicial:") for k in guardada)
    print(f"fila rsi prueba base ok adoptada y descartada con la base de solo "
          f"lectura y enlaces duros: {len(huella)} archivos, misma huella y mtime")


def test_la_guarda_rechaza_escribir_en_la_base(tmp_path, base):
    """Toda escritura del RSI pasa por ``seguro``: fuera de la corrida, por un
    enlace que sale de ella o sobre un enlace duro, ``BASE_PROTEGIDA``; borrar
    un enlace o una carpeta con enlaces duros no toca la base."""
    run = tmp_path / "rsi" / "c"
    rsi.Corrida(run)
    huella = rsi.huella_base({"b": str(base)})
    malos = [lambda: rsi.escribir_json(base / "x.json", {}),
             lambda: rsi.anexar(base / "x.jsonl", {}),
             lambda: rsi.revisar_salidas(["herr.py", "--salida", str(base / "w4")]),
             lambda: rsi.revisar_salidas(["herr.py", "--trabajo", str(tmp_path)])]
    (run / "v").mkdir(parents=True)
    (run / "v" / "afuera").symlink_to(base)
    (run / "v" / "cfg").symlink_to(base / "config.json")
    malos += [lambda: rsi.escribir_json(run / "v" / "afuera" / "x.json", {}),
              lambda: rsi.escribir_json(run / "v" / "cfg", {})]
    os.link(tmp_path / "orig" / "config.json", run / "v" / "duro.json")
    malos.append(lambda: rsi.anexar(run / "v" / "duro.json", {}))
    for m in malos:
        with pytest.raises(rsi.Parada) as p:
            m()
        assert p.value.codigo == "BASE_PROTEGIDA", p.value
    rsi.revisar_salidas(["herr.py", "--salida", str(run / "v" / "w4")])
    rsi.borrar(run / "v" / "cfg")
    rsi.borrar(run / "v")
    assert not (run / "v").exists()
    assert rsi.huella_base({"b": str(base)}) == huella
    assert (base / "config.json").stat().st_nlink == 2
    print(f"fila rsi prueba guarda ok {len(malos)} escrituras hacia la base "
          f"rechazadas (BASE_PROTEGIDA); limpiar desenlazó la vuelta con enlaces y "
          f"enlaces duros a la base sin cambiarla")


def test_modelo_nuevo_que_no_levanta_vuelve_al_anterior(tmp_path, base):
    """El engine no queda sano con el servible nuevo: el puntero vuelve al
    anterior, el engine sube con ese y la corrida para con el motivo."""
    run = tmp_path / "rsi" / "c"
    c = rsi.Corrida(run)
    rsi.escribir_json(run / "rsi.json",
                      {"base": {"vigente_inicial": str(base)}})
    rsi.escribir_json(run / "base_huella.json",
                      rsi.huella_base({"vigente_inicial": str(base)}))
    rsi.apuntar(run / "actual", base)
    nuevo = run / "vuelta_01" / "servible"
    rsi.crear_dir(nuevo)
    for f in base.iterdir():
        rsi.enlazar(nuevo / f.name, f)
    srv = object.__new__(rsi.ServidorEngine)
    srv.ctx = types.SimpleNamespace(corrida=c)
    srv.conf = {"tope_subir_min": 0}
    srv.motor = types.SimpleNamespace(a=types.SimpleNamespace())
    srv.pila = contextlib.ExitStack()
    hechos = []
    srv._comando = hechos.append
    srv._entrar = lambda: None
    srv.revisar_puntero = lambda: (True, "")
    srv.salud = lambda: (hechos[-1:] == ["subir"]
                         and (run / "actual").resolve() == base.resolve(), "")
    srv.cambiar_modelo({"nombre": "v01", "servible": str(nuevo), "vuelta": 1})
    assert (run / "actual").resolve() == nuevo.resolve()
    with pytest.raises(rsi.Parada) as p:
        srv.subir()
    assert p.value.codigo == "SERVIDOR" and "volvió a" in p.value.motivo
    assert "está arriba con ese" in p.value.motivo
    assert (run / "actual").resolve() == base.resolve()
    assert hechos == ["subir", "bajar", "subir"] and srv.salud()[0]
    roto = run / "vuelta_02" / "servible"
    rsi.crear_dir(roto)
    rsi.enlazar(roto / "config.json", base / "config.json")
    with pytest.raises(rsi.Parada) as q:
        srv.cambiar_modelo({"nombre": "v02", "servible": str(roto), "vuelta": 2})
    assert "incompleto" in q.value.motivo
    assert (run / "actual").resolve() == base.resolve()
    print(f"fila rsi prueba volver ok el nuevo no levantó: puntero al anterior y "
          f"engine arriba con ese ({p.value.motivo[:60]}…); un servible "
          f"incompleto no mueve el puntero")
