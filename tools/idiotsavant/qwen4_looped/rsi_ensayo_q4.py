"""``rsi_q4.py ensayo NOMBRE``: el paso entre ``chequear`` y ``correr``.

Recorre las nueve etapas en orden y, por cada una, hace la comprobación real más
barata posible, sin grabar nada fuera de un directorio temporal que se borra al
salir: no crea la carpeta de la corrida, no toca ``datos/``, ni el ``.env`` del
engine ni su puntero; no baja ni sube el servidor, no descarga, no entrena ni
cuantiza. Una fila por etapa, ``ensayo ETAPA ok|MAL|NO SE PUDO PROBAR: motivo``, y al
final ``ensayo: N ok, M MAL, K sin probar`` con qué hacer ante cada MAL.

- servidor: ``/v1/models`` con la clave; un pedido corto por el relevo de opencode
  (Grabador, con la clave real solo en la cabecera) y otro por el cliente del RSR,
  con los parámetros de muestreo y ``chat_template_kwargs`` de las etapas; una orden
  del operador con su prompt versionado (JSON válido; no se ejecuta).
- medir, descubrir, reejecutar: UNA sesión corta de opencode en su caja contra el
  servidor, con una tarea de juguete, el Grabador y el juez; descubrir lee esa
  sesión; reejecutar usa la misma sesión y el mismo juez (el arnés guiado no corre
  una segunda).
- planificar: un plan real sobre esa sesión y su esquema; el revisor, un veredicto
  real (determinista y del modelo).
- exportar: la trayectoria de esa sesión hasta ids y máscara (``ajuste_datos_q4``).
- entrenar: ``--solo-cuenta`` con los modelos reales (no usa la placa).
- cuantizar: entradas (carpetas, cabeceras, tabla FP8, calibración, expertos a
  reusar contra los del servible inicial por sha), disco y el comando, sin correrlo.
- medir_nuevo: un servible de muestra (enlaces) armado en el temporal, con la cabeza.
- engine: comandos de subir y bajar y archivo de entorno, sin ejecutarlos.
- decidir: la regla con los parámetros de la configuración sobre dos casos.
"""

from __future__ import annotations

import copy
import http.client
import json
import pathlib
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

import rsi_q4 as R

OK, MAL, NO = "ok", "MAL", "NO SE PUDO PROBAR"
TOPE_CORTO = 60.0
TOPE_MODELO = 600.0
TOPE_SESION = 300
PROBAR = "Reply with the single word: ok"
# Los de las etapas: el de opencode con pensamiento (perfiles del dueño) y el de
# los pedidos directos (RSR, operador).
MUESTREO_RELEVO = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
                   "presence_penalty": 1.5, "repetition_penalty": 1.05,
                   "max_tokens": 16,
                   "chat_template_kwargs": {"reasoning_effort": "low"}}
QUE_HACER = {
    "servidor": "levantar el servidor (o esperar que el engine esté sano) y revisar "
                "url, nombre_servido y la clave en [servidor]",
    "medir": "revisar opencode, bwrap y la caja (rsi_q4.py chequear; COMO_PROBAR, "
             "opencode)",
    "descubrir": "revisar el registro de la sesión de juguete en la fila de medir",
    "planificar": "revisar el prompt del plan y la respuesta del modelo",
    "reejecutar": "lo mismo que medir",
    "exportar": "revisar ajuste_datos_q4.py (tokenizer oficial en datos/)",
    "entrenar": "revisar [modelos] y [hardware]: la cuenta del entrenador",
    "cuantizar": "revisar [modelos] (ple_fp8, calib, w4, servida) y el disco",
    "medir_nuevo": "revisar [modelos] ple4 y servible_inicial",
    "engine": "revisar subir, bajar y env_engine en [servidor]",
    "decidir": "revisar margen y min_pares en [parametros]",
    "base": "PARAR: algo cambió el modelo base; ver la fila y restaurarlo antes de "
            "correr",
}


class _Anotador:
    """Lo que las herramientas anotan en el panel, como filas del ensayo."""

    def anotar(self, texto: str) -> None:
        print(f"fila rsi ensayo · {texto}", flush=True)

    def etapa(self, *a) -> None:
        pass

    def __setattr__(self, k, v) -> None:
        pass


class _ConUnix(http.client.HTTPConnection):
    def __init__(self, ruta: str, tope: float) -> None:
        super().__init__("localhost", timeout=tope)
        self.ruta = ruta

    def connect(self) -> None:
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.ruta)


class Ensayo:
    def __init__(self, ctx, datos: pathlib.Path, real: bool,
                 tmp: pathlib.Path) -> None:
        self.ctx, self.datos, self.real, self.tmp = ctx, datos, real, tmp
        self.filas: list[tuple[str, str, str]] = []
        self.tarea: dict | None = None
        self.sesion: pathlib.Path | None = None
        self.plan: dict | None = None
        self.herramientas: list[str] = []

    # --- filas
    def fila(self, etapa: str, estado: str, motivo: str) -> None:
        self.filas.append((etapa, estado, motivo))
        print(f"fila rsi ensayo {etapa} {estado}: {motivo}", flush=True)

    def probar(self, etapa: str, fn) -> None:
        try:
            fn()
        except Exception as e:  # noqa: BLE001 - toda falla es una fila MAL
            texto = (str(e).strip().splitlines() or [""])[0][:200]
            self.fila(etapa, MAL, f"{type(e).__name__}: {texto}")

    def resumen(self) -> int:
        n = {e: sum(f[1] == e for f in self.filas) for e in (OK, MAL, NO)}
        print(f"fila rsi ensayo: {n[OK]} ok, {n[MAL]} MAL, {n[NO]} sin probar",
              flush=True)
        for etapa, estado, _ in self.filas:
            if estado == MAL:
                print(f"fila rsi ensayo qué hacer {etapa}: "
                      f"{QUE_HACER.get(etapa, 'ver la fila')}", flush=True)
        return 1 if n[MAL] else 0

    # --- comunes
    def _servido(self) -> str:
        return getattr(getattr(self.ctx.motor, "a", None), "servido", "qwen4")

    def _clave(self) -> str | None:
        s = self.ctx.config().get("servidor") or {}
        return R.leer_clave(s) if s.get("tipo") == "engine" else None

    def _cliente_rsr(self, nombre: str):
        import fabrica_rsr_q4 as RSR

        c = RSR.Cliente(self.ctx.motor.url(), self._servido(),
                        self.tmp / "rsr" / f"{nombre}.jsonl")
        c.tope = TOPE_MODELO
        return c

    # --- servidor
    def servidor(self) -> None:
        import fabrica_rsr_q4 as RSR
        import opencode_red as red

        url, servido, clave = self.ctx.motor.url(), self._servido(), self._clave()
        if not R.es_local(url):
            return self.fila("servidor", MAL, f"{url} no es una dirección local")
        req = urllib.request.Request(
            f"{url.rstrip('/')}/v1/models",
            headers={"Authorization": f"Bearer {clave}"} if clave else {})
        abrir = urllib.request.build_opener(urllib.request.ProxyHandler({})).open
        try:
            with abrir(req, timeout=TOPE_CORTO) as r:
                ids = [m.get("id") for m in json.loads(r.read()).get("data", [])]
        except OSError as e:
            return self.fila("servidor", NO, f"no responde en {url} "
                             f"({type(e).__name__}); el ensayo no lo levanta")
        if servido not in ids:
            return self.fila("servidor", MAL, f"sirve {ids}, no {servido}")
        red.poner_clave(clave)
        d = self.tmp / "red"
        d.mkdir(parents=True)
        cuerpo = {"model": servido, "stream": False,
                  "messages": [{"role": "user", "content": PROBAR}],
                  **MUESTREO_RELEVO}
        with red.Grabador(str(d / "s"), url, str(d / "pedidos.jsonl")):
            c = _ConUnix(str(d / "s"), TOPE_CORTO)
            c.request("POST", "/v1/chat/completions", body=json.dumps(cuerpo),
                      headers={"Authorization": "Bearer CLAVE_FICTICIA",
                               "Content-Type": "application/json"})
            r = c.getresponse()
            texto = r.read().decode("utf-8", errors="replace")
            c.close()
        if r.status != 200:
            return self.fila("servidor", MAL, f"por el relevo: HTTP {r.status} "
                             f"{texto[:160]}")
        cli = self._cliente_rsr("servidor")
        cli.tope = TOPE_CORTO
        cli.pedir("ensayo", PROBAR, {**RSR.MUESTREO_PLAN, "max_tokens": 16}, 1)
        op = R.ClienteLocal(url, servido, TOPE_MODELO, clave)
        t0 = time.time()
        resp = op.chat([{"role": "user", "content": R.Operador(self.ctx).prompt(
            {"codigo": "ENSAYO", "motivo": "dry run of the RSI script: nothing is "
             "wrong; answer with the order seguir"})}], R.MUESTREO_OPERADOR,
            self.ctx.p.semilla)
        try:
            orden = R.objeto_json(resp).get("orden")
        except ValueError as e:
            return self.fila("servidor", MAL, f"el operador no contestó JSON: {e}; "
                             f"{resp[:120]!r}")
        if orden not in R.ORDENES_OPERADOR:
            return self.fila("servidor", MAL, f"el operador dio la orden {orden!r}")
        self.fila("servidor", OK, f"sirve {servido}; relevo con la clave y el "
                  f"muestreo de opencode 200; cliente del RSR 200; operador "
                  f"{orden!r} en {time.time() - t0:.0f} s (prompt "
                  f"{R.PROMPT_OPERADOR.name})")

    # --- sesión de juguete
    def medir(self) -> None:
        import fabrica_tareas_q4 as FT
        import opencode_q4 as oq

        if not self.real:
            return self.fila("medir", NO, "simulación: sin opencode ni modelo")
        if not oq.version_opencode():
            return self.fila("medir", NO, f"sin opencode en {oq.OPENCODE}")
        if not shutil.which("bwrap"):
            return self.fila("medir", NO, "sin bwrap (la caja)")
        ctx, motor = self.ctx, self.ctx.motor
        if not ctx.srv.salud()[0]:
            return self.fila("medir", NO, "el servidor no está arriba (el ensayo "
                             "no lo levanta)")
        ctx.srv.modelo = ctx.corrida.conf["vigente_inicial"]
        motor.a.ya_arriba = True
        motor.a.tope_tiempo = min(motor.a.tope_tiempo, TOPE_SESION)
        ctx.srv._entrar()
        tareas, _ = FT.juguete()
        t = next((x for x in tareas if x["id"] == "fix_bug"), tareas[0])
        corrida = self.tmp / "medir"
        FT.escribir([t], corrida / "tareas.json")
        dest = corrida / "intentos" / t["id"] / "r00"
        resuelta = motor._intento(t, dest, "normal", 0, ctx.p.semilla)
        pedidos = R.leer_jsonl(dest / "pedidos.jsonl")
        buenos = sum(x.get("estado") == 200 for x in pedidos)
        info = R.leer_json(dest / "intento.json", {}) or {}
        self.tarea, self.sesion = t, dest
        ok = buenos > 0 and (dest / "juicio.json").is_file()
        self.fila("medir", OK if ok else MAL,
                  f"sesión de juguete {t['id']}: código {info.get('codigo')}, "
                  f"{buenos}/{len(pedidos)} pedidos 200 por el Grabador, juez: "
                  f"{'resuelta' if resuelta else 'no resuelta'}")

    def descubrir(self) -> None:
        import fabrica_rsr_q4 as RSR

        if self.sesion is None:
            return self.fila("descubrir", NO, "sin la sesión de medir")
        estado = RSR.descubrir(self.tmp / "rsr", [self.tmp / "medir"])
        e = estado["tareas"].get(self.tarea["id"]) or {}
        ok = e.get("intentos") == 1
        self.fila("descubrir", OK if ok else MAL,
                  f"leyó {e.get('intentos', 0)} intento de {self.tarea['id']} "
                  f"(normal {'resuelta' if e.get('normal') else 'no resuelta'})")

    def planificar(self) -> None:
        import fabrica_rsr_q4 as RSR

        if self.sesion is None:
            return self.fila("planificar", NO, "sin la sesión de medir")
        log, self.herramientas = RSR.entrada_compacta(self.sesion)
        r = self._cliente_rsr("planificar").pedir(
            "planificar", RSR.prompt_plan(self.tarea, log, self.herramientas),
            RSR.MUESTREO_PLAN, self.ctx.p.semilla)
        try:
            plan = RSR.objeto_json(r["content"])
        except ValueError as e:
            return self.fila("planificar", MAL, f"el plan no es JSON: {e}")
        errores = RSR.revisar_esquema(plan)
        if errores:
            return self.fila("planificar", MAL, f"esquema: {errores[:3]}")
        self.plan = plan
        ref = RSR.parche_referencia(self.tarea, self.tmp / "referencia")
        parche = self.sesion / "parche.diff"
        det = RSR.revisar_determinista(
            plan, self.tarea, parche.read_text(encoding="utf-8")
            if parche.is_file() else "", ref, self.herramientas, RSR.UMBRAL)
        resp = self._cliente_rsr("revisar").pedir(
            "revisar", RSR.prompt_revisor(self.tarea, plan), RSR.MUESTREO_REVISOR,
            self.ctx.p.semilla)
        aceptado, motivo = RSR.veredicto_revisor(resp["content"])
        if motivo.startswith("revisor_invalido"):
            return self.fila("planificar", MAL, f"plan válido; {motivo}")
        self.fila("planificar", OK, f"plan válido en {r['segundos']:.0f} s; "
                  f"revisión determinista {'ok' if det['ok'] else 'rechaza'}; "
                  f"{motivo[:120]}")

    def reejecutar(self) -> None:
        if self.sesion is None:
            return self.fila("reejecutar", NO, "sin la sesión de medir")
        estado = next(f[1] for f in self.filas if f[0] == "medir")
        self.fila("reejecutar", estado, "misma sesión (FC.correr_intento), Grabador "
                  "y juez que medir; el arnés guiado no corrió una segunda")

    def exportar(self) -> None:
        import fabrica_exportar_q4 as FE

        if self.sesion is None:
            return self.fila("exportar", NO, "sin la sesión de medir")
        sal = self.tmp / "exportado"
        m = FE.exportar(self.tmp / "medir", sal, por_tarea=1, arneses=["normal"])
        tr = sal / "trayectorias.jsonl"
        if not tr.is_file() or not tr.read_text().strip():
            return self.fila("exportar", NO, f"la sesión no dio trayectorias "
                             f"({m.get('cuentas', m)})")
        aj = self.tmp / "ajuste"
        r = subprocess.run([sys.executable, str(R.AQUI / "ajuste_datos_q4.py"),
                            "--entrenamiento", str(tr), "--salida", str(aj)],
                           capture_output=True, text=True, timeout=1800)
        filas = [x for x in r.stdout.splitlines() if x.startswith("fila ")]
        if r.returncode or not (aj / "manifiesto.json").is_file():
            return self.fila("exportar", MAL, f"ajuste_datos_q4: código "
                             f"{r.returncode}; {(filas or [r.stderr[-160:]])[-1]}")
        self.fila("exportar", OK, f"trayectoria -> ids y máscara: "
                  f"{filas[-1][len('fila '):][:160] if filas else 'manifiesto'}")

    # --- entrenar y cuantizar, sin correrlos
    def _modelos(self) -> tuple[dict, list[str]]:
        mod = self.ctx.modelos()
        return mod, [k for k, v in mod.items() if not pathlib.Path(v).exists()]

    def entrenar(self) -> None:
        mod, faltan = self._modelos()
        if faltan:
            return self.fila("entrenar", MAL, f"faltan modelos {faltan}")
        if not self.real:
            return self.fila("entrenar", NO, "simulación: sin la cuenta del 35B")
        ok, cuenta = R.cuenta_entrenador(self.ctx)
        ram = R.fila_ram_entrenar(self.ctx.p, cuenta)
        bien = ok and not ram.startswith("MAL")
        self.fila("entrenar", OK if bien else MAL, f"{cuenta[-1]}; {ram}")

    def cuantizar(self) -> None:
        import cuantizar_q4

        mod, faltan = self._modelos()
        if faltan:
            return self.fila("cuantizar", MAL, f"faltan modelos {faltan}")
        ple = R.fila_ple_fp8(mod["ple_fp8"])
        if ple.startswith("MAL"):
            return self.fila("cuantizar", MAL, ple[4:])
        import numpy as np

        calib = np.load(mod["calib"], mmap_mode="r")
        w4, ini = pathlib.Path(mod["w4"]), pathlib.Path(mod["servible_inicial"])
        capas = len(list(pathlib.Path(mod["ple4"]).glob("capa_*.safetensors")))
        iguales = []
        for i in sorted({0, capas - 1}):
            a = cuantizar_q4.sha_tensores(cuantizar_q4.expertos_de(str(w4), i))
            b = cuantizar_q4.sha_tensores(cuantizar_q4.expertos_de(str(ini), i))
            iguales.append(a == b)
        libre = R.libre_real(self.datos / "t" / "rsi")
        nec = R.ESCRIBE_GB["entrenar"] + R.ESCRIBE_GB["cuantizar"]
        cmd = R.comandos_cuantizar(mod, pathlib.Path("VUELTA/fusion"),
                                   pathlib.Path("VUELTA/trabajo"),
                                   pathlib.Path("VUELTA/w4"), str(w4))
        ok = all(iguales) and libre - nec >= self.ctx.p.piso_gb
        self.fila("cuantizar", OK if ok else MAL,
                  f"{ple[4:]}; calibración {list(calib.shape)}; expertos de "
                  f"{w4.name} iguales a los del servible inicial en las capas 0 y "
                  f"{capas - 1}: {iguales}; fusión + cuantización escriben hasta "
                  f"{nec:.1f} GB y hay {libre:.1f} libres (piso "
                  f"{self.ctx.p.piso_gb:.0f}); correría: {' '.join(cmd[1][1:6])} …")

    def medir_nuevo(self) -> None:
        mod, faltan = self._modelos()
        if faltan:
            return self.fila("medir_nuevo", MAL, f"faltan modelos {faltan}")
        ple4 = pathlib.Path(mod["ple4"])
        serv = self.tmp / "servible"
        serv.mkdir()
        for f in sorted(ple4.iterdir()):
            (serv / f.name).symlink_to(f.resolve())
        cabeza = R.cabeza_de(pathlib.Path(mod["servible_inicial"]))
        if cabeza is not None:
            (serv / "cabeza").symlink_to(cabeza)
        rotos = [p.name for p in serv.iterdir() if not p.exists()]
        ver = R.verificar_cabeceras(serv, ple4, "capa_*")
        completo, texto = R.verificar_servible(serv)
        ok = not rotos and ver["ok"] and completo
        self.fila("medir_nuevo", OK if ok else MAL,
                  f"servible de muestra: {len(list(serv.iterdir()))} enlaces, "
                  f"rotos {rotos or 'ninguno'}, cabeza "
                  f"{'sí' if cabeza else 'no (el engine usaría la de 4 bits)'}; "
                  f"cabeceras {'ok' if ver['ok'] else ver}; completo {texto}")

    def base(self) -> None:
        f = R.fila_base(self.ctx)
        self.fila("base", OK if f.startswith("ok") else MAL, f[4:])

    def engine(self) -> None:
        s = self.ctx.config().get("servidor") or {}
        if s.get("tipo") != "engine":
            return self.fila("engine", OK, "no aplica: servidor propio")
        malos = [f"{k}: {(s.get(k) or ['?'])[0]} no está" for k in ("subir", "bajar")
                 if not shutil.which((s.get(k) or [""])[0] or "-")]
        env = s.get("env_engine") or ""
        if not env or not pathlib.Path(env).is_file():
            malos.append(f"no existe env_engine {env!r}")
        self.fila("engine", MAL if malos else OK,
                  "; ".join(malos) or f"{' '.join(s['subir'])} y "
                  f"{' '.join(s['bajar'])} existen; entorno {pathlib.Path(env).name}"
                  f" (no se ejecutan)")

    def decidir(self) -> None:
        p = self.ctx.p
        n = max(1, -(-p.min_pares // p.semillas_medida))
        viejo = {"por_tarea": {f"t{i}": [i % 3 == 0] * p.semillas_medida
                               for i in range(n)}}
        mejor = {"por_tarea": {f"t{i}": [i % 3 != 2] * p.semillas_medida
                               for i in range(n)}}
        a = R.regla_decidir(p, viejo, mejor)
        b = R.regla_decidir(p, viejo, viejo)
        ok = a["adoptado"] and not b["adoptado"]
        self.fila("decidir", OK if ok else MAL, f"mejor: {a['fila'][:110]}; "
                  f"igual: {b['fila'][:60]}")


def correr(a, datos: pathlib.Path) -> int:
    """El ensayo entero; la corrida de prueba vive en un temporal."""
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="rsi-ensayo-"))
    R.permitir(tmp)
    print(f"fila rsi ensayo temporal ok {tmp} (todo lo que escribe va ahí y se "
          f"borra al salir)", flush=True)
    real = a.simular is None
    ctx = None
    try:
        b = copy.copy(a)
        b.raiz = tmp / "corrida"
        previa = (a.raiz or datos / "t" / "rsi") / a.nombre / "rsi.json"
        if previa.is_file() and a.config is None:
            (b.raiz / a.nombre).mkdir(parents=True)
            shutil.copy(previa, b.raiz / a.nombre / "rsi.json")
            if previa.with_name("base_huella.json").is_file():
                shutil.copy(previa.with_name("base_huella.json"),
                            b.raiz / a.nombre / "base_huella.json")
        ctx = R.armar(b, datos)
        ctx.panel = _Anotador()
        e = Ensayo(ctx, datos, real, tmp / "ensayo")
        e.tmp.mkdir()
        for etapa in ("base", "servidor", "medir", "descubrir", "planificar",
                      "reejecutar",
                      "exportar", "entrenar", "cuantizar", "medir_nuevo", "engine",
                      "decidir"):
            e.probar(etapa, getattr(e, etapa))
        return e.resumen()
    finally:
        import opencode_red

        pila = getattr(getattr(ctx, "srv", None), "pila", None)
        if pila is not None:
            pila.close()
        opencode_red.poner_clave(None)
        shutil.rmtree(tmp, ignore_errors=True)
        print(f"fila rsi ensayo temporal {'ok ' if not tmp.exists() else 'MAL'} "
              f"{tmp} borrado", flush=True)
