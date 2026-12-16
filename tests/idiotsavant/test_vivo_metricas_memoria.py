# SPDX-License-Identifier: Apache-2.0
"""Metricas Prometheus de la lista de tokens (``vivo/metricas_memoria.py``), CPU.

    lanzar_q4.py pruebas tests/idiotsavant/test_vivo_metricas_memoria.py --cpu --fondo

Que garantiza:

* con un resumen de ejemplo salen las series ``vllm:q4_vivo_memoria_*`` con sus
  nombres y etiquetas (configuracion, ocupacion de las listas, cuentas de tokens);
* los acumulados pasan a ``Counter`` por diferencia: leer dos veces lo mismo no
  suma, un valor que baja cuenta como reinicio;
* con dos rangos solo cuenta la respuesta del rango 0, y el worker del rango 1 no
  llama a ``resumen()`` (no sincroniza la placa);
* tolera campos que faltan y cuentas nuevas (``rechazada_empujada``);
* memoria apagada: solo ``memoria_tope`` en 0, sin tarea de lectura;
* una lectura que falla deja ``lectura_ok`` en 0 sin levantar nada;
* el ``resumen()`` de una ``Memoria`` real en CPU se publica sin errores.
"""

import asyncio
import functools

import pytest
import torch
from prometheus_client import CollectorRegistry, Counter, Gauge, generate_latest

from vllm.idiotsavant.vivo import metricas_memoria as mm


def fila(texto: str) -> None:
    print(f"\nfila {texto}", flush=True)


CUENTAS = ["emitidas", "en_ventana", "en_16", "con_beta", "por_beta"]
NOMBRES = [f"{c}_{x}" for c in ("aceptada", "rechazo") for x in CUENTAS]


def _total(base: int) -> list[int]:
    return [base + i for i in range(len(NOMBRES))]


def resumen_ejemplo(base: int = 10) -> dict:
    out = {"N": 512, "cuentas": list(NOMBRES)}
    for g in ("vivo", "control"):
        for t in ("pensamiento", "respuesta", "herramienta"):
            out[f"{g}/{t}"] = {"total": _total(base), "por_posicion": []}
    out["lista"] = {"campos": ["pedidos", "palabras", "llenas", "caidas",
                               "sembradas"],
                    "campos_tramo": ["palabras", "llenas", "caidas"]}
    for g in ("vivo", "control"):
        out["lista"][g] = {
            "cerrados": [3, 300, 1, 40, 0],
            "abiertos": [2, 150, 1, 5, 0],
            "por_tramo": {t: {"cerrados": [0, 0, 10], "abiertos": [0, 0, 2]}
                          for t in ("pensamiento", "respuesta", "herramienta")}}
    return out


CONFIG = {"beta_tramo": [[1.0, 0.5, 0.25], [1.0, 1.0, 1.0], [2.0, 3.0, 1.0]],
          "decaimiento_tramo": [[0.0] * 3] * 3,
          "forma_tramo": ["plana", "plana", "lista"],
          "vida_tramo": [0.0, 0.0, 64.0], "siembra_tramo": [0, 0, 8],
          "n_tramo": [256, 512, 128],
          "listas_tramo": ["compartida", "por_tramo", "compartida"],
          "cruce_tramo": [0.0, 0.5, 0.0]}


@pytest.fixture
def registro(monkeypatch):
    reg = CollectorRegistry()
    g = functools.partial(Gauge, registry=reg)
    c = functools.partial(Counter, registry=reg)
    monkeypatch.setattr(mm, "_prom", None)
    monkeypatch.setattr(mm, "_tarea", None)
    return reg, g, c


def _prom(registro, monkeypatch, n: int):
    reg, g, c = registro
    monkeypatch.setenv("VLLM_Q4_VIVO", "1")
    monkeypatch.setenv("VLLM_Q4_VIVO_MEMORIA_N", str(n))
    return reg, mm.instalar(g, c)


def valor(reg, nombre: str, **et) -> float | None:
    return reg.get_sample_value(nombre, et or None)


def test_nombres_etiquetas_y_valores(registro, monkeypatch):
    reg, p = _prom(registro, monkeypatch, 512)
    r0 = {"rango": 0, "N": 512, "config": CONFIG, "memoria": resumen_ejemplo()}
    p.actualizar(r0)
    v = functools.partial(valor, reg)
    assert v("vllm:q4_vivo_memoria_tope") == 512
    assert v("vllm:q4_vivo_memoria_lectura_ok") == 1
    assert v("vllm:q4_vivo_memoria_n", tramo="respuesta") == 512
    assert v("vllm:q4_vivo_memoria_listas", tramo="respuesta") == 1
    assert v("vllm:q4_vivo_memoria_listas", tramo="pensamiento") == 0
    assert v("vllm:q4_vivo_memoria_cruce", tramo="respuesta") == 0.5
    assert v("vllm:q4_vivo_memoria_beta", tramo="herramienta") == 3.0
    assert v("vllm:q4_vivo_memoria_beta_pos0", tramo="herramienta") == 2.0
    assert v("vllm:q4_vivo_memoria_forma", tramo="herramienta") == 2
    assert v("vllm:q4_vivo_memoria_vida", tramo="herramienta") == 64
    assert v("vllm:q4_vivo_memoria_siembra", tramo="herramienta") == 8
    assert v("vllm:q4_vivo_memoria_abiertos", grupo="vivo") == 2
    assert v("vllm:q4_vivo_memoria_palabras", grupo="vivo") == 150
    assert v("vllm:q4_vivo_memoria_llenas", grupo="control") == 1
    assert v("vllm:q4_vivo_memoria_pedidos_total", grupo="vivo") == 5
    assert v("vllm:q4_vivo_memoria_caidas_total", grupo="vivo") == 45
    assert v("vllm:q4_vivo_memoria_caidas_tramo_total", grupo="vivo",
             tramo="respuesta") == 12
    assert v("vllm:q4_vivo_memoria_cerrados_palabras_total", grupo="vivo") == 300
    assert v("vllm:q4_vivo_memoria_cerrados_pedidos_total", grupo="vivo") == 3
    assert v("vllm:q4_vivo_memoria_tokens_total", grupo="vivo", tramo="respuesta",
             clase="aceptada", cuenta="emitidas") == 10
    assert v("vllm:q4_vivo_memoria_tokens_total", grupo="control",
             tramo="herramienta", clase="rechazo", cuenta="por_beta") == 19
    texto = generate_latest(reg).decode()
    # sin etiquetas por pedido ni por posicion
    assert "posicion=" not in texto and "pedido=" not in texto
    series = [ln for ln in texto.splitlines()
              if ln.startswith("vllm:q4_vivo_memoria_tokens_total{")]
    assert len(series) == 2 * 3 * len(NOMBRES)
    fila(f"memoria metricas nombres ok {len(texto.splitlines())} lineas, "
         f"{len(series)} series de tokens")


def test_no_duplica_y_reinicio(registro, monkeypatch):
    reg, p = _prom(registro, monkeypatch, 512)
    r0 = {"rango": 0, "config": CONFIG, "memoria": resumen_ejemplo(10)}
    r1 = {"rango": 1}
    p.actualizar(mm.del_rango0([r1, r0]))
    p.actualizar(mm.del_rango0([r0, r1]))  # lo mismo otra vez: no suma
    k = dict(grupo="vivo", tramo="pensamiento", clase="aceptada", cuenta="emitidas")
    assert valor(reg, "vllm:q4_vivo_memoria_tokens_total", **k) == 10
    p.actualizar({"rango": 0, "memoria": resumen_ejemplo(25)})
    assert valor(reg, "vllm:q4_vivo_memoria_tokens_total", **k) == 25
    # baja: reinicio del worker, se suma el valor nuevo
    p.actualizar({"rango": 0, "memoria": resumen_ejemplo(4)})
    assert valor(reg, "vllm:q4_vivo_memoria_tokens_total", **k) == 29
    assert mm.del_rango0([r1]) is None
    fila("memoria metricas no duplica ok")


def test_rango1_no_llama_a_resumen(monkeypatch):
    from vllm.idiotsavant.vivo import control

    class Mem:
        N = 64

        def resumen(self):
            raise AssertionError("el rango 1 no tiene que sincronizar")

        def foto(self):
            raise AssertionError("el rango 1 no tiene que leer la foto")

    class V:
        rango, principal, mem = 1, False, Mem()

    monkeypatch.setattr(control, "de", lambda runner: V())
    assert mm.del_worker(object()) == {"rango": 1}

    class V0:
        rango, principal, mem = 0, True, None

    monkeypatch.setattr(control, "de", lambda runner: V0())
    assert mm.del_worker(object())["memoria"] is None
    fila("memoria metricas rango 1 sin resumen ok")


def test_campos_faltantes_y_cuentas_nuevas(registro, monkeypatch):
    reg, p = _prom(registro, monkeypatch, 128)
    m = resumen_ejemplo()
    m["cuentas"] = NOMBRES + ["rechazada_empujada", "rechazo_empujada"]
    for g in ("vivo", "control"):
        for t in ("pensamiento", "respuesta", "herramienta"):
            m[f"{g}/{t}"]["total"] = _total(1) + [7, 8]
    del m["lista"]["control"]
    del m["lista"]["vivo"]["por_tramo"]
    del m["vivo/herramienta"]
    p.actualizar({"rango": 0, "config": {"beta_tramo": [[]]}, "memoria": m})
    assert valor(reg, "vllm:q4_vivo_memoria_tokens_total", grupo="vivo",
                 tramo="respuesta", clase="todas",
                 cuenta="rechazada_empujada") == 7
    assert valor(reg, "vllm:q4_vivo_memoria_tokens_total", grupo="vivo",
                 tramo="respuesta", clase="rechazo", cuenta="empujada") == 8
    assert valor(reg, "vllm:q4_vivo_memoria_lectura_ok") == 1
    p.actualizar({"rango": 0, "memoria": {}})
    p.actualizar({"rango": 0, "memoria": None})
    assert valor(reg, "vllm:q4_vivo_memoria_lectura_ok") == 0
    p.actualizar(None)
    fila("memoria metricas campos faltantes ok")


def test_formato_nuevo_borrador_empujado_y_pedidos(registro, monkeypatch):
    """``resumen()`` con 6 cuentas por clase (``borrador_empujado``) y
    ``lista.pedidos``: se lee por nombre y la distribucion de palabras por pedido
    sale sin etiquetas por pedido."""
    reg, p = _prom(registro, monkeypatch, 512)
    nombres = [f"{c}_{x}" for c in ("aceptada", "rechazo")
               for x in CUENTAS + ["borrador_empujado"]]
    m = resumen_ejemplo()
    m["cuentas"] = nombres
    for g in ("vivo", "control"):
        for t in ("pensamiento", "respuesta", "herramienta"):
            m[f"{g}/{t}"]["total"] = list(range(100, 112))
    def ped(grupo, palabras, caidas=0):
        return {"grupo": grupo, "abierto": False, "segmentos": 1,
                "palabras": palabras, "llenas": 0, "caidas": caidas,
                "sembradas": 0, "por_tramo": {}}

    # un chequeo de salud (16 tokens) queda afuera; 16 palabras con 30 caidas no
    m["lista"]["pedidos"] = {
        "salud": ped("vivo", 16), "a": ped("vivo", 40), "b": ped("vivo", 16, 30),
        "c": ped("vivo", 64), "d": ped("control", 50)}
    p.actualizar({"rango": 0, "memoria": m})
    v = functools.partial(valor, reg)
    assert v("vllm:q4_vivo_memoria_tokens_total", grupo="vivo", tramo="respuesta",
             clase="rechazo", cuenta="borrador_empujado") == 111
    assert v("vllm:q4_vivo_memoria_tokens_total", grupo="vivo", tramo="respuesta",
             clase="aceptada", cuenta="borrador_empujado") == 105
    pp = "vllm:q4_vivo_memoria_palabras_pedido"
    assert v(pp, grupo="vivo", estadistica="pedidos") == 3
    assert v(pp, grupo="vivo", estadistica="excluidos") == 1
    assert v(pp, grupo="vivo", estadistica="media") == 40
    assert v(pp, grupo="vivo", estadistica="max") == 64
    assert v(pp, grupo="control", estadistica="pedidos") == 1
    assert v(pp, grupo="control", estadistica="p90") == 50
    assert "salud" not in generate_latest(reg).decode()
    fila("memoria metricas formato nuevo ok")


def test_capa_version_y_aceptacion(registro, monkeypatch):
    """``vllm:q4_vivo_capa_*{rol}``: sin anterior no sale ``anterior``; una version
    sin propuestas no publica aceptacion (y la quita si la tenia); sin capa, nada."""
    reg, p = _prom(registro, monkeypatch, 512)
    base = {"rango": 0, "config": CONFIG, "memoria": resumen_ejemplo()}
    ver, ac = "vllm:q4_vivo_capa_version", "vllm:q4_vivo_capa_aceptacion"

    def series():
        texto = generate_latest(reg).decode()
        return sorted(ln.rsplit(" ", 1)[0] for ln in texto.splitlines()
                      if ln.startswith("vllm:q4_vivo_capa_"))

    p.actualizar(base | {"capa": None})
    assert series() == []
    p.actualizar(base | {"capa": {"actual": {"version": 0, "aceptacion": None},
                                  "anterior": None}})
    assert series() == [f'{ver}{{rol="actual"}}']
    assert valor(reg, ver, rol="actual") == 0
    p.actualizar(base | {"capa": {"actual": {"version": 0, "aceptacion": 0.25},
                                  "anterior": None}})
    assert valor(reg, ac, rol="actual") == 0.25
    assert valor(reg, ver, rol="anterior") is None
    p.actualizar(base | {"capa": {"actual": {"version": 3, "aceptacion": None},
                                  "anterior": {"version": 0, "aceptacion": 0.25}}})
    assert series() == sorted([f'{ac}{{rol="anterior"}}', f'{ver}{{rol="actual"}}',
                               f'{ver}{{rol="anterior"}}'])
    assert valor(reg, ver, rol="actual") == 3
    assert valor(reg, ac, rol="anterior") == 0.25
    p.actualizar(base | {"capa": {"actual": {"version": 3, "aceptacion": 0.5},
                                  "anterior": {"version": 0, "aceptacion": 0.25}}})
    assert valor(reg, ac, rol="actual") == 0.5
    fila("memoria metricas capa version y aceptacion ok")


def test_capa_historia(registro, monkeypatch):
    """``vllm:q4_vivo_capa_historia{version, dato}`` desde ``capa.historia``: un
    dato ausente o no finito no sale; la version que deja la lista pierde todas
    sus series."""
    reg, p = _prom(registro, monkeypatch, 512)
    base = {"rango": 0, "config": CONFIG, "memoria": resumen_ejemplo()}
    h = "vllm:q4_vivo_capa_historia"
    v0 = {"version": 0, "orden": 1, "cargada_s": 100.0, "contra": None,
          "prueba_nueva": None, "aceptadas": 50, "propuestas": 80}
    v2 = {"version": 2, "orden": 0, "cargada_s": 200.0, "contra": 0,
          "prueba_nueva": 0.75, "prueba_servida": 0.7, "prueba_inferior": 0.01,
          "prueba_superior": float("inf"), "prueba_pedidos": 6,
          "prueba_posiciones": 900, "aceptadas": 5, "propuestas": 7}
    p.actualizar(base | {"capa": {"actual": {"version": 2, "aceptacion": None},
                                  "anterior": None, "historia": [v2, v0]}})
    assert valor(reg, h, version="2", dato="prueba_inferior") == 0.01
    assert valor(reg, h, version="2", dato="contra") == 0
    assert valor(reg, h, version="2", dato="prueba_superior") is None
    assert valor(reg, h, version="0", dato="propuestas") == 80
    assert valor(reg, h, version="0", dato="contra") is None
    p.actualizar(base | {"capa": {"actual": {"version": 2, "aceptacion": None},
                                  "anterior": None, "historia": [v2]}})
    assert valor(reg, h, version="0", dato="orden") is None
    assert 'version="0"' not in generate_latest(reg).decode()
    assert valor(reg, h, version="2", dato="orden") == 0
    fila("memoria metricas capa historia ok")


def test_capa_datos_y_avance(registro, monkeypatch):
    """``vllm:q4_vivo_capa_datos{tramo}`` desde ``capa.datos``; ``_avance``: el
    informe del entrenador (validado, solo en la API), que deja de salir a los
    ``AVANCE_VIGENCIA_S`` sin informe."""
    reg, p = _prom(registro, monkeypatch, 512)
    datos = {"pensamiento": 7, "respuesta": 0, "herramienta": 30}
    p.actualizar({"rango": 0, "config": CONFIG, "memoria": resumen_ejemplo(),
                  "capa": {"actual": {"version": 0, "aceptacion": None},
                           "anterior": None, "datos": datos}})
    for t, n in datos.items():
        assert valor(reg, "vllm:q4_vivo_capa_datos", tramo=t) == n
    av = "vllm:q4_vivo_capa_avance"
    assert valor(reg, av) is None                       # nadie informo
    ahora = [100.0]
    p.avance._reloj = lambda: ahora[0]
    r = mm.informar_entrenador({"entrenador": {"nuevas": 1000, "cada": 4000}})
    assert r["avance"] == 0.25 and valor(reg, av) == 0.25
    mm.informar_entrenador({"entrenador": {"nuevas": 9000, "cada": 4000}})
    assert valor(reg, av) == 1.0
    ahora[0] += mm.AVANCE_VIGENCIA_S + 1
    assert valor(reg, av) is None                       # vencido: no sale
    for malo in ({"entrenador": {"nuevas": -1, "cada": 4}},
                 {"entrenador": {"nuevas": 1, "cada": 0}},
                 {"entrenador": {"nuevas": 1.5, "cada": 4}},
                 {"entrenador": {"nuevas": 1}},
                 {"entrenador": {"nuevas": 1, "cada": 4}, "accion": "usar"}):
        with pytest.raises(ValueError):
            mm.informar_entrenador(malo)
    fila("memoria metricas capa datos y avance ok")


def test_capa_del_worker(monkeypatch):
    """``del_worker`` lleva ``Corrector.capa_metricas`` (None sin capa)."""
    from vllm.idiotsavant.vivo import control

    capa = {"actual": {"version": 2, "aceptacion": 0.4}, "anterior": None}

    class Mem:
        N = 64

        def resumen(self):
            return {}

        def foto(self):
            return {}

    class Corr:
        def capa_metricas(self):
            return capa

    class V:
        rango, principal, mem, corr = 0, True, Mem(), Corr()

    monkeypatch.setattr(control, "de", lambda runner: V())
    assert mm.del_worker(object())["capa"] == capa
    V.corr = None
    assert mm.del_worker(object())["capa"] is None
    fila("memoria metricas capa del worker ok")


def test_apagada(registro, monkeypatch):
    reg, p = _prom(registro, monkeypatch, 0)
    p.actualizar({"rango": 0, "memoria": resumen_ejemplo()})
    p.fallo()
    texto = generate_latest(reg).decode()
    nombres = {ln.split("{")[0].split(" ")[0] for ln in texto.splitlines()
               if ln and not ln.startswith("#")}
    assert nombres == {"vllm:q4_vivo_memoria_tope"}
    assert valor(reg, "vllm:q4_vivo_memoria_tope") == 0

    async def probar():
        return mm.arrancar(object())

    assert asyncio.run(probar()) is None
    fila("memoria metricas apagada ok")


def test_lectura_por_rpc(registro, monkeypatch):
    reg, p = _prom(registro, monkeypatch, 512)

    class Cliente:
        def __init__(self, falla: bool):
            self.falla, self.llamadas = falla, []

        async def collective_rpc(self, metodo, timeout=None, args=(), kwargs=None):
            self.llamadas.append((metodo, args))
            if self.falla:
                raise RuntimeError("engine caido")
            return [{"rango": 0, "config": CONFIG, "memoria": resumen_ejemplo()},
                    {"rango": 1}]

    ok = Cliente(False)
    asyncio.run(mm.leer_una_vez(ok, p))
    assert ok.llamadas == [("vivo_orden", ({"tipo": mm.TIPO_ORDEN},))]
    assert valor(reg, "vllm:q4_vivo_memoria_lectura_ok") == 1
    asyncio.run(mm.leer_una_vez(Cliente(True), p))
    assert valor(reg, "vllm:q4_vivo_memoria_lectura_ok") == 0
    assert valor(reg, "vllm:q4_vivo_memoria_pedidos_total", grupo="vivo") == 5

    class Api1:
        class vllm_config:  # noqa: N801
            class parallel_config:  # noqa: N801
                _api_process_rank = 1

    async def arrancar(cliente):
        t = mm.arrancar(cliente)
        if t is not None:
            t.cancel()
        return t

    assert asyncio.run(arrancar(Api1())) is None
    monkeypatch.setattr(mm, "_tarea", None)
    assert asyncio.run(arrancar(ok)) is not None
    fila("memoria metricas lectura por rpc ok")


def test_resumen_de_memoria_real(registro, monkeypatch):
    from vllm.idiotsavant.vivo import memoria

    reg, p = _prom(registro, monkeypatch, 64)
    m = memoria.Memoria(4, 3, 64, torch.device("cpu"))
    p.actualizar({"rango": 0, "N": m.N, "config": m.foto(), "memoria": m.resumen()})
    assert valor(reg, "vllm:q4_vivo_memoria_lectura_ok") == 1
    assert valor(reg, "vllm:q4_vivo_memoria_n", tramo="respuesta") == 64
    assert valor(reg, "vllm:q4_vivo_memoria_tokens_total", grupo="vivo",
                 tramo="respuesta", clase="aceptada", cuenta="emitidas") == 0
    assert valor(reg, "vllm:q4_vivo_memoria_abiertos", grupo="vivo") == 0
    fila("memoria metricas resumen real ok")
