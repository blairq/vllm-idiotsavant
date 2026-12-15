# SPDX-License-Identifier: Apache-2.0
"""Borrador vivo (A1), prueba general de CPU: tanda ``vivo`` del panel.

    lanzar_q4.py pruebas --tanda vivo --cpu --fondo

Que garantiza:

* el paquete ``vllm/idiotsavant/vivo`` y los archivos tocados importan, y el ``vllm``
  importado es el de este arbol (fila ``vivo arbol``);
* apagado (sin ``VLLM_Q4_VIVO``) no se instala nada, y cada llamada a ``_vivo.`` en
  los archivos de vLLM esta detras de ``_vivo.ACTIVO`` o ``envs.VLLM_Q4_VIVO``
  (revision del codigo fuente con ``ast``);
* la maquina de tramos con secuencias de ejemplo, y la version de torch igual a la
  del host;
* ida y vuelta del formato de la corrida con datos sinteticos: el estado del worker
  (``control.Vivo``) en CPU con un borrador falso une propuestas y verificaciones,
  escribe ``pasos/`` y ``ficha.json``, y lo leido con ``np.load`` es lo que entro;
  ``pedidos.jsonl``, ``serie/`` y ``eventos.jsonl``; descartes contados;
* ``VivoStats`` por msgspec (el camino del planificador a la API) y las metricas de
  la seccion 3 con sus nombres; las rutas ``/vivo/estado`` y ``/vivo/captura`` con
  la clave.

No prueba la placa: las copias dentro del grafo CUDA y la memoria fijada con eventos
se prueban en el engine de prueba (BORRADOR_VIVO.md, seccion 6).
"""

import ast
import functools
import json
import os
import pathlib
import subprocess
import sys
import time
import types

import numpy as np
import pytest
import torch

RAIZ = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "tools" / "idiotsavant" / "qwen4"))

PENSAR, CIERRA, ABRE_H, CIERRA_H = 248068, 248069, 248058, 248059


def fila(texto: str) -> None:
    print(f"\nfila {texto}", flush=True)


@pytest.fixture
def vivo_env(tmp_path, monkeypatch):
    monkeypatch.setenv("VLLM_Q4_VIVO", "1")
    monkeypatch.setenv("VLLM_Q4_VIVO_DIR", str(tmp_path / "corridas"))
    monkeypatch.setenv("VLLM_Q4_VIVO_CONTROL", "50")
    monkeypatch.delenv("VLLM_Q4_VIVO_CAPTURA", raising=False)
    monkeypatch.delenv("VLLM_Q4_VIVO_CORRIDA", raising=False)
    from vllm.idiotsavant.vivo import control, corrida, metricas

    # el cierre al salir del proceso escribiria la ficha fuera de tmp_path
    monkeypatch.setattr(control.atexit, "register", lambda f: f)
    monkeypatch.setattr(corrida, "_registro", None)
    monkeypatch.setattr(metricas, "_prom", None)
    yield tmp_path
    if corrida._registro is not None:
        corrida._registro.parar()


# --- importa y es este arbol --------------------------------------------------------


def test_importa_y_es_este_arbol():
    import vllm
    from vllm.idiotsavant.vivo import (  # noqa: F401
        captura, control, corrida, metricas, opciones, rutas, tramo)
    from vllm.v1.core.sched import scheduler  # noqa: F401
    from vllm.v1.metrics import loggers  # noqa: F401
    from vllm.v1.worker.gpu import model_runner  # noqa: F401
    from vllm.v1.worker.gpu.spec_decode.dflash2 import speculator  # noqa: F401
    from vllm.entrypoints.launchers.api_server import routers  # noqa: F401
    from vllm.entrypoints.openai.chat_completion import serving  # noqa: F401
    from vllm.v1.worker import gpu_worker  # noqa: F401

    donde = pathlib.Path(vllm.__file__).resolve().parent
    fila(f"vivo arbol {'ok ' if donde == RAIZ / 'vllm' else 'MAL'} vllm de {donde}")
    assert donde == RAIZ / "vllm"
    assert hasattr(gpu_worker.Worker, "vivo_orden")


# --- apagado no instala nada ---------------------------------------------------------

# archivo de vLLM -> expresiones que valen como guarda de una llamada a _vivo
GUARDAS = {
    "vllm/v1/worker/gpu/model_runner.py": ("_vivo.ACTIVO",),
    "vllm/v1/worker/gpu/spec_decode/dflash2/speculator.py": ("_vivo.ACTIVO",),
}
# archivos donde lo del borrador vivo entra solo por un import dentro de la guarda
GUARDA_ENVS = {
    # vivo_prom solo existe con VLLM_Q4_VIVO=1 (PrometheusStatLogger.__init__)
    "vllm/v1/metrics/loggers.py": ("VLLM_Q4_VIVO", "self.vivo_prom is not None"),
    "vllm/entrypoints/launchers/api_server/routers.py": ("VLLM_Q4_VIVO",),
    "vllm/entrypoints/openai/chat_completion/serving.py": ("VLLM_Q4_VIVO",),
    "vllm/idiotsavant/plugins_arranque.py": ("VLLM_Q4_VIVO",),
}


def _llamadas_sin_guarda(arbol: ast.AST, nombre: str, guardas) -> list[int]:
    malas: list[int] = []

    def visitar(n: ast.AST, guardado: bool) -> None:
        if isinstance(n, ast.If) and ast.unparse(n.test) in guardas:
            for h in n.body:
                visitar(h, True)
            for h in n.orelse:
                visitar(h, guardado)
            return
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                and isinstance(n.func.value, ast.Name)
                and n.func.value.id == nombre and not guardado):
            malas.append(n.lineno)
        for h in ast.iter_child_nodes(n):
            visitar(h, guardado)

    visitar(arbol, False)
    return malas


def test_apagado_no_registra_nada(monkeypatch):
    monkeypatch.delenv("VLLM_Q4_VIVO", raising=False)
    from vllm import envs
    from vllm.idiotsavant.vivo import control, metricas, opciones

    assert envs.VLLM_Q4_VIVO is False and opciones.activo() is False
    assert control.ACTIVO is False and control.actual() is None
    assert metricas.prom() is None
    for rel, guardas in GUARDAS.items():
        arbol = ast.parse((RAIZ / rel).read_text())
        malas = _llamadas_sin_guarda(arbol, "_vivo", guardas)
        assert not malas, f"{rel}: llamadas a _vivo sin guarda en {malas}"
    for rel, vars_ in GUARDA_ENVS.items():
        texto = (RAIZ / rel).read_text()
        arbol = ast.parse(texto)
        # cada import de vllm.idiotsavant.vivo cuelga de un if con la variable
        padres = {h: p for p in ast.walk(arbol) for h in ast.iter_child_nodes(p)}
        imports = [n for n in ast.walk(arbol) if isinstance(n, ast.ImportFrom)
                   and (n.module or "").startswith("vllm.idiotsavant.vivo")]
        assert imports, rel
        for n in imports:
            p, ok = padres.get(n), False
            while p is not None:
                if isinstance(p, ast.If) and any(
                        x in ast.unparse(p.test) for x in vars_):
                    ok = True
                    break
                p = padres.get(p)
            assert ok, f"{rel}:{n.lineno} importa el borrador vivo sin guarda"
    # la huella de compilacion no cambia sin las variables
    for v in ("VLLM_Q4_VIVO", "VLLM_Q4_VIVO_DIR", "VLLM_Q4_VIVO_CAPTURA",
              "VLLM_Q4_VIVO_CONTROL"):
        monkeypatch.delenv(v, raising=False)
    assert not any(k.startswith("VLLM_Q4_VIVO") for k in envs.compile_factors())
    fila(f"vivo apagado ok  sin instalar; {len(GUARDAS)} archivos con _vivo y "
         f"{len(GUARDA_ENVS)} con import, todos detras de la guarda")


# --- tramos --------------------------------------------------------------------------


def test_tramos_con_secuencias():
    from vllm.idiotsavant.vivo import tramo
    from vllm.idiotsavant.vivo.opciones import HERRAMIENTA, PENSAMIENTO, RESPUESTA

    assert tramo.inicial([1, 2, PENSAR]) == PENSAMIENTO
    assert tramo.inicial([PENSAR, 5, CIERRA, 7]) == RESPUESTA
    assert tramo.inicial([CIERRA, 5, PENSAR, 9]) == PENSAMIENTO
    assert tramo.inicial([1, 2, 3]) == RESPUESTA
    assert tramo.inicial([]) == RESPUESTA
    casos = [
        (PENSAMIENTO, [10, 11, CIERRA, 12], RESPUESTA),
        (RESPUESTA, [ABRE_H, 1, 2], HERRAMIENTA),
        (HERRAMIENTA, [3, CIERRA_H, 4], RESPUESTA),
        (RESPUESTA, [PENSAR], PENSAMIENTO),
        (PENSAMIENTO, [CIERRA, ABRE_H], HERRAMIENTA),   # gana la ultima
        (HERRAMIENTA, [CIERRA_H, PENSAR, CIERRA], RESPUESTA),
        (PENSAMIENTO, [1, 2, 3], PENSAMIENTO),
    ]
    for antes, toks, despues in casos:
        assert tramo.transicion(antes, toks) == despues, (antes, toks)
    # un pedido que vuelve de un desalojo: prompt con <think> y lo generado
    assert tramo.al_entrar([1, PENSAR, 5, CIERRA, ABRE_H], 2) == HERRAMIENTA
    # torch == host, con filas cortadas por num_sampled y filas sin pedido (-1)
    g = torch.Generator().manual_seed(0)
    vocab = torch.tensor([1, 2, 3, PENSAR, CIERRA, ABRE_H, CIERRA_H])
    n_slots, filas_ = 6, 5
    for _ in range(200):
        tr = torch.randint(0, 3, (n_slots + 1,), generator=g, dtype=torch.int32)
        idx = torch.randperm(n_slots, generator=g)[:filas_].to(torch.int32)
        idx[torch.randint(0, filas_, (1,), generator=g)] = -1
        smp = vocab[torch.randint(0, len(vocab), (filas_, 6), generator=g)]
        ns = torch.randint(0, 7, (filas_,), generator=g, dtype=torch.int32)
        esperado = tr.clone()
        for i in range(filas_):
            if idx[i] >= 0:
                esperado[idx[i]] = tramo.transicion(int(tr[idx[i]]),
                                                    smp[i, :ns[i]].tolist())
        real = tr.clone()
        tramo.actualizar(real, idx, smp, ns)
        assert torch.equal(real[:n_slots], esperado[:n_slots])
    fila("vivo tramos ok  7 transiciones, 5 estados iniciales y 200 lotes al azar "
         "iguales en torch y en el host")


# --- ida y vuelta de la corrida ------------------------------------------------


def _borrador_falso(max_reqs=4, oculto=8, max_tokens=64, p=5):
    from vllm.idiotsavant.vivo import control

    spec = types.SimpleNamespace(
        max_num_reqs=max_reqs, num_speculative_steps=p, selector_top_k=16,
        hidden_size=oculto, device=torch.device("cpu"), max_num_tokens=max_tokens,
        _selector_scores=torch.zeros(max_reqs, p, 16),
        draft_tokens=torch.zeros(max_reqs, p, dtype=torch.int64),
        hidden_states=torch.zeros(max_tokens, oculto, dtype=torch.bfloat16))
    control.preparar_borrador(spec)
    return spec


def _lote(req_ids, idx, draft, computados, por_req):
    n = len(req_ids)
    qsl = np.concatenate([[0], np.cumsum(por_req)]).astype(np.int32)
    cu = np.concatenate([[0], np.cumsum(np.asarray(draft) + 1)]).astype(np.int32)
    return types.SimpleNamespace(
        num_reqs=n, req_ids=list(req_ids),
        idx_mapping=torch.tensor(idx, dtype=torch.int32),
        idx_mapping_np=np.asarray(idx, np.int32),
        num_draft_tokens_per_req=np.asarray(draft, np.int32),
        cu_num_logits_np=cu, query_start_loc_np=qsl,
        num_computed_tokens_np=np.asarray(computados, np.int32),
        num_tokens=int(qsl[-1]))


def _proponer(v, spec, ib, g, vivos):
    """Llena los buffers como lo haria el grafo y llama al enganche."""
    from vllm.idiotsavant.vivo import control

    n, p = ib.num_reqs, spec.num_speculative_steps
    h = torch.randn(n, p, spec.hidden_size, generator=g).to(torch.bfloat16)
    cand = torch.randint(0, 1000, (n * p, 16), generator=g)
    un = torch.randn(n * p, 16, generator=g)
    pares = torch.randn(n * p, 16, 16, generator=g)
    control.copiar_estado(spec, h, n)
    control.copiar_puntajes(spec, cand, un, pares, n)
    spec._selector_scores[:n] = torch.randn(n, p, 16, generator=g)
    spec.draft_tokens[:n] = torch.randint(0, 1000, (n, p), generator=g)
    spec.hidden_states[:ib.num_tokens] = torch.randn(
        ib.num_tokens, spec.hidden_size, generator=g).to(torch.bfloat16)
    v.propuesto(ib, vivos)
    return {"h5": h.view(torch.int16).numpy().copy(),
            "cand": cand.view(n, p, 16).numpy().astype(np.int32),
            "unario": un.view(n, p, 16).to(torch.float16).numpy(),
            "pares": pares.view(n, p, 16, 16).to(torch.float16).numpy(),
            "punt": spec._selector_scores[:n].numpy().copy(),
            "borr": spec.draft_tokens[:n].numpy().astype(np.int32),
            "fc": spec.hidden_states[:ib.num_tokens].view(torch.int16).numpy().copy()}


def _sp(**extra):
    return types.SimpleNamespace(temperature=0.6, top_k=20, top_p=0.95, min_p=0.0,
                                 repetition_penalty=1.05, frequency_penalty=0.0,
                                 presence_penalty=1.5, extra_args=extra or None)


@pytest.mark.parametrize("P", [5, 7])
def test_ida_y_vuelta_de_la_corrida(vivo_env, P):
    from vllm.idiotsavant.vivo import captura, control, corrida, opciones
    from vllm.idiotsavant.vivo.metricas import NG, NP

    g = torch.Generator().manual_seed(1)
    spec = _borrador_falso(p=P)
    v = control.Vivo(4, torch.device("cpu"), 0, spec, None)
    assert v.P == P
    carpeta = corrida.carpeta(crear=False)
    assert carpeta.parent == vivo_env / "corridas"
    v.captura("iniciar", 2)
    escritor = v.escritor
    A, B = "chatcmpl-aaa-0123abcd", "chatcmpl-bbb-89abcdef"
    vivos = {A: 0, B: 2}
    v.agregar(0, A, [1, 2, PENSAR], 3, _sp(**{opciones.CLAVE_PEDIDO: 7}))
    v.agregar(2, B, [1, 2, 3], 3, _sp())
    ga = opciones.grupo("chatcmpl-aaa", 50)
    gb = opciones.grupo("chatcmpl-bbb", 50)
    # paso 1: final del prefill de los dos (sin borradores) y propuesta
    ib1 = _lote([A, B], [0, 2], [0, 0], [0, 0], [3, 3])
    v.verificado(ib1, torch.tensor([[11], [21]]), torch.tensor([1, 1]), vivos)
    p1 = _proponer(v, spec, ib1, g, vivos)
    # paso 2: verifica P de cada uno; A acepta 2 (y cierra el pensamiento), B todos
    V = P + 1
    ib2 = _lote([A, B], [0, 2], [P, P], [3, 3], [V, V])
    logits2 = torch.randn(2 * V, 40, generator=g)
    v.logits(logits2)
    emit_a = [12, CIERRA, 13] + [-1] * (V - 3)
    emit_b = [22, 23, ABRE_H] + list(range(24, 24 + V - 3))
    smp2 = torch.tensor([emit_a, emit_b])
    v.verificado(ib2, smp2, torch.tensor([3, V]), vivos)
    p2 = _proponer(v, spec, ib2, g, vivos)
    # paso 3: B termino (su propuesta del paso 2 queda cortada); A rechaza todo
    del vivos[B]
    v.quitar(B)
    ib3 = _lote([A], [0], [P], [6], [V])
    logits3 = torch.randn(V, 40, generator=g)
    v.logits(logits3)
    v.verificado(ib3, torch.tensor([[14] + [-1] * P]), torch.tensor([1]), vivos)
    p3 = _proponer(v, spec, ib3, g, vivos)
    assert v.tramo_req[0].item() == 1 and v.tramo_req[2].item() == 2
    est = v.estadisticas()
    v.captura("parar")
    # cierre: 2 + 2 + 1 propuestas copiadas; B del paso 2 cortada al terminar, A
    # del paso 3 cortada al parar; 3 unidas; ninguna verificacion sin propuesta
    c = v.estado()["cierre"]
    assert c["cierra"], c
    assert (c["lanzadas"], c["recibidas"], c["unidas"], c["cortado"]) == (5, 5, 3, 2)
    escritor._hilo.join(10)
    assert not escritor._hilo.is_alive() and escritor.error is None

    pasos = sorted((carpeta / "pasos").iterdir())
    assert [p.name for p in pasos] == ["000000"], pasos
    a = {f.stem: np.load(f) for f in pasos[0].glob("*.npy")}
    assert set(a) == {"meta", "h5", "cand", "unario", "pares", "punt", "borr", "emit",
                      "obj_ids", "obj_logits", "fc", "fc_idx"}
    m = a["meta"]
    assert m.dtype == captura.meta(P) and len(m) == 3
    assert all(a[k].shape[0] == 3 for k in a if not k.startswith("fc"))
    assert a["h5"].shape[1:] == (P, 8) and a["pares"].shape[1:] == (P, 16, 16)
    assert a["emit"].shape[1:] == (V,) and a["obj_ids"].shape[1:] == (V, 16)
    # filas en orden: A y B del paso 1 (verificadas en el 2) y A del paso 2 (en el 3)
    assert list(m["pedido"]) == [7, -1, 7]
    assert list(m["tramo"]) == [0, 1, 1] and list(m["grupo"]) == [ga, gb, ga]
    assert list(m["n_prop"]) == [P, P, P] and list(m["n_acept"]) == [2, P, 0]
    assert list(m["n_emit"]) == [3, V, 1]
    assert list(m["paso"]) == [1, 1, 2] and (np.diff(m["t_ns"]) >= 0).all()
    assert np.allclose(m["temp"], 0.6) and list(m["top_k"]) == [20, 20, 20]
    assert np.allclose(m["rep"], 1.05) and np.allclose(m["pres"], 1.5)
    assert list(m["ranura"]) == [0, 0, 0] and np.all(m["alfa"] == 0)
    assert np.all(m["tau"] == 1) and m["tau"].shape == (3, P)
    for k in ("h5", "cand", "unario", "pares", "punt", "borr"):
        assert np.array_equal(a[k][0], p1[k][0]), k
        assert np.array_equal(a[k][1], p1[k][1]), k
        assert np.array_equal(a[k][2], p2[k][0]), k
    assert a["emit"][0].tolist() == emit_a
    assert a["emit"][1].tolist() == emit_b
    assert a["emit"][2].tolist() == [14] + [-1] * P
    top2 = torch.topk(logits2, 16, dim=-1)
    assert np.array_equal(a["obj_ids"][0], top2.indices[:V].numpy())
    assert np.array_equal(a["obj_ids"][1], top2.indices[V:].numpy())
    assert np.allclose(a["obj_logits"][1], top2.values[V:].numpy())
    top3 = torch.topk(logits3, 16, dim=-1)
    assert np.array_equal(a["obj_logits"][2], top3.values.numpy())
    # nivel 2: paso 1 todas las filas (sin borradores: 3 + 3); paso 2 las que
    # quedaron (3 de A, V de B); paso 3 una de A
    fc_esperado = np.concatenate([p1["fc"], p2["fc"][0:3], p2["fc"][V:2 * V],
                                  p3["fc"][0:1]])
    assert a["fc"].shape[0] == a["fc_idx"].shape[0] == 10 + V
    assert np.array_equal(a["fc"], fc_esperado)
    assert a["fc_idx"].tolist() == (
        [[7, 0], [7, 1], [7, 2], [-1, 0], [-1, 1], [-1, 2], [7, 3], [7, 4], [7, 5]]
        + [[-1, k] for k in range(3, 3 + V)] + [[7, 6]])
    # metricas: paso 2 (A en pensamiento, B en respuesta) y paso 3 (A en respuesta)
    assert est is not None
    assert est.pasos[0 * NG + ga] == 1 and est.propuestos[0 * NG + ga] == P
    assert est.aceptados[0 * NG + ga] == 2
    assert est.aceptados[1 * NG + gb] >= P
    assert est.aceptados_pos[(0 * NG + ga) * NP + 1] == 1
    assert est.aceptados_pos[(0 * NG + ga) * NP + 2] == 0
    assert est.aceptados_pos[(1 * NG + gb) * NP + P - 1] == 1
    assert sum(est.aceptados_pos[(1 * NG + gb) * NP + P:(1 * NG + gb + 1) * NP]) == 0
    assert est.tokens == [1 + 3, 1 + V + 1, 0]
    # descartes: B del paso 2 (cortado) y A del paso 3 (parada)
    _, _, d = escritor.tomar_cuentas()
    d2 = v.estadisticas()
    descartes = dict(d)
    if d2 is not None:
        for k, x in d2.captura_descartes.items():
            descartes[k] = descartes.get(k, 0) + x
    for k, x in est.captura_descartes.items():
        descartes[k] = descartes.get(k, 0) + x
    assert descartes.get("cortado") == 2, descartes
    ficha = json.loads((carpeta / "ficha.json").read_text())
    assert ficha["formato"] == 1 and ficha["posiciones"] == P
    assert ficha["candidatos"] == 16
    assert ficha["arreglos"]["pares"] == {"fila": [P, 16, 16], "dtype": "<f2"}
    assert ficha["arreglos"]["emit"] == {"fila": [V], "dtype": "<i4"}
    assert ficha["capturas"][0]["nivel"] == 2 and ficha["capturas"][0]["fin"]
    assert np.dtype([tuple(x) if len(x) == 2 else (x[0], x[1], tuple(x[2]))
                     for x in ficha["meta"]]) == captura.meta(P)
    fila(f"vivo corrida ok  P={P}: 3 pasos unidos y releidos (h5, cand, unario, "
         f"pares, punt, borr, emit, obj), {10 + V} filas de fc, 2 cortados; meta "
         f"{len(captura.meta(P))} campos; ficha releida con posiciones {P}")


def test_fragmentos_cola_y_npy(tmp_path):
    from vllm.idiotsavant.vivo import captura

    e = captura.Escritor(tmp_path, 4, 5, cola_max=6, pasos=3, segundos=3600,
                         min_libre_gb=0)
    filas = []
    for i in range(7):
        prop = {"h5": np.full((5, 4), i, np.int16),
                "cand": np.full((5, 16), i, np.int32),
                "unario": np.zeros((5, 16), np.float16),
                "pares": np.zeros((5, 16, 16), np.float16),
                "punt": np.zeros((5, 16), np.float32), "borr": np.full(5, i, np.int32),
                "t_ns": i, "paso": i, "pedido": i, "tramo": 1, "grupo": 0, "ranura": 0,
                "alfa": 0.0, "tau": np.ones(5), "temp": 1.0, "top_k": -1,
                "top_p": 1.0, "min_p": 0.0, "rep": 1.0, "frec": 0.0, "pres": 0.0}
        filas.append(captura.unir(prop, 5, 2, np.array([1, 2]),
                                  np.zeros((6, 16), np.int32),
                                  np.zeros((6, 16), np.float32)))
    for f in filas[:6]:
        e.poner(f, 1)
    e.parar(10)
    assert not e._hilo.is_alive()
    frags = sorted(p.name for p in (tmp_path / "pasos").iterdir())
    assert frags == ["000000", "000001"], frags
    pasos = [np.load(tmp_path / "pasos" / x / "meta.npy", mmap_mode="r")
             for x in frags]
    assert [len(p) for p in pasos] == [3, 3]
    assert list(pasos[1]["pedido"]) == [3, 4, 5]
    assert np.load(tmp_path / "pasos" / "000001" / "h5.npy")[2, 0, 0] == 5
    # cola llena: se descarta y se cuenta, sin bloquear
    e2 = captura.Escritor(tmp_path / "otra", 4, 5, cola_max=1, pasos=10,
                          min_libre_gb=0)
    with e2._candado:
        e2._en_cola = 1   # como si una fila esperara
    assert e2.poner(filas[6], 1) is False
    with e2._candado:
        e2._en_cola = 0
    e2.parar(10)
    _, _, d = e2.tomar_cuentas()
    assert d == {"cola": 1}
    # disco: con un minimo imposible, descarta
    e3 = captura.Escritor(tmp_path / "lleno", 4, 5, min_libre_gb=1e12)
    e3.poner(filas[0], 1)
    e3.parar(10)
    assert e3.tomar_cuentas()[2] == {"disco": 1}
    # npy de a pedazos con cabecera fija: lo lee numpy entero y por mmap
    n = captura.NpyCreciente(tmp_path / "x.npy", np.dtype("<f2"), (3, 2))
    n.agregar(np.ones((2, 3, 2)))
    n.agregar(np.zeros((1, 3, 2)))
    n.cerrar()
    x = np.load(tmp_path / "x.npy", mmap_mode="r")
    assert x.shape == (3, 3, 2) and x.dtype == np.float16 and x[:2].sum() == 12
    # parar e iniciar seguido: el escritor viejo todavia abre su fragmento con lo
    # que le quedo en la cola y el nuevo no puede repetir el numero
    base = tmp_path / "seguido"
    viejo = captura.Escritor(base, 4, 5, pasos=10, segundos=3600, min_libre_gb=0)
    nuevo = captura.Escritor(base, 4, 5, pasos=10, segundos=3600, min_libre_gb=0)
    nuevo.poner(filas[0], 1)
    viejo.poner(filas[1], 1)
    viejo.parar(10)
    nuevo.parar(10)
    assert viejo.error is None and nuevo.error is None, (viejo.error, nuevo.error)
    assert sorted(p.name for p in (base / "pasos").iterdir()) == ["000000", "000001"]
    # corte abrupto: el .parcial queda con la cabecera al dia (cada CABECERA_CADA)
    # y recuperar_parcial lo recorta a filas completas y lo cierra
    frag = captura.Fragmento(tmp_path / "corte", 0, captura.formas(4, 5))
    frag.agregar(captura.juntar(filas[:2]))
    frag.al_dia()
    frag.agregar(captura.juntar(filas[2:3]))
    for f in frag.archivos.values():
        f._f.flush()
    with (frag.carpeta / "h5.npy").open("ab") as f:
        f.write(b"\x00" * 7)  # una fila a medio escribir
    assert np.load(frag.carpeta / "meta.npy", mmap_mode="r").shape[0] == 2
    final = captura.recuperar_parcial(frag.carpeta)
    assert final.name == "000000"
    rec = {p.stem: np.load(p) for p in final.glob("*.npy")}
    assert {k: v.shape[0] for k, v in rec.items()} == {k: 3 for k in rec}
    assert list(rec["meta"]["pedido"]) == [0, 1, 2]
    fila("vivo fragmentos ok  3 + 3 filas en 2 fragmentos renombrados, cola llena y "
         "disco descartan y cuentan, npy por mmap, sin numeros repetidos al parar e "
         "iniciar seguido, .parcial legible y recuperado")


def test_planificacion_asincrona_tira_el_paso_en_vuelo(vivo_env):
    """Con planificacion asincrona el paso que estaba en vuelo cuando el pedido
    termino no lo cuenta el planificador (vllm:spec_decode_*): tampoco aca."""
    from vllm.idiotsavant.vivo import control

    cfg = types.SimpleNamespace(
        scheduler_config=types.SimpleNamespace(async_scheduling=True),
        speculative_config=types.SimpleNamespace(num_speculative_tokens=5))
    v = control.Vivo(4, torch.device("cpu"), 0, None, cfg)
    assert v.asincrono
    A = "chatcmpl-aaa-0123abcd"
    v.agregar(0, A, [1, 2, 3], 3, _sp())
    vivos = {A: 0}
    for k in range(3):  # tres pasos con 5 propuestos y 2 aceptados
        ib = _lote([A], [0], [5], [3 + 3 * k], [6])
        v.verificado(ib, torch.tensor([[5, 6, 7, -1, -1, -1]]), torch.tensor([3]),
                     vivos)
    v.quitar(A)   # llega al empezar el paso 4: el paso 3 estaba en vuelo
    est = v.estadisticas()
    assert sum(est.pasos) == 2 and sum(est.propuestos) == 10
    assert sum(est.aceptados) == 4 and v.tirados == 1
    # un paso sin tokens muestreados no es una verificacion: el planificador no lo
    # cuenta (update_from_output pide generated_token_ids) y aca tampoco
    s = control.Vivo(4, torch.device("cpu"), 0, None, types.SimpleNamespace(
        speculative_config=types.SimpleNamespace(num_speculative_tokens=5)))
    s.agregar(0, A, [1, 2, 3], 3, _sp())
    s.verificado(_lote([A], [0], [5], [3], [6]),
                 torch.tensor([[-1, -1, -1, -1, -1, -1]]), torch.tensor([0]), vivos)
    e2 = s.estadisticas()
    assert (e2 is None or sum(e2.pasos) == 0) and s.sin_muestra == 1
    fila("vivo asincrono ok  el paso en vuelo al terminar el pedido no se cuenta; "
         "un paso sin tokens muestreados tampoco")


def test_registro_de_la_api(vivo_env):
    from vllm.idiotsavant.vivo import corrida, opciones

    r = corrida.registro_api()
    i = r.entrada("chatcmpl-x1", "build", "high")
    j = r.entrada("chatcmpl-x2", None, None)
    assert (i, j) == (0, 1)
    fin = types.SimpleNamespace(request_id="chatcmpl-x1", finish_reason="stop",
                                num_prompt_tokens=100, num_generation_tokens=20,
                                e2e_latency=1.5)
    sin = types.SimpleNamespace(request_id="cmpl-otra", finish_reason="length",
                                num_prompt_tokens=5, num_generation_tokens=16,
                                e2e_latency=0.5)
    r.terminados([fin, sin])
    r.evento("api", "captura", {"nivel": 0}, {"nivel": 1}, "prueba", [{"rango": 0}])
    r.fila_serie({"pasos{tramo=pensamiento,grupo=vivo}": 3}, t=0.0)
    c = corrida.carpeta(crear=False)
    pedidos = [json.loads(x) for x in (c / "pedidos.jsonl").read_text().splitlines()]
    assert [p["indice"] for p in pedidos] == [0, -1]
    assert pedidos[0]["agente"] == "build" and pedidos[0]["reasoning_effort"] == "high"
    assert pedidos[0]["motivo"] == "stop" and pedidos[0]["tokens_salida"] == 20
    assert pedidos[0]["hash"] == f"{opciones.hash_pedido('chatcmpl-x1'):016x}"
    assert pedidos[0]["grupo"] in ("vivo", "control")
    assert pedidos[1]["entrada"] <= pedidos[1]["fin"]
    ev = json.loads((c / "eventos.jsonl").read_text())
    assert ev["tipo"] == "captura" and ev["despues"] == {"nivel": 1}
    serie = json.loads((c / "serie" / "19700101-00.jsonl").read_text())
    assert serie == {"t": 0.0, "valores": {"pasos{tramo=pensamiento,grupo=vivo}": 3}}
    # el hilo de la serie escribe una fila por vuelta
    r.arrancar_serie(lambda: {"x": 1}, cada=0.05)
    hora = time.strftime("%Y%m%d-%H", time.gmtime()) + ".jsonl"
    t0 = time.time()
    while not (c / "serie" / hora).is_file() and time.time() - t0 < 5:
        time.sleep(0.05)
    r.parar()
    assert (c / "serie" / hora).is_file()
    # el indice viaja en extra_args sin tocar lo demas
    sp = types.SimpleNamespace(extra_args={"kv_transfer_params": {"a": 1}})
    req = types.SimpleNamespace(kv_transfer_params={"session_agent": "plan"},
                                reasoning_effort="low")
    corrida.entrada_chat(req, "chatcmpl-x3", sp)
    assert sp.extra_args == {"kv_transfer_params": {"a": 1},
                             opciones.CLAVE_PEDIDO: 2}
    # el grupo es el mismo en la API (id externo) y en el worker (id interno)
    for k in range(50):
        ext = f"chatcmpl-{k:04x}"
        assert (opciones.grupo(ext, 30)
                == opciones.grupo(opciones.id_externo(f"{ext}-0123abcd"), 30))
    share = np.mean([opciones.grupo(f"chatcmpl-{k}", 10) for k in range(4000)])
    assert 0.07 < share < 0.13, share
    fila(f"vivo registro ok  pedidos, eventos y serie releidos; control {share:.3f} "
         "con 10 %")


def test_metricas_y_planificador(vivo_env):
    import prometheus_client as pc

    from vllm.idiotsavant.vivo import metricas
    from vllm.v1.engine import EngineCoreOutputs
    from vllm.v1.metrics.stats import SchedulerStats
    from vllm.v1.outputs import ModelRunnerOutput
    from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

    ac = metricas.Acumulador()
    ac.paso(0, 1, 5, 3, 4)
    ac.paso(2, 0, 0, 0, 1)
    ac.captura(2, 100, {"cola": 1})
    s = ac.tomar(cola=4, nivel=1)
    NP = metricas.NP
    assert s.pasos[0 * 2 + 1] == 1 and s.aceptados_pos[(0 * 2 + 1) * NP + 2] == 1
    assert ac.tomar(cola=4, nivel=1) is None
    # del worker al planificador (pickle) y del planificador a la API (msgspec)
    import pickle

    mro = pickle.loads(pickle.dumps(ModelRunnerOutput(
        req_ids=[], req_id_to_index={}, vivo_stats=s)))
    assert mro.vivo_stats == s
    eco = EngineCoreOutputs(scheduler_stats=SchedulerStats(vivo_stats=s))
    vuelta = MsgpackDecoder(EngineCoreOutputs).decode(MsgpackEncoder().encode(eco))
    assert isinstance(vuelta.scheduler_stats.vivo_stats, metricas.VivoStats)
    assert vuelta.scheduler_stats.vivo_stats == s
    reg = pc.CollectorRegistry()
    prom = metricas.instalar_prom(functools.partial(pc.Gauge, registry=reg),
                                  functools.partial(pc.Counter, registry=reg), 7)
    prom.observar(vuelta.scheduler_stats.vivo_stats)
    prom.orden("captura")
    texto = pc.generate_latest(reg).decode()
    contadores = {"pasos", "propuestos", "aceptados", "aceptados_pos", "tokens",
                  "ordenes", "captura_filas", "captura_bytes", "captura_descartes"}
    medidores = {"info", "temperatura", "alfa", "ranura_activa", "ranura_version",
                 "captura_cola", "entrenador_perdida", "entrenador_pasos",
                 "vigia_estado", "vigia_vueltas_atras"}
    nombres = contadores | medidores
    # prometheus_client publica el TYPE de un contador con el sufijo _total
    for n in contadores:
        assert f"# TYPE vllm:q4_vivo_{n}_total counter\n" in texto, n
    for n in medidores:
        assert f"# TYPE vllm:q4_vivo_{n} gauge\n" in texto, n
    # info: medidor con codigo y rama (lo que lee el tablero), no el tipo Info
    from vllm.idiotsavant.vivo import corrida

    from prometheus_client.parser import text_string_to_metric_families

    # (nombre de la muestra, etiquetas) -> valor, sin depender del orden del texto
    muestras = {(s_.name, tuple(sorted(s_.labels.items()))): s_.value
                for fam in text_string_to_metric_families(texto)
                for s_ in fam.samples}

    def valor(nombre: str, **et) -> float | None:
        return muestras.get((PREFIJO + nombre, tuple(sorted(et.items()))))

    PREFIJO = "vllm:q4_vivo_"
    codigo, rama = corrida.codigo()
    assert valor("info", codigo=codigo, rama=rama) == 1.0
    assert "_info_info" not in texto
    assert valor("pasos_total", tramo="pensamiento", grupo="control") == 1.0
    assert valor("pasos_total", tramo="pensamiento", grupo="vivo") == 0.0
    assert valor("aceptados_pos_total", tramo="pensamiento", grupo="control",
                 posicion="2") == 1.0
    assert valor("tokens_total", tramo="herramienta") == 1.0
    assert valor("temperatura", tramo="herramienta", posicion="6") == 1.0
    # las series de posicion son las P del servidor (7), de 0 a P - 1
    pos = {dict(et)["posicion"] for (n, et) in muestras
           if n == PREFIJO + "aceptados_pos_total"}
    assert pos == {str(j) for j in range(7)}, pos
    assert valor("ordenes_total", tipo="captura") == 1.0
    assert valor("captura_descartes_total", motivo="cola") == 1.0
    assert valor("captura_cola") == 4.0
    foto = prom.foto()
    assert foto["pasos{tramo=pensamiento,grupo=control}"] == 1
    assert foto["captura_descartes{motivo=cola}"] == 1
    fila(f"vivo metricas ok  {len(nombres)} nombres de la seccion 3; VivoStats ida y "
         "vuelta por pickle y msgspec; 7 posiciones del servidor en las series")


def test_rutas(vivo_env):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from vllm.idiotsavant.vivo import corrida, rutas

    pedidas = []

    class Motor:
        async def collective_rpc(self, method, timeout=None, args=(), kwargs=None):
            pedidas.append((method, args))
            o = args[0]
            if o["tipo"] == "estado":
                return [{"rango": 0, "pasos": 3}, {"rango": 1, "pasos": 3}]
            return [{"rango": r, "antes": {"nivel": 0},
                     "despues": {"nivel": o.get("nivel", 0)}} for r in (0, 1)]

    app = FastAPI()
    app.state.args = types.SimpleNamespace(api_key="clave", admin_api_key=None)
    app.state.engine_client = Motor()
    rutas.registrar(app)
    c = TestClient(app)
    assert c.get("/vivo/estado").status_code == 401
    h = {"Authorization": "Bearer clave"}
    r = c.get("/vivo/estado", headers=h)
    assert r.status_code == 200 and r.json()["pasos"] == 3
    assert r.json()["rama"] and r.json()["carpeta"]
    assert c.post("/vivo/captura", json={"accion": "iniciar"}).status_code == 401
    assert c.post("/vivo/captura", headers=h, json={"accion": "x"}).status_code == 400
    assert c.post("/vivo/captura", headers=h, json={"accion": "iniciar",
                                                    "nivel": 3}).status_code == 400
    r = c.post("/vivo/captura", headers=h, json={"accion": "iniciar", "nivel": 2,
                                                 "motivo": "prueba"})
    assert r.status_code == 200, r.text
    assert pedidas[-1] == ("vivo_orden", ({"tipo": "captura", "accion": "iniciar",
                                           "nivel": 2},))
    ev = json.loads((corrida.carpeta(crear=False) / "eventos.jsonl").read_text())
    assert ev["motivo"] == "prueba" and ev["despues"] == {"nivel": 2}
    fila("vivo rutas ok  /vivo/estado y /vivo/captura con la clave (401 sin ella, 400 "
         "con un cuerpo malo); evento anotado")


def test_codigo_y_llave():
    import llave_rapidas_q4
    import llaves_q4

    from vllm.idiotsavant.vivo import corrida

    def git(*a: str) -> str:
        return subprocess.run(["git", *a], cwd=RAIZ, capture_output=True,
                              text=True, check=True).stdout.strip()

    codigo, rama = corrida.codigo()
    assert codigo == git("rev-parse", "HEAD")[:10]
    assert rama == git("rev-parse", "--abbrev-ref", "HEAD")
    por_sufijo = {x.sufijo: x for x in llaves_q4.LLAVES}
    for s in ("vivo", "vivo_captura", "vivo_sin_control", "vivo_dir_prueba"):
        assert s in por_sufijo and s not in llaves_q4.CANDIDATA["llaves"]
    # las lineas salen de los formatos reales del log (worker y API), no a mano
    from vllm.idiotsavant.vivo import control, rutas

    def formato(modulo, inicio: str) -> str:
        consts = [n.value for n in ast.walk(ast.parse(
            pathlib.Path(modulo.__file__).read_text()))
            if isinstance(n, ast.Constant) and isinstance(n.value, str)
            and n.value.startswith(inicio)]
        assert len(consts) == 1, (modulo.__name__, consts)
        return consts[0]

    worker = formato(control, "[Q4 VIVO] dispositivo ")
    api = formato(rutas, "[Q4 VIVO] rutas: ")
    a = "asincrona"
    texto = "\n".join([worker % (0, 0, 10, 0, "/x", a),
                       worker % (1, 1, 10, 0, "/x", a),
                       api % "GET /vivo/estado, POST /vivo/captura"])
    ok, f = llave_rapidas_q4.revisar_vivo_texto(texto)
    assert ok and f.startswith("llave vivo ok "), f
    assert not llave_rapidas_q4.revisar_vivo_texto(texto.splitlines()[0])[0]
    otro = "\n".join([worker % (0, 0, 10, 0, "/x", a), worker % (1, 1, 20, 0, "/x", a),
                      api % "x"])
    assert not llave_rapidas_q4.revisar_vivo_texto(otro)[0]  # control distinto
    fila(f"vivo codigo ok  commit {codigo} rama {rama}; 4 llaves fuera de la "
         "candidata; revision de la llave")


def test_ordenes_del_worker(vivo_env):
    from vllm.idiotsavant.vivo import control

    spec = _borrador_falso()
    v = control.Vivo(4, torch.device("cpu"), 1, spec, None)
    r = v.captura("iniciar", 1)
    assert r["nota"] == "la captura es del rango 0" and v.escritor is None
    v0 = control.Vivo(4, torch.device("cpu"), 0, spec, None)
    with pytest.raises(ValueError):
        v0.captura("iniciar", 3)
    with pytest.raises(ValueError):
        v0.captura("borrar")
    assert v0.captura("iniciar", 1)["despues"] == {"nivel": 1}
    e = v0.escritor
    assert v0.captura("rotar")["despues"] == {"nivel": 1}
    est = v0.estado()
    assert est["captura"]["nivel"] == 1 and est["tau_tramo"] == [[1.0] * 5] * 3
    assert v0.captura("parar")["despues"] == {"nivel": 0} and v0.escritor is None
    e._hilo.join(10)
    assert not e._hilo.is_alive()
    with pytest.raises(RuntimeError):  # sin borrador no hay posiciones
        control.Vivo(4, torch.device("cpu"), 0, None, None)
    sin_borrador = types.SimpleNamespace(
        speculative_config=types.SimpleNamespace(num_speculative_tokens=5))
    with pytest.raises(RuntimeError):
        control.Vivo(4, torch.device("cpu"), 0, None, sin_borrador).captura(
            "iniciar", 1)
    with pytest.raises(RuntimeError):  # mas de 16 posiciones
        _borrador_falso(p=17)
    fila("vivo ordenes ok  iniciar, rotar, parar y estado; el rango 1 no captura")


def test_sin_variable_de_corrida_no_escribe_fuera(vivo_env):
    """Sin ``VLLM_Q4_VIVO_CORRIDA`` el nombre sale de ``VLLM_Q4_VIVO_DIR`` y queda en
    el entorno para los hijos."""
    from vllm.idiotsavant.vivo import corrida, opciones

    c = corrida.fijar_nombre()
    assert os.environ[opciones.VARIABLE_CORRIDA] == str(c)
    assert c.parent == vivo_env / "corridas" and corrida.fijar_nombre() == c
