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

A2 (actuadores y cuentas exactas), con P = 5 y P = 7:

* cuentas del planificador (``metricas.CuentaPlanificador``) iguales a
  ``SpecDecodingStats`` y ``tokens`` igual a los ``new_token_ids`` entregados, con
  el planificador asincrono de verdad (``Scheduler``) y el bucle de la cola de dos
  pasos del motor: fin por largo, fin por parada, aborto con pasos en vuelo; la
  captura con una fila por salida contada y las del paso en vuelo como ``tirado``,
  cosechando en el paso o tarde (despues del aviso de fin);
* tau en el recorrido del borrador (``_walk_q4_tau_kernel`` en el interprete de
  Triton): tau 1 da los mismos bits que ``_walk_q4_kernel`` (que queda byte a
  byte); ``realized_scores`` es lo filtrado dividido
  por tau; el sorteo sale de ``softmax(realized_scores / T)`` (chi cuadrado);
* la capa dinamica contra una referencia en numpy escrita aca (redondeo a bf16 por
  etapa); alfa 0, ranura 0 y grupo de control dan los bits de entrada;
* ordenes: validaciones y rechazos, recorte de tau, dos rangos con la misma suma,
  deshacer, tablas modificadas en el lugar; rutas con un motor de dos rangos (400 en
  un rechazo, 500 y deshecha si las sumas no coinciden), ``/vivo/externo`` a las
  metricas.

No prueba la placa: las copias dentro del grafo CUDA y la memoria fijada con eventos
se prueban en el engine de prueba (BORRADOR_VIVO.md, seccion 6).
"""

import os

# el recorrido del borrador (Triton) corre en el interprete; antes de importar Triton
os.environ["TRITON_INTERPRET"] = "1"

import ast  # noqa: E402
import functools
import itertools
import json
import pathlib
import subprocess
import sys
import time
import types

import numpy as np
import pytest
import torch

from vllm.triton_utils import tl, triton  # noqa: E402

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
    from vllm.idiotsavant.vivo import captura, control, corrida, metricas

    # el cierre al salir del proceso escribiria la ficha fuera de tmp_path
    monkeypatch.setattr(control.atexit, "register", lambda f: f)
    # el disco libre de la maquina no decide las pruebas: el escritor descarta con
    # menos de ``opciones.MIN_LIBRE_GB`` (50 GB) y la maquina puede tener menos (el
    # 18-12 tenia 49.9 y 9 pruebas no escribian nada). 1e5 GB libres: alcanza para
    # el minimo de siempre y no para el imposible (1e12) de la prueba del disco
    monkeypatch.setattr(captura.shutil, "disk_usage",
                        lambda _ruta: types.SimpleNamespace(free=1e14))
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
    # el planificador: cada llamada a self.vivo_cuenta.* detras de "is not None", y
    # la cuenta solo se crea con la variable
    arbol = ast.parse((RAIZ / "vllm/v1/core/sched/scheduler.py").read_text())
    malas_p: list[int] = []

    def visitar(n: ast.AST, guardado: bool) -> None:
        if isinstance(n, ast.If) and ast.unparse(n.test) in (
                "self.vivo_cuenta is not None", "envs.VLLM_Q4_VIVO"):
            for h in n.body:
                visitar(h, True)
            for h in n.orelse:
                visitar(h, guardado)
            return
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                and isinstance(n.func.value, ast.Attribute)
                and n.func.value.attr == "vivo_cuenta" and not guardado):
            malas_p.append(n.lineno)
        if (isinstance(n, ast.Assign) and ast.unparse(n.value) == "CuentaPlanificador()"
                and not guardado):
            malas_p.append(n.lineno)
        for h in ast.iter_child_nodes(n):
            visitar(h, guardado)

    visitar(arbol, False)
    assert not malas_p, f"scheduler.py: vivo_cuenta sin guarda en {malas_p}"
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


def _borrador_falso(max_reqs=4, oculto=8, max_tokens=256, p=5):
    from vllm.idiotsavant.vivo import control

    spec = types.SimpleNamespace(
        max_num_reqs=max_reqs, num_speculative_steps=p, selector_top_k=16,
        hidden_size=oculto, device=torch.device("cpu"), max_num_tokens=max_tokens,
        _selector_scores=torch.zeros(max_reqs, p, 16),
        draft_tokens=torch.zeros(max_reqs, p, dtype=torch.int64),
        hidden_states=torch.zeros(max_tokens, oculto, dtype=torch.bfloat16),
        sample_idx_mapping=torch.zeros(max_reqs * p, dtype=torch.int32))
    control.preparar_borrador(spec)
    return spec


VOCAB = 1000


def _penalizaciones_falsas(max_reqs, g):
    """Un ``PenaltiesState`` con bits del prompt y cuentas al azar (vocabulario de
    1000, como los candidatos de ``_proponer``), con el bit 31 en uso."""
    mask = torch.randint(-2**31, 2**31 - 1, (max_reqs, (VOCAB + 31) // 32),
                         generator=g, dtype=torch.int64).to(torch.int32)
    cuentas = torch.randint(0, 4, (max_reqs, VOCAB), generator=g, dtype=torch.int32)
    cuentas[0, 7] = 40000  # mas de lo que entra en int16: tope 32767
    return types.SimpleNamespace(prompt_bin_mask=mask, output_bin_counts=cuentas)


def _pen_referencia(pen, slot, cand):
    """``pen_prompt``/``pen_cuenta`` de una fila, bit a bit con enteros de Python."""
    bits = np.zeros(cand.shape, np.uint8)
    cuentas = np.zeros(cand.shape, np.int16)
    for j in range(cand.shape[0]):
        for k in range(cand.shape[1]):
            t = int(cand[j, k])
            palabra = int(pen.prompt_bin_mask[slot, t // 32]) & 0xFFFFFFFF
            bits[j, k] = (palabra >> (t % 32)) & 1
            cuentas[j, k] = min(int(pen.output_bin_counts[slot, t]), 32767)
    return bits, cuentas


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


def _proponer(v, spec, ib, g, vivos, pen=None):
    """Llena los buffers como lo haria el grafo y llama al enganche."""
    from vllm.idiotsavant.vivo import control

    n, p = ib.num_reqs, spec.num_speculative_steps
    h = torch.randn(n, p, spec.hidden_size, generator=g).to(torch.bfloat16)
    cand = torch.randint(0, VOCAB, (n * p, 16), generator=g)
    un = torch.randn(n * p, 16, generator=g)
    pares = torch.randn(n * p, 16, 16, generator=g)
    control.copiar_estado(spec, h, n)
    control.copiar_puntajes(spec, cand, un, pares, n)
    spec._selector_scores[:n] = torch.randn(n, p, 16, generator=g)
    spec.draft_tokens[:n] = torch.randint(0, 1000, (n, p), generator=g)
    spec.hidden_states[:ib.num_tokens] = torch.randn(
        ib.num_tokens, spec.hidden_size, generator=g).to(torch.bfloat16)
    v.propuesto(ib, vivos, pen)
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
def test_ida_y_vuelta_de_la_corrida(vivo_env, monkeypatch, P):
    from vllm.idiotsavant.vivo import (
        captura,
        control,
        corrida,
        opciones,
        rechazo_kernel,
    )
    from vllm.v1.worker.gpu.sample import gumbel
    from vllm.v1.worker.gpu.spec_decode import rejection_sampler_utils as rsu

    # el interprete no tiene libdevice (log1p del remuestreo)
    monkeypatch.setattr(gumbel, "tldevice", types.SimpleNamespace(log1p=_log1p))

    g = torch.Generator().manual_seed(1)
    spec = _borrador_falso(p=P)
    pen = _penalizaciones_falsas(4, g)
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
    # el multiplicador de min_p que armo el paso (minp_req) va a la fila
    v.minp_req[0] = torch.arange(1, P + 1, dtype=torch.float32)
    v.minp_req[2] = 2.0
    p1 = _proponer(v, spec, ib1, g, vivos, pen)
    # paso 2: verifica P de cada uno; A acepta 2 (y cierra el pensamiento), B todos
    V = P + 1
    ib2 = _lote([A, B], [0, 2], [P, P], [3, 3], [V, V])
    logits2 = torch.randn(2 * V, 40, generator=g)
    v.logits(logits2)
    emit_a = [12, CIERRA, 13] + [-1] * (V - 3)
    emit_b = [22, 23, ABRE_H] + list(range(24, 24 + V - 3))
    smp2 = torch.tensor([emit_a, emit_b])
    # los logits procesados del rechazo, en dos tramos (uno por pedido, cu local) y
    # con el vocabulario del borrador mas corto que el del modelo
    W, VB = 248072, 248070
    proc2 = torch.randn(2 * V, W, generator=g)
    proc2[:, VB:] = 20.0   # fuera del vocabulario comun: no entra en el lse
    cu_tramo = torch.tensor([0, V], dtype=torch.int32)
    # draft_logits como los deja _cache_draft_logits_kernel: -inf salvo los 16
    # candidatos de la propuesta del paso 1 (A en el estado 0, B en el 2); en B el
    # paso 1 del cache trae otros ids (debe ir en NaN y contarse)
    cache = torch.zeros(4, P, 16, dtype=torch.int64)
    cache[0] = torch.from_numpy(p1["cand"][0]).to(torch.int64)
    cache[2] = torch.from_numpy(p1["cand"][1]).to(torch.int64)
    cache[2, 1] = (cache[2, 1] + 1) % VOCAB
    spec._cached_candidate_ids = cache
    dl = torch.full((4, P, VB), float("-inf"))
    for e in (0, 2):
        for s in range(P):
            dl[e, s, cache[e, s]] = torch.randn(16, generator=g)
    dl[0, 0, 999] = 0.5   # entrada vieja fuera de los 16: entra en bor_lse
    temp = torch.tensor([0.6, 1.0, 0.6, 1.0])
    semillas = torch.tensor([111, 0, 222, 0])
    rch_ref = {}
    monkeypatch.setattr(rsu, "tldevice", types.SimpleNamespace(log1p=_log1p))
    for e, slot, sl, smp_, ns_ in ((0, 0, slice(0, V), smp2[:1], 3),
                                   (2, 1, slice(V, 2 * V), smp2[1:], V)):
        ds = torch.tensor([0] + p1["borr"][slot].tolist())
        idx_e = torch.tensor([e], dtype=torch.int32)
        est = torch.full((V,), e, dtype=torch.int32)
        paso = torch.arange(V, dtype=torch.int32)
        pos = 3 + torch.arange(V)
        # los buffers los entrega el propio rejection_sample (camino block)
        buf: dict = {}
        rsu.rejection_sample(proc2[sl], dl, ds, cu_tramo, pos, idx_e, est, paso,
                             temp, semillas, P, use_block_verification=True,
                             vivo_buffers=buf)
        assert buf["vocab_size"] == VB
        v.rechazo(proc2[sl], smp_, torch.tensor([ns_], dtype=torch.int32), cu_tramo,
                  VB, dl, buf, ds, idx_e, est, paso, pos, temp, semillas, True)
        # lo mismo, directo: el enganche lleva c, R y u de medir a la fila
        m_ = rechazo_kernel.medir(buf, proc2[sl], ds, cu_tramo, pos, idx_e, temp,
                                  semillas, True)
        rch_ref[e] = (m_["c"], m_["r"], m_["u"])
    v.verificado(ib2, smp2, torch.tensor([3, V]), vivos)
    v.minp_req[0] = 3.0
    p2 = _proponer(v, spec, ib2, g, vivos, pen)
    # paso 3: B termino con 1 salida contada por el planificador (su fila sale al
    # escritor; su propuesta del paso 2 queda cortada); A rechaza todo
    del vivos[B]
    v.quitar(B, 1)
    ib3 = _lote([A], [0], [P], [6], [V])
    logits3 = torch.randn(V, 40, generator=g)
    v.logits(logits3)
    v.verificado(ib3, torch.tensor([[14] + [-1] * P]), torch.tensor([1]), vivos)
    p3 = _proponer(v, spec, ib3, g, vivos, pen)
    assert v.tramo_req[0].item() == 1 and v.tramo_req[2].item() == 2
    # las filas de A quedan retenidas hasta su fin (2 salidas contadas)
    assert v.estado()["cierre"]["retenidas"] == 2
    del vivos[A]
    v.quitar(A, 2)
    v.captura("parar")
    # cierre: 2 + 2 + 1 propuestas copiadas; B del paso 2 y A del paso 3 cortadas
    # al terminar; 3 unidas y escritas; ninguna tirada
    c = v.estado()["cierre"]
    assert c["cierra"], c
    assert (c["lanzadas"], c["union"]["unidas"], c["descartes"]["cortado"],
            c["descartes"]["tirado"], c["retenidas"]) == (5, 3, 2, 0, 0), c
    escritor._hilo.join(10)
    assert not escritor._hilo.is_alive() and escritor.error is None

    pasos = sorted((carpeta / "pasos").iterdir())
    assert [p.name for p in pasos] == ["000000"], pasos
    a = {f.stem: np.load(f) for f in pasos[0].glob("*.npy")}
    assert set(a) == {"meta", "h5", "cand", "unario", "pares", "punt", "borr",
                      "pen_prompt", "pen_cuenta", "emit", "obj_ids", "obj_logits",
                      *captura.RECHAZO, "minp_m", "fc", "fc_idx"}
    m = a["meta"]
    assert m.dtype == captura.meta(P) and len(m) == 3
    assert all(a[k].shape[0] == 3 for k in a if not k.startswith("fc"))
    assert a["h5"].shape[1:] == (P, 8) and a["pares"].shape[1:] == (P, 16, 16)
    assert a["emit"].shape[1:] == (V,) and a["obj_ids"].shape[1:] == (V, 16)
    assert a["pen_prompt"].dtype == np.uint8 and a["pen_cuenta"].dtype == np.int16
    assert a["pen_cuenta"].shape[1:] == (P, 16)
    # filas en el orden en que salieron: B del paso 1 (al terminar B) y A de los
    # pasos 1 y 2 (al terminar A)
    assert list(m["pedido"]) == [-1, 7, 7]
    assert list(m["tramo"]) == [1, 0, 1] and list(m["grupo"]) == [gb, ga, ga]
    assert list(m["n_prop"]) == [P, P, P] and list(m["n_acept"]) == [P, 2, 0]
    assert list(m["n_emit"]) == [V, 3, 1]
    assert list(m["paso"]) == [1, 1, 2]
    assert np.allclose(m["temp"], 0.6) and list(m["top_k"]) == [20, 20, 20]
    assert np.allclose(m["rep"], 1.05) and np.allclose(m["pres"], 1.5)
    assert list(m["ranura"]) == [0, 0, 0] and np.all(m["alfa"] == 0)
    assert np.all(m["tau"] == 1) and m["tau"].shape == (3, P)
    assert a["minp_m"].dtype == np.float32 and a["minp_m"].shape == (3, P)
    assert a["minp_m"][0].tolist() == [2.0] * P              # B, paso 1
    assert a["minp_m"][1].tolist() == list(range(1, P + 1))  # A, paso 1
    assert a["minp_m"][2].tolist() == [3.0] * P              # A, paso 2
    for k in ("h5", "cand", "unario", "pares", "punt", "borr"):
        assert np.array_equal(a[k][0], p1[k][1]), k
        assert np.array_equal(a[k][1], p1[k][0]), k
        assert np.array_equal(a[k][2], p2[k][0]), k
    # penalizaciones: lo que hay en la memoria del muestreador para cada candidato
    for fila_, slot in ((0, 2), (1, 0), (2, 0)):
        bits, cuentas = _pen_referencia(pen, slot, a["cand"][fila_])
        assert np.array_equal(a["pen_prompt"][fila_], bits)
        assert np.array_equal(a["pen_cuenta"][fila_], cuentas)
    assert a["emit"][0].tolist() == emit_b
    assert a["emit"][1].tolist() == emit_a
    assert a["emit"][2].tolist() == [14] + [-1] * P
    top2 = torch.topk(logits2, 16, dim=-1)
    assert np.array_equal(a["obj_ids"][1], top2.indices[:V].numpy())
    assert np.array_equal(a["obj_ids"][0], top2.indices[V:].numpy())
    assert np.allclose(a["obj_logits"][0], top2.values[V:].numpy())
    top3 = torch.topk(logits3, 16, dim=-1)
    assert np.array_equal(a["obj_logits"][2], top3.values.numpy())
    # rechazo: logsumexp de las VB primeras columnas de los procesados y el logit
    # procesado de cada token emitido (NaN despues de lo emitido); el paso 3 no
    # paso por el rechazo: fila en NaN
    assert a["obj_lse"].dtype == np.float32 and a["obj_lse"].shape[1:] == (V,)
    for fila_, filas, emit, ne in ((0, slice(V, 2 * V), emit_b, V),
                                   (1, slice(0, V), emit_a, 3)):
        x = proc2[filas, :VB].double()
        assert np.allclose(a["obj_lse"][fila_], torch.logsumexp(x, -1).numpy(),
                           rtol=0, atol=1e-4)
        esperado = [float(x[j, emit[j]]) for j in range(ne)]
        assert np.allclose(a["obj_emit"][fila_][:ne], esperado, rtol=0, atol=1e-6)
        assert np.isnan(a["obj_emit"][fila_][ne:]).all()
    assert not np.allclose(a["obj_lse"][1],
                           torch.logsumexp(proc2[:V].double(), -1).numpy(),
                           rtol=0, atol=1e-4)
    assert np.isnan(a["obj_lse"][2]).all() and np.isnan(a["obj_emit"][2]).all()
    # candidatos: log p procesada en cand (contra la referencia), salvo el paso 1 de
    # B (ids del cache distintos de cand: NaN); q: logsumexp(draft_logits / temp)
    assert a["obj_cand_lp"].shape[1:] == (P, 16) and a["bor_lse"].shape[1:] == (P,)
    for fila_, filas, e, slot in ((0, slice(V, 2 * V), 2, 1), (1, slice(0, V), 0, 0)):
        x = proc2[filas, :VB].double()
        lse_ref = torch.logsumexp(x, -1)
        for j in range(P):
            ids = torch.from_numpy(p1["cand"][slot][j]).long()
            ref = (x[j, ids] - lse_ref[j]).numpy()
            if (e, j) == (2, 1):
                assert np.isnan(a["obj_cand_lp"][fila_][j]).all()
            else:
                assert np.allclose(a["obj_cand_lp"][fila_][j], ref, rtol=0,
                                   atol=1e-4), (fila_, j)
            q_ref = torch.logsumexp(dl[e, j].double() / temp[e].double(), -1)
            assert abs(float(a["bor_lse"][fila_][j]) - float(q_ref)) < 1e-4
        # c, R y u del paso j: los de medir sobre el mismo tramo (bits), R en NaN
        # en el ultimo paso, u en (0, 1]
        for nombre, ref_ in zip(("rch_c", "rch_r", "rch_u"), rch_ref[e]):
            assert np.array_equal(a[nombre][fila_], ref_[:P].numpy(),
                                  equal_nan=True), (nombre, fila_)
        assert np.isnan(a["rch_r"][fila_][P - 1])
        assert np.isfinite(a["rch_r"][fila_][:P - 1]).all()
        assert np.all(a["rch_c"][fila_] <= 0)
        assert np.all((a["rch_u"][fila_] > 0) & (a["rch_u"][fila_] <= 1))
    assert np.all(np.nan_to_num(a["obj_cand_lp"][:2], nan=-1.0) <= 1e-6)
    assert v.estado()["cand_distintos"] == 1
    assert np.isnan(a["obj_cand_lp"][2]).all()
    for nombre in ("bor_lse", "rch_c", "rch_r", "rch_u"):
        assert np.isnan(a[nombre][2]).all(), nombre
    # el revisor acepta las formas nuevas (opcionales)
    import vivo_revisar_corrida as vr

    # H del borrador falso (8); FC se arma con H al importar
    monkeypatch.setattr(vr, "H", spec.hidden_size)
    monkeypatch.setattr(vr, "FC", {"fc": ((spec.hidden_size,), "<i2"),
                                   "fc_idx": ((2,), "<i8")})
    assert vr.leer_fragmento(pasos[0], P)[1] == []
    # regla del rechazo del revisor: las filas de esta captura (con sorteo) dentro
    # de regla; una greedy (lse solo en la fila extra) va aparte y no es MAL; una
    # con sorteo y un logit emitido > lse si
    va = np.isnan(a["obj_lse"]).all(axis=1)
    ver = np.arange(V)[None, :] < m["n_emit"].astype(int)[:, None]
    r_ = vr.regla_rechazo(a["obj_lse"], a["obj_emit"], a["obj_cand_lp"], ver,
                          m["temp"] == 0, m["n_prop"])
    assert r_["mal"] == 0 and r_["pos"] == int(ver[~va].sum()) and r_["sin"] == 1
    assert r_["filas_greedy"] == 0
    lse_g = np.full((2, V), np.nan, np.float32)
    emi_g = np.full((2, V), np.nan, np.float32)
    lse_g[:, V - 1], emi_g[:, :2] = 5.0, 1.0     # greedy: 2 emitidas, lse solo al final
    lse_g[1], emi_g[1, 1] = 5.0, 9.0             # con sorteo: logit > lse
    clp_g = np.full((2, P, 16), np.nan, np.float32)
    ver_g = np.zeros((2, V), bool)
    ver_g[:, :2] = True
    r_ = vr.regla_rechazo(lse_g, emi_g, clp_g, ver_g, np.array([True, False]),
                          np.array([P, P]))
    assert (r_["mal_greedy"], r_["pos_greedy"], r_["filas_greedy"]) == (2, 2, 1)
    assert (r_["mal"], r_["pos"]) == (1, 2)
    assert (r_["lp_nan"], r_["lp_nan_greedy"]) == (1, 1)
    # fila minp del revisor: lo de esta captura (grupos de A y B) y casos malos
    assert vr.revisar_minp(a["minp_m"], m["grupo"]) == (
        0, 3, int((m["grupo"] == opciones.CONTROL).sum()))
    malo = np.ones((4, P), np.float32)
    malo[0, 0], malo[1, 1], malo[2, 0] = np.nan, 17.0, 4.0
    assert vr.revisar_minp(malo, np.array([0, 0, 1, 1])) == (2, 3, 1)
    # nivel 2: paso 1 todas las filas (sin borradores: 3 + 3); paso 2 las que
    # quedaron (3 de A, V de B); paso 3 una de A
    fc_esperado = np.concatenate([p1["fc"], p2["fc"][0:3], p2["fc"][V:2 * V],
                                  p3["fc"][0:1]])
    assert a["fc"].shape[0] == a["fc_idx"].shape[0] == 10 + V
    assert np.array_equal(a["fc"], fc_esperado)
    assert a["fc_idx"].tolist() == (
        [[7, 0], [7, 1], [7, 2], [-1, 0], [-1, 1], [-1, 2], [7, 3], [7, 4], [7, 5]]
        + [[-1, k] for k in range(3, 3 + V)] + [[7, 6]])
    # la captura va por VivoStats: 3 filas y 2 cortadas (pasos y aceptados no: los
    # cuenta el planificador, test_cuentas_del_planificador)
    est = v.estadisticas()
    assert est is not None and not any(est.pasos)
    c = v.estado()["cierre"]
    assert c["filas"] == 3 and c["en_cola"] == 0 and c["cierra"], c
    ficha = json.loads((carpeta / "ficha.json").read_text())
    assert ficha["formato"] == 1 and ficha["posiciones"] == P
    assert ficha["candidatos"] == 16
    assert ficha["arreglos"]["pares"] == {"fila": [P, 16, 16], "dtype": "<f2"}
    assert ficha["arreglos"]["emit"] == {"fila": [V], "dtype": "<i4"}
    assert ficha["arreglos"]["pen_prompt"] == {"fila": [P, 16], "dtype": "|u1"}
    assert ficha["arreglos"]["pen_cuenta"] == {"fila": [P, 16], "dtype": "<i2"}
    assert ficha["capturas"][0]["nivel"] == 2 and ficha["capturas"][0]["fin"]
    assert np.dtype([tuple(x) if len(x) == 2 else (x[0], x[1], tuple(x[2]))
                     for x in ficha["meta"]]) == captura.meta(P)
    fila(f"vivo corrida ok  P={P}: 3 pasos unidos y releidos (h5, cand, unario, "
         f"pares, punt, borr, pen_prompt, pen_cuenta, emit, obj; del rechazo lse, "
         f"logit emitido, log p en cand y lse de q contra la referencia, c, R y u "
         f"con los buffers del propio rejection_sample, 1 fila con cand distinto "
         f"en NaN), {10 + V} filas de "
         f"fc, 2 cortados; meta {len(captura.meta(P))} campos; ficha releida con "
         f"posiciones {P}")


def test_rechazo_recibe_los_logits_procesados(monkeypatch):
    """El enganche de ``RejectionSampler._verify_in_chunks`` pasa a ``Vivo.rechazo``
    el mismo tensor que recibe ``rejection_sample`` (el de ``apply_sampling_params``,
    no los logits crudos) y los argumentos de ese tramo."""
    from vllm.idiotsavant.vivo import control
    from vllm.v1.worker.gpu.spec_decode import rejection_sampler as rs

    recibido, al_kernel, kw_kernel = [], [], []

    class _Rec:
        def rechazo(self, *args):
            recibido.append(args)

    def _rejection_sample(target_logits, *a, **k):
        al_kernel.append(target_logits)
        kw_kernel.append(k)
        if k["vivo_buffers"] is not None:
            k["vivo_buffers"]["vocab_size"] = 10   # como el de draft_logits
        return torch.tensor([[5, 6, -1]]), torch.tensor([2], dtype=torch.int32)

    temp, seeds = torch.tensor([0.6, 0.7]), torch.tensor([3, 4])
    sampler = types.SimpleNamespace(
        apply_sampling_params=lambda logits, *a: logits * 2 + 1,
        sampling_states=types.SimpleNamespace(
            temperature=types.SimpleNamespace(gpu=temp),
            seeds=types.SimpleNamespace(gpu=seeds)),
        logprobs_mode="raw_logprobs", use_fp64_gumbel=False)
    r = object.__new__(rs.RejectionSampler)
    r.sampler, r.num_speculative_steps = sampler, 2
    # el camino del Qwen4: rejection_sample_method "block" (servir_q4.sh)
    r.enable_adaptive_verification, r.use_block_verification = False, True
    r.synthetic_conditional_rates = None
    monkeypatch.setattr(rs, "rejection_sample", _rejection_sample)
    monkeypatch.setattr(rs._vivo, "ACTIVO", True)
    monkeypatch.setattr(control, "_vivo", _Rec())
    monkeypatch.setattr(control, "capturando", lambda: True)
    logits = torch.randn(3, 12)
    dl = torch.zeros(2, 2, 10)
    ib = types.SimpleNamespace(
        num_reqs=1, cu_num_logits_np=np.array([0, 3]),
        cu_num_logits=torch.tensor([0, 3], dtype=torch.int32),
        idx_mapping=torch.tensor([1], dtype=torch.int32),
        idx_mapping_np=np.array([1], np.int32),
        expanded_idx_mapping=torch.tensor([1, 1, 1], dtype=torch.int32),
        expanded_local_pos=torch.tensor([0, 1, 2], dtype=torch.int32))
    pos = torch.tensor([7, 8, 9])
    # sin captura: el kernel no recibe dict y el enganche no corre
    monkeypatch.setattr(control, "capturando", lambda: False)
    r._verify_in_chunks(logits, ib, dl, torch.tensor([0, 5, 6]), pos, 1 << 20, -1)
    assert kw_kernel[0]["vivo_buffers"] is None and not recibido
    monkeypatch.setattr(control, "capturando", lambda: True)
    al_kernel.clear()
    kw_kernel.clear()
    r._verify_in_chunks(logits, ib, dl, torch.tensor([0, 5, 6]), pos, 1 << 20, -1)
    assert len(recibido) == 1 and len(al_kernel) == 1
    (proc, smp, ns, cu, vocab, dl_, buf, ds, idx_, est, paso, pos_, t, s,
     block) = recibido[0]
    assert proc is al_kernel[0] and torch.equal(proc, logits * 2 + 1)
    assert buf is kw_kernel[0]["vivo_buffers"]
    assert ds.tolist() == [0, 5, 6] and idx_.tolist() == [1]
    assert block is True
    assert kw_kernel[0]["use_block_verification"] is True
    assert smp.tolist() == [[5, 6, -1]] and ns.tolist() == [2]
    assert cu.tolist() == [0, 3] and vocab == 10 and dl_ is dl
    assert est.tolist() == [1, 1, 1] and paso.tolist() == [0, 1, 2]
    assert pos_.tolist() == [7, 8, 9] and t is temp and s is seeds
    fila("vivo rechazo ok  el enganche recibe el tensor procesado que va al kernel "
         "de rechazo (no los logits crudos), vocab recortado al de draft_logits, "
         "draft_sampled, pedido, paso, pos, temperatura y semillas del tramo, con "
         "verificacion block (la del Qwen4)")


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
                "pen_prompt": np.zeros((5, 16), np.uint8),
                "pen_cuenta": np.zeros((5, 16), np.int16),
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


def test_paso_sin_muestra_y_cierre_que_espera_la_cosecha(vivo_env):
    """Un paso sin tokens muestreados no es una salida verificada (el planificador
    no lo cuenta: pide ``generated_token_ids``) y no da fila. El aviso de fin que
    llega antes de cosechar la verificacion en vuelo espera a esa cosecha: la fila
    del paso que el planificador conto sale; la del que tiro, ``tirado``."""
    from vllm.idiotsavant.vivo import control

    g = torch.Generator().manual_seed(5)
    spec = _borrador_falso(p=5)
    v = control.Vivo(4, torch.device("cpu"), 0, spec, None)
    v.captura("iniciar", 1)
    A = "chatcmpl-aaa-0123abcd"
    v.agregar(0, A, [1, 2, 3], 3, _sp())
    vivos = {A: 0}
    v.verificado(_lote([A], [0], [0], [0], [3]), torch.tensor([[9]]),
                 torch.tensor([1]), vivos)
    _proponer(v, spec, _lote([A], [0], [0], [0], [3]), g, vivos)
    v.verificado(_lote([A], [0], [5], [3], [6]), torch.full((1, 6), -1),
                 torch.tensor([0]), vivos)
    assert v._k == {} and v.estado()["cierre"]["retenidas"] == 0
    # la cosecha se demora (como con la placa): las copias quedan en la fila
    real = control.Vivo.cosechar
    v.cosechar = lambda vivos=None: None
    for k in range(2):  # dos salidas verificadas de 5 con 2 aceptados
        ib = _lote([A], [0], [5], [3 + 3 * k], [6])
        v.verificado(ib, torch.tensor([[5, 6, 7, -1, -1, -1]]), torch.tensor([3]),
                     vivos)
        _proponer(v, spec, ib, g, vivos)
    # fin por parada: el planificador conto 1 (la segunda estaba en vuelo) y avisa
    # antes de que se cosechen las dos verificaciones
    v.quitar(A, 1)
    assert v._por_cerrar and v.tiradas == 0
    real(v)
    c = v.estado()["cierre"]
    assert not v._por_cerrar and v.tiradas == 1 and c["cierra"], c
    assert c["descartes"]["tirado"] == 1 and c["retenidas"] == 0, c
    v.captura("parar")
    c = v.estado()["cierre"]
    assert c["filas"] + c["en_cola"] == 1, c
    fila("vivo cierre ok  un paso sin tokens muestreados no da fila; con la cosecha "
         "demorada el fin espera: 1 fila contada escrita y 1 tirada")


def _cuentas_spec(eco_stats, P):
    s = {"pasos": 0, "propuestos": 0, "aceptados": 0, "pos": [0] * P}
    for st in eco_stats:
        if st is None:
            continue
        s["pasos"] += st.num_drafts
        s["propuestos"] += st.num_draft_tokens
        s["aceptados"] += st.num_accepted_tokens
        s["pos"] = [a + b for a, b in zip(s["pos"], st.num_accepted_tokens_per_pos)]
    return s


def _cuentas_vivo(vivo_stats, P):
    from vllm.idiotsavant.vivo.metricas import NG, NP, NT

    tg = NT * NG
    s = {"pasos": [0] * tg, "propuestos": [0] * tg, "aceptados": [0] * tg,
         "pos": [0] * NP, "tokens": 0}
    for st in vivo_stats:
        if st is None:
            continue
        for k in ("pasos", "propuestos", "aceptados"):
            s[k] = [a + b for a, b in zip(s[k], getattr(st, k))]
        for i in range(tg):
            for j in range(NP):
                s["pos"][j] += st.aceptados_pos[i * NP + j]
        s["tokens"] += sum(st.tokens)
    assert sum(s["pos"][P:]) == 0
    return s


class _Worker:
    """El worker de prueba: ``control.Vivo`` en CPU con las llamadas del runner V2
    en su orden (``finish_requests`` -> ``quitar``; ``add_requests`` ->
    ``agregar``; ``sample_tokens`` -> ``verificado``, ``propose`` -> ``propuesto``;
    la salida -> ``estadisticas``). Con ``tarde`` las copias se cosechan recien al
    entregar la salida del paso (como con la placa, despues del aviso de fin del
    paso siguiente)."""

    def __init__(self, P, max_reqs, tarde, monkeypatch, semilla):
        from vllm.idiotsavant.vivo import control

        self.control = control
        self.P = P
        self.g = torch.Generator().manual_seed(semilla)
        self.rng = np.random.default_rng(semilla)
        self.spec = _borrador_falso(max_reqs=max_reqs, p=P, max_tokens=512)
        self.pen = _penalizaciones_falsas(max_reqs, self.g)
        self.v = control.Vivo(max_reqs, torch.device("cpu"), 0, self.spec, None)
        monkeypatch.setattr(control, "_vivo", self.v)
        self.v.captura("iniciar", 1)
        self.tarde = tarde
        if tarde:
            def sin_cosecha(vivos=None, v=self.v):
                if vivos is not None:
                    v._vivos = vivos
            self.v.cosechar = sin_cosecha
        self.libres = list(range(max_reqs))
        self.vivos: dict[str, int] = {}
        # salidas verificadas que vio el worker, por pedido
        self.vistas: dict[str, int] = {}
        self.cap_en: dict[int, bool] = {}

    def tokens(self, d):
        a = int(self.rng.integers(0, d + 1)) if d else 0
        pool = np.array(list(range(100, 140)) + [PENSAR, CIERRA, ABRE_H, CIERRA_H,
                                                 7777])
        peso = np.ones(len(pool))
        peso[-5:] = [1.5, 1.5, 1.0, 1.0, 0.25]
        return [int(x) for x in self.rng.choice(pool, a + 1, p=peso / peso.sum())]

    def ejecutar(self, so):
        from vllm.v1.outputs import ModelRunnerOutput

        v = self.v
        for r in sorted(so.finished_req_ids | (so.preempted_req_ids or set())):
            if r in self.vivos:
                self.libres.append(self.vivos.pop(r))
        self.control.quitar(None, so)
        for nr in so.scheduled_new_reqs:
            slot = self.libres.pop(0)
            self.vivos[nr.req_id] = slot
            v.agregar(slot, nr.req_id, nr.prompt_token_ids, len(nr.prompt_token_ids),
                      nr.sampling_params)
        rids = list(so.num_scheduled_tokens)
        if not rids:
            return ModelRunnerOutput(req_ids=[], req_id_to_index={})
        draft = [len(so.scheduled_spec_decode_tokens.get(r, ())) for r in rids]
        # el oraculo de la ventana: este paso se lanza con la captura prendida o no
        self.cap_en[id(so)] = v.nivel > 0
        toks = [self.tokens(d) for d in draft]
        for r, d in zip(rids, draft):
            if d:
                self.vistas[r] = self.vistas.get(r, 0) + 1
        NV = self.P + 1
        smp = torch.tensor([t + [-1] * (NV - len(t)) for t in toks])
        ib = _lote(rids, [self.vivos[r] for r in rids], draft, [0] * len(rids),
                   [so.num_scheduled_tokens[r] for r in rids])
        v.verificado(ib, smp, torch.tensor([len(t) for t in toks]), self.vivos)
        _proponer(v, self.spec, ib, self.g, self.vivos, self.pen)
        return ModelRunnerOutput(
            req_ids=rids, req_id_to_index={r: i for i, r in enumerate(rids)},
            sampled_token_ids=toks, logprobs=None, prompt_logprobs_dict={},
            pooler_output=[])

    def salida(self, mro):
        """``AsyncOutput.get_output``: cosecha lo terminado y pone vivo_stats."""
        if self.tarde:
            self.control.Vivo.cosechar(self.v)
        mro.vivo_stats = self.v.estadisticas()


def _correr(sched, w, abortar, ordenes=None, en_captura=None):
    """El bucle de ``EngineCore.step_with_batch_queue`` con una cola de 2: programa
    y lanza mientras la cola no este llena; despues espera la salida mas vieja,
    procesa los abortos que llegaron (``_process_aborts_queue``) y la entrega al
    planificador. ``abortar``: vuelta -> ids a abortar en esa vuelta; ``ordenes``:
    vuelta -> funcion (p. ej. prender o apagar la captura) al empezar esa vuelta;
    ``en_captura``: lista donde van las ``SpecDecodingStats`` de los pasos lanzados
    con la captura prendida (el oraculo de ``captura_pasos``)."""
    from collections import deque

    from vllm.v1.request import RequestStatus

    cola: deque = deque()
    spec_st, vivo_st, entregados = [], [], 0
    vuelta = 0
    while sched.has_requests() or cola:
        vuelta += 1
        assert vuelta < 5000
        if ordenes and vuelta in ordenes:
            ordenes.pop(vuelta)()
        if sched.has_requests():
            so = sched.schedule()
            cola.appendleft((so, w.ejecutar(so)))
            if len(cola) < 2 and (so.total_num_scheduled_tokens > 0
                                  or sched.has_requests()):
                continue
        so, mro = cola.pop()
        w.salida(mro)
        for r in abortar.pop(vuelta, ()):
            sched.finish_requests(r, RequestStatus.FINISHED_ABORTED)
        for eco in sched.update_from_output(so, mro).values():
            entregados += sum(len(o.new_token_ids) for o in eco.outputs)
            if eco.scheduler_stats is not None:
                spec_st.append(eco.scheduler_stats.spec_decoding_stats)
                vivo_st.append(eco.scheduler_stats.vivo_stats)
                if en_captura is not None and w.cap_en.get(id(so)):
                    en_captura.append(eco.scheduler_stats.spec_decoding_stats)
    return spec_st, vivo_st, entregados


@pytest.mark.parametrize("P", [5, 7])
@pytest.mark.parametrize("tarde", [False, True])
def test_cuentas_del_planificador(vivo_env, monkeypatch, P, tarde):
    """Sumas exactas contra ``vllm:spec_decode_*`` y ``generation_tokens`` con el
    planificador asincrono de verdad: fin por largo, por parada (con tokens
    recortados) y aborto con dos pasos en vuelo. La captura: una fila por salida
    contada, las que el planificador tiro como ``tirado``, y por tramo y grupo las
    mismas cuentas que el planificador."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    from tests.v1.core.utils import create_requests, create_scheduler

    from vllm.idiotsavant.vivo import opciones
    from vllm.idiotsavant.vivo.metricas import NG
    from vllm.v1.request import RequestStatus

    sched = create_scheduler(async_scheduling=True, num_speculative_tokens=P,
                             speculative_method="ngram_gpu", max_num_seqs=8)
    assert sched.vivo_cuenta is not None
    largos = create_requests(num_requests=4, max_tokens=23, stop_token_ids=[7777],
                             req_ids=[f"chatcmpl-l{i}-0123abcd" for i in range(4)])
    abortados = create_requests(num_requests=2, max_tokens=400,
                                req_ids=[f"chatcmpl-a{i}-0123abcd" for i in range(2)])
    for r in largos + abortados:
        sched.add_request(r)
    w = _Worker(P, 8, tarde, monkeypatch, semilla=P * 10 + tarde)
    spec_st, vivo_st, entregados = _correr(
        sched, w, {9: [abortados[0].request_id], 14: [abortados[1].request_id]})
    estados = {r.request_id: r.status for r in largos + abortados}
    assert estados[abortados[0].request_id] == RequestStatus.FINISHED_ABORTED
    assert estados[abortados[1].request_id] == RequestStatus.FINISHED_ABORTED
    assert RequestStatus.FINISHED_LENGTH_CAPPED in estados.values()

    sp, vv = _cuentas_spec(spec_st, P), _cuentas_vivo(vivo_st, P)
    assert sp["pasos"] > 20, sp
    assert sum(vv["pasos"]) == sp["pasos"], (vv, sp)
    assert sum(vv["propuestos"]) == sp["propuestos"], (vv, sp)
    assert sum(vv["aceptados"]) == sp["aceptados"], (vv, sp)
    assert vv["pos"][:P] == sp["pos"], (vv, sp)
    assert vv["tokens"] == entregados
    # el worker vio salidas que el planificador tiro (paso en vuelo al terminar)
    tiradas = sum(w.vistas.values()) - sp["pasos"]
    assert tiradas >= 2, (w.vistas, sp)

    v = w.v
    if tarde:
        w.control.Vivo.cosechar(v)
    c = v.estado()["cierre"]
    assert v.tiradas == tiradas and c["descartes"]["tirado"] == tiradas, c
    assert c["retenidas"] == 0 and not v._por_cerrar and c["cierra"], c
    assert v.estado()["retener_corto"] == 0
    escritor = v.escritor
    v.captura("parar")
    escritor._hilo.join(10)
    assert escritor.error is None
    metas = [np.load(p / "meta.npy") for p in
             sorted((vivo_env / "corridas").glob("*/pasos/*"))]
    m = np.concatenate(metas) if metas else np.zeros(0)
    # una fila por salida contada, y por tramo y grupo lo mismo que el planificador
    assert len(m) == sp["pasos"], (len(m), sp)
    for t in range(len(opciones.TRAMOS)):
        for g in range(NG):
            sel = (m["tramo"] == t) & (m["grupo"] == g)
            assert sel.sum() == vv["pasos"][t * NG + g], (t, g)
            assert m["n_prop"][sel].sum() == vv["propuestos"][t * NG + g], (t, g)
            assert m["n_acept"][sel].sum() == vv["aceptados"][t * NG + g], (t, g)
    # el lector de la revision (vivo_revisar_corrida.py): formas del contrato (con
    # pen_prompt y pen_cuenta) y el contador exacto con las cuentas del planificador
    import vivo_revisar_corrida as vr

    monkeypatch.setattr(vr, "H", w.spec.hidden_size)
    for p in sorted((vivo_env / "corridas").glob("*/pasos/*")):
        assert vr.leer_fragmento(p, P)[1] == [], p
    ultimas = [s for s in vivo_st + [v.estadisticas()] if s is not None]
    d_filas = sum(s.captura_filas for s in ultimas)
    d_desc = {}
    for s in ultimas:
        for k, x in s.captura_descartes.items():
            d_desc[k] = d_desc.get(k, 0) + x
    assert d_desc.get("tirado", 0) == tiradas
    assert d_filas == len(m) and not any(d_desc.get(k, 0) for k in vr.ESCRITOR)
    # las cuentas de la captura (toda la corrida) en la ficha: iguales a spec_decode
    cuentas = v.capturas[0]["cuentas"]
    assert json.loads((v_carpeta(vivo_env) / "ficha.json").read_text())[
        "capturas"][0]["cuentas"] == cuentas
    assert (cuentas["pasos"], cuentas["aceptados"]) == (sp["pasos"],
                                                       sp["aceptados"]), cuentas
    ok, texto = vr.contador_ficha(len(m), int(m["n_acept"].sum()), [cuentas], 0)
    assert ok, texto
    assert not vr.contador_ficha(len(m) - 1, int(m["n_acept"].sum()), [cuentas],
                                 0)[0]
    grupos = {g for g in range(NG) if any(vv["pasos"][t * NG + g] for t in range(3))}
    fila(f"vivo planificador ok  P={P} cosecha {'tarde' if tarde else 'en el paso'}: "
         f"{sp['pasos']} pasos, {sp['propuestos']} propuestos, {sp['aceptados']} "
         f"aceptados y {entregados} tokens iguales a spec_decode y a lo entregado; "
         f"{len(m)} filas, {tiradas} tiradas; {len(grupos)} grupos")


def v_carpeta(vivo_env):
    (c,) = sorted((vivo_env / "corridas").iterdir())
    return c


@pytest.mark.parametrize("tarde", [False, True])
def test_captura_con_pedidos_en_curso_al_prender_y_al_apagar(vivo_env, monkeypatch,
                                                            tarde):
    """La captura se prende y se apaga con pedidos en curso (y uno que termina
    con pasos en vuelo despues de apagar). ``captura_pasos`` y ``captura_aceptados``
    son exactamente los de ``SpecDecodingStats`` de los pasos lanzados con la
    captura prendida (oraculo del bucle), y ``pasos = filas + retenida +
    sin_propuesta``; las filas en disco son las puestas y su ``n_acept`` el de
    ellas. Hay verificaciones sin propuesta (los pedidos en curso al prender)."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    import vivo_revisar_corrida as vr
    from tests.v1.core.utils import create_requests, create_scheduler

    P = 5
    sched = create_scheduler(async_scheduling=True, num_speculative_tokens=P,
                             speculative_method="ngram_gpu", max_num_seqs=8)
    reqs = create_requests(num_requests=4, max_tokens=60, stop_token_ids=[7777],
                           req_ids=[f"chatcmpl-c{i}-0123abcd" for i in range(4)])
    for r in reqs:
        sched.add_request(r)
    w = _Worker(P, 8, tarde, monkeypatch, semilla=77 + tarde)
    v = w.v
    v.captura("parar")
    en_cap: list = []
    ordenes = {6: lambda: v.captura("iniciar", 1), 15: lambda: v.captura("parar")}
    spec_st, _, _ = _correr(sched, w, {17: [reqs[0].request_id]}, ordenes, en_cap)
    if tarde:
        w.control.Vivo.cosechar(v)
    assert not ordenes
    caps = v.capturas
    assert len(caps) == 2 and "cuentas" in caps[1], caps
    c = caps[1]["cuentas"]
    o = _cuentas_spec(en_cap, P)
    assert 0 < o["pasos"] < _cuentas_spec(spec_st, P)["pasos"]
    assert (c["pasos"], c["aceptados"]) == (o["pasos"], o["aceptados"]), (c, o)
    assert c["pasos"] == c["filas"] + c["retenida"] + c["sin_propuesta"], c
    assert c["sin_propuesta"] > 0 and c["desalineadas"] == 0, c
    # ``parar`` no espera al hilo del escritor (esperar=0): antes de leer el disco,
    # que terminen los escritores que quedan (como en test_cuentas_del_planificador;
    # los ya terminados salen de ``_viejos`` al cosechar)
    escritores = v._viejos + ([v.escritor] if v.escritor is not None else [])
    for e in escritores:
        e._hilo.join(30)
        assert not e._hilo.is_alive() and e.error is None
    carpetas = sorted((vivo_env / "corridas").glob("*/pasos/*"))
    assert carpetas and not [p for p in carpetas if p.name.endswith(".parcial")]
    metas = [np.load(p / "meta.npy") for p in carpetas]
    m = np.concatenate(metas)
    monkeypatch.setattr(vr, "H", w.spec.hidden_size)
    ok, texto = vr.contador_ficha(len(m), int(m["n_acept"].sum()),
                                  [caps[0]["cuentas"], c], 0)
    assert ok, texto
    fila(f"vivo ventana ok  cosecha {'tarde' if tarde else 'en el paso'}: captura "
         f"prendida y apagada con pedidos en curso; captura_pasos {c['pasos']} y "
         f"aceptados {c['aceptados']} = spec_decode de esos pasos; {c['filas']} "
         f"filas, {c['retenida']} retenidas, {c['sin_propuesta']} sin propuesta")


def test_retener_corto_deja_rastro(vivo_env, monkeypatch):
    """Si ``RETENER`` no alcanza, las filas de salidas tiradas que ya salieron como
    buenas se cuentan en ``retener_corto`` (``/vivo/estado``): con ``RETENER`` 0
    todas salen al toque y cada tirada tiene que aparecer ahi."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    from tests.v1.core.utils import create_requests, create_scheduler

    from vllm.idiotsavant.vivo import control

    monkeypatch.setattr(control, "RETENER", 0)
    P = 5
    sched = create_scheduler(async_scheduling=True, num_speculative_tokens=P,
                             speculative_method="ngram_gpu", max_num_seqs=8)
    reqs = create_requests(num_requests=3, max_tokens=400,
                           req_ids=[f"chatcmpl-r{i}-0123abcd" for i in range(3)])
    for r in reqs:
        sched.add_request(r)
    w = _Worker(P, 8, False, monkeypatch, semilla=3)
    spec_st, _, _ = _correr(sched, w, {9: [reqs[0].request_id],
                                       14: [reqs[1].request_id, reqs[2].request_id]})
    pasos = _cuentas_spec(spec_st, P)["pasos"]
    tiradas = sum(w.vistas.values()) - pasos
    assert tiradas >= 2 and w.v.tiradas == tiradas
    assert w.v.estado()["retener_corto"] == tiradas
    fila(f"vivo retener ok  con RETENER 0, {tiradas} filas de salidas tiradas "
         "escritas como buenas quedan en retener_corto")


def test_registro_de_la_api(vivo_env):
    from vllm.idiotsavant.vivo import corrida, opciones

    r = corrida.registro_api()
    i, pc = r.entrada("chatcmpl-x1", "build", "high")
    j, _ = r.entrada("chatcmpl-x2", None, None)
    assert (i, j) == (0, 1) and pc == opciones.por_ciento_control()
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
    assert pedidos[0]["control_por_ciento"] == pc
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
    # el indice y el por ciento de control vigente viajan en extra_args sin tocar
    # lo demas
    sp = types.SimpleNamespace(extra_args={"kv_transfer_params": {"a": 1}})
    req = types.SimpleNamespace(kv_transfer_params={"session_agent": "plan"},
                                reasoning_effort="low")
    corrida.entrada_chat(req, "chatcmpl-x3", sp)
    assert sp.extra_args == {"kv_transfer_params": {"a": 1},
                             opciones.CLAVE_PEDIDO: 2,
                             opciones.CLAVE_CONTROL: r.por_ciento}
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
    ac.paso(0, 1, True, 5, 3, 4)
    ac.paso(2, 0, False, 0, 0, 1)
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
    # A2: los cuerpos rechazados (400) tambien dejan su evento, con el motivo
    evs = [json.loads(x) for x in
           (corrida.carpeta(crear=False) / "eventos.jsonl").read_text().splitlines()]
    assert len(evs) == 3 and all(e["resultado"]["rechazo"] for e in evs[:2])
    ev = evs[-1]
    assert ev["motivo"] == "prueba" and ev["despues"] == {"nivel": 2}
    fila("vivo rutas ok  /vivo/estado y /vivo/captura con la clave (401 sin ella, 400 "
         "con un cuerpo malo); evento anotado")


def test_volcar_fallido_deja_la_capa(vivo_env):
    """``volcar`` only writes to disk: when it fails the API returns the error and
    does not send the layer back to slot 0 (the other actions still do)."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from vllm.idiotsavant.vivo import rutas

    pedidas = []

    class Motor:
        async def collective_rpc(self, method, timeout=None, args=(), kwargs=None):
            o = args[0]
            pedidas.append(dict(o))
            if o.get("accion") in ("volcar", "tope"):
                raise RuntimeError("falla de prueba")
            return [{"rango": r, "antes": {"usar": 1}, "despues": {"usar": 0}}
                    for r in (0, 1)]

    app = FastAPI()
    app.state.args = types.SimpleNamespace(api_key="clave", admin_api_key=None)
    app.state.engine_client = Motor()
    rutas.registrar(app)
    c = TestClient(app)
    h = {"Authorization": "Bearer clave"}
    r = c.post("/vivo/corrector", headers=h, json={"accion": "volcar"})
    assert r.status_code == 500, r.text
    assert [p.get("accion") for p in pedidas] == ["volcar"]
    pedidas.clear()
    r = c.post("/vivo/corrector", headers=h, json={"accion": "tope", "tope": 2.0})
    assert r.status_code == 500, r.text
    assert [p.get("accion") for p in pedidas] == ["tope", "usar"]
    # ``esperar``: true by default (the panel), false from the live trainer
    pedidas.clear()
    r = c.post("/vivo/corrector", headers=h, json={"accion": "volcar",
                                                   "esperar": "no"})
    assert r.status_code == 400 and not pedidas
    c.post("/vivo/corrector", headers=h, json={"accion": "volcar", "esperar": False})
    assert pedidas[-1].get("accion") == "volcar"
    assert pedidas[-1].get("esperar") is False
    fila("vivo volcar ok  volcar fallido: error sin volver a la ranura 0; tope "
         "fallido: vuelta a la ranura 0; esperar validado")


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


def test_cabeza_instalada_despues_del_vivo(vivo_env, monkeypatch):
    """El orden real del arranque (fila 96): ``Vivo`` se construye en el
    ``__init__`` del runner y la capa int8 de la cabeza la instala despues
    ``borrador_w8_q4.preparar`` (``DFlash2Speculator.load_model``). Con
    ``VLLM_Q4_VIVO_CABEZA`` el constructor no exige la capa; ``estado`` y la orden
    ``cabeza`` la encuentran una vez instalada; sin instalar, ``estado`` da None
    (la fila ``cabeza rangos`` de ``vivo_engine`` da MAL) y la orden se rechaza."""
    import numpy as np

    from vllm.idiotsavant.vivo import cabeza_i8_formato as CF
    from vllm.idiotsavant.vivo import control
    from vllm.idiotsavant.vivo.cabeza_i8 import CabezaI8

    monkeypatch.setenv("VLLM_Q4_VIVO_CABEZA", "1")
    spec = _borrador_falso()
    v = control.Vivo(4, torch.device("cpu"), 0, spec, None)
    monkeypatch.setattr(control, "_vivo", v)
    assert v.cabeza is None and v.estado()["cabeza"] is None
    r = control.orden(v, {"tipo": "cabeza", "accion": "usar", "ranura": 0})
    assert "no esta instalada" in r["rechazo"]
    # lo que hace ``cabeza_i8.instalar`` al cargar el borrador
    spec._q4_cabeza = CabezaI8(4 * 5, torch.device("cpu"))
    assert v.cabeza is spec._q4_cabeza
    est = v.estado()["cabeza"]
    assert est["usar"] == 0 and est["uso_placa"] == 0 and est["filas"] == 0
    p = CF.cero()
    p["V"][0, 0] = 1
    r = control.orden(v, {"tipo": "cabeza", "accion": "cargar",
                          "pesos": CF.pesos_a_orden(p), "version": 3, "usar": True})
    assert r["rango"] == 0 and r["despues"]["usar"] == 1, r
    assert v.estado()["cabeza"]["version"] == 3
    assert np.array_equal(spec._q4_cabeza.pesos(1)["V"], p["V"])
    fila("cabeza: Vivo antes del borrador, la capa se encuentra al instalarse")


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


# --- A2: capa dinamica ---------------------------------------------------------------


def _bf16(x: np.ndarray) -> np.ndarray:
    """Redondeo de float32 a bf16 (al par mas cercano), en enteros: la referencia
    no usa torch."""
    b = np.ascontiguousarray(x, np.float32).view(np.uint32).astype(np.uint64)
    b = ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) << 16
    return b.astype(np.uint32).view(np.float32)


def _capa_referencia(h, A, B, alfa):
    """``bf16(h + alfa * bf16(bf16(h A) B))`` en numpy, una fila ``[P, H]``. Los
    valores de la prueba son multiplos de potencias de dos chicas: los productos en
    float64 son exactos, asi que el unico redondeo es el de cada etapa."""
    x = _bf16((h.astype(np.float64) @ A.astype(np.float64)).astype(np.float32))
    d = _bf16((x.astype(np.float64) @ B.astype(np.float64)).astype(np.float32))
    return _bf16(h.astype(np.float32) + np.float32(alfa) * d)


def _grilla(g, forma, paso, tope):
    """Valores ``k * paso`` con ``|k| <= tope`` (exactos en bf16)."""
    return (torch.randint(-tope, tope + 1, forma, generator=g).float() * paso)


@pytest.mark.parametrize("P", [5, 7])
def test_capa_contra_referencia_y_neutra_bit_a_bit(P):
    from vllm.idiotsavant.vivo import adaptador

    g = torch.Generator().manual_seed(11 + P)
    H, R, n = 64, adaptador.RANGO, 6
    A = torch.zeros(adaptador.RANURAS, H, R, dtype=torch.bfloat16)
    B = torch.zeros(adaptador.RANURAS, R, H, dtype=torch.bfloat16)
    for s, r in ((1, 32), (2, 4), (3, 1)):
        A[s, :, :r] = _grilla(g, (H, r), 1 / 16, 8).to(torch.bfloat16)
        B[s, :r] = _grilla(g, (r, H), 1 / 16, 8).to(torch.bfloat16)
    A[5] = float("nan")  # una ranura rota: con alfa 0 no se ve
    h = _grilla(g, (n, P, H), 1 / 8, 16).to(torch.bfloat16)
    # -0.0 e inf en una fila sin capa (alfa 0): tienen que salir tal cual
    h[3, 0, :4] = torch.tensor([-0.0, 0.0, float("inf"), -0.0])
    pedido = torch.tensor([0, 1, 2, 3, -1, 4], dtype=torch.int32)
    # por ranura de pedido (la 5 es la de descarte): alfa y ranura
    alfa = torch.tensor([0.37, 1.0, 0.5, 0.0, 0.25, 0.9], dtype=torch.float32)
    ranura = torch.tensor([1, 2, 3, 1, 0, 0], dtype=torch.int32)
    ranura[3] = 5
    out = adaptador.aplicar(h, pedido, alfa, ranura, A, B, 5)
    bits = lambda t: t.view(torch.int16)  # noqa: E731
    for i in range(n):
        r = int(pedido[i]) if pedido[i] >= 0 else 5
        a, s = float(alfa[r]), int(ranura[r])
        if a == 0 or s == 0:
            assert torch.equal(bits(out[i]), bits(h[i])), i
            continue
        ref = _capa_referencia(h[i].float().numpy(), A[s].float().numpy(),
                               B[s].float().numpy(), a)
        assert np.array_equal(out[i].float().numpy().view(np.uint32),
                              ref.view(np.uint32)), i
    cambiaron = sum(not torch.equal(bits(out[i]), bits(h[i])) for i in range(n))
    assert cambiaron == 3
    # alfa 0 en todo: los bits de entrada, aun con NaN en la ranura usada
    cero = adaptador.aplicar(h, pedido, torch.zeros(6), ranura, A, B, 5)
    assert torch.equal(bits(cero), bits(h))
    with pytest.raises(RuntimeError):
        adaptador.aplicar(h.float(), pedido, alfa, ranura, A, B, 5)
    fila(f"vivo capa ok  P={P}: 3 filas con capa (rango 32, 4 y 1) iguales bit a bit "
         "a la referencia en numpy; alfa 0, ranura 0 y ranura rota con alfa 0 dan los "
         "bits de entrada")


def _guardar_capa(ruta, A, B):
    from safetensors.torch import save_file

    save_file({"A": A.contiguous(), "B": B.contiguous()}, str(ruta))
    return str(ruta)


def _capa_chica(g, H=8, r=4, escala=1 / 64):
    A = _grilla(g, (H, r), escala, 4).to(torch.bfloat16)
    B = _grilla(g, (r, H), escala, 4).to(torch.bfloat16)
    return A, B


def _ids_por_grupo(opciones, n_vivo, n_control, por_ciento=50):
    """Ids internos: ``n_vivo`` del grupo vivo y ``n_control`` del de control."""
    out = {opciones.VIVO: [], opciones.CONTROL: []}
    quiero = {opciones.VIVO: n_vivo, opciones.CONTROL: n_control}
    for k in range(1000):
        rid = f"chatcmpl-g{k}-0123abcd"
        gr = opciones.grupo(opciones.id_externo(rid), por_ciento)
        if len(out[gr]) < quiero[gr]:
            out[gr].append(rid)
        if all(len(out[x]) == quiero[x] for x in out):
            return out[opciones.VIVO], out[opciones.CONTROL]
    raise AssertionError("sin ids de los dos grupos")


@pytest.mark.parametrize("P", [5, 7])
def test_ordenes_tablas_y_dos_rangos(vivo_env, monkeypatch, P):
    from vllm.idiotsavant.vivo import control, opciones

    monkeypatch.setattr(control, "_tau_instalada", lambda: True)
    g = torch.Generator().manual_seed(3 + P)
    specs = [_borrador_falso(p=P), _borrador_falso(p=P)]
    rangos = [control.Vivo(4, torch.device("cpu"), r, specs[r], None)
              for r in (0, 1)]
    v0 = rangos[0]
    NT = len(opciones.TRAMOS)
    # sin filtros compilados en el recorrido, el multiplicador de min_p se rechaza
    monkeypatch.setattr(control, "_minp_instalado", lambda: False)
    assert "rechazo" in v0.aplicar({"tipo": "minp", "tramos": [0],
                                    "valores": [2.0] * P})
    monkeypatch.setattr(control, "_minp_instalado", lambda: True)
    ptr = {k: specs[0]._q4_vivo[k].data_ptr() for k in ("A", "B")}
    ptr_t = (v0.temp.tabla.data_ptr(), v0.adap.alfa_tg.data_ptr(),
             v0.adap.ranura_tg.data_ptr())
    A1, B1 = _capa_chica(g)
    capa = _guardar_capa(vivo_env / "c1.safetensors", A1, B1)

    def a_los_dos(o):
        res = [v.aplicar(dict(o)) for v in rangos]
        if "rechazo" not in res[0]:
            assert res[0]["suma"] == res[1]["suma"], o
            assert res[0]["suma"]["espejo"] and res[0]["suma"]["ranura0_cero"]
        else:
            assert all("rechazo" in r for r in res), res
        return res[0]

    suma0 = v0.suma()
    rechazos = [
        {"tipo": "temperatura", "tramos": [3], "valores": [1.0] * P},
        {"tipo": "temperatura", "tramos": [0], "valores": [1.0] * (P - 1)},
        {"tipo": "temperatura", "tramos": [0], "valores": [1.0] * (P - 1) + [0.0]},
        {"tipo": "temperatura", "tramos": [0], "valores": [1.0] * (P - 1) + [True]},
        {"tipo": "temperatura", "tramos": [0],
         "valores": [1.0] * (P - 1) + [float("nan")]},
        {"tipo": "minp", "tramos": [0], "valores": [1.0] * (P - 1)},
        {"tipo": "minp", "tramos": [0],
         "valores": [1.0] * (P - 1) + [float("inf")]},
        {"tipo": "alfa", "tramos": [0], "alfa": 1.5},
        {"tipo": "alfa", "tramos": [0], "alfa": 0.5},               # ranura 0
        {"tipo": "alfa", "tramos": [0], "alfa": 0.5, "ranura": 2},  # vacia
        {"tipo": "alfa", "tramos": [0], "alfa": 0.5, "ranura": 8},
        {"tipo": "ranura", "ranura": 0, "version": 1, "archivo": capa},
        {"tipo": "ranura", "ranura": 1, "version": 0, "archivo": capa},
        {"tipo": "ranura", "ranura": 1, "version": 1, "archivo": "c1.safetensors"},
        {"tipo": "ranura", "ranura": 1, "version": 1, "archivo": capa,
         "sha256": "0" * 64},
        {"tipo": "borrar"},
    ]
    for o in rechazos:
        assert "rechazo" in a_los_dos(o), o
    # archivos que no sirven: claves, dtype, forma, H, no finitos, norma
    malos = {
        "claves": {"A": A1, "B": B1, "C": B1.clone()},
        "dtype": {"A": A1.float(), "B": B1.float()},
        "forma": {"A": A1, "B": B1[:2]},
        "oculto": {"A": torch.zeros(16, 4, dtype=torch.bfloat16),
                   "B": torch.zeros(4, 16, dtype=torch.bfloat16)},
        "nan": {"A": A1.clone().fill_(float("nan")), "B": B1},
        "norma": {"A": A1 * 512, "B": B1 * 512},
        "rango": {"A": torch.zeros(8, 33, dtype=torch.bfloat16),
                  "B": torch.zeros(33, 8, dtype=torch.bfloat16)},
    }
    from safetensors.torch import save_file

    for nombre, t in malos.items():
        ruta = vivo_env / f"malo_{nombre}.safetensors"
        save_file({k: x.contiguous() for k, x in t.items()}, str(ruta))
        r = a_los_dos({"tipo": "ranura", "ranura": 1, "version": 1,
                       "archivo": str(ruta)})
        assert "rechazo" in r, nombre
    assert v0.suma() == suma0  # nada cambio
    # temperatura con recorte
    r = a_los_dos({"tipo": "temperatura", "tramos": [0, 2],
                   "valores": [3.0] + [0.75] * (P - 2) + [0.05]})
    assert r["despues"]["recortados"] == [0, P - 1]
    assert r["tablas"]["tau_tramo"][0] == ([2.0] + [0.75] * (P - 2)
                                           + [float(np.float32(0.1))])
    assert r["tablas"]["tau_tramo"][1] == [1.0] * P
    # multiplicador de min_p: recorte a [1, 16], tabla de la placa (control en 1),
    # armado por pedido y vuelta con neutro
    r = a_los_dos({"tipo": "minp", "tramos": [1],
                   "valores": [0.5] + [4.0] * (P - 2) + [40.0]})
    assert r["despues"]["recortados"] == [0, P - 1]
    assert r["tablas"]["minp_tramo"][1] == [1.0] + [4.0] * (P - 2) + [16.0]
    assert r["tablas"]["minp_tramo"][0] == [1.0] * P
    assert r["suma"]["espejo"]
    assert torch.equal(v0.temp.minp_tabla[NT:], torch.ones(NT, P))
    a_los_dos({"tipo": "neutro"})
    assert v0.temp.foto_minp() == [[1.0] * P] * NT
    assert torch.equal(v0.temp.minp_tabla, torch.ones(2 * NT, P))
    # cargar y activar; cargar en una ranura en uso se rechaza; deshacer
    r = a_los_dos({"tipo": "ranura", "ranura": 1, "version": 3, "archivo": capa,
                   "id": "c1"})
    assert r["despues"]["version"] == 3 and r["antes"]["version"] == 0
    a_los_dos({"tipo": "alfa", "tramos": [1], "alfa": 0.5, "ranura": 1})
    assert "rechazo" in a_los_dos({"tipo": "ranura", "ranura": 1, "version": 4,
                                   "archivo": capa})
    antes = v0.suma()
    A2, B2 = _capa_chica(g, r=2)
    capa2 = _guardar_capa(vivo_env / "c2.safetensors", A2, B2)
    a_los_dos({"tipo": "ranura", "ranura": 2, "version": 1, "archivo": capa2,
               "id": "c2"})
    assert v0.suma() != antes
    assert v0.deshacer("otra")["deshecho"] is False
    for v in rangos:
        assert v.deshacer("c2")["deshecho"] is True
    assert v0.suma() == antes == rangos[1].suma()
    # tablas en el lugar: el grafo grabado lee las mismas direcciones
    assert {k: specs[0]._q4_vivo[k].data_ptr() for k in ("A", "B")} == ptr
    assert (v0.temp.tabla.data_ptr(), v0.adap.alfa_tg.data_ptr(),
            v0.adap.ranura_tg.data_ptr()) == ptr_t
    assert torch.equal(specs[0]._q4_vivo["A"][1, :, :4], A1)
    assert not specs[0]._q4_vivo["A"][1, :, 4:].any()
    assert not specs[0]._q4_vivo["A"][0].any() and not specs[0]._q4_vivo["B"][0].any()

    # armar y adaptar: pedido vivo en pensamiento y en respuesta, uno de control
    (viv0, viv1), (con,) = _ids_por_grupo(opciones, 2, 1)
    v0.agregar(0, viv0, [1, PENSAR], 2, _sp())
    v0.agregar(1, viv1, [1, 2], 2, _sp())
    v0.agregar(2, con, [1, 2], 2, _sp())
    a_los_dos({"tipo": "minp", "tramos": [0], "valores": [3.0] * P})
    monkeypatch.setattr(control, "_vivo", v0)
    v0.armar()
    tau = v0.temp.tau
    assert torch.equal(v0.minp_req[0], torch.full((P,), 3.0))
    for i in (1, 2, 4):  # respuesta, control y descarte
        assert torch.equal(v0.minp_req[i], torch.ones(P))
    assert torch.equal(v0.tau_req[0], torch.from_numpy(tau[0]))
    assert torch.equal(v0.tau_req[1], torch.ones(P))
    assert torch.equal(v0.tau_req[2], torch.ones(P))   # control
    assert torch.equal(v0.tau_req[4], torch.ones(P))   # descarte
    # (la ranura de pedido 3 esta libre: no se mira)
    assert [v0.alfa_req.tolist()[i] for i in (0, 1, 2, 4)] == [0.0, 0.5, 0.0, 0.0]
    assert [v0.ranura_req.tolist()[i] for i in (0, 1, 2, 4)] == [0, 1, 0, 0]
    spec = specs[0]
    spec.sample_idx_mapping[:3 * P] = torch.arange(3).repeat_interleave(P)
    h = _grilla(g, (3, P, 8), 1 / 8, 16).to(torch.bfloat16)
    out = control.adaptar(spec, h, 3)
    bits = lambda t: t.view(torch.int16)  # noqa: E731
    assert torch.equal(bits(out[0]), bits(h[0])) and torch.equal(bits(out[2]),
                                                                 bits(h[2]))
    ref = _capa_referencia(h[1].float().numpy(), A1.float().numpy(),
                           B1.float().numpy(), 0.5)
    assert np.array_equal(out[1].float().numpy().view(np.uint32), ref.view(np.uint32))
    # neutro: todo vuelve a los bits de entrada
    r = a_los_dos({"tipo": "neutro"})
    assert r["despues"] == {"tau_tramo": [[1.0] * P] * 3,
                            "minp_tramo": [[1.0] * P] * 3, "alfa_tramo": [0.0] * 3}
    v0.armar()
    assert torch.equal(v0.minp_req, torch.ones_like(v0.minp_req))
    assert torch.equal(bits(control.adaptar(spec, h, 3)), bits(h))
    assert torch.equal(v0.tau_req, torch.ones_like(v0.tau_req))
    est = rangos[1].estado()
    assert est["suma"] == v0.suma() and est["cierre"] is None
    assert est["posiciones"] == P and est["version_ranura"][1] == 3
    fila(f"vivo ordenes A2 ok  P={P}: {len(rechazos) + len(malos)} rechazos sin "
         "cambiar nada; recorte de tau; ranura en uso rechazada; deshacer; dos "
         "rangos con la misma suma; tablas en el lugar; armar y adaptar por grupo y "
         "tramo; neutro da los bits de entrada")


def test_memoria_ventana_cuentas_y_ordenes(vivo_env, monkeypatch):
    """Memoria corta (``memoria.py``): la ventana de cada pedido es exactamente lo
    emitido (los ultimos N, sin el prompt), igual en los dos rangos; vuelve con lo
    generado tras un desalojo; las filas sin pedido no tocan a nadie; las cuentas
    comparan lo que eligio la cabeza con lo emitido por posicion; beta y
    decaimiento por orden con suma, recorte, control en 0, deshacer y neutro.
    Apagada: ni ventana ni orden."""
    from vllm.idiotsavant import vocab_borrador
    from vllm.idiotsavant.vivo import control, memoria, opciones

    # lo que instala preparar_borrador vuelve al salir de la prueba
    monkeypatch.setattr(vocab_borrador, "EMPUJE", None)
    monkeypatch.setattr(memoria, "_instalada", False)
    P, N = 3, 32
    apagada = control.Vivo(4, torch.device("cpu"), 0, _borrador_falso(p=P), None)
    assert apagada.mem is None
    assert "rechazo" in apagada.aplicar({"tipo": "memoria", "tramos": [0],
                                         "beta": [1.0] * P})
    monkeypatch.setenv("VLLM_Q4_VIVO_MEMORIA_N", str(N))
    rangos = [control.Vivo(4, torch.device("cpu"), r, _borrador_falso(p=P), None)
              for r in (0, 1)]
    (viv0, viv1), (con,) = _ids_por_grupo(opciones, 2, 1)
    previo = [7, 8, 9] * 15  # lo generado antes de un desalojo (45 > N)
    for v in rangos:
        v.agregar(0, viv0, [1, 2], 2, _sp())
        v.agregar(1, viv1, [1, 2, 3] + previo, 3, _sp())
        v.agregar(2, con, [1, 2], 2, _sp())
    emitidos = {0: [], 1: list(previo), 2: []}
    g = torch.Generator().manual_seed(11)
    for paso in range(30):
        # filas: pedidos 0..2 en otro orden y una de relleno (-1)
        idx = torch.tensor([2, -1, 0, 1], dtype=torch.int32)
        smp = torch.randint(0, 50, (4, P + 1), generator=g, dtype=torch.int64)
        ns = torch.randint(0, P + 2, (4,), generator=g, dtype=torch.int32)
        for i, r in enumerate(idx.tolist()):
            if r >= 0:
                emitidos[r] += smp[i, :int(ns[i])].tolist()
        lote = types.SimpleNamespace(num_reqs=4, idx_mapping=idx)
        rangos[1].verificado(lote, smp, ns, None)
        rangos[0].mem.anotar(idx, smp, ns, rangos[0].grupo_req, rangos[0].tramo_req)
    m0, m1 = rangos[0].mem, rangos[1].mem
    for r in (0, 1, 2):
        # las ultimas N palabras distintas, por su ultima aparicion (vida 0:
        # desalojo de la menos reciente), puntaje 1
        ultima: dict[int, int] = {}
        for i_, t_ in enumerate(emitidos[r]):
            ultima.pop(t_, None)
            ultima[t_] = i_
        esperado = list(ultima.items())[-N:]
        ids, ult, punt = m0.ventana(r)
        assert ids == [x[0] for x in esperado], r
        assert ult == [x[1] for x in esperado], r
        assert punt == [1.0] * len(ids)
        assert int(m0.largo[r]) == len(emitidos[r])
    for a_ in ("ids", "ult", "punt", "largo"):
        assert torch.equal(getattr(m0, a_)[:4], getattr(m1, a_)[:4]), a_
    # al reentrar, la ranura se vacia
    rangos[0].agregar(0, viv0, [1, 2], 2, _sp())
    assert m0.ventana(0) == ([], [], []) and int(m0.largo[0]) == 0

    # puntaje por palabra (vida 10): 5 en 0 y en 2 -> 2^(-2/10) + 1
    m0.reiniciar(3)
    m0.vida_req[3] = 10.0
    sin_c = torch.zeros(5, dtype=torch.int32)
    m0.anotar(torch.tensor([3], dtype=torch.int32), torch.tensor([[5, 6, 5, 0]]),
              torch.tensor([3], dtype=torch.int32), sin_c, sin_c)
    ids, ult, punt = m0.ventana(3)
    assert ids == [6, 5] and ult == [1, 2]
    assert punt[0] == 1.0 and abs(punt[1] - (2 ** -0.2 + 1)) < 1e-6
    # desalojo por puntaje: 100 dos veces al principio (puntaje ~2), despues 31
    # distintas (llena con N=32); la 200 saca a la 101 (puntaje 1 decaido), no a
    # la 100 (la menos reciente)
    m0.reiniciar(3)
    m0.vida_req[3] = 1000.0
    seq = [100, 100] + list(range(101, 132)) + [200]
    for i_ in range(0, len(seq), 4):
        tr = seq[i_:i_ + 4]
        m0.anotar(torch.tensor([3], dtype=torch.int32),
                  torch.tensor([tr + [0] * (4 - len(tr))]),
                  torch.tensor([len(tr)], dtype=torch.int32), sin_c, sin_c)
    ids, ult, punt = m0.ventana(3)
    assert 101 not in ids and 100 in ids and 200 in ids and len(ids) == N
    m0.vida_req[3] = 0.0
    m0.reiniciar(3)

    # cuentas: el pedido 1 (vivo) tenia candidatos en las 3 posiciones; emite 2
    # tokens: el 0 (aceptada) esta en los 16 con w > 0 y su valor sin w queda
    # debajo del 16.o (cota de los que entraron por beta), el 1 (rechazo) no esta
    # en los 16 pero si en la ventana. El 2 (control) no tenia borrador: no cuenta.
    m0.cuentas.zero_()
    m0.reiniciar(1, [7, 8, 9])
    t1 = int(rangos[0].tramo_req[1])
    m0.beta_req[1] = 2.0
    m0.forma_req[1] = 0
    m0.cand_req[1] = torch.arange(3 * 16, dtype=torch.int32).view(3, 16) + 100
    m0.cand_req[1, 0, 5] = 7
    m0.val_req[1, 0] = 9.0
    m0.val_req[1, 0, 5] = 10.0
    idx = torch.tensor([1, 2], dtype=torch.int32)
    smp = torch.tensor([[7, 8, 1, 1], [3, 0, 0, 0]])
    ns = torch.tensor([2, 1], dtype=torch.int32)
    # el borrador propuso 7 (aceptada, en la ventana: empujada) y 9 (rechazada,
    # en la ventana: empujada, el costo)
    borr = torch.full((m0.ids3.shape[0], P), -1, dtype=torch.int64)
    borr[1, 0], borr[1, 1] = 7, 9
    m0.anotar(idx, smp, ns, rangos[0].grupo_req, rangos[0].tramo_req, borr)
    c = m0.cuentas
    # [aceptada | rechazo]: emitidas, en_ventana, en_16, con_beta, por_beta,
    # borrador_empujado, marcado_corr (0: corr apagada), borrador,
    # borrador_por_beta (7 estaba en los 16 solo por el empujon), fuera_16 (8 en la
    # lista y fuera de los 16)
    # y borrador_marcado_corr (0: corr apagada)
    assert c[opciones.VIVO, t1, 0, 0].tolist() == [1, 1, 1, 1, 1, 1, 0, 1, 1, 0, 0]
    assert c[opciones.VIVO, t1, 1, 1].tolist() == [1, 1, 0, 0, 0, 1, 0, 1, 0, 1, 0]
    assert int(c.sum()) == 13
    assert (m0.cand_req[1:3, :, 0] == -1).all()   # verificados: propuesta consumida
    res = m0.resumen()
    assert res["cuentas"][3] == "aceptada_con_beta"
    assert res["cuentas"][16] == "rechazo_borrador_empujado"
    assert res[f"vivo/{opciones.TRAMOS[t1]}"]["total"] == [
        1, 1, 1, 1, 1, 1, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 1, 0, 1, 0, 1, 0]
    por = res[f"vivo/{opciones.TRAMOS[t1]}"]["por_nombre"]
    assert por["aceptada_borrador_por_beta"] == 1 and por["rechazo_fuera_16"] == 1
    m0.beta_req.zero_()
    m0.forma_req.zero_()

    # ordenes beta en los dos rangos
    def a_los_dos(o):
        res = [v.aplicar(dict(o)) for v in rangos]
        if "rechazo" not in res[0]:
            assert res[0]["suma"] == res[1]["suma"] and res[0]["suma"]["espejo"]
        else:
            assert all("rechazo" in r for r in res), res
        return res[0]

    suma0 = rangos[0].suma()
    # sin la cabeza instalada, la orden se rechaza
    monkeypatch.setattr(control, "_memoria_instalada", lambda: False)
    assert "rechazo" in a_los_dos({"tipo": "memoria", "tramos": [0],
                                   "beta": [1.0] * P})
    monkeypatch.setattr(control, "_memoria_instalada", lambda: True)
    for o in ({"tipo": "memoria", "tramos": [0]},
              {"tipo": "memoria", "tramos": [0], "beta": [1.0] * (P - 1)},
              {"tipo": "memoria", "tramos": [0], "beta": [1.0, -1.0, 0.0]},
              {"tipo": "memoria", "tramos": [0],
               "decaimiento": [1.0, float("nan"), 0.0]},
              {"tipo": "memoria", "tramos": [3], "beta": [1.0] * P},
              {"tipo": "memoria", "tramos": [0], "forma": "otra"},
              {"tipo": "memoria", "tramos": [0], "vida": -1.0},
              {"tipo": "memoria", "tramos": [0], "siembra": -1},
              {"tipo": "memoria", "tramos": [0], "siembra": 2.5}):
        assert "rechazo" in a_los_dos(o), o
    assert rangos[0].suma() == suma0
    r = a_los_dos({"tipo": "memoria", "tramos": [2], "beta": [9.0, 2.0, 0.0],
                   "decaimiento": [16.0, 0.0, 5000.0], "forma": "lista",
                   "vida": 100000.0, "siembra": 5000, "id": "b1"})
    assert r["despues"]["recortados"] == {"beta": [0], "decaimiento": [2],
                                          "forma": [], "vida": [0], "siembra": [0]}
    assert r["tablas"]["siembra_tramo"] == [0, 0, opciones.MEMORIA_N_MAX]
    assert r["tablas"]["beta_tramo"][2] == [8.0, 2.0, 0.0]
    assert r["tablas"]["decaimiento_tramo"][2] == [16.0, 0.0, 2048.0]
    assert r["tablas"]["forma_tramo"] == ["decae", "decae", "lista"]
    assert r["tablas"]["vida_tramo"] == [0.0, 0.0, opciones.VIDA_MAX]
    assert rangos[0].suma() != suma0
    NT = len(opciones.TRAMOS)
    for t_ in m0.tablas():
        assert not t_[NT:].any()
    # armar: el pedido vivo en herramienta lleva beta, forma y vida; control y
    # descarte en 0
    rangos[0].tramo_req[1] = 2
    rangos[0].tramo_req[2] = 2
    rangos[0].armar()
    assert m0.beta_req[1].tolist() == [8.0, 2.0, 0.0]
    assert m0.dec_req[1].tolist() == [16.0, 0.0, 2048.0]
    assert int(m0.forma_req[1]) == 2 and float(m0.vida_req[1]) == opciones.VIDA_MAX
    assert not m0.beta_req[2].any() and not m0.beta_req[4].any()
    assert int(m0.forma_req[2]) == 0 and float(m0.vida_req[2]) == 0.0
    for v in rangos:
        assert v.deshacer("b1")["deshecho"] is True
    assert rangos[0].suma() == suma0 == rangos[1].suma()
    a_los_dos({"tipo": "memoria", "tramos": [0, 1], "beta": [3.0] * P,
               "forma": "plana", "vida": 50})
    # agregar con la siembra (la misma en los tres tramos): el vivo siembra las
    # ultimas palabras distintas del prompt, el control no; igual en los dos rangos
    a_los_dos({"tipo": "memoria", "tramos": [0, 1, 2], "siembra": 4})
    for v in rangos:
        v.agregar(1, viv1, [11, 12, 13, 12, 14, 15], 6, _sp())
        v.agregar(2, con, [11, 12, 13, 12, 14, 15], 6, _sp())
    assert m0.ventana(1)[0] == [13, 12, 14, 15] and m0.ventana(2)[0] == []
    for a_ in ("ids", "ult", "punt"):   # las ranuras 1 y 2, iguales en los dos
        assert torch.equal(getattr(m0, a_)[1:3], getattr(rangos[1].mem, a_)[1:3]), a_
    # n en caliente: los pedidos que entran despues usan esos lugares (los dos
    # grupos); fuera de [16, N] rechazada; con suma y deshacer
    assert m0.n_req[1:3, 0].tolist() == [N, N]
    for malo in (15, N + 1, 20.0, True):
        o = {"tipo": "memoria", "tramos": [0], "n": malo}
        assert "rechazo" in a_los_dos(o), malo
    suma_n = rangos[0].suma()
    r = a_los_dos({"tipo": "memoria", "tramos": [0, 1, 2], "n": 20, "id": "n1"})
    assert r["tablas"]["n_tramo"] == [20] * NT
    assert rangos[0].suma() != suma_n and rangos[0].suma() == rangos[1].suma()
    for v in rangos:
        v.agregar(1, viv1, [11, 12], 2, _sp())
        v.agregar(2, con, [11, 12], 2, _sp())
    assert m0.n_req[1:3, 0].tolist() == [20, 20]
    assert rangos[1].mem.n_req[1:3, 0].tolist() == [20, 20]
    for v in rangos:
        assert v.deshacer("n1")["deshecho"] is True
    assert rangos[0].suma() == suma_n and m0.n_uso.tolist() == [N] * NT
    a_los_dos({"tipo": "memoria", "tramos": [0, 1, 2], "n": 20})
    r = a_los_dos({"tipo": "neutro"})
    assert r["tablas"]["n_tramo"] == [N] * NT
    # listas por tramo y cruce: por tramo de entrada (listas) y de la propuesta
    # (cruce, por armar); rechazos; suma, deshacer y neutro
    for malo in ({"listas": "otra"}, {"cruce": 1.5}, {"cruce": -0.1},
                 {"cruce": True}):
        assert "rechazo" in a_los_dos({"tipo": "memoria", "tramos": [0], **malo})
    # n por tramo: con listas por tramo, cada lista con el n de su tramo
    a_los_dos({"tipo": "memoria", "tramos": [2], "n": 16})
    suma_l = rangos[0].suma()
    r = a_los_dos({"tipo": "memoria", "tramos": [0, 1, 2], "listas": "por_tramo",
                   "cruce": 0.25, "id": "l1"})
    assert r["tablas"]["listas_tramo"] == ["por_tramo"] * NT
    assert r["tablas"]["cruce_tramo"] == [0.25] * NT
    for v in rangos:
        v.agregar(1, viv1, [11, 12], 2, _sp())
        v.armar()
    assert m0.n_req[1].tolist() == [N, N, 16]
    assert int(m0.modo_req[1]) == 1 and int(rangos[1].mem.modo_req[1]) == 1
    assert float(m0.cruce_req[1]) == 0.25
    assert int(m0.tramo_m[1]) == int(rangos[0].tramo_req[1])
    for v in rangos:
        assert v.deshacer("l1")["deshecho"] is True
    assert rangos[0].suma() == suma_l
    r = a_los_dos({"tipo": "neutro"})
    assert r["tablas"]["listas_tramo"] == ["compartida"] * NT
    assert r["tablas"]["cruce_tramo"] == [0.0] * NT
    assert r["despues"]["beta_tramo"] == [[0.0] * P] * NT
    assert r["despues"]["forma_tramo"] == ["decae"] * NT
    assert r["tablas"]["vida_tramo"] == [0.0] * NT
    assert r["tablas"]["siembra_tramo"] == [0] * NT
    rangos[0].armar()
    assert not m0.beta_req.any() and not m0.dec_req.any() and not m0.vida_req.any()
    from vllm.idiotsavant.vivo import rutas

    assert "memoria" in rutas.TABLAS
    assert rutas.ORDENES["memoria"]({"tramo": "herramienta", "beta": [1, 2, 0]}) == {
        "tipo": "memoria", "tramos": [2], "beta": [1, 2, 0]}
    assert rutas.ORDENES["memoria"]({"tramo": 0, "forma": "lista", "vida": 300}) == {
        "tipo": "memoria", "tramos": [0], "forma": "lista", "vida": 300}
    for malo in ({"tramo": 0}, {"tramo": 0, "decaimiento": [-1]},
                 {"tramo": 0, "beta": []}, {"tramo": 0, "beta": [True]},
                 {"tramo": 0, "forma": "x"}, {"tramo": 0, "vida": -2},
                 {"tramo": 0, "vida": True}, {"tramo": 0, "siembra": -1},
                 {"tramo": 0, "siembra": 1.5}, {"tramo": 0, "n": 0},
                 {"tramo": 0, "n": 2.0}, {"tramo": 0, "listas": 1},
                 {"tramo": 0, "cruce": "x"}, {"tramo": 0, "cruce": 2}):
        with pytest.raises(ValueError):
            rutas.ORDENES["memoria"](malo)
    fila(f"vivo memoria ok  N={N} P={P}: ventana = ultimas palabras distintas de lo "
         "emitido en 30 pasos y en los dos rangos; puntaje por palabra y desalojo por "
         "puntaje; vuelta de un desalojo; cuentas aceptada/rechazo (emitidas, en "
         "ventana, en 16, con beta, cota de por beta); beta, decaimiento, forma y vida "
         "con recorte, deshacer y neutro")


def test_memoria_un_parametro(monkeypatch):
    """Guarda de DECISIONES (lista de lo emitido en la cabeza del DFlash2): UN
    parametro de arranque la prende y le da el tope (``VLLM_Q4_VIVO_MEMORIA_N``: 0
    o sin definir, apagada; 32-2048), pide ``VLLM_Q4_VIVO``; arranca con beta 0,
    siembra 0 y n = tope, y el control sin empujon."""
    import importlib

    from vllm.idiotsavant.vivo import memoria, opciones

    monkeypatch.setenv("VLLM_Q4_VIVO", "1")
    monkeypatch.delenv("VLLM_Q4_VIVO_MEMORIA_N", raising=False)
    assert opciones.memoria() == 0
    monkeypatch.setenv("VLLM_Q4_VIVO_MEMORIA_N", "0")
    assert opciones.memoria() == 0
    monkeypatch.setenv("VLLM_Q4_VIVO_MEMORIA_N", "512")
    assert opciones.memoria() == 512
    for malo in ("8", "4096"):
        monkeypatch.setenv("VLLM_Q4_VIVO_MEMORIA_N", malo)
        with pytest.raises(ValueError):
            opciones.memoria()
    monkeypatch.setenv("VLLM_Q4_VIVO_MEMORIA_N", "512")
    monkeypatch.setenv("VLLM_Q4_VIVO", "0")
    with pytest.raises(ValueError):
        opciones.memoria()
    envs = importlib.import_module("vllm.envs")
    assert "VLLM_Q4_VIVO_MEMORIA" not in envs.environment_variables
    m = memoria.Memoria(4, 3, 512, torch.device("cpu"))
    assert m.foto() == m.foto_neutra()
    assert m.foto()["n_tramo"] == [512] * memoria.NT
    assert not m.beta.any() and not m.siembra.any()
    assert m.siembra_de(opciones.CONTROL, 0) == 0
    fila("vivo memoria un parametro ok  VLLM_Q4_VIVO_MEMORIA_N: 0 apagada, 32-2048 "
         "prendida con ese tope, pide VLLM_Q4_VIVO; arranca en beta 0, siembra 0, n = "
         "tope")


def test_memoria_alternar():
    """Orden ``memoria`` ``alternar`` K (0 desactivada): por pares de bloques de K
    pasos con propuesta, uno con empujon y otro sin (orden por par de
    ``alternar.orden_de(semilla, crc32(id))``); en los «sin» ``beta_req`` del pedido
    queda en 0 (el camino de beta 0); cuentas por tramo y brazo y la diferencia
    apareada por par. Desactivada no toca ``beta_req``. ``neutro`` la desactiva y
    cambiarla pone todo en cero."""
    from vllm.idiotsavant.vivo import alternar, memoria, opciones

    P, K = 3, 2
    m = memoria.Memoria(4, P, 32, torch.device("cpu"))
    filas = 5
    m.beta[:] = 1.0
    m.subir()
    tabla = torch.full((filas,), opciones.CONTROL * memoria.NT, dtype=torch.int64)
    tabla[0] = opciones.VIVO * memoria.NT
    grupo = torch.full((filas,), opciones.CONTROL, dtype=torch.int64)
    grupo[0] = opciones.VIVO
    tramo_ = torch.zeros(filas, dtype=torch.int64)
    # desactivada: armar no toca beta_req
    m.reiniciar(0, grupo=opciones.VIVO, pedido="chatcmpl-a")
    m.armar(tabla)
    assert torch.equal(m.beta_req[0], torch.ones(P))
    assert not m.alt.activa and m.foto()["alternar"] == 0
    m.alt.poner(alternar.leer({"alternar": K, "alternar_semilla": 5}))
    m.subir()
    assert m.alt.activa and m.foto()["alternar"] == K
    m.reiniciar(0, grupo=opciones.VIVO, pedido="chatcmpl-a")
    orden = alternar.orden_de(5, alternar.clave("chatcmpl-a", 0))
    acept = {1: 3, 0: 1}
    pares = 4
    for paso in range(2 * K * pares):
        m.armar(tabla)
        blq = paso // K
        con = int(blq % 2 == 0) if orden[blq // 2] else int(blq % 2 == 1)
        assert torch.equal(m.beta_req[0], torch.full((P,), float(con))), paso
        assert not m.beta_req[1:].any()
        m.cand_req[0, :, 0] = 7
        m.alt.contar(torch.tensor([0]), torch.tensor([acept[con] + 1]), grupo,
                     tramo_, m.cand_req)
        m.cand_req[0, :, 0] = -1
    r = m.resumen()["alternar"]
    n = 2 * K * pares // 2
    for t in (opciones.TRAMOS[0], "total"):
        assert r[t]["con"] == [n, 3 * n, P * n, 9 * n], r[t]
        assert r[t]["sin"] == [n, n, P * n, n], r[t]
        assert r[t]["pares"] == [float(pares), 2.0 * pares, 4.0 * pares], r[t]
    assert r["pedidos"]["chatcmpl-a"]["total"]["pares"] == [float(pares),
                                                            2.0 * pares,
                                                            4.0 * pares]
    # guardar/restaurar y neutro: lo vigente vuelve y las cuentas se reinician
    g = m.guardar()
    m.neutro()
    m.subir()
    assert not m.alt.activa and m.resumen()["alternar"]["total"]["con"] == [0] * 4
    m.restaurar(g)
    m.subir()
    assert m.alt.activa and m.alt.k == K
    with pytest.raises(ValueError):
        alternar.leer({"alternar": -1})
    fila("vivo memoria alternar ok  bloques de K pasos por pares con/sin, beta 0 en "
         "los sin, cuentas y diferencia apareada, neutro la desactiva")


def test_memoria_calibracion_cuentas():
    """Orden ``memoria`` ``calibrar`` 1: por token emitido en una posicion con
    propuesta (no especiales, no la bonificacion), ``f`` = estaba en la lista y
    ``m_con`` = masa de la lista en la distribucion sorteada (``draft_logits`` / T
    sobre los 16 candidatos); ``m_sin`` es la de la propuesta (aca puesta a mano).
    Desactivada no cuenta; ``neutro`` la apaga."""
    import types

    from vllm.idiotsavant.vivo import calibracion, memoria, opciones

    P, R, V = 3, 4, 64
    m = memoria.Memoria(R, P, 32, torch.device("cpu"))
    m.reiniciar(0, grupo=opciones.VIVO, pedido="chatcmpl-c")
    m.ids3[0, 0, :2] = torch.tensor([5, 9], dtype=torch.int32)
    assert not m.cal.activa
    m.cal.poner(calibracion.leer({"calibrar": 1}))
    m.subir()
    assert m.cal.activa and m.foto()["calibrar"] == 1
    dl = torch.full((R, P, V), float("-inf"))
    cache = torch.zeros(R, P, memoria.K, dtype=torch.int64)
    cache[0, :, :] = torch.arange(memoria.K)
    dl[0, :, :memoria.K] = 0.0           # q uniforme sobre los 16
    spec = types.SimpleNamespace(draft_logits=dl, _cached_candidate_ids=cache)
    m.cal._temp = torch.ones(R)
    m.cal.msin_req[0] = 0.25
    m.cal.mvoc_req[0] = 0.5
    m.cal.c_req[0] = 1.0
    m.cand_req[0, :, 0] = 3
    grupo = torch.full((R + 1,), opciones.VIVO, dtype=torch.int32)
    tramo_ = torch.zeros(R + 1, dtype=torch.int32)
    # emitidos 5 (en la lista), 7 (no) y la correccion 9 (en la lista)
    smp = torch.tensor([[5, 7, 9, 11]])
    m.cal.contar(m, spec, torch.tensor([0]), smp, torch.tensor([3]), grupo, tramo_)
    r = m.resumen()["calibracion"]
    pos = r[f"{opciones.GRUPOS[opciones.VIVO]}/{opciones.TRAMOS[0]}"]["por_posicion"]
    i = {c: k for k, c in enumerate(calibracion.CAMPOS)}
    assert [x[i["n"]] for x in pos] == [1.0, 1.0, 1.0]
    assert [x[i["f"]] for x in pos] == [1.0, 0.0, 1.0]
    for x in pos:
        assert x[i["m_con"]] == pytest.approx(2 / 16)
        assert x[i["m_sin"]] == pytest.approx(0.25)
    m.neutro()
    m.subir()
    assert not m.cal.activa
    assert not m.resumen()["calibracion"][
        f"{opciones.GRUPOS[opciones.VIVO]}/{opciones.TRAMOS[0]}"]["por_posicion"][0][0]
    fila("vivo memoria calibracion ok  f, m_con sobre los 16 sorteados y m_sin por "
         "token emitido y posicion; neutro la apaga")


def test_memoria_listas_por_tramo():
    """Listas por tramo (orden ``memoria`` ``listas``/``cruce``): con ``por_tramo``
    tres listas independientes; lo emitido entra a la del tramo vigente y se queda
    ahi (puede estar en varias), cada una con cupo n y su desalojo; el empujon de la
    propuesta en el tramo t va entero a la lista de t y por ``cruce`` a las otras,
    con el maximo si la palabra esta en varias. La lista compartida, como siempre.
    Referencia en torch y kernels (interprete de Triton) iguales; ``lista`` por
    tramo en ``resumen``."""
    from vllm.idiotsavant.vivo import memoria, opciones

    N, P = 32, 3
    PEN, HER = opciones.PENSAMIENTO, opciones.HERRAMIENTA
    NT = memoria.NT
    ref = memoria.Memoria(4, P, N, torch.device("cpu"))
    ker = memoria.Memoria(4, P, N, torch.device("cpu"))
    ker.kernels = True
    cero = torch.zeros(5, dtype=torch.int32)
    idx = torch.tensor([1, 2], dtype=torch.int32)
    for m_ in (ref, ker):
        m_.reiniciar(1, [], grupo=opciones.VIVO, n=4, listas=1, tramo_=PEN)
        m_.reiniciar(2, [], grupo=opciones.VIVO, n=4, listas=0, tramo_=PEN)

    def emitir(toks, tramo_):
        tr = torch.full((5,), tramo_, dtype=torch.int32)
        for i in range(0, len(toks), 3):
            parte = toks[i:i + 3]
            fila_ = parte + [0] * (4 - len(parte))
            for m_ in (ref, ker):
                m_.anotar(idx, torch.tensor([fila_, fila_]),
                          torch.tensor([len(parte)] * 2, dtype=torch.int32), cero, tr)

    emitir([10, 11, 12, 13, 14, 15], PEN)   # 6 distintas en pensamiento: cupo 4
    emitir([20, 21, 22, 12], HER)            # 12 tambien en herramienta
    for a_ in ("ids3", "ult3", "punt3", "caidas", "largo"):
        assert torch.equal(getattr(ref, a_), getattr(ker, a_)), a_
    pal = {t: sorted(ref.ventana(1, t)[0]) for t in range(NT)}
    assert pal == {PEN: [12, 13, 14, 15], opciones.RESPUESTA: [],
                   HER: [12, 20, 21, 22]}
    # 12 en pensamiento conserva su ultima aparicion de alli (indice 2)
    assert dict(zip(*ref.ventana(1, PEN)[:2]))[12] == 2
    assert dict(zip(*ref.ventana(1, HER)[:2]))[12] == 9
    assert ref.caidas[1].tolist() == [2, 0, 0]
    # compartida con n = 4: las ultimas 4 de todo, sin mirar el tramo
    assert sorted(ref.ventana(2)[0]) == [12, 20, 21, 22]
    assert ref.caidas[2].tolist() == [2, 0, 4]
    # empujon: propuesta en herramienta, beta 1 plana; cruce 0 y 0,5
    for cruce in (0.0, 0.5):
        for m_ in (ref, ker):
            m_.beta_req[1:3] = 1.0
            m_.forma_req[1:3] = 0
            m_.tramo_m[1:3] = HER
            m_.cruce_req[1:3] = cruce
        rs = torch.tensor([1] * P + [2] * P, dtype=torch.int32)
        _, _, ids, w = ref.pesos(rs)

        def maximo(fila_):
            out: dict = {}
            for i, x in zip(ids[fila_].tolist(), w[fila_].tolist()):
                if i >= 0:
                    out[i] = max(out.get(i, 0.0), x)
            return out

        pesos = maximo(0)
        assert all(pesos[x] == 1.0 for x in pal[HER])        # 12 incluida
        assert all(pesos[x] == cruce for x in (13, 14, 15))
        assert all(maximo(P)[x] == 1.0 for x in (12, 20, 21, 22))
        # logits en multiplos de 1/16 en [-2, 2]: L + w (w en {1, 0,5}) es exacto
        # en bf16. El interprete de Triton baja fp32 -> bf16 truncando
        # (cast_impl sin rounding_mode) y la placa redondea al par mas cercano:
        # con sumas inexactas difieren en un ulp sin que el kernel este mal.
        L = torch.randint(-32, 33, (2 * P, 64),
                          generator=torch.Generator().manual_seed(5)) / 16
        L = L.to(torch.bfloat16)
        a, b = L.clone(), L.clone()
        ref.empujar(a, rs, 0, 64)
        ker.empujar(b, rs, 0, 64)
        dif = (a != b).nonzero().tolist()
        assert not dif, (cruce, [(f, c, float(L[f, c]), float(a[f, c]),
                                  float(b[f, c])) for f, c in dif[:12]])
        esperado = (L.float() + torch.tensor(1.0)).to(torch.bfloat16)
        assert a[0, 12] == esperado[0, 12] and a[0, 20] == esperado[0, 20]
        if cruce == 0:
            assert a[0, 13] == L[0, 13]
    # lista por tramo al cerrar (el pedido siguiente reinicia la ranura)
    ref.reiniciar(1, [], grupo=opciones.VIVO)
    res = ref.resumen()["lista"]
    assert res["campos_tramo"] == list(memoria.LISTA_TRAMO)
    pt = res["vivo"]["por_tramo"]
    assert pt["pensamiento"]["cerrados"] == [4, 1, 2]
    assert pt["herramienta"]["cerrados"] == [4, 1, 0]
    assert res["vivo"]["cerrados"][:4] == [1, 8, 1, 2]
    # en un mismo paso: 30 en pensamiento, </think> (no entra; pasa a respuesta),
    # 31 en respuesta, <|im_end|> no entra
    RES = opciones.RESPUESTA
    for m_ in (ref, ker):
        m_.reiniciar(1, [], grupo=opciones.VIVO, n=4, listas=1, tramo_=PEN,
                     pedido="p1")
        m_.anotar(torch.tensor([1], dtype=torch.int32),
                  torch.tensor([[30, opciones.CIERRA_PENSAR, 31, 248046]]),
                  torch.tensor([4], dtype=torch.int32), cero,
                  torch.full((5,), PEN, dtype=torch.int32))
    for a_ in ("ids3", "ult3", "punt3", "caidas", "largo"):
        assert torch.equal(getattr(ref, a_), getattr(ker, a_)), a_
    assert [ref.ventana(1, t)[0] for t in range(NT)] == [[30], [31], []]
    assert int(ref.largo[1]) == 4
    # lista por pedido (id externo): abierta; ``cerrar`` solo si la ranura es suya
    p1 = ref.resumen()["lista"]["pedidos"]["p1"]
    assert p1["abierto"] and p1["segmentos"] == 1 and p1["palabras"] == 2
    ref.cerrar(1, "otro")
    assert ref.resumen()["lista"]["pedidos"]["p1"]["abierto"]
    ref.cerrar(1, "p1")
    p1 = ref.resumen()["lista"]["pedidos"]["p1"]
    assert not p1["abierto"] and p1["palabras"] == 2
    assert p1["por_tramo"]["respuesta"]["palabras"] == 1
    # la ranura 1 ya no cuenta como abierta; la 2 (vivo, sin cerrar) si
    assert ref.resumen()["lista"]["vivo"]["abiertos"][0] == 1
    # vuelta de un desalojo: suma un segmento; lo emitido va a la lista del tramo
    # en que salio (sin especiales)
    ref.reiniciar(1, [40, opciones.CIERRA_PENSAR, 41], prompt=[opciones.ABRE_PENSAR],
                  grupo=opciones.VIVO, n=4, listas=1, tramo_=RES, pedido="p1")
    assert [ref.ventana(1, t)[0] for t in range(NT)] == [[40], [41], []]
    p1 = ref.resumen()["lista"]["pedidos"]["p1"]
    assert p1["segmentos"] == 2 and p1["abierto"]
    # un pedido nuevo con el mismo id empieza de cero
    ref.reiniciar(1, [], grupo=opciones.VIVO, pedido="p1")
    assert ref.resumen()["lista"]["pedidos"]["p1"]["segmentos"] == 1
    fila("vivo memoria listas por tramo ok  cupo n por tramo con desalojo dentro del "
         "tramo, empujon entero en el tramo de la propuesta y por cruce en los "
         "otros, compartida sin mirar el tramo; especiales fuera y tramo por token "
         "dentro del paso; referencia = kernels; lista por tramo y por pedido")


def test_memoria_siembra_y_lista():
    """Siembra (``memoria.reiniciar`` con el prompt): las ultimas palabras distintas
    del prompt, sin tokens agregados del tokenizador, con la ultima aparicion en
    negativo (mas viejas que lo emitido) y puntaje 1; despues lo emitido las renueva
    con la distancia desde el prompt; el peso decae con esa distancia; lo emitido al
    volver de un desalojo va primero y la siembra no pasa de N; el grupo de control
    no siembra. ``lista``: palabras, llenas, caidas y sembradas al reiniciar la
    ranura, y los pedidos abiertos en ``resumen``."""
    from vllm.idiotsavant.vivo import memoria, opciones

    N = 32
    m = memoria.Memoria(4, 3, N, torch.device("cpu"))
    FIN, PIENSA = opciones.FIN, opciones.ABRE_PENSAR
    m.reiniciar(1, [], prompt=[5, FIN, 7, 5, 9, PIENSA, 9], siembra=3, grupo=0)
    assert m.ventana(1) == ([7, 5, 9], [-5, -4, -1], [1.0, 1.0, 1.0])
    assert int(m.largo[1]) == 0
    # peso con decaimiento 4: d = largo - 1 - ult (7: 4 -> beta / 2)
    m.beta_req[1] = 2.0
    m.dec_req[1] = 4.0
    m.forma_req[1] = 1
    _, _, ids, w = m.pesos(torch.tensor([1, 1, 1], dtype=torch.int32))
    pesos = dict(zip(ids[0].tolist(), w[0].tolist()))
    assert pesos[7] == 1.0 and pesos[9] == 2.0 and abs(pesos[5] - 2 * 2 ** -0.75) < 1e-6
    # lo emitido: 9 se renueva (d = 1 desde el prompt), 11 entra
    m.vida_req[1] = 10.0
    cero = torch.zeros(5, dtype=torch.int32)
    m.anotar(torch.tensor([1], dtype=torch.int32), torch.tensor([[9, 11, 0, 0]]),
             torch.tensor([2], dtype=torch.int32), cero, cero)
    ids_, ult, punt = m.ventana(1)
    assert ids_ == [7, 5, 9, 11] and ult == [-5, -4, 0, 1]
    assert abs(punt[2] - (2 ** -0.1 + 1)) < 1e-6 and punt[3] == 1.0
    # vuelta de un desalojo: lo emitido primero; la siembra no pasa de N
    gen = list(range(100, 140))
    m.reiniciar(2, gen, prompt=[1, 2, 3], siembra=5, grupo=0)
    ids_, ult, _ = m.ventana(2)
    assert ids_ == gen[-N:] and ult == list(range(40 - N, 40))
    m.reiniciar(2, gen[:30], prompt=[1, 2, 3, 2], siembra=5, grupo=0)
    ids_, ult, _ = m.ventana(2)
    assert ids_ == [3, 2] + gen[:30] and ult[:2] == [-2, -1]   # 30 + 2 = N
    # control no siembra; la siembra se recorta a N
    m.siembra[:] = [3, 0, 4000]
    assert m.siembra_de(opciones.CONTROL, 0) == 0
    assert m.siembra_de(opciones.VIVO, 0) == 3 and m.siembra_de(opciones.VIVO, 2) == N

    # lista: 40 palabras distintas en una ventana de 32 -> 8 caidas, llena
    m2 = memoria.Memoria(4, 3, N, torch.device("cpu"))
    m2.reiniciar(3, [], prompt=[1, 2], siembra=2, grupo=opciones.VIVO)
    m2.reiniciar(0, [], grupo=opciones.CONTROL)
    toks = list(range(200, 238))
    for i in range(0, len(toks), 4):
        tr = toks[i:i + 4]
        m2.anotar(torch.tensor([3], dtype=torch.int32),
                  torch.tensor([tr + [0] * (4 - len(tr))]),
                  torch.tensor([len(tr)], dtype=torch.int32), cero, cero)
    assert int(m2.caidas[3].sum()) == 40 - N
    res = m2.resumen()["lista"]
    assert res["campos"] == list(memoria.LISTA)
    assert res["vivo"]["abiertos"] == [1, N, 1, 8, 2]
    assert res["control"]["abiertos"] == [1, 0, 0, 0, 0]
    m2.reiniciar(3, [], grupo=opciones.VIVO)   # el pedido siguiente cierra el anterior
    res = m2.resumen()["lista"]
    assert res["vivo"]["cerrados"] == [1, N, 1, 8, 2]
    assert res["vivo"]["abiertos"] == [1, 0, 0, 0, 0]
    fila(f"vivo memoria siembra ok  N={N}: ultimas palabras distintas del prompt sin "
         "tokens agregados, ultima aparicion en negativo, peso por distancia, "
         "renovadas por lo emitido; desalojo primero lo emitido; control sin "
         "siembra; lista con palabras, llenas, caidas y sembradas")


def test_memoria_kernels_interprete():
    """Los kernels de Triton de la memoria (``memoria_kernels.py``, en el interprete)
    contra la referencia en torch de ``memoria.py``: ``anotar`` (ventana, puntajes,
    desalojo, largo, cuentas por clase y propuesta consumida) en 40 pasos con las
    tres formas y vida 0 y > 0; ``empujar`` (beta 0 y relleno sin tocar la fila) y
    ``registrar``. Con tokens especiales (no entran a la lista; los de tramo
    cambian la lista a mitad del paso), un pedido con listas por tramo y cruce y la
    propuesta del borrador (``borrador_empujado``)."""
    from vllm.idiotsavant.vivo import memoria, opciones

    R, P, N, KK, V = 4, 3, 32, 16, 64
    g = torch.Generator().manual_seed(23)
    ref = memoria.Memoria(R, P, N, torch.device("cpu"))
    ker = memoria.Memoria(R, P, N, torch.device("cpu"))
    ker.kernels = True
    grupo = torch.tensor([0, 1, 0, 0, 1], dtype=torch.int32)
    tramo = torch.tensor([0, 1, 2, 1, 0], dtype=torch.int32)
    for m_ in (ref, ker):
        m_.beta_req.copy_(torch.tensor([[1.0, 0.0, 2.5], [0.0] * 3, [3.0, 1.0, 0.5],
                                        [4.0, 4.0, 4.0], [0.0] * 3]))
        m_.dec_req.copy_(torch.tensor([[0.0, 3.0, 8.0], [0.0] * 3, [5.0, 0.0, 2.0],
                                       [0.0] * 3, [0.0] * 3]))
        m_.forma_req.copy_(torch.tensor([1, 1, 2, 0, 0], dtype=torch.int32))
        m_.vida_req.copy_(torch.tensor([0.0, 0.0, 7.0, 30.0, 0.0]))

    # el pedido 0 arranca con siembra del prompt (las del prompt van en negativo)
    prompt = torch.randint(0, V, (60,), generator=g).tolist() + [248046]
    for m_ in (ref, ker):
        m_.reiniciar(0, [], prompt=prompt, siembra=20, grupo=0)
        # el pedido 2 con 12 lugares en uso (orden n en caliente)
        m_.reiniciar(2, [], grupo=0, n=12)
        # el pedido 3 con listas por tramo (n 12/N/8) y cruce 0,5
        m_.reiniciar(3, [], grupo=1, n=[12, N, 8], listas=1, tramo_=1)
        m_.cruce_req[3] = 0.5
    # tokens especiales en lo emitido (no entran; los de tramo lo cambian a mitad
    # del paso) y la propuesta del borrador
    esp = torch.tensor([opciones.CIERRA_PENSAR, opciones.ABRE_HERRAMIENTA,
                        opciones.CIERRA_HERRAMIENTA, opciones.ABRE_PENSAR, 248046])

    def igual(paso):
        for a in ("ids3", "ult3", "largo", "cuentas", "cand_req", "caidas", "n_req"):
            assert torch.equal(getattr(ref, a), getattr(ker, a)), (paso, a)
        assert torch.allclose(ref.punt, ker.punt, rtol=1e-5, atol=0.0), paso

    for paso in range(40):
        # propuesta anterior: candidatos con palabras de 0..V (algunas emitidas)
        cand = torch.stack([torch.randperm(V, generator=g)[:KK] for _ in range(R * P)])
        val = torch.sort(torch.randn(R * P, KK, generator=g) * 3, -1,
                         descending=True).values
        rs = torch.tensor([0, 0, 0, 2, 2, 2, -1, -1, -1, 3, 3, 3], dtype=torch.int32)
        for m_ in (ref, ker):
            m_.registrar(rs, cand, val)
        igual(f"registrar {paso}")
        idx = torch.tensor([3, -1, 0, 2], dtype=torch.int32)
        smp = torch.randint(0, V, (4, P + 1), generator=g)
        pone = torch.rand(4, P + 1, generator=g) < 0.15
        smp = torch.where(pone, esp[torch.randint(0, 5, (4, P + 1), generator=g)],
                          smp)
        ns = torch.randint(0, P + 2, (4,), generator=g, dtype=torch.int32)
        borr = torch.randint(-1, V, (R + 1, P), generator=g)
        for m_ in (ref, ker):
            m_.anotar(idx, smp, ns, grupo, tramo, borr)
        igual(f"anotar {paso}")
    assert int(ref.cuentas[..., 4].sum()) > 0 and int(ref.cuentas[..., 1].sum()) > 0
    assert int(ref.cuentas[:, :, :, 1, 5].sum()) > 0     # rechazadas empujadas
    assert int((ref.ids3 >= memoria.opciones.ESPECIALES).sum()) == 0
    # el pedido 3 (por tramo) tiene palabras en mas de una lista
    assert int(((ref.ids3[3] >= 0).sum(1) > 0).sum()) >= 2
    assert int((ref.ids[:4] >= 0).sum(1).max()) == N     # hubo desalojos
    assert int(ref.caidas.sum()) > 0
    # el pedido 2 no pasa de sus 12 lugares (los demas, vacios) y desalojo
    assert int((ref.ids[2] >= 0).sum()) == 12 and bool((ref.ids[2, 12:] == -1).all())
    assert int(ref.caidas[2].sum()) > 0

    # empujar: logits float32 (el kernel no depende del tipo); filas de los pedidos
    # 0 y 2, uno sin beta (1) y relleno (R x P filas, como en la cabeza)
    rs = torch.tensor([0, 0, 0, 2, 2, 2, 1, 1, 1, -1, -1, -1], dtype=torch.int32)
    dif_abs = dif_rel = 0.0
    for ini, fin in ((0, V // 2), (V // 2, V)):
        L = torch.randn(rs.shape[0], fin - ini, generator=g)
        a, b = L.clone(), L.clone()
        ref.empujar(a, rs, ini, fin)
        ker.empujar(b, rs, ini, fin)
        d = (a - b).abs()
        dif_abs = max(dif_abs, float(d.max()))
        dif_rel = max(dif_rel, float((d / a.abs().clamp(min=1e-30)).max()))
        # w difiere en el redondeo (exp2 del kernel y de torch, y punt con rtol
        # 1e-5 arriba): en logits cerca de 0 un rtol puro no alcanza
        assert torch.allclose(a, b, rtol=1e-5, atol=1e-5)
        assert torch.equal(b[6:12], L[6:12])
        assert not torch.equal(b[:6], L[:6])
    fila(f"vivo memoria empujar  kernel contra referencia: diferencia maxima "
         f"absoluta {dif_abs:.3e}, relativa {dif_rel:.3e} (redondeo; tolerancia "
         "1e-5, a confirmar por el dueno)")
    fila(f"vivo memoria kernels ok  N={N} P={P}: anotar, empujar y registrar en el "
         "interprete de Triton iguales a la referencia en torch (40 pasos, formas "
         "plana, decae y lista, vida 0 y > 0, desalojos)")


def test_memoria_corr_y_pares_interprete():
    """Correcciones, pares y cuentas por brazo en el interprete de Triton contra la
    referencia en torch: ``anotar`` lleva las marcas (correccion = la emitida en la
    posicion del rechazo con propuesta; aceptada la borra), la tabla de pares (cada
    emitida normal como sucesor de la anterior, tambien entre pasos), las cuentas
    ``marcado_corr``, por brazo y de pares en la posicion 0; ``empujar`` con g > 0
    (w * (1 + g) en las marcadas) y beta_pares (sumado a los sucesores del ultimo
    token, solo en la posicion 0). Con g 0 y sin pares, los mismos bits que antes."""
    from vllm.idiotsavant.vivo import alternar, memoria, opciones

    R, P, N, KK, V, NK = 4, 3, 32, 16, 64, 256
    g = torch.Generator().manual_seed(29)
    ref = memoria.Memoria(R, P, N, torch.device("cpu"), pares=NK)
    ker = memoria.Memoria(R, P, N, torch.device("cpu"), pares=NK)
    ker.kernels = True
    grupo = torch.tensor([0, 1, 0, 0, 1], dtype=torch.int32)
    tramo = torch.tensor([0, 1, 2, 1, 0], dtype=torch.int32)
    for m_ in (ref, ker):
        m_.alt.poner(alternar.leer({"alternar": 2}))
        m_.alt.subir([None] * (R + 1))
        m_._corr_on = True
        m_.beta_req.copy_(torch.tensor([[1.0, 0.5, 2.5], [0.0] * 3, [3.0, 1.0, 0.5],
                                        [4.0, 4.0, 4.0], [0.0] * 3]))
        m_.forma_req.copy_(torch.tensor([0, 1, 2, 0, 0], dtype=torch.int32))
        m_.corr_req.copy_(torch.tensor([1.0, 0.0, 0.5, 2.0, 0.0]))
        m_.bp_req.copy_(torch.tensor([2.0, 0.0, 1.0, 3.0, 0.0]))
        m_.reiniciar(0, [], prompt=[5, 6, 7], grupo=0)
        m_.reiniciar(2, [], prompt=[9], grupo=0)
        m_.reiniciar(3, [], grupo=0, listas=1, tramo_=1)
    esp = torch.tensor([opciones.CIERRA_PENSAR, opciones.ABRE_HERRAMIENTA, 248046])

    def igual(paso):
        for a in ("ids3", "ult3", "largo", "cuentas", "cuentas_brazo",
                  "cuentas_pares", "corr3", "pkey", "psuc", "pult", "prev_req",
                  "cand_req"):
            assert torch.equal(getattr(ref, a), getattr(ker, a)), (paso, a)

    for paso in range(30):
        cand = torch.stack([torch.randperm(V, generator=g)[:KK] for _ in range(R * P)])
        val = torch.sort(torch.randn(R * P, KK, generator=g) * 3, -1,
                         descending=True).values
        rs = torch.tensor([0, 0, 0, 2, 2, 2, -1, -1, -1, 3, 3, 3], dtype=torch.int32)
        brazo = torch.randint(0, 2, (R + 1,), generator=g)
        for m_ in (ref, ker):
            m_.registrar(rs, cand, val)
            m_.alt.brazo_req.copy_(brazo)
        idx = torch.tensor([3, -1, 0, 2], dtype=torch.int32)
        # pocas palabras distintas: hay repeticiones, sucesores y marcas
        smp = torch.randint(0, 12, (4, P + 1), generator=g)
        pone = torch.rand(4, P + 1, generator=g) < 0.1
        smp = torch.where(pone, esp[torch.randint(0, 3, (4, P + 1), generator=g)],
                          smp)
        ns = torch.randint(1, P + 2, (4,), generator=g, dtype=torch.int32)
        borr = torch.randint(-1, 12, (R + 1, P), generator=g)
        for m_ in (ref, ker):
            m_.anotar(idx, smp, ns, grupo, tramo, borr)
        igual(f"anotar {paso}")
    assert int(ref.corr3.sum()) > 0 and int(ref.cuentas[..., 6].sum()) > 0
    # borrador_por_beta (8) no sale con esta semilla (pide la palabra del borrador
    # entre los 16 solo por el empujon); su valor exacto lo fija
    # test_memoria_ventana_cuentas_y_ordenes
    assert int(ref.cuentas[..., 9].sum()) > 0
    assert int(ref.cuentas[:, :, :, 1, 10].sum()) > 0   # propuestas marcadas rechazadas
    assert int((ref.pkey >= 0).sum()) > 0 and int(ref.cuentas_pares[..., 1].sum()) > 0
    assert int(ref.cuentas_brazo[0].sum()) > 0 and int(ref.cuentas_brazo[1].sum()) > 0
    rs = torch.tensor([0, 0, 0, 2, 2, 2, 1, 1, 1, -1, -1, -1], dtype=torch.int32)
    for ini, fin in ((0, V // 2), (V // 2, V)):
        L = torch.randn(rs.shape[0], fin - ini, generator=g)
        a, b = L.clone(), L.clone()
        ref.empujar(a, rs, ini, fin)
        ker.empujar(b, rs, ini, fin)
        assert torch.allclose(a, b, rtol=1e-6, atol=0.0)
        assert torch.equal(b[6:12], L[6:12])
    # g 0 y beta_pares 0: lo mismo que sin correcciones ni pares
    for m_ in (ref, ker):
        m_.corr_req.zero_()
        m_.bp_req.zero_()
    base = memoria.Memoria(R, P, N, torch.device("cpu"))
    for a_ in ("ids3", "ult3", "punt3", "largo", "beta_req", "dec_req", "forma_req",
               "vida_req", "modo_req", "cruce_req", "tramo_m"):
        getattr(base, a_).copy_(getattr(ker, a_))
    base.kernels = True
    L = torch.randn(rs.shape[0], V, generator=g)
    a, b = L.clone(), L.clone()
    base.empujar(a, rs, 0, V)
    ker.empujar(b, rs, 0, V)
    assert torch.equal(a, b)
    fila("vivo memoria corr y pares ok  marcas de correccion, tabla de pares, "
         "cuentas por brazo y de pares, empujon con g y beta_pares: interprete = "
         "referencia; g 0 y beta_pares 0 dan los mismos bits")


def test_memoria_cabeza_dos_rangos(monkeypatch):
    """La cabeza del borrador con la memoria (``memoria.top_k`` por partes, como con
    TP=2: cada rango su mitad del vocabulario, all-gather y top-16): con beta 0, los
    mismos bits que sin la memoria; con beta > 0 los dos rangos eligen lo mismo, cada
    elegido trae su logit con el empujon (es lo que va al selector, al recorrido y a
    ``draft_logits``, que lee el rechazo), el registro (candidatos y valores) y el w
    por candidato de la captura son los del calculo completo, en las tres formas del
    peso. ``vocab_borrador.top_k`` pasa por EMPUJE."""
    from vllm.idiotsavant import vocab_borrador
    from vllm.idiotsavant.vivo import memoria

    V, P, N, R, KK = 96, 3, 32, 4, 16
    g = torch.Generator().manual_seed(5)
    filas = 3 * P
    # logits distintos y exactos en bf16 (multiplos de 1/4 entre -12 y 12)
    L = torch.stack([torch.randperm(V, generator=g) for _ in range(filas)])
    L = (L.float() * 0.25 - 12.0).to(torch.bfloat16)
    rs = torch.tensor([0] * P + [2] * P + [-1] * P, dtype=torch.int32)

    def cabeza(ini, fin):
        si = types.SimpleNamespace(org_vocab_start_index=ini, org_vocab_end_index=fin,
                                   num_org_vocab_padding=0)
        proc = types.SimpleNamespace(
            scale=1.0, soft_cap=None,
            _apply_head=lambda lm, x, b: L[:x.shape[0], ini:fin].clone())
        return proc, types.SimpleNamespace(shard_indices=si, tp_size=2)

    cabezas = [cabeza(0, V // 2), cabeza(V // 2, V)]
    h = torch.zeros(filas, 8)
    ven0 = torch.randint(0, V, (40,), generator=g).tolist()
    ven2 = torch.randint(0, V, (10,), generator=g).tolist()

    def memorias(beta0, dec0, beta2, forma2=1, vida2=0.0):
        out = []
        for _ in (0, 1):
            m = memoria.Memoria(R, P, N, torch.device("cpu"))
            m.reiniciar(0, ven0)
            m.reiniciar(2, ven2)
            m.beta_req[0] = torch.tensor(beta0)
            m.dec_req[0] = torch.tensor(dec0)
            m.forma_req[0] = 1
            m.beta_req[2] = torch.tensor(beta2)
            m.forma_req[2] = forma2
            m.vida_req[2] = vida2
            # puntajes de 1 a 5 (la forma lista los topa en 3)
            k2 = int((m.ids[2] >= 0).sum())
            m.punt[2, :k2] = torch.linspace(1.0, 5.0, k2)
            out.append(m)
        return out

    def correr(mems):
        partes = [memoria.parte_local(mems[r], rs, *cabezas[r], h, KK)
                  for r in (0, 1)]
        vj = torch.cat([p[0] for p in partes], -1)
        ij = torch.cat([p[1] for p in partes], -1)
        return [memoria.fusionar(mems[r], rs, vj, ij, cabezas[r][0], KK)
                for r in (0, 1)]

    def w_de(mem, r, j):
        """{palabra: w} de la ventana, una por una."""
        ids, ult, punt = mem.ventana(r)
        largo = int(mem.largo[r])
        beta, dec = mem.beta_req[r, j], mem.dec_req[r, j]
        forma, vida = int(mem.forma_req[r]), mem.vida_req[r]
        out = {}
        for i, u, s in zip(ids, ult, punt):
            d = torch.tensor(float(largo - 1 - u))
            if forma == 0:
                f = torch.tensor(1.0)
            elif forma == 1:
                f = torch.exp2(-d / dec) if dec > 0 else torch.tensor(1.0)
            else:
                s_ = torch.tensor(s) * (torch.exp2(-d / vida) if vida > 0 else 1.0)
                f = s_.clamp(max=3.0) / 3.0
            out[i] = beta * f
        return out

    def referencia(mem):
        """Logits completos con el empujon, palabra por palabra."""
        ref = L.float().clone()
        for m in range(filas):
            r = int(rs[m])
            if r < 0:
                continue
            for i, w in w_de(mem, r, m % P).items():
                if w > 0:
                    ref[m, i] = (L[m, i].float() + w).to(torch.bfloat16).float()
        return ref

    # beta 0: los mismos bits que el top-16 sin memoria (local, juntar, top-16)
    mems = memorias([0.0] * P, [0.0] * P, [0.0] * P)
    (i0, v0), (i1, v1) = correr(mems)
    sin_v, sin_i = [], []
    for proc, lm in cabezas:
        vv, ii = torch.topk(proc._apply_head(lm, h, None), KK)
        sin_v.append(vv)
        sin_i.append(ii + lm.shard_indices.org_vocab_start_index)
    vv, sel = torch.topk(torch.cat(sin_v, -1), KK)
    base_i, base_v = torch.cat(sin_i, -1).gather(-1, sel), vv.float()
    for ids_, vals_ in ((i0, v0), (i1, v1)):
        assert torch.equal(ids_, base_i)
        assert torch.equal(vals_.view(torch.int32), base_v.view(torch.int32))
    for r in (0, 2):
        assert torch.equal(mems[0].cand_req[r], base_i[r // 2 * P:(r // 2 + 1) * P]
                           .to(torch.int32))

    # beta > 0: en el pedido 0 decae en una posicion y plana en las otras; en el 2,
    # decae plana y despues la lista (puntaje con tope 3 y vida)
    entraron = 0
    for forma2, vida2 in ((1, 0.0), (2, 0.0), (2, 6.0)):
        mems = memorias([0.0, 2.3, 6.1], [0.0, 4.0, 0.0], [8.0, 8.0, 8.0],
                        forma2, vida2)
        (i0, v0), (i1, v1) = correr(mems)
        assert torch.equal(i0, i1) and torch.equal(v0.view(torch.int32),
                                                    v1.view(torch.int32))
        for a in ("cand_req", "val_req"):
            assert torch.equal(getattr(mems[0], a), getattr(mems[1], a)), a
        ref = referencia(mems[0])
        esperado, _ = torch.topk(ref, KK)
        assert torch.equal(v0, esperado)                 # los mismos 16 valores
        assert torch.equal(ref.gather(1, i0), v0)        # cada uno trae su empujon
        assert not torch.equal(i0, base_i)               # el empujon cambio algo
        assert torch.equal(i0[2 * P:], base_i[2 * P:])   # relleno: sin empujon
        m0 = mems[0]
        # mem_beta de la captura (fuera del grafo): el w de cada candidato
        cand = torch.stack([m0.cand_req[0], m0.cand_req[2]])
        wc = m0.pesos_candidatos(torch.tensor([0, 2]), cand)
        for m in range(2 * P):
            r, j = int(rs[m]), m % P
            assert torch.equal(m0.cand_req[r, j], i0[m].to(torch.int32))
            assert torch.equal(m0.val_req[r, j], v0[m])
            ws = w_de(m0, r, j)
            for c_ in range(KK):
                w_ref = ws.get(int(i0[m, c_]), torch.tensor(0.0))
                assert torch.isclose(wc[r // 2, j, c_], w_ref, rtol=1e-6,
                                     atol=0.0), (forma2, m, c_)
            sin_emp = L[m].float().gather(0, i0[m])
            umbral = torch.topk(L[m].float(), KK).values[-1]
            entraron += int((sin_emp < umbral).sum())
        if forma2 == 2:
            # la lista con tope: w <= beta y puntajes > 3 dan beta justo
            assert float(wc.max()) <= 8.0
    assert entraron > 0
    # vocab_borrador.top_k: sin PN159, por EMPUJE si esta puesto
    monkeypatch.setattr(vocab_borrador, "EMPUJE", lambda *a: ("empuje", a[3]))
    assert vocab_borrador.top_k(None, types.SimpleNamespace(), h, KK) == (
        "empuje", KK)
    fila(f"vivo memoria cabeza ok  V={V} TP=2 emulado: beta 0 da los mismos bits; "
         f"con beta los dos rangos eligen lo mismo que los logits completos con el "
         f"empujon (formas decae, plana y lista); {entraron} candidatos entraron "
         f"por beta; registro y w por candidato iguales")


def test_penalizaciones_de_la_captura():
    """``pen_prompt``/``pen_cuenta``: lo que leen las penalizaciones del recorrido
    para cada candidato, con el bit 31 de una palabra y el tope de int16; filas sin
    pedido leen la fila 0; sin ``PenaltiesState``, 255 y -1."""
    from vllm.idiotsavant.vivo import control

    g = torch.Generator().manual_seed(9)
    pen = _penalizaciones_falsas(4, g)
    cand = torch.randint(0, VOCAB, (3, 5, 16), generator=g, dtype=torch.int32)
    cand[0, 0, 0] = 7      # cuenta 40000 en la ranura 0
    cand[0, 0, 1] = 31     # bit 31 de la primera palabra
    idx = torch.tensor([0, 3, -1], dtype=torch.int32)
    bits, cuentas = control.penalizaciones(pen, idx, cand)
    for i, slot in enumerate((0, 3, 0)):
        rb, rc = _pen_referencia(pen, slot, cand[i].numpy())
        assert np.array_equal(bits[i].numpy(), rb), i
        assert np.array_equal(cuentas[i].numpy(), rc), i
    assert int(cuentas[0, 0, 0]) == 32767
    b, c = control.penalizaciones(None, idx, cand)
    assert (b == 255).all() and (c == -1).all()
    fila("vivo penalizaciones ok  bit del prompt y cuenta de salida por candidato "
         "iguales a la referencia (bit 31 y tope 32767 incluidos)")


# --- A2: tau en el recorrido del borrador (interprete de Triton) --------------------


@triton.jit
def _log1p(x):
    return tl.log(1.0 + x)


@pytest.fixture
def _log1p_en_el_interprete(monkeypatch):
    """El interprete no tiene libdevice (``log1p`` del ruido de Gumbel): log(1 + x)
    en su lugar, como en test_borrador_muestreo_q4_cpu.py (definida a nivel de
    modulo: el jit tiene que ver ``tl`` como global)."""
    from vllm.v1.worker.gpu.sample import gumbel

    monkeypatch.setattr(gumbel, "tldevice", types.SimpleNamespace(log1p=_log1p))


def test_rechazo_block_c_r_u(_log1p_en_el_interprete, monkeypatch):
    """``rechazo_kernel.medir`` (camino ``block``, el del Qwen4: ``servir_q4.sh``)
    contra una referencia en float64 (c y R) y contra el propio ``rejection_sample``
    en el interprete: con su c, R y u, la regla del kernel (L = mayor i con
    u_i <= h_i) da los aceptados que dio el kernel, pedido por pedido."""
    from vllm.idiotsavant.vivo import rechazo_kernel
    from vllm.v1.worker.gpu.spec_decode import rejection_sampler_utils as rsu

    import vivo_revisar_corrida as vr

    monkeypatch.setattr(rsu, "tldevice", types.SimpleNamespace(log1p=_log1p))
    V, P, K = 64, 4, 16
    drafts = [4, 4, 2, 3]
    total_ok = 0
    for semilla in range(6):
        g = torch.Generator().manual_seed(semilla)
        n = len(drafts)
        cu = torch.tensor(np.concatenate([[0], np.cumsum(np.add(drafts, 1))]),
                          dtype=torch.int32)
        filas = int(cu[-1])
        idx = torch.tensor([3, 0, 2, 1], dtype=torch.int32)
        temp = torch.tensor([0.7, 1.0, 0.8, 0.6])
        seeds = torch.randint(0, 2**31, (4,), generator=g)
        # draft_logits como los deja el cache: -inf salvo K candidatos por paso
        dl = torch.full((4, P, V), float("-inf"))
        for e in range(4):
            for s in range(P):
                ids = torch.randperm(V, generator=g)[:K]
                dl[e, s, ids] = 2 * torch.randn(K, generator=g)
        # la propuesta: sorteada de q (el borrador); el objetivo, parecido a q
        ds = torch.zeros(filas, dtype=torch.int64)
        tgt = torch.randn(filas, V, generator=g)
        exp_idx = torch.zeros(filas, dtype=torch.int32)
        exp_pos = torch.zeros(filas, dtype=torch.int32)
        for r_ in range(n):
            e, a = int(idx[r_]), int(cu[r_])
            for j in range(drafts[r_] + 1):
                exp_idx[a + j], exp_pos[a + j] = e, j
                if j < drafts[r_]:
                    q = torch.softmax(dl[e, j] / temp[e], -1)
                    ds[a + j + 1] = torch.multinomial(q, 1, generator=g)
                    tgt[a + j] += torch.nan_to_num(dl[e, j] / temp[e], neginf=-3.0)
        pos = (torch.arange(filas) + 10 * semilla).to(torch.int64)
        buf: dict = {}
        smp, ns = rsu.rejection_sample(tgt, dl, ds, cu, pos, idx, exp_idx, exp_pos,
                                       temp, seeds, P, use_block_verification=True,
                                       vivo_buffers=buf)
        m_ = rechazo_kernel.medir(buf, tgt, ds, cu, pos, idx, temp, seeds, True)
        c, R, u = m_["c"], m_["r"], m_["u"]
        # sin buffers pedidos, el mismo resultado (el dict no cambia nada)
        smp0, ns0 = rsu.rejection_sample(tgt, dl, ds, cu, pos, idx, exp_idx, exp_pos,
                                         temp, seeds, P, use_block_verification=True)
        # (sampled despues de num_sampled es memoria sin escribir: no se compara)
        assert torch.equal(ns0, ns)
        for r_ in range(n):
            assert torch.equal(smp0[r_, :ns[r_]], smp[r_, :ns[r_]]), r_
        cP, RP, uP = (torch.full((n, P), float("nan")) for _ in range(3))
        for r_ in range(n):
            e, a, nd = int(idx[r_]), int(cu[r_]), drafts[r_]
            cP[r_, :nd] = c[a:a + nd]
            RP[r_, :nd], uP[r_, :nd] = R[a:a + nd], u[a:a + nd]
            assert torch.isnan(c[a + nd]) and torch.isnan(R[a + nd])  # fila extra
            assert torch.isnan(R[a + nd - 1])                         # ultimo paso
            assert ((u[a:a + nd] > 0) & (u[a:a + nd] <= 1)).all()
            lp = torch.log_softmax(tgt[a:a + nd + 1].double(), -1)
            lq = torch.log_softmax(dl[e, :nd].double() / float(temp[e]), -1)
            # lse del objetivo y de q reducidos de las estadisticas del kernel
            lse_t = torch.logsumexp(tgt[a:a + nd].double(), -1)
            lse_q = torch.logsumexp(dl[e, :nd].double() / float(temp[e]), -1)
            assert torch.allclose(m_["lse_t"][a:a + nd].double(), lse_t, atol=1e-4)
            assert torch.allclose(m_["lse_q"][a:a + nd].double(), lse_q, atol=1e-4)
            assert torch.isnan(m_["lse_t"][a + nd]) and torch.isnan(m_["lse_q"][a + nd])
            cref = 0.0
            for i in range(nd):
                d = int(ds[a + i + 1])
                cref = min(cref + float(lp[i, d] - lq[i, d]), 0.0)
                assert abs(float(c[a + i]) - cref) < 1e-4, (semilla, r_, i)
                if i < nd - 1:
                    res = (np.exp(cref) * lp[i + 1].exp() - lq[i + 1].exp()).clamp(
                        min=0).sum()
                    assert abs(float(R[a + i]) - float(res)) < 1e-4, (semilla, r_, i)
        L = vr.aceptados_block(cP.numpy(), RP.numpy(), uP.numpy(), np.array(drafts))
        assert L.tolist() == (ns - 1).tolist(), (semilla, L, ns)
        total_ok += n
    # la cuenta de ids repetidos del revisor: solo en posiciones verificadas
    cnd = np.tile(np.arange(16), (3, 2, 1))
    cnd[1, 1, 5] = cnd[1, 1, 6]
    cnd[2, 0, 0] = cnd[2, 0, 15]
    assert vr.candidatos_repetidos(cnd, np.array([2, 1, 1])).tolist() == [
        False, False, True]
    fila(f"vivo block ok  c y R de rechazo_kernel contra la referencia en float64; "
         f"con su u, la regla de _rejection_kernel da los aceptados del kernel en "
         f"{total_ok} pedidos de 6 lotes (pasos 4, 4, 2, 3)")


class _Recorrido:
    """Entradas de un recorrido: R pedidos, S pasos, K candidatos."""

    def __init__(self, R, S, K=16, V=300, semilla=0, T=0.7, iguales=False):
        from vllm.idiotsavant import borrador_muestreo_q4 as bm

        self.bm = bm
        g = torch.Generator().manual_seed(semilla)
        self.R, self.S, self.K = R, S, K
        sc = torch.randn(1 if iguales else R, S, K, K, generator=g) * 2
        self.scores = sc.expand(R, S, K, K).contiguous()
        cand = torch.stack([torch.randperm(V, generator=g)[:K]
                            for _ in range((1 if iguales else R) * S)])
        self.cand = cand.view(-1, S, K).expand(R, S, K).contiguous().to(torch.int64)
        self.sample_pos = (torch.arange(S).repeat(R) + 51).to(torch.int64)
        self.idx = torch.arange(R, dtype=torch.int32).repeat_interleave(S)
        self.temp = torch.full((R,), T, dtype=torch.float32)
        self.seeds = torch.randint(0, 2**62, (R,), generator=g, dtype=torch.int64)
        self.params = torch.zeros(bm.NUM_PARAMS, R, dtype=torch.float32)
        self.params[bm.REP] = 1.0
        self.params[bm.TOP_P] = 1.0
        self.top_k = torch.full((R,), V, dtype=torch.int32)
        self.prompt = torch.zeros(R, (V + 31) // 32, dtype=torch.int32)
        self.counts = torch.zeros(R, V, dtype=torch.int32)
        self.stats = torch.zeros(R, 3, dtype=torch.int64)

    def penalizar(self, g):
        bm = self.bm
        self.params[bm.REP] = 1.3
        self.params[bm.PRES] = 0.5
        self.params[bm.FREQ] = 0.25
        self.counts.random_(0, 3, generator=g)
        self.prompt.random_(0, 2**30, generator=g)

    def filtrar(self):
        bm = self.bm
        self.params[bm.MIN_P] = 0.02
        self.params[bm.TOP_P] = 0.9
        self.top_k[:] = 10

    def correr(self, prob, pen, fil, tau=None, minp=None):
        toks = torch.zeros(self.R, self.S, dtype=torch.int64)
        real = torch.full((self.R, self.S, self.K), float("nan"))
        self.bm.walk(self.scores, self.cand, self.sample_pos, self.idx, self.temp,
                     self.seeds, toks, real, self.params, self.top_k, self.prompt,
                     self.counts, self.stats, self.R, self.S, self.K, prob, False,
                     pen, fil, tau, minp)
        return toks, real


@pytest.mark.parametrize("P", [5, 7])
def test_tau_en_el_recorrido(_log1p_en_el_interprete, P):
    """1) tau 1 da los bits de sin tau; 2) ``realized_scores`` (la q del rechazo) es
    lo penalizado y filtrado dividido por tau, y el sorteo usa eso: con potencias de
    dos, tau c y temperatura T sortean igual que sin tau con temperatura c T."""
    g = torch.Generator().manual_seed(P)
    bits = lambda t: t.contiguous().view(torch.int32)  # noqa: E731
    # 1) neutro (la copia con tau 1 contra el kernel de antes), con y sin
    # penalizaciones y filtros, sorteo y greedy
    for prob, opciones in itertools.product((True, False), (True, False)):
        b = _Recorrido(R=6, S=P, semilla=P)
        if opciones:
            b.penalizar(g)
            b.filtrar()
        t0, r0 = b.correr(prob, opciones, opciones)
        t1, r1 = b.correr(prob, opciones, opciones, tau=torch.ones(b.R, P))
        assert torch.equal(t0, t1) and torch.equal(bits(r0), bits(r1)), (prob,
                                                                          opciones)
    # 2a) greedy: el mismo camino y realized = realized sin tau / tau (float32)
    b = _Recorrido(R=6, S=P, semilla=P + 1)
    b.penalizar(g)
    tau = torch.tensor([0.5, 0.7, 1.3, 2.0, 1.0, 0.9])[
        torch.randint(0, 6, (b.R, P), generator=g)]
    t0, r0 = b.correr(False, True, False)
    t1, r1 = b.correr(False, True, False, tau=tau)
    assert torch.equal(t0, t1)
    assert torch.equal(bits(r1), bits(r0 / tau[:, :, None]))
    # 2b) sorteo con penalizaciones: tau c_r constante por pedido, T = 0.5 contra sin
    # tau a T = c_r / 2 (divisiones exactas): mismos tokens y realized / c_r
    b = _Recorrido(R=12, S=P, semilla=P + 2, T=0.5)
    b.penalizar(g)
    c = torch.tensor([0.5, 1.0, 2.0])[torch.arange(b.R) % 3]
    t1, r1 = b.correr(True, True, False, tau=c[:, None].expand(b.R, P).contiguous())
    b.temp = (0.5 * c).contiguous()
    t0, r0 = b.correr(True, True, False)
    assert torch.equal(t0, t1)
    assert torch.equal(bits(r1), bits(r0 / c[:, None, None]))
    # y tau cambia el sorteo: contra sin tau a T = 0.5, iguales solo donde c = 1
    b.temp = torch.full((b.R,), 0.5)
    tb, _ = b.correr(True, True, False)
    assert torch.equal(tb[1::3], t1[1::3])
    assert not torch.equal(tb[0::3], t1[0::3]) and not torch.equal(tb[2::3],
                                                                   t1[2::3])
    fila(f"vivo tau ok  P={P}: tau 1 da los bits de sin tau (sorteo y greedy); "
         "realized_scores = filtrado / tau; tau c a T igual que sin tau a c T")


@pytest.mark.parametrize("P", [5, 7])
def test_minp_en_el_recorrido(_log1p_en_el_interprete, P):
    """Multiplicador de min_p del borrador (``minp_req``): 1) 1 da los bits del kernel
    sin vivo (sorteo con penalizaciones y filtros); 2) m por pedido da los bits del
    recorrido con min_p = min(min_p m, 1) en el pedido y multiplicador 1; 3) un pedido
    sin min_p sigue sin el; 4) min_p m >= 1 deja solo los empatados con el maximo."""
    g = torch.Generator().manual_seed(100 + P)
    bits = lambda t: t.contiguous().view(torch.int32)  # noqa: E731
    b = _Recorrido(R=8, S=P, semilla=200 + P)
    b.penalizar(g)
    b.filtrar()
    b.params[b.bm.MIN_P] = torch.tensor([0.02, 0.05, 0.0, 0.1, 0.02, 0.3, 0.0, 0.07])
    uno = torch.ones(b.R, P)
    t0, r0 = b.correr(True, True, True)
    t1, r1 = b.correr(True, True, True, tau=uno, minp=uno)
    assert torch.equal(t0, t1) and torch.equal(bits(r0), bits(r1))
    m = torch.tensor([4.0, 8.0, 16.0, 2.0, 1.0, 16.0, 1.0, 3.0])
    t2, r2 = b.correr(True, True, True, tau=uno,
                      minp=m[:, None].expand(b.R, P).contiguous())
    base = b.params[b.bm.MIN_P].clone()
    b.params[b.bm.MIN_P] = torch.minimum(base * m, torch.tensor(1.0))
    t3, r3 = b.correr(True, True, True, tau=uno, minp=uno)
    assert torch.equal(t2, t3) and torch.equal(bits(r2), bits(r3))
    sin = base == 0
    assert torch.equal(t2[sin], t0[sin]) and torch.equal(bits(r2[sin]), bits(r0[sin]))
    filtrados = lambda r: (r == float("-inf")).sum().item()  # noqa: E731
    assert filtrados(r2[~sin]) > filtrados(r0[~sin])
    tope = (base * m >= 1.0)
    assert tope.any()
    for x in r2[tope].reshape(-1, b.K):  # una fila por pedido y posicion
        vivos = x[x > float("-inf")]
        assert len(vivos) >= 1 and (vivos == vivos.max()).all()
    fila(f"vivo minp ok  P={P}: multiplicador 1 da los bits del kernel sin vivo; m da "
         "los bits de min_p = min(min_p m, 1); sin min_p no cambia; con min_p m >= 1 "
         "queda solo el maximo")


_FUENTE_WALK_ORIGINAL = ("1f593884d59c4bc163f05dda43699864"
                         "ec4268132dcc1c4bedb578699d6d2fc6")


def test_kernel_del_recorrido_sin_tocar():
    """``_walk_q4_kernel`` (el de la configuracion sin vivo) es el de antes del borrador
    vivo byte a byte (sha256 del fuente desde ``def``, ded08b355d^): tau va en la
    copia ``_walk_q4_tau_kernel``, que suma solo ``tau_ptr`` y ``tau_stride``. El PTX
    lo compara ``ptx_triton_q4.py`` contra el registrado."""
    import hashlib
    import inspect

    from vllm.idiotsavant import borrador_muestreo_q4 as bm

    fuente = inspect.getsource(bm._walk_q4_kernel.fn)
    fuente = fuente[fuente.index("def _walk_q4_kernel("):]
    assert hashlib.sha256(fuente.encode()).hexdigest() == _FUENTE_WALK_ORIGINAL
    viejo = bm._walk_q4_kernel.arg_names
    assert bm._walk_q4_tau_kernel.arg_names == (
        viejo[:viejo.index("num_steps")] + ["tau_ptr", "tau_stride", "minp_ptr"]
        + viejo[viejo.index("num_steps"):])
    fila("vivo kernel ok  _walk_q4_kernel igual al de antes byte a byte; la copia con "
         "tau suma solo tau_ptr, tau_stride y minp_ptr")


def test_tau_sortea_de_la_q_registrada(_log1p_en_el_interprete):
    """Con tau 0,7, filtros y temperatura 0,6, la frecuencia del primer token de 600
    sorteos (semillas distintas) es ``softmax(realized_scores / T)`` (chi cuadrado):
    la q que lee el rechazo es la del sorteo."""
    b = _Recorrido(R=600, S=1, semilla=21, T=0.6, iguales=True)
    b.filtrar()
    tau = torch.full((b.R, 1), 0.7)
    toks, real = b.correr(True, False, True, tau=tau)
    assert torch.equal(real, real[:1].expand_as(real))
    q = torch.softmax(real[0, 0].double() / 0.6, dim=0)
    obs = torch.tensor([(toks[:, 0] == int(t)).sum() for t in b.cand[0, 0]])
    assert obs.sum() == b.R and (obs[q == 0] == 0).all()
    n, esp = obs.double(), q * b.R
    grande = esp >= 5
    o = torch.cat([n[grande], n[~grande].sum()[None]])
    e = torch.cat([esp[grande], esp[~grande].sum()[None]])
    if e[-1] < 5:
        o, e = o[:-1], e[:-1]
    chi2 = float(((o - e) ** 2 / e).sum())
    gl = len(e) - 1
    p = float(torch.special.gammaincc(torch.tensor(gl / 2.0, dtype=torch.float64),
                                      torch.tensor(chi2 / 2.0, dtype=torch.float64)))
    assert p > 1e-3, (chi2, gl, p)
    fila(f"vivo tau sorteo ok  600 sorteos con tau 0,7: chi2 {chi2:.1f} con {gl} "
         f"grados, p {p:.3f}; {int((q == 0).sum())} candidatos filtrados nunca salen")


# --- A2: vivo_engine actuadores contra un servidor falso ---------------------------


class _ServidorFalso:
    """Lo que ve ``vivo_engine actuadores`` del engine: ``/vivo/*``, ``/metrics`` y
    los pedidos. Con tau en respuesta cambian las cuentas de respuesta y el texto del
    grupo vivo; con alfa != 0 en la ranura 1 (la capa de prueba; la 2 es de ceros)
    cambia el texto del grupo vivo. ``ajenos``: pedidos ajenos que caen en el
    intervalo de los primeros pedidos medidos."""

    def __init__(self, opciones, carpeta, control_cambia=False, ajenos=0):
        self.op, self.carpeta = opciones, carpeta
        self.m: dict = {}
        self.tau, self.alfa, self.ranura = False, 0.0, 0
        self.ordenes: list = []
        self.control_cambia = control_cambia
        self.ajenos = ajenos

    def _sumar(self, nombre, v, **et):
        k = (nombre, tuple(sorted(et.items())))
        self.m[k] = self.m.get(k, 0) + v

    def http(self, ruta, k, cuerpo=None):
        assert k == "clave"
        if ruta == "/vivo/estado":
            return {"posiciones": 7, "carpeta": str(self.carpeta),
                    "control_por_ciento": 10, "tau_instalada": True,
                    "tope_norma": 1.0, "rangos_iguales": True}
        tipo = ruta.rsplit("/", 1)[1]
        self.ordenes.append((tipo, cuerpo))
        if tipo == "neutro":
            self.tau, self.alfa, self.ranura = False, 0.0, 0
        elif tipo == "temperatura":
            self.tau = (cuerpo["tramo"] == "respuesta"
                        and any(v != 1 for v in cuerpo["valores"]))
        elif tipo == "alfa":
            self.alfa = cuerpo["alfa"]
            self.ranura = cuerpo.get("ranura", self.ranura)
        suma = {"tablas": f"t{len(self.ordenes)}", "ranuras": "r", "espejo": True,
                "ranura0_cero": True}
        return {"resultados": [{"rango": r, "suma": dict(suma), "despues": {}}
                               for r in (0, 1)]}

    def metricas(self, url):
        return dict(self.m)

    def un_pedido(self, url, clave, caso, semilla, cabeceras=None, **kw):
        x = cabeceras["X-Request-Id"]
        g = self.op.grupo(f"chatcmpl-{x}", 10)
        vivo = g == self.op.VIVO
        tau = self.tau and (vivo or self.control_cambia)
        capa = vivo and self.alfa != 0 and self.ranura == 1
        gn = self.op.GRUPOS[g]
        for t, (pa, ac, pr) in (("pensamiento", (5, 9, 35)),
                                ("respuesta", (4, 7 + tau, 28)),
                                ("herramienta", (1, 2, 7))):
            for n, v in (("pasos", pa), ("aceptados", ac), ("propuestos", pr)):
                self._sumar(f"vllm:q4_vivo_{n}_total", v, tramo=t, grupo=gn)
        self._sumar("vllm:request_success_total", 1 + (self.ajenos > 0))
        self.ajenos = max(self.ajenos - 1, 0)
        r = {"contenido": f"{caso}-{semilla}-{x}-{tau}-{capa}", "razonamiento": None,
             "llamadas": None, "tg": 300.0, "tokens": 100, "mal": False}
        return r, []


class _PanelFalso:
    def __init__(self):
        self.filas: list[str] = []

    def anotar(self, texto):
        self.filas.append(texto)

    def etapa(self, *a, **k):
        pass


@pytest.mark.parametrize("control_cambia", [False, True])
def test_vivo_engine_actuadores_con_servidor_falso(tmp_path, monkeypatch,
                                                    control_cambia):
    """El modo ``actuadores`` de ``vivo_engine`` corre entero del lado del host con un
    servidor falso (sin importar el paquete ``vllm.idiotsavant.vivo``: el ``.venv``
    del panel resuelve ``vllm`` del arbol principal). Todo ok con el servidor bien;
    MAL si el control cambia con tau. Un pedido ajeno en el intervalo repite."""
    import argparse

    import vivo_carga
    import vivo_engine as ve

    op = ve.opciones_vivo()
    from vllm.idiotsavant.vivo import opciones

    assert op.hash_pedido("chatcmpl-x") == opciones.hash_pedido("chatcmpl-x")
    assert [op.grupo(f"chatcmpl-vivoeng-{i}", 10) for i in range(200)] == [
        opciones.grupo(f"chatcmpl-vivoeng-{i}", 10) for i in range(200)]
    (tmp_path / "ficha.json").write_text(json.dumps({"oculto": 64}))
    s = _ServidorFalso(op, tmp_path, control_cambia, ajenos=1)
    monkeypatch.setattr(ve, "exigir_arriba", lambda p: "clave")
    monkeypatch.setattr(ve, "http", s.http)
    monkeypatch.setattr(ve, "CAPAS_PRUEBA", tmp_path / "capas")
    monkeypatch.setattr(ve.time, "sleep", lambda x: None)
    monkeypatch.setattr(vivo_carga, "metricas", s.metricas)
    monkeypatch.setattr(vivo_carga, "un_pedido", s.un_pedido)
    p = _PanelFalso()
    if control_cambia:
        with pytest.raises(SystemExit):
            ve.actuadores(argparse.Namespace(pedidos=1), p)
        assert any(f.startswith("tau") and "MAL control" in f for f in p.filas)
        return
    ve.actuadores(argparse.Namespace(pedidos=1), p)
    assert not [f for f in p.filas if "MAL" in f], p.filas
    assert sum(f.startswith("ajenos") for f in p.filas) == 1
    for nombre in ("tau", "neutro", "capa", "alfa 0", "costo"):
        assert any(f.startswith(nombre) and " ok " in f for f in p.filas), nombre
    assert s.ordenes[-1][0] == "neutro"
    fila(f"vivo actuadores ok  el modo corre en el host con un servidor falso "
         f"({len(p.filas)} filas, {len(s.ordenes)} ordenes, termina en neutro); "
         + ("el caso con el control cambiado es detectado" if control_cambia
            else "servidor bien, ninguna fila en falta")
         + "; un pedido ajeno repite")


@pytest.mark.parametrize("recorta", [False, True])
def test_vivo_engine_tau_queda_puesta(monkeypatch, recorta):
    """``vivo_engine tau --tau todos=...`` manda una orden de temperatura por tramo,
    no manda neutro y la fila lee la tabla de ``/vivo/estado``: MAL si no es la
    pedida (un servidor que recorta)."""
    import argparse

    import vivo_engine as ve

    P = 7
    tabla = [[1.0] * P for _ in range(3)]
    ordenes = []

    def http(ruta, k, cuerpo=None):
        if ruta == "/vivo/estado":
            return {"tau_tramo": tabla, "rangos_iguales": True}
        ordenes.append((ruta, cuerpo))
        t = ve.opciones_vivo().TRAMOS.index(cuerpo["tramo"])
        tabla[t] = [max(x, 0.6) if recorta else x for x in cuerpo["valores"]]
        suma = {"espejo": True, "ranura0_cero": True, "tablas": "x"}
        return {"resultados": [{"suma": suma}, {"suma": suma}]}

    monkeypatch.setattr(ve, "exigir_arriba", lambda p: "clave")
    monkeypatch.setattr(ve, "http", http)
    p = _PanelFalso()
    a = argparse.Namespace(tau=["todos=" + ",".join(["0.5"] * P)])
    if recorta:
        with pytest.raises(SystemExit):
            ve.modo_tau(a, p)
        assert any(f.startswith("tau") and "MAL" in f for f in p.filas)
    else:
        ve.modo_tau(a, p)
        assert tabla == [[0.5] * P] * 3
        assert any(f.startswith("tau          ok ") for f in p.filas), p.filas
    assert [r for r, _ in ordenes] == ["/vivo/temperatura"] * 3
    fila(f"vivo tau ok  {len(ordenes)} ordenes de temperatura sin neutro; "
         + ("la tabla recortada da MAL" if recorta else "fila ok con la tabla leida"))


@pytest.mark.parametrize("recorta", [False, True])
def test_vivo_engine_empujon_queda_puesto(monkeypatch, recorta):
    """``vivo_engine empujon --lista 512 --beta-lista 1,1,2 --beta-pares 2`` (y
    ``subir`` con las mismas opciones): las ordenes de la lista por tramo, la de
    forma plana y siembra 0 y la de ``beta_pares``, sin neutro; la fila lee
    ``/vivo/estado``: MAL si no es lo pedido (un servidor que recorta beta_pares).
    ``revisar_empujon`` corta antes de arrancar lo que no se puede cumplir, y sin
    ``--lista`` no hay nada que revisar ni mandar."""
    import argparse

    import vivo_engine as ve

    P = 7
    est = {"beta_tramo": [[0.0] * P for _ in range(3)], "beta_pares_tramo": [0.0] * 3,
           "n_tramo": [1024] * 3, "forma_tramo": ["decae"] * 3,
           "rangos_iguales": True, "pares_n": 4096, "posiciones": P}
    ordenes = []

    def http(ruta, k, cuerpo=None):
        if ruta == "/vivo/estado":
            return est
        assert ruta == "/vivo/memoria", ruta
        ordenes.append(cuerpo)
        for t in cuerpo.get("tramos", []):
            if "beta" in cuerpo:
                est["beta_tramo"][t] = list(cuerpo["beta"])
            if "n" in cuerpo:
                est["n_tramo"][t] = cuerpo["n"]
            if "forma" in cuerpo:
                est["forma_tramo"][t] = cuerpo["forma"]
            if "beta_pares" in cuerpo:
                est["beta_pares_tramo"][t] = (min(cuerpo["beta_pares"], 1.0)
                                              if recorta else cuerpo["beta_pares"])
        suma = {"espejo": True, "ranura0_cero": True, "tablas": "x"}
        return {"resultados": [{"suma": suma}, {"suma": suma}]}

    monkeypatch.setattr(ve, "exigir_arriba", lambda p: "clave")
    monkeypatch.setattr(ve, "http", http)
    p = _PanelFalso()
    a = argparse.Namespace(lista=512, beta_lista="1,1,2", beta_pares=2.0,
                           listas="compartida", cruce=0.0, memoria=512, pares=4096)
    ve.revisar_empujon(a)
    if recorta:
        with pytest.raises(SystemExit):
            ve.modo_empujon(a, p)
        assert any(f.startswith("empujon      MAL") for f in p.filas), p.filas
    else:
        ve.modo_empujon(a, p)
        assert est["beta_tramo"] == [[1.0] * P, [1.0] * P, [2.0] * P]
        assert est["beta_pares_tramo"] == [2.0] * 3
        assert est["n_tramo"] == [512] * 3 and est["forma_tramo"] == ["plana"] * 3
        assert any(f.startswith("empujon      ok ") for f in p.filas), p.filas
    assert not any("neutro" in str(o) for o in ordenes)
    assert ordenes[-1] == {"tramos": [0, 1, 2], "beta_pares": 2.0,
                           "motivo": "vivo_engine empujon"}
    for malo in (dict(memoria=0), dict(lista=1024), dict(pares=0)):
        with pytest.raises(SystemExit):
            ve.revisar_empujon(argparse.Namespace(**{**vars(a), **malo}))
    with pytest.raises(SystemExit):
        ve.revisar_empujon(argparse.Namespace(**{**vars(a), "lista": None}))
    ve.revisar_empujon(argparse.Namespace(**{**vars(a), "lista": None,
                                             "beta_pares": None}))
    fila(f"vivo empujon ok  {len(ordenes)} ordenes de memoria sin neutro; "
         + ("beta_pares recortado da MAL" if recorta else "fila ok con /vivo/estado"))


def test_vivo_engine_subir_sin_lista_empujon_apagado():
    """``subir`` sin ``--lista``: la fila ``empujon`` lee ``/vivo/estado`` y da ok
    solo con beta 0 y ``beta_pares`` 0 en todo; MAL si algo quedo puesto o si con la
    memoria faltan las tablas; sin la memoria, ok (nada que empujar)."""
    import vivo_engine as ve

    P = 7
    est = {"beta_tramo": [[0.0] * P for _ in range(3)], "beta_pares_tramo": [0.0] * 3,
           "n_tramo": [512] * 3, "forma_tramo": ["plana"] * 3, "pares_n": 0,
           "memoria": {}}
    ok, f = ve.fila_empujon_apagado(est)
    assert ok and f == ("empujon      ok  apagado: beta 0 en 3 tramos x 7 posiciones, "
                        "beta_pares 0 en 3 tramos (pares apagados; leido de "
                        "/vivo/estado)"), f
    assert "pares instalados 4096" in ve.fila_empujon_apagado(
        {**est, "pares_n": 4096})[1]
    puesto = {**est, "beta_tramo": [[0.0] * P, [0.0] * P, [0.0] * (P - 1) + [2.0]]}
    for malo in (puesto, {**est, "beta_pares_tramo": [0.0, 2.0, 0.0]},
                 {**est, "beta_tramo": None, "beta_pares_tramo": None},
                 {**est, "beta_pares_tramo": None}):
        ok, f = ve.fila_empujon_apagado(malo)
        assert not ok and f.startswith("empujon      MAL"), f
    ok, f = ve.fila_empujon_apagado({"memoria": None})
    assert ok and "sin la memoria" in f
    fila("vivo empujon apagado ok  fila de subir sin --lista: ok en cero, MAL "
         "puesto o ilegible")


def test_vivo_engine_carga_con_presupuesto(monkeypatch):
    """``carga --presupuesto``: cada pedido lleva solo ``thinking_token_budget`` en
    rotacion (sin valores, 4096/8192/16384/24576) y la fila cuenta cuantos; sin la
    opcion el cuerpo es el de siempre."""
    import argparse

    import vivo_carga
    import vivo_engine as ve

    cuerpos = []

    def pedir(url, clave, cuerpo, tope, cabeceras):
        cuerpos.append(dict(cuerpo))
        return {"tokens": 1, "contenido": "x", "llamadas": [], "razonamiento": "y",
                "tg": 1.0, "fin": "stop", "prompt": 10}

    monkeypatch.setattr(vivo_carga, "pedir", pedir)
    monkeypatch.setattr(vivo_carga, "metricas", lambda url: {})
    monkeypatch.setattr(vivo_carga.time, "sleep", lambda x: None)
    monkeypatch.setattr(vivo_carga.time, "time",
                        iter(range(0, 10 ** 6, 1000)).__next__)
    caso = next(iter(vivo_carga.CASOS))
    p = _PanelFalso()
    rot = ve.presupuestos(ve.PRESUPUESTOS_CARGA)
    assert rot == [4096, 8192, 16384, 24576]
    rs = ve.rondas(p, "clave", 0, [caso] * 5, "carga", presupuesto=rot)
    assert [c["thinking_token_budget"] for c in cuerpos] == rot + rot[:1]
    assert ve.fila_presupuesto(rs).startswith("presupuesto  5 de 5 pedidos")
    base = vivo_carga.un_pedido("u", "clave", caso, 7)
    cuerpos.clear()
    ve.rondas(p, "clave", 0, [caso], "carga")
    assert "thinking_token_budget" not in cuerpos[0]
    assert base[0]["presupuesto"] is None
    assert ve.fila_presupuesto([base[0]]).startswith("presupuesto  0 de 1")
    con = vivo_carga.un_pedido("u", "clave", caso, 7, presupuesto=64)
    assert con[0]["presupuesto"] == 64
    assert ve.presupuestos("64,128") == [64, 128] and ve.presupuestos(None) is None
    for malo in ("0", "x", "-3"):
        with pytest.raises(SystemExit):
            ve.presupuestos(malo)
    ap_args = argparse.Namespace(arbol_presupuesto=True, sin_arbol=False)
    env = {"Q4_ARBOL_PRESUPUESTO": "0"}
    assert "prendido" in ve.env_arbol_presupuesto(env, ap_args)
    assert env["Q4_ARBOL_PRESUPUESTO"] == "1"
    env = {"Q4_ARBOL_PRESUPUESTO": "1"}
    assert "apagado" in ve.env_arbol_presupuesto(
        env, argparse.Namespace(arbol_presupuesto=False, sin_arbol=False))
    assert "Q4_ARBOL_PRESUPUESTO" not in env
    with pytest.raises(SystemExit):
        ve.env_arbol_presupuesto({}, argparse.Namespace(arbol_presupuesto=True,
                                                        sin_arbol=True))
    fila("vivo presupuesto ok  carga en rotacion, fila con la cuenta, cuerpo de "
         "siempre sin la opcion; subir --arbol-presupuesto pone Q4_ARBOL_PRESUPUESTO")


def test_clave_origenes_401():
    """``vivo_engine clave``: los 401 del registro del engine por origen (ip) y ruta;
    las lineas sin forma de acceso van aparte; un 1401 en otra linea no cuenta."""
    import re

    import vivo_engine as ve

    lineas = ['INFO:     172.18.0.5:41234 - "POST /v1/chat/completions HTTP/1.1" 401 '
              'Unauthorized',
              'INFO:     172.18.0.5:41240 - "POST /v1/chat/completions HTTP/1.1" 401 '
              'Unauthorized',
              'INFO:     172.18.0.1:5000 - "GET /v1/models?x=1 HTTP/1.1" 401 '
              'Unauthorized',
              "ERROR algo unauthorized sin acceso"]
    c = ve.origenes_401(lineas)
    assert c == {("172.18.0.5", "POST /v1/chat/completions"): 2,
                 ("172.18.0.1", "GET /v1/models"): 1, ("?", "?"): 1}
    assert not re.search(r"\b401\b", "tokens 1401 de 2000")
    dash, ajenos = ve.separar_401(c, {"172.18.0.5"})
    assert dash == {("172.18.0.5", "POST /v1/chat/completions"): 2}
    assert ajenos == {("172.18.0.1", "GET /v1/models"): 1, ("?", "?"): 1}
    assert ve.valor_env('A=1\nX_KEY="abc"\n', "X_KEY") == "abc"
    assert ve.valor_env("XX_KEY=abc\n", "X_KEY") is None
    assert ve.comparar_claves("a", "a", "a", "p") == {
        "dashboard_archivo": True, "dashboard_vivo": True,
        "distinta_produccion": True}
    assert ve.comparar_claves("a", "b", "a", "a") == {
        "dashboard_archivo": False, "dashboard_vivo": True,
        "distinta_produccion": False}
    assert not any(ve.comparar_claves(None, None, None, None).values())
    fila("vivo clave ok  401 por origen y ruta; los del dashboard (por su IP) aparte "
         "de los ajenos; igualdad de claves sin valores")


def test_opencode_alternado_cuentas():
    """``vivo_engine opencode --alternar-minutos``: las cuentas de cada bloque (grupo
    vivo, por tramo y posicion) se suman en su condicion; el control no entra; la
    fila da aceptados por paso, por posicion y la diferencia con menos neutro."""
    import vivo_engine as ve

    pre = "vllm:q4_vivo_"

    def lectura(pasos, acept, pos, ctl=0.0):
        m = {}
        for t in ("pensamiento", "respuesta", "herramienta"):
            for g, f in (("vivo", 1.0), ("control", ctl)):
                et = (("grupo", g), ("tramo", t))
                m[(f"{pre}pasos_total", et)] = pasos * f
                m[(f"{pre}aceptados_total", et)] = acept * f
                for j, v in enumerate(pos):
                    m[(f"{pre}aceptados_pos_total",
                       tuple(sorted((*et, ("posicion", str(j))))))] = v * f
        return m

    l0 = lectura(0, 0, [0, 0])
    l1 = lectura(100, 150, [80, 70], ctl=5.0)    # bloque con: 1,50 por paso
    l2 = lectura(300, 350, [180, 170], ctl=9.0)  # bloque neutro: 200 pasos, 1,00
    l3 = lectura(400, 500, [260, 240], ctl=9.0)  # con otra vez: 100 pasos, 1,50
    acum = {"con": {}, "neutro": {}}
    for cond, a_, b_ in (("con", l0, l1), ("neutro", l1, l2), ("con", l2, l3)):
        ve.sumar_cuentas(acum[cond], ve.cuentas_tramo(a_, b_))
    assert acum["con"][("respuesta", "pasos")] == 200
    assert acum["con"][("respuesta", "acept")] == 300
    assert acum["con"][("respuesta", 0)] == 160
    assert acum["neutro"][("herramienta", 1)] == 100
    filas = ve.texto_alternado(acum)
    assert len(filas) == 3
    assert filas[0] == ("pensamiento: con 1.500 (200 pasos; 0.80 / 0.70), neutro "
                        "1.000 (200 pasos; 0.50 / 0.50); diferencia +0.500 (+0.30 / "
                        "+0.20)")
    fila("vivo alternado ok  bloques con y neutro sumados por condicion (solo grupo "
         "vivo); aceptados por paso, por posicion y diferencia")


def test_opencode_fases_pedido_y_copia(tmp_path):
    """``vivo_engine opencode`` para la prueba Pagoda: el pedido sale del archivo
    (textual); con ``--plan-agente`` van dos fases (plan con el pedido, build_high
    con «Implement the plan.» en la misma sesion, la del primer evento); filas por
    fase con pasos, aceptados y tokens por tramo; la copia final de ``trabajo`` va
    sin ``node_modules`` y no pisa una carpeta que ya existe; el grupo de opencode
    se corta entero."""
    import argparse
    import json
    import signal
    import subprocess

    import vivo_engine as ve

    def ns(**kw):
        base = dict(pedido="", pedido_archivo="", plan_agente="", agente="build_high",
                    mensaje_build="Implement the plan.")
        return argparse.Namespace(**{**base, **kw})

    pedido = ve.texto_pedido(ns(pedido_archivo="pagoda"))
    assert pedido.startswith("Design and create a very creative, elaborate")
    assert pedido.endswith("via http port 8500 in my network via ipv6")
    assert ve.texto_pedido(ns()) == ve.PEDIDO_RPG
    with pytest.raises(SystemExit):
        ve.texto_pedido(ns(pedido="x", pedido_archivo="pagoda"))
    assert ve.fases_opencode(ns(), pedido) == [("build_high", pedido)]
    fases = ve.fases_opencode(ns(plan_agente="plan"), pedido)
    assert fases == [("plan", pedido), ("build_high", "Implement the plan.")]
    assert ve.eventos_fase(tmp_path, fases, 1).name == "eventos_2_build_high.jsonl"
    assert ve.eventos_fase(tmp_path, fases[:1], 0).name == "eventos.jsonl"

    ev = tmp_path / "ev.jsonl"
    ev.write_text("no json\n" + json.dumps({"type": "step_start",
                                             "sessionID": "ses_principal"}) + "\n"
                  + json.dumps({"type": "tool_use", "sessionID": "ses_hijo"}) + "\n")
    assert ve.sesion_de_eventos(ev) == "ses_principal"
    assert ve.sesion_de_eventos(tmp_path / "no_existe") is None

    pre = "vllm:q4_vivo_"

    def lectura(f):
        m = {("vllm:request_success_total", ()): 3 * f,
             ("vllm:generation_tokens_total", ()): 90 * f}
        for i, t in enumerate(("pensamiento", "respuesta", "herramienta")):
            for g in ("vivo", "control"):
                et = (("grupo", g), ("tramo", t))
                m[(f"{pre}pasos_total", et)] = (10 + i) * f
                m[(f"{pre}aceptados_total", et)] = (20 + i) * f
            m[(f"{pre}tokens_total", (("tramo", t),))] = 30 * f
        return m

    filas = ve.texto_fase(2, "build_high", lectura(0), lectura(1), 60)
    assert filas[0].startswith("fase 2       build_high (1:00): 3 pedidos terminados, "
                               "90 tokens")
    assert filas[2] == ("fase 2       build_high respuesta: 22 pasos, 42 aceptados, "
                        "30 tokens")

    trabajo = tmp_path / "trabajo"
    (trabajo / "node_modules" / "three").mkdir(parents=True)
    (trabajo / "node_modules" / "three" / "x.js").write_text("x")
    (trabajo / "src").mkdir()
    (trabajo / "src" / "escena.js").write_text("abc")
    (trabajo / "package.json").write_text("{}")
    destino = tmp_path / "8"
    assert ve.copiar_trabajo(trabajo, destino) == (2, 5)
    assert not (destino / "node_modules").exists()
    with pytest.raises(SystemExit):
        ve.copiar_trabajo(trabajo, destino)

    # un hijo en segundo plano (como el servidor web que levante el modelo) muere
    # con el corte del grupo
    proc = subprocess.Popen(["sh", "-c", "sleep 300 & sleep 300"],
                            start_new_session=True)
    texto = ve.cortar_grupo(proc)
    assert "SIGTERM" in texto and "sin procesos del grupo" in texto, texto
    try:
        os.killpg(proc.pid, 0)
        quedan = True
    except ProcessLookupError:
        quedan = False
    if quedan:
        os.killpg(proc.pid, signal.SIGKILL)
    assert not quedan

    # tapar por regla: nombre con forma de credencial, .git, permisos 600/700; no
    # baja a node_modules ni a lo ya tapado; los enlaces no cuentan
    arbol = tmp_path / "cfg"
    for rel in ("ok.jsonc", "sub/leer.md", ".secrets/k", ".git/config",
                "node_modules/x/api_key.js", "certs/a.pem", "sub/.env.local",
                "privado.json"):
        (arbol / rel).parent.mkdir(parents=True, exist_ok=True)
        (arbol / rel).write_text("x")
    (arbol / "privado.json").chmod(0o600)
    (arbol / "enlace_token").symlink_to(arbol / "ok.jsonc")
    assert sorted(x.relative_to(arbol).as_posix()
                  for x in ve.tapar_credenciales([arbol])) == [
        ".git", ".secrets", "certs", "privado.json", "sub/.env.local"]

    # el plan: caracteres de texto de la fase (partes text), no de herramientas
    ev.write_text("\n".join(json.dumps(x) for x in (
        {"type": "text", "part": {"type": "text", "text": "a" * 300}},
        {"type": "tool_use", "part": {"type": "tool", "text": "b" * 900}},
        {"type": "text", "part": {"type": "text", "text": "c" * 250}})) + "\nroto\n")
    assert ve.texto_de_eventos(ev) == 550 >= ve.PLAN_MINIMO
    assert ve.planes_en(trabajo) == []
    (trabajo / "PLAN.md").write_text("p" * ve.PLAN_MINIMO)
    (trabajo / "node_modules" / "three" / "README.md").write_text("r" * 900)
    assert ve.planes_en(trabajo) == [trabajo / "PLAN.md"]

    # puerto: ocupado se ve (sin tocar a quien lo tiene); suelto, libre
    import socket

    s = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
    s.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
    s.bind(("::", 0))
    s.listen(1)
    ocupado = s.getsockname()[1]
    try:
        libre, detalle = ve.puerto_libre(ocupado)
        assert not libre and "ocupado" in detalle
    finally:
        s.close()
    assert ve.puerto_libre(ocupado)[0]

    # el comando para servir la copia (no se ejecuta)
    assert ve.comando_servir(destino, 8500) == (
        f"python3 -m http.server 8500 --bind :: --directory {destino}  (sin "
        "index.html ni servidor reconocible: revisar)")
    (destino / "index.html").write_text("<html>")
    assert ve.comando_servir(destino, 8500) == (
        f"python3 -m http.server 8500 --bind :: --directory {destino}")
    (destino / "server.mjs").write_text("")
    assert ve.comando_servir(destino, 8500) == (
        f"cd {destino} && npm install && PORT=8500 node server.mjs")
    (destino / "package.json").write_text(json.dumps({"scripts": {"start": "x"}}))
    assert ve.comando_servir(destino, 8500) == (
        f"cd {destino} && npm install && PORT=8500 npm start")

    # procesos con su carpeta de trabajo dentro de la sesion
    hijo = subprocess.Popen(["sleep", "60"], cwd=trabajo / "src")
    try:
        assert hijo.pid in ve.procesos_en(tmp_path)
    finally:
        hijo.kill()
        hijo.wait()
    assert hijo.pid not in ve.procesos_en(tmp_path)
    fila("vivo opencode fases ok  pedido Pagoda textual del archivo; plan y luego "
         "build_high en la misma sesion; texto del plan contado; filas por fase; "
         "copia sin node_modules y sin pisar; comando para servir; puerto ocupado "
         "detectado; corte del grupo entero; procesos de la sesion vistos")


def test_opencode_aislado_node():
    """En el aislamiento de opencode estan ``node`` y ``npm`` del sistema; la cache
    de npm (y la de pip) va a la carpeta de la sesion, que se puede escribir (el
    home es de solo lectura); el registro de npm responde por la red. No se instala
    ningun paquete."""
    import shutil
    import subprocess
    import uuid

    import vivo_engine as ve

    home = pathlib.Path.home()
    raiz = home / ".cache" / f"q4_vivo_prueba_node_{uuid.uuid4().hex[:8]}"
    try:
        d = ve.sesion_opencode(raiz, cache=False)

        def corre(sh: str, tope: int = 120) -> subprocess.CompletedProcess:
            return subprocess.run(ve.comando_aislado(["sh", "-c", sh], raiz, d),
                                  capture_output=True, text=True, timeout=tope)

        r = corre("node --version && npm --version && command -v node")
        assert r.returncode == 0, r.stderr[-2000:]
        version_node, version_npm, ruta_node = r.stdout.split()
        r = corre("npm config get cache")
        assert r.returncode == 0 and r.stdout.strip() == str(d["cache"] / "npm"), (
            r.stdout, r.stderr[-1000:])
        r = corre(f"mkdir -p {d['cache'] / 'npm'} && touch {d['cache'] / 'npm'}/x "
                  f"&& echo $PIP_CACHE_DIR")
        assert r.returncode == 0 and r.stdout.strip() == str(d["cache"] / "pip")
        r = corre("npm init -y >/dev/null && test -f package.json")
        assert r.returncode == 0, r.stderr[-1000:]
        assert (d["trabajo"] / "package.json").is_file()
        r = corre("npm ping", tope=120)
        assert r.returncode == 0, r.stderr[-2000:]
    finally:
        shutil.rmtree(raiz, ignore_errors=True)
    fila(f"vivo opencode node ok  en el aislamiento node {version_node} "
         f"({ruta_node}) y npm {version_npm}; cache de npm y pip en la sesion; "
         "npm init escribe en trabajo; el registro de npm responde (npm ping)")


def test_opencode_aislado():
    """``vivo_engine opencode`` corre opencode con bwrap (``comando_aislado``):
    escribe en su carpeta ``trabajo``; no en el repositorio, ni en el home, ni en el
    /tmp del host; no ve credenciales, la configuracion de los engines ni el socket
    de docker; llega a un servidor local por la red; opencode arranca y lee su
    configuracion (sus agentes)."""
    import hashlib
    import http.server
    import json
    import shutil
    import subprocess
    import threading
    import uuid

    import vivo_engine as ve

    home = pathlib.Path.home()
    raiz = home / ".cache" / f"q4_vivo_prueba_aislado_{uuid.uuid4().hex[:8]}"
    repo = pathlib.Path(__file__).resolve().parents[2]
    marca = uuid.uuid4().hex[:8]
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0),
                                          http.server.SimpleHTTPRequestHandler)
    hilo = threading.Thread(target=srv.serve_forever, daemon=True)
    hilo.start()
    try:
        d = ve.sesion_opencode(raiz)

        def corre(sh: str) -> subprocess.CompletedProcess:
            return subprocess.run(ve.comando_aislado(["sh", "-c", sh], raiz, d),
                                  capture_output=True, text=True, timeout=120)

        assert corre(f"echo x > {d['trabajo']}/a.txt").returncode == 0
        assert (d["trabajo"] / "a.txt").read_text() == "x\n"
        for destino in (repo / "tests" / "idiotsavant" / f"_aislado_{marca}.py",
                        home / f"_aislado_{marca}", home / ".config" / f"_a_{marca}"):
            r = corre(f"echo x > {destino}")
            assert r.returncode != 0 and not destino.exists(), destino
        corre(f"echo x > /tmp/_aislado_{marca}")
        assert not pathlib.Path(f"/tmp/_aislado_{marca}").exists()
        ocultos = [home / n for n in (".ssh", ".gnupg", ".docker", ".codex",
                                      ".claude/.credentials.json", ".claude/projects",
                                      ".claude/settings.json", ".gemini",
                                      ".git-credentials", ".config/gh",
                                      "Proyectos/ai/conf/engines", "proyectos")]
        ocultos += [pathlib.Path("/var/run/docker.sock"), pathlib.Path("/run/user")]
        for x in ocultos:
            assert corre(f"test -e {x}").returncode != 0, x
        # lo que parece credencial en lo montado: carpetas vacias, archivos vacios
        # ({} los .json); las conocidas de la configuracion de opencode, entre ellas
        tapados = ve.tapar_credenciales(ve.raices_montadas(home))
        # la otra, la de los adjuntos: texto con la clave tapada (no la pisa nadie)
        assert ve.tapar("sin clave") == "sin clave"
        conocidas = [home / ".config/opencode" / n for n in (
            ".secrets", "service.json", "antigravity-accounts.json", "codemap/certs")]
        assert all(x in tapados for x in conocidas if x.exists())
        for x in tapados:
            if x.is_dir():
                r = corre(f"ls -A {x} | wc -l")
                assert r.returncode == 0 and r.stdout.strip() == "0", (x, r.stderr)
            else:
                r = corre(f"wc -c < {x}")
                largo = "2" if x.suffix == ".json" else "0"
                assert r.returncode == 0 and r.stdout.strip() == largo, (x, r.stderr)
        # skills de ~/.claude/skills (y los destinos de sus enlaces) se ven igual
        skills = [s for s in (home / ".claude/skills").glob("*/SKILL.md")]
        for s in skills:
            r = corre(f"sha256sum < {s}")
            assert r.returncode == 0, (s, r.stderr)
            assert r.stdout.split()[0] == hashlib.sha256(s.read_bytes()).hexdigest()
        assert corre(f"echo x > {home}/.claude/skills/_x_{marca}").returncode != 0
        r = corre(f"curl -s -o /dev/null -w '%{{http_code}}' "
                  f"http://127.0.0.1:{srv.server_address[1]}/")
        assert r.returncode == 0 and r.stdout == "200", (r.stdout, r.stderr)
        # secreto de opencode: en su ruta se lee el archivo de la sesion (600), no el
        # del usuario (se comparan hashes: ningun contenido va al registro)
        import stat

        sec = ve.secreto_sesion(raiz.parent / f"{raiz.name}.sec", f"prueba-{marca}")
        try:
            assert stat.S_IMODE(sec.stat().st_mode) == 0o600
            r = subprocess.run(ve.comando_aislado(
                ["cat", str(home / ve.SECRETO_OPENCODE)], raiz, d, secreto=sec),
                capture_output=True, text=True, timeout=60)
            h, rc = hashlib.sha256(r.stdout.encode()).hexdigest(), r.returncode
            del r
            assert rc == 0
            assert h == hashlib.sha256(f"prueba-{marca}".encode()).hexdigest()
            real = home / ve.SECRETO_OPENCODE
            if real.is_file():
                assert h != hashlib.sha256(real.read_bytes()).hexdigest()
        finally:
            sec.unlink(missing_ok=True)
        # el DNS del sistema se ve (el engine va por su nombre publico)
        r = corre("cat /etc/resolv.conf")
        assert r.returncode == 0 and "nameserver" in r.stdout, r.stderr
        # servidor propio (--standalone, como opencode run): el servicio de fondo
        # del usuario no se ve
        # los agentes y sus prompts resueltos adentro, iguales a los de afuera (por
        # hash: ningun prompt ni cabecera va al registro)
        def prompts(cmd: list[str]) -> dict[str, str]:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
            assert r.returncode == 0, r.stderr[-2000:]
            ag = json.loads(r.stdout)
            del r
            return {x["id"]: hashlib.sha256(json.dumps(x.get("system"),
                                                       sort_keys=True).encode()
                                            ).hexdigest() for x in ag}

        agentes = [str(ve.OPENCODE), "debug", "agents", "--standalone"]
        adentro = prompts(ve.comando_aislado(agentes, raiz, d))
        afuera = prompts(agentes)
        assert {"plan", "build_high"} <= set(adentro)
        assert adentro == afuera, sorted(x for x in afuera
                                         if adentro.get(x) != afuera[x])
    finally:
        srv.shutdown()
        shutil.rmtree(raiz, ignore_errors=True)
    fila(f"vivo opencode aislado ok  escribe en trabajo; repositorio, home y /tmp del "
         f"host no; {len(ocultos)} rutas de credenciales, engines, repositorio y "
         f"sockets ocultas; {len(tapados)} rutas con forma de credencial en lo "
         f"montado, vacias; {len(skills)} skills de ~/.claude "
         f"iguales; red local responde; {len(adentro)} agentes con el prompt igual "
         "al de afuera (plan y build_high incluidos)")


# --- A2: rutas con dos rangos --------------------------------------------------------


@pytest.mark.parametrize("P", [5, 7])
def test_rutas_de_los_actuadores(vivo_env, monkeypatch, P):
    import prometheus_client as pc
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from vllm.idiotsavant.vivo import control, corrida, metricas, opciones, rutas

    monkeypatch.setattr(control, "_tau_instalada", lambda: True)
    monkeypatch.setattr(rutas, "EXTERNO", {})
    rangos = [control.Vivo(4, torch.device("cpu"), r, _borrador_falso(p=P), None)
              for r in (0, 1)]
    sabotaje = {"activo": False}
    pedidas = []

    class Motor:
        async def collective_rpc(self, method, timeout=None, args=(), kwargs=None):
            o = args[0]
            pedidas.append(o["tipo"])
            out = []
            for v in rangos:
                o_ = dict(o)
                if sabotaje["activo"] and v.rango == 1 and o_["tipo"] == "temperatura":
                    o_["valores"] = [x * 0.5 for x in o_["valores"]]
                if o_["tipo"] == "estado":
                    out.append(v.estado())
                elif o_["tipo"] == "deshacer":
                    out.append(v.deshacer(o_["id"]))
                else:
                    out.append(v.aplicar(o_))
            return out

    reg = pc.CollectorRegistry()
    prom = metricas.instalar_prom(functools.partial(pc.Gauge, registry=reg),
                                  functools.partial(pc.Counter, registry=reg), P)
    app = FastAPI()
    app.state.args = types.SimpleNamespace(api_key="clave", admin_api_key=None)
    app.state.engine_client = Motor()
    rutas.registrar(app)
    c = TestClient(app)
    h = {"Authorization": "Bearer clave"}
    g = torch.Generator().manual_seed(P)
    capa = _guardar_capa(vivo_env / "c.safetensors", *_capa_chica(g))
    assert c.post("/vivo/neutro", json={}).status_code == 401
    # validacion de la API (400 sin tocar los rangos)
    n0 = len(pedidas)
    for ruta, cuerpo in (
            ("temperatura", {"tramo": 0, "valores": ["x"] * P}),
            ("temperatura", {"tramo": 0, "tramos": [1], "valores": [1.0] * P}),
            ("temperatura", {"tramo": "otro", "valores": [1.0] * P}),
            ("alfa", {"tramo": 0, "alfa": 2}),
            ("ranura", {"ranura": 1, "version": 1,
                        "archivo": "/no/existe.safetensors"}),
            ("ranura", {"ranura": 1, "version": True, "archivo": capa}),
            ("externo", {"origen": "entrenador", "tramo": 0, "valores": 3})):
        r = c.post(f"/vivo/{ruta}", headers=h, json=cuerpo)
        assert r.status_code == 400 and r.json()["detail"], (ruta, cuerpo, r.text)
    assert len(pedidas) == n0
    # rechazo de los rangos (largo de valores, ranura vacia): 400 con el motivo
    r = c.post("/vivo/temperatura", headers=h,
               json={"tramo": 0, "valores": [1.0] * (P + 1)})
    assert r.status_code == 400 and "posiciones" in r.json()["detail"], r.text
    r = c.post("/vivo/alfa", headers=h, json={"tramo": 1, "alfa": 0.5, "ranura": 1})
    assert r.status_code == 400 and "vacia" in r.json()["detail"], r.text
    # aplicadas: antes y despues, metricas, evento
    r = c.post("/vivo/temperatura", headers=h, json={
        "tramo": "pensamiento", "valores": [0.8] * P, "motivo": "prueba"})
    assert r.status_code == 200, r.text
    res = r.json()["resultados"]
    assert res[0]["antes"]["tau"]["pensamiento"] == [1.0] * P
    assert res[0]["suma"] == res[1]["suma"]
    foto = prom.foto()
    assert abs(foto["temperatura{tramo=pensamiento,posicion=0}"] - 0.8) < 1e-6
    assert foto["ordenes{tipo=temperatura}"] == 1
    r = c.post("/vivo/ranura", headers=h, json={"ranura": 1, "version": 2,
                                                "archivo": capa})
    assert r.status_code == 200, r.text
    r = c.post("/vivo/alfa", headers=h, json={"tramo": 1, "alfa": 0.5, "ranura": 1})
    assert r.status_code == 200, r.text
    foto = prom.foto()
    assert foto["alfa{tramo=respuesta}"] == 0.5
    assert foto["ranura_activa{tramo=respuesta}"] == 1
    assert foto["ranura_version{ranura=1}"] == 2
    r = c.post("/vivo/ranura", headers=h, json={"ranura": 1, "version": 3,
                                                "archivo": capa})
    assert r.status_code == 400 and "alfa > 0" in r.json()["detail"], r.text
    # sumas distintas entre rangos: se deshace en los dos y 500
    antes = [v.suma() for v in rangos]
    sabotaje["activo"] = True
    r = c.post("/vivo/temperatura", headers=h, json={"tramo": 2,
                                                     "valores": [1.5] * P})
    sabotaje["activo"] = False
    assert r.status_code == 500 and "deshecha" in r.json()["detail"], r.text
    assert [v.suma() for v in rangos] == antes and pedidas[-1] == "deshacer"
    # externo: metricas del entrenador y del vigia, evento, estado
    r = c.post("/vivo/externo", headers=h, json={
        "origen": "entrenador", "tramo": 0, "motivo": "adaptador_rapido",
        "valores": {"perdida": 0.25, "pasos": 40, "segundos_tanda": 1.0,
                    "version": 2}})
    assert r.status_code == 200, r.text
    r = c.post("/vivo/externo", headers=h, json={
        "origen": "vigia", "tramo": 1, "valores": {"estado": 2, "vueltas_atras": 1,
                                                    "alfa": 0.5, "version": 2}})
    assert r.status_code == 200, r.text
    foto = prom.foto()
    assert foto["entrenador_perdida{tramo=pensamiento}"] == 0.25
    assert foto["entrenador_pasos{tramo=pensamiento}"] == 40
    assert foto["vigia_estado{tramo=respuesta}"] == 2
    assert foto["vigia_vueltas_atras{tramo=respuesta}"] == 1
    # control en caliente: solo en la API (no va a los rangos), lo llevan los
    # pedidos que entran desde ahora y el worker y el planificador lo usan
    monkeypatch.setattr(rutas, "_CONTROL_ANTES", [])
    reg_api = corrida.registro_api()
    pc0 = reg_api.por_ciento
    n0 = len(pedidas)
    for cuerpo in ({"por_ciento": 101}, {"por_ciento": True}, {"por_ciento": 2.5},
                   {"deshacer": True}):
        r = c.post("/vivo/control", headers=h, json=cuerpo)
        assert r.status_code == 400 and r.json()["detail"], (cuerpo, r.text)
    r = c.post("/vivo/control", headers=h, json={"por_ciento": 100, "motivo": "ab"})
    assert r.status_code == 200, r.text
    assert r.json()["antes"] == {"por_ciento": pc0}
    assert r.json()["despues"] == {"por_ciento": 100}
    assert len(pedidas) == n0 and prom.foto()["ordenes{tipo=control}"] == 1
    sp = types.SimpleNamespace(extra_args=None)
    corrida.entrada_chat(types.SimpleNamespace(reasoning_effort=None),
                         "chatcmpl-ctl", sp)
    assert sp.extra_args[opciones.CLAVE_CONTROL] == 100
    v0 = rangos[0]
    v0.agregar(0, "chatcmpl-ctl", [1, 2], 2, _sp(**sp.extra_args))
    assert int(v0.grupo_req[0]) == opciones.CONTROL
    cuenta = metricas.CuentaPlanificador()
    pedido = types.SimpleNamespace(request_id="chatcmpl-ctl", prompt_token_ids=[1, 2],
                                   output_token_ids=[], sampling_params=sp)
    assert cuenta.preparar(pedido)[1] == opciones.CONTROL
    # sin la clave (otra entrada): el de VLLM_Q4_VIVO_CONTROL, igual en los dos
    v0.agregar(1, "cmpl-sin", [1, 2], 2, _sp())
    sin = types.SimpleNamespace(request_id="cmpl-sin", prompt_token_ids=[1, 2],
                                output_token_ids=[],
                                sampling_params=types.SimpleNamespace(extra_args=None))
    assert cuenta.preparar(sin)[1] == int(v0.grupo_req[1]) == opciones.grupo(
        "cmpl-sin", opciones.por_ciento_control())
    r = c.post("/vivo/control", headers=h, json={"deshacer": True})
    assert r.status_code == 200 and r.json()["despues"] == {"por_ciento": pc0}
    r = c.post("/vivo/control", headers=h, json={"por_ciento": 40})
    assert r.status_code == 200, r.text
    # neutro y estado
    r = c.post("/vivo/neutro", headers=h, json={"motivo": "vuelta atras"})
    assert r.status_code == 200, r.text
    e = c.get("/vivo/estado", headers=h).json()
    assert e["control_por_ciento_api"] == 40  # neutro no lo toca
    assert e["rangos_iguales"] and e["tau_tramo"] == [[1.0] * P] * 3
    assert e["alfa_tramo"] == [0.0] * 3 and e["ranura_tramo"] == [0, 1, 0]
    assert e["version_ranura"][1] == 2 and e["posiciones"] == P
    assert set(e["externo"]) == {"entrenador/pensamiento", "vigia/respuesta"}
    assert e["suma"] == e["rangos"][1]["suma"]
    ev = [json.loads(x) for x in
          (corrida.carpeta(crear=False) / "eventos.jsonl").read_text().splitlines()]
    tipos = [x["tipo"] for x in ev]
    assert tipos.count("neutro") == 1 and tipos.count("externo") >= 2
    assert any((x["resultado"] or {}).get("rechazo") for x in ev
               if isinstance(x["resultado"], dict))
    assert any(isinstance(x["resultado"], dict) and x["resultado"].get("deshecho")
               for x in ev)
    fila(f"vivo rutas A2 ok  P={P}: 7 cuerpos malos 400 sin tocar los rangos; "
         "rechazos de los rangos 400 con motivo; temperatura, ranura, alfa, neutro "
         "y externo aplicados con metricas y eventos; sumas distintas 500 y deshecha; "
         "control en caliente: 4 cuerpos malos 400, solo en la API, el pedido nuevo "
         "lo lleva y worker y planificador lo usan, deshacer, neutro no lo toca")
