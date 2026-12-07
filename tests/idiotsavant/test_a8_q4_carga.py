# SPDX-License-Identifier: Apache-2.0
"""Mini-carga de datos/q4-w4r con VLLM_Q4_A8 en las dos placas (TP=2), sin servidor.

Que garantiza
-------------
El camino de la carga de vLLM de punta a punta con los pesos de verdad, antes de
gastar un arranque del modelo: VllmConfig de los argumentos del servidor
(servir_q4.sh) con 4 capas (0-2 GDN, 3 QSA) y sin PLE, ``initialize_model`` bajo el
dispositivo y el dtype por defecto de la carga, ``model.load_weights`` con los
tensores de capa_00..03 leidos de a uno y ``process_weights_after_loading`` (que
corre a8_q4.al_cargar, la unificacion de escalas y las GEMM juntas). Llaves como en
``pruebas_q4.py base --hc-sk --gemm-juntas --a8``.

Despues, en cada rango:

* cuantas lineales quedaron con MarlinA8Q4Kernel por familia y cuantos MoE con
  q4_a8 (cualquier "sin ... (no es int8)" corta aca);
* cada lineal int8 (juntas o no) contra la simulacion: q8 de la entrada rotada por el
  peso decuantizado del checkpoint. Las de columna se comparan columna por columna
  contra todas las del checkpoint de su familia (no depende de como reparte el TP);
  las de fila con la media K de su placa;
* el MoE de las 4 capas por su forward (SK-42bfr, router SK-43bf con 9 filas y el
  de vLLM con 40, Marlin MoE W4A8, SK-23bf, all-reduce) contra el MoE en float del
  checkpoint (softmax, top-8 renormalizado, compartido por su sigmoide, H256 por
  placa en la entrada de down).

Lo que no cubre: embeddings, lm_head, HC, atencion y GDN (no se corren), el PLE, el
MTP, la captura de grafos y el perfilado de memoria del servidor.
"""

import json
import os
import pathlib
import queue
import re
import socket
import sys
import traceback

import pytest
import torch
import candado_gpu  # noqa: E402

RAIZ = pathlib.Path(__file__).resolve().parents[2]
CK = candado_gpu.datos() / "q4-w4r"
TOK = candado_gpu.datos() / "q4-tok-oficial"
CAPAS = 4
HS = 2048
# Peor columna. Las que se juntan llevan la escala int16 de la chica reescalada por
# la global de la grande: hasta a8_q4.TOPE_UNIFICAR (2^-6) de cambio en una escala.
TOL_LINEAL = 2.0**-6 + 5e-3
TOL_MOE = 5e-2
# Un token por encima de TOL_MOE solo vale si el experto 8 y el 9 estan casi
# empatados (logits a menos de esto): el int8 de la entrada puede cambiar la eleccion.
EMPATE = 0.05

pytestmark = [
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.device_count() < 2,
        reason="necesita las dos placas",
    ),
    pytest.mark.skipif(not CK.exists(), reason="falta datos/q4-w4r"),
]

LLAVES = {
    "VLLM_Q4_A8": "1",
    "VLLM_Q4_ROUTER_SK": "1",
    "VLLM_Q4_GEMM_JUNTAS": "1",
    "VLLM_Q4_HC_SK": "1",
}


def _cuant():
    sys.path.insert(0, str(RAIZ / "tools" / "idiotsavant" / "qwen4_looped"))
    import cuant

    return cuant


def _pesos():
    """(nombre, tensor) de las capas 0..CAPAS-1, de a uno; sin el PLE (apagado)."""
    from safetensors import safe_open

    for i in range(CAPAS):
        with safe_open(str(CK / f"capa_{i:02d}.safetensors"), "pt") as f:
            for k in list(f.keys()):
                if ".ple." not in k:
                    yield k, f.get_tensor(k)


class _Ck:
    """Lineales del checkpoint (Q, S) por nombre, leidas a pedido."""

    def __init__(self):
        from safetensors import safe_open

        self.f = {
            i: safe_open(str(CK / f"capa_{i:02d}.safetensors"), "pt")
            for i in range(CAPAS)
        }
        self.cuant = _cuant()

    def peso(self, capa: int, nombre: str) -> torch.Tensor:
        """Peso decuantizado fp64 [N, K] de model.language_model.layers.capa.nombre."""
        p = f"model.language_model.layers.{capa}.{nombre}"
        f = self.f[capa]
        if nombre.endswith("gate") and p + ".weight" in set(f.keys()):
            return f.get_tensor(p + ".weight").double()
        t = {
            p + k: f.get_tensor(p + k)
            for k in (".weight_packed", ".weight_scale", ".weight_shape")
        }
        Q, S = self.cuant.leer_lineal(t, p)
        return self.cuant.decuant(Q, S).double()


def _x(filas: int, ancho: int, semilla: int) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(semilla)
    x = torch.randn((filas, ancho), generator=g) * 0.5
    x[:, torch.randint(0, ancho, (7,), generator=g)] *= 40.0
    return x.bfloat16()


def _q8_rot(x: torch.Tensor, sg, cuant) -> torch.Tensor:
    xr = cuant.rotar(x.double(), HS, torch.from_numpy(sg).double())
    return cuant.q8(xr, 1, nucleo=True)


def _errores(o: torch.Tensor, r: torch.Tensor) -> tuple[float, float, float]:
    """o, r [N, T] por columna. (peor columna sobre la columna media de la capa,
    peor columna sobre si misma, Frobenius relativo). La primera es la que se pide:
    una columna de pesos chicos (grupos con escala int16 de 0 o 1 sobre 4096) puede
    tener mucho error relativo a si misma y nada en lo que entrega."""
    d = (o - r).norm(dim=1)
    rms = r.norm() / r.shape[0] ** 0.5
    return (
        float(d.max() / rms),
        float((d / r.norm(dim=1).clamp_min(1e-30)).max()),
        float(d.norm() / r.norm()),
    )


def _columnas(out: torch.Tensor, ref: torch.Tensor) -> tuple:
    """Cada columna no nula de out contra la columna de ref mas cercana.
    Devuelve (columnas, columnas de ref repetidas, *_errores). Una columna nula antes
    de la ultima viva (no relleno) solo vale si ref tiene otras tantas columnas
    muertas (pesos con escala ~1e-7, que en int16 sobre 4096 quedan en 0): si no,
    cuenta como repetida y la prueba falla."""
    o = out.double().T  # [N, T]
    r = ref.double().T.to(o.device)  # [M, T]
    vivas = o.abs().amax(1) > 0
    ultima = int(vivas.nonzero().max()) if bool(vivas.any()) else -1
    huecos = int((~vivas[: ultima + 1]).sum())
    muertas = int((r.norm(dim=1) < 1e-3 * r.norm() / r.shape[0] ** 0.5).sum())
    o = o[vivas]
    d2 = (o * o).sum(1, keepdim=True) + (r * r).sum(1)[None] - 2 * o @ r.T
    j = d2.argmin(1)
    rep = int(o.shape[0] - j.unique().numel()) + max(0, huecos - muertas)
    return (int(o.shape[0]), rep, *_errores(o, r[j]))


def _revisar(model, rango: int) -> dict:
    from vllm.idiotsavant import a8_q4

    cuant = _cuant()
    ck = _Ck()
    rot = a8_q4._estado()
    mods = dict(model.named_modules())

    def mod(capa: int, cola: str):
        for n, m in mods.items():
            if re.search(rf"(^|\.)layers\.{capa}\.{re.escape(cola)}$", n):
                return m
        return None

    res: dict = {"familias": {}, "lineales": [], "moe": [], "juntas": {}}
    for n, m in mods.items():
        k = getattr(getattr(m, "scheme", None), "kernel", None)
        if type(k).__name__ == "MarlinA8Q4Kernel":
            hoja = n.rsplit(".", 1)[-1]
            res["familias"][hoja] = res["familias"].get(hoja, 0) + 1
    res["moe_a8"] = sum(bool(getattr(m, "q4_a8", False)) for m in mods.values())

    def lineal(m, x):
        return m.quant_method.apply(m, x.cuda())

    for capa in range(CAPAS):
        gdn = mod(capa, "linear_attn")
        if gdn is not None:
            res["juntas"][capa] = getattr(gdn, "_q4_juntas", None)
            ref_w = torch.cat(
                [
                    ck.peso(capa, f"linear_attn.{p}")
                    for p in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b")
                ]
            )
            x = _x(64, HS, 10 + capa)
            ref = _q8_rot(x, rot.signos["in_proj_qkvz"], cuant) @ ref_w.T
            for hoja in ("in_proj_qkvz", "in_proj_ba"):
                m = getattr(gdn, hoja)
                if not hasattr(m, "_q4a8_signos"):
                    res["lineales"].append((capa, hoja, "sin A8", 0, 0, 9.0, 9.0, 9.0))
                    continue
                res["lineales"].append((capa, hoja, "", *_columnas(lineal(m, x), ref)))
            m = gdn.out_proj
            W = ck.peso(capa, "linear_attn.out_proj")
            x = _x(64, 2 * HS, 20 + capa)
            tramo = slice(rango * HS, (rango + 1) * HS)
            ref = _q8_rot(x[:, tramo], rot.signos["out_proj"], cuant) @ W[:, tramo].T
            out = lineal(m, x[:, tramo].contiguous()).double().cpu()
            e = _errores(out.T, ref.T)
            res["lineales"].append((capa, "out_proj", "", out.shape[1], 0, *e))
        qsa = mod(capa, "self_attn")
        if qsa is not None:
            res["juntas"][capa] = getattr(qsa, "_q4_juntas", None)
            sg = rot.signos["qkv_proj"]
            x = _x(64, HS, 30 + capa)
            ref_w = torch.cat(
                [ck.peso(capa, f"self_attn.{p}_proj") for p in ("q", "k", "v")]
            )
            ref_i = ck.peso(capa, "self_attn.indexer.index_qk_proj")
            ref = _q8_rot(x, sg, cuant) @ ref_w.T
            ref_ind = _q8_rot(x, rot.signos["indexer"], cuant) @ ref_i.T
            for hoja, m in (
                ("qkv_proj", qsa.qkv_proj),
                ("index_qk_proj", qsa.indexer.index_qk_proj),
            ):
                if not hasattr(m, "_q4a8_signos"):
                    res["lineales"].append((capa, hoja, "sin A8", 0, 0, 9.0, 9.0, 9.0))
                    continue
                if hoja == "index_qk_proj" and res["juntas"][capa]:
                    continue  # sus columnas ya estan en qkv_proj
                todas = torch.cat([ref, ref_ind], 1)
                res["lineales"].append(
                    (capa, hoja, "", *_columnas(lineal(m, x), todas))
                )
            W = ck.peso(capa, "self_attn.o_proj")
            x = _x(64, 2 * HS, 40 + capa)
            tramo = slice(rango * HS, (rango + 1) * HS)
            ref = _q8_rot(x[:, tramo], rot.signos["o_proj"], cuant) @ W[:, tramo].T
            out = lineal(qsa.o_proj, x[:, tramo].contiguous()).double().cpu()
            e = _errores(out.T, ref.T)
            res["lineales"].append((capa, "o_proj", "", out.shape[1], 0, *e))
        blk = mod(capa, "mlp")
        for filas in (1, 9, 40):
            x = _x(filas, HS, 50 + capa * 7 + filas)
            y = blk(x.cuda()).double().cpu()
            ref, hueco = _moe_ref(ck, capa, x, rot.signos["moe"], cuant)
            e = (y - ref).norm(dim=1) / ref.norm(dim=1)
            malos = e > TOL_MOE
            res["moe"].append(
                (
                    capa,
                    filas,
                    float(e.max()),
                    int(malos.sum()),
                    [round(float(h), 4) for h in hueco[malos]],
                )
            )
    return res


def _moe_ref(ck: _Ck, capa: int, x, sg, cuant) -> torch.Tensor:
    """El MoE del checkpoint en fp64: entrada rotada (sin q8), router gate.R,
    top-8 renormalizado, compartido por sigmoide, H256 por placa antes de down."""
    xr = cuant.rotar(x.double(), HS, torch.from_numpy(sg).double())
    lg = xr @ ck.peso(capa, "mlp.gate").T
    w8, i8 = lg.softmax(-1).topk(8, dim=-1)
    l9 = lg.topk(9, dim=-1).values
    hueco = l9[:, 7] - l9[:, 8]
    w8 = w8 / w8.sum(-1, keepdim=True)
    ws = torch.sigmoid(xr @ ck.peso(capa, "mlp.shared_expert_gate").T)[:, 0]
    y = torch.zeros_like(xr)
    cache: dict = {}

    def experto(nombre):
        if nombre not in cache:
            cache[nombre] = tuple(
                ck.peso(capa, f"mlp.{nombre}.{p}_proj") for p in ("gate", "up", "down")
            )
        return cache[nombre]

    for t in range(xr.shape[0]):
        pares = [(f"experts.{int(e)}", float(w)) for e, w in zip(i8[t], w8[t])]
        pares.append(("shared_expert", float(ws[t])))
        for nombre, w in pares:
            G, U, D = experto(nombre)
            h = torch.nn.functional.silu(xr[t] @ G.T) * (xr[t] @ U.T)
            y[t] += w * (cuant.rotar(h[None], 256, None)[0] @ D.T)
    return y, hueco


def _rango(r: int, puerto: int, cola) -> None:
    try:
        os.environ.update(LLAVES)
        torch.cuda.set_device(r)
        from vllm.config import set_current_vllm_config
        from vllm.distributed import (
            ensure_model_parallel_initialized,
            init_distributed_environment,
        )
        from vllm.engine.arg_utils import EngineArgs
        from vllm.model_executor.model_loader.utils import (
            initialize_model,
            process_weights_after_loading,
        )
        from vllm.utils.torch_utils import set_default_torch_dtype

        tipos = json.loads((CK / "config.json").read_text())["text_config"]
        vc = EngineArgs(
            model=str(CK),
            tokenizer=str(TOK) if TOK.exists() else None,
            trust_remote_code=True,
            tensor_parallel_size=2,
            max_model_len=4096,
            enforce_eager=True,
            hf_overrides={
                "text_config": {
                    "num_hidden_layers": CAPAS,
                    "layer_types": tipos["layer_types"][:CAPAS],
                    "ple_layer_ids": [],
                    "ple_en_ram": True,
                }
            },
        ).create_engine_config()
        dev = torch.device("cuda", r)
        with set_current_vllm_config(vc):
            init_distributed_environment(2, r, f"tcp://127.0.0.1:{puerto}", r, "nccl")
            ensure_model_parallel_initialized(2, 1)
            with set_default_torch_dtype(vc.model_config.dtype), dev:
                model = initialize_model(vllm_config=vc, model_config=vc.model_config)
            model.load_weights(_pesos())
            process_weights_after_loading(model, vc.model_config, dev)
            with torch.inference_mode():
                cola.put((r, _revisar(model, r), None))
    except BaseException:
        cola.put((r, None, traceback.format_exc()))


def test_mini_carga_a8():
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    cola = ctx.Queue()
    with socket.socket() as so:
        so.bind(("127.0.0.1", 0))
        puerto = so.getsockname()[1]
    procs = [ctx.Process(target=_rango, args=(r, puerto, cola)) for r in (0, 1)]
    for p in procs:
        p.start()
    res: dict = {}
    try:
        for _ in procs:
            r, d, err = cola.get(timeout=900)
            res[r] = (d, err)
            if err:
                break
    except queue.Empty:
        pass
    finally:
        for p in procs:
            p.join(timeout=60)
            if p.is_alive():
                p.kill()
                p.join()
    for r, (d, err) in sorted(res.items()):
        assert err is None, f"rango {r}:\n{err}"
    assert sorted(res) == [0, 1], f"no volvieron los dos rangos: {sorted(res)}"

    tipos = json.loads((CK / "config.json").read_text())["text_config"]["layer_types"]
    gdn = sum(t == "linear_attention" for t in tipos[:CAPAS])
    qsa = CAPAS - gdn
    esperado = {
        "in_proj_qkvz": gdn,
        "in_proj_ba": gdn,
        "out_proj": gdn,
        "qkv_proj": qsa,
        "index_qk_proj": qsa,
        "o_proj": qsa,
    }
    for r, (d, _) in sorted(res.items()):
        print(f"rango {r}: familias {d['familias']}, MoE A8 {d['moe_a8']}")
        print(f"rango {r}: juntas {d['juntas']}")
        for fila in d["lineales"]:
            print(f"rango {r}: lineal (capa hoja - cols rep col/media col frob) {fila}")
        for fila in d["moe"]:
            print(f"rango {r}: MoE capa, filas, peor, sobre tope, huecos {fila}")
        assert d["familias"] == esperado, (r, d["familias"])
        assert d["moe_a8"] == CAPAS, r
        for capa, hoja, motivo, n, rep, e, _, frob in d["lineales"]:
            assert motivo == "" and n > 0, (r, capa, hoja, motivo)
            assert e < TOL_LINEAL and frob < 1e-2 and rep == 0, (r, capa, hoja, e, frob)
        for capa, filas, peor, sobre, huecos in d["moe"]:
            assert all(h < EMPATE for h in huecos), (r, capa, filas, peor, huecos)
            assert sobre <= max(1, filas // 10), (r, capa, filas, peor, sobre)
