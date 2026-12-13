"""Analisis de las trazas y registros del perfil del Qwen4 (solo lee archivos).

Lo usa ``perfil_q4.py`` despues de cada corrida y tambien sirve para volver a
analizar trazas viejas (``perfil_q4.py analizar``). Sin GPU y sin vLLM.

Pasos del motor: cada paso es la anotacion ``execute_context_C(Nc)_generation_G(Ng)``
que vLLM deja en la traza (en la GPU, una por stream: se toma la union). Los kernels
desde el inicio de un paso hasta el inicio del siguiente son de ese paso: los que caen
dentro de la anotacion son el forward del modelo (``execute_model``) y los que caen
despues son lo de afuera (lm_head, muestreo y, con especulacion, el borrador), que
vLLM corre en ``sample_tokens``. Fase del paso: ``prefill`` si hay tokens de contexto,
``decode`` si hay un token por pedido, ``verificacion`` si hay mas (1 + borrador).
Capas: dentro del forward, un corte despues del fin del MoE de cada capa: ``moe_sum``
o, con ``--suma-slots`` y hasta 16 filas (decode, verificacion, prefill corto),
``sk24bfs_ar_slots`` (SK-24bfs suma los slots y las placas en un lanzamiento y no hay
``moe_sum``).
"""

from __future__ import annotations

import gzip
import json
import math
import pathlib
import re
import statistics
from collections import defaultdict

CAPAS = 40
GEMM_BF16 = ("GEMM bf16 de cuBLAS (HC de varias filas, PLE key/value, lm_head bf16, "
             "router sin SK-43bf)")

# (categoria, patron sobre el nombre del kernel). Gana la primera que coincide; el
# orden importa (lm_head W4A8 antes que los Marlin W4; los SK del fork antes que los
# patrones genericos). Las categorias de los kernels propios del fork nombran el SK.
CATEGORIAS: list[tuple[str, str]] = [
    ("Lineales W4A8 (Marlin, activacion int8)",
     r"^void marlin::Marlin<1125899906909952|_per_token_quant_int8"),
    ("Lineales W4 (Marlin)", r"^void marlin::Marlin<|^sk60"),
    # fused_moe_kernel: el MoE de la cabeza MTP, que va por el Triton de vLLM.
    ("Expertos MoE (Marlin MoE; MTP: Triton fused_moe)",
     r"marlin_moe_wna16|^fused_moe_kernel$"),
    ("All-reduce TP (NCCL, SK-24bf)",
     r"(?i)nccl|cross_device_reduce|all_gather|allgather|^sk24"),
    # La GEMV bf16 de cuBLAS (gemvx) no va aca: sin SK-43 es la del router, pero
    # tambien es value_proj de la PLE; va con las GEMM bf16 de cuBLAS.
    ("Router y orden de expertos (topk, SK-43bf)",
     r"topkGating|moe_align|count_and_sort|moe_sum|^sk43"),
    ("HC (Triton del fork, SK-40bbf/41bfm/52bf/53/54/55)",
     r"^_hc_|^sk40|^sk41|^sk5[2-5]|^sk8[01]"),
    ("lm_head W8A8 (SK-56)", r"^sk56"),
    ("A8: Hadamard y cuantizacion int8 (SK-23bf/42bf/42bfr)",
     r"^sk2[356]|^sk42|had_q8|_quant_int8|abs_amax_clamp|^sk_fwht"),
    # Compuerta del experto compartido sin SK-43: dot_kernel y su reduce_1Block (la
    # firma de reduce_1Block lleva cublasLt, por eso va antes de las GEMM bf16).
    ("Compuerta del experto compartido",
     r"dot_kernel|reduce_1Block|sigmoid_kernel_cuda|^triton_poi_fused_mul_sigmoid_view"),
    # Lo que queda en cuBLAS/cutlass en bf16: la HC con mas de 1 fila (o sin la HC
    # int8), key_proj y value_proj de la PLE, el lm_head con --lm-head-bf16 y el
    # router sin SK-43. Antes se llamaba "GEMM bf16 (cuBLAS/cutlass: proyecciones
    # HC, PLE)" y la gemvx iba en el router.
    (GEMM_BF16,
     r"cutlass_80_wmma|cutlass_80_tensorop_(bf16|s16816gemm_bf16)"
     r"|cutlass_75_tensorop_bf16|splitKreduce|ampere_bf16_s\d+gemm|ampere_s\d+gemm_bf16"
     r"|sm80_xmma_gemm|cublasLt|gemv2T|gemv2N|gemvNSP|gemmSN|gemvx|gemmk1"),
    # Compuerta de salida de la atencion QSA (sigmoide fusionada con el Marlin):
    # una por capa QSA, va con la QSA y no con la compuerta del compartido.
    ("QSA e indexador (SK-46/47)",
     r"qsa|persistent_topk|qk_rmsnorm_rope|reshape_and_cache|^sk4[4-7]"
     r"|marlin_gemm_mul_sigmoid|q4_a8_q8_sigmoid|^memset32$"),
    ("SiLU·mul", r"act_and_mul|silu_kernel"),
    ("GDN (Triton de FLA)",
     r"gated_delta|causal_conv1d|layer_norm_fwd|gdn|chunk_|solve_tril|recompute_w_u"
     r"|fused_post_conv|l2norm|kkt|merge_16x16|^sk50|^_k_spec$|^_k_meta_spec$"
     r"|^_k_escribir_par$"),
    ("Atencion densa (flash-attn y RoPE: borrador DFlash)",
     r"flash_fwd|rotary_embedding"),
    ("PLE y embeddings (n-gramas SK-51, tabla de vocabulario)",
     r"conv_depthwise|^sk51|^sk59|^sk90|vocab_parallel_embedding"),
    ("Normas (RMSNorm)", r"rmsnorm|rms_norm|mean_mul_pow_rsqrt"),
    ("Armado del paso y muestreo (vLLM)",
     r"^_[a-z_]+_kernel$|ArgMax|flashinfer|sampl|Memcpy (DtoH|HtoD)|memcpy32_post"
     r"|scan_innermost"),
    ("Copias, rellenos y fusiones de torch",
     r"^void at::native::|^triton_(poi|per|red)_fused|Memcpy DtoD|Memset"
     r"|elementwise_kernel_with_index"),
]
RESTO = "Resto (sin categoria)"
FUERA = "fuera: "
BORRADOR = "borrador: "
# Fin de lo del objetivo despues del forward: el ultimo kernel de postprocess_sampled
# (model runner v2). Lo que sigue en un modo con especulacion es el borrador
# (speculator.propose: forward, lm_head y muestreo del borrador).
FIN_DEL_OBJETIVO = "_scatter_num_accepted_kernel"
_COMPILADAS = [(c, re.compile(p)) for c, p in CATEGORIAS]
# Ultimo kernel del MoE de una capa (ver el docstring del modulo).
FIN_DE_CAPA = re.compile(r"moe_sum|^sk24bfs|^sk24ll_ar_slots")


def fin_de_capa(nombre: str) -> bool:
    return FIN_DE_CAPA.search(nombre) is not None


def categoria(nombre: str) -> str:
    for c, p in _COMPILADAS:
        if p.search(nombre):
            return c
    return RESTO


def leer_traza(ruta: pathlib.Path) -> dict:
    with gzip.open(ruta, "rt") as f:
        return json.load(f)


def es_gpu(ev: dict) -> bool:
    return ev.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset") and "dur" in ev


ANOTACION = re.compile(r"execute_context_(\d+)\((?:sq)?(\d+)[^_]*_generation_(\d+)"
                       r"\((?:sq)?(\d+)")


def leer_anotacion(nombre: str) -> tuple[int, int, int, int] | None:
    """(pedidos de contexto, tokens de contexto, pedidos de decode, tokens)."""
    m = ANOTACION.match(nombre)
    return tuple(int(x) for x in m.groups()) if m else None  # type: ignore[return-value]


def fase_de(ctx: tuple[int, int, int, int]) -> str:
    _, nc, ng_ped, ng_tok = ctx
    if nc > 0:
        return "prefill" if ng_tok == 0 else "mixto"
    if ng_tok == 0:
        return "vacio"
    return "decode" if ng_tok <= ng_ped else "verificacion"


def ocupado(intervalos: list[tuple[float, float]]) -> float:
    """Tiempo cubierto por la union de intervalos (kernels en varios streams)."""
    total, fin = 0.0, -math.inf
    for a, b in sorted(intervalos):
        if b <= fin:
            continue
        total += b - max(a, fin)
        fin = b
    return total


def tipos_capas(config: dict | None) -> list[str]:
    """GDN o QSA por capa, del config del modelo (layer_types)."""
    if not config:
        return ["?"] * CAPAS
    t = config.get("text_config", config).get("layer_types") or []
    return ["QSA" if x == "full_attention" else "GDN" for x in t] or ["?"] * CAPAS


def tipo_por_kernels(seg: list[dict]) -> str:
    nombres = " ".join(e["name"] for e in seg)
    if re.search(r"_qsa_sparse|sk4[4-7]_qsa|sk5[78]_qsa|qsa_decode", nombres):
        return "QSA"
    if re.search(r"gated_delta|sk50|sk7[01]_gdn|(?:^| )_k_spec(?: |$)", nombres):
        return "GDN"
    return "?"


def partir_borrador(afuera: list[dict]) -> tuple[list[dict], list[dict]]:
    """Lo de afuera del forward en (objetivo, borrador): el borrador empieza despues
    del primer ``FIN_DEL_OBJETIVO``; sin el, todo es del objetivo."""
    for k, e in enumerate(afuera):
        if e["name"] == FIN_DEL_OBJETIVO:
            return afuera[:k + 1], afuera[k + 1:]
    return afuera, []


def pasos_de_traza(traza: dict, especulativo: bool = False
                   ) -> tuple[list[dict], dict]:
    """Corta la traza en pasos del motor; devuelve los pasos y un resumen de control.
    Con ``especulativo`` lo de afuera se parte en objetivo y borrador."""
    ev = traza.get("traceEvents", [])
    gpu = sorted((e for e in ev if es_gpu(e)), key=lambda e: e["ts"])
    lanza = {e["args"]["correlation"]: e["name"] for e in ev
             if e.get("cat") in ("cuda_runtime", "cuda_driver")
             and "correlation" in e.get("args", {})}
    cpu = {e["args"].get("External id"): float(e["dur"]) for e in ev
           if e.get("cat") == "user_annotation"
           and e.get("name", "").startswith("execute_")}
    rangos: dict = {}
    for e in ev:
        if e.get("cat") != "gpu_user_annotation":
            continue
        ctx = leer_anotacion(e.get("name", ""))
        if ctx is None:
            continue
        clave = e.get("args", {}).get("External id", e["ts"])
        r = rangos.setdefault(clave, [math.inf, -math.inf, ctx, clave])
        r[0] = min(r[0], float(e["ts"]))
        r[1] = max(r[1], float(e["ts"]) + float(e["dur"]))
    orden = sorted(rangos.values(), key=lambda r: r[0])
    pasos = []
    j = 0
    antes = 0
    while j < len(gpu) and orden and gpu[j]["ts"] < orden[0][0]:
        antes += 1
        j += 1
    for i, (ini, fin, ctx, clave) in enumerate(orden):
        sig = orden[i + 1][0] if i + 1 < len(orden) else math.inf
        adentro, afuera = [], []
        while j < len(gpu) and gpu[j]["ts"] < sig:
            (adentro if gpu[j]["ts"] < fin else afuera).append(gpu[j])
            j += 1
        todos = adentro + afuera
        # Con 40 fines de capa o mas, el forward del modelo llega hasta el 40.o (en
        # el prefill sin grafo la ultima capa cae despues de la anotacion); lo que
        # sigue es HC final, lm_head, muestreo y borrador (sus moe_sum son capas del
        # MTP).
        cortes = [k for k, e in enumerate(todos) if fin_de_capa(e["name"])]
        corte = "anotacion"
        if len(cortes) >= CAPAS:
            k = cortes[CAPAS - 1] + 1
            adentro, afuera = todos[:k], todos[k:]
            corte = "moe_sum"
        fin_gpu = max((float(e["ts"]) + float(e["dur"]) for e in todos), default=ini)
        corr = [e.get("args", {}).get("correlation") for e in todos]
        capas_borrador = sum(1 for e in afuera if fin_de_capa(e["name"]))
        borrador: list[dict] = []
        if especulativo:
            afuera, borrador = partir_borrador(afuera)
        corr_b = {e.get("args", {}).get("correlation") for e in borrador} - {None}
        pasos.append({
            "fase": fase_de(ctx), "ctx": ctx, "ini": ini, "fin": fin,
            "periodo": (sig - ini) if sig < math.inf else None,
            "ultimo_kernel": fin_gpu,
            "adentro": adentro, "afuera": afuera, "borrador": borrador,
            "corte": corte, "capas_borrador": capas_borrador,
            "lanzamientos_borrador": len(corr_b),
            "grafos_borrador": sum(1 for c in corr_b
                                   if lanza.get(c) == "cudaGraphLaunch"),
            "ocupado": ocupado([(float(e["ts"]), float(e["ts"]) + float(e["dur"]))
                                for e in todos]),
            "lanzamientos": len({c for c in corr if c is not None}),
            "grafos": len({c for c in corr if lanza.get(c) == "cudaGraphLaunch"}),
            "cpu_execute": cpu.get(clave),
        })
    control = {"kernels": len(gpu), "antes_del_primer_paso": antes,
               "pasos": len(pasos)}
    return pasos, control


def capas_del_forward(adentro: list[dict]) -> list[list[dict]]:
    """Corta el forward en capas despues de cada fin de capa (``moe_sum`` o
    SK-24bfs); lo que sigue al ultimo corte (norma final) se suma a la ultima capa."""
    capas, actual = [], []
    for e in adentro:
        actual.append(e)
        if fin_de_capa(e["name"]):
            capas.append(actual)
            actual = []
    if actual and capas:
        capas[-1].extend(actual)
    elif actual:
        capas.append(actual)
    return capas


def _mediana(xs: list[float]) -> float | None:
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


LADOS = (("tronco", "adentro", ""), ("fuera", "afuera", FUERA),
         ("borrador", "borrador", BORRADOR))


def _todos(p: dict) -> list[dict]:
    return p["adentro"] + p["afuera"] + p.get("borrador", [])


def kernels_por_paso(pasos: list[dict]) -> list[dict]:
    """Por kernel (lado, nombre y grid): llamadas y us por paso, us por llamada.
    Lado: tronco (forward hasta la capa 40), fuera (lm_head y muestreo del objetivo)
    o borrador."""
    n = max(1, len(pasos))
    k: dict[tuple, list[float]] = defaultdict(lambda: [0.0, 0])
    for p in pasos:
        for lado, campo, _ in LADOS:
            for e in p.get(campo, []):
                g = (e.get("args") or {}).get("grid")
                clave = (lado, e["name"], "x".join(map(str, g)) if g else "-")
                k[clave][0] += float(e["dur"])
                k[clave][1] += 1
    return [{"lado": lado, "categoria": categoria(nombre), "kernel": nombre,
             "grid": grid, "llamadas_por_paso": ll / n, "us_por_paso": us / n,
             "us_por_llamada": us / ll}
            for (lado, nombre, grid), (us, ll) in sorted(k.items(),
                                                         key=lambda kv: -kv[1][0])]


def resumir_fase(pasos: list[dict], tipos: list[str]) -> dict:
    """Promedios por paso de una fase: categorias, capas, kernels y lado del host."""
    n = len(pasos)
    cats: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    capas = [defaultdict(float) for _ in range(CAPAS)]
    kern = {"GDN": defaultdict(lambda: [0.0, 0]), "QSA": defaultdict(lambda: [0.0, 0])}
    cortes = defaultdict(int)
    tipos_mal = 0
    pasos_con_capas = 0
    for p in pasos:
        for _, campo, prefijo in LADOS:
            for e in p.get(campo, []):
                c = cats[prefijo + categoria(e["name"])]
                c[0] += float(e["dur"])
                c[1] += 1
        segs = capas_del_forward(p["adentro"])
        cortes[len(segs)] += 1
        if len(segs) != CAPAS:
            continue
        pasos_con_capas += 1
        for i, seg in enumerate(segs):
            t = tipos[i] if i < len(tipos) else "?"
            kt = tipo_por_kernels(seg)
            if kt != "?" and t != "?" and kt != t:
                tipos_mal += 1
            for e in seg:
                capas[i][categoria(e["name"])] += float(e["dur"])
                if t in kern:
                    k = kern[t][e["name"]]
                    k[0] += float(e["dur"])
                    k[1] += 1
    tokens = [p["ctx"][1] + p["ctx"][3] for p in pasos]
    us = [sum(float(e["dur"]) for e in _todos(p)) for p in pasos]
    adentro = [sum(float(e["dur"]) for e in p["adentro"]) for p in pasos]
    borr = [sum(float(e["dur"]) for e in p.get("borrador", [])) for p in pasos]
    huecos = [p["periodo"] - p["ocupado"] for p in pasos if p["periodo"] is not None]
    ntipo = {t: tipos.count(t) * max(1, pasos_con_capas) for t in kern}
    total = sum(v[0] for v in cats.values()) or 1.0
    return {
        "pasos": n,
        "tokens_por_paso": _mediana(tokens),
        "us_kernels_por_paso": sum(us) / max(1, n),
        "us_forward_por_paso": sum(adentro) / max(1, n),
        "us_borrador_por_paso": sum(borr) / max(1, n),
        "kernels_borrador_por_paso": sum(len(p.get("borrador", []))
                                         for p in pasos) / max(1, n),
        "lanzamientos_borrador_por_paso": sum(p.get("lanzamientos_borrador", 0)
                                              for p in pasos) / max(1, n),
        "grafos_borrador_por_paso": sum(p.get("grafos_borrador", 0)
                                        for p in pasos) / max(1, n),
        "us_ocupado_por_paso": sum(p["ocupado"] for p in pasos) / max(1, n),
        "periodo_mediana_us": _mediana([p["periodo"] for p in pasos]),
        "hueco_mediana_us": _mediana(huecos),
        "hueco_medio_us": sum(huecos) / len(huecos) if huecos else None,
        "cpu_execute_mediana_us": _mediana([p["cpu_execute"] for p in pasos]),
        "kernels_por_paso": sum(len(_todos(p)) for p in pasos) / max(1, n),
        "kernels_forward_por_paso": sum(len(p["adentro"]) for p in pasos) / max(1, n),
        "lanzamientos_por_paso": sum(p["lanzamientos"] for p in pasos) / max(1, n),
        "grafos_por_paso": sum(p["grafos"] for p in pasos) / max(1, n),
        "capas_por_paso": dict(sorted(cortes.items())),
        "capas_borrador_por_paso": sum(p["capas_borrador"] for p in pasos) / max(1, n),
        "pasos_cortados_por_anotacion": sum(1 for p in pasos
                                            if p["corte"] == "anotacion"),
        "pasos_con_40_capas": pasos_con_capas,
        "capas_con_tipo_distinto": tipos_mal,
        "categorias": {
            k: {"us_por_paso": v[0] / max(1, n), "llamadas_por_paso": v[1] / max(1, n),
                "pct": 100 * v[0] / total}
            for k, v in sorted(cats.items(), key=lambda kv: -kv[1][0])},
        "capas": [{"tipo": tipos[i] if i < len(tipos) else "?",
                   "us": sum(c.values()) / max(1, pasos_con_capas),
                   "cat": {k: v / max(1, pasos_con_capas) for k, v in c.items()}}
                  for i, c in enumerate(capas)],
        "kernels_capa": {
            t: [[k, v[0] / ntipo[t], v[1] / ntipo[t]]
                for k, v in sorted(d.items(), key=lambda kv: -kv[1][0])[:80]]
            for t, d in kern.items()},
        "resto": sorted({e["name"][:100] for p in pasos for e in _todos(p)
                         if categoria(e["name"]) == RESTO})[:20],
        "kernels": kernels_por_paso(pasos),
    }


def desglose_trozo(p: dict) -> dict:
    """Un trozo de prefill: tokens, us de kernels, periodo y us por categoria (con el
    prefijo ``fuera:`` para lo de despues de la capa 40). La suma de las categorias
    es ``us_kernels``. Los trozos de un prefill largo no cuestan lo mismo: la QSA
    crece con el contexto ya escrito."""
    cats: dict[str, float] = defaultdict(float)
    for _, campo, prefijo in LADOS:
        for e in p.get(campo, []):
            cats[prefijo + categoria(e["name"])] += float(e["dur"])
    return {"tokens": p["ctx"][1],
            "us_kernels": sum(float(e["dur"]) for e in _todos(p)),
            "periodo_us": p["periodo"], "kernels": len(_todos(p)),
            "categorias": dict(sorted(cats.items(), key=lambda kv: -kv[1]))}


COLUMNAS_TROZOS = 7


def tabla_trozos(titulo: str, trozos: list[dict]) -> str:
    """Tabla markdown por trozo de prefill: las ``COLUMNAS_TROZOS`` categorias de mas
    tiempo sumando todos los trozos y el resto en "otras" (ms por trozo)."""
    if not trozos or not any("categorias" in t for t in trozos):
        return ""
    tot: dict[str, float] = defaultdict(float)
    for t in trozos:
        for k, v in t.get("categorias", {}).items():
            tot[k] += v
    cols = [k for k, _ in sorted(tot.items(), key=lambda kv: -kv[1])][:COLUMNAS_TROZOS]
    lineas = [f"### {titulo}", "",
              "ms de kernels por trozo, en orden; las columnas son las categorias de "
              "mas tiempo en el prefill entero (nombre corto).", "",
              "| Trozo | Tokens | Periodo | Suma de kernels | "
              + " | ".join(k.split(" (")[0] for k in cols)
              + " | otras |",
              "| ---: | ---: | ---: | ---: | " + " | ".join("---:" for _ in cols)
              + " | ---: |"]
    for i, t in enumerate(trozos):
        c = t.get("categorias", {})
        otras = t["us_kernels"] - sum(c.get(k, 0.0) for k in cols)
        lineas.append(
            f"| {i + 1} | {t['tokens']} | {_ms(t.get('periodo_us'))} | "
            f"{_ms(t['us_kernels'])} | "
            + " | ".join(_ms(c.get(k, 0.0)) for k in cols) + f" | {_ms(otras)} |")
    return "\n".join(lineas) + "\n"


def memoria_torch(traza: dict) -> dict:
    """Asignado y reservado por el asignador de torch durante la traza (GPU)."""
    mem = [e["args"] for e in traza.get("traceEvents", [])
           if e.get("name") == "[memory]" and e.get("args", {}).get("Device Type") == 1]
    if not mem:
        return {}
    return {"eventos": len(mem),
            "asignado_max": max(m.get("Total Allocated", 0) for m in mem),
            "asignado_min": min(m.get("Total Allocated", 0) for m in mem),
            "reservado_max": max(m.get("Total Reserved", 0) for m in mem)}


def analizar_traza(ruta: pathlib.Path, config: dict | None,
                   especulativo: bool = False) -> dict:
    traza = leer_traza(ruta)
    pasos, control = pasos_de_traza(traza, especulativo)
    tipos = tipos_capas(config)
    fases: dict[str, list[dict]] = defaultdict(list)
    for p in pasos:
        fases[p["fase"]].append(p)
    salida = {"archivo": ruta.name, "control": control, "fases": {}}
    for f, ps in fases.items():
        if f == "prefill":
            # Los trozos llenos (el mas comun de los grandes) van aparte del ultimo.
            mayor = max(p["ctx"][1] for p in ps)
            llenos = [p for p in ps if p["ctx"][1] == mayor]
            salida["fases"]["prefill"] = resumir_fase(llenos, tipos)
            salida["fases"]["prefill"]["trozos"] = [desglose_trozo(p) for p in ps]
        elif f in ("decode", "verificacion", "mixto"):
            # El primer paso de decode despues del prefill sale lento (lo arma el
            # host): fuera del promedio si hay mas de uno.
            usar = ps[1:] if len(ps) > 2 else ps
            salida["fases"][f] = resumir_fase(usar, tipos)
    salida["memoria_torch"] = memoria_torch(traza)
    return salida


# ---------------------------------------------------------------- memoria (registro)

_GIB = 1024 ** 3
_PATRONES_MEMORIA = {
    "pesos_gib": r"Model loading took ([\d.]+) GiB",
    "kv_gib": r"Available KV cache memory: ([\d.]+) GiB",
    "kv_tokens": r"GPU KV cache size: ([\d,]+) tokens",
    "bloque_atencion": r"Setting attention block size to (\d+) tokens",
    "relleno_mamba_pct": r"Padding mamba page size by ([\d.]+)%",
    "grafos_estimado_gib": r"Graph capturing finished in \d+ secs, took ([\d.]+) GiB",
    "grafos_real_gib": r"CUDA graph pool memory: ([\d.]+) GiB \(actual\)",
    "consumo_pesos_y_no_torch_gib":
        r"Actual usage is ([\d.]+) GiB for consumed memory \(weights \+ non-torch\)",
    "pico_activaciones_gib": r"([\d.]+) GiB for peak activation",
    "memoria_placa_gib": r"Free memory on device \([\d.]+/([\d.]+) GiB\)",
}


def memoria_del_registro(texto: str) -> dict:
    """Lo que el registro del servidor dice de la VRAM (por placa, rango 0)."""
    out: dict = {}
    for clave, patron in _PATRONES_MEMORIA.items():
        m = re.findall(patron, texto)
        if m:
            v = m[0].replace(",", "")
            out[clave] = int(v) if v.isdigit() else float(v)
    if "consumo_pesos_y_no_torch_gib" in out and "pesos_gib" in out:
        out["no_torch_gib"] = round(out["consumo_pesos_y_no_torch_gib"]
                                    - out["pesos_gib"], 2)
    out["ple_en_ram"] = "'ple_en_ram': True" in texto
    out["kv_int8_b_por_token"] = sorted({int(x) for x in re.findall(
        r"KV int8 (\d+) B por token", texto)})
    # Pagina por capa y bloque, de los workers (solo la escribe la KV int8 del fork:
    # "(BS <bloque>, BLK <bytes>, ...)"); vLLM no la escribe y /metrics no la tiene.
    paginas = sorted({int(x) for x in re.findall(r"\(BS \d+, BLK (\d+)", texto)})
    if len(paginas) == 1:
        out["pagina_bytes"] = paginas[0]
    return out


def info_cache(metricas: str) -> dict:
    """Etiquetas de vllm:cache_config_info de /metrics (bloques, paginas, tipos)."""
    m = re.search(r"^vllm:cache_config_info\{(.*)\}", metricas, re.M)
    if not m:
        return {}
    etiquetas = dict(re.findall(r'(\w+)="([^"]*)"', m.group(1)))
    claves = ("block_size", "num_gpu_blocks", "mamba_page_size_padded",
              "mamba_block_size", "cache_dtype", "mamba_cache_dtype",
              "mamba_ssm_cache_dtype", "kv_cache_size_tokens", "gpu_memory_utilization")
    return {k: etiquetas[k] for k in claves if k in etiquetas}


def bytes_por_token(mem: dict, cache: dict) -> dict:
    """Pagina por capa y bloque (vLLM iguala la de atencion y la del estado GDN) y lo
    que eso da por token y capa de atencion y por secuencia y capa GDN.

    La pagina sale del registro de los workers (``pagina_bytes``, exacta; solo con
    la KV int8) o de /metrics si la trae; si no, se aproxima como KV reservada /
    ``num_gpu_blocks`` (``pagina_fuente`` = aprox: la KV va en GiB con dos decimales y
    supone una pagina por bloque, que es lo que dan las corridas con la pagina
    exacta, a 0,2 %). El bloque de atencion es siempre el del registro de los workers:
    el ``block_size`` de /metrics es el del proceso de la API (4 u 8), no el que se
    usa. None si falta un dato."""
    out: dict = {}
    pagina, fuente = mem.get("pagina_bytes"), "registro de los workers"
    if not pagina:
        pagina, fuente = cache.get("mamba_page_size_padded"), "/metrics"
    bloque = mem.get("bloque_atencion")
    try:
        pagina = int(pagina) if pagina not in (None, "None") else None
        bloque = int(bloque) if bloque not in (None, "None") else None
    except ValueError:
        pagina = None
    try:
        bloques = int(cache.get("num_gpu_blocks") or 0)
    except ValueError:
        bloques = 0
    if not pagina and bloques and mem.get("kv_gib"):
        pagina, fuente = round(mem["kv_gib"] * _GIB / bloques), "aprox"
    if pagina:
        out["pagina_bytes"] = pagina
        out["pagina_fuente"] = fuente
        if bloque:
            out["qsa_bytes_por_token_y_capa"] = pagina / bloque
        relleno = mem.get("relleno_mamba_pct") or 0.0
        out["gdn_estado_bytes_por_secuencia_y_capa"] = pagina / (1 + relleno / 100)
    if bloques:
        out["bloques"] = bloques
        if "kv_gib" in mem:
            out["bytes_por_bloque_todas_las_capas"] = mem["kv_gib"] * _GIB / bloques
    if mem.get("kv_gib") and mem.get("kv_tokens"):
        out["bytes_kv_por_token_de_capacidad"] = mem["kv_gib"] * _GIB / mem["kv_tokens"]
    return out


# ---------------------------------------------------------------- uso de la GPU

def _media(ms: list[dict], k: str) -> float | None:
    xs = [m[k] for m in ms if m.get(k) is not None]
    return sum(xs) / len(xs) if xs else None


def resumir_muestras(muestras: list[dict], ventanas: dict[str, tuple[float, float]]
                     ) -> dict:
    """Por ventana (prefill, decode...) y placa: muestras, uso medio y maximo, uso de
    la memoria (proxy del ancho de banda), potencia, reloj y memoria usada maxima."""
    out: dict = {}
    for nombre, (a, b) in ventanas.items():
        por_placa: dict[int, list[dict]] = defaultdict(list)
        for m in muestras:
            if a <= m["t"] <= b:
                por_placa[m["placa"]].append(m)
        out[nombre] = {
            str(placa): {
                "muestras": len(ms), "segundos": b - a,
                "uso_gpu_medio": _media(ms, "uso"),
                "uso_gpu_max": max(m["uso"] for m in ms),
                "uso_memoria_medio": _media(ms, "uso_mem"),
                "potencia_media_w": _media(ms, "potencia_w"),
                "potencia_max_w": max((m["potencia_w"] or 0) for m in ms),
                "reloj_sm_medio_mhz": _media(ms, "reloj_sm"),
                "memoria_usada_max_mib": max(m["usada_mib"] for m in ms),
            } for placa, ms in sorted(por_placa.items())}
    return out


# ---------------------------------------------------------------- tablas

def _ms(us: float | None) -> str:
    return "-" if us is None else f"{us / 1000:.3f}"


def _n(x: float | None, d: int = 0) -> str:
    return "-" if x is None else f"{x:.{d}f}"


def tabla_fase(titulo: str, r: dict, otros: dict[str, dict] | None = None) -> str:
    """Tabla markdown de una fase (rango 0) con el total de los otros rangos."""
    tok = r.get("tokens_por_paso") or 1
    us = r["us_kernels_por_paso"]
    lineas = [
        f"### {titulo}", "",
        f"{r['pasos']} pasos, {tok:.0f} tokens por paso. Kernels por paso "
        f"{r['kernels_por_paso']:.0f} (forward {r['kernels_forward_por_paso']:.0f}),"
        f" lanzamientos desde el host {r['lanzamientos_por_paso']:.1f} (grafos "
        f"{r['grafos_por_paso']:.1f}). Capas con MoE del borrador (MTP) por paso "
        f"{r['capas_borrador_por_paso']:.1f}. Lo marcado ``fuera:`` corre despues de "
        "la capa 40: HC final, lm_head y muestreo del objetivo; ``borrador:`` es lo "
        f"que sigue a {FIN_DEL_OBJETIVO} con especulacion (forward, lm_head y "
        "muestreo del borrador).", "",
        f"Borrador por paso: {r.get('us_borrador_por_paso', 0):.1f} us, "
        f"{r.get('kernels_borrador_por_paso', 0):.0f} kernels, "
        f"{r.get('lanzamientos_borrador_por_paso', 0):.1f} lanzamientos (grafos "
        f"{r.get('grafos_borrador_por_paso', 0):.1f}).", "",
        "| Categoria | us por paso | % | llamadas por paso | us por token |",
        "| --- | ---: | ---: | ---: | ---: |"]
    for k, v in r["categorias"].items():
        lineas.append(f"| {k} | {v['us_por_paso']:.1f} | {v['pct']:.1f} | "
                      f"{v['llamadas_por_paso']:.1f} | {v['us_por_paso'] / tok:.1f} |")
    lineas.append(f"| **Suma de kernels** | **{us:.1f}** | 100 | "
                  f"{r['kernels_por_paso']:.0f} | {us / tok:.1f} |")
    lineas += [
        "",
        f"Paso: periodo (mediana) {_ms(r['periodo_mediana_us'])} ms, GPU ocupada "
        f"{_ms(r['us_ocupado_por_paso'])} ms, hueco sin kernels (host) mediana "
        f"{_ms(r['hueco_mediana_us'])} ms / media {_ms(r['hueco_medio_us'])} ms; "
        f"execute_model en el host (mediana) {_ms(r['cpu_execute_mediana_us'])} "
        "ms. La suma de kernels puede pasar el periodo: hay kernels en varios "
        "streams a la vez."]
    capas = [c for c in r["capas"] if c["us"]]
    if capas:
        por_tipo = defaultdict(list)
        for c in capas:
            por_tipo[c["tipo"]].append(c["us"])
        tipos = ", ".join(f"{t} {len(v)} x {sum(v) / len(v):.1f} us"
                          for t, v in sorted(por_tipo.items()))
        lineas.append(f"Capas (40 por paso en {r['pasos_con_40_capas']} de "
                      f"{r['pasos']} pasos): {tipos}.")
    for nombre, o in (otros or {}).items():
        lineas.append(f"{nombre}: suma de kernels {o['us_kernels_por_paso']:.1f} us "
                      f"por paso, periodo {_ms(o['periodo_mediana_us'])} ms.")
    lineas.append(tabla_kernels(r.get("kernels", []), KERNELS_EN_TABLA))
    return "\n".join(lineas) + "\n"


KERNELS_EN_TABLA = 30


def tabla_kernels(kernels: list[dict], n: int) -> str:
    """Los ``n`` kernels de mas us por paso (la lista entera va en kernels.tsv)."""
    if not kernels:
        return ""
    lineas = ["", f"Kernels de mas tiempo ({min(n, len(kernels))} de {len(kernels)}; "
              "todos en kernels.tsv):", "",
              "| Lado | Kernel | Grid | Llamadas por paso | us por paso "
              "| us por llamada |",
              "| --- | --- | --- | ---: | ---: | ---: |"]
    for k in kernels[:n]:
        lineas.append(f"| {k['lado']} | {k['kernel'][:90]} | {k['grid']} | "
                      f"{k['llamadas_por_paso']:.1f} | {k['us_por_paso']:.1f} | "
                      f"{k['us_por_llamada']:.2f} |")
    return "\n".join(lineas)


COLUMNAS_KERNELS = ("traza", "rango", "fase", "lado", "categoria", "kernel", "grid",
                    "llamadas_por_paso", "us_por_paso", "us_por_llamada")


def filas_kernels(trazas: dict) -> list[dict]:
    """Filas de kernels.tsv: por traza, rango, fase y kernel."""
    return [{"traza": t, "rango": rango, "fase": fase, **k}
            for t, rangos in trazas.items() for rango, r in sorted(rangos.items())
            for fase, v in r["fases"].items() for k in v.get("kernels", [])]


def escribir_kernels(ruta: pathlib.Path, trazas: dict) -> int:
    filas = filas_kernels(trazas)
    with ruta.open("w") as f:
        f.write("\t".join(COLUMNAS_KERNELS) + "\n")
        for fl in filas:
            f.write("\t".join(
                f"{fl[c]:.3f}" if isinstance(fl[c], float) else str(fl[c])
                for c in COLUMNAS_KERNELS) + "\n")
    return len(filas)


def tabla_memoria(mem: dict) -> str:
    lineas = ["### VRAM por placa", "",
              "| Punto | Placa | Usada (MiB) | Total (MiB) | Libre (MiB) |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for punto, placas in mem.get("puntos", {}).items():
        for p in placas:
            lineas.append(f"| {punto} | {p['placa']} | {p['usada_mib']} | "
                          f"{p['total_mib']} | {p['total_mib'] - p['usada_mib']} |")
    reg = mem.get("registro", {})
    lineas += ["", "| Del registro del servidor (rango 0) | Valor |", "| --- | ---: |"]
    nombres = [
        ("pesos_gib", "Pesos (GiB, con el borrador si hay)"),
        ("borrador_gib", "Borrador (GiB, diferencia con la base de las mismas llaves)"),
        ("kv_gib", "KV reservada (GiB)"), ("kv_tokens", "KV: tokens de capacidad"),
        ("bloque_atencion", "Bloque de atencion (tokens)"),
        ("relleno_mamba_pct", "Relleno de la pagina GDN (%)"),
        ("grafos_estimado_gib", "Grafos CUDA, estimado (GiB)"),
        ("grafos_real_gib", "Grafos CUDA, real (GiB)"),
        ("no_torch_gib", "Fuera de torch al cargar (contexto, NCCL, buffers; GiB)"),
        ("pico_activaciones_gib", "Pico de activaciones del perfilado (GiB)"),
        ("memoria_placa_gib", "Memoria de la placa (GiB)"),
        ("ple_en_ram", "Tabla PLE en RAM (no en la GPU)"),
        ("kv_int8_b_por_token", "KV int8: bytes por token y cabeza (registro)"),
        ("pagina_bytes", "Pagina por capa y bloque (B, registro de la KV int8)")]
    for k, n in nombres:
        v = reg.get(k)
        lineas.append(f"| {n} | {v if v is not None else '?'} |")
    for k, v in mem.get("cache", {}).items():
        nota = " (proceso de la API, no el bloque de los workers)" \
            if k == "block_size" else ""
        lineas.append(f"| /metrics {k}{nota} | {v} |")
    for k, v in mem.get("bytes_por_token", {}).items():
        lineas.append(f"| {k} (derivado) | "
                      f"{v if isinstance(v, str) else format(v, ',.0f')} |")
    for nombre, t in mem.get("torch", {}).items():
        lineas.append(f"| torch {nombre}: asignado max / reservado max (GiB) | "
                      f"{t.get('asignado_max', 0) / _GIB:.2f} / "
                      f"{t.get('reservado_max', 0) / _GIB:.2f} |")
    return "\n".join(lineas) + "\n"


def tabla_uso(uso: dict) -> str:
    lineas = ["### Uso de la GPU (NVML, muestreado por el script)", "",
              "| Ventana | Placa | Muestras | s | Uso GPU medio / max (%) | "
              "Uso memoria medio (%) | Potencia media / max (W) | Reloj SM (MHz) | "
              "Memoria max (MiB) |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for ventana, placas in uso.items():
        for placa, v in placas.items():
            lineas.append(
                f"| {ventana} | {placa} | {v['muestras']} | {v['segundos']:.1f} | "
                f"{_n(v['uso_gpu_medio'])} / {_n(v['uso_gpu_max'])} | "
                f"{_n(v['uso_memoria_medio'])} | {_n(v['potencia_media_w'])} / "
                f"{_n(v['potencia_max_w'])} | {_n(v['reloj_sm_medio_mhz'])} | "
                f"{v['memoria_usada_max_mib']} |")
    lineas.append("\nUso de memoria = fraccion del tiempo con el controlador de "
                  "memoria ocupado (proxy del ancho de banda, no GB/s).")
    return "\n".join(lineas) + "\n"


# ---------------------------------------------------------- esperas del host
# Una llamada del host al runtime de CUDA que dura mas que esto es una espera: lanzar
# un kernel o un grafo cuesta unos pocos us; lo que tarda mas espera a la GPU
# (cudaStreamSynchronize, cudaEventSynchronize, cudaMemcpy de memoria no fijada) o a
# un recurso (el asignador, el candado del driver).
ESPERA_MINIMA_US = 20.0
_RUNTIME = ("cuda_runtime", "cuda_driver")
_MARCO = re.compile(r"(vllm/[^\s()]+\.py|tools/[^\s()]+\.py)\((\d+)\): (\S+)")


def _marcos(pila: list[dict], n: int = 3) -> str:
    """Los ``n`` marcos de Python mas internos de vLLM o de las herramientas, de
    adentro hacia afuera; sin pilas en la traza, ``sin pilas``."""
    out = []
    for e in reversed(pila):
        m = _MARCO.search(e.get("name", ""))
        if m and "/torch/" not in e["name"]:
            out.append(f"{m.group(1)}:{m.group(2)} {m.group(3)}")
            if len(out) == n:
                break
    return " < ".join(out) if out else "sin pilas"


def esperas_de_traza(traza: dict, minima: float = ESPERA_MINIMA_US) -> dict:
    """Esperas del host por paso del motor, del hilo que anota ``execute_*``.

    Por paso (anotacion de CPU ``execute_context_…``): la duracion en el host, las
    llamadas al runtime que duran ``minima`` us o mas dentro de ella (``adentro``) y
    entre su fin y el inicio del paso siguiente (``entre``: ``sample_tokens`` y el
    borrador), cada una con los marcos de Python que la encierran (con
    ``torch_profiler_with_stack``; sin pilas, ``sin pilas``)."""
    ev = traza.get("traceEvents", [])
    pasos = sorted((e for e in ev if e.get("cat") == "user_annotation"
                    and leer_anotacion(e.get("name", "")) is not None),
                   key=lambda e: float(e["ts"]))
    hilos = {(e.get("pid"), e.get("tid")) for e in pasos}
    por_hilo: dict = defaultdict(list)
    for e in ev:
        h = (e.get("pid"), e.get("tid"))
        if h not in hilos or "dur" not in e:
            continue
        if e.get("cat") == "python_function":
            por_hilo[h].append((float(e["ts"]), 0, e))
        elif e.get("cat") in _RUNTIME and float(e["dur"]) >= minima:
            por_hilo[h].append((float(e["ts"]), 1, e))
    largas = []
    for lista in por_hilo.values():
        lista.sort(key=lambda x: (x[0], x[1]))
        pila: list[dict] = []
        for ts, tipo, e in lista:
            while pila and float(pila[-1]["ts"]) + float(pila[-1]["dur"]) <= ts:
                pila.pop()
            if tipo == 0:
                pila.append(e)
            else:
                largas.append({"ts": ts, "dur": float(e["dur"]), "nombre": e["name"],
                               "donde": _marcos(pila), "hilo": (e.get("pid"),
                                                                e.get("tid"))})
    largas.sort(key=lambda x: x["ts"])
    salida = []
    for i, p in enumerate(pasos):
        ini, fin = float(p["ts"]), float(p["ts"]) + float(p["dur"])
        sig = float(pasos[i + 1]["ts"]) if i + 1 < len(pasos) else math.inf
        hilo = (p.get("pid"), p.get("tid"))
        mias = [x for x in largas if x["hilo"] == hilo and ini <= x["ts"] < sig]
        salida.append({
            "fase": fase_de(leer_anotacion(p["name"])), "host_us": fin - ini,
            "periodo_us": (sig - ini) if sig < math.inf else None,
            "adentro": [x for x in mias if x["ts"] < fin],
            "entre": [x for x in mias if x["ts"] >= fin]})
    return {"pasos": salida, "llamadas_largas": len(largas),
            "con_pilas": any(e.get("cat") == "python_function" for e in ev[:200000])}


def resumir_esperas(pasos: list[dict]) -> dict:
    """Por fase: medianas del host y de las esperas, y las esperas agrupadas por
    (lado, llamada, donde) con llamadas y us por paso."""
    fases: dict = defaultdict(list)
    for p in pasos:
        fases[p["fase"]].append(p)
    out = {}
    for f, ps in fases.items():
        usar = ps[1:] if len(ps) > 2 else ps
        n = len(usar)
        grupos: dict = defaultdict(lambda: [0, 0.0])
        for p in usar:
            for lado in ("adentro", "entre"):
                for x in p[lado]:
                    g = grupos[(lado, x["nombre"], x["donde"])]
                    g[0] += 1
                    g[1] += x["dur"]
        out[f] = {
            "pasos": n,
            "host_mediana_us": _mediana([p["host_us"] for p in usar]),
            "periodo_mediana_us": _mediana([p["periodo_us"] for p in usar]),
            "espera_adentro_mediana_us": _mediana(
                [sum(x["dur"] for x in p["adentro"]) for p in usar]),
            "espera_entre_mediana_us": _mediana(
                [sum(x["dur"] for x in p["entre"]) for p in usar]),
            "grupos": [{"lado": k[0], "llamada": k[1], "donde": k[2],
                        "llamadas_por_paso": v[0] / max(1, n),
                        "us_por_paso": v[1] / max(1, n),
                        "us_por_llamada": v[1] / max(1, v[0])}
                       for k, v in sorted(grupos.items(), key=lambda kv: -kv[1][1])]}
    return out


def tabla_esperas(titulo: str, r: dict, top: int = 15) -> str:
    """Tabla markdown de una fase de ``resumir_esperas``."""
    lineas = [f"### {titulo}", "",
              f"{r['pasos']} pasos. Host en execute_model (mediana) "
              f"{_n(r['host_mediana_us'])} us de un periodo de "
              f"{_n(r['periodo_mediana_us'])} us; esperas (llamadas al runtime de "
              f"{ESPERA_MINIMA_US:.0f} us o mas) adentro "
              f"{_n(r['espera_adentro_mediana_us'])}"
              f" us y entre pasos {_n(r['espera_entre_mediana_us'])} us por paso.", "",
              "| Lado | Llamada | Donde (marcos de adentro hacia afuera) | "
              "Llamadas por "
              "paso | us por paso | us por llamada |",
              "| --- | --- | --- | ---: | ---: | ---: |"]
    for g in r["grupos"][:top]:
        lineas.append(f"| {g['lado']} | {g['llamada']} | {g['donde']} | "
                      f"{g['llamadas_por_paso']:.2f} | {g['us_por_paso']:.1f} | "
                      f"{g['us_por_llamada']:.1f} |")
    return "\n".join(lineas) + "\n"
