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
Capas: dentro del forward, un corte despues de cada ``moe_sum`` (fin del MoE).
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

# (categoria, patron sobre el nombre del kernel). Gana la primera que coincide; el
# orden importa (lm_head W4A8 antes que los Marlin W4; los SK del fork antes que los
# patrones genericos). Las categorias de los kernels propios del fork nombran el SK.
CATEGORIAS: list[tuple[str, str]] = [
    ("Lineales W4A8 (Marlin, activacion int8)",
     r"^void marlin::Marlin<1125899906909952|_per_token_quant_int8"),
    ("Lineales W4 (Marlin)", r"^void marlin::Marlin<"),
    ("Expertos MoE (Marlin MoE)", r"marlin_moe_wna16"),
    ("All-reduce TP (NCCL, SK-24)",
     r"(?i)nccl|cross_device_reduce|all_gather|allgather|^sk24"),
    ("Router y orden de expertos (topk, SK-43)",
     r"topkGating|moe_align|count_and_sort|moe_sum|gemvx|^sk43"),
    ("HC (Triton del fork, SK-40/41)", r"^_hc_|^sk40|^sk41"),
    ("A8: Hadamard y cuantizacion int8 (SK-23/25/26/42)",
     r"^sk2[356]|^sk42|had_q8|_quant_int8|abs_amax_clamp"),
    ("GEMM bf16 (cuBLAS/cutlass: proyecciones HC, PLE)",
     r"cutlass_80_wmma|cutlass_80_tensorop_bf16|splitKreduce|ampere_bf16_s\d+gemm"
     r"|sm80_xmma_gemm|cublasLt|gemv2T|gemmk1"),
    ("Compuerta del experto compartido", r"dot_kernel|reduce_1Block|sigmoid"),
    ("SiLU·mul", r"act_and_mul|silu_kernel"),
    ("GDN (SK-50)",
     r"gated_delta|causal_conv1d|layer_norm_fwd|gdn|chunk_|solve_tril|recompute_w_u"
     r"|fused_post_conv|l2norm|kkt|merge_16x16|^sk50"),
    ("QSA e indexador (SK-44..47)",
     r"qsa|persistent_topk|qk_rmsnorm_rope|reshape_and_cache|^sk4[4-7]"),
    ("PLE (n-gramas, SK-51)", r"(?i)ple_|embedding|conv_depthwise|^sk51"),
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
_COMPILADAS = [(c, re.compile(p)) for c, p in CATEGORIAS]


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
    if re.search(r"_qsa_sparse|sk4[4-7]_qsa|qsa_decode", nombres):
        return "QSA"
    if re.search(r"gated_delta|sk50", nombres):
        return "GDN"
    return "?"


def pasos_de_traza(traza: dict) -> tuple[list[dict], dict]:
    """Corta la traza en pasos del motor; devuelve los pasos y un resumen de control."""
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
        # Con 40 moe_sum o mas, el forward del modelo llega hasta el 40.o (en el
        # prefill sin grafo la ultima capa cae despues de la anotacion); lo que
        # sigue es lm_head, muestreo y borrador (sus moe_sum son capas del MTP).
        cortes = [k for k, e in enumerate(todos) if "moe_sum" in e["name"]]
        corte = "anotacion"
        if len(cortes) >= CAPAS:
            k = cortes[CAPAS - 1] + 1
            adentro, afuera = todos[:k], todos[k:]
            corte = "moe_sum"
        fin_gpu = max((float(e["ts"]) + float(e["dur"]) for e in todos), default=ini)
        corr = [e.get("args", {}).get("correlation") for e in todos]
        pasos.append({
            "fase": fase_de(ctx), "ctx": ctx, "ini": ini, "fin": fin,
            "periodo": (sig - ini) if sig < math.inf else None,
            "ultimo_kernel": fin_gpu,
            "adentro": adentro, "afuera": afuera, "corte": corte,
            "capas_borrador": sum(1 for e in afuera if "moe_sum" in e["name"]),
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
    """Corta el forward en capas despues de cada moe_sum; lo que sigue al ultimo
    corte (norma final) se suma a la ultima capa."""
    capas, actual = [], []
    for e in adentro:
        actual.append(e)
        if "moe_sum" in e["name"]:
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
        for e in p["adentro"]:
            c = cats[categoria(e["name"])]
            c[0] += float(e["dur"])
            c[1] += 1
        for e in p["afuera"]:
            c = cats[FUERA + categoria(e["name"])]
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
    us = [sum(float(e["dur"]) for e in p["adentro"] + p["afuera"]) for p in pasos]
    adentro = [sum(float(e["dur"]) for e in p["adentro"]) for p in pasos]
    huecos = [p["periodo"] - p["ocupado"] for p in pasos if p["periodo"] is not None]
    ntipo = {t: tipos.count(t) * max(1, pasos_con_capas) for t in kern}
    total = sum(v[0] for v in cats.values()) or 1.0
    return {
        "pasos": n,
        "tokens_por_paso": _mediana(tokens),
        "us_kernels_por_paso": sum(us) / max(1, n),
        "us_forward_por_paso": sum(adentro) / max(1, n),
        "us_ocupado_por_paso": sum(p["ocupado"] for p in pasos) / max(1, n),
        "periodo_mediana_us": _mediana([p["periodo"] for p in pasos]),
        "hueco_mediana_us": _mediana(huecos),
        "hueco_medio_us": sum(huecos) / len(huecos) if huecos else None,
        "cpu_execute_mediana_us": _mediana([p["cpu_execute"] for p in pasos]),
        "kernels_por_paso": sum(len(p["adentro"]) + len(p["afuera"])
                                for p in pasos) / max(1, n),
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
        "resto": sorted({e["name"][:100] for p in pasos for e in p["adentro"]
                         + p["afuera"] if categoria(e["name"]) == RESTO})[:20],
    }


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


def analizar_traza(ruta: pathlib.Path, config: dict | None) -> dict:
    traza = leer_traza(ruta)
    pasos, control = pasos_de_traza(traza)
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
            salida["fases"]["prefill"]["trozos"] = [
                {"tokens": p["ctx"][1], "us_kernels": sum(
                    float(e["dur"]) for e in p["adentro"] + p["afuera"]),
                 "periodo_us": p["periodo"]} for p in ps]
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
    que eso da por token y capa de atencion y por secuencia y capa GDN. Derivado de lo
    que reporta el servidor; None si falta un dato."""
    out: dict = {}
    pagina = cache.get("mamba_page_size_padded")
    bloque = mem.get("bloque_atencion") or cache.get("block_size")
    try:
        pagina = int(pagina) if pagina not in (None, "None") else None
        bloque = int(bloque) if bloque not in (None, "None") else None
    except ValueError:
        pagina = None
    if pagina:
        out["pagina_bytes"] = pagina
        if bloque:
            out["qsa_bytes_por_token_y_capa"] = pagina / bloque
        relleno = mem.get("relleno_mamba_pct") or 0.0
        out["gdn_estado_bytes_por_secuencia_y_capa"] = pagina / (1 + relleno / 100)
    try:
        bloques = int(cache.get("num_gpu_blocks") or 0)
    except ValueError:
        bloques = 0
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
        "la capa 40: HC final, lm_head, muestreo y borrador.", "",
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
    return "\n".join(lineas) + "\n"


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
        ("kv_int8_b_por_token", "KV int8: bytes por token y cabeza (registro)")]
    for k, n in nombres:
        v = reg.get(k)
        lineas.append(f"| {n} | {v if v is not None else '?'} |")
    for k, v in mem.get("cache", {}).items():
        lineas.append(f"| /metrics {k} | {v} |")
    for k, v in mem.get("bytes_por_token", {}).items():
        lineas.append(f"| {k} (derivado) | {v:,.0f} |")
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
