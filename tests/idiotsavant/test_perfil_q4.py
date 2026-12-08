# SPDX-License-Identifier: Apache-2.0
"""El analisis del perfil (perfil_analisis_q4.py) y las llaves comunes (llaves_q4.py),
en CPU.

Que garantiza
-------------
* Los kernels propios del fork (SK-40bbf/41bf del HC, SK-43bf del router, SK-24bf del
  all-reduce, SK-46/47 de la KV int8, SK-42/23 del A8, SK-50/51) y el Marlin de las
  GEMM juntas caen en su categoria y no en el resto.
* Los pasos salen de la anotacion ``execute_context_..._generation_...`` (union de
  streams): fase decode / verificacion / prefill, forward hasta el 40.o ``moe_sum``,
  lo de despues (lm_head, borrador) aparte, y las capas MoE del MTP se cuentan.
* Sobre la traza real del perfil base del 06-12 (si esta en el disco): 40 capas en
  cada paso de decode y nada sin categoria.
* La memoria se lee del registro real del servidor y de /metrics.
* ``llaves_q4``: nombre de la configuracion, variables de entorno, revision con los
  argumentos de cada funcion, RAM minima del host; y pruebas_q4.py ya no prende
  llaves por su cuenta.
"""

import argparse
import gzip
import json
import pathlib
import sys
from collections import defaultdict

import pytest

RAIZ = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "tools/idiotsavant/qwen4_looped"))
import candado_gpu  # noqa: E402
import llaves_q4  # noqa: E402
import perfil_analisis_q4 as an  # noqa: E402

PERFIL = candado_gpu.datos() / "t" / "perfil"
HC = "HC (Triton del fork, SK-40bbf/41bfm/52bf/53/54/55)"
GEMM_ANTES = "GEMM bf16 (cuBLAS/cutlass: proyecciones HC, PLE)"
ROUTER = "Router y orden de expertos (topk, SK-43)"  # nombre de los perfiles guardados
COMPUERTA = "Compuerta del experto compartido"
GEMVX = ("std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, "
         "__nv_bfloat16, __nv_bfloat16, __nv_bfloat16, float, false, true, true, "
         "false, 7, false, cublasGemvParamsEx<int, cublasGemvTensorStridedBatched<"
         "__nv_bfloat16 const>>>")
REDUCE = ("void reduce_1Block_kernel<float, 128, 7, cublasGemvTensorStridedBatched<"
          "float>, cublasGemvTensorStridedBatched<__nv_bfloat16>, "
          "cublasLtEpilogue_t>(float const*, float, int)")
MARLIN_W4 = ("void marlin::Marlin<1125899906909960l, 1125899907892224l, "
             "1125899906909960l, 1125899906909960l, 128, 1, 4, 8, true, 4, 8, false>"
             "(int4 const*)")
MARLIN_A8 = ("void marlin::Marlin<1125899906909952l, 1125899907892224l, "
             "1125899906909960l, 1125899906909960l, 128, 1, 4, 8, true>(int4 const*)")


@pytest.mark.parametrize("nombre,cat", [
    ("sk40bbf_hc_norma_at", "HC (Triton del fork, SK-40bbf/41bfm/52bf/53/54/55)"),
    ("sk41bf_hc_compuerta", "HC (Triton del fork, SK-40bbf/41bfm/52bf/53/54/55)"),
    ("_hc_combine_norm_kernel", "HC (Triton del fork, SK-40bbf/41bfm/52bf/53/54/55)"),
    ("sk43bf_router", "Router y orden de expertos (topk, SK-43bf)"),
    ("sk24bf_ar", "All-reduce TP (NCCL, SK-24bf)"),
    ("sk24bf_ar_i8", "All-reduce TP (NCCL, SK-24bf)"),
    ("sk46_qsa_partes", "QSA e indexador (SK-46/47)"),
    ("sk47_qsa_escribir", "QSA e indexador (SK-46/47)"),
    ("sk42bf_had_q8", "A8: Hadamard y cuantizacion int8 (SK-23bf/42bf/42bfr)"),
    ("sk23bf", "A8: Hadamard y cuantizacion int8 (SK-23bf/42bf/42bfr)"),
    ("sk50b_gdn_q8", "GDN (Triton de FLA)"),
    ("sk51_ple_ids", "PLE y embeddings (n-gramas SK-51, tabla de vocabulario)"),
    (MARLIN_W4, "Lineales W4 (Marlin)"),
    (MARLIN_A8, "Lineales W4A8 (Marlin, activacion int8)"),
    ("ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_tn",
     an.GEMM_BF16),
    ("merge_16x16_to_64x64_inverse_kernel", "GDN (Triton de FLA)"),
    ("kernel_que_no_existe", an.RESTO),
    # HC int8 (SK-52..55), lm_head int8 (SK-56) y la cuBLAS que quedaba en otra
    # categoria: gemvx (router sin SK-43 y value_proj de la PLE) y las GEMV de cuBLAS.
    ("sk52bf_hc_norma_down", HC),
    ("sk53_hc_norma_down_i8", HC),
    ("sk54_hc_compuerta_i8", HC),
    ("sk55_hc_lectura_i8", HC),
    ("sk56_cabeza_i8_m1", "lm_head W8A8 (SK-56)"),
    ("sk56_cabeza_i8_m2", "lm_head W8A8 (SK-56)"),
    # Los de las ramas unidas el 07-12 (llaves apagadas): en la categoria de su pieza.
    ("sk60_gemv_w4a8_bf16", "Lineales W4 (Marlin)"),
    ("sk59_ple_conv", "PLE y embeddings (n-gramas SK-51, tabla de vocabulario)"),
    ("sk90_ple_i4", "PLE y embeddings (n-gramas SK-51, tabla de vocabulario)"),
    ("sk81_hc_lectura_a8_filas", HC),
    ("sk57_qsa_causal", "QSA e indexador (SK-46/47)"),
    ("sk70_gdn_decode1", "GDN (Triton de FLA)"),
    ("sk43bfm_router", "Router y orden de expertos (topk, SK-43bf)"),
    ("sk24bfs_ar_slots", "All-reduce TP (NCCL, SK-24bf)"),
    ("sk51_ple_ids", "PLE y embeddings (n-gramas SK-51, tabla de vocabulario)"),
    (GEMVX, an.GEMM_BF16),
    ("void gemv2N_kernel<int, int, __nv_bfloat16, __nv_bfloat16, float, 128, 32>",
     an.GEMM_BF16),
    ("void gemvNSP_kernel<__nv_bfloat16, __nv_bfloat16, float, 1, 32, 4, 1024>",
     an.GEMM_BF16),
    ("void gemmSN_TN_kernel<float, 128, 16, 2, 4, 4, 4, true>", an.GEMM_BF16),
    (REDUCE, COMPUERTA),
    # Los que quedaban en el resto en la tanda del 06-12 (prefill y verificacion).
    ("void cutlass::Kernel2<cutlass_75_tensorop_bf16_s1688gemm_bf16_128x256_tn_align1>",
     an.GEMM_BF16),
    ("void cutlass::Kernel2<cutlass_80_tensorop_s16816gemm_bf16_64x64_64x6_tn_align8>",
     an.GEMM_BF16),
    ("ampere_s16816gemm_bf16_64x64_ldg8_stages_64x5_tn",
     an.GEMM_BF16),
    ("_k_spec", "GDN (Triton de FLA)"),
    ("_k_escribir_par", "GDN (Triton de FLA)"),
    ("_k_meta_spec", "GDN (Triton de FLA)"),
    ("memset32", "QSA e indexador (SK-46/47)"),
    ("triton_poi_fused_marlin_gemm_mul_sigmoid_view_0", "QSA e indexador (SK-46/47)"),
    ("fused_moe_kernel", "Expertos MoE (Marlin MoE; MTP: Triton fused_moe)"),
    ("sk_fwht128_bf16", "A8: Hadamard y cuantizacion int8 (SK-23bf/42bf/42bfr)"),
    ("void flash::flash_fwd_splitkv_kernel<Flash_fwd_kernel_traits<128, 64, 128>>",
     "Atencion densa (flash-attn y RoPE: borrador DFlash)"),
    # Muestreo, no PLE (antes el patron "ple_" de sam-ple_ los llevaba al PLE).
    ("_gumbel_sample_kernel", "Armado del paso y muestreo (vLLM)"),
    ("_resample_kernel", "Armado del paso y muestreo (vLLM)"),
    ("void at::native::vectorized_elementwise_kernel<4, at::native::sigmoid_kernel_cuda"
     "(at::TensorIteratorBase&)>", "Compuerta del experto compartido"),
])
def test_categorias_de_los_kernels_nuevos(nombre, cat):
    assert an.categoria(nombre) == cat


def _k(nombre, ts, dur=1.0, corr=None):
    return {"cat": "kernel", "name": nombre, "ts": ts, "dur": dur,
            "args": {"correlation": corr}}


def _paso(ts0, nombre, eid, capas_mtp=0, n_capas=40):
    """Un paso: anotacion en dos streams, n_capas capas con moe_sum (en un grafo) y
    despues lm_head y las capas del MTP."""
    ev = [{"cat": "gpu_user_annotation", "name": nombre, "ts": ts0, "dur": 500,
           "args": {"External id": eid}, "tid": 1},
          {"cat": "gpu_user_annotation", "name": nombre, "ts": ts0 + 10, "dur": 600,
           "args": {"External id": eid}, "tid": 2},
          {"cat": "user_annotation", "name": nombre, "ts": ts0 - 50, "dur": 40,
           "args": {"External id": eid}},
          {"cat": "cuda_runtime", "name": "cudaGraphLaunch", "ts": ts0 - 20,
           "dur": 5, "args": {"correlation": eid}}]
    t = ts0 + 1
    for i in range(n_capas):
        ev.append(_k("sk40bbf_hc_norma_at", t, corr=eid))
        ev.append(_k("_qsa_sparse_x" if i % 4 == 3 else "fused_recurrent_gated_delta",
                     t + 2, corr=eid))
        ev.append(_k("moe_sum_vec", t + 4, corr=eid))
        t += 12
    ev.append(_k(MARLIN_A8, ts0 + 650, 5.0))
    for j in range(capas_mtp):
        ev.append(_k("marlin_moe_wna16::Marlin", ts0 + 700 + 10 * j))
        ev.append(_k("moe_sum_vec", ts0 + 705 + 10 * j))
    return ev


def _traza(ev):
    return {"traceEvents": ev}


def test_pasos_decode_y_verificacion():
    ev = (_paso(1000, "execute_context_0(0)_generation_1(1)", 1)
          + _paso(3000, "execute_context_0(0)_generation_1(3)", 2, capas_mtp=2)
          + _paso(5000, "execute_context_1(2048)_generation_0(0)", 3))
    pasos, control = an.pasos_de_traza(_traza(ev))
    assert control["pasos"] == 3 and control["antes_del_primer_paso"] == 0
    assert [p["fase"] for p in pasos] == ["decode", "verificacion", "prefill"]
    assert all(len(p["adentro"]) == 120 and p["corte"] == "moe_sum" for p in pasos)
    assert [p["capas_borrador"] for p in pasos] == [0, 2, 0]
    assert pasos[0]["periodo"] == 2000 and pasos[0]["grafos"] == 1
    assert pasos[0]["cpu_execute"] == 40
    tipos = an.tipos_capas({"layer_types": (["linear_attention"] * 3
                                            + ["full_attention"]) * 10})
    r = an.resumir_fase(pasos[1:2], tipos)
    assert r["pasos_con_40_capas"] == 1 and r["capas_con_tipo_distinto"] == 0
    assert r["capas_borrador_por_paso"] == 2
    cats = r["categorias"]
    assert cats[HC]["llamadas_por_paso"] == 40
    assert an.FUERA + "Expertos MoE (Marlin MoE; MTP: Triton fused_moe)" in cats
    assert an.FUERA + "Lineales W4A8 (Marlin, activacion int8)" in cats


def test_borrador_despues_del_muestreo_del_objetivo():
    """Con especulacion lo que sigue a _scatter_num_accepted_kernel es del borrador
    (sus kernels, lanzamientos y grafos aparte); sin ella todo queda en fuera."""
    ev = _paso(3000, "execute_context_0(0)_generation_1(3)", 2, capas_mtp=2)
    ev.append(_k(an.FIN_DEL_OBJETIVO, 3660, corr=90))
    ev += [_k("flash_fwd_splitkv_kernel", 3800 + i, 2.0, corr=91) for i in range(3)]
    ev.append({"cat": "cuda_runtime", "name": "cudaGraphLaunch", "ts": 3790, "dur": 1,
               "args": {"correlation": 91}})
    pasos, _ = an.pasos_de_traza(_traza(ev), especulativo=True)
    p = pasos[0]
    assert [e["name"] for e in p["borrador"]].count("flash_fwd_splitkv_kernel") == 3
    assert p["afuera"][-1]["name"] == an.FIN_DEL_OBJETIVO
    assert p["capas_borrador"] == 2
    assert p["lanzamientos_borrador"] == 1 and p["grafos_borrador"] == 1
    r = an.resumir_fase(pasos, an.tipos_capas(None))
    # 3 flash del borrador mas las 4 de las 2 capas MTP del _paso (sin correlacion).
    assert r["us_borrador_por_paso"] == 10.0 and r["kernels_borrador_por_paso"] == 7
    clave = an.BORRADOR + "Atencion densa (flash-attn y RoPE: borrador DFlash)"
    assert r["categorias"][clave]["llamadas_por_paso"] == 3
    k = [x for x in r["kernels"] if x["lado"] == "borrador" and "flash" in x["kernel"]]
    assert k == [{"lado": "borrador", "categoria": clave[len(an.BORRADOR):],
                  "kernel": "flash_fwd_splitkv_kernel", "grid": "-",
                  "llamadas_por_paso": 3.0, "us_por_paso": 6.0, "us_por_llamada": 2.0}]
    sin, _ = an.pasos_de_traza(_traza(ev))
    assert sin[0]["borrador"] == [] and len(sin[0]["afuera"]) == len(p["afuera"]) + 7


def test_kernels_tsv(tmp_path):
    ev = _paso(1000, "execute_context_0(0)_generation_1(1)", 1)
    pasos, _ = an.pasos_de_traza(_traza(ev))
    r = {"fases": {"decode": an.resumir_fase(pasos, an.tipos_capas(None))}}
    n = an.escribir_kernels(tmp_path / "k.tsv", {"largo": {"rango0": r}})
    lineas = (tmp_path / "k.tsv").read_text().splitlines()
    assert lineas[0].split("\t") == list(an.COLUMNAS_KERNELS) and len(lineas) == n + 1
    # 40 llamadas de 1 us por paso: el sk40bbf del tronco va primero.
    assert lineas[1].startswith("largo\trango0\tdecode\ttronco\tHC (Triton")
    assert any("\tfuera\tLineales W4A8" in ln for ln in lineas)


def _paso_slots(ts0, nombre, eid, slots="sk24bfs_ar_slots"):
    """Paso de la candidata con --suma-slots y hasta 16 filas: sin moe_sum, cada capa
    cierra con sk24bfs_ar_slots; GDN por SK-71, QSA por SK-46; despues del forward la
    HC final (SK-81), el lm_head (SK-56) y el fin del objetivo."""
    ev = [{"cat": "gpu_user_annotation", "name": nombre, "ts": ts0, "dur": 600,
           "args": {"External id": eid}, "tid": 1}]
    t = ts0 + 1
    for i in range(40):
        ev.append(_k("sk81_norma", t, corr=eid))
        ev.append(_k("sk46_qsa_partes" if i % 4 == 3 else "sk71_gdn_verif", t + 2,
                     corr=eid))
        ev.append(_k("sk24bf_ar", t + 3, corr=eid))
        ev.append(_k(slots, t + 4, corr=eid))
        t += 12
    ev.append(_k("sk81_norma", t, corr=eid))
    ev.append(_k("sk56_cabeza_i8_m1", ts0 + 650, 5.0))
    ev.append(_k(an.FIN_DEL_OBJETIVO, ts0 + 660))
    ev.append(_k("flash_fwd_splitkv_kernel", ts0 + 700))
    return ev


def test_capas_que_cierran_con_sk24bfs():
    """La verificacion de 8 filas y el prefill corto de la candidata no tienen moe_sum:
    el perfil del 08-12 daba «40 capas en 0/28». Con SK-24bfs como fin de capa salen
    las 40, tipadas por SK-71/SK-46, y la HC final queda afuera del tronco."""
    ev = (_paso_slots(1000, "execute_context_0(0)_generation_1(8)", 1)
          + _paso_slots(3000, "execute_context_1(32)_generation_0(0)", 2))
    pasos, _ = an.pasos_de_traza(_traza(ev), especulativo=True)
    assert [p["fase"] for p in pasos] == ["verificacion", "prefill"]
    assert all(p["corte"] == "moe_sum" and len(p["adentro"]) == 160 for p in pasos)
    assert [e["name"] for e in pasos[0]["afuera"]] == [
        "sk81_norma", "sk56_cabeza_i8_m1", an.FIN_DEL_OBJETIVO]
    assert [e["name"] for e in pasos[0]["borrador"]] == ["flash_fwd_splitkv_kernel"]
    assert pasos[0]["capas_borrador"] == 0
    tipos = an.tipos_capas({"layer_types": (["linear_attention"] * 3
                                            + ["full_attention"]) * 10})
    for p in pasos:
        r = an.resumir_fase([p], tipos)
        assert r["pasos_con_40_capas"] == 1 and r["capas_con_tipo_distinto"] == 0
    assert [an.tipo_por_kernels(s) for s in an.capas_del_forward(
        pasos[0]["adentro"])[:4]] == ["GDN", "GDN", "GDN", "QSA"]


def _py(nombre, ts, dur, tid=7):
    return {"cat": "python_function", "name": nombre, "ts": ts, "dur": dur,
            "pid": 1, "tid": tid}


def test_esperas_del_host_con_y_sin_pilas():
    """Las llamadas al runtime de 20 us o mas del hilo de execute_model, por paso,
    adentro de la anotacion y entre pasos, con el marco de vLLM mas interno que las
    encierra; las cortas, las de otro hilo y los marcos de torch no cuentan."""
    def paso(ts0, gen):
        return {"cat": "user_annotation", "pid": 1, "tid": 7, "ts": ts0, "dur": 1000,
                "name": f"execute_context_0(0)_generation_1({gen})"}

    def rt(nombre, ts, dur, tid=7):
        return {"cat": "cuda_runtime", "name": nombre, "ts": ts, "dur": dur,
                "pid": 1, "tid": tid, "args": {"correlation": int(ts)}}

    ev = []
    for i in range(3):
        t = 10_000 * i
        ev += [paso(t, 8),
               _py("vllm/v1/worker/gpu/model_runner.py(1700): execute_model", t, 1000),
               _py("vllm/v1/worker/gpu/spec_decode/dflash/speculator.py(287): "
                   "_build_draft_attn_metadata", t + 100, 600),
               _py("torch/cuda/__init__.py(10): synchronize", t + 110, 500),
               rt("cudaStreamSynchronize", t + 120, 450.0),
               rt("cudaLaunchKernel", t + 800, 5.0),
               rt("cudaMemcpyAsync", t + 900, 90.0, tid=8),
               _py("vllm/v1/worker/gpu/model_runner.py(1950): sample_tokens",
                   t + 2000, 3000),
               rt("cudaEventSynchronize", t + 2500, 2000.0)]
    r = an.esperas_de_traza(_traza(ev))
    assert r["con_pilas"] and len(r["pasos"]) == 3
    p = r["pasos"][1]
    assert p["fase"] == "verificacion" and p["host_us"] == 1000
    assert [x["nombre"] for x in p["adentro"]] == ["cudaStreamSynchronize"]
    assert p["adentro"][0]["donde"] == (
        "vllm/v1/worker/gpu/spec_decode/dflash/speculator.py:287 "
        "_build_draft_attn_metadata < vllm/v1/worker/gpu/model_runner.py:1700 "
        "execute_model")
    assert [x["nombre"] for x in p["entre"]] == ["cudaEventSynchronize"]
    assert p["entre"][0]["donde"] == "vllm/v1/worker/gpu/model_runner.py:1950 " \
                                     "sample_tokens"
    s = an.resumir_esperas(r["pasos"])["verificacion"]
    assert s["pasos"] == 2 and s["espera_adentro_mediana_us"] == 450
    assert s["espera_entre_mediana_us"] == 2000
    assert s["grupos"][0]["llamada"] == "cudaEventSynchronize"
    assert s["grupos"][0]["llamadas_por_paso"] == 1.0
    assert "| entre | cudaEventSynchronize |" in an.tabla_esperas("v", s)
    sin = an.esperas_de_traza(_traza([e for e in ev
                                      if e["cat"] != "python_function"]))
    assert not sin["con_pilas"]
    assert sin["pasos"][0]["adentro"][0]["donde"] == "sin pilas"


def test_paso_con_menos_de_40_capas_corta_por_la_anotacion():
    ev = _paso(1000, "execute_context_0(0)_generation_1(1)", 1, n_capas=39)
    pasos, _ = an.pasos_de_traza(_traza(ev))
    assert pasos[0]["corte"] == "anotacion"
    r = an.resumir_fase(pasos, an.tipos_capas(None))
    assert r["pasos_con_40_capas"] == 0 and r["capas_por_paso"] == {39: 1}


def test_ocupado_une_streams():
    assert an.ocupado([(0, 10), (5, 15), (20, 30)]) == 25


def test_anotacion_larga_de_vllm():
    assert an.leer_anotacion("execute_context_1(sq2048sk2048sqsq1sqsk1)_generation_"
                             "0(sq0sk0sqsq0sqsk0)") == (1, 2048, 0, 0)


def test_analizar_traza_real(tmp_path):
    trazas = sorted((PERFIL / "trazas_base").glob("corto__*rank0*.json.gz"))
    if not trazas:
        pytest.skip("sin la traza del perfil base del 06-12")
    cfg = llaves_q4.config_servido(candado_gpu.datos())     # mismo tronco que q4-w4
    r = an.analizar_traza(trazas[0], cfg)
    d = r["fases"]["decode"]
    assert d["pasos"] == 62 and d["pasos_con_40_capas"] == 62
    assert d["capas_con_tipo_distinto"] == 0
    assert d["categorias"].get(an.RESTO, {}).get("pct", 0.0) < 0.5
    assert 7000 < d["us_kernels_por_paso"] < 9000
    assert r["memoria_torch"]["reservado_max"] > 20 * 2**30


def test_memoria_del_registro_real():
    log = PERFIL / "servidor_base.log"
    if not log.exists():
        pytest.skip("sin el registro del perfil base del 06-12")
    m = an.memoria_del_registro(log.read_text(errors="replace"))
    assert m["pesos_gib"] == 10.49 and m["kv_gib"] == 9.05
    assert m["kv_tokens"] == 851968 and m["bloque_atencion"] == 1056
    assert m["no_torch_gib"] == 1.38 and m["ple_en_ram"] is True


def test_cache_de_metrics_y_bytes_por_token():
    metricas = ('# HELP x\nvllm:cache_config_info{block_size="1056",cache_dtype='
                '"auto",engine="0",mamba_page_size_padded="2162688",'
                'num_gpu_blocks="4400"} 1.0\n')
    c = an.info_cache(metricas)
    assert c["num_gpu_blocks"] == "4400" and c["block_size"] == "1056"
    b = an.bytes_por_token({"bloque_atencion": 1056, "kv_gib": 9.0,
                            "kv_tokens": 851968, "relleno_mamba_pct": 0.76}, c)
    assert b["qsa_bytes_por_token_y_capa"] == 2162688 / 1056
    assert b["bloques"] == 4400 and b["pagina_fuente"] == "/metrics"
    assert abs(b["gdn_estado_bytes_por_secuencia_y_capa"] - 2162688 / 1.0076) < 1
    assert an.bytes_por_token({}, {}) == {}


def test_pagina_del_registro_y_aproximada():
    """La pagina exacta sale de la KV int8 de los workers; sin ella se aproxima con
    KV / num_gpu_blocks. El block_size de /metrics (el de la API) no se usa."""
    linea = ("(Worker_TP0 pid=1) INFO [qsa_kv_int8.py:95] [Q4 KV int8] layers.3 "
             "rank 0: KV int8 516 B por token (BS 2080, BLK 12064000, 1 bloques)\n")
    m = an.memoria_del_registro(linea * 2 + "Setting attention block size to 2080 "
                                "tokens to ensure\n")
    assert m["pagina_bytes"] == 12064000 and m["bloque_atencion"] == 2080
    cache = {"block_size": "4", "num_gpu_blocks": "800",
             "mamba_page_size_padded": "None"}
    b = an.bytes_por_token({**m, "kv_gib": 9.0}, cache)
    assert b["pagina_fuente"] == "registro de los workers"
    assert b["qsa_bytes_por_token_y_capa"] == 12064000 / 2080
    a = an.bytes_por_token({"kv_gib": 9.0, "bloque_atencion": 2080}, cache)
    assert a["pagina_fuente"] == "aprox"
    assert abs(a["pagina_bytes"] / 12064000 - 1) < 0.003


def test_muestras_por_ventana():
    ms = [{"t": t / 10, "placa": p, "uso": 50 + p, "uso_mem": 20, "potencia_w": 300,
           "reloj_sm": 1800, "usada_mib": 22000 + t} for t in range(20) for p in (0, 1)]
    r = an.resumir_muestras(ms, {"decode": (0.5, 1.4), "nada": (5, 6)})
    assert r["decode"]["0"]["muestras"] == 10
    assert r["decode"]["1"]["uso_gpu_medio"] == 51
    assert r["decode"]["0"]["memoria_usada_max_mib"] == 22014
    assert r["nada"] == {}


def _args(**kw):
    ap = argparse.ArgumentParser()
    ap.add_argument("modo")
    llaves_q4.agregar(ap)
    return ap.parse_args([kw.pop("modo")] + [f"--{k.replace('_', '-')}"
                                             for k, v in kw.items() if v is True]
                         + [x for k, v in kw.items() if v not in (True, None)
                            for x in (f"--{k.replace('_', '-')}", v)])


def test_configuracion_y_entorno(monkeypatch):
    for ll in llaves_q4.LLAVES:
        monkeypatch.delenv(ll.variable, raising=False)
    a = _args(modo="dflash", ar_moe_i8=True, hc_sk=True, tap_hc="entrada")
    assert llaves_q4.configuracion(a) == "dflash+hc_sk+ar_moe_i8+tap_entrada"
    llaves_q4.prender(a, ya_arriba=False)
    import os
    assert os.environ["VLLM_Q4_HC_SK"] == "1" and "VLLM_Q4_ROUTER_SK" not in os.environ
    with pytest.raises(SystemExit):
        llaves_q4.prender(a, ya_arriba=True)
    with pytest.raises(SystemExit):
        llaves_q4.prender(_args(modo="base", tap_hc="entrada"), ya_arriba=False)


def test_revisar_pasa_los_argumentos_de_cada_funcion(tmp_path):
    a = _args(modo="mtp2", hc_sk=True, gemm_juntas=True, kv_int8=True)
    llamadas = []
    funciones = {ll.revisar: (lambda *x, n=ll.revisar: llamadas.append((n, x)))
                 for ll in llaves_q4.LLAVES}
    llaves_q4.revisar(a, funciones, tmp_path / "log", "panel", tmp_path)
    assert llamadas == [
        ("revisar_hc_sk", (tmp_path / "log", "panel", "mtp2")),
        ("revisar_gemm_juntas", (tmp_path / "log", "panel", tmp_path)),
        ("revisar_kv_int8", (tmp_path / "log", "panel", tmp_path, "mtp2"))]


def test_las_funciones_de_revision_existen_en_pruebas_q4():
    import importlib

    import pruebas_q4

    for ll in llaves_q4.LLAVES:
        modulo, _, nombre = ll.revisar.rpartition(".")
        dueno = importlib.import_module(modulo) if modulo else pruebas_q4
        assert callable(getattr(dueno, nombre)), ll.revisar
    fuente = (RAIZ / "tools/idiotsavant/qwen4_looped/pruebas_q4.py").read_text()
    assert 'os.environ["VLLM_Q4_' not in fuente


class _Panel:
    def __init__(self):
        self.filas = []

    def anotar(self, f):
        self.filas.append(f)


def test_ram_minima(tmp_path):
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal: 64000000 kB\nMemAvailable: 31457280 kB\n")
    p = _Panel()
    assert llaves_q4.revisar_ram(p, meminfo=meminfo) == 30.0
    assert p.filas[0].startswith("RAM host     ok ")
    meminfo.write_text("MemAvailable: 10485760 kB\n")
    with pytest.raises(SystemExit):
        llaves_q4.revisar_ram(p, meminfo=meminfo)
    assert "MAL 10.0 GiB" in p.filas[1]


def test_traza_comprimida_se_lee(tmp_path):
    ruta = tmp_path / "corto__rank0.pt.trace.json.gz"
    with gzip.open(ruta, "wt") as f:
        json.dump(_traza(_paso(0, "execute_context_0(0)_generation_1(1)", 1)), f)
    r = an.analizar_traza(ruta, None)
    assert r["fases"]["decode"]["pasos"] == 1


def test_a8_prende_router_y_el_modelo_rotado(monkeypatch, tmp_path):
    for ll in llaves_q4.LLAVES:
        monkeypatch.delenv(ll.variable, raising=False)
    monkeypatch.delenv("MODELO", raising=False)
    a = _args(modo="base", gemm_juntas=True, a8=True)
    assert llaves_q4.configuracion(a) == "base+gemm_juntas+router_sk+a8"
    llaves_q4.prender(a, ya_arriba=False, datos=tmp_path)
    import os
    assert os.environ["VLLM_Q4_A8"] == "1" and os.environ["VLLM_Q4_ROUTER_SK"] == "1"
    assert os.environ["MODELO"] == f"{tmp_path}/q4-w4r368"
    # base y dflash (07-12: la verificacion de 8 filas); con mtpN falta q4-w4r-mtp
    llaves_q4.validar(_args(modo="dflash", a8=True), ya_arriba=False, datos=tmp_path)
    with pytest.raises(SystemExit, match="solo con base, dflash"):
        llaves_q4.prender(_args(modo="mtp2", a8=True), ya_arriba=False,
                          datos=tmp_path)


def test_volcado_pone_su_carpeta_por_la_llave(monkeypatch, tmp_path):
    """--volcado-capas: VLLM_Q4_VOLCADO_CAPAS es la carpeta del sello de la corrida y
    la pone la llave (entorno), no pruebas_q4.py; sin sello o sin adjuntos, corta."""
    import os

    for ll in llaves_q4.LLAVES:
        monkeypatch.delenv(ll.variable, raising=False)
    a = _args(modo="base", volcado_capas=True)
    with pytest.raises(SystemExit, match="necesita (adjuntos|sello)"):
        llaves_q4.prender(a, ya_arriba=False, datos=tmp_path)
    a.sello, a.adjuntos = "20261207-230000", tmp_path / "adj"
    llaves_q4.prender(a, ya_arriba=False, datos=tmp_path)
    esperado = f"{tmp_path}/adj/20261207-230000_volcado"
    assert os.environ["VLLM_Q4_VOLCADO_CAPAS"] == esperado


def test_revisar_a8_va_a_su_modulo(monkeypatch, tmp_path):
    import llave_a8_q4

    vistas = []
    monkeypatch.setattr(llave_a8_q4, "revisar_a8", lambda *x: vistas.append(x))
    funciones = {"revisar_router_sk": lambda *x: vistas.append(("router",) + x)}
    llaves_q4.revisar(_args(modo="base", a8=True), funciones, tmp_path / "log", "p",
                      tmp_path)
    assert vistas == [("router", tmp_path / "log", "p", tmp_path, "base"),
                      (tmp_path / "log", "p", tmp_path, "base", None)]
    vistas.clear()
    (tmp_path / "otro").mkdir()
    llaves_q4.revisar(_args(modo="base", a8=True, modelo=str(tmp_path / "otro")),
                      funciones, tmp_path / "log", "p", tmp_path)
    assert vistas[1] == (tmp_path / "log", "p", tmp_path, "base", tmp_path / "otro")


def test_modelo_pisa_el_de_la_llave(monkeypatch, tmp_path):
    """--modelo: MODELO es esa carpeta (aun con --a8, que pone q4-w4r368), la
    configuracion lleva +NOMBRE; sin config.json, con mtpN o --ya-arriba no va."""
    import os

    for ll in llaves_q4.LLAVES:
        monkeypatch.delenv(ll.variable, raising=False)
    monkeypatch.delenv("MODELO", raising=False)
    ck = tmp_path / "q4-w4r368"
    ck.mkdir()
    a = _args(modo="base", a8=True, kv_int8=True, modelo=str(ck))
    assert llaves_q4.configuracion(a) == "base+router_sk+kv_int8+a8+q4-w4r368"
    with pytest.raises(SystemExit, match="config.json"):
        llaves_q4.prender(a, ya_arriba=False, datos=tmp_path)
    (ck / "config.json").write_text("{}")
    llaves_q4.prender(a, ya_arriba=False, datos=tmp_path)
    assert os.environ["MODELO"] == str(ck) and os.environ["VLLM_Q4_A8"] == "1"
    monkeypatch.delenv("MODELO")
    llaves_q4.prender(_args(modo="base"), ya_arriba=False, datos=tmp_path)
    assert "MODELO" not in os.environ
    with pytest.raises(SystemExit, match="mtpN"):
        llaves_q4.prender(_args(modo="mtp2", modelo=str(ck)), ya_arriba=False)
    with pytest.raises(SystemExit, match="ya-arriba"):
        llaves_q4.prender(_args(modo="base", modelo=str(ck)), ya_arriba=True)


def _repo(tmp_path):
    import subprocess

    def git(*a):
        subprocess.run(["git", "-C", str(tmp_path), *a], check=True,
                       capture_output=True)

    git("init", "-q")
    (tmp_path / "a.py").write_text("x = 1\n")
    git("add", "a.py")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "a")
    return tmp_path


class _PanelCierra(_Panel):
    cerrado = False

    def cerrar(self):
        self.cerrado = True


def test_codigo_limpio_sucio_y_exigido(tmp_path):
    """Fila codigo: ok limpio (lo no seguido no cuenta), AVISO con un archivo seguido
    cambiado, MAL y corta con --exigir-limpio."""
    raiz = _repo(tmp_path)
    (raiz / "nuevo.py").write_text("sin seguir\n")
    p = _PanelCierra()
    c = llaves_q4.revisar_codigo(p, exigir=True, raiz=raiz)
    assert c["sucio"] == 0 and len(c["commit"]) >= 7
    assert p.filas[-1] == f"codigo       ok  commit {c['commit']} arbol limpio"
    (raiz / "a.py").write_text("x = 2\n")
    c = llaves_q4.revisar_codigo(p, exigir=False, raiz=raiz)
    assert c == {"commit": c["commit"], "sucio": 1, "cambios": ["a.py"]}
    assert p.filas[-1].startswith("codigo       AVISO commit ")
    assert p.filas[-1].endswith("con cambios sin commitear: a.py")
    with pytest.raises(SystemExit):
        llaves_q4.revisar_codigo(p, exigir=True, raiz=raiz)
    assert p.filas[-1].startswith("codigo       MAL ") and p.cerrado
    assert _args(modo="base", exigir_limpio=True).exigir_limpio


def test_tsv_columnas_nuevas_y_filas_cortas(tmp_path):
    """Cabecera vieja: se cambia solo la cabecera y las filas viejas no se tocan; una
    corrida vieja que escribe despues deja una fila corta; al leer se rellena."""
    reg = tmp_path / "pruebas.tsv"
    reg.write_text("fecha\tmodo\ttg\nf1\tbase\t140.1\n")
    nuevas = ["fecha", "modo", "tg", "commit", "sucio"]
    llaves_q4.agregar_fila(reg, nuevas, {"fecha": "f2", "modo": "base", "tg": 150,
                                         "commit": "abc1234", "sucio": 0})
    with reg.open("a") as f:  # lo que hace el pruebas_q4 viejo
        f.write("f3\tdflash\t160.2\n")
    lineas = reg.read_text().splitlines()
    assert lineas == ["fecha\tmodo\ttg\tcommit\tsucio", "f1\tbase\t140.1",
                      "f2\tbase\t150\tabc1234\t0", "f3\tdflash\t160.2"]
    filas = llaves_q4.leer_filas(reg)
    assert [f["commit"] for f in filas] == ["", "abc1234", ""]
    assert filas[0]["tg"] == "140.1" and filas[2]["sucio"] == ""
    # Un script viejo con menos columnas que el archivo escribe con las del archivo.
    llaves_q4.agregar_fila(reg, ["fecha", "modo", "tg"], {"fecha": "f4", "tg": 1})
    assert reg.read_text().splitlines()[-1] == "f4\t\t1\t\t"


# ------------------------------------------------ perfiles viejos con las categorias

def _tsv(ruta):
    import csv
    with ruta.open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


# Lo que cambia de categoria de un kernel.tsv viejo al analizar de nuevo: nada mas
# que los nombres y la cuBLAS que estaba en otra categoria.
CAMBIOS_ESPERADOS = {
    (GEMM_ANTES, an.GEMM_BF16), ("HC (Triton del fork, SK-40/41)", HC),
    (ROUTER, an.GEMM_BF16),  # gemvx
    (GEMM_ANTES, COMPUERTA),  # reduce_1Block
    # Los nombres de la principal del 07-12 (los SK por su nombre de archivo).
    (ROUTER, "Router y orden de expertos (topk, SK-43bf)"),
    ("A8: Hadamard y cuantizacion int8 (SK-23/25/26/42)",
     "A8: Hadamard y cuantizacion int8 (SK-23bf/42bf/42bfr)"),
    ("All-reduce TP (NCCL, SK-24)", "All-reduce TP (NCCL, SK-24bf)"),
    ("GDN (SK-50)", "GDN (Triton de FLA)"),
    ("QSA e indexador (SK-44..47)", "QSA e indexador (SK-46/47)"),
}


@pytest.mark.parametrize("carpeta", sorted(
    p.parent.name for p in PERFIL.glob("*/kernels.tsv")) or ["(ninguno)"])
def test_perfiles_viejos_suman_lo_mismo(carpeta):
    """Cada kernels.tsv guardado (solo lectura), recategorizado: todos los kernels
    caen en una categoria, las sumas por traza, rango y fase no cambian, y solo se
    mueven gemvx, reduce_1Block y los nombres nuevos."""
    ruta = PERFIL / carpeta / "kernels.tsv"
    if not ruta.exists():
        pytest.skip("sin perfiles en datos/t/perfil")
    filas = _tsv(ruta)
    antes, ahora = defaultdict(float), defaultdict(float)
    movidos = set()
    for f in filas:
        clave = (f["traza"], f["rango"], f["fase"])
        us = float(f["us_por_paso"])
        nueva = an.categoria(f["kernel"])
        antes[clave] += us
        ahora[clave] += us
        assert nueva in {c for c, _ in an.CATEGORIAS} | {an.RESTO}
        if nueva != f["categoria"]:
            movidos.add((f["categoria"], nueva))
            if (f["categoria"], nueva) == (ROUTER, an.GEMM_BF16):
                assert "gemvx" in f["kernel"]
            if nueva == COMPUERTA:
                assert "reduce_1Block" in f["kernel"]
    assert movidos <= CAMBIOS_ESPERADOS, movidos - CAMBIOS_ESPERADOS
    for clave in antes:
        assert ahora[clave] == pytest.approx(antes[clave])
    # Las categorias recalculadas suman el total de cada fase.
    por_cat = defaultdict(float)
    for f in filas:
        por_cat[(f["traza"], f["rango"], f["fase"], an.categoria(f["kernel"]))] += \
            float(f["us_por_paso"])
    for clave, total in antes.items():
        suma = sum(v for k, v in por_cat.items() if k[:3] == clave)
        assert suma == pytest.approx(total)


def test_perfil_base_gemm_bf16_del_decode():
    """El perfil base del 06-12 (q4-w4 sin llaves): la GEMM bf16 del decode largo es
    la de antes mas la gemvx (router y value_proj) menos reduce_1Block."""
    ruta = PERFIL / "base" / "kernels.tsv"
    if not ruta.exists():
        pytest.skip("sin el perfil base")
    filas = [f for f in _tsv(ruta) if f["traza"] == "largo" and f["rango"] == "rango0"
             and f["fase"] == "decode"]
    assert filas

    def us(pred):
        return sum(float(f["us_por_paso"]) for f in filas if pred(f))
    antes = us(lambda f: f["categoria"] == GEMM_ANTES)
    gemvx = us(lambda f: "gemvx" in f["kernel"])
    reduce = us(lambda f: "reduce_1Block" in f["kernel"])
    ahora = us(lambda f: an.categoria(f["kernel"]) == an.GEMM_BF16)
    assert gemvx > 0 and reduce > 0
    assert ahora == pytest.approx(antes + gemvx - reduce)


def _paso_prefill(ts0, eid, tokens):
    ev = _paso(ts0, f"execute_context_1({tokens})_generation_0(0)", eid)
    return ev


def test_trozos_de_prefill_por_categoria():
    """Cada trozo de prefill trae sus categorias, que suman sus kernels, y la tabla
    por trozo sale con una fila por trozo."""
    ev = _paso_prefill(0, 1, 2048) + _paso_prefill(2000, 2, 2048) \
        + _paso_prefill(4000, 3, 300)
    pasos, _ = an.pasos_de_traza(_traza(ev))
    trozos = [an.desglose_trozo(p) for p in pasos if p["fase"] == "prefill"]
    assert [t["tokens"] for t in trozos] == [2048, 2048, 300]
    for t in trozos:
        assert sum(t["categorias"].values()) == pytest.approx(t["us_kernels"])
        assert t["categorias"][HC] == pytest.approx(40.0)
    tabla = an.tabla_trozos("Prefill", trozos)
    filas = [ln for ln in tabla.splitlines() if ln.startswith("| ") and
             ln.split("|")[1].strip().isdigit()]
    assert len(filas) == 3
    assert an.tabla_trozos("Prefill", []) == ""


def test_trozos_de_la_traza_real():
    """La traza larga del perfil base (si esta): por cada trozo, las categorias suman
    los kernels; los trozos llenos son de 2048 tokens."""
    trazas = sorted((PERFIL / "trazas_base").glob("largo__*rank0*.json.gz"))
    if not trazas:
        pytest.skip("sin la traza larga del perfil base del 06-12")
    cfg = llaves_q4.config_servido(RAIZ.parent / "datos")   # mismo tronco que q4-w4
    r = an.analizar_traza(trazas[0], cfg)
    trozos = r["fases"]["prefill"]["trozos"]
    assert len(trozos) >= 10
    assert max(t["tokens"] for t in trozos) == 2048
    for t in trozos:
        assert sum(t["categorias"].values()) == pytest.approx(t["us_kernels"])
    assert "| 1 | 2048 |" in an.tabla_trozos("Prefill", trozos)


def test_capas_que_cierran_con_sk24ll():
    """Con --ar-ll la suma de slots es sk24ll_ar_slots: el perfil del 08-12 con las
    tres llaves daba «40 capas en 0/1» en el prefill corto."""
    ev = (_paso_slots(1000, "execute_context_0(0)_generation_1(8)", 1,
                      "sk24ll_ar_slots")
          + _paso_slots(3000, "execute_context_1(32)_generation_0(0)", 2,
                        "sk24ll_ar_slots"))
    pasos, _ = an.pasos_de_traza(_traza(ev), especulativo=True)
    assert all(len(p["adentro"]) == 160 for p in pasos)
    tipos = an.tipos_capas({"layer_types": (["linear_attention"] * 3
                                            + ["full_attention"]) * 10})
    for p in pasos:
        assert an.resumir_fase([p], tipos)["pasos_con_40_capas"] == 1
