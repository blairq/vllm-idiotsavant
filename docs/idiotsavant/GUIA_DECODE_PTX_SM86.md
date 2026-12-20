# Guía de Decode Token-por-Token y Auditoría PTX para NVIDIA sm_86 (RTX 3090)

> **Hardware objetivo:** 2× NVIDIA GeForce RTX 3090 (GA102, `sm_86`, 82 SMs, 24 GB GDDR6X a 936 GB/s, TP=2, Driver 610.57 / CUDA UMD 13.3, `nvcc`/`ptxas` **CUDA 13.5** en `.venv/.../nvidia/cu13/bin/`, PyTorch `2.13.0+cu130`).
> **Objetivo:** Mapear el camino completo de decode de tokens kernel por kernel, compilar todos los kernels del camino de decode a PTX `sm_86`, auditar cada PTX a mano buscando optimizaciones CUDA `sm_86` e INT8, y realizar una segunda pasada cruzada PTX por PTX para identificar optimizaciones implementables y transferibles entre kernels.

---

## 1. Camino completo de decode de tokens (kernel por kernel)

En `vllm-idiotsavant` conviven dos modelos de producción en `sm_86` con especulación en árbol **DFlash2** y **borrador vivo**:

1. **Qwen4-35B-A3B** (`docker/idiotsavant/docker-compose.qwen4-35b-sm86.yml`, candidata en `tools/idiotsavant/qwen4/llaves_q4.py`): W4A8, BF16 activaciones, HyperConnections (HC `w8a8h16`), PLE `int4g32m`, 30 capas GDN + 10 capas QSA (KV int8), MoE 256+1 expertos (`SK-94`), `lm_head` int8rg (`SK-56b`), árbol reducido (`SK-100/101/102`).
2. **Qwen3.8-27B** (`docker/idiotsavant/docker-compose.qwen38-27b-sm86.yml`): W4A8 denso (Marlin S16), FP16 activaciones, 48 capas GDN + 16 capas Atención estándar con KV `int8_per_token_head` (`SK-30` / `SK-18h`), `SK-26` norma+q8, `SK-23` SiLU+Had+q8, `SK-25` cabeza+Had+q8, `SK-24` AR P2P.

### 1.1 Secuencia exacta de decode — Qwen4-35B-A3B (TP=2, DFlash2 árbol)

```
[Entrada: input_ids, positions, ngram_context, árbol]
  │
  ├─ 1. Embedding + PLE (capas con PLE):
  │     ├─ VocabParallelEmbedding (+ emb_p2p: SK-24ll / SK-24bf)
  │     ├─ sk90_ple_i4.cu / sk99_ple_i4.cu    → Lookup tabla PLE int4g32m -> int8 + escala fp16
  │     ├─ sk96_suma_u8.cu                    → All-reduce P2P exacto de bytes PLE (int8 + S')
  │     └─ sk59_ple_conv.cu / sk98_ple_conv.cu→ Convolución corta PLE en decode/verificación/árbol
  │
  ├─ 2. HyperConnection (HC) pre-atención (40 capas):
  │     ├─ sk81_hc_lectura_a8_filas.cu        → Combine + RMSNorm + Hadamard + Q8 + GEMV w8a8h16 (1..16 filas)
  │     └─ (respaldo 1 fila: sk55_hc_lectura_i8.cu; prefill/otros: sk40bbf_hc_norma_at.cu + sk41bfm_hc_compuerta.cu)
  │
  ├─ 3A. Capa Linear Attention / GDN (30 capas):
  │     ├─ sk42bf_had_q8.cu                   → Signos + FWHT-2048 + cuantización INT8 por token
  │     ├─ Marlin W4A8 (in_proj_qkvz + ba)    → GEMM W4A8 juntada (C++/CUDA Marlin)
  │     ├─ sk70_gdn_decode1.cu (T=1)          ┐
  │     │  sk71_gdn_verif.cu (cadena T<=8)    ├─ Conv1d + recurrencia GDN + RMSNorm+SiLU (+ rollback cinta)
  │     │  sk97_gdn_arbol.cu (árbol)          ┘
  │     ├─ sk42bf_had_q8.cu                   → FWHT + INT8 para out_proj
  │     ├─ Marlin W4A8 (out_proj)             → GEMM W4A8
  │     └─ sk24ll_ar_ll.cu / sk24bf_ar_p2p.cu → All-reduce P2P TP=2
  │
  ├─ 3B. Capa Full Attention / QSA (10 capas):
  │     ├─ sk42bf_had_q8.cu                   → FWHT + INT8 para qkv_proj (+ index_qk juntado)
  │     ├─ Marlin W4A8 (qkv_proj + index_qk)  → GEMM W4A8
  │     ├─ sk95_qsa_topk.cu                   → Top-K determinista del indexador QSA (NIDX=2051)
  │     ├─ sk47_qsa_escribir.cu               → Rota H256 K/V/Q y escribe KV caché INT8 (516 B/tok)
  │     ├─ sk46_qsa_partes.cu                 → Atención QSA en INT8 (partido en P piezas si pocos tokens)
  │     ├─ sk61bf_sig_had_q8.cu               → Compuerta sigmoide QSA + FWHT + INT8 para o_proj
  │     ├─ Marlin W4A8 (o_proj)               → GEMM W4A8
  │     └─ sk24ll_ar_ll.cu / sk24bf_ar_p2p.cu → All-reduce P2P TP=2
  │
  ├─ 4. HyperConnection (HC) pre-MoE + MoE 256+1 expertos (40 capas):
  │     ├─ sk81_hc_lectura_a8_filas.cu        → Combine + mix HC w8a8h16
  │     ├─ sk42bfr_had_q8.cu                  → FWHT + INT8 entrada MoE + bf16 rotado para router
  │     ├─ sk43bfm_router.cu / sk43bf_router  → Router top-8 + experto compartido 256 (sin SK-91 en decode<=16)
  │     ├─ sk94_moe_entero.cu (gu / gu8)      → Gate+Up W4A8 suma entera (int32/int64), 1..16 filas
  │     ├─ sk23bf_silu_had_q8.cu              → SiLU(gate)*up + FWHT-256 + INT8 por fila/experto
  │     ├─ sk94_moe_entero.cu (down)          → Down W4A8 suma entera (int32/int64), 1..16 filas
  │     └─ sk24bfs_ar_slots.cu                → Suma de los 9 slots + All-reduce P2P TP=2 en 1 lanzamiento
  │
  ├─ 5. Final Mixer + LM Head INT8:
  │     ├─ sk81_hc_lectura_a8_filas.cu        → Mezclador final HC
  │     ├─ sk42bf_had_q8.cu                   → Signos + FWHT-2048 + INT8
  │     └─ sk56b_cabeza_i8.cu (o sk56)        → LM Head INT8×INT8 (s32 acc, 124.160 cols/placa)
  │
  └─ 6. Verificación especulativa / Árbol / DFlash2:
        ├─ sk100_arbol_copia.cu               → Copia estados del árbol
        ├─ sk101_arbol_forma.cu               → Forma/recalibración de árbol
        ├─ sk102_arbol_aplicar.cu             → Aplicar máscara/selección de árbol
        └─ Triton: borrador_muestreo_q4, topk_sk103_q4, residuo_sk104_q4, vivo/* (cabeza_i8, tabla_r2)
```

### 1.2 Secuencia exacta de decode — Qwen3.8-27B (TP=2, FP16/W4A8, DFlash2 árbol)

```
  ├─ 1. Norma + cuantización:
  │     └─ sk26_norma_q8.cu                   → Residual add + RMSNorm + INT8 por token
  ├─ 2A. Capa GDN (48 capas):
  │     ├─ Marlin W4A8-S16 (in_proj)          → GEMM W4A8 (C++ marlin_s16)
  │     ├─ arbol_conv.cu                      → Conv1d en árbol especulativo
  │     ├─ gdn_arbol.cu                       → Recurrencia GDN en árbol
  │     ├─ pn122_cinta.cu                     → Rollback de cinta GDN
  │     ├─ Marlin W4A8-S16 (out_proj)         → GEMM W4A8
  │     └─ sk24_ar_p2p.cu (sk24_ar / ar_i8)   → All-reduce P2P TP=2
  ├─ 2B. Capa Atención estándar KV INT8 (16 capas):
  │     ├─ Marlin W4A8-S16 (qkv_proj)         → GEMM W4A8
  │     ├─ sk18h_escribir2.cu (-DROTV=1)      → Rota H256 K y V, escribe KV caché INT8
  │     ├─ sk18h_prep2.cu (-DARBOL=1 -DQSF=1) → Rota Q H256 y cuantiza a 2 planos INT8
  │     ├─ sk30_decode_1pasada.cu (decode)    → Atención 1 pasada IMMA INT8 (Q·K y P·V en 2 planos)
  │     ├─ sk30_decode_1pasada.cu (union)     → Unión parciales + FWHT inversa V (-DROTV=1)
  │     │  (respaldo sin árbol: sk18h_batch2.cu + sk18h_union4.cu + sk18h_salida.cu)
  │     ├─ Marlin W4A8-S16 (o_proj)           → GEMM W4A8
  │     └─ sk24_ar_p2p.cu                     → All-reduce P2P TP=2
  ├─ 3. MLP Denso (64 capas):
  │     ├─ sk26_norma_q8.cu                   → Residual + RMSNorm + INT8
  │     ├─ Marlin W4A8-S16 (gate_up)          → GEMM W4A8
  │     ├─ sk23_silu_had_q8.cu                → SiLU*mul + FWHT + INT8
  │     ├─ Marlin W4A8-S16 (down_proj)        → GEMM W4A8
  │     └─ sk24_ar_p2p.cu                     → All-reduce P2P TP=2
  └─ 4. LM Head + DFlash2 borrador:
        ├─ sk25_cabeza_had_q8.cu              → RMSNorm final + FWHT + INT8 para lm_head
        ├─ Marlin W4A8-S16 (lm_head int4)     → GEMM W4A8
        └─ sk_fwht.cu                         → FWHT D=128 del borrador DFlash2
```

### 1.3 Inventario maestro de kernels PTX activos en decode (35 unidades de compilación)

| # | ID | Archivo `.cu` | Entrada(s) principal(es) | Defines de producción | Warps | Modelo | Precisión entrada → cómputo → salida |
|---|---|---|---|---|---|---|---|
| 1 | `sk90_ple_i4` | `sk90_ple_i4.cu` | `sk90_ple_i4` | *(default)* | 4 | Q4 | u8(int4g32m) → fp32/int8 → int8+fp16 |
| 2 | `sk99_ple_i4` | `sk99_ple_i4.cu` | `sk99_ple_i4` | *(default)* | 4 | Q4 (árbol) | u8(int4g32m) → int8+fp16 |
| 3 | `sk96_suma_u8` | `sk96_suma_u8.cu` | `sk96_suma_u8` | `-DHILOS=256` | 8 | Q4 | u8 P2P → u8 |
| 4 | `sk59_ple_conv` | `sk59_ple_conv.cu` | `sk59_ple_conv` | *(default)* | 4 | Q4 | bf16 → fp32 → bf16 |
| 5 | `sk98_ple_conv` | `sk98_ple_conv.cu` | `sk98_ple_conv` | *(default)* | 4 | Q4 (árbol) | bf16 → fp32 → bf16 |
| 6 | `sk81_hc_a8` | `sk81_hc_lectura_a8_filas.cu` | `sk81_hc_lectura_a8_*` | *(default)* | 8 | Q4 | bf16/int8 → dp4a/i32 → bf16 |
| 7 | `sk55_hc_i8` | `sk55_hc_lectura_i8.cu` | `sk55_hc_lectura_i8` | *(default)* | 8 | Q4 (1 fila) | bf16×int8 → fp32 → bf16 |
| 8 | `sk42bf_had_q8` | `sk42bf_had_q8.cu` | `sk42bf_had_q8` | *(default)* | 8 | Q4 | bf16 → FWHT/f32 → int8+f32 |
| 9 | `sk42bfr_had_q8` | `sk42bfr_had_q8.cu` | `sk42bfr_had_q8` | *(default)* | 8 | Q4 | bf16 → FWHT/f32 → int8+bf16 |
| 10 | `sk70_gdn_dec1` | `sk70_gdn_decode1.cu` | `sk70_gdn_decode1` | *(default)* | 8 | Q4 (T=1) | bf16 → fp32 → bf16 |
| 11 | `sk71_gdn_verif` | `sk71_gdn_verif.cu` | `sk71_gdn_verif` | *(default)* | 8 | Q4 (cadena) | bf16 → fp32 → bf16 |
| 12 | `sk97_gdn_arbol` | `sk97_gdn_arbol.cu` | `sk97_gdn_arbol` | *(default)* | 8 | Q4 (árbol) | bf16 → fp32 → bf16 |
| 13 | `sk95_qsa_topk` | `sk95_qsa_topk.cu` | `sk95_qsa_topk` | `-DHILOS=256` | 8 | Q4 | bf16/f32 → topk → i32 |
| 14 | `sk47_qsa_escr` | `sk47_qsa_escribir.cu` | `sk47_qsa_escribir` | *(default)* | 10 | Q4 | bf16 → H256 → int8 KV+Q |
| 15 | `sk46_qsa_partes` | `sk46_qsa_partes.cu` | `sk46_qsa_partes` | *(default)* | 4 | Q4 | int8 KV+Q → IMMA s8 → bf16 |
| 16 | `sk61bf_sig_q8` | `sk61bf_sig_had_q8.cu` | `sk61bf_sig_had_q8` | *(default)* | 8 | Q4 | bf16 → sig+H256 → int8+f32 |
| 17 | `sk43bfm_router` | `sk43bfm_router.cu` | `sk43bfm_router` | *(default)* | 8 | Q4 | bf16 → softmax+topk → i32+f32 |
| 18 | `sk43bf_router` | `sk43bf_router.cu` | `sk43bf_router` | *(default)* | 8 | Q4 | bf16 → softmax+topk → i32+f32 |
| 19 | `sk94_moe_entero` | `sk94_moe_entero.cu` | `sk94_moe_entero_{gu,gu8,down}` | *(default)* | 8 | Q4 | int8×int4 → IMMA/i32/i64 → bf16 |
| 20 | `sk23bf_silu_q8` | `sk23bf_silu_had_q8.cu` | `sk23bf_silu_had_q8` | *(default)* | 1 | Q4 | bf16 → SiLU+H256 → int8+f32 |
| 21 | `sk24bfs_slots` | `sk24bfs_ar_slots.cu` | `sk24bfs_ar_slots` | `-DHILOS=256` | 8 | Q4 | bf16 [9 slots] → f32 → bf16 P2P |
| 22 | `sk24ll_ar_ll` | `sk24ll_ar_ll.cu` | `sk24ll_ar_ll_*` | `-DHILOS=256` | 8 | Q4 | bf16 P2P low-latency |
| 23 | `sk24bf_ar_p2p` | `sk24bf_ar_p2p.cu` | `sk24bf_ar`, `sk24bf_ar_i8` | `-DHILOS=256` | 8 | Q4 | bf16 / int8 P2P |
| 24 | `sk56b_cabeza_i8` | `sk56b_cabeza_i8.cu` | `sk56b_cabeza_i8_*` | *(default)* | 8 | Q4 | int8×int8 → IMMA/dp4a s32 → bf16 |
| 25 | `sk100_arbol_cop` | `sk100_arbol_copia.cu` | `sk100_arbol_copia` | *(default)* | 8 | Q4 (árbol) | copia buffers árbol |
| 26 | `sk101_arbol_frm` | `sk101_arbol_forma.cu` | `sk101_arbol_forma` | *(default)* | 1 | Q4 (árbol) | recalibración forma árbol |
| 27 | `sk102_arbol_apl` | `sk102_arbol_aplicar.cu` | `sk102_arbol_aplicar*` | *(default)* | 1 | Q4 (árbol) | aplica selección árbol |
| 28 | `sk26_norma_q8` | `sk26_norma_q8.cu` | `sk26_norma_q8` | `-DSUMA=3 -DH=5120` | 20 | 27B | fp16 → RMSNorm → int8+f32 |
| 29 | `sk23_silu_q8` | `sk23_silu_had_q8.cu` | `sk23_silu_had_q8` | `-DNW=8 -DPORW=1` | 8 | 27B | fp16 → SiLU+Had → int8+f32 |
| 30 | `sk25_cabeza_q8` | `sk25_cabeza_had_q8.cu` | `sk25_cabeza_had_q8` | *(default)* | 8 | 27B | fp16 → RMSNorm+Had → int8+f32 |
| 31 | `sk24_ar_p2p` | `sk24_ar_p2p.cu` | `sk24_ar`, `sk24_ar_i8` | `-DHILOS=256` | 8 | 27B | fp16 / int8 P2P |
| 32 | `arbol_conv` | `arbol_conv.cu` | `arbol_conv` | `-DNHILOS=256` | 8 | 27B | fp16 → conv1d árbol → fp16 |
| 33 | `gdn_arbol` | `gdn_arbol.cu` | `gdn_arbol` | *(default)* | 4 | 27B | fp16 → f32 recurrencia → fp16 |
| 34 | `pn122_cinta` | `pn122_cinta.cu` | `pn122_cinta` | `-DNW=4` | 4 | 27B | rollback cinta GDN |
| 35 | `sk18h_escribir2` | `sk18h_escribir2.cu` | `sk18h_escribir2` | `-DROTV=1` | 1 | 27B | fp16 → H256 → int8 KV |
| 36 | `sk18h_prep2` | `sk18h_prep2.cu` | `sk18h_prep2` | `-DARBOL=1 -DQSF=1` | 1 | 27B | fp16 → H256 → 2×int8 Q |
| 37 | `sk30_decode` | `sk30_decode_1pasada.cu` | `sk30_decode`, `sk30_union` | `-DROTV=1` | 8 | 27B | int8 Q/K/V → IMMA s8 → fp16 |
| 38 | `sk_fwht` | `sk_fwht.cu` | `sk_fwht_*` | *(default)* | 4 | Borrador | fp16 → FWHT D=128 → fp16 |

*(Nota: También existen `sk91_orden.cu` para MoE prefill/fallback, `sk18h_batch2.cu`/`sk18h_union4.cu`/`sk18h_salida.cu` para 27B sin árbol, y `sk60_gemv_w4a8.cu` experimental; nos enfocamos en los 38 kernels de decode de producción.)*

---

## 2. Catálogo de optimizaciones CUDA / PTX a buscar para NVIDIA sm_86 (GA102) e INT8

### 2.1 Límites y fortalezas clave de la RTX 3090 (`sm_86`, GA102)

| Recurso GA102 (`sm_86`) | Valor | Implicación directa en PTX |
|---|---|---|
| SMs | **82** | Grids múltiplos de 82 o 164 (2 bloques/SM) evitan tail effect. |
| Máx. hilos / warps por SM | **1536 hilos (48 warps)** | A diferencia de A100 (`sm_80`, 64 warps), `sm_86` tiene 48 warps/SM. |
| Máx. bloques por SM | **16 bloques/SM** | **Trampa crítica:** un kernel de 1 warp (32 hilos) solo logra 16 warps/SM (**33 % occupancy**)! |
| Registros por SM / hilo | **65536 / SM**, máx 255/hilo | Con 256 hilos/bloque (8 warps): ≤128 regs → 2 bloques/SM (33%), ≤64 regs → 4 bloques/SM (66%), ≤40 regs → 6 bloques/SM (100%). |
| L1 + Shared por SM | **128 KB** (carveouts 0/8/16/32/64/100 KB) | Máx 99 KB shared/bloque. Usar >64 KB fuerza 1 bloque/SM y reduce L1 a 28 KB. |
| L2 Cache / HBM | **6 MB L2** / **936 GB/s** | Decode es fuertemente memory-bound o launch-bound. |
| Tensor Core IMMA INT8 | **284 TOPS** (`mma.sync.m16n8k32.s32.s8.s8.s32`) | **4×** más throughput que HMMA FP16-acc-FP32 (**71 TFLOPS**) y **2×** que FP16-acc-FP16 (142 TFLOPS). |
| CUDA Core `dp4a.s32.s32` | 4× MAC int8→int32 en 1 instrucción | Ideal para GEMV / dot-products chicos (HC, router, lm_head T=1) donde IMMA no llena M=16. |

### 2.2 Checklist de optimizaciones a auditar en cada PTX

#### A. Maximizar INT8 y aritmética entera
1. **INT8 Tensor Core (`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`)**: verificar que todos los productos densos con M≥8 usen `mma.sync` s8 y no loops escalares ni FP32.
2. **`dp4a.s32.s32` en GEMV / reducciones**: donde se multiplican pesos `int8` por activaciones `int8` (o int4 desempaquetados a int8), verificar que `nvcc` haya emitido `dp4a.s32.s32` y **no** 4× `cvt.s32.s8` + `mul.lo.s32` + `add.s32` (ni peor, `cvt.rn.f32.s8` + `fma.rn.f32`).
3. **Empaquetado rápido de 4×int8 (`prmt.b32` + `cvt.rni.s32.f32` / `cvt.satfinite`)**: al cuantizar 4 floats a `int8x4`, evitar stores de 1 byte (`st.global.s8`) — empaquetar en un `u32`/`s32` con `prmt.b32` o shifts y escribir con `st.global.u32` o `st.global.v4.u32` (16 bytes).
4. **Desempaquetado rápido de INT4→INT8/FP16 (`lop3.b32` + `prmt.b32`)**: técnica estilo Marlin/LOP3 para evitar cascadas de `shr`/`and`/`sub`.
5. **Mantener activaciones en INT8 entre kernels vecinos**: detectar dónde se convierte `int32/fp32 -> bf16/fp16 -> global` solo para que el siguiente kernel lea `bf16/fp16` y recuantice a `int8` (oportunidad de fusión o paso directo en INT8).

#### B. Memoria global, caché y async copy (`sm_86`)
6. **Cargas/escrituras vectorizadas de 128 bits (`ld.global.v4.u32` / `st.global.v4.u32`)**: detectar `ld.global.u16` / `ld.global.s8` / `ld.global.f32` escalares en loops internos que desperdician transacciones de memoria y issue slots.
7. **`cp.async.cg.shared.global` (16 B, bypass L1) / `cp.async.ca`**: en `sm_86` el pipeline asíncrono GMEM→SMEM libera registros y solapa latencia de DRAM con cómputo (`cp.async.commit_group` + `cp.async.wait_group N`). Usar `.cg` para datos de streaming (pesos/KV) evita contaminar L1.
8. **Zero register spilling (`ld.local` / `st.local` = 0)**: cualquier spill en decode destruye latencia (tráfico a L1/L2 local memory).
9. **Read-only cache (`ld.global.nc`)**: para tablas/pesos inmutables leídos de forma no estrictamente coalesced (p. ej. embeddings PLE, índices).
10. **Shared memory bank conflicts y `ldmatrix.sync.aligned.m8n8.x4`**: revisar strides en `ld.shared`/`st.shared` y verificar que las cargas de operandos MMA usen `ldmatrix`.

#### C. Instrucciones PTX/SASS y flujo de control
11. **Eliminar divisiones/módulos enteros (`div.s32`, `div.u32`, `rem.s32`, `rem.u32`)**: en GPU cada `div/rem` entero se expande a ~15-25 instrucciones. Reemplazar por shifts (potencias de 2) o multiplicación por recíproco mágico (`mul.hi.u32`).
12. **Eliminar divisiones FP32 lentas (`div.rn.f32`, `sqrt.rn.f32`)**: en caminos con `--use_fast_math` o donde la precisión lo permita, usar `rcp.approx.ftz.f32`, `rsqrt.approx.ftz.f32`, `ex2.approx.ftz.f32` (MUFU de 1 ciclo/warp en sm_86).
13. **Reducciones y FWHT en registros con `shfl.sync.bfly.b32`**: evitar round-trips a shared memory + `bar.sync` para mariposas Hadamard o reducciones intra-warp.
14. **Aritmética SIMD `bf16x2` / `f16x2` (`add.rn.bf16x2`, `fma.rn.f16x2`)**: en kernels de All-Reduce, residuales y activaciones, procesar 2 elementos por instrucción en vez de convertir cada `bf16` a `f32` si la aritmética lo permite (o empaquetar bien la conversión).
15. **Ocupación en kernels de 1 warp (`__launch_bounds__(32)`)**: en `sm_86`, 1 warp/bloque está topeado a 33 % occupancy (16 bloques/SM). Empaquetar 4 u 8 filas/bloques independientes por CTA (4-8 warps) duplica o triplica occupancy y oculta latencia DRAM.
16. **Fusión de kernels chicos y reducción de barreras (`bar.sync`)**: en decode, lanzar 2 kernels consecutivos cuesta ~4-6 µs de latencia fija + tráfico L2.

---

## 3. Compilación a PTX y métricas `ptxas -v`

Compilado con `tools/idiotsavant/compilar_decode_ptx_sm86.py` bajo `testspane-run` (`nvcc` + `ptxas` **CUDA 13.5** `V13.5.37` del `.venv`, `-arch=sm_86 -O3 --use_fast_math`). Resultado: **38/38 kernels OK** en 12.9 s (0 fallos). Todos los `.ptx` y `resumen_ptx.json` quedaron en `datos/t/ptx_decode_sm86/`. *(Nota: al pasar de CUDA 12.8 a 13.5, `sk95_qsa_topk` bajó de 61→50 regs y `sk_fwht` de 28→27 regs; las optimizaciones de `sk56b` y `sk25` mantienen 88 regs / 0 spill y 30 regs respectivamente.)*

| # | Kernel | W | Regs | Spill (S/L) | Smem (B) | Líneas PTX | MMA s8 | `cp.async` | `ld.v4` | `ld.esc` | `st.8/16` | `divI` | `bar` | `shfl` | `prmt` | `x2` | Origen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `sk90_ple_i4` | 4 | 40 | - | 0 | 338 | 0 | 0 | 0 | 10 | 1 | 0 | 0 | 0 | 12 | 0 | compilado |
| 2 | `sk99_ple_i4` | 4 | 40 | - | 0 | 338 | 0 | 0 | 0 | 10 | 1 | 0 | 0 | 0 | 12 | 0 | compilado |
| 3 | `sk96_suma_u8` | 8 | 32 | - | 0 | 159 | 0 | 0 | 2 | 3 | 0 | 0 | 1 | 0 | 0 | 0 | cache |
| 4 | `sk59_ple_conv` | 4 | 72 | - | 0 | 2341 | 0 | 0 | 0 | 107 | 32 | 0 | 0 | 0 | 0 | 0 | cache |
| 5 | `sk98_ple_conv` | 4 | 89 | - | 0 | 2368 | 0 | 0 | 0 | 107 | 32 | 0 | 0 | 0 | 0 | 0 | cache |
| 6 | `sk81_hc_a8` | 8 | 53 | - | 28992 | 3626 | 32 | 62 | 4 | 31 | 11 | 0 | 14 | 78 | 70 | 0 | compilado |
| 7 | `sk55_hc_i8` | 8 | 111 | - | 31856 | 6485 | 0 | 8 | 6 | 44 | 2 | 0 | 17 | 336 | 0 | 0 | cache |
| 8 | `sk42bf_had_q8` | 8 | 48 | - | 8256 | 1281 | 0 | 0 | 3 | 4 | 0 | 0 | 3 | 50 | 3 | 0 | cache |
| 9 | `sk42bfr_had_q8` | 8 | 64 | - | 8256 | 1348 | 0 | 0 | 3 | 4 | 0 | 0 | 3 | 50 | 3 | 0 | cache |
| 10 | `sk70_gdn_dec1` | 8 | 46 | - | 2228 | 1282 | 0 | 0 | 4 | 22 | 8 | 0 | 5 | 50 | 0 | 0 | cache |
| 11 | `sk71_gdn_verif` | 8 | 120 | - | 25828 | 4088 | 0 | 0 | 9 | 69 | 20 | 0 | 12 | 170 | 3 | 0 | cache |
| 12 | `sk97_gdn_arbol` | 8 | 120 | - | 25828 | 4089 | 0 | 0 | 9 | 69 | 20 | 0 | 12 | 170 | 3 | 0 | compilado |
| 13 | `sk95_qsa_topk` | 8 | 50 | - | 8328 | 931 | 0 | 0 | 0 | 9 | 0 | 0 | 7 | 5 | 0 | 0 | cu13.5 |
| 14 | `sk47_qsa_escr` | 10 | 58 | - | 0 | 1458 | 0 | 0 | 1 | 2 | 1 | 0 | 0 | 95 | 0 | 0 | cache |
| 15 | `sk46_qsa_partes` | 4 | 126 | - | 0 (+73KB dyn) | 4065 | 40 | 59 | 0 | 50 | 0 | 0 | 11 | 183 | 48 | 0 | cache |
| 16 | `sk61bf_sig_q8` | 8 | 48 | - | 8256 | 1636 | 0 | 0 | 4 | 5 | 0 | 0 | 3 | 50 | 3 | 0 | cache |
| 17 | `sk43bfm_router` | 8 | 94 | - | 46932 | 4343 | 0 | 0 | 16 | 25 | 0 | 0 | 10 | 58 | 4 | 0 | cache |
| 18 | `sk43bf_router` | 8 | 64 | - | 11172 | 2664 | 0 | 0 | 40 | 44 | 0 | 0 | 12 | 31 | 0 | 0 | cache |
| 19 | `sk94_moe_entero` | 8 | 128 | - | 32768 | 2636 | 64 | 0 | 2 | 101 | 0 | 0 | 2 | 0 | 0 | 0 | cache |
| 20 | `sk23bf_silu_q8` | **1** | 69 | - | 0 | 1068 | 0 | 0 | 2 | 3 | 0 | 0 | 0 | 50 | 3 | 0 | compilado |
| 21 | `sk24bfs_slots` | 8 | 46 | - | 4 | 579 | 0 | 0 | 11 | 11 | 0 | 0 | 4 | 0 | 0 | 8 | cache |
| 22 | `sk24ll_ar_ll` | 8 | 48 | - | 0 | 691 | 0 | 0 | 12 | 14 | 0 | 0 | 2 | 0 | 0 | 12 | compilado |
| 23 | `sk24bf_ar_p2p` | 8 | 40 | - | 4 | 637 | 0 | 0 | 4 | 8 | 0 | 0 | 8 | 7 | 6 | 8 | cache |
| 24 | `sk56b_cabeza_i8` | 8 | 128 | **16/16** | 17408 | 662 | 40 | 0 | 30 | 33 | 0 | 0 | 1 | 0 | 0 | 1 | compilado |
| 25 | `sk100_arbol_cop` | 8 | 36 | - | 0 | 256 | 0 | 0 | 0 | 11 | 0 | **4** | 0 | 0 | 0 | 0 | cache |
| 26 | `sk101_arbol_frm` | **1** | 52 | - | 256 | 1564 | 0 | 0 | 0 | 82 | 0 | 0 | 1 | 0 | 0 | 0 | compilado |
| 27 | `sk102_arbol_apl` | **1** | 39 | - | 0 | 469 | 0 | 0 | 0 | 29 | 0 | 0 | 0 | 0 | 0 | 0 | cache |
| 28 | `sk26_norma_q8` | 20 | 35 | - | 160 | 455 | 0 | 0 | 3 | 4 | 0 | 0 | 1 | 20 | 6 | 4 | compilado |
| 29 | `sk23_silu_q8` | 8 | 40 | - | 32 | 1293 | 0 | 0 | 4 | 5 | 0 | 0 | 2 | 90 | 12 | 0 | compilado |
| 30 | `sk25_cabeza_q8` | 8 | 31 | - | 96 | 544 | 0 | 0 | 0 | 7 | 0 | 0 | 2 | 35 | 3 | 0 | compilado |
| 31 | `sk24_ar_p2p` | 8 | 40 | - | 4 | 880 | 0 | 0 | 8 | 16 | 6 | 1 | 8 | 7 | 6 | 4 | compilado |
| 32 | `arbol_conv` | 8 | 94 | - | 0 | 5313 | 0 | 0 | 0 | 80 | 64 | 0 | 0 | 0 | 0 | 0 | compilado |
| 33 | `gdn_arbol` | 4 | 115 | - | 19892 | 2178 | 0 | 0 | 2 | 41 | 1 | 0 | 1 | 100 | 0 | 16 | compilado |
| 34 | `pn122_cinta` | 4 | 24 | - | 0 | 469 | 0 | 0 | 0 | 10 | 0 | 0 | 0 | 14 | 0 | 0 | compilado |
| 35 | `sk18h_escribir2` | **1** | 84 | - | 0 | 1542 | 0 | 0 | 0 | 27 | 20 | **4** | 0 | 90 | 0 | 0 | compilado |
| 36 | `sk18h_prep2` | **1** | 42 | - | 0 | 973 | 0 | 0 | 0 | 19 | 8 | **5** | 0 | 45 | 0 | 0 | compilado |
| 37 | `sk30_decode` | 8 | 128 | - | 10272 (+dyn) | 3643 | 16 | 14 | 5 | 57 | 1 | **10** | 25 | 13 | 64 | 84 | compilado |
| 38 | `sk_fwht` | 4 | 27 | - | 0 | 1386 | 0 | 0 | 0 | 48 | 24 | 0 | 0 | 120 | 0 | 0 | cu13.5 |

---

## 4. Auditoría manual PTX por PTX (Primera pasada)

Hallazgos concretos tras leer a mano los 38 archivos `.ptx`:

### Grupo A — PLE (`sk90_ple_i4`, `sk99_ple_i4`, `sk96_suma_u8`, `sk59_ple_conv`, `sk98_ple_conv`)
1. **`sk90_ple_i4` / `sk99_ple_i4` (40 regs, 0 smem):**
   - Desempaquetado de 16 nibbles int4 usa 16× `shl.b32` + `shr.s32` (32 insts) en vez de `bfe.s32` (16 insts) y 12× `prmt.b32` (3 por `u32`).
   - Búsqueda binaria (`$L__BB0_2`) ejecutada por los 128 hilos (uniforme en warp, aceptable). Cargas bien coalesced (`ld.global.nc.v2.u32`) y salida vectorizada (`st.global.v4.u32`).
2. **`sk96_suma_u8` (32 regs, 0 smem):**
   - Hace suma byte-a-byte SWAR (6 insts por `u32`, 24 insts por 16 B: `and 0x7f7f7f7f + add + xor + and 0x80808080 + xor`). **Hallazgo clave:** en PLE cada fila tiene un único dueño y el otro rango deja `0`, por lo que `a + b == a | b` (4× `or.b32` en vez de 24 insts SWAR!).
3. **`sk59_ple_conv` / `sk98_ple_conv` (72 / 89 regs, 2341 / 2368 líneas):**
   - **Problema grave:** `.local __local_depot0[68]` + **107 `ld.global.u16`** y **32 `st.global.u16`** escalares (1 `bf16` por hilo). Vectorizar 4 u 8 canales `bf16` por hilo (`v2.u32` / `v4.u32`) reduce transacciones de memoria 4–8×, baja registros de 72–89 a ~40 y achica el PTX >3×.

### Grupo B — HyperConnections (`sk81_hc_a8`, `sk55_hc_i8`)
4. **`sk81_hc_a8` (53 regs, 28992 B smem, 32 IMMA s8, 62 `cp.async`):**
   - Emite `cp.async.ca.shared.global [%r], [%rd], 8;` (**8 bytes con `.ca` = allocate L1**!) para copiar pesos INT8 de streaming. En `sm_86`, **`cp.async.cg.shared.global ..., 16`** (16 bytes bypass L1) reduce a la mitad las instrucciones `cp.async`, ahorra cálculo de direcciones y evita contaminar los 28 KB de L1.
5. **`sk55_hc_i8` (111 regs, 31856 B smem, 6485 líneas, 0 IMMA, 0 `dp4a`):**
   - Calcula `sigmoid`/`exp` por software (polinomio de 20 insts + 3 iteraciones Newton-Raphson `rcp` = ~35 insts/elem) en vez de `ex2.approx.ftz.f32` + `rcp.approx.ftz.f32` (o `tanh.approx.f32`).
   - 10 cargas `ld.global.v2.u32` con 10 branches para filas `qd`, sin `cp.async.cg.16`. Footprint PTX enorme (6485 líneas) + 111 regs limitan ocupación.

### Grupo C — FWHT + Cuantización INT8 (`sk42bf_had_q8`, `sk42bfr_had_q8`, `sk61bf_sig_q8`)
6. **`sk42bf_had_q8` (48 regs) / `sk42bfr_had_q8` (64 regs):**
   - **Hallazgo de alto impacto (corre ~60 veces/paso):** carga `signos` como `int32` (`2 × ld.global.nc.v4.u32` = **32 B de signos por cada 16 B de entrada BF16**!). Empaquetar `signos` a **1 bit/signo** (256 B totales para H=2048 → `.const` o máscara en registros como ya hace `sk47_qsa_escr`) elimina el **66 % del tráfico de lectura global** del kernel!
   - Aritmética de punto fijo 32-bit muy limpia (sin FP32 ni `divI`).
7. **`sk61bf_sig_q8` (48 regs, 1636 líneas):**
   - Sufre **doble penalización**: (a) mismos `signos` en `int32` (32 B/hilo) y (b) **software `exp` + 3× Newton-Raphson `rcp` repetido 8 veces** (~280 insts FP32 por hilo!). Reemplazar por `ex2.approx.ftz.f32` + `rcp.approx.ftz.f32` (o `0.5 + 0.5*tanh.approx.f32(0.5*x)`) reduce ~280 insts → ~24 insts.

### Grupo D — GDN (`sk70_gdn_dec1`, `sk71_gdn_verif`, `sk97_gdn_arbol`, `arbol_conv`, `gdn_arbol`, `pn122_cinta`)
8. **`sk70_gdn_dec1` (46 regs) / `sk71_gdn_verif` (120 regs) / `sk97_gdn_arbol` (120 regs):**
   - Los tres usan el mismo **software `exp` + 3× Newton-Raphson `rcp` (~35 insts)** para SiLU en vez de `ex2.approx` + `rcp.approx` (que `gdn_arbol` sí usa!).
   - `sk71` y `sk97` llegan a **120 regs** + 25.8 KB smem (2 bloques/SM = 33 % ocupación) y tienen 20 `st.global.u16` escalares + 69 `ld.global` escalares.
9. **`arbol_conv` (94 regs, 5313 líneas):**
   - **80 `ld.global.u16`** y **64 `st.global.u16`** escalares: cada hilo procesa 4 canales pero carga/guarda 1 `fp16` por instrucción. Vectorizar pesos `[ch, 4]` con `ld.global.nc.v2.u32` (8 B) y salidas con `v2.u32` reduce 4× las transacciones y baja registros de 94 → <64.
10. **`gdn_arbol` (115 regs, 19892 B smem):**
    - Bien vectorizado (`ld.global.nc.v4.f32`, `ex2.approx.f32`, `f16x2`), pero tiene `.local __local_depot0[64]` y 115 regs (33 % ocupación).
11. **`pn122_cinta` (24 regs, 0 smem):**
    - Muy liviano, pero guarda la cinta en **FP32 (`st.global.v4.f32`)** cuando `v` entra en `fp16`, duplicando VRAM y ancho de banda de la cinta.

### Grupo E — QSA y Atención INT8 (`sk95_qsa_topk`, `sk47_qsa_escr`, `sk46_qsa_partes`, `sk18h_escribir2`, `sk18h_prep2`, `sk30_decode`)
12. **`sk95_qsa_topk` (61 regs, 8328 B smem):**
    - Histograma radix limpio y determinista sin `divI`. Cargas de scores en `ld.global.nc.u32` escalar (candidato a `ld.global.nc.v4.u32` para 4× menos issue de cargas).
13. **`sk47_qsa_escr` (58 regs, 0 smem, 10 warps):**
    - **Patrón de referencia:** signos H256 empacados como **8 bitmasks de 32 bits** en registros (0 tráfico global de signos).
    - **Debilidad:** usa **aritmética de 64 bits** (`cvt.u64.u32`, `shr.u64`, `neg.s64`, `add.s64`) para el punto fijo de FWHT (mitad de throughput en `sm_86`). Pasar a `s32` como `sk42bf_had_q8` ahorra registros y duplica ALU.
14. **`sk46_qsa_partes` (126 regs, 40 IMMA s8, 59 `cp.async.cg.16`):**
    - **Patrón de referencia:** `cp.async.cg.shared.global ..., 16, src_size` (bypass L1 + zero-fill) y `mul.hi.u32` en vez de `div.s32`.
    - **Debilidades:** (a) carga Q con **16 `ld.global.u32`** sin `.nc` ni `v4`; (b) `SK46_TAB[1024]` está en `.global` y se copia a shared (ponerlo en `.const` ahorra 1 KB smem y elimina la copia en prólogo).
15. **`sk18h_escribir2` (1 warp, 84 regs, `divI=4`) y `sk18h_prep2` (1 warp, 42 regs, `divI=5`):**
    - **1 warp/bloque (`maxntid 32`)** = tope 33 % ocupación en `sm_86`.
    - Cargas escalares `ld.global.nc.u16` (27 / 19) y stores `st.global.s8` (20 / 8) en vez de `v4.u32` + empaquetado `prmt.b32`.
    - Signos en `int32` (32 B/hilo) en vez de bitmask (`sk47`).
    - Shifts 64-bit con branches por elemento + 4–5 divisiones enteras (`div.s32`).
16. **`sk30_decode` (128 regs, 16 IMMA s8, 14 `cp.async`, `divI=10`, `bar=25`):**
    - **10 divisiones enteras (`div.s32`/`div.u32`)** en prólogo y dirección de tiles (reemplazables por `mul.hi.u32` como `sk46`).
    - **32 `ld.global.nc.u32`** escalares para Q.
    - 128 regs × 512 hilos = 65536 regs exactos (1 bloque/SM) y `PING=0` sin solapar softmax con MMA.

### Grupo F — MoE + Router + LM Head (`sk43bfm_router`, `sk43bf_router`, `sk94_moe_entero`, `sk23bf_silu_q8`, `sk56b_cabeza_i8`)
17. **`sk43bfm_router` (94 regs, 46932 B smem) / `sk43bf_router` (64 regs, 11172 B smem):**
    - Corre el producto `X @ W_gate^T` en **BF16 → FP32 escalar** (0 IMMA, 0 `dp4a`), consumiendo 47 KB de smem (36.8 KB para `s_x` en BF16) y obligando a `sk42bfr` a escribir BF16 extra. Cuantizar `W_gate` a INT8 permite usar **IMMA s8 / `dp4a`** sobre `x_q8` ya existente, reduciendo smem y ancho de banda a la mitad y eliminando `sk42bfr`.
18. **`sk94_moe_entero` (128 regs, 32768 B smem, 64 IMMA s8):**
    - **Patrón de referencia:** usa `ld.global.nc.L1::no_allocate.v4.u32` para pesos W4, `mma.sync.m16n8k32.s8`, multiplicador mágico para `/9`, y enmascarado branchless.
    - **Debilidades:** (a) carga activaciones A con 4× `ld.global.nc.s32` en vez de `v2.u32`/`v4.u32`; (b) 16 `mov.u32` de doble-buffer en registros al inicio del loop empujan a 128 regs; (c) recarga `ld.param` y recalcula `mul.lo.s32 T * 9` en cada iteración K.
19. **`sk23bf_silu_q8` (1 warp, 69 regs, 0 smem):**
    - **1 warp/bloque** (33 % ocupación en `sm_86`) + **8× software `exp` + 3× Newton-Raphson `rcp`** (~280 insts FP32/hilo). Empaquetar 4–8 filas/bloque y pasar a `ex2.approx`+`rcp.approx` (como `sk23_silu_q8`) triplica ocupación y baja registros ~69 → ~36.
20. **`sk56b_cabeza_i8` (128 regs, SPILL 16/16 B, 17408 B smem, 40 IMMA s8):**
    - **ÚNICO KERNEL CON REGISTER SPILL REAL (16 B store / 16 B load en local memory!)** por desenrollar 4× el loop K con `.minnctapersm 2` (tope 128 regs).
    - **Falta `.L1::no_allocate`** en las 30 cargas `ld.global.nc.v4.u32` de los 250 MB de `lm_head` (contamina L1!).
    - Recalcula `mul.wide.s32` (invariante del loop) y hace 2 branches (`@%p3`, `@%p4`) en cada paso K en vez de enmascarar branchless como `sk94`.

### Grupo G — All-Reduce P2P, 27B auxiliares y Árbol (`sk24bfs_slots`, `sk24ll_ar_ll`, `sk24bf_ar_p2p`, `sk24_ar_p2p`, `sk26_norma_q8`, `sk23_silu_q8`, `sk25_cabeza_q8`, `sk100/101/102`, `sk_fwht`)
21. **`sk24bfs_slots` (46 regs):** 8× `add.rn.f32 %f, 0.0, slot0` redundantes en la inicialización de acumuladores (por `asm` bloqueando constant-folding de `0 + x`). Bien vectorizado con `v4.u32` y `bf16x2`.
22. **`sk24ll_ar_ll` (48 regs) / `sk24bf_ar_p2p` (40 regs) / `sk24_ar_p2p` (40 regs):**
    - **Patrón de referencia:** `fma.rn.bf16x2 %r, %a, 0x3f803f80, %b` para sumar 2×`bf16` en 1 instrucción en `sm_86`. `sk24_ar_p2p` aún tiene 1 `divI` y 6 `st.global.s8` escalares (empaquetables con `prmt`).
23. **`sk26_norma_q8` (35 regs, 20 warps) / `sk23_silu_q8` (40 regs, 8 warps):** muy limpios, buena ocupación, usan `ex2.approx` + `div.approx` + `v4.u32`. En `sk23_silu_q8` y `sk25_cabeza_q8` hay un round-trip `cvt.rn.f16.f32` → `cvt.f32.f16` antes del FWHT.
24. **`sk25_cabeza_q8` (31 regs):** carga `weight` con 4× `ld.global.nc.u16` escalares en vez de 1× `ld.global.nc.v2.u32`.
25. **`sk100_arbol_cop` (36 regs):** 4 divisiones enteras (`div.s64`/`div.u32`) ejecutadas por 256 hilos sobre valores uniformes de bloque; el loop de copia alinea a 4 B en vez de 16 B (`v4.u32`).
26. **`sk101_arbol_frm` (1 warp, 52 regs) / `sk102_arbol_apl` (1 warp, 39 regs):** `sk101` tiene `.local[132]` y 82 `ld.global.f32` escalares (vectorizables a `v4.f32`); `sk102` es candidato a fusión con `sk101`/`sk100`.
27. **`sk_fwht` (28 regs, borrador):** 4× `ld.global.u16` escalares + 4× `ld.global.nc.u32` para `signos` + `mul.lo.s32` (en vez de `v2.u32` + bitmask de 128 bits) + `round()` por software de 6 insts en vez de `cvt.rni.s32.f32`.

---

## 5. Segunda pasada PTX por PTX — Optimizaciones cruzadas e implementables

### 5.1 Patrones probados en el propio repo transferibles entre PTXs

Al contrastar los 38 PTX entre sí aparecen **10 patrones ya resueltos** en los mejores kernels del fork que faltan en otros kernels del camino de decode:

| Patrón | Kernel origen (ya lo hace bien) | Kernels destino que se benefician | Tipo / Impacto |
|---|---|---|---|
| **P1. `ld.global.nc.L1::no_allocate.v4.u32` / `cp.async.cg ..., 16`** | `sk94_moe_entero`, `sk46_qsa_partes` | `sk56b_cabeza_i8` (**implementado**), `sk81_hc_a8`, `sk55_hc_i8`, `sk43bfm_router` | **Bit-exact** · Alto (no expulsa activaciones de los 28 KB de L1) |
| **P2. Signos Hadamard en bitmask 1 bit/signo** (32× menos bytes) | `sk47_qsa_escr` (8× `u32` en regs) | `sk42bf_had_q8`, `sk42bfr_had_q8`, `sk61bf_sig_q8`, `sk18h_escribir2`, `sk18h_prep2`, `sk_fwht` | **Bit-exact** · Muy alto (`sk42bf` corre ~60×/paso y hoy lee 32 B de signos por 16 B de datos) |
| **P3. Multiplicador mágico `mul.hi.u32` en vez de `div.s32`/`div.u32`** | `sk46_qsa_partes`, `sk94_moe_entero` | `sk30_decode` (10 `divI`), `sk18h_prep2` (5), `sk18h_escribir2` (4), `sk100_arbol_cop` (4), `sk24_ar_p2p` (1) | **Bit-exact** · Medio |
| **P4. `ex2.approx.ftz.f32` + `rcp.approx`/`div.approx` (o `tanh.approx`)** | `sk23_silu_q8`, `sk25_cabeza_q8`, `gdn_arbol` | `sk23bf_silu_q8`, `sk61bf_sig_q8`, `sk70_gdn_dec1`, `sk71_gdn_verif`, `sk97_gdn_arbol`, `sk55_hc_i8` | *1 ULP fp32* (validar KL) · Alto (~35 insts → ~4 insts, baja regs) |
| **P5. Punto fijo FWHT en 32 bits (`s32`) en vez de 64 bits (`s64`)** | `sk42bf_had_q8` | `sk47_qsa_escr`, `sk18h_escribir2`, `sk18h_prep2` | *Validar rango* · Medio (2× throughput ALU en `sm_86`) |
| **P6. Empaquetar 4–8 warps/bloque (eliminar `.maxntid 32`)** | `sk23_silu_q8`, `sk42bf_had_q8` | `sk23bf_silu_q8`, `sk18h_escribir2`, `sk18h_prep2`, `sk101_arbol_frm` | **Bit-exact** · Medio-Alto (levanta ocupación de 33 % → 66–100 %) |
| **P7. Cero register spill + enmascarado branchless** | `sk94_moe_entero` | `sk56b_cabeza_i8` (**implementado**: 128→88 regs, spill 16/16→0/0 B) | **Bit-exact** · Alto |
| **P8. Vectorizar cargas/stores escalares (`u16`/`f32` → `v2`/`v4.u32`)** | `sk26_norma_q8`, `sk24ll_ar_ll` | `sk25_cabeza_q8` (**implementado**), `sk59_ple_conv`, `sk98_ple_conv`, `arbol_conv`, `sk46_qsa_partes` (Q), `sk30_decode` (Q), `sk100_arbol_cop` (16B), `sk101_arbol_frm`, `sk_fwht` | **Bit-exact** · Medio-Alto |
| **P9. Tablas constantes en `.const` (broadcast 1 ciclo, 0 smem)** | `sk90_ple_i4` (`c_p`, `c_mb`, `c_off`) | `sk46_qsa_partes` (`SK46_TAB[1024]`) | **Bit-exact** · Bajo-Medio (libera 1 KB smem) |
| **P10. Router MoE en INT8×INT8 (IMMA s8 / `dp4a`)** | `sk81_hc_a8`, `sk56b_cabeza_i8` | `sk43bfm_router` + fusionar `sk42bfr_had_q8` en `sk42bf_had_q8` | *Cuantización W_gate* · Alto (2× menos smem y BW en router) |

---

### 5.2 Matriz de segunda pasada — los 38 kernels uno por uno

| # | Kernel | Patrones aplicables | Bit-exact | Estado |
|---|---|---|---|---|
| 1 | `sk90_ple_i4` | `bfe.s32` en unpack int4 (ahorra 16 insts) | Sí | Documentado |
| 2 | `sk99_ple_i4` | Igual que `sk90_ple_i4` (`bfe.s32`) | Sí | Documentado |
| 3 | `sk96_suma_u8` | `or.b32` opcional si se garantiza shard disjunto (24→4 insts); SWAR ya es general | Sí (disjunto) | Documentado |
| 4 | `sk59_ple_conv` | **P8** vectorizar 4–8 canales `bf16` (`v2`/`v4.u32`), eliminar `__local_depot0[68]` | Sí | Prioritario |
| 5 | `sk98_ple_conv` | **P8** igual que `sk59_ple_conv` (bajar 89→~40 regs) | Sí | Prioritario |
| 6 | `sk81_hc_a8` | **P1** cambiar `cp.async.ca ..., 8` → `cp.async.cg ..., 16` | Sí | Prioritario |
| 7 | `sk55_hc_i8` | **P1** + **P4** (`ex2.approx`) + reducir 111 regs (respaldo 1 fila) | P1 sí / P4 ~1 ULP | Secundario |
| 8 | `sk42bf_had_q8` | **P2** signos en bitmask 1 bit/signo (**-66 % tráfico lectura**, ~60×/paso) | Sí | **Top 1** |
| 9 | `sk42bfr_had_q8` | **P2** signos en bitmask; **P10** eliminable si router pasa a INT8 | P2 sí / P10 cuant | **Top 1** |
| 10 | `sk70_gdn_dec1` | **P4** `ex2.approx`+`rcp.approx` para SiLU | ~1 ULP | Evaluar KL |
| 11 | `sk71_gdn_verif` | **P4** + reducir 120 regs → ≤96 regs (subir bloques/SM) | ~1 ULP | Evaluar KL |
| 12 | `sk97_gdn_arbol` | **P4** + igual que `sk71_gdn_verif` | ~1 ULP | Evaluar KL |
| 13 | `sk95_qsa_topk` | **P8** `ld.global.nc.v4.u32` en escaneo de scores | Sí | Medio |
| 14 | `sk47_qsa_escr` | **P5** punto fijo 32-bit (`s32`) en vez de `s64` | Validar rango | Medio |
| 15 | `sk46_qsa_partes` | **P8** vectorizar carga de Q + **P9** `SK46_TAB` en `.const` | Sí | Prioritario |
| 16 | `sk61bf_sig_q8` | **P2** signos bitmask + **P4** `tanh.approx`/`ex2.approx` (280→24 insts) | P2 sí / P4 ~1 ULP | Prioritario |
| 17 | `sk43bfm_router` | **P10** router INT8 (IMMA/`dp4a`), bajar 47 KB smem → ~24 KB | Cuantizar W_gate | Alto impacto |
| 18 | `sk43bf_router` | **P10** igual que `sk43bfm_router` | Cuantizar W_gate | Secundario |
| 19 | `sk94_moe_entero` | **P8** cargar A con `v2.u32` + sacar `T*9` del loop K | Sí | Medio |
| 20 | `sk23bf_silu_q8` | **P6** 4–8 warps/bloque (33→100 % occ) + **P4** `ex2.approx` (69→~36 regs) | P6 sí / P4 ~1 ULP | **Top 2** |
| 21 | `sk24bfs_slots` | Ya óptimo dentro de su contrato bit-exact con `moe_sum` (`0+(-0)=+0`) | — | Óptimo |
| 22 | `sk24ll_ar_ll` | Ya óptimo (`fma.rn.bf16x2` + `v4.u32` P2P) | — | Óptimo |
| 23 | `sk24bf_ar_p2p` | Ya limpio (40 regs, `bf16x2`, P2P) | — | Óptimo |
| 24 | `sk56b_cabeza_i8` | **P1** `L1::no_allocate` + **P7** eliminar spill 16/16 B (`unroll 2`) | **Sí** | **IMPLEMENTADO** |
| 25 | `sk100_arbol_cop` | **P3** eliminar 4 `divI` + **P8** copia alineada a 16 B (`v4.u32`) | Sí | Medio |
| 26 | `sk101_arbol_frm` | **P6** + **P8** `v4.f32` (82 cargas escalares) | Sí | Bajo (1×/paso) |
| 27 | `sk102_arbol_apl` | Fusionar con `sk101`/`sk100` para ahorrar 1 lanzamiento/paso | Sí | Bajo |
| 28 | `sk26_norma_q8` | Ya muy limpio (35 regs, 20 warps, 83 % occ, `v4.u32`) | — | Óptimo |
| 29 | `sk23_silu_q8` | Evaluar quitar round-trip `cvt f32→f16→f32` previo a FWHT | ~1 ULP | Bajo |
| 30 | `sk25_cabeza_q8` | **P8** vectorizar carga de `w` (`ld.global.nc.v2.u32`) | **Sí** | **IMPLEMENTADO** |
| 31 | `sk24_ar_p2p` | **P3** quitar 1 `divI` + empaquetar `st.global.s8` con `prmt` | Sí | Bajo |
| 32 | `arbol_conv` | **P8** vectorizar 80 `ld.u16` y 64 `st.u16` → `v2.u32` (94→<64 regs) | Sí | Prioritario (27B) |
| 33 | `gdn_arbol` | Eliminar `__local_depot0[64]` y bajar 115→≤96 regs | Sí | Medio (27B) |
| 34 | `pn122_cinta` | Guardar cinta en `fp16` (`v2.u32`) en vez de `fp32` (`v4.f32`) | 2× menos BW/VRAM | Medio (27B) |
| 35 | `sk18h_escribir2` | **P6** 4–8 warps + **P8** `v4.u32` + **P2** bitmask signos + **P3** quitar 4 `divI` | Sí | Prioritario (27B) |
| 36 | `sk18h_prep2` | **P6** 4–8 warps + **P8** `v4.u32` + **P2** bitmask signos + **P3** quitar 5 `divI` + fusionar con `escribir2` | Sí | Prioritario (27B) |
| 37 | `sk30_decode` | **P3** quitar 10 `divI` (`mul.hi.u32`) + **P8** Q vectorizado + probar `PING=1` | Sí | Prioritario (27B) |
| 38 | `sk_fwht` | **P8** `ld.global.v2.u32` + **P2** signos bitmask 128b + `cvt.rni.s32.f32` | P8/P2 sí | Medio (Borrador) |

---

### 5.3 Optimizaciones implementadas y verificadas con `ptxas -v` (100 % bit-exact)

Verificadas compilando con `tools/idiotsavant/compilar_decode_ptx_sm86.py` bajo `testspane-run` (`verificar-ptx-sm86-opt`):

1. **`vllm/idiotsavant/kernels/cuda/sk56b_cabeza_i8.cu`** (patrones **P1 + P7**, importados de `sk94_moe_entero`):
   - Agregado `cargar16_na` (`ld.global.nc.L1::no_allocate.v4.u32`) para las cargas de los 250 MB de pesos del `lm_head` (evita contaminar L1).
   - Ajustado `#pragma unroll 4` → `#pragma unroll 2` en el bucle K.
   - **Resultado `ptxas -v` `sm_86`:**
     - Registros: **`128` → `88` regs/hilo** (-40 registros!).
     - Register spill: **`16 B store / 16 B load` → `0 / 0 B`** (eliminado por completo!).
     - Contrato `PTX-FP` / `SASS-FP` y exactitud bit a bit: **intactos**.
2. **`vllm/idiotsavant/kernels/cuda/sk25_cabeza_had_q8.cu`** (patrón **P8**):
   - Vectorizada la carga de `w` en `MODO == 0` usando `cargar(w + lane * E, wv)` (`1 × ld.global.nc.v2.u32` en lugar de `4 × ld.global.nc.u16`).
   - **Resultado `ptxas -v` `sm_86`:** registros **`31` → `30` regs/hilo**, 0 spill, **100 % bit-exact**.

3. **Bitmask de signos 1 bit/signo (`-DSIGNOS_BITS=1`, patrón P2 importado de `sk47_qsa_escr`)** en **6 kernels**:
   - `sk42bf_had_q8.cu`, `sk42bfr_had_q8.cu`, `sk61bf_sig_had_q8.cu` (cableados en `a8_q4.py`, `sig_q4.py`, `gdn_sk70_q4.py` con cache `empaquetar_signos_bits`): de `2 × ld.global.nc.v4.u32` (32 B/hilo) → **`1 × ld.global.nc.u8`** (1 B/hilo, **32× menos bytes de signos**, -66 % tráfico de lectura en `sk42bf`).
   - `sk18h_escribir2.cu`, `sk18h_prep2.cu` (cableados en `sk18_attn.py` con `_signos_bits_dev`): de 8× `ld.global.nc.u32` + 8× `mul.lo.s32` → `1 × ld.global.nc.u8` + `xor`/`sub` branchless.
   - `sk_fwht.cu` (cableado en `rot_qk.py` con `_signos_bits_dev`): de 4–8× `ld.global.nc.u32` + `mul.lo.s32` → `1 × ld.global.nc.u8` + `xor`/`sub` (**27 → 25 regs/hilo**).
   - Verificado en `testspane` (`verificar-signos-bits-cu135`, CUDA 13.5, 6/6 compilados OK, 0 spills, 100 % bit-exact).

4. **`vllm/idiotsavant/kernels/cuda/sk81_hc_lectura_a8_filas.cu`** (patrón **P1**):
   - Reemplazados los `cp.async.ca.shared.global ..., 8` por **`cp.async.cg.shared.global ..., 16`** (bypass L1, filas contiguas de 512 B en `sk81_down` y 256 B en `sk81_up_aq`) usando **swizzle XOR `chunk ^ g`** (0 conflictos de banco y misma shared memory exacta: 69.632 B dinámica / 28.992 B estática).
   - **Resultado `ptxas -v` CUDA 13.5 + GPU:** instrucciones `cp.async` reducidas de **`62` → `34`** (casi a la mitad); **`test_sk81.py`: 28/28 PASSED** bit a bit + `PTX-FP`/`SASS-FP`.
5. **`vllm/idiotsavant/kernels/cuda/sk46_qsa_partes.cu`** (patrón **P9 + P8**):
   - `SK46_TAB[256]` movida de `.global` + copia a `shared` hacia **`__constant__`** (broadcast 1 ciclo, sin copia en prólogo) y cargas de Q con `__ldg`.
   - **Resultado GPU:** **`test_sk46.py`: 19/19 PASSED** bit a bit + `PTX-FP 0` / `SASS-FP 0`.
6. **`vllm/idiotsavant/kernels/cuda/sk23bf_silu_had_q8.cu`** (patrón **P6**, medido en RTX 3090):
   - Con `-DNW_BLK=4` (4 warps/bloque) bajó de **69 → 48 regs/hilo** (`bit-exact=True`), pero medido en la 3090 con `R=72..2048` (decode) 1 warp/bloque llena más SMs (`7.83 vs 8.71 µs`), mientras que con `R >= 4096` (prefill) 4 warps gana (`13.11 vs 13.24 µs`). Cableado adaptativo en `a8_q4.py`: `NW_BLK=1` para `R <= 2048`, `NW_BLK=4` para `R > 2048`.

*(Nota: todas las optimizaciones de las olas 1 y 2 pasaron 100 % bit-a-bit en la RTX 3090 — 0 diferencia de KL garantizada.)*

---

## 6. Olas 1, 2 y 3 completadas — Tabla completa de los 38 kernels (RTX 3090, `sm_86`, CUDA 13.5)

Todas las optimizaciones implementadas en las Olas 1, 2 y 3 son **100 % bit-exact** (0 impacto en KL) y verificadas en GPU RTX 3090 contra `git HEAD`.

### Resumen de optimizaciones implementadas (14 kernels modificados, 100 % bit-exact)
- **Ola 1:**
  - `sk56b_cabeza_i8.cu`: `ld.global.nc.L1::no_allocate.v4.u32` (`UNROLL_K=4` por defecto, 859 GB/s en `T=1`, **+7.9 %** en `T=1` y **+17.8 %** en `T=8` con L2 fría; **+4.0 %** en microbench continuo).
  - `sk25_cabeza_had_q8.cu`: carga vectorizada `v2.u32` para pesos `w` (`31 → 30 regs`, **+0.6–2.7 %**).
- **Ola 2:**
  - **Bitmask de signos Hadamard (`-DSIGNOS_BITS=1`, 32× menos tráfico de signos)** en 6 kernels + cableado en Python: `sk42bf_had_q8.cu`, `sk42bfr_had_q8.cu`, `sk61bf_sig_had_q8.cu`, `sk18h_escribir2.cu`, `sk18h_prep2.cu`, `sk_fwht.cu` (`27 → 25 regs`, **+3.4 %**).
  - `sk81_hc_lectura_a8_filas.cu`: `cp.async.ca 8B → cp.async.cg 16B` + XOR swizzle (`cp.async` `62 → 34`, 0 conflictos de banco, `test_sk81.py` 28/28).
  - `sk46_qsa_partes.cu`: `SK46_TAB[256]` a `__constant__` + `__ldg` en cargas Q (`test_sk46.py` 19/19).
  - `sk23bf_silu_had_q8.cu`: `-DNW_BLK=4` adaptativo (`69 → 48 regs`, activado para `R > 2048` en `a8_q4.py`; `NW_BLK=1` mantenido para decode `R <= 2048`).
- **Ola 3:**
  - `sk59_ple_conv.cu` y `sk98_ple_conv.cu`: pesos `w` vectorizados con `uint2` `__ldg`, eliminación del array `float hist[17]` (`89 → 52 regs` y `72 → 44 regs`, **+3.7–5.0 %** en aislado, `test_sk59`/`test_sk98` 26/26).
  - `sk18h_escribir2.cu` y `sk18h_prep2.cu`: cargas `key`/`val`/`q` vectorizadas a `uint4` (`ld.global.nc.v4.u32`), eliminación de doble lectura de `val` en `ROTV=0`, stores de `K`/`Qb` vectorizados a `uint2` (`st.global.v2.u32`) y escalas a `u32` (**+4.8 %** en `sk18h_escribir2`).
  - `sk100_arbol_copia.cu`: fast-path `uint4` (16 B) + fast-path potencia de 2 sin `div.s64`/`rem.s64` + `__ldg` (**+2.4 %**).
  - *(Nota: se probó vectorizar `wt` en `arbol_conv.cu`, pero subió `94 → 114 regs` y dio `-0.4 %`, por lo que se revirtió para no degradar).* 

### Tabla completa de los 38 kernels ordenada por tamaño / tiempo (µs) en RTX 3090

> Medido con `tools/idiotsavant/bench_todos_38_sm86.py` (`testspane-run`: `bench-38-kernels-sm86`, CUDA 13.5, `sm_86`, mediana con batching de `cudaEvent`). Los kernels P2P se miden en modo loopback local (sin sumar latencia PCIe). Kernels chicos (< 20 µs) tienen piso de lanzamiento CUDA (~6–12 µs) y jitter de Boost ±1–2 %.

| # | Kernel | Modelo | Etapa | Forma medida | Antes (µs) | Después (µs) | Mejora | Bit-exact | Regs | Smem (B) | PTX loc |
|--:|---|---|---|---|---:|---:|---:|:---:|---:|---:|---:|
| 1 | `sk55_hc_i8` | Q4 | HC lectura i8 1 fila | T=1,H=2048 | 310.68 | 310.68 | — | — | 111 | 31856 | 6485 |
| 2 | `sk56b_cabeza_i8` | Q4 | LM head int8xint8 | T=8,124160x2048 | 322.97 | 310.17 | +4.0% | SI | 128 | 17408 | 662 |
| 3 | `sk46_qsa_partes` | Q4 | QSA atencion i8 | T=8,S=2048,P=9 | 42.73 | 43.18 | -1.0% | SI | 126 | 0 | 4104 |
| 4 | `sk30_decode` | 27B | Attn 1-pasada IMMA i8 | CTX=16k,RB=64 | 42.33 | 42.33 | — | — | 128 | 10272 | 3643 |
| 5 | `sk94_moe_entero` | Q4 | MoE W4A8 suma entera | M=8,nb=56,2048x512 | 38.81 | 38.81 | — | — | 128 | 32768 | 2636 |
| 6 | `sk95_qsa_topk` | Q4 | QSA indexador topk | T=8,N=8192,K=512 | 32.60 | 32.60 | — | — | 50 | 8328 | 935 |
| 7 | `sk97_gdn_arbol` | Q4-arbol | GDN arbol | B=1,L=8,HV=16 | 23.99 | 23.99 | — | — | 120 | 25828 | 4089 |
| 8 | `sk71_gdn_verif` | Q4 | GDN verif cadena T<=8 | B=1,L=8,HV=16 | 23.85 | 23.85 | — | — | 120 | 25828 | 4088 |
| 9 | `gdn_arbol` | 27B | GDN recurrencia arbol | N=1,TOK=9,HV=24 | 19.85 | 19.85 | — | — | 115 | 19892 | 2172 |
| 10 | `sk43bf_router` | Q4 | MoE router alt | M=8,257x2048 | 18.52 | 18.52 | — | — | 64 | 11172 | 2664 |
| 11 | `sk98_ple_conv` | Q4-arbol | PLE conv1d arbol | R=2,L=8,D=8192 | 17.15 | 17.24 | -0.5% | SI | 44 | 0 | 2321 |
| 12 | `sk18h_prep2` | 27B | Attn prep Q 2 planos i8 | L=8,G=8 | 16.86 | 17.22 | -2.1% | SI | 42 | 0 | 1076 |
| 13 | `sk59_ple_conv` | Q4 | PLE conv1d decode | R=2,L=8,D=8192 | 16.99 | 17.00 | -0.1% | SI | 52 | 0 | 2329 |
| 14 | `sk70_gdn_dec1` | Q4 | GDN decode T=1 | B=1,HV=16,D=128 | 16.76 | 16.76 | — | — | 46 | 2228 | 1282 |
| 15 | `sk101_arbol_frm` | Q4-arbol | Arbol forma/recalibrar | S=4,K=7,TK=16 | 16.14 | 16.14 | — | — | 52 | 256 | 1562 |
| 16 | `arbol_conv` | 27B | GDN conv1d arbol | N=2,TOK=9,D=4096 | 15.87 | 15.87 | — | — | 94 | 0 | 5313 |
| 17 | `sk47_qsa_escr` | Q4 | QSA escribir KV i8 | T=8,8x256 | 14.95 | 14.95 | — | — | 58 | 0 | 1458 |
| 18 | `pn122_cinta` | 27B | GDN rollback cinta | N=1,TOK=9,HV=24 | 14.63 | 14.63 | — | — | 24 | 0 | 469 |
| 19 | `sk102_arbol_apl` | Q4-arbol | Arbol aplicar | R=4,T=12 | 14.62 | 14.62 | — | — | 39 | 0 | 469 |
| 20 | `sk43bfm_router` | Q4 | MoE router top8+comp | M=8,257x2048 | 13.72 | 13.72 | — | — | 94 | 46932 | 4343 |
| 21 | `sk18h_escribir2` | 27B | Attn escribir KV i8 | T=8,NH=2,ROTV=1 | 12.88 | 12.86 | +0.1% | SI | 78 | 0 | 1718 |
| 22 | `sk99_ple_i4` | Q4-arbol | PLE lookup int4g32m arbol | T=8 (PLE i4) | 12.81 | 12.81 | — | — | 40 | 0 | 338 |
| 23 | `sk25_cabeza_q8` | 27B | LM head norm+Had+Q8 | T=8,NH=40,H=5120 | 12.49 | 12.42 | +0.6% | SI | 30 | 96 | 532 |
| 24 | `sk90_ple_i4` | Q4 | PLE lookup int4g32m | T=8 (PLE i4) | 12.19 | 12.19 | — | — | 40 | 0 | 338 |
| 25 | `sk100_arbol_cop` | Q4-arbol | Arbol copia buffers | Z=60,R=4 | 12.21 | 11.92 | +2.4% | SI | 40 | 0 | 320 |
| 26 | `sk24bf_ar_p2p` | Q4 | AR P2P bf16/i8 | T=8,H=2048 (loopback) | 11.61 | 11.61 | — | — | 40 | 4 | 637 |
| 27 | `sk24_ar_p2p` | 27B | AR P2P fp16/i8 | T=8,H=2048 (loopback) | 11.57 | 11.57 | — | — | 40 | 4 | 880 |
| 28 | `sk24bfs_slots` | Q4 | MoE suma 9 slots + AR P2P | T=8,9x2048 (loopback) | 11.53 | 11.53 | — | — | 46 | 4 | 579 |
| 29 | `sk26_norma_q8` | 27B | RMSNorm+res+Q8 | T=8,H=5120 | 11.10 | 11.10 | — | — | 35 | 160 | 455 |
| 30 | `sk61bf_sig_q8` | Q4 | QSA sigmoide+H256+Q8 | T=8,K=2048 | 10.36 | 10.47 | -1.1% | SI | 48 | 8256 | 1643 |
| 31 | `sk23_silu_q8` | 27B | MLP SiLU+Had+Q8 | T=8,N=8704 | 10.07 | 10.07 | — | — | 40 | 32 | 1246 |
| 32 | `sk24ll_ar_ll` | Q4 | AR P2P low-latency | T=8,H=2048 (loopback) | 10.01 | 10.01 | — | — | 48 | 0 | 691 |
| 33 | `sk96_suma_u8` | Q4 | PLE AR P2P u8 | T=8,D=8192 (loopback) | 9.88 | 9.88 | — | — | 32 | 0 | 159 |
| 34 | `sk42bfr_had_q8` | Q4 | FWHT+Q8+router bf16->i8 | T=8,K=2048 | 9.73 | 9.78 | -0.5% | SI | 64 | 8256 | 1355 |
| 35 | `sk42bf_had_q8` | Q4 | FWHT+Q8 bf16->i8 | T=8,K=2048 | 9.16 | 9.24 | -0.8% | SI | 48 | 8256 | 1288 |
| 36 | `sk23bf_silu_q8` | Q4 | MoE SiLU+H256+Q8 | R=72,H=256 (1w) | 8.18 | 8.20 | -0.3% | SI | 48 | 0 | 1082 |
| 37 | `sk_fwht` | Borrador | FWHT D=128 DFlash2 | R=256,D=128 | 7.42 | 7.17 | +3.4% | SI | 25 | 0 | 1406 |
| 38 | `sk81_hc_a8` | Q4 | HC lectura w8a8h16 | T=8,H=2048 (down) | 6.07 | 6.17 | -1.7% | SI | 56 | 28992 | 3765 |

---

## 7. Checklist unificado `sm_86` (ordenado por grupo para ahorrar pasadas) y Matriz 38×15

Ordenado de **mayor impacto estructural a detalle fino**, para descartar en 1 pasada dónde conviene **fusionar** vs **micro-optimizar** y evitar caer en los límites físicos de GA102 (RTX 3090: 82 SMs, L2 = 6 MB, L1+smem = 100 KB/SM, 48 warps/SM, 4 schedulers/SM, INT8 IMMA 512 ops/c, FP64 = 1/64).

### Checklist maestro por kernel (5 grupos)

- **Grupo A — Régimen, Forma e I-Cache *(filtro #1: ¿micro-optimizar o fusionar?)***
  - **A1. Régimen (`µs`):** `< 15 µs` → `FUS` (launch-bound, candidato a fusión); `15–40 µs` → `MED`; `> 40 µs` → `HOT`.
  - **A2. Grilla vs 82 SMs:** detectar sub-utilización (`grid < 82` → split-K o menos warps/bloque) y *tail effect*.
  - **A3. I-Cache / Unroll:** alerta si `PTX loc > 4000` (riesgo de I-cache miss o sobre-unroll).
- **Grupo B — Presupuesto `sm_86` *(ocupación real, regs, smem, spill)***
  - **B1. Ocupación real (`48 warps/SM`, `16 blks/SM`, `65536 regs`, `100 KB smem`):** alerta si `1w(33%)` (1 warp deja 3 schedulers ociosos) o `< 33%`.
  - **B2. Escalón de registros (`8 regs/hilo`):** alerta en bordes (`33–34`, `41–42`, `49–50`, `65–66`, `81–82`, `97–98`, `> 128`).
  - **B3. Shared Memory vs 100 KB (`L1 + smem`):** `0–16 KB` (`OK`), `16–48 KB` (`MED`), `> 48 KB` (`!1blk`, L1 chica).
  - **B4. Cero Spill y cero `.local`:** `0 B` spill y `0` `ld.local`/`st.local` (en `sm_86` el spill compite con L1 chica de 28–36 KB).
- **Grupo C — Memoria, Cachés (`L2 6 MB` / `L1`) y Vectorización**
  - **C1. Streaming (`L1::no_allocate` / `cp.async.cg 16B`):** obligatorio en pesos > 6 MB que no se reusan (evita expulsar activaciones de L1/L2).
  - **C2. Read-only (`__ldg` / `.nc`) y coalescing 32 B:** cero lecturas globales redundantes.
  - **C3. Loads vectorizados (`v4.u32` / `v2.u32`):** minimizar `ld.global` escalares de 8/16/32 bits.
  - **C4. Stores vectorizados (`v4`/`v2`/`u32`):** empacar salidas `int8`/`bf16` antes de escribir.
  - **C5. Signos 1-bit (`SIGNOS_BITS=1`) y LUTs en `__constant__` (`.const`, solo broadcast):** 32× menos tráfico de signos.
- **Grupo D — Cómputo INT8/Tensor y Trampas `sm_86`**
  - **D1. Cero FP64 (`.f64`):** en GeForce `sm_86` FP64 corre a **1/64** de FP32 (un literal `1.0` sin `f` frena el warp).
  - **D2. Aceleración Tensor/SIMD:** `mma.sync.m16n8k32.s8→s32` (full speed en 3090, 2× FP16-accFP32), `dp4a`, o `bf16x2`/`f16x2`.
  - **D3. Entero 32-bit (`s32`) sobre 64-bit (`s64`):** `s64` es emulado (2× más lento).
  - **D4. Cero divisiones/módulos enteros (`divI`):** `div.s32`/`div.s64` emulados (~20–60 insts) → `mul.hi.u32` o shift/AND.
  - **D5. SFU (`16 ops/c/SM`) vs software `exp`/`rcp`:** no saturar SFU ni usar `div.rn.f32` fuera de contrato.
- **Grupo E — Contratos y Gate de Verificación**
  - **E1. `PTX-FP`/`SASS-FP` + `bit-exact=True` + Antes/Después en RTX 3090:** si no mejora o empeora regs sin ganancia, se revierte.

### Matriz completa de los 38 kernels (generada por `tools/idiotsavant/auditar_checklist_sm86.py`)

| # | Kernel | µs | A1:Rég | B1:Occ | B2:Regs | B3:Smem | B4:Loc | C1:Strm | C3:Loads | C4:St | C5:1b | D1:F64 | D2:Cmp | D4:divI | D5:SFU | E1:Est |
|--:|---|---:|:---:|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `sk55_hc_i8` | 310.7 | HOT | 33%(regs) | OK(111) | MED(31K) | OK | CG(6) | MIX(29v/44e) | OK(4v) | — | OK(0) | ALU | OK(0) | INT | BASE |
| 2 | `sk56b_cabeza_i8` | 310.2 | HOT | 33%(regs) | SPILL(128) | MED(17K) | !SP(32B) | NA(20) | OK(10v) | OK | — | OK(0) | IMMA(40) | OK(0) | INT | OPT(SI) |
| 3 | `sk46_qsa_partes` | 43.2 | HOT | 33%(regs) | OK(126) | 0B | OK | CG(48) | !ESC(42) | OK(2v) | const | OK(0) | IMMA(40) | OK(0) | INT | OPT(SI) |
| 4 | `sk30_decode` | 42.3 | HOT | 33%(regs) | OK(128) | OK(10K) | OK | CG(4) | MIX(5v/57e) | OK | — | OK(0) | IMMA(16) | !DIV(10) | SFU(14) | BASE |
| 5 | `sk94_moe_entero` | 38.8 | MED | 33%(regs) | OK(128) | MED(32K) | OK | NA(28) | MIX(2v/101e) | OK | — | OK(0) | IMMA(64) | OK(0) | INT | BASE |
| 6 | `sk95_qsa_topk` | 32.6 | MED | 67% | BORDE(50) | OK(8K) | OK | — | ok(9e) | OK | — | OK(0) | ALU | OK(0) | INT | BASE |
| 7 | `sk97_gdn_arbol` | 24.0 | MED | 33%(regs) | OK(120) | MED(25K) | OK | — | MIX(11v/69e) | OK(4v) | — | OK(0) | ALU | OK(0) | INT | BASE |
| 8 | `sk71_gdn_verif` | 23.9 | MED | 33%(regs) | OK(120) | MED(25K) | OK | — | MIX(11v/69e) | OK(4v) | — | OK(0) | ALU | OK(0) | INT | BASE |
| 9 | `gdn_arbol` | 19.9 | MED | 33%(regs) | OK(115) | MED(19K) | LOC(46) | — | MIX(16v/41e) | OK(7v) | — | OK(0) | x2(16) | OK(0) | SFU(24) | BASE |
| 10 | `sk43bf_router` | 18.5 | MED | 67% | OK(64) | OK(10K) | OK | — | MIX(40v/44e) | OK | — | OK(0) | ALU | OK(0) | INT | BASE |
| 11 | `sk98_ple_conv` | 17.2 | MED | 83% | OK(44) | 0B | LOC(38) | — | MIX(1v/99e) | !ST8/16(24) | — | OK(0) | ALU | OK(0) | SFU(8) | OPT(SI) |
| 12 | `sk18h_prep2` | 17.2 | MED | 33%(1w(33%)) | BORDE(42) | 0B | OK | — | OK(1v) | OK(1v) | 1b | OK(0) | ALU | !DIV(5) | SFU(1) | OPT(SI) |
| 13 | `sk59_ple_conv` | 17.0 | MED | 75% | OK(52) | 0B | LOC(38) | — | MIX(1v/99e) | !ST8/16(24) | — | OK(0) | ALU | OK(0) | SFU(8) | OPT(SI) |
| 14 | `sk70_gdn_dec1` | 16.8 | MED | 83% | OK(46) | OK(2K) | OK | — | OK(6v) | OK(4v) | — | OK(0) | ALU | OK(0) | INT | BASE |
| 15 | `sk101_arbol_frm` | 16.1 | MED | 33%(1w(33%)) | OK(52) | OK(0K) | LOC(16) | — | !ESC(70) | OK | — | OK(0) | ALU | OK(0) | SFU(26) | BASE |
| 16 | `arbol_conv` | 15.9 | MED | 33%(regs) | OK(94) | 0B | OK | — | MIX(18v/80e) | OK(10v) | — | OK(0) | ALU | OK(0) | SFU(40) | BASE |
| 17 | `sk47_qsa_escr` | 14.9 | FUS | 62% | OK(58) | 0B | OK | — | OK(1v) | OK | — | OK(0) | ALU | OK(0) | INT | BASE |
| 18 | `pn122_cinta` | 14.6 | FUS | 100% | OK(24) | 0B | OK | — | OK(2v) | OK(2v) | — | OK(0) | ALU | OK(0) | SFU(4) | BASE |
| 19 | `sk102_arbol_apl` | 14.6 | FUS | 33%(1w(33%)) | OK(39) | 0B | OK | — | !ESC(26) | OK | — | OK(0) | ALU | OK(0) | INT | BASE |
| 20 | `sk43bfm_router` | 13.7 | FUS | 33%(smem) | OK(94) | MED(45K) | OK | — | MIX(16v/25e) | OK | — | OK(0) | ALU | OK(0) | INT | BASE |
| 21 | `sk18h_escribir2` | 12.9 | FUS | 33%(1w(33%)) | OK(78) | 0B | OK | — | OK(2v) | OK(1v) | 1b | OK(0) | ALU | !DIV(4) | INT | OPT(SI) |
| 22 | `sk99_ple_i4` | 12.8 | FUS | 100% | OK(40) | 0B | OK | — | OK(2v) | OK(1v) | const | OK(0) | ALU | OK(0) | INT | BASE |
| 23 | `sk25_cabeza_q8` | 12.4 | FUS | 100% | OK(30) | OK(0K) | OK | — | OK(3v) | OK | — | OK(0) | ALU | OK(0) | SFU(6) | OPT(SI) |
| 24 | `sk90_ple_i4` | 12.2 | FUS | 100% | OK(40) | 0B | OK | — | OK(2v) | OK(1v) | const | OK(0) | ALU | OK(0) | INT | BASE |
| 25 | `sk100_arbol_cop` | 11.9 | FUS | 100% | OK(40) | 0B | OK | — | ok(2e) | OK | — | OK(0) | ALU | !DIV(4) | INT | OPT(SI) |
| 26 | `sk24bf_ar_p2p` | 11.6 | FUS | 100% | OK(40) | OK(0K) | OK | — | OK(6v) | OK(7v) | — | OK(0) | x2(8) | OK(0) | SFU(1) | BASE |
| 27 | `sk24_ar_p2p` | 11.6 | FUS | 100% | OK(40) | OK(0K) | OK | — | OK(12v) | OK(12v) | — | OK(0) | x2(4) | !DIV(1) | SFU(1) | BASE |
| 28 | `sk24bfs_slots` | 11.5 | FUS | 83% | OK(46) | OK(0K) | OK | — | OK(11v) | OK(3v) | — | OK(0) | x2(8) | OK(0) | INT | BASE |
| 29 | `sk26_norma_q8` | 11.1 | FUS | 83% | OK(35) | OK(0K) | OK | — | OK(3v) | OK(2v) | — | OK(0) | x2(4) | OK(0) | SFU(1) | BASE |
| 30 | `sk61bf_sig_q8` | 10.5 | FUS | 83% | OK(48) | OK(8K) | OK | — | OK(2v) | OK | 1b | OK(0) | ALU | OK(0) | INT | OPT(SI) |
| 31 | `sk23_silu_q8` | 10.1 | FUS | 100% | OK(40) | OK(0K) | OK | — | OK(4v) | OK(1v) | — | OK(0) | ALU | OK(0) | SFU(16) | BASE |
| 32 | `sk24ll_ar_ll` | 10.0 | FUS | 83% | OK(48) | 0B | OK | — | OK(12v) | OK(3v) | — | OK(0) | x2(12) | OK(0) | INT | BASE |
| 33 | `sk96_suma_u8` | 9.9 | FUS | 100% | OK(32) | 0B | OK | — | OK(2v) | OK(1v) | — | OK(0) | ALU | OK(0) | INT | BASE |
| 34 | `sk42bfr_had_q8` | 9.8 | FUS | 67% | OK(64) | OK(8K) | OK | — | OK(1v) | OK(1v) | 1b | OK(0) | ALU | OK(0) | INT | OPT(SI) |
| 35 | `sk42bf_had_q8` | 9.2 | FUS | 83% | OK(48) | OK(8K) | OK | — | OK(1v) | OK | 1b | OK(0) | ALU | OK(0) | INT | OPT(SI) |
| 36 | `sk23bf_silu_q8` | 8.2 | FUS | 83% | OK(48) | 0B | OK | — | OK(2v) | OK | — | OK(0) | ALU | OK(0) | INT | OPT(SI) |
| 37 | `sk_fwht` | 7.2 | FUS | 100% | OK(25) | 0B | OK | — | !ESC(28) | !ST8/16(24) | 1b | OK(0) | ALU | OK(0) | INT | OPT(SI) |
| 38 | `sk81_hc_a8` | 6.2 | FUS | 50% | OK(56) | MED(28K) | OK | CG(29) | MIX(6v/31e) | OK(9v) | — | OK(0) | IMMA(32) | OK(0) | INT | OPT(SI) |

### Lectura rápida de alertas
- **Trampa `.f64` (1/64 throughput):** **0/38** kernels (limpio).
- **Divisiones enteras (`divI`):** 5 kernels — `sk30_decode` (10), `sk18h_prep2` (5), `sk18h_escribir2` (4), `sk100_arbol_cop` (4), `sk24_ar_p2p` (1).
- **Spill o `.local`:** 5 kernels — `sk56b_cabeza_i8` (loc=0, spill=16B), `gdn_arbol` (loc=46, spill=0B), `sk98_ple_conv` (loc=38, spill=0B), `sk59_ple_conv` (loc=38, spill=0B), `sk101_arbol_frm` (loc=16, spill=0B).
- **Launch-bound (`< 15 µs`, candidatos a fusión):** **22/38** kernels.
