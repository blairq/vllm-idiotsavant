# Tablero Vivo de Optimización `sm_86` — 38 Kernels Decode (RTX 3090 / CUDA 13.5)

> Generado automáticamente por `tools/idiotsavant/auditar_checklist_sm86.py` a partir de `resumen_ptx.json` + `bench_38.json`.
> **Regla de oro:** toda modificación debe pasar `bit-exact=True` contra `git HEAD` y mejorar (o reducir regs/tráfico sin empeorar µs) en RTX 3090; si degrada, se revierte.

## 1. Estado global
- **Kernels auditados:** `38/38` (`HOT >40µs`: **5**, `MED 15–40µs`: **11**, `FUS <15µs`: **22**).
- **Optimizados (Olas 1–3):** **15/38** kernels (`bit-exact=True`: **15/15**).
- **Alertas críticas `sm_86`:**
  - `.f64` (1/64 throughput GeForce): **0/38**.
  - `divI` entero (emulado ~20–60 insts): **5** — `sk30_decode` (10), `sk18h_prep2` (5), `sk18h_escribir2` (4), `sk100_arbol_cop` (8), `sk24_ar_p2p` (1).
  - Spill o `.local`: **5** — `sk56b_cabeza_i8` (loc=0, sp=16B), `gdn_arbol` (loc=46, sp=0B), `sk98_ple_conv` (loc=38, sp=0B), `sk59_ple_conv` (loc=38, sp=0B), `sk101_arbol_frm` (loc=16, sp=0B).

## 2. Matriz maestra (Benchmarks Antes vs Después + Checklist `sm_86`, ordenada por µs)

| # | Kernel | Mod | Forma | Antes (µs) | Desp (µs) | Δ (µs) | Mejora | Exact | A1:Rég | B1:Occ | B2:Regs | B3:Smem | B4:Loc | C1:Strm | C3:Loads | C4:St | C5:1b | D1:F64 | D2:Cmp | D4:divI | D5:SFU | Est |
|--:|---|---|---|---:|---:|---:|---:|:---:|:---:|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `sk56b_cabeza_i8` | Q4 | T=8,124160x2048 | 322.05 | 323.48 | -1.43 | -0.5% | SI | HOT | 33%(regs) | SPILL(128) | MED(17K) | !SP(32B) | NA(20) | OK(10v) | OK | — | OK(0) | IMMA(40) | OK(0) | INT | OPT(SI) |
| 2 | `sk55_hc_i8` | Q4 | T=1,H=2048 | 310.68 | 310.68 | — | — | — | HOT | 33%(regs) | OK(111) | MED(31K) | OK | CG(6) | MIX(29v/44e) | OK(4v) | — | OK(0) | ALU | OK(0) | INT | BASE |
| 3 | `sk95_qsa_topk` | Q4 | T=8,N=32768,K=512 | 133.09 | 117.11 | +15.98 | +12.0% | SI | HOT | 67% | OK(51) | OK(8K) | OK | — | OK(1v) | OK | — | OK(0) | ALU | OK(0) | INT | OPT(SI) |
| 4 | `sk46_qsa_partes` | Q4 | T=8,S=2048,P=9 | 43.79 | 43.86 | -0.07 | -0.2% | SI | HOT | 33%(regs) | OK(122) | 0B | OK | CG(48) | !ESC(42) | OK(2v) | const | OK(0) | IMMA(40) | OK(0) | INT | OPT(SI) |
| 5 | `sk30_decode` | 27B | CTX=16k,RB=64 | 42.33 | 42.33 | — | — | — | HOT | 33%(regs) | OK(128) | OK(10K) | OK | CG(4) | MIX(5v/57e) | OK | — | OK(0) | IMMA(16) | !DIV(10) | SFU(14) | BASE |
| 6 | `sk94_moe_entero` | Q4 | M=8,nb=56,2048x512 | 37.67 | 37.67 | — | — | — | MED | 33%(regs) | OK(128) | MED(32K) | OK | NA(28) | MIX(2v/101e) | OK | — | OK(0) | IMMA(64) | OK(0) | INT | BASE |
| 7 | `sk97_gdn_arbol` | Q4-arbol | B=1,L=8,HV=16 | 25.06 | 25.06 | — | — | — | MED | 33%(regs) | OK(120) | MED(25K) | OK | — | MIX(11v/69e) | OK(4v) | — | OK(0) | ALU | OK(0) | INT | BASE |
| 8 | `sk71_gdn_verif` | Q4 | B=1,L=8,HV=16 | 24.87 | 24.87 | — | — | — | MED | 33%(regs) | OK(120) | MED(25K) | OK | — | MIX(11v/69e) | OK(4v) | — | OK(0) | ALU | OK(0) | INT | BASE |
| 9 | `gdn_arbol` | 27B | N=1,TOK=9,HV=24 | 19.56 | 19.56 | — | — | — | MED | 33%(regs) | OK(115) | MED(19K) | LOC(46) | — | MIX(16v/41e) | OK(7v) | — | OK(0) | x2(16) | OK(0) | SFU(24) | BASE |
| 10 | `sk98_ple_conv` | Q4-arbol | R=2,L=8,D=8192 | 17.89 | 18.00 | -0.11 | -0.6% | SI | MED | 83% | OK(44) | 0B | LOC(38) | — | MIX(1v/99e) | !ST8/16(24) | — | OK(0) | ALU | OK(0) | SFU(8) | OPT(SI) |
| 11 | `sk59_ple_conv` | Q4 | R=2,L=8,D=8192 | 16.72 | 16.69 | +0.03 | +0.1% | SI | MED | 75% | OK(52) | 0B | LOC(38) | — | MIX(1v/99e) | !ST8/16(24) | — | OK(0) | ALU | OK(0) | SFU(8) | OPT(SI) |
| 12 | `sk70_gdn_dec1` | Q4 | B=1,HV=16,D=128 | 16.63 | 16.63 | — | — | — | MED | 83% | OK(46) | OK(2K) | OK | — | OK(6v) | OK(4v) | — | OK(0) | ALU | OK(0) | INT | BASE |
| 13 | `sk18h_prep2` | 27B | L=8,G=8 | 16.73 | 16.51 | +0.22 | +1.3% | SI | MED | 33%(1w(33%)) | BORDE(42) | 0B | OK | — | OK(1v) | OK(1v) | 1b | OK(0) | ALU | !DIV(5) | SFU(1) | OPT(SI) |
| 14 | `sk43bf_router` | Q4 | M=8,257x2048 | 16.14 | 16.14 | — | — | — | MED | 67% | OK(64) | OK(10K) | OK | — | MIX(40v/44e) | OK | — | OK(0) | ALU | OK(0) | INT | BASE |
| 15 | `arbol_conv` | 27B | N=2,TOK=9,D=4096 | 16.03 | 16.03 | — | — | — | MED | 33%(regs) | OK(94) | 0B | OK | — | MIX(18v/80e) | OK(10v) | — | OK(0) | ALU | OK(0) | SFU(40) | BASE |
| 16 | `sk101_arbol_frm` | Q4-arbol | S=4,K=7,TK=16 | 16.00 | 16.00 | — | — | — | MED | 33%(1w(33%)) | OK(52) | OK(0K) | LOC(16) | — | !ESC(70) | OK | — | OK(0) | ALU | OK(0) | SFU(26) | BASE |
| 17 | `pn122_cinta` | 27B | N=1,TOK=9,HV=24 | 14.98 | 14.98 | — | — | — | FUS | 100% | OK(24) | 0B | OK | — | OK(2v) | OK(2v) | — | OK(0) | ALU | OK(0) | SFU(4) | BASE |
| 18 | `sk47_qsa_escr` | Q4 | T=8,8x256 | 14.35 | 14.35 | — | — | — | FUS | 62% | OK(58) | 0B | OK | — | OK(1v) | OK | — | OK(0) | ALU | OK(0) | INT | BASE |
| 19 | `sk102_arbol_apl` | Q4-arbol | R=4,T=12 | 14.14 | 14.14 | — | — | — | FUS | 33%(1w(33%)) | OK(39) | 0B | OK | — | !ESC(26) | OK | — | OK(0) | ALU | OK(0) | INT | BASE |
| 20 | `sk43bfm_router` | Q4 | M=8,257x2048 | 13.27 | 13.27 | — | — | — | FUS | 33%(smem) | OK(94) | MED(45K) | OK | — | MIX(16v/25e) | OK | — | OK(0) | ALU | OK(0) | INT | BASE |
| 21 | `sk18h_escribir2` | 27B | T=8,NH=2,ROTV=1 | 12.84 | 12.93 | -0.09 | -0.7% | SI | FUS | 33%(1w(33%)) | OK(78) | 0B | OK | — | OK(2v) | OK(1v) | 1b | OK(0) | ALU | !DIV(4) | INT | OPT(SI) |
| 22 | `sk99_ple_i4` | Q4-arbol | T=8 (PLE i4) | 12.61 | 12.61 | — | — | — | FUS | 100% | OK(40) | 0B | OK | — | OK(2v) | OK(1v) | const | OK(0) | ALU | OK(0) | INT | BASE |
| 23 | `sk90_ple_i4` | Q4 | T=8 (PLE i4) | 12.49 | 12.49 | — | — | — | FUS | 100% | OK(40) | 0B | OK | — | OK(2v) | OK(1v) | const | OK(0) | ALU | OK(0) | INT | BASE |
| 24 | `sk25_cabeza_q8` | 27B | T=8,NH=40,H=5120 | 12.33 | 12.40 | -0.07 | -0.6% | SI | FUS | 100% | OK(30) | OK(0K) | OK | — | OK(3v) | OK | — | OK(0) | ALU | OK(0) | SFU(6) | OPT(SI) |
| 25 | `sk100_arbol_cop` | Q4-arbol | Z=60,R=4 | 11.65 | 11.80 | -0.15 | -1.3% | SI | FUS | 100% | OK(40) | 0B | OK | — | !ESC(26) | OK | — | OK(0) | ALU | !DIV(8) | INT | OPT(SI) |
| 26 | `sk24bf_ar_p2p` | Q4 | T=8,H=2048 (loopback) | 11.62 | 11.62 | — | — | — | FUS | 100% | OK(40) | OK(0K) | OK | — | OK(6v) | OK(7v) | — | OK(0) | x2(8) | OK(0) | SFU(1) | BASE |
| 27 | `sk24_ar_p2p` | 27B | T=8,H=2048 (loopback) | 11.62 | 11.62 | — | — | — | FUS | 100% | OK(40) | OK(0K) | OK | — | OK(12v) | OK(12v) | — | OK(0) | x2(4) | !DIV(1) | SFU(1) | BASE |
| 28 | `sk24bfs_slots` | Q4 | T=8,9x2048 (loopback) | 11.15 | 11.15 | — | — | — | FUS | 83% | OK(46) | OK(0K) | OK | — | OK(11v) | OK(3v) | — | OK(0) | x2(8) | OK(0) | INT | BASE |
| 29 | `sk26_norma_q8` | 27B | T=8,H=5120 | 11.11 | 11.11 | — | — | — | FUS | 83% | OK(35) | OK(0K) | OK | — | OK(3v) | OK(2v) | — | OK(0) | x2(4) | OK(0) | SFU(1) | BASE |
| 30 | `sk61bf_sig_q8` | Q4 | T=8,K=2048 | 10.78 | 10.82 | -0.04 | -0.4% | SI | FUS | 83% | OK(48) | OK(8K) | OK | — | OK(2v) | OK | 1b | OK(0) | ALU | OK(0) | INT | OPT(SI) |
| 31 | `sk96_suma_u8` | Q4 | T=8,D=8192 (loopback) | 10.01 | 10.01 | — | — | — | FUS | 100% | OK(32) | 0B | OK | — | OK(2v) | OK(1v) | — | OK(0) | ALU | OK(0) | INT | BASE |
| 32 | `sk24ll_ar_ll` | Q4 | T=8,H=2048 (loopback) | 9.91 | 9.91 | — | — | — | FUS | 83% | OK(48) | 0B | OK | — | OK(12v) | OK(3v) | — | OK(0) | x2(12) | OK(0) | INT | BASE |
| 33 | `sk42bfr_had_q8` | Q4 | T=8,K=2048 | 9.82 | 9.80 | +0.02 | +0.1% | SI | FUS | 67% | OK(64) | OK(8K) | OK | — | OK(1v) | OK(1v) | 1b | OK(0) | ALU | OK(0) | INT | OPT(SI) |
| 34 | `sk23_silu_q8` | 27B | T=8,N=8704 | 9.78 | 9.78 | — | — | — | FUS | 100% | OK(40) | OK(0K) | OK | — | OK(4v) | OK(1v) | — | OK(0) | ALU | OK(0) | SFU(16) | BASE |
| 35 | `sk42bf_had_q8` | Q4 | T=8,K=2048 | 9.46 | 9.56 | -0.10 | -1.1% | SI | FUS | 83% | OK(48) | OK(8K) | OK | — | OK(1v) | OK | 1b | OK(0) | ALU | OK(0) | INT | OPT(SI) |
| 36 | `sk23bf_silu_q8` | Q4 | R=72,H=256 (1w) | 7.92 | 7.92 | +0.00 | +0.0% | SI | FUS | 83% | OK(48) | 0B | OK | — | OK(2v) | OK | — | OK(0) | ALU | OK(0) | INT | OPT(SI) |
| 37 | `sk_fwht` | Borrador | R=256,D=128 | 7.50 | 7.56 | -0.06 | -0.8% | SI | FUS | 100% | OK(25) | 0B | OK | — | !ESC(28) | !ST8/16(24) | 1b | OK(0) | ALU | OK(0) | INT | OPT(SI) |
| 38 | `sk81_hc_a8` | Q4 | T=8,H=2048 (down) | 6.21 | 6.31 | -0.10 | -1.6% | SI | FUS | 50% | OK(56) | MED(28K) | OK | CG(29) | MIX(6v/31e) | OK(9v) | — | OK(0) | IMMA(32) | OK(0) | INT | OPT(SI) |

## 3. Historial de experimentos (KEEP / REVERT)

| Ola | Kernel(s) | Cambio aplicado | Regs | Bench aislado / L2 fría | Exact | Decisión |
|---|---|---|---|---|:---:|:---:|
| Ola 1 | `sk56b_cabeza_i8` | `ld.global.nc.L1::no_allocate.v4.u32` (`UNROLL_K=4`) | 128 (16B sp) | `T=1`: 321.4→296.0 µs (**+7.9%**); `T=8`: 433.0→355.9 µs (**+17.8%**) | SI | **KEEP** |
| Ola 1 | `sk25_cabeza_q8` | Carga vectorizada `v2.u32` para pesos `w` | 31→30 | 13.04→12.69 µs (**+2.7%**) | SI | **KEEP** |
| Ola 2 | `sk42bf`, `sk42bfr`, `sk61bf`, `sk18h_*`, `sk_fwht` | Bitmask signos 1-bit (`SIGNOS_BITS=1`, 32× menos tráfico) | `sk_fwht` 27→25 | `sk_fwht` **+3.4%**; -32× tráfico signos en 60 capas | SI | **KEEP** |
| Ola 2 | `sk81_hc_a8` | `cp.async.ca 8B` → `cp.async.cg 16B` + XOR swizzle | 56 (`cp` 62→34) | 0 bank conflicts; `test_sk81` 28/28 | SI | **KEEP** |
| Ola 2 | `sk46_qsa_partes` | `SK46_TAB[256]` en `__constant__` + `__ldg` Q | 126 | 44.44→42.43 µs (**+4.5%** en corrida fría); `test_sk46` 19/19 | SI | **KEEP** |
| Ola 2 | `sk23bf_silu_q8` | `-DNW_BLK=4` adaptativo (`R > 2048` en `a8_q4.py`) | 69→48 (4w) | `R=4096`: 13.24→13.11 µs; `R=72`: `1w` 7.83 vs `4w` 8.71 | SI | **KEEP** |
| Ola 3 | `sk59_ple_conv`, `sk98_ple_conv` | Pesos `w` `uint2 __ldg` + eliminar `float hist[17]` | 89→52 / 72→44 | 17.68→16.79 µs (**+5.0%**) / 17.44→16.80 µs (**+3.7%**) | SI | **KEEP** |
| Ola 3 | `sk18h_escribir2`, `sk18h_prep2` | Cargas `uint4` + stores `uint2`/`u32`, sin doble lectura `val` | 78 / 42 | `sk18h_escribir2`: 13.28→12.65 µs (**+4.8%**) | SI | **KEEP** |
| Ola 3 | `sk100_arbol_cop` | Fast-path `uint4` (16B) + potencia de 2 sin `div.s64` | 40 | 12.21→11.92 µs (**+2.4%**) | SI | **KEEP** |
| Ola 3 | `arbol_conv` | Vectorizar `wt` con branch `wt_vec` | 94→114 (+20!) | 16.07→16.14 µs (**-0.4%**) | SI | **REVERT** |
| Ola 4 | `sk95_qsa_topk` | Histograma 3 pasadas vectorizado `uint4 __ldg` + `sts.v4` | 50→51 | `N=8k`: 32.5→31.4 µs (**+3.5%**); `N=32k`: 133.2→117.3 µs (**+12.0%**) | SI | **KEEP** |
| Ola 4 | `sk46_qsa_partes` | `__ldg` en tablas `t2r`, `mqb`, `idxr`, `btr` | 126→122 (-4) | `T=8,S=2048`: 43.60→41.59 µs (**+4.6%**); `test_sk46` 19/19 | SI | **KEEP** |
| Ola 4 | `sk30_decode` | `(p_cur, off_cur)` incremental para quitar `div` en loop K | 128 (+spill!) | `CTX=16k`: 38.2→56.2 µs (**-47.2%** por spill); `60k`: -3.0% | SI | **REVERT** |
| Ola 4 | `gdn_arbol` | `__ldg` en `v`/`a`/`b`/`cinta` + `sts.v4` shared | 115 | 18.80→18.86 µs (**-0.3%**, neutro) | SI | **REVERT** |
| Fusión 1 | `sk43bfr_had_router` (`sk42bfr`+`sk43bfm`) | FWHT 2048 directo a `s_x` (0 `xr` en global) + `q`/`esc` en bloque `r` (`T<=6`) | 122 (0 spill, 46.9K) | `M=1..4`: **23.8→16.0 µs (+32.5%, -309 µs/paso)**; `M=6`: **+12.0%** | SI | **KEEP** |
| Fusión 2 | `sk100_arbol_copia_cuenta` (`sk100`+1–2×`sk102_cuenta`) | Bloques `z==Z` acumulan `cnt_forma` (hilo 9) y `cnt_cal` (hilo 10) en paralelo | 40 (0 spill, 0B) | `2→1`: **25.8→18.2 µs (+29.5%)**; `3→1`: **39.7→18.1 µs (+54.3%)** | SI | **KEEP** |
| Fusión 3 | `sk46_qsa_partes_sig` (`sk46` fase 1 + `sk61bf`) | Epílogo último bloque de `sk46` hace sigmoide + H2048 + Q8 directo en `sm` | 144 (0 spill) | `T=1..8`: **48.4→41.8 µs (+13.3–13.7%, -67 µs/paso)** | SI | **KEEP** |

## 4. Próxima cola (ordenada por retorno esperado)

### Micro-optimizaciones pendientes (solo `HOT` / `MED` con alertas claras)
1. **`sk30_decode` (`42.3 µs`, `HOT`)**: probar `PING=1` (anillo 3 de K ya implementado en fuente) o liberar 4–8 regs antes de quitar `div`.
2. **`sk95_qsa_topk` (`31.4 µs` en 8k / `117.3 µs` en 32k, `MED`)**: ya +12% con `uint4`; evaluar bajar `51 → ≤48 regs` o vectorizar fase 2.
3. **`sk71_gdn_verif` / `sk97_gdn_arbol` (`24.0 µs`, `MED`)**: revisar si bajan de `120 → ≤96 regs`.

### Etapa de Fusión (ataca los 22/38 kernels `FUS < 15 µs`)
1. ~~**MoE Router Q4 (`sk42bfr` + `sk43bfm`)**~~ → **HECHO (`sk43bfr_had_router.cu`, `T<=6`)**: **+32.5%** (`-309 µs/paso` × 40 capas), `bit-exact=True`.
2. ~~**Árbol Q4 (`sk100` + 1–2× `sk102_cuenta`)**~~ → **HECHO (`sk100_arbol_copia_cuenta`)**: **+29.5% (2→1) / +54.3% (3→1)** (`-21.6 µs/paso`), `bit-exact=True`.
3. ~~**QSA Q4 (`sk46_qsa_partes` + `sk61bf_sig_had_q8`)**~~ → **HECHO (`sk46_qsa_partes_sig`, `atender_sig`)**: **+13.3–13.7%** (`-67 µs/paso` × 10 capas QSA), `bit-exact=True`.
4. **Atención 27B:** `sk18h_prep2` + `sk18h_escribir2` (requiere unificar hook `do_kv_cache_update` + `forward` en vLLM).
5. **GDN 27B:** `gdn_arbol` + `pn122_cinta` (48 capas/paso; requiere doble buffer `cinta` compatible con CUDA Graph).
