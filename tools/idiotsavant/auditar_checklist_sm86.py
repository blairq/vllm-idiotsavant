#!/usr/bin/env python3
"""Auditor automático del Checklist unificado sm_86 (RTX 3090) sobre los 38 kernels decode.

Lee:
  - datos/t/ptx_decode_sm86/*.ptx
  - datos/t/ptx_decode_sm86/resumen_ptx.json
  - datos/t/ptx_decode_sm86/bench_38.json

Calcula para los 38 kernels (ordenados por tiempo us descendente) los 5 grupos del checklist:
  A. Régimen, Forma e I-Cache (Launch-bound/Fusión vs Compute/Memory)
  B. Presupuesto sm_86 (Ocupación real 48 warps/SM, Regs, Smem vs 100KB, Spill/Local)
  C. Memoria, Cachés (L2 6MB / L1) y Vectorización (no_allocate/cg, __ldg, v4/v2, signos 1-bit)
  D. Cómputo INT8/Tensor y Trampas sm_86 (cero .f64, IMMA/bf16x2, s64, divI, SFU)
  E. Contrato y Verificación bit-exact

Guarda checklist_38_sm86.json e imprime la matriz Markdown completa.
"""
from __future__ import annotations

import json
import math
import pathlib
import re
import sys

DIR_SAL = pathlib.Path("/home/usuario/proyectos/vllm-IdiotSavant/datos/t/ptx_decode_sm86")
TABLERO_MD = pathlib.Path("/home/usuario/proyectos/vllm-IdiotSavant/vllm-idiotsavant/docs/idiotsavant/TABLERO_SM86_38_KERNELS.md")


def redondear_regs_sm86(regs: int) -> int:
    """En sm_86 los registros por warp se asignan en bloques de 256 regs (8 regs/hilo)."""
    if regs <= 0:
        return 0
    return ((regs + 7) // 8) * 8


def ocupacion_sm86(regs: int, warps: int, smem_b: int) -> tuple[int, float, str]:
    """Calcula (bloques_por_SM, ocupacion_pct, limitante) exacto para GA102 sm_86."""
    warps = max(warps, 1)
    # Limite 1: 48 warps/SM (1536 hilos/SM)
    blk_w = 48 // warps
    # Limite 2: 16 bloques/SM
    blk_max = 16
    # Limite 3: 65536 regs/SM (repartidos en 4 sub-particiones de 16384 regs)
    r_al = redondear_regs_sm86(regs)
    if r_al > 0:
        regs_por_warp = r_al * 32
        warps_por_sub = 16384 // regs_por_warp
        warps_tot_reg = warps_por_sub * 4
        blk_r = warps_tot_reg // warps
    else:
        blk_r = 16
    # Limite 4: 100 KB (102400 B) smem max por SM (99 KB por bloque)
    if smem_b > 0:
        # En sm_86 la configuracion maxima es 100 KB (102400 B)
        blk_s = 102400 // smem_b
    else:
        blk_s = 16

    blks = max(1, min(blk_w, blk_max, blk_r, blk_s))
    occ = min(100.0, (blks * warps) / 48.0 * 100.0)

    # Identificar limitante principal
    m = min(blk_w, blk_max, blk_r, blk_s)
    if warps == 1 and blk_max == m:
        lim = "1w(33%)"
    elif blk_s == m and smem_b > 0:
        lim = "smem"
    elif blk_r == m and r_al > 0:
        lim = "regs"
    elif blk_w == m:
        lim = "warps"
    else:
        lim = "blks"
    return blks, occ, lim


def analizar_ptx_detallado(ptx_path: pathlib.Path) -> dict:
    txt = ptx_path.read_text(encoding="utf-8", errors="ignore")
    lineas = txt.splitlines()
    cuerpo = [l.strip() for l in lineas if l.strip() and not l.strip().startswith(("//", "."))]
    body = "\n".join(cuerpo)

    return {
        "lineas_ptx": len(lineas),
        "fp64": len(re.findall(r"\.f64\b", body)),
        "mma_s8": len(re.findall(r"mma\.sync\..*\.s8", body)),
        "mma_otro": len(re.findall(r"mma\.sync\.", body)) - len(re.findall(r"mma\.sync\..*\.s8", body)),
        "dp4a": len(re.findall(r"\bdp4a\.", body)),
        "bf16x2": len(re.findall(r"\.bf16x2\b|\.f16x2\b", body)),
        "cp_cg": len(re.findall(r"cp\.async\.cg\.", body)),
        "cp_ca": len(re.findall(r"cp\.async\.ca\.", body)),
        "ld_na": len(re.findall(r"L1::no_allocate", body)),
        "ld_nc": len(re.findall(r"\bld\.global\.nc\b", body)),
        "ld_glob": len(re.findall(r"\bld\.global\b", body)),
        "ld_v4": len(re.findall(r"\bld\.global(?:\.\w+)*\.v4\.", body)),
        "ld_v2": len(re.findall(r"\bld\.global(?:\.\w+)*\.v2\.", body)),
        "ld_esc": len(re.findall(r"\bld\.global(?:\.\w+)*\.(?:s8|u8|b8|s16|u16|b16|s32|u32|b32|f32)\b", body)),
        "st_v4": len(re.findall(r"\bst\.global(?:\.\w+)*\.v4\.", body)),
        "st_v2": len(re.findall(r"\bst\.global(?:\.\w+)*\.v2\.", body)),
        "st_8_16": len(re.findall(r"\bst\.global(?:\.\w+)*\.(?:s8|u8|b8|s16|u16|b16)\b", body)),
        "ld_local": len(re.findall(r"\bld\.local\.", body)),
        "st_local": len(re.findall(r"\bst\.local\.", body)),
        "div_i": len(re.findall(r"\b(?:div|rem)\.[su](?:32|64)\b", body)),
        "div_f32_rn": len(re.findall(r"\bdiv\.rn\.f32\b", body)),
        "sfu": len(re.findall(r"\b(?:ex2|rcp|rsqrt|sin|cos|lg2)\.approx\.", body)),
        "const_mem": len(re.findall(r"\.const\b", txt)),
        "bra": len(re.findall(r"\bbra\b", body)),
        "mul_s64": len(re.findall(r"\bmul\.lo\.[su]64\b", body)),
    }


def evaluar_kernel(b: dict, meta: dict, d: dict) -> dict:
    kid = b["id"]
    us = b["despues_us"]
    regs = meta.get("max_regs", 0)
    spill = meta.get("max_spill_stores", 0) + meta.get("max_spill_loads", 0)
    smem = meta.get("max_smem", 0)
    warps = meta.get("warps", 8)
    defs = " ".join(meta.get("defs", []))

    blks, occ, lim = ocupacion_sm86(regs, warps, smem)

    # A1: Regimen
    if us < 15.0:
        a1 = "FUS"
    elif us < 40.0:
        a1 = "MED"
    else:
        a1 = "HOT"

    # A3: I-cache
    a3 = "WARN" if d["lineas_ptx"] > 4000 else "OK"

    # B1: Ocupacion
    if occ >= 50.0:
        b1 = f"{occ:.0f}%"
    elif occ >= 33.0:
        b1 = f"{occ:.0f}%({lim})"
    else:
        b1 = f"!{occ:.0f}%({lim})"

    # B2: Borde de regs
    r_al = redondear_regs_sm86(regs)
    borde = regs in (33, 34, 41, 42, 49, 50, 65, 66, 81, 82, 97, 98, 129)
    if spill > 0:
        b2 = f"SPILL({regs})"
    elif borde:
        b2 = f"BORDE({regs})"
    else:
        b2 = f"OK({regs})"

    # B3: Smem vs 100KB
    if smem == 0:
        b3 = "0B"
    elif smem <= 16384:
        b3 = f"OK({smem//1024}K)"
    elif smem <= 49152:
        b3 = f"MED({smem//1024}K)"
    else:
        b3 = f"!1blk({smem//1024}K)"

    # B4: Spill / Local
    if spill > 0:
        b4 = f"!SP({spill}B)"
    elif d["ld_local"] + d["st_local"] > 0:
        b4 = f"LOC({d['ld_local']+d['st_local']})"
    else:
        b4 = "OK"

    # C1: Streaming L1::no_allocate / cp.async.cg
    if d["ld_na"] > 0 and d["cp_cg"] > 0:
        c1 = "NA+CG"
    elif d["ld_na"] > 0:
        c1 = f"NA({d['ld_na']})"
    elif d["cp_cg"] > 0:
        c1 = f"CG({d['cp_cg']})"
    elif d["cp_ca"] > 0:
        c1 = f"!CA({d['cp_ca']})"
    else:
        c1 = "—"

    # C3: Vectorizacion loads
    vec_l = d["ld_v4"] + d["ld_v2"]
    if d["ld_esc"] >= 24 and vec_l == 0:
        c3 = f"!ESC({d['ld_esc']})"
    elif d["ld_esc"] >= 24:
        c3 = f"MIX({vec_l}v/{d['ld_esc']}e)"
    elif vec_l > 0:
        c3 = f"OK({vec_l}v)"
    else:
        c3 = f"ok({d['ld_esc']}e)"

    # C4: Stores escalares 8/16b
    vec_s = d["st_v4"] + d["st_v2"]
    if d["st_8_16"] >= 12 and vec_s == 0:
        c4 = f"!ST8/16({d['st_8_16']})"
    elif vec_s > 0:
        c4 = f"OK({vec_s}v)"
    else:
        c4 = "OK"

    # C5: Signos 1-bit / Const
    tags_c5 = []
    if "SIGNOS_BITS=1" in defs:
        tags_c5.append("1b")
    if d["const_mem"] > 0:
        tags_c5.append("const")
    c5 = "+".join(tags_c5) if tags_c5 else "—"

    # D1: Cero FP64 (TRAMPA sm_86!)
    d1 = "OK(0)" if d["fp64"] == 0 else f"!F64({d['fp64']})"

    # D2: Tipo de computo
    if d["mma_s8"] > 0:
        d2 = f"IMMA({d['mma_s8']})"
    elif d["dp4a"] > 0:
        d2 = f"DP4A({d['dp4a']})"
    elif d["bf16x2"] > 0:
        d2 = f"x2({d['bf16x2']})"
    else:
        d2 = "ALU"

    # D4: Divisiones enteras
    d4 = "OK(0)" if d["div_i"] == 0 else f"!DIV({d['div_i']})"

    # D5: SFU / div.rn.f32
    if d["div_f32_rn"] > 0:
        d5 = f"divRN({d['div_f32_rn']})"
    elif d["sfu"] > 0:
        d5 = f"SFU({d['sfu']})"
    else:
        d5 = "INT"

    # E1: Estado
    if b["modificado"]:
        e1 = "OPT(SI)" if b["bit_exact"] else "OPT(NO!)"
    else:
        e1 = "BASE"

    return {
        "id": kid,
        "modelo": b["modelo"],
        "etapa": b.get("etapa", ""),
        "forma": b.get("forma", ""),
        "modificado": b.get("modificado", False),
        "bit_exact": b.get("bit_exact", None),
        "antes_us": b.get("antes_us", us),
        "us": us,
        "delta_us": round(b.get("antes_us", us) - us, 2),
        "mejora_pct": b.get("mejora_pct", 0.0),
        "A1_reg": a1,
        "A3_ic": a3,
        "B1_occ": b1,
        "B2_regs": b2,
        "B3_smem": b3,
        "B4_loc": b4,
        "C1_strm": c1,
        "C3_ld": c3,
        "C4_st": c4,
        "C5_1b": c5,
        "D1_f64": d1,
        "D2_cmp": d2,
        "D4_divI": d4,
        "D5_sfu": d5,
        "E1_est": e1,
        "raw": d,
        "occ_pct": round(occ, 1),
        "blks_sm": blks,
    }


def main():
    res_ptx = {r["id"]: r for r in json.loads((DIR_SAL / "resumen_ptx.json").read_text(encoding="utf-8"))}
    bench = json.loads((DIR_SAL / "bench_38.json").read_text(encoding="utf-8"))
    kernels = bench["kernels"]

    print("@@TP pasos=auditar-38,matriz")
    print('@@TP fase=auditar-38 tope=60 detalle="Auditando 38 PTX contra checklist sm_86"')

    filas = []
    alertas_f64 = []
    alertas_div = []
    alertas_loc = []
    candidatos_fus = []

    for i, b in enumerate(kernels, 1):
        kid = b["id"]
        meta = res_ptx[kid]
        d = analizar_ptx_detallado(pathlib.Path(meta["ptx_path"]))
        ev = evaluar_kernel(b, meta, d)
        filas.append(ev)
        if d["fp64"] > 0:
            alertas_f64.append((kid, d["fp64"]))
        if d["div_i"] > 0:
            alertas_div.append((kid, d["div_i"]))
        if d["ld_local"] + d["st_local"] > 0 or meta.get("max_spill_stores", 0) > 0:
            alertas_loc.append((kid, d["ld_local"] + d["st_local"], meta.get("max_spill_stores", 0)))
        if b["despues_us"] < 15.0:
            candidatos_fus.append((kid, b["despues_us"]))
        print(f'@@TP hecho={i} total={len(kernels)} unidad=kernels detalle="{kid}: {ev["A1_reg"]} occ={ev["B1_occ"]} f64={d["fp64"]} divI={d["div_i"]}"')

    print('@@TP fase=matriz tope=30 detalle="Guardando checklist_38_sm86.json y TABLERO_SM86_38_KERNELS.md"')
    out_json = DIR_SAL / "checklist_38_sm86.json"
    out_json.write_text(json.dumps({
        "filas": filas,
        "resumen": {
            "con_fp64": alertas_f64,
            "con_divI": alertas_div,
            "con_local_o_spill": alertas_loc,
            "candidatos_fusion_lt15us": candidatos_fus,
        },
    }, indent=2), encoding="utf-8")

    n_opt = sum(1 for f in filas if f["modificado"])
    n_exact = sum(1 for f in filas if f["modificado"] and f["bit_exact"] is True)
    n_hot = sum(1 for f in filas if f["A1_reg"] == "HOT")
    n_med = sum(1 for f in filas if f["A1_reg"] == "MED")
    n_fus = sum(1 for f in filas if f["A1_reg"] == "FUS")

    md = [
        f"# Tablero Vivo de Optimización `sm_86` — {len(filas)} Kernels Decode + Fusiones (RTX 3090 / CUDA 13.5)",
        "",
        "> Generado automáticamente por `tools/idiotsavant/auditar_checklist_sm86.py` a partir de `resumen_ptx.json` + `bench_38.json`.",
        "> **Regla de oro:** toda modificación debe pasar `bit-exact=True` contra `git HEAD` y mejorar (o reducir regs/tráfico sin empeorar µs) en RTX 3090; si degrada, se revierte.",
        "",
        "## 1. Estado global",
        f"- **Kernels auditados:** `{len(filas)}/{len(filas)}` (`HOT >40µs`: **{n_hot}**, `MED 15–40µs`: **{n_med}**, `FUS <15µs`: **{n_fus}**).",
        f"- **Optimizados + Fusionados (Olas 1–4 + Fusiones 1–3):** **{n_opt}/{len(filas)}** kernels (`bit-exact=True`: **{n_exact}/{n_opt}**).",
        f"- **Alertas críticas `sm_86`:**",
        f"  - `.f64` (1/64 throughput GeForce): **{len(alertas_f64)}/{len(filas)}**.",
        f"  - `divI` entero (emulado ~20–60 insts): **{len(alertas_div)}** — " + ", ".join(f"`{k}` ({n})" for k, n in alertas_div) + ".",
        f"  - Spill o `.local`: **{len(alertas_loc)}** — " + ", ".join(f"`{k}` (loc={l}, sp={s}B)" for k, l, s in alertas_loc) + ".",
        "",
        "## 2. Matriz maestra (Benchmarks Antes vs Después + Checklist `sm_86`, ordenada por µs)",
        "",
        "| # | Kernel | Mod | Forma | Antes (µs) | Desp (µs) | Δ (µs) | Mejora | Exact | A1:Rég | B1:Occ | B2:Regs | B3:Smem | B4:Loc | C1:Strm | C3:Loads | C4:St | C5:1b | D1:F64 | D2:Cmp | D4:divI | D5:SFU | Est |",
        "|--:|---|---|---|---:|---:|---:|---:|:---:|:---:|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for idx, f in enumerate(filas, 1):
        ex_s = "SI" if f["bit_exact"] is True else ("NO" if f["bit_exact"] is False else "—")
        mej_s = f"{f['mejora_pct']:+.1f}%" if f["modificado"] else "—"
        del_s = f"{f['delta_us']:+.2f}" if f["modificado"] else "—"
        md.append(
            f"| {idx} | `{f['id']}` | {f['modelo']} | {f['forma']} | {f['antes_us']:.2f} | {f['us']:.2f} | {del_s} | {mej_s} | {ex_s} | "
            f"{f['A1_reg']} | {f['B1_occ']} | {f['B2_regs']} | {f['B3_smem']} | {f['B4_loc']} | "
            f"{f['C1_strm']} | {f['C3_ld']} | {f['C4_st']} | {f['C5_1b']} | {f['D1_f64']} | "
            f"{f['D2_cmp']} | {f['D4_divI']} | {f['D5_sfu']} | {f['E1_est']} |"
        )

    md += [
        "",
        "## 3. Historial de experimentos (KEEP / REVERT)",
        "",
        "| Ola | Kernel(s) | Cambio aplicado | Regs | Bench aislado / L2 fría | Exact | Decisión |",
        "|---|---|---|---|---|:---:|:---:|",
        "| Ola 1 | `sk56b_cabeza_i8` | `ld.global.nc.L1::no_allocate.v4.u32` (`UNROLL_K=4`) | 128 (16B sp) | `T=1`: 321.4→296.0 µs (**+7.9%**); `T=8`: 433.0→355.9 µs (**+17.8%**) | SI | **KEEP** |",
        "| Ola 1 | `sk25_cabeza_q8` | Carga vectorizada `v2.u32` para pesos `w` | 31→30 | 13.04→12.69 µs (**+2.7%**) | SI | **KEEP** |",
        "| Ola 2 | `sk42bf`, `sk42bfr`, `sk61bf`, `sk18h_*`, `sk_fwht` | Bitmask signos 1-bit (`SIGNOS_BITS=1`, 32× menos tráfico) | `sk_fwht` 27→25 | `sk_fwht` **+3.4%**; -32× tráfico signos en 60 capas | SI | **KEEP** |",
        "| Ola 2 | `sk81_hc_a8` | `cp.async.ca 8B` → `cp.async.cg 16B` + XOR swizzle | 56 (`cp` 62→34) | 0 bank conflicts; `test_sk81` 28/28 | SI | **KEEP** |",
        "| Ola 2 | `sk46_qsa_partes` | `SK46_TAB[256]` en `__constant__` + `__ldg` Q | 126 | 44.44→42.43 µs (**+4.5%** en corrida fría); `test_sk46` 19/19 | SI | **KEEP** |",
        "| Ola 2 | `sk23bf_silu_q8` | `-DNW_BLK=4` adaptativo (`R > 2048` en `a8_q4.py`) | 69→48 (4w) | `R=4096`: 13.24→13.11 µs; `R=72`: `1w` 7.83 vs `4w` 8.71 | SI | **KEEP** |",
        "| Ola 3 | `sk59_ple_conv`, `sk98_ple_conv` | Pesos `w` `uint2 __ldg` + eliminar `float hist[17]` | 89→52 / 72→44 | 17.68→16.79 µs (**+5.0%**) / 17.44→16.80 µs (**+3.7%**) | SI | **KEEP** |",
        "| Ola 3 | `sk18h_escribir2`, `sk18h_prep2` | Cargas `uint4` + stores `uint2`/`u32`, sin doble lectura `val` | 78 / 42 | `sk18h_escribir2`: 13.28→12.65 µs (**+4.8%**) | SI | **KEEP** |",
        "| Ola 3 | `sk100_arbol_cop` | Fast-path `uint4` (16B) + potencia de 2 sin `div.s64` | 40 | 12.21→11.92 µs (**+2.4%**) | SI | **KEEP** |",
        "| Ola 3 | `arbol_conv` | Vectorizar `wt` con branch `wt_vec` | 94→114 (+20!) | 16.07→16.14 µs (**-0.4%**) | SI | **REVERT** |",
        "| Ola 4 | `sk95_qsa_topk` | Histograma 3 pasadas vectorizado `uint4 __ldg` + `sts.v4` | 50→51 | `N=8k`: 32.5→31.4 µs (**+3.5%**); `N=32k`: 133.2→117.3 µs (**+12.0%**) | SI | **KEEP** |",
        "| Ola 4 | `sk46_qsa_partes` | `__ldg` en tablas `t2r`, `mqb`, `idxr`, `btr` | 126→122 (-4) | `T=8,S=2048`: 43.60→41.59 µs (**+4.6%**); `test_sk46` 19/19 | SI | **KEEP** |",
        "| Ola 4 | `sk30_decode` | `(p_cur, off_cur)` incremental para quitar `div` en loop K | 128 (+spill!) | `CTX=16k`: 38.2→56.2 µs (**-47.2%** por spill); `60k`: -3.0% | SI | **REVERT** |",
        "| Ola 4 | `gdn_arbol` | `__ldg` en `v`/`a`/`b`/`cinta` + `sts.v4` shared | 115 | 18.80→18.86 µs (**-0.3%**, neutro) | SI | **REVERT** |",
        "| Fusión 1 | `sk43bfr_had_router` (`sk42bfr`+`sk43bfm`) | FWHT 2048 directo a `s_x` (0 `xr` en global) + `q`/`esc` en bloque `r` (`T<=6`) | 122 (0 spill, 46.9K) | `M=1..4`: **23.8→16.0 µs (+32.5%, -309 µs/paso)**; `M=6`: **+12.0%** | SI | **KEEP** |",
        "| Fusión 2 | `sk100_arbol_copia_cuenta` (`sk100`+1–2×`sk102_cuenta`) | Bloques `z==Z` acumulan `cnt_forma` (hilo 9) y `cnt_cal` (hilo 10) en paralelo | 40 (0 spill, 0B) | `2→1`: **25.8→18.2 µs (+29.5%)**; `3→1`: **39.7→18.1 µs (+54.3%)** | SI | **KEEP** |",
        "| Fusión 3 | `sk46_qsa_partes_sig` (`sk46` fase 1 + `sk61bf`) | Epílogo último bloque de `sk46` hace sigmoide + H2048 + Q8 directo en `sm` | 144 (0 spill) | `T=1..8`: **48.4→41.8 µs (+13.3–13.7%, -67 µs/paso)** | SI | **KEEP** |",
        "| Ola 5 | `sk95_qsa_topk` | Pasada 2 vectorizada `uint4 __ldg` + escaneo `(eq<<16)|gt` en 1 barrera (`256→32`) | 51→40 (-11) | `N=32k`: **133.2→73.1 µs (+45.1% total, -60 µs/capa QSA)** | SI | **KEEP** |",
        "| Ola 5 | `sk71_gdn_verif`, `sk97_gdn_arbol` | Hoist `wv` fuera del loop `r` + `__ldg` en lecturas read-only | 120 (0 spill) | `B=1`: 24.3→24.0 µs (+1.3%); `lb=3` (80r) empeoró `B=8` (-10.5%) | SI | **KEEP** |",
        "| Ola 5 | `sk56b_cabeza_i8` | Eliminar 32B spill (`pb0` + stream `b[j]`, 80–127r) | 128→80/127 | `T=1`: +1.9%, pero `T=8`: **-16.5% a -39.5%** (rompe MLP; ya al 92.1% HBM) | SI | **REVERT** |",
        "| Ola 5 | `sk30_decode` | `SK30_PING=1` (anillo 3 K) en CUDA 13.5 | 176→172 (92K) | `16k`: **-4.1%**; `65k`: **-5.8%** (`PING=0 + VCG=1` es óptimo) | SI | **REVERT** |",
        "",
        "## 4. Próxima cola (ordenada por retorno esperado)",
        "",
        "### Micro-optimizaciones (completadas en `HOT`/`MED`)",
        "- ~~`sk95_qsa_topk`~~ → **HECHO (`133.2 → 73.1 µs`, +45.1% total, 40 regs)**.",
        "- ~~`sk71_gdn_verif` / `sk97_gdn_arbol`~~ → **HECHO (hoist `wv` + `__ldg`, `lb=3` descartado por `B=8` -10.5%)**.",
        "- ~~`sk30_decode` (`PING=1`)~~ → **DESCARTADO (-4.1%/-5.8%; `PING=0 + VCG=1` óptimo)**.",
        "- ~~`sk56b_cabeza_i8` (0-spill)~~ → **DESCARTADO (ya al 92.1% pico HBM; 0-spill rompe MLP en `T=8`)**.",
        "",
        "### Etapa de Fusión (ataca los kernels `FUS < 15 µs`)",
        "1. ~~**MoE Router Q4 (`sk42bfr` + `sk43bfm`)**~~ → **HECHO (`sk43bfr_had_router.cu`, `T<=6`)**: **+32.5%** (`-309 µs/paso` × 40 capas), `bit-exact=True`.",
        "2. ~~**Árbol Q4 (`sk100` + 1–2× `sk102_cuenta`)**~~ → **HECHO (`sk100_arbol_copia_cuenta`)**: **+29.5% (2→1) / +54.3% (3→1)** (`-21.6 µs/paso`), `bit-exact=True`.",
        "3. ~~**QSA Q4 (`sk46_qsa_partes` + `sk61bf_sig_had_q8`)**~~ → **HECHO (`sk46_qsa_partes_sig`, `atender_sig`)**: **+13.3–13.7%** (`-67 µs/paso` × 10 capas QSA), `bit-exact=True`.",
        "4. **Atención 27B:** `sk18h_prep2` + `sk18h_escribir2` (requiere unificar hook `do_kv_cache_update` + `forward` en vLLM).",
        "5. **GDN 27B:** `gdn_arbol` + `pn122_cinta` (48 capas/paso; requiere doble buffer `cinta` compatible con CUDA Graph).",
    ]

    TABLERO_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print('@@TP hecho=1 total=1 unidad=archivo detalle="TABLERO_SM86_38_KERNELS.md"')

    print("\n| # | Kernel | µs | A1:Rég | B1:Occ | B2:Regs | B3:Smem | B4:Loc | C1:Strm | C3:Loads | C4:St | C5:1b | D1:F64 | D2:Cmp | D4:divI | D5:SFU | E1:Est |")
    print("|--:|---|---:|:---:|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for idx, f in enumerate(filas, 1):
        print(
            f"| {idx} | `{f['id']}` | {f['us']:.1f} | {f['A1_reg']} | {f['B1_occ']} | {f['B2_regs']} | "
            f"{f['B3_smem']} | {f['B4_loc']} | {f['C1_strm']} | {f['C3_ld']} | {f['C4_st']} | "
            f"{f['C5_1b']} | {f['D1_f64']} | {f['D2_cmp']} | {f['D4_divI']} | {f['D5_sfu']} | {f['E1_est']} |"
        )

    print(f"\nRESUMEN ALERTAS sm_86:")
    print(f"  - Con .f64 (1/64 throughput!): {alertas_f64}")
    print(f"  - Con divI entero:             {alertas_div}")
    print(f"  - Con local/spill:             {alertas_loc}")
    print(f"  - Launch-bound (< 15 us):      {len(candidatos_fus)}/38 kernels")
    print('@@TP resultado="ok 38/38 kernels auditados contra checklist sm_86"')


if __name__ == "__main__":
    main()
