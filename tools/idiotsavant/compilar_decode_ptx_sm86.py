#!/usr/bin/env python3
"""Compila a PTX sm_86 todos los kernels del camino de decode de vllm-idiotsavant.

- Reutiliza el PTX ya compilado de ~/.cache/vllm/idiotsavant/ptx/ si coincide la clave
  (mismo esquema que vllm/idiotsavant/kernels/ptx_lab.py), y compila con nvcc los que falten.
- Ensambla con `ptxas -arch=sm_86 -O3 -v` para medir registros, spills y shared memory.
- Emite progreso lineal @@TP para testspane-run.
- Guarda todos los .ptx y un resumen JSON en datos/t/ptx_decode_sm86/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time

RAIZ_FORK = pathlib.Path(__file__).resolve().parents[2]
DIR_CUDA = RAIZ_FORK / "vllm" / "idiotsavant" / "kernels" / "cuda"
DIR_CACHE_PTX = pathlib.Path(os.path.expanduser("~/.cache/vllm/idiotsavant/ptx"))
DIR_SALIDA = RAIZ_FORK.parent / "datos" / "t" / "ptx_decode_sm86"

ARCH = 86
OPT = 3


def buscar_bin(nombre: str) -> str:
    # Priorizar CUDA 13 del .venv del proyecto (donde corre torch+cu130)
    venv_cu13 = RAIZ_FORK / ".venv" / "lib" / "python3.12" / "site-packages" / "nvidia" / "cu13" / "bin" / nombre
    if venv_cu13.is_file():
        return str(venv_cu13)
    p = shutil.which(nombre)
    if p:
        return p
    for cand in (
        f"/usr/local/cuda-13.0/bin/{nombre}",
        f"/usr/local/cuda/bin/{nombre}",
        f"/usr/local/cuda-12.8/bin/{nombre}",
    ):
        if os.path.isfile(cand):
            return cand
    raise FileNotFoundError(f"No se encontró {nombre} en .venv/nvidia/cu13, PATH ni /usr/local/cuda*")


# (id, archivo_cu, entrada_principal, defs, warps, modelo, etapa)
KERNELS_DECODE = [
    ("sk90_ple_i4", "sk90_ple_i4.cu", "sk90_ple_i4", [], 4, "Q4", "PLE lookup int4g32m"),
    ("sk99_ple_i4", "sk99_ple_i4.cu", "sk99_ple_i4", [], 4, "Q4-arbol", "PLE lookup int4g32m arbol"),
    ("sk96_suma_u8", "sk96_suma_u8.cu", "sk96_suma_u8", ["-DHILOS=256"], 8, "Q4", "PLE AR P2P u8"),
    ("sk59_ple_conv", "sk59_ple_conv.cu", "sk59_ple_conv", [], 4, "Q4", "PLE conv1d decode"),
    ("sk98_ple_conv", "sk98_ple_conv.cu", "sk98_ple_conv", [], 4, "Q4-arbol", "PLE conv1d arbol"),
    ("sk81_hc_a8", "sk81_hc_lectura_a8_filas.cu", "sk81_hc_lectura_a8_filas", [], 8, "Q4", "HC lectura w8a8h16"),
    ("sk55_hc_i8", "sk55_hc_lectura_i8.cu", "sk55_hc_lectura_i8", [], 8, "Q4", "HC lectura i8 1 fila"),
    ("sk42bf_had_q8", "sk42bf_had_q8.cu", "sk42bf_had_q8", ["-DSIGNOS_BITS=1"], 8, "Q4", "FWHT+Q8 bf16->i8"),
    ("sk42bfr_had_q8", "sk42bfr_had_q8.cu", "sk42bfr_had_q8", ["-DSIGNOS_BITS=1"], 8, "Q4", "FWHT+Q8+router bf16->i8"),
    ("sk70_gdn_dec1", "sk70_gdn_decode1.cu", "sk70_gdn_decode1", [], 8, "Q4", "GDN decode T=1"),
    ("sk71_gdn_verif", "sk71_gdn_verif.cu", "sk71_gdn_verif", [], 8, "Q4", "GDN verif cadena T<=8"),
    ("sk97_gdn_arbol", "sk97_gdn_arbol.cu", "sk97_gdn_arbol", [], 8, "Q4-arbol", "GDN arbol"),
    ("sk95_qsa_topk", "sk95_qsa_topk.cu", "sk95_qsa_topk", ["-DHILOS=256"], 8, "Q4", "QSA indexador topk"),
    ("sk47_qsa_escr", "sk47_qsa_escribir.cu", "sk47_qsa_escribir", [], 10, "Q4", "QSA escribir KV i8"),
    ("sk46_qsa_partes", "sk46_qsa_partes.cu", "sk46_qsa_partes", [], 4, "Q4", "QSA atencion i8"),
    ("sk61bf_sig_q8", "sk61bf_sig_had_q8.cu", "sk61bf_sig_had_q8", ["-DSIGNOS_BITS=1"], 8, "Q4", "QSA sigmoide+H256+Q8"),
    ("sk43bfm_router", "sk43bfm_router.cu", "sk43bfm_router", [], 8, "Q4", "MoE router top8+comp"),
    ("sk43bf_router", "sk43bf_router.cu", "sk43bf_router", [], 8, "Q4", "MoE router alt"),
    ("sk94_moe_entero", "sk94_moe_entero.cu", "sk94_moe_entero_gu", [], 8, "Q4", "MoE W4A8 suma entera"),
    ("sk23bf_silu_q8", "sk23bf_silu_had_q8.cu", "sk23bf", ["-DNW_BLK=4"], 4, "Q4", "MoE SiLU+H256+Q8"),
    ("sk24bfs_slots", "sk24bfs_ar_slots.cu", "sk24bfs_ar_slots", ["-DHILOS=256"], 8, "Q4", "MoE suma 9 slots + AR P2P"),
    ("sk24ll_ar_ll", "sk24ll_ar_ll.cu", "sk24ll_ar_ll_bf16", ["-DHILOS=256"], 8, "Q4", "AR P2P low-latency"),
    ("sk24bf_ar_p2p", "sk24bf_ar_p2p.cu", "sk24bf_ar", ["-DHILOS=256"], 8, "Q4", "AR P2P bf16/i8"),
    ("sk56b_cabeza_i8", "sk56b_cabeza_i8.cu", "sk56b_cabeza_i8_m1", [], 8, "Q4", "LM head int8xint8"),
    ("sk100_arbol_cop", "sk100_arbol_copia.cu", "sk100_arbol_copia", [], 8, "Q4-arbol", "Arbol copia buffers"),
    ("sk101_arbol_frm", "sk101_arbol_forma.cu", "sk101_arbol_forma", [], 1, "Q4-arbol", "Arbol forma/recalibrar"),
    ("sk102_arbol_apl", "sk102_arbol_aplicar.cu", "sk102_arbol_aplicar", [], 1, "Q4-arbol", "Arbol aplicar"),
    ("sk26_norma_q8", "sk26_norma_q8.cu", "sk26_norma_q8", ["-DSUMA=3", "-DH=5120"], 20, "27B", "RMSNorm+res+Q8"),
    ("sk23_silu_q8", "sk23_silu_had_q8.cu", "sk23_silu_had_q8", ["-DNW=8", "-DPORW=1"], 8, "27B", "MLP SiLU+Had+Q8"),
    ("sk25_cabeza_q8", "sk25_cabeza_had_q8.cu", "sk25_cabeza_had_q8", [], 8, "27B", "LM head norm+Had+Q8"),
    ("sk24_ar_p2p", "sk24_ar_p2p.cu", "sk24_ar", ["-DHILOS=256"], 8, "27B", "AR P2P fp16/i8"),
    ("arbol_conv", "arbol_conv.cu", "arbol_conv", ["-DNHILOS=256"], 8, "27B", "GDN conv1d arbol"),
    ("gdn_arbol", "gdn_arbol.cu", "gdn_arbol", [], 4, "27B", "GDN recurrencia arbol"),
    ("pn122_cinta", "pn122_cinta.cu", "pn122_cinta", ["-DNW=4"], 4, "27B", "GDN rollback cinta"),
    ("sk18h_escribir2", "sk18h_escribir2.cu", "sk18h_escribir2", ["-DROTV=1", "-DSIGNOS_BITS=1"], 1, "27B", "Attn escribir KV i8"),
    ("sk18h_prep2", "sk18h_prep2.cu", "sk18h_prep2", ["-DARBOL=1", "-DQSF=1", "-DSIGNOS_BITS=1"], 1, "27B", "Attn prep Q 2 planos i8"),
    ("sk30_decode", "sk30_decode_1pasada.cu", "sk30_decode", ["-DROTV=1"], 8, "27B", "Attn 1-pasada IMMA i8"),
    ("sk_fwht", "sk_fwht.cu", "sk_fwht_128", ["-DSIGNOS_BITS=1"], 4, "Borrador", "FWHT D=128 DFlash2"),
    # Kernels fusionados (Etapa de Fusión)
    ("sk43bfr_had_rtr", "sk43bfr_had_router.cu", "sk43bfr_had_router", [], 8, "Q4-fus", "FUS1: FWHT+Q8+router MoE"),
    ("sk100_cop_cnt", "sk100_arbol_copia.cu", "sk100_arbol_copia_cuenta", [], 8, "Q4-fus", "FUS2: Arbol copia+cuenta"),
    ("sk46_qsa_sig", "sk46_qsa_partes.cu", "sk46_qsa_partes_sig", ["-DCON_SIG=1"], 4, "Q4-fus", "FUS3: QSA attn+sig+H+Q8"),
]


def clave_ptx_lab(src: pathlib.Path, entrada: str, defs: list[str], nvcc_ver: str = "") -> str:
    texto = src.read_text(encoding="utf-8")
    for inc in re.findall(r'#include\s+"([^"]+)"', texto):
        h = src.parent / inc
        if h.is_file():
            texto += "\n//@@" + inc + "\n" + h.read_text(encoding="utf-8")
    ver_tag = f"nvcc_{nvcc_ver}|" if nvcc_ver else ""
    return hashlib.sha256(
        (texto + f"|{entrada}|sm_{ARCH}|O{OPT}|{ver_tag}" + " ".join(defs)).encode()
    ).hexdigest()[:16]


def analizar_ptx_texto(ptx: str) -> dict:
    lineas = ptx.splitlines()
    # Contar instrucciones reales (excluir comentarios y directivas)
    cuerpo = [l.strip() for l in lineas if l.strip() and not l.strip().startswith(("//", "."))]
    txt = "\n".join(cuerpo)
    return {
        "lineas_ptx": len(lineas),
        "insts_aprox": len(cuerpo),
        "entradas": re.findall(r"\.visible\s+\.entry\s+([A-Za-z0-9_]+)", ptx),
        "mma_s8": len(re.findall(r"mma\.sync\..*\.s8", txt)),
        "mma_otro": len(re.findall(r"mma\.sync\.", txt)) - len(re.findall(r"mma\.sync\..*\.s8", txt)),
        "dp4a": len(re.findall(r"\bdp4a\.", txt)),
        "cp_async": len(re.findall(r"\bcp\.async\.", txt)),
        "ldmatrix": len(re.findall(r"\bldmatrix\.", txt)),
        "ld_global_v4": len(re.findall(r"\bld\.global(?:\.\w+)*\.v4\.", txt)),
        "ld_global_v2": len(re.findall(r"\bld\.global(?:\.\w+)*\.v2\.", txt)),
        "ld_global_escalar": len(re.findall(r"\bld\.global(?:\.\w+)*\.(?:s8|u8|b8|s16|u16|b16|s32|u32|b32|f32|s64|u64|b64)\b", txt)),
        "st_global_v4": len(re.findall(r"\bst\.global(?:\.\w+)*\.v4\.", txt)),
        "st_global_8_16": len(re.findall(r"\bst\.global(?:\.\w+)*\.(?:s8|u8|b8|s16|u16|b16)\b", txt)),
        "ld_local": len(re.findall(r"\bld\.local\.", txt)),
        "st_local": len(re.findall(r"\bst\.local\.", txt)),
        "div_int": len(re.findall(r"\b(?:div|rem)\.[su](?:32|64)\b", txt)),
        "div_f32_rn": len(re.findall(r"\bdiv\.rn\.f32\b", txt)),
        "div_f32_approx": len(re.findall(r"\b(?:div\.approx|rcp\.approx)\.", txt)),
        "ex2_approx": len(re.findall(r"\bex2\.approx\.", txt)),
        "rsqrt_approx": len(re.findall(r"\brsqrt\.approx\.", txt)),
        "shfl_sync": len(re.findall(r"\bshfl\.sync\.", txt)),
        "bar_sync": len(re.findall(r"\bbar\.sync\b", txt)),
        "prmt": len(re.findall(r"\bprmt\.b32\b", txt)),
        "lop3": len(re.findall(r"\blop3\.b32\b", txt)),
        "bf16_f16x2": len(re.findall(r"\.(?:bf16x2|f16x2)\b", txt)),
        "atom": len(re.findall(r"\batom\.", txt)),
        "membar_fence": len(re.findall(r"\b(?:membar|fence)\.", txt)),
    }


def parsear_ptxas(salida: str) -> list[dict]:
    funciones = []
    cur = None
    for linea in salida.splitlines():
        m_fn = re.search(r"Compiling entry function '([^']+)'", linea)
        if m_fn:
            cur = {"funcion": m_fn.group(1), "regs": 0, "smem": 0, "cmem": 0,
                   "spill_stores": 0, "spill_loads": 0, "stack": 0}
            funciones.append(cur)
            continue
        if cur is None:
            continue
        m_sp = re.search(r"(\d+)\s+bytes stack frame,\s+(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads", linea)
        if m_sp:
            cur["stack"] = int(m_sp.group(1))
            cur["spill_stores"] = int(m_sp.group(2))
            cur["spill_loads"] = int(m_sp.group(3))
        m_rg = re.search(r"Used\s+(\d+)\s+registers", linea)
        if m_rg:
            cur["regs"] = int(m_rg.group(1))
        m_sm = re.search(r"(\d+)\s+bytes smem", linea)
        if m_sm:
            cur["smem"] = int(m_sm.group(1))
        m_cm = re.search(r"(\d+)\s+bytes cmem\[0\]", linea)
        if m_cm:
            cur["cmem"] = int(m_cm.group(1))
    return funciones


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--forzar", action="store_true", help="Recompilar aunque exista en cache")
    ap.add_argument("--salida", type=pathlib.Path, default=DIR_SALIDA)
    args = ap.parse_args()

    nvcc = buscar_bin("nvcc")
    ptxas = buscar_bin("ptxas")
    r_ver = subprocess.run([nvcc, "--version"], capture_output=True, text=True)
    m_ver = re.search(r"V([0-9]+\.[0-9]+\.[0-9]+)", r_ver.stdout + r_ver.stderr)
    nvcc_ver = m_ver.group(1) if m_ver else "unknown"
    args.salida.mkdir(parents=True, exist_ok=True)

    total = len(KERNELS_DECODE)
    print("@@TP pasos=compilar-ptx,ensamblar-ptxas,resumen", flush=True)
    print(f'@@TP fase=compilar-ptx tope=600 detalle="Compilando {total} kernels decode a PTX sm_{ARCH}"', flush=True)

    resultados = []
    fallos = 0
    en_cache = 0
    compilados = 0

    for i, (kid, archivo, entrada, defs, warps, modelo, etapa) in enumerate(KERNELS_DECODE, 1):
        src = DIR_CUDA / archivo
        out_ptx = args.salida / f"{kid}.ptx"
        if not src.is_file():
            fallos += 1
            print(f'@@TP resultado="MAL {kid}: no existe {src.name}"', flush=True)
            continue

        clave = clave_ptx_lab(src, entrada, defs, nvcc_ver=nvcc_ver)
        cache_file = DIR_CACHE_PTX / src.stem / f"{clave}.ptx"

        t0 = time.time()
        origen = "compilado"
        ptx_txt = None
        if not args.forzar and cache_file.is_file():
            ptx_txt = cache_file.read_text(encoding="utf-8")
            out_ptx.write_text(ptx_txt, encoding="utf-8")
            origen = "cache-ptx_lab"
            en_cache += 1
        elif not args.forzar and out_ptx.is_file() and out_ptx.stat().st_mtime >= src.stat().st_mtime:
            ptx_txt = out_ptx.read_text(encoding="utf-8")
            origen = "cache-local"
            en_cache += 1
        else:
            cmd = [nvcc, "-ptx", f"-arch=sm_{ARCH}", f"-O{OPT}", "--use_fast_math",
                   *defs, str(src), "-o", str(out_ptx)]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                fallos += 1
                err = (r.stderr or r.stdout).strip().splitlines()[:3]
                print(f'@@TP resultado="MAL {kid} ({archivo}): {" | ".join(err)}"', flush=True)
                print(f'@@TP hecho={i} total={total} unidad=kernels detalle="Error en {kid}"', flush=True)
                continue
            ptx_txt = out_ptx.read_text(encoding="utf-8")
            compilados += 1

        dt_nvcc = round(time.time() - t0, 2)

        # Ensamblar con ptxas -v para métricas reales sm_86
        with tempfile.TemporaryDirectory() as td:
            fc = os.path.join(td, "k.cubin")
            r2 = subprocess.run([ptxas, f"-arch=sm_{ARCH}", f"-O{OPT}", "-v", str(out_ptx), "-o", fc],
                                capture_output=True, text=True)
            if r2.returncode != 0:
                fallos += 1
                err2 = (r2.stderr or r2.stdout).strip().splitlines()[:3]
                print(f'@@TP resultado="MAL {kid} ptxas: {" | ".join(err2)}"', flush=True)
                continue
            ptxas_info = parsear_ptxas(r2.stdout + "\n" + r2.stderr)

        perfil = analizar_ptx_texto(ptx_txt)
        max_regs = max((f["regs"] for f in ptxas_info), default=0)
        max_sp_s = max((f["spill_stores"] for f in ptxas_info), default=0)
        max_sp_l = max((f["spill_loads"] for f in ptxas_info), default=0)
        max_smem = max((f["smem"] for f in ptxas_info), default=0)

        reg = {
            "id": kid,
            "archivo": archivo,
            "entrada": entrada,
            "defs": defs,
            "warps": warps,
            "modelo": modelo,
            "etapa": etapa,
            "origen": origen,
            "ptx_path": str(out_ptx),
            "dt_s": dt_nvcc,
            "max_regs": max_regs,
            "max_spill_stores": max_sp_s,
            "max_spill_loads": max_sp_l,
            "max_smem": max_smem,
            "ptxas_funcs": ptxas_info,
            "perfil": perfil,
        }
        resultados.append(reg)

        sp_tag = f" SPILL({max_sp_s}/{max_sp_l}B)" if (max_sp_s or max_sp_l) else ""
        print(
            f'@@TP hecho={i} total={total} unidad=kernels '
            f'detalle="{kid}: {max_regs} regs, smem={max_smem}B{sp_tag} ({origen})"',
            flush=True,
        )
        print(
            f'@@TP resultado="ok {kid} [{modelo}] {max_regs}r smem={max_smem}B'
            f'{sp_tag} mma8={perfil["mma_s8"]} dp4a={perfil["dp4a"]} '
            f'cp={perfil["cp_async"]} divI={perfil["div_int"]} ({origen})"',
            flush=True,
        )

    print(f'@@TP fase=resumen tope=60 detalle="Guardando resumen JSON"', flush=True)
    res_path = args.salida / "resumen_ptx.json"
    res_path.write_text(json.dumps(resultados, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f'@@TP hecho=1 total=1 unidad=archivo detalle="{res_path.name}"', flush=True)
    print(
        f'@@TP resultado="ok {len(resultados)}/{total} kernels listos '
        f'(cache={en_cache}, compilados={compilados}, fallos={fallos})"',
        flush=True,
    )
    return 1 if fallos else 0


if __name__ == "__main__":
    raise SystemExit(main())
