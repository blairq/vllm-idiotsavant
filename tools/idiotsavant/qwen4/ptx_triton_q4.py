"""PTX de los kernels Triton de borrador_muestreo_q4.py (sm_86), para leerlo y dejarlo
en el repositorio (regla de los kernels: "hay que revisar siempre el ptx y dejarlo
ahi"; la lectura va en docs/idiotsavant/qwen4/ptx/borrador_muestreo_q4.md).

Compila con ``triton.compile`` para ``GPUTarget("cuda", 86, 32)`` (sin placa) las
variantes que se sirven del recorrido propio (K=16 candidatos, 7 pasos, un warp) y,
para comparar, ``_selector_walk_kernel`` de vLLM con la misma forma; guarda cada PTX
en ``docs/idiotsavant/qwen4/ptx/borrador_muestreo_q4_<variante>_sm86.ptx`` y da
por variante: registros, derrame y shared de ``ptxas -v``, lineas del PTX e
instrucciones por operacion (las 12 mas frecuentes). Antes de escribirlo compara
cada PTX con el registrado en git (HEAD), normalizado (sin ``.loc``, ``.file``,
comentarios ni DWARF: cambian con solo correr lineas del fuente o con la carpeta del
arbol) y por cuenta de instrucciones de cada tipo: una variante ya registrada que
cambia da MAL (los kernels que ya sirven no se tocan; las variantes del borrador
vivo van en la copia ``_walk_q4_tau_kernel``). Una igual no se reescribe.

    lanzar_q4.py herramienta ptx_triton --fondo

Filas ``fila ptxt ...``; la ultima, ``fila ptx_triton ok|MAL``.
"""

import collections
import hashlib
import os
import pathlib
import re
import subprocess
import sys
import tempfile

RAIZ = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RAIZ))
DESTINO = RAIZ / "docs" / "idiotsavant" / "qwen4" / "ptx"
_INSTR = re.compile(r"^\s*(?:@!?%p\d+\s+)?([a-z][\w.:]*)\s")
PASOS, K = 7, 16

_mal: list = []


def fila(texto: str, mal: bool = False) -> None:
    if mal:
        _mal.append(texto)
    print(f"fila ptxt {texto}", flush=True)


def cuenta(texto: str) -> collections.Counter:
    c: collections.Counter = collections.Counter()
    for linea in texto.splitlines():
        linea = linea.replace("{", " ").strip()
        m = _INSTR.match(linea + " ")
        if m and not linea.startswith((".", "//", "$")) and not linea.endswith(":"):
            c[m.group(1).rstrip(";")] += 1
    return c


def _firma(fn, tipos: dict, constantes: dict) -> tuple[dict, dict]:
    firma = {}
    for n in fn.arg_names:
        firma[n] = "constexpr" if n in constantes else tipos[n]
    return firma, constantes


def _walk_tipos() -> dict:
    return {
        "scores_ptr": "*fp32", "candidate_ptr": "*i64", "sample_pos_ptr": "*i64",
        "req_state_ptr": "*i32", "temperature_ptr": "*fp32", "seeds_ptr": "*i64",
        "tokens_ptr": "*i64", "realized_scores_ptr": "*fp32", "params_ptr": "*fp32",
        "params_stride": "i32", "top_k_ptr": "*i32", "prompt_mask_ptr": "*i32",
        "prompt_mask_stride": "i32", "counts_ptr": "*i32", "counts_stride": "i32",
        "stats_ptr": "*i64", "stats_stride": "i32", "tau_ptr": "*fp32",
        "tau_stride": "i32", "minp_ptr": "*fp32",
    }


def _ptxas(ptx: str, nombre: str) -> str:
    from triton.backends.nvidia.compiler import get_ptxas

    ptxas = get_ptxas(86).path
    with tempfile.TemporaryDirectory() as d:
        src = pathlib.Path(d) / f"{nombre}.ptx"
        src.write_text(ptx)
        r = subprocess.run([ptxas, "-v", "--gpu-name=sm_86", str(src), "-o",
                            str(pathlib.Path(d) / "x.cubin")],
                           capture_output=True, text=True)
    salida = (r.stdout + r.stderr).strip()
    if r.returncode != 0:
        fila(f"{nombre}: ptxas fallo: {salida[:300]}", True)
    return " ".join(x.strip() for x in salida.splitlines() if "Used" in x
                    or "spill" in x)


def normalizar(ptx: str) -> str:
    """El PTX sin lo que no es codigo: comentarios ``//``, ``.loc`` y ``.file``
    (lineas y rutas del fuente) y las secciones ``.debug_*`` (DWARF, con las mismas
    rutas). Lo que queda: directivas, declaraciones e instrucciones."""
    out, en_debug = [], False
    for linea in ptx.splitlines():
        s = linea.split("//", 1)[0].rstrip()
        t = s.strip()
        if en_debug:
            en_debug = t != "}"
            continue
        if re.match(r"\.section\s+\.debug", t):
            en_debug = True
            continue
        if not t or t.startswith((".loc", ".file")):
            continue
        out.append(s)
    return "\n".join(out) + "\n"


def _contra_registrada(nombre: str, ruta: pathlib.Path, ptx: str) -> bool:
    """El PTX nuevo contra el registrado en git (HEAD), normalizado (``normalizar``:
    sin numeros de linea, rutas ni DWARF), y la cuenta de instrucciones por tipo.
    Una variante ya registrada que cambia es MAL: los kernels que ya sirven no se
    tocan. Devuelve si hay que escribir el PTX (nueva o distinta: la igual queda
    como esta en git)."""
    rel = ruta.relative_to(RAIZ).as_posix()
    r = subprocess.run(["git", "-C", str(RAIZ), "show", f"HEAD:{rel}"],
                       capture_output=True)
    bruto = hashlib.sha256(ptx.encode()).hexdigest()[:16]
    nuevo = hashlib.sha256(normalizar(ptx).encode()).hexdigest()[:16]
    if r.returncode != 0:
        fila(f"{nombre}: sha256 normalizado {nuevo} (bruto {bruto}), variante nueva "
             "(sin PTX registrado)")
        return True
    reg = r.stdout.decode()
    viejo = hashlib.sha256(normalizar(reg).encode()).hexdigest()[:16]
    c_nuevo, c_viejo = cuenta(ptx), cuenta(reg)
    igual = nuevo == viejo and c_nuevo == c_viejo
    dif = {op: (c_viejo.get(op, 0), c_nuevo.get(op, 0))
           for op in set(c_nuevo) | set(c_viejo) if c_nuevo[op] != c_viejo[op]}
    fila(f"{nombre}: sha256 normalizado {nuevo}, registrado {viejo}; "
         f"{sum(c_nuevo.values())} instrucciones, registradas "
         f"{sum(c_viejo.values())}: "
         + ("mismas instrucciones (difiere solo en lineas, rutas o DWARF)"
            if igual and bruto != hashlib.sha256(r.stdout).hexdigest()[:16]
            else "igual byte a byte" if igual
            else f"DISTINTO; instrucciones (registradas, nuevas) {dif}"),
         not igual)
    return not igual


def main() -> int:
    os.environ.pop("TRITON_INTERPRET", None)
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from vllm.idiotsavant import borrador_muestreo_q4 as bm
    from vllm.v1.worker.gpu.spec_decode.dflash2 import speculator as d2

    objetivo = GPUTarget("cuda", 86, 32)
    variantes = {
        # nombre: (kernel, constantes)
        "original": (d2._selector_walk_kernel,
                     {"num_steps": PASOS, "top_k": K, "BLOCK_K": K,
                      "SAMPLE_PROBABILISTIC": False, "USE_FP64": False}),
        "penal_greedy": (bm._walk_q4_kernel,
                         {"num_steps": PASOS, "top_k": K, "BLOCK_K": K, "BLOCK_S": 8,
                          "SAMPLE_PROBABILISTIC": False, "USE_FP64": False,
                          "PENALTIES": True, "FILTERS": False}),
        "penal_filtros_sorteo": (bm._walk_q4_kernel,
                                 {"num_steps": PASOS, "top_k": K, "BLOCK_K": K,
                                  "BLOCK_S": 8, "SAMPLE_PROBABILISTIC": True,
                                  "USE_FP64": False, "PENALTIES": True,
                                  "FILTERS": True}),
        # borrador vivo: la copia con la tabla tau por pedido y posicion
        "penal_filtros_sorteo_tau": (bm._walk_q4_tau_kernel,
                                     {"num_steps": PASOS, "top_k": K, "BLOCK_K": K,
                                      "BLOCK_S": 8, "SAMPLE_PROBABILISTIC": True,
                                      "USE_FP64": False, "PENALTIES": True,
                                      "FILTERS": True}),
        "tau_sin_opciones": (bm._walk_q4_tau_kernel,
                             {"num_steps": PASOS, "top_k": K, "BLOCK_K": K,
                              "BLOCK_S": 8, "SAMPLE_PROBABILISTIC": True,
                              "USE_FP64": False, "PENALTIES": False,
                              "FILTERS": False}),
        "original_sorteo": (d2._selector_walk_kernel,
                            {"num_steps": PASOS, "top_k": K, "BLOCK_K": K,
                             "SAMPLE_PROBABILISTIC": True, "USE_FP64": False}),
        "copia": (bm._copy_params_kernel, {"BLOCK": 1024}),
    }
    tipos_copia = {"rep_ptr": "*fp32", "freq_ptr": "*fp32", "pres_ptr": "*fp32",
                   "top_p_ptr": "*fp32", "min_p_ptr": "*fp32", "top_k_ptr": "*i32",
                   "params_ptr": "*fp32", "params_stride": "i32",
                   "top_k_out_ptr": "*i32", "n": "i32"}
    DESTINO.mkdir(parents=True, exist_ok=True)
    for nombre, (kernel, constantes) in variantes.items():
        tipos = tipos_copia if nombre == "copia" else _walk_tipos()
        firma, const = _firma(kernel, tipos, constantes)
        warps = 4 if nombre == "copia" else 1
        try:
            k = triton.compile(ASTSource(kernel, firma, const), target=objetivo,
                               options={"num_warps": warps})
        except Exception as e:  # noqa: BLE001
            fila(f"{nombre}: no compila: {type(e).__name__}: {e}"[:400], True)
            continue
        ptx = k.asm["ptx"]
        ruta = DESTINO / f"borrador_muestreo_q4_{nombre}_sm86.ptx"
        if _contra_registrada(nombre, ruta, ptx):
            ruta.write_text(ptx)
        c = cuenta(ptx)
        flotante = sum(v for op, v in c.items()
                       if re.match(r"(add|sub|mul|fma|div|rcp|ex2|lg2|max|min|"
                                   r"setp|selp|cvt)\.(rn\.|ftz\.|approx\.|full\.)*"
                                   r"(f32|f64)", op))
        fila(f"{nombre}: {len(ptx.splitlines())} lineas, {sum(c.values())} "
             f"instrucciones ({flotante} de punto flotante); ptxas: "
             f"{_ptxas(ptx, nombre)}; en {ruta.relative_to(RAIZ)}")
        fila(f"{nombre}: " + ", ".join(f"{op} {v}" for op, v in c.most_common(12)))
    print(f"fila ptx_triton {'MAL' if _mal else 'ok '} {len(variantes)} variantes"
          + (f"; mal: {'; '.join(_mal)}" if _mal else ""))
    return 1 if _mal else 0


if __name__ == "__main__":
    sys.exit(main())
