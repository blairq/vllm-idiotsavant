"""PTX y SASS del Marlin MoE de vLLM tal como corre en el Qwen4. Solo CPU, sin placa.

    lanzar_q4.py herramienta ptx_marlin_moe --fondo -- [--solo-analisis]
        [--sin-completo] [--sin-so] [--instancia "128, 1, 8, 4, false, 4, 8, false"]

El kernel de los expertos (``csrc/libtorch_stable/moe/marlin_moe_wna16``) no es
nuestro y la biblioteca instalada (``vllm/_moe_C_stable_libtorch.abi3.so``) viene del
wheel precompilado: no hay carpeta de build local. Esta herramienta no toca ninguna
fuente; deja todo en ``datos/t/ptx_marlin/``:

1. Corre el generador de vLLM (``generate_kernels.py``, una copia en ``gen/``; las
   cabeceras se leen del arbol) y arma una unidad con la UNA instancia pedida, con
   la linea ``template __global__ void Marlin<...>`` copiada tal cual del archivo
   generado ``sm80_kernel_s8_u4b8_bfloat16.cu``.
2. Compila con las opciones de CMakeLists.txt para ``_moe_C_stable_libtorch``
   (COMMON_NVCC_FLAGS de torch sin los ``__CUDA_NO_HALF*``, ``-DENABLE_FP8``,
   ``-static-global-template-stub=false``, los ``-D`` del target) y el tipo de build
   del wheel (``Release``: ``-O3 -DNDEBUG``, docker/Dockerfile). Salen: el PTX de la
   unidad generada entera para compute_80 (lo que compila el wheel: ``8.0+PTX``), el
   de la instancia sola para compute_80 y compute_86, el de compute_86 con
   ``-O2 -g`` (RelWithDebInfo, el tipo por defecto de un build local) y con
   ``-lineinfo``, y los objetos sm_80 y sm_86 con ``ptxas -v``.
3. Saca de la biblioteca instalada (``cuobjdump``) la lista de ELF y PTX, el SASS y
   el PTX de esa funcion, y los compara con lo compilado aca.
4. Analiza el PTX de compute_86: instrucciones por clase, lazos (cada salto hacia
   atras), opcodes por lazo, y por tramo de ``marlin_template.h`` (con las lineas de
   fuente de ``-lineinfo``, si su secuencia de instrucciones es la del PTX sin
   ``-lineinfo``). ``anotado_sm86.txt`` es el PTX con su numero de linea y la linea
   de fuente de cada instruccion.

Filas ``fila ptxm ...`` (las toma el panel); la ultima, ``fila ptx_marlin ok|MAL``.
"""

from __future__ import annotations

import argparse
import collections
import difflib
import hashlib
import importlib.util
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import candado_gpu  # noqa: E402

RAIZ = pathlib.Path(__file__).resolve().parents[3]
MOE = RAIZ / "csrc" / "libtorch_stable" / "moe" / "marlin_moe_wna16"
MARLIN = RAIZ / "csrc" / "libtorch_stable" / "quantization" / "marlin"
FUENTES = (
    MOE / "marlin_template.h",
    MOE / "kernel.h",
    MOE / "generate_kernels.py",
    MARLIN / "marlin.cuh",
    MARLIN / "marlin_dtypes.cuh",
    MARLIN / "dequant.h",
    MARLIN / "marlin_mma.h",
    RAIZ / "csrc" / "core" / "scalar_type.hpp",
)
# Lo que el wheel le pasa al generador (docker/Dockerfile, torch_cuda_arch_list).
ARCHS_WHEEL = "7.5,8.0,8.6,8.9,9.0,10.0,11.0,12.0"
GENERADO = "sm80_kernel_s8_u4b8_bfloat16.cu"
TIPOS = "vllm::kS8.id(), vllm::kU4B8.id(), vllm::kBFloat16.id(), vllm::kBFloat16.id()"
# Los ids que muestra el perfil (kernels.tsv) para esos cuatro tipos.
IDS = "1125899906909952l, 1125899907892224l, 1125899906909960l, 1125899906909960l"
INSTANCIA = "128, 1, 8, 4, false, 4, 8, false"
CUDA_BIN = ("/usr/local/cuda/bin", "/usr/local/cuda-13.0/bin")
TIPOS_FP = {"f16", "f32", "f64", "f16x2", "bf16", "bf16x2"}
ETIQUETAS = {
    "marlin_template.h": "t",
    "marlin.cuh": "c",
    "dequant.h": "d",
    "marlin_mma.h": "m",
    "marlin_dtypes.cuh": "y",
}
# Tramos de marlin_template.h (lineas del fuente, las dos inclusive).
TRAMOS = (
    ("barreras (funciones)", 184, 231),
    ("prologo y particion", 284, 463),
    ("leer bloque MoE", 466, 534),
    ("experto siguiente", 538, 562),
    ("init_slice", 566, 663),
    ("indices y punteros", 665, 923),
    ("acumuladores a cero", 926, 930),
    ("traer a shared (cp.async)", 968, 1054),
    ("esperar etapa", 1056, 1064),
    ("shared a registros", 1066, 1081),
    ("escalas a registros", 1083, 1221),
    ("mma A8 y desempaquetado", 1428, 1462),
    ("escala por grupo", 1464, 1533),
    ("reduccion en el bloque", 1535, 1594),
    ("reduccion global fp32", 1708, 1764),
    ("escribir resultado", 1766, 1907),
    ("arrancar tuberia", 1909, 1947),
    ("lazo principal (control)", 1949, 2007),
    ("entero a float y escala de A", 2008, 2056),
    ("cierre del corte y barrera", 2058, 2186),
    ("corte siguiente", 2187, 2237),
)
COLUMNAS = (
    "mma", "ldmatrix", "cp.async", "cp.async.commit", "cp.async.wait", "ld.global",
    "st.global", "ld.shared", "st.shared", "ld.generico", "st.generico", "ld.local",
    "st.local", "ld.param", "bar.sync", "atom/red", "fence", "warp", "cvt.fp",
    "cvt.entero", "fp.arit", "mov.fp", "cmp.fp", "entero.arit", "bits", "cmp/sel",
    "mov", "cvta", "bra", "control", "otras",
)
_CABECERA = re.compile(
    r"^(?:\.(?:visible|weak)\s+)?\.(entry|func)\s+(?:\([^)]*\)\s*)?([\w$.]+)", re.M
)
_ETIQUETA = re.compile(r"^[\w$.]+:$")
_LOC = re.compile(
    r"^\.loc\s+(\d+)\s+(\d+)\s+\d+(?:.*?inlined_at\s+(\d+)\s+(\d+)\s+\d+)?"
)
_INSTR_SASS = re.compile(r"^\s*/\*[0-9a-f]{4,}\*/\s+(.*?)\s*;")
_FUN_SASS = re.compile(r"^\s*(?:Function\s*:\s*(\S+)\s*$|\.text\.(\S+):\s*$)")
_REGS_SASS = re.compile(r"SHI_REGISTERS=(\d+)")

MALAS: list[str] = []


def fila(texto: str, mal: bool = False) -> None:
    if mal:
        MALAS.append(texto)
    print(f"fila ptxm {texto}", flush=True)


def sha(ruta: pathlib.Path) -> str:
    return hashlib.sha256(ruta.read_bytes()).hexdigest()


def correr(cmd: list[str], log: pathlib.Path, cwd: pathlib.Path | None = None,
           tope: float = 1500.0) -> tuple[int, str, float]:
    """Corre ``cmd``; stdout y stderr al registro. (codigo, salida, segundos)."""
    t0 = time.time()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, errors="replace",
                           cwd=cwd, timeout=tope)
        cod, sal = r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired as e:
        cod, sal = 124, f"paso el tope de {tope:.0f} s\n{e.stdout or ''}"
    except OSError as e:
        cod, sal = 127, str(e)
    log.write_text("$ " + " ".join(cmd) + f"\n# codigo {cod}\n" + sal)
    return cod, sal, time.time() - t0


# ------------------------------------------------------------------ PTX


def instruccion(linea: str) -> tuple[str, str] | None:
    """(opcode, texto) de una linea de PTX que es una instruccion; None si no."""
    s = linea.strip()
    if not s or s.startswith(("//", ".", "{", "}", ")")) or _ETIQUETA.match(s):
        return None
    t = s.split()
    op = t[1] if t[0].startswith("@") and len(t) > 1 else t[0]
    return op.rstrip(";"), s


def categoria(op: str) -> str:
    p = op.split(".")
    b, resto = p[0], set(p[1:])
    fp = bool(TIPOS_FP & resto)
    if b in ("mma", "ldmatrix"):
        return b
    if b == "cp":
        if "commit_group" in resto:
            return "cp.async.commit"
        if "wait_group" in resto or "wait_all" in resto:
            return "cp.async.wait"
        return "cp.async"
    if b in ("bar", "barrier"):
        return "bar.sync"
    if b in ("atom", "red"):
        return "atom/red"
    if b in ("fence", "membar"):
        return "fence"
    if b in ("ld", "ldu", "st"):
        b = "ld" if b == "ldu" else b
        for donde in ("param", "global", "shared", "local", "const"):
            if donde in resto:
                return f"{b}.{donde}" if f"{b}.{donde}" in COLUMNAS else "otras"
        return f"{b}.generico"
    if b == "cvt":
        return "cvt.fp" if fp else "cvt.entero"
    if b == "cvta":
        return "cvta"
    if b == "bra":
        return "bra"
    if b in ("setp", "selp", "set", "slct", "testp"):
        return "cmp.fp" if fp else "cmp/sel"
    if b in ("call", "ret", "exit", "trap"):
        return "control"
    if b in ("redux", "shfl", "vote", "match", "activemask"):
        return "warp"
    if b == "mov":
        return "mov.fp" if fp else "mov"
    if fp:
        return "fp.arit"
    if b in ("and", "or", "xor", "not", "shl", "shr", "bfe", "bfi", "brev", "clz",
             "popc", "bfind", "cnot", "shf"):
        return "bits"
    if b in ("add", "sub", "mul", "mad", "div", "rem", "neg", "min", "max", "abs",
             "mul24", "mad24", "addc", "subc", "sad", "madc"):
        return "entero.arit"
    return "otras"


def entradas(ptx: str) -> dict[str, tuple[int, int]]:
    """Nombre de cada ``.entry`` -> (primera linea, ultima linea), numeradas de 1."""
    lineas = ptx.splitlines()
    cab = [(ptx.count("\n", 0, m.start()) + 1, m.group(1), m.group(2))
           for m in _CABECERA.finditer(ptx)]
    res = {}
    for i, (ini, tipo, nombre) in enumerate(cab):
        fin = cab[i + 1][0] - 1 if i + 1 < len(cab) else len(lineas)
        if tipo == "entry":
            res[nombre] = (ini, fin)
    return res


def cuerpo(ptx: str, rango: tuple[int, int]) -> list[tuple[int, str, str]]:
    """(linea, opcode, texto) de cada instruccion de la entrada."""
    out = []
    for n, linea in enumerate(ptx.splitlines()[rango[0] - 1:rango[1]], rango[0]):
        ins = instruccion(linea)
        if ins:
            out.append((n, ins[0], ins[1]))
    return out


def lazos(ptx: str, rango: tuple[int, int]) -> list[dict]:
    """Un lazo por etiqueta que recibe un salto hacia atras: el tramo de texto entre
    la etiqueta y el ultimo salto que vuelve a ella."""
    lineas = ptx.splitlines()
    donde = {}
    for n in range(rango[0], rango[1] + 1):
        s = lineas[n - 1].strip()
        if _ETIQUETA.match(s):
            donde[s[:-1]] = n
    fin: dict[str, int] = {}
    saltos: collections.Counter = collections.Counter()
    for n, op, texto in cuerpo(ptx, rango):
        if op.split(".")[0] == "bra":
            destino = texto.rstrip(";").split()[-1]
            if destino in donde and donde[destino] <= n:
                fin[destino] = max(fin.get(destino, 0), n)
                saltos[destino] += 1
    res = [dict(etiqueta=e, ini=donde[e], fin=f, saltos=saltos[e])
           for e, f in sorted(fin.items(), key=lambda x: (donde[x[0]], -x[1]))]
    for i, lz in enumerate(res):
        lz["id"] = f"L{i + 1}"
        dentro = [o for o in res[:i] if o["ini"] <= lz["ini"] and lz["fin"] <= o["fin"]]
        lz["padre"] = dentro[-1]["id"] if dentro else ""
        lz["nivel"] = len(dentro) + 1
    return res


def contar(instrs: list[tuple[int, str, str]]) -> collections.Counter:
    return collections.Counter(categoria(op) for _, op, _ in instrs)


def lineas_fuente(ptx: str, rango: tuple[int, int]) -> list[tuple[str, str, int]]:
    """Por instruccion de un PTX con -lineinfo: (opcode, marca, linea de la
    plantilla). La marca es ``t1435`` (marlin_template.h:1435) o ``d120<t1303``
    (dequant.h:120 metida en la plantilla en la 1303); la linea de la plantilla es la
    mas interna que cae en marlin_template.h (0 si ninguna)."""
    archivos = {n: pathlib.Path(p).name
                for n, p in re.findall(r'^\s*\.file\s+(\d+)\s+"([^"]+)"', ptx, re.M)}

    def marca(arch: str, linea: str) -> tuple[str, int]:
        nombre = archivos.get(arch, "?")
        e = ETIQUETAS.get(nombre, "x")
        return f"{e}{linea}", int(linea) if nombre == "marlin_template.h" else 0

    out, m_txt, m_lin = [], "", 0
    for linea in ptx.splitlines()[rango[0] - 1:rango[1]]:
        s = linea.strip()
        m = _LOC.match(s)
        if m:
            m_txt, m_lin = marca(m.group(1), m.group(2))
            if m.group(3):
                t2, l2 = marca(m.group(3), m.group(4))
                m_txt, m_lin = f"{m_txt}<{t2}", m_lin or l2
            continue
        ins = instruccion(linea)
        if ins:
            out.append((ins[0], m_txt, m_lin))
    return out


def tramo_de(linea: int) -> str:
    for nombre, a, b in TRAMOS:
        if a <= linea <= b:
            return nombre
    return "otros" if linea else "sin linea"


# ----------------------------------------------------------------- SASS


def funciones_sass(texto: str) -> dict[str, dict]:
    """Por funcion del listado de ``cuobjdump -sass``: instrucciones y registros."""
    res: dict[str, dict] = {}
    actual, regs = None, None
    for linea in texto.splitlines():
        m = _REGS_SASS.search(linea)
        if m:
            regs = int(m.group(1))
            continue
        m = _FUN_SASS.match(linea)
        if m:
            nombre = m.group(1) or m.group(2)
            actual = res.setdefault(nombre, dict(instrs=[], regs=regs))
            regs = None
            continue
        m = _INSTR_SASS.match(linea)
        if m:
            if actual is None:
                actual = res.setdefault("?", dict(instrs=[], regs=regs))
            actual["instrs"].append(re.sub(r"\s+", " ", m.group(1)))
    return res


def opcode_sass(instr: str) -> str:
    t = instr.split()
    return t[1] if t[0].startswith("@") and len(t) > 1 else t[0]


def elegir_sass(texto: str, nombre: str) -> dict | None:
    fs = {k: v for k, v in funciones_sass(texto).items() if v["instrs"]}
    if nombre in fs:
        return fs[nombre]
    return next(iter(fs.values())) if len(fs) == 1 else None


def autoprueba() -> None:
    """Los analizadores contra un PTX y un SASS de juguete, antes de usarlos."""
    ptx = "\n".join([
        ".version 8.5", ".target sm_86", ".address_size 64", "",
        '.file 1 "/x/marlin_template.h"', '.file 2 "/x/dequant.h"',
        ".visible .entry _Zk(", "\t.param .u64 _Zk_param_0", ")", "{",
        "\t.reg .b32 %r<9>;", "\t.loc 1 307 3",
        "\tld.param.u64 %rd1, [_Zk_param_0];", "$L__BB0_1:",
        "\t.loc 2 120 5, function_name $L__info_string0, inlined_at 1 1435 9",
        "\tand.b32 %r2, %r1, 15;", "\t// begin inline asm",
        "\tmma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32.satfinite {%r1}, {%r2};",
        "\t{", "   .reg .pred p;", "   setp.ne.b32 p, %r1, 0;",
        "   @p cp.async.cg.shared.global [%r1], [%rd1], 16;", "}",
        "\tld.global.acquire.gpu.b32 %r3, [%rd1];",
        "\tcvt.rn.f32.s32 %f1, %r3;", "\tmul.rn.f32 %f2, %f1, %f1;",
        "\tsetp.ne.s32 %p1, %r3, 0;", "\t@%p1 bra $L__BB0_1;", "\tret;", "}", ""])
    ents = entradas(ptx)
    assert list(ents) == ["_Zk"], ents
    ins = cuerpo(ptx, ents["_Zk"])
    c = contar(ins)
    assert len(ins) == 11, [i[1] for i in ins]
    assert c["mma"] == 1 and c["cp.async"] == 1 and c["ld.global"] == 1, c
    assert c["cvt.fp"] == 1 and c["fp.arit"] == 1 and c["bits"] == 1, c
    assert c["ld.param"] == 1 and c["bra"] == 1 and c["control"] == 1, c
    lz = lazos(ptx, ents["_Zk"])
    assert len(lz) == 1 and lz[0]["etiqueta"] == "$L__BB0_1", lz
    assert lz[0]["fin"] == ins[-2][0], lz
    lf = lineas_fuente(ptx, ents["_Zk"])
    assert len(lf) == len(ins) and lf[0][1:] == ("t307", 307), lf[0]
    assert lf[1][1:] == ("d120<t1435", 1435), lf[1]
    assert tramo_de(1435) == "mma A8 y desempaquetado" and tramo_de(0) == "sin linea"
    sass = "\n".join([
        '\t.sectioninfo\t@"SHI_REGISTERS=60"', ".text._Zk:",
        "        /*0000*/                   MOV R1, c[0x0][0x28] ;"
        "    /* 0x00000a00ff017624 */",
        "                                                          "
        "    /* 0x000fd000078e00ff */",
        "        /*0010*/              @!P0 IMMA.16832.S8.S8.SAT R4, R8.ROW, R2.COL, "
        "R4 ;  /* 0x1 */"])
    f = elegir_sass(sass, "_Zk")
    assert f and f["regs"] == 60 and len(f["instrs"]) == 2, f
    assert [opcode_sass(i) for i in f["instrs"]] == ["MOV", "IMMA.16832.S8.S8.SAT"]
    assert argumentos_itanium("128, 1, 8, -1, false, 4, 8, true").endswith(
        "ELi128ELi1ELi8ELin1ELb0ELi4ELi8ELb1EE"
    )
    fila("autoprueba   ok  analizadores de PTX, lazos, lineas de fuente y SASS")


# ------------------------------------------------------------ compilar


def herramientas() -> dict:
    os.environ["PATH"] = os.pathsep.join([CUDA_BIN[0], os.environ.get("PATH", "")])
    h = dict(nvcc=shutil.which("nvcc"), filt=shutil.which("cu++filt"),
             cuobjdump=[p for p in (f"{d}/cuobjdump" for d in CUDA_BIN)
                        if pathlib.Path(p).is_file()])
    version = "?"
    if h["nvcc"]:
        r = subprocess.run([h["nvcc"], "--version"], capture_output=True, text=True)
        v = re.search(r"release (\S+), V(\S+)", r.stdout)
        version = v.group(2) if v else "?"
    h["version"] = version
    fila(f"herramientas {'ok ' if h['nvcc'] and h['cuobjdump'] else 'MAL'} nvcc "
         f"{h['nvcc']} V{version}; cuobjdump {' '.join(h['cuobjdump']) or 'no hay'}; "
         f"cu++filt {'si' if h['filt'] else 'no'}",
         mal=not (h["nvcc"] and h["cuobjdump"]))
    return h


def banderas(version: str) -> tuple[list[str], dict[str, list[str]]]:
    """(lo comun, {tipo de build: sus opciones}) como CMakeLists.txt."""
    from torch.utils.cpp_extension import COMMON_NVCC_FLAGS

    fuera = {"-D__CUDA_NO_HALF_OPERATORS__", "-D__CUDA_NO_HALF_CONVERSIONS__",
             "-D__CUDA_NO_BFLOAT16_CONVERSIONS__", "-D__CUDA_NO_HALF2_OPERATORS__"}
    torch_inc = pathlib.Path(importlib.util.find_spec("torch").origin).parent
    comun = [f for f in COMMON_NVCC_FLAGS if f not in fuera] + [
        "-DENABLE_FP8", "-DTORCH_TARGET_VERSION=0x020B000000000000ULL", "-DUSE_CUDA",
        "-DCUTLASS_ENABLE_DIRECT_CUDA_DRIVER_CALL=1",
        "-DTORCH_EXTENSION_NAME=_moe_C_stable_libtorch", "-std=c++17",
        f"-I{RAIZ / 'csrc'}", f"-I{MOE}", f"-I{torch_inc / 'include'}",
        f"-I{torch_inc / 'include' / 'torch' / 'csrc' / 'api' / 'include'}"]
    try:
        nueva = tuple(int(x) for x in version.split(".")[:2]) >= (12, 8)
    except ValueError:
        nueva = False
    if nueva:
        comun.append("-static-global-template-stub=false")
    return comun, {"release": ["-O3", "-DNDEBUG"], "o2g": ["-O2", "-g", "-DNDEBUG"]}


def generar(gen: pathlib.Path, instancia: str) -> tuple[pathlib.Path, pathlib.Path]:
    """Corre el generador de vLLM en ``gen`` y arma la unidad de una instancia."""
    gen.mkdir(parents=True, exist_ok=True)
    shutil.copy(MOE / "generate_kernels.py", gen / "generate_kernels.py")
    cod, sal, _ = correr([sys.executable, str(gen / "generate_kernels.py"),
                          ARCHS_WHEEL], gen / "generar.log")
    completo = gen / GENERADO
    if cod or not completo.is_file():
        fila(f"generar      MAL codigo {cod}: {sal.strip().splitlines()[-1:]}", True)
        raise SystemExit("no se genero la unidad")
    texto = completo.read_text()
    linea = f"template __global__ void Marlin<{TIPOS}, {instancia}>"
    hay = [x for x in texto.splitlines() if x.startswith(linea)]
    total = sum(x.startswith("template __global__") for x in texto.splitlines())
    if len(hay) != 1:
        fila(f"generar      MAL la instancia <{instancia}> aparece {len(hay)} veces "
             f"en {GENERADO}", True)
        raise SystemExit("instancia no encontrada")
    cabeza = texto[:texto.index("namespace MARLIN_NAMESPACE_NAME {")]
    uno = gen / "una_instancia.cu"
    uno.write_text(cabeza + "namespace MARLIN_NAMESPACE_NAME {\n\n" + hay[0]
                   + "\n\n}\n")
    fila(f"generar      ok  {GENERADO}: {total} instancias; la pedida, 1 vez: "
         f"Marlin<kS8, kU4B8, kBFloat16, kBFloat16, {instancia}>")
    return completo, uno


def compilar(nombre: str, fuente: pathlib.Path, arch: int, ops: list[str],
             sal: pathlib.Path, objeto: bool = False) -> pathlib.Path | None:
    ext = "o" if objeto else "ptx"
    destino = sal / "gen" / f"{nombre}.{ext}"
    if objeto:
        modo = ["-c", "-gencode", f"arch=compute_{arch},code=sm_{arch}",
                "-Xptxas", "-v", "-Xcompiler", "-fPIC"]
    else:
        modo = ["-ptx", f"-arch=sm_{arch}"]
    cod, texto, seg = correr(["nvcc", *modo, *ops, str(fuente), "-o", str(destino)],
                             sal / "gen" / f"{nombre}.{ext}.log")
    if cod or not destino.is_file():
        ultima = [x for x in texto.strip().splitlines() if x.strip()][-1:]
        fila(f"compilar     MAL {nombre}.{ext} codigo {cod} ({seg:.0f} s): {ultima}",
             True)
        return None
    fila(f"compilar     ok  {nombre}.{ext} ({seg:.0f} s, {destino.stat().st_size} B)")
    return destino


def demangle(nombre: str) -> str:
    if not shutil.which("cu++filt"):
        return nombre
    r = subprocess.run(["cu++filt", nombre], capture_output=True, text=True)
    return r.stdout.strip() or nombre


def argumentos_itanium(instancia: str) -> str:
    """Los argumentos de plantilla ``IDS, instancia`` como van en el nombre de la
    entrada (ABI Itanium: ``Ll<n>E`` long, ``Li<n>E`` int, ``Lb0E``/``Lb1E`` bool,
    ``n`` delante de un negativo). cu++filt los escribe ``(long)112..., (bool)0`` y el
    perfil ``112...l, false``: comparar texto demangleado no sirve."""

    def uno(v: str) -> str:
        v = v.strip()
        if v in ("false", "true"):
            return f"Lb{int(v == 'true')}E"
        tipo = "l" if v.endswith("l") else "i"
        n = int(v.rstrip("l"))
        return f"L{tipo}{'n' if n < 0 else ''}{abs(n)}E"

    return "I" + "".join(uno(v) for v in f"{IDS}, {instancia}".split(",")) + "E"


def la_entrada(ptx: str, instancia: str) -> tuple[str, tuple[int, int]] | None:
    quiero = "6Marlin" + argumentos_itanium(instancia)
    for nombre, rango in entradas(ptx).items():
        if quiero in nombre:
            return nombre, rango
    return None


def texto_entrada(ptx: str, rango: tuple[int, int]) -> list[str]:
    """La entrada sin comentarios ni lineas vacias, para comparar dos compilaciones."""
    out = []
    for linea in ptx.splitlines()[rango[0] - 1:rango[1]]:
        s = re.sub(r"\s+", " ", linea.strip())
        # las etiquetas llevan el numero de la funcion dentro de la unidad
        s = re.sub(r"\$L__BB\d+_", "$L__BB_", s)
        if s and not s.startswith("//"):
            out.append(s)
    return out


def comparar(que: str, a: list[str], b: list[str], avisar: bool = False) -> bool:
    if a == b:
        fila(f"igual        ok  {que}: {len(a)} lineas iguales")
        return True
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    distintas = sum(max(i2 - i1, j2 - j1)
                    for t, i1, i2, j1, j2 in sm.get_opcodes() if t != "equal")
    dif = candado_gpu.datos() / "t" / "ptx_marlin" / (
        "dif_" + hashlib.sha256(que.encode()).hexdigest()[:8] + ".txt")
    dif.write_text(que + "\n" + "\n".join(list(difflib.unified_diff(
        a, b, "primero", "segundo", lineterm="", n=1))[:400]) + "\n")
    marca = "AVISO" if avisar else "MAL"
    fila(f"igual        {marca} {que}: {len(a)} contra {len(b)} lineas, "
         f"{distintas} distintas", mal=not avisar)
    return False


def recursos(log: pathlib.Path, nombre: str) -> str:
    """Lo que dijo ``ptxas -v`` de la funcion: registros, pila, derrame."""
    if not log.is_file():
        return "sin registro"
    lineas = log.read_text().splitlines()
    for i, linea in enumerate(lineas):
        if "Function properties" in linea and nombre in linea:
            trozo = " ".join(x.strip() for x in lineas[i + 1:i + 4])
            return re.sub(r"ptxas info\s*:\s*", "", trozo)
    return "ptxas -v no nombro la funcion"


# ------------------------------------------------------------ analisis


def analizar(sal: pathlib.Path, instancia: str) -> dict:
    res: dict = {}
    plano = sal / "gen" / "uno_sm86.ptx"
    if not plano.is_file():
        fila("analisis     MAL no esta gen/uno_sm86.ptx", True)
        return res
    ptx = plano.read_text()
    ent = la_entrada(ptx, instancia)
    if ent is None:
        fila(f"analisis     MAL ninguna entrada es Marlin<{IDS}, {instancia}>", True)
        return res
    nombre, rango = ent
    final = sal / "marlin_moe_wna16_sm86.ptx"
    shutil.copy(plano, final)
    res.update(entrada=nombre, demangle=demangle(nombre), rango=list(rango),
               sha256=sha(final), lineas=len(ptx.splitlines()))
    fila(f"instancia    ok  {res['demangle'].split('(')[0][:150]}")
    fila(f"ptx          ok  {final.name}: {res['lineas']} lineas, la entrada de la "
         f"{rango[0]} a la {rango[1]}; sha256 {res['sha256']}")
    cabecera = [x for x in ptx.splitlines()[:12] if x.startswith(("//", ".target",
                                                                  ".version"))]
    res["cabecera"] = cabecera
    llamadas = sorted({t.rstrip(";").split()[-1] for _, op, t in cuerpo(ptx, rango)
                       if op.startswith("call")})
    if llamadas:
        fila(f"llamadas     AVISO la entrada llama a {' '.join(llamadas)[:200]}")
    ins = cuerpo(ptx, rango)
    lzs = lazos(ptx, rango)
    for lz in lzs:
        dentro = [i for i in ins if lz["ini"] <= i[0] <= lz["fin"]]
        lz["instrucciones"] = len(dentro)
        lz["cuenta"] = dict(contar(dentro))
        lz["espera"] = sum("acquire" in i[1] for i in dentro)
    con_mma = [lz for lz in lzs if lz["cuenta"].get("mma")]
    principal = max(con_mma, key=lambda lz: (lz["cuenta"]["mma"], -lz["instrucciones"]),
                    default=None)
    total = contar(ins)
    res.update(instrucciones=len(ins), cuenta=dict(total), lazos=lzs,
               principal=principal["id"] if principal else "")
    with (sal / "lazos_sm86.tsv").open("w") as f:
        f.write("lazo\tpadre\tnivel\tetiqueta\tini\tfin\tsaltos\tinstrucciones\t"
                "espera_acquire\t" + "\t".join(COLUMNAS) + "\n")
        for lz in lzs:
            f.write("\t".join(str(x) for x in (
                lz["id"], lz["padre"], lz["nivel"], lz["etiqueta"], lz["ini"],
                lz["fin"], lz["saltos"], lz["instrucciones"], lz["espera"],
                *(lz["cuenta"].get(c, 0) for c in COLUMNAS))) + "\n")
    ops = collections.Counter(op for _, op, _ in ins)
    with (sal / "opcodes_sm86.tsv").open("w") as f:
        f.write("opcode\tclase\ttotal\t" + "\t".join(lz["id"] for lz in lzs) + "\n")
        for op, n in sorted(ops.items()):
            por = [sum(1 for i in ins if i[1] == op and lz["ini"] <= i[0] <= lz["fin"])
                   for lz in lzs]
            f.write(f"{op}\t{categoria(op)}\t{n}\t" + "\t".join(map(str, por)) + "\n")
    pr = principal["cuenta"] if principal else {}
    fila(f"cuentas      ok  {len(ins)} instrucciones, {len(lzs)} lazos; lazo con mas "
         f"mma: {res['principal'] or 'ninguno'}"
         + (f" (lineas {principal['ini']}-{principal['fin']}, "
            f"{principal['instrucciones']} instrucciones)" if principal else ""))
    for grupo in (COLUMNAS[:11], COLUMNAS[11:21], COLUMNAS[21:]):
        fila("cuenta       " + "  ".join(
            f"{c} {total.get(c, 0)}/{pr.get(c, 0)}" for c in grupo)
            + "  (total/dentro del lazo con mas mma)")
    formas = sorted({op for _, op, _ in ins if op.startswith("mma")})
    fila(f"mma          {'ok ' if formas else 'MAL'} {total.get('mma', 0)} en total; "
         f"formas: {' '.join(formas) or 'ninguna'}", mal=not formas)
    esperas = [lz for lz in lzs if lz["espera"]]
    fila(f"esperas      {len(esperas)} lazos con ld.global.acquire: "
         + " ".join(f"{lz['id']}[{lz['ini']}-{lz['fin']}]" for lz in esperas))
    anotar(sal, ptx, rango, ins, lzs, principal, res, instancia)
    return res


def anotar(sal, ptx, rango, ins, lzs, principal, res, instancia) -> None:
    """Las lineas de fuente de -lineinfo sobre el PTX sin -lineinfo."""
    con = sal / "gen" / "uno_sm86_lineinfo.ptx"
    marcas: dict[int, tuple[str, int]] = {}
    if con.is_file():
        p2 = con.read_text()
        e2 = la_entrada(p2, instancia)
        lf = lineas_fuente(p2, e2[1]) if e2 else []
        if [x[0] for x in lf] == [i[1] for i in ins]:
            marcas = {i[0]: (m, lin) for i, (_, m, lin) in zip(ins, lf)}
            fila(f"lineinfo     ok  {len(lf)} instrucciones, los mismos opcodes en el "
                 "mismo orden que sin -lineinfo: cada una con su linea de fuente")
        else:
            fila(f"lineinfo     AVISO {len(lf)} instrucciones con -lineinfo contra "
                 f"{len(ins)} sin: no se anota la linea de fuente")
    else:
        fila("lineinfo     AVISO no esta gen/uno_sm86_lineinfo.ptx")
    with (sal / "anotado_sm86.txt").open("w") as f:
        for n, linea in enumerate(ptx.splitlines()[rango[0] - 1:rango[1]], rango[0]):
            m = marcas.get(n, ("", 0))[0]
            f.write(f"{n}\t{m}\t{linea.strip()}\n")
    if not marcas:
        return
    pi, pf = (principal["ini"], principal["fin"]) if principal else (0, -1)
    todo: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    lazo: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    ext: dict[str, list[int]] = {}
    por_linea: dict[int, list[int]] = {}
    for n, op, _ in ins:
        lin = marcas[n][1]
        t = tramo_de(lin)
        todo[t][categoria(op)] += 1
        todo[t]["n"] += 1
        if pi <= n <= pf:
            lazo[t][categoria(op)] += 1
            lazo[t]["n"] += 1
        e = ext.setdefault(t, [n, n])
        e[0], e[1] = min(e[0], n), max(e[1], n)
        p = por_linea.setdefault(lin, [0, n, n])
        p[0], p[1], p[2] = p[0] + 1, min(p[1], n), max(p[2], n)
    nombres = [t[0] for t in TRAMOS] + ["otros", "sin linea"]
    with (sal / "tramos_sm86.tsv").open("w") as f:
        f.write("tramo\tfuente\tptx_min\tptx_max\tinstrucciones\ten_lazo_principal\t"
                + "\t".join(COLUMNAS) + "\t"
                + "\t".join(f"lazo:{c}" for c in COLUMNAS) + "\n")
        for t in nombres:
            if t not in todo:
                continue
            fu = next((f"{a}-{b}" for nom, a, b in TRAMOS if nom == t), "")
            f.write("\t".join(str(x) for x in (
                t, fu, ext[t][0], ext[t][1], todo[t]["n"], lazo[t]["n"],
                *(todo[t].get(c, 0) for c in COLUMNAS),
                *(lazo[t].get(c, 0) for c in COLUMNAS))) + "\n")
    with (sal / "por_linea_fuente_sm86.tsv").open("w") as f:
        f.write("linea_plantilla\ttramo\tinstrucciones\tptx_min\tptx_max\n")
        for lin in sorted(por_linea):
            c, a, b = por_linea[lin]
            f.write(f"{lin}\t{tramo_de(lin)}\t{c}\t{a}\t{b}\n")
    res["tramos"] = {t: dict(todo=dict(todo[t]), lazo=dict(lazo[t]), ptx=ext[t])
                     for t in nombres if t in todo}
    for t in nombres:
        if t in todo:
            fila(f"tramo        {t}: {todo[t]['n']} instrucciones ({lazo[t]['n']} en "
                 f"el lazo), PTX {ext[t][0]}-{ext[t][1]}; mma {todo[t].get('mma', 0)}"
                 f" ld.global {todo[t].get('ld.global', 0)} st.global "
                 f"{todo[t].get('st.global', 0)} cp.async {todo[t].get('cp.async', 0)}"
                 f" bar {todo[t].get('bar.sync', 0)} fp {todo[t].get('fp.arit', 0)}"
                 f" cvt.fp {todo[t].get('cvt.fp', 0)}")


def sass_propio(sal: pathlib.Path, h: dict, nombre: str, res: dict) -> None:
    """SASS y recursos de los objetos compilados aca (sm_80 y sm_86)."""
    for arch in (80, 86):
        obj = sal / "gen" / f"uno_sm{arch}.o"
        if not obj.is_file():
            continue
        rec = recursos(sal / "gen" / f"uno_sm{arch}.o.log", nombre)
        _, texto, _ = correr([h["cuobjdump"][0], "-sass", str(obj)],
                             sal / f"sass_propio_sm{arch}.txt")
        f = elegir_sass(texto, nombre)
        if not f:
            fila(f"sass propio  MAL sm_{arch}: cuobjdump no dio la funcion", True)
            continue
        ops = collections.Counter(opcode_sass(i) for i in f["instrs"])
        res[f"sass_sm{arch}"] = dict(instrs=f["instrs"], regs=f["regs"], ptxas=rec,
                                     ops=dict(ops))
        fila(f"sass propio  ok  sm_{arch}: {len(f['instrs'])} instrucciones, "
             f"registros {f['regs']}; ptxas: {rec}")


def de_la_biblioteca(sal: pathlib.Path, h: dict, so: pathlib.Path, nombre: str,
                     res: dict, instancia: str) -> None:
    lib = sal / "lib"
    lib.mkdir(exist_ok=True)
    fila(f"biblioteca   {so} ({so.stat().st_size} B, sha256 {sha(so)[:16]})")
    obj = None
    for cand in h["cuobjdump"]:
        cod, texto, seg = correr([cand, "-lelf", str(so)], lib / "lelf.txt")
        archs = collections.Counter(re.findall(r"sm_\d+\w?", texto))
        if cod == 0 and archs:
            obj = cand
            break
        fila(f"biblioteca   AVISO {cand} -lelf: codigo {cod}, "
             f"{texto.strip().splitlines()[-1:]}")
    if obj is None:
        fila("biblioteca   MAL ningun cuobjdump lee los ELF de la biblioteca", True)
        return
    fila(f"elf          ok  con {obj}: "
         + " ".join(f"{a} x{n}" for a, n in sorted(archs.items())))
    _, texto, _ = correr([obj, "-lptx", str(so)], lib / "lptx.txt")
    ptxs = collections.Counter(re.findall(r"sm_\d+\w?", texto))
    fila("ptx embebido " + (" ".join(f"{a} x{n}" for a, n in sorted(ptxs.items()))
                            or "ninguno listado"))
    res["lib"] = dict(elf=dict(archs), ptx=dict(ptxs), cuobjdump=obj)
    halladas = []
    for arch in ("sm_75", "sm_80", "sm_86", "sm_89", "sm_90", "sm_120"):
        if arch not in archs:
            continue
        _, texto, seg = correr([obj, "-sass", "-arch", arch, "-fun", nombre, str(so)],
                               lib / f"sass_{arch}.txt")
        f = elegir_sass(texto, nombre)
        if f:
            halladas.append(arch)
            res["lib"][f"sass_{arch}"] = dict(instrs=f["instrs"], regs=f["regs"])
            fila(f"sass lib     ok  {arch}: la funcion esta, {len(f['instrs'])} "
                 f"instrucciones, registros {f['regs']} ({seg:.0f} s)")
    if not halladas:
        fila("sass lib     MAL la funcion no aparece en ningun ELF de la biblioteca",
             True)
    else:
        fila(f"sass lib     la instancia tiene binario para: {' '.join(halladas)}; "
             "ninguno sm_86" if "sm_86" not in halladas else
             f"sass lib     la instancia tiene binario para: {' '.join(halladas)}")
    for arch in ("sm_80",):
        mio, suyo = res.get("sass_sm80"), res["lib"].get(f"sass_{arch}")
        if mio and suyo:
            comparar(f"SASS {arch} de la biblioteca contra el compilado aca",
                     suyo["instrs"], mio["instrs"], avisar=True)
            a, b = (collections.Counter(opcode_sass(i) for i in x["instrs"])
                    for x in (suyo, mio))
            fila(f"sass lib     opcodes distintos en cantidad: "
                 f"{sum(1 for k in set(a) | set(b) if a[k] != b[k])} de "
                 f"{len(set(a) | set(b))}")
    cod, texto, _ = correr([obj, "-res-usage", "-arch", "sm_80", "-fun", nombre,
                            str(so)], lib / "res_usage_sm80.txt")
    m = re.search(r"(REG:\d+[^\n]*)", texto[texto.find(nombre):] if nombre in texto
                  else "")
    fila(f"recursos lib sm_80: {m.group(1).strip() if m else 'cuobjdump no los dio'}")
    cod, texto, _ = correr([obj, "-ptx", "-fun", nombre, str(so)],
                           lib / "ptx_de_la_funcion.txt")
    ent = la_entrada(texto, instancia) if ".entry" in texto else None
    propio = sal / "gen" / "uno_sm80.ptx"
    if ent is None:
        fila("ptx lib      AVISO cuobjdump -ptx no dio la entrada (sin PTX embebido "
             "o comprimido que este cuobjdump no abre)")
    elif propio.is_file():
        cab = [x for x in texto.splitlines() if "Compiler Build ID" in x
               or "NVVM" in x or x.startswith(".target") or "compilation tools" in x]
        fila(f"ptx lib      cabecera: {' | '.join(dict.fromkeys(cab))[:220]}")
        p80 = propio.read_text()
        e80 = la_entrada(p80, instancia)
        if e80:
            comparar("PTX compute_80 embebido en la biblioteca contra el compilado aca",
                     texto_entrada(texto, ent[1]), texto_entrada(p80, e80[1]),
                     avisar=True)


def fuentes_iguales() -> None:
    spec = importlib.util.find_spec("vllm")
    lugares = list(spec.submodule_search_locations or []) if spec else []
    instalado = pathlib.Path(lugares[0]).parent if lugares else None
    hs = {f.name: sha(f)[:12] for f in FUENTES}
    fila("fuentes      " + " ".join(f"{n}={s}" for n, s in hs.items()))
    if instalado is None:
        fila("fuentes      AVISO no se encontro el paquete vllm instalado")
        return instalado
    dist = [f.name for f in FUENTES
            if not (instalado / f.relative_to(RAIZ)).is_file()
            or sha(instalado / f.relative_to(RAIZ)) != sha(f)]
    fila(f"fuentes      {'ok ' if not dist else 'MAL'} las {len(FUENTES)} fuentes "
         f"del kernel son las del arbol instalado ({instalado})"
         + (f"; distintas: {' '.join(dist)}" if dist else ""), mal=bool(dist))
    return instalado


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--instancia", default=INSTANCIA,
                    help="threads, m, n, k, m8, etapas, grupo, zp_float")
    ap.add_argument("--so", default="", help="la biblioteca instalada")
    ap.add_argument("--solo-analisis", action="store_true",
                    help="no compila: analiza lo que ya esta en datos/t/ptx_marlin")
    ap.add_argument("--sin-completo", action="store_true",
                    help="no compila la unidad generada entera")
    ap.add_argument("--sin-so", action="store_true", help="no mira la biblioteca")
    a = ap.parse_args()
    sal = candado_gpu.datos() / "t" / "ptx_marlin"
    (sal / "gen").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    try:
        autoprueba()
    except Exception as e:  # noqa: BLE001
        fila(f"autoprueba   MAL {str(e)[:200]!r}", True)
    h = herramientas()
    instalado = fuentes_iguales()
    if not h["nvcc"]:
        fila("ptx_marlin MAL sin nvcc")
        return 1
    if not a.solo_analisis:
        comun, tipos = banderas(h["version"])
        fila(f"opciones     release (wheel): {' '.join(tipos['release'])}; comunes: "
             + " ".join(x for x in comun if not x.startswith("-I")))
        completo, uno = generar(sal / "gen", a.instancia)
        rel = comun + tipos["release"]
        compilar("uno_sm80", uno, 80, rel, sal)
        compilar("uno_sm86", uno, 86, rel, sal)
        compilar("uno_sm86_o2g", uno, 86, comun + tipos["o2g"], sal)
        compilar("uno_sm86_lineinfo", uno, 86, rel + ["-lineinfo"], sal)
        compilar("uno_sm80", uno, 80, rel, sal, objeto=True)
        compilar("uno_sm86", uno, 86, rel, sal, objeto=True)
        if not a.sin_completo:
            compilar("completo_sm80", completo, 80, rel, sal)
    g = sal / "gen"
    ents = {}
    for n in ("uno_sm80", "uno_sm86", "uno_sm86_o2g", "completo_sm80"):
        if (g / f"{n}.ptx").is_file():
            p = (g / f"{n}.ptx").read_text()
            e = la_entrada(p, a.instancia)
            if e:
                ents[n] = [x.replace("sm_80", "sm_XX").replace("sm_86", "sm_XX")
                           for x in texto_entrada(p, e[1])]
    if "uno_sm80" in ents and "completo_sm80" in ents:
        comparar("la entrada en la unidad generada entera y en la de una instancia "
                 "(compute_80)", ents["completo_sm80"], ents["uno_sm80"])
    if "uno_sm80" in ents and "uno_sm86" in ents:
        comparar("la entrada para compute_80 y para compute_86", ents["uno_sm80"],
                 ents["uno_sm86"], avisar=True)
    if "uno_sm86" in ents and "uno_sm86_o2g" in ents:
        comparar("la entrada con -O3 (Release) y con -O2 -g (RelWithDebInfo)",
                 ents["uno_sm86"], ents["uno_sm86_o2g"], avisar=True)
    res = analizar(sal, a.instancia)
    if res.get("entrada") and h["cuobjdump"]:
        sass_propio(sal, h, res["entrada"], res)
        if not a.sin_so:
            so = pathlib.Path(a.so) if a.so else (
                (instalado or RAIZ) / "vllm" / "_moe_C_stable_libtorch.abi3.so")
            if so.is_file():
                de_la_biblioteca(sal, h, so, res["entrada"], res, a.instancia)
            else:
                fila(f"biblioteca   MAL no existe {so}", True)
        todos = sorted(set().union(*(
            collections.Counter(opcode_sass(i) for i in d["instrs"])
            for d in (res.get("sass_sm80"), res.get("sass_sm86"),
                      res.get("lib", {}).get("sass_sm_80")) if d)))
        with (sal / "sass_opcodes.tsv").open("w") as f:
            f.write("opcode\tbiblioteca_sm80\tpropio_sm80\tpropio_sm86\n")
            for op in todos:
                f.write(op + "\t" + "\t".join(
                    str(sum(1 for i in d["instrs"] if opcode_sass(i) == op))
                    if d else "" for d in (res.get("lib", {}).get("sass_sm_80"),
                                           res.get("sass_sm80"),
                                           res.get("sass_sm86"))) + "\n")
    for d in (res.get("sass_sm80"), res.get("sass_sm86"),
              *(v for k, v in res.get("lib", {}).items() if k.startswith("sass_"))):
        if d:
            d["instrs"] = len(d["instrs"])
    (sal / "resumen.json").write_text(json.dumps(res, indent=1, default=str))
    bien = bool(res.get("entrada")) and not MALAS
    fila(f"ptx_marlin {'ok ' if bien else 'MAL'} {time.time() - t0:.0f} s; "
         f"{len(MALAS)} filas MAL; todo en {sal}")
    return 0 if bien else 1


if __name__ == "__main__":
    sys.exit(main())
