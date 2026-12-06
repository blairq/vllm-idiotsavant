"""Audita los kernels: punto flotante por entrada, en el PTX y en el SASS.

El compilador mete punto flotante donde el fuente parece entero, y lo hace dos veces:
nvcc al generar el PTX (un cast, una constante, una funcion de libdevice) y ptxas al
ensamblar (una division entera por un valor que no es constante sale como reciproco en
punto flotante: I2F, MUFU.RCP, F2I). Por eso se revisa el PTX y tambien el SASS, que es
lo que corre. Se compila y ensambla igual que ptx_lab (nvcc -ptx -arch=sm_86 -O3
--use_fast_math, ptxas -arch=sm_86 -O3) y se cuenta por entrada. No hace falta GPU.

    python3 tools/idiotsavant/ptx_sin_fp.py                 # todos los .cu del fork
    python3 tools/idiotsavant/ptx_sin_fp.py sk30_decode_1pasada.cu -DNQ=2 -DPV8=1
    python3 tools/idiotsavant/ptx_sin_fp.py k.cu --detalle  # linea de fuente
    python3 tools/idiotsavant/ptx_sin_fp.py k.cu --estricto # falla si falta un contrato

Contratos: una linea por entrada en el .cu, con el maximo de cada clase. La clase que no
se nombra vale 0.

    // PTX-FP sk44_qsa_decode: 0
    // SASS-FP sk44_qsa_decode: 0
    // PTX-FP sk40_hc_norma: aritmetica=24 conversion=16 movimiento=8
    // SASS-FP sk40_hc_norma: aritmetica=30 conversion=16

Clases del PTX: aritmetica, conversion (cvt), comparacion (setp/selp), tensor (mma con
f16/f32), movimiento (mov/ld/st) y division (div/rem ENTEROS: no llevan tipo flotante
pero ptxas los resuelve en punto flotante). Clases del SASS: aritmetica (FADD, FMUL,
FFMA, MUFU, H*, D*...), conversion (I2F, F2I, F2F, FRND) y tensor (HMMA, DMMA).
Sale con codigo 1 si una entrada supera un contrato. El SASS necesita ptxas y cuobjdump
en el PATH; si faltan se avisa, y con --estricto es un error.
"""

import argparse
import collections
import json
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

CUDA = pathlib.Path(__file__).resolve().parents[2] / "vllm/idiotsavant/kernels/cuda"
CLASES = ("aritmetica", "conversion", "comparacion", "tensor", "movimiento", "division")
CLASES_SASS = ("aritmetica", "conversion", "tensor")
TIPOS_FP = {"f16", "f32", "f64", "f16x2", "bf16", "bf16x2"}
_CABECERA = re.compile(
    r"^(?:\.(?:visible|weak)\s+)?\.(entry|func)\s+(?:\([^)]*\)\s*)?([\w$.]+)", re.M
)
_LLAMADA = re.compile(r"\bcall(?:\.uni)?\s*(?:\([^)]*\)\s*,\s*)?([\w$.]+)")
_FUNCION = re.compile(r"^\s*Function\s*:\s*(\S+)\s*$")
_INSTR = re.compile(r"^\s+/\*[0-9a-f]+\*/\s+(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9_.]*)")
_LINEA = re.compile(r'//## File "([^"]+)", line (\d+)')
_SASS = (
    ("tensor", re.compile(r"^(HMMA|DMMA)")),
    ("conversion", re.compile(r"^(F2F|F2I|I2F|FRND)")),
    (
        "aritmetica",
        re.compile(
            r"^(FADD|FMUL|FFMA|FSET|FSEL|FMNMX|FCMP|FCHK|FSWZADD|MUFU"
            r"|HADD|HMUL|HFMA|HSET|HMNMX|DADD|DMUL|DFMA|DSET|DMNMX)"
        ),
    ),
)


def clase(op: str) -> str | None:
    """Clase de una instruccion PTX que es o termina siendo flotante; None si no."""
    partes = op.split(".")
    base = partes[0]
    if not TIPOS_FP.intersection(partes[1:]):
        return "division" if base in ("div", "rem") else None
    if base in ("mov", "ld", "st", "ldu"):
        return "movimiento"
    if base == "cvt":
        return "conversion"
    if base in ("setp", "set", "selp", "slct", "testp"):
        return "comparacion"
    if base in ("mma", "wgmma"):
        return "tensor"
    return "aritmetica"


def clase_sass(op: str) -> str | None:
    """Clase de un opcode SASS si es de punto flotante; None si es entero."""
    for nombre, patron in _SASS:
        if patron.match(op):
            return nombre
    return None


def compilar(src: pathlib.Path, defs: list[str], lineinfo: bool) -> str:
    extra = ["-lineinfo"] if lineinfo else []
    with tempfile.TemporaryDirectory() as d:
        out = pathlib.Path(d) / "k.ptx"
        cmd = ["nvcc", "-ptx", "-arch=sm_86", "-O3", "--use_fast_math", *extra, *defs]
        r = subprocess.run(
            [*cmd, str(src), "-o", str(out)], capture_output=True, text=True
        )
        if r.returncode != 0:
            raise RuntimeError(f"nvcc fallo ({src.name}):\n{r.stderr}")
        return out.read_text()


def hay_sass() -> bool:
    return bool(shutil.which("ptxas") and shutil.which("cuobjdump"))


def desensamblar(ptx: str, lineinfo: bool) -> tuple[str, str]:
    """SASS del cubin que arma ptxas (cuobjdump) y, si hay nvdisasm y se pidio la
    linea de fuente, su listado con las marcas de linea."""
    extra = ["-lineinfo"] if lineinfo else []
    with tempfile.TemporaryDirectory() as d:
        fp, fc = pathlib.Path(d) / "k.ptx", pathlib.Path(d) / "k.cubin"
        fp.write_text(ptx)
        r = subprocess.run(
            ["ptxas", "-arch=sm_86", "-O3", *extra, str(fp), "-o", str(fc)],
            capture_output=True,
            text=True,
        )
        if r.returncode != 0:
            raise RuntimeError(f"ptxas fallo:\n{r.stderr}")
        sass = subprocess.run(
            ["cuobjdump", "-sass", str(fc)], capture_output=True, text=True
        ).stdout
        marcado = ""
        if lineinfo and shutil.which("nvdisasm"):
            marcado = subprocess.run(
                ["nvdisasm", "-g", str(fc)], capture_output=True, text=True
            ).stdout
    return sass, marcado


def auditar(ptx: str) -> dict[str, dict]:
    """Por entrada: instrucciones flotantes por clase, incluidas las de las funciones
    que llama, las que usan f64 y (con -lineinfo) la linea de fuente de cada una."""
    archivos = dict(re.findall(r'^\s*\.file\s+(\d+)\s+"([^"]+)"', ptx, re.M))
    cab = list(_CABECERA.finditer(ptx))
    cuerpos = {}
    for i, m in enumerate(cab):
        fin = cab[i + 1].start() if i + 1 < len(cab) else len(ptx)
        cuerpos[m.group(2)] = (m.group(1), ptx[m.end() : fin])

    def propio(texto):
        cuenta, f64, lineas, loc = collections.Counter(), 0, collections.Counter(), "?"
        for linea in texto.splitlines():
            t = linea.replace("{", " ").replace("}", " ").split()
            if not t:
                continue
            if t[0] == ".loc" and len(t) >= 3:
                loc = f"{pathlib.Path(archivos.get(t[1], '?')).name}:{t[2]}"
                continue
            op = (t[1] if t[0].startswith("@") and len(t) > 1 else t[0]).rstrip(";")
            c = clase(op)
            if c:
                cuenta[c] += 1
                f64 += "f64" in op.split(".")
                lineas[(loc, op)] += 1
        return cuenta, f64, lineas

    def total(nombre, vistos):
        cuenta, f64, lineas = propio(cuerpos[nombre][1])
        for llamada in set(_LLAMADA.findall(cuerpos[nombre][1])):
            if llamada in cuerpos and llamada not in vistos:
                c2, f2, l2 = total(llamada, vistos | {llamada})
                cuenta, f64, lineas = cuenta + c2, f64 + f2, lineas + l2
        return cuenta, f64, lineas

    res = {}
    for nombre, (tipo, _) in cuerpos.items():
        if tipo == "entry":
            cuenta, f64, lineas = total(nombre, {nombre})
            res[nombre] = dict(
                {c: cuenta[c] for c in CLASES},
                f64=f64,
                total=sum(cuenta.values()),
                lineas=lineas,
            )
    return res


def auditar_sass(sass: str) -> dict[str, dict]:
    """Por funcion del listado de cuobjdump: opcodes flotantes por clase y cuales."""
    res, actual = {}, None
    for linea in sass.splitlines():
        m = _FUNCION.match(linea)
        if m:
            actual = res[m.group(1)] = dict({c: 0 for c in CLASES_SASS}, ops={})
            continue
        m = _INSTR.match(linea)
        if m and actual is not None:
            c = clase_sass(m.group(1))
            if c:
                actual[c] += 1
                actual["ops"][m.group(1)] = actual["ops"].get(m.group(1), 0) + 1
    return res


def lineas_sass(marcado: str) -> collections.Counter:
    """(archivo:linea, opcode) de cada instruccion flotante del listado de nvdisasm."""
    res, loc = collections.Counter(), "?"
    for linea in marcado.splitlines():
        m = _LINEA.search(linea)
        if m:
            loc = f"{pathlib.Path(m.group(1)).name}:{m.group(2)}"
            continue
        m = _INSTR.match(linea)
        if m and clase_sass(m.group(1)):
            res[(loc, m.group(1))] += 1
    return res


def contratos(
    texto: str, etiqueta: str = "PTX-FP", clases: tuple[str, ...] = CLASES
) -> dict[str, dict[str, int]]:
    res = {}
    for nombre, resto in re.findall(rf"//\s*{etiqueta}\s+(\w+)\s*:\s*(.*)", texto):
        pares = re.findall(r"(\w+)\s*=\s*(\d+)", resto)
        if not pares and resto.strip() != "0":
            raise ValueError(f"contrato {etiqueta} ilegible para {nombre}: {resto!r}")
        if any(c not in clases for c, _ in pares):
            raise ValueError(f"clase desconocida en {etiqueta} {nombre}: {resto!r}")
        res[nombre] = {c: 0 for c in clases} | {c: int(n) for c, n in pares}
    return res


def veredicto(medido, pactado, clases, estricto):
    """(texto, falla) de comparar una entrada con su contrato; None es sin contrato."""
    if medido is None:
        return "", False
    if pactado is None:
        return ("FALTA", True) if estricto else ("-", False)
    pasa = [k for k in clases if medido[k] > pactado[k]]
    return ("ok", False) if not pasa else ("SUPERA " + ",".join(pasa), True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "archivos", nargs="*", help=".cu o .ptx (por defecto, todos los .cu)"
    )
    ap.add_argument("--entrada", default="", help="solo esta entrada")
    ap.add_argument(
        "--detalle", action="store_true", help="linea de fuente de cada una"
    )
    ap.add_argument(
        "--estricto", action="store_true", help="falla si falta un contrato o el SASS"
    )
    ap.add_argument("--sin-sass", action="store_true", help="solo el PTX")
    ap.add_argument(
        "--json", default="", help="ademas guarda el resultado en este archivo"
    )
    args, defs = ap.parse_known_args()
    if any(not d.startswith(("-D", "-I")) for d in defs):
        ap.error(f"argumentos desconocidos: {defs}")

    con_sass = not args.sin_sass and hay_sass()
    malo = False
    if not con_sass and not args.sin_sass:
        print("aviso: sin ptxas o cuobjdump en el PATH, no se audita el SASS")
        malo = args.estricto

    rutas = [pathlib.Path(a) for a in args.archivos] or sorted(CUDA.glob("*.cu"))
    filas = []
    print(
        f"{'':<24} {'PTX':-^35}  {'SASS':-^14}\n"
        f"{'entrada':<24} {'arit':>4} {'cvt':>4} {'cmp':>4} {'mma':>4} {'mov':>4} "
        f"{'div':>4} {'f64':>4}  {'arit':>4} {'cvt':>4} {'mma':>4}  contrato"
    )
    for ruta in rutas:
        if not ruta.is_file():
            ruta = CUDA / ruta.name
        es_ptx = ruta.suffix == ".ptx"
        ptx = ruta.read_text() if es_ptx else compilar(ruta, defs, args.detalle)
        fuente = "" if es_ptx else ruta.read_text()
        pactado = contratos(fuente)
        pactado_sass = contratos(fuente, "SASS-FP", CLASES_SASS)
        sass, marcado = desensamblar(ptx, args.detalle) if con_sass else ("", "")
        medido = auditar(ptx)
        medido_sass = auditar_sass(sass)
        sueltas = [
            n
            for n, s in medido_sass.items()
            if n not in medido and any(s[c] for c in CLASES_SASS)
        ]
        for nombre in [*medido, *sueltas]:
            if args.entrada and nombre != args.entrada:
                continue
            r = medido.get(nombre)
            s = medido_sass.get(nombre) if con_sass else None
            e1, m1 = veredicto(r, pactado.get(nombre), CLASES, args.estricto)
            e2, m2 = veredicto(s, pactado_sass.get(nombre), CLASES_SASS, args.estricto)
            malo |= m1 or m2
            izq = (
                " ".join(f"{r[c]:>4}" for c in CLASES) + f" {r['f64']:>4}"
                if r
                else f"{'(funcion suelta del SASS)':>34}"
            )
            der = " ".join(f"{s[c]:>4}" for c in CLASES_SASS) if s else f"{'':>14}"
            estado = ", ".join(
                f"{k} {e}" for k, e, v in (("ptx", e1, r), ("sass", e2, s)) if v
            )
            print(f"{nombre:<24} {izq}  {der}  {estado}")
            lineas = r.pop("lineas") if r else {}
            ops = s.pop("ops") if s else {}
            if args.detalle:
                for (loc, op), n in sorted(lineas.items()):
                    print(f"    ptx  {loc:<28} {n:>4} x {op}")
                for op, n in sorted(ops.items()):
                    print(f"    sass {'':<28} {n:>4} x {op}")
            fila = dict(archivo=ruta.name, entrada=nombre, defs=" ".join(defs))
            fila.update(r or {})
            fila.update({f"sass_{c}": s[c] for c in CLASES_SASS} if s else {})
            filas.append(fila)
        if args.detalle and marcado:
            print(f"  {ruta.name}, punto flotante del SASS por linea de fuente:")
            for (loc, op), n in sorted(lineas_sass(marcado).items()):
                print(f"    sass {loc:<28} {n:>4} x {op}")
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(filas, indent=1))
    return int(malo)


if __name__ == "__main__":
    sys.exit(main())
