"""Audita el PTX de los kernels: instrucciones de punto flotante por entrada.

El compilador mete punto flotante donde el fuente parece entero (una division, un cast,
una constante, una funcion de libdevice). Por eso los kernels se compilan a PTX y lo que
se revisa es el PTX. Este script lo hace solo: compila cada .cu igual que ptx_lab
(nvcc -ptx -arch=sm_86 -O3 --use_fast_math), cuenta las instrucciones con tipo flotante
de cada entrada y las compara con el contrato escrito en el fuente. No hace falta GPU.

    python3 tools/idiotsavant/ptx_sin_fp.py                 # todos los .cu del fork
    python3 tools/idiotsavant/ptx_sin_fp.py sk30_decode_1pasada.cu -DNQ=2 -DPV8=1
    python3 tools/idiotsavant/ptx_sin_fp.py k.cu --detalle  # linea de fuente
    python3 tools/idiotsavant/ptx_sin_fp.py k.cu --estricto # falla si falta el contrato

Contrato: una linea por entrada en el .cu, con el maximo de cada clase. La clase que no
se nombra vale 0.

    // PTX-FP sk44_qsa_decode: 0
    // PTX-FP sk40_hc_norma: aritmetica=24 conversion=16 movimiento=8

Clases: aritmetica, conversion (cvt), comparacion (setp/selp), tensor (mma con f16/f32)
y movimiento (mov/ld/st). Sale con codigo 1 si una entrada supera su contrato.
"""

import argparse
import collections
import json
import pathlib
import re
import subprocess
import sys
import tempfile

CUDA = pathlib.Path(__file__).resolve().parents[2] / "vllm/idiotsavant/kernels/cuda"
CLASES = ("aritmetica", "conversion", "comparacion", "tensor", "movimiento")
TIPOS_FP = {"f16", "f32", "f64", "f16x2", "bf16", "bf16x2"}
_CABECERA = re.compile(
    r"^(?:\.(?:visible|weak)\s+)?\.(entry|func)\s+(?:\([^)]*\)\s*)?([\w$.]+)", re.M
)
_LLAMADA = re.compile(r"\bcall(?:\.uni)?\s*(?:\([^)]*\)\s*,\s*)?([\w$.]+)")
_CONTRATO = re.compile(r"//\s*PTX-FP\s+(\w+)\s*:\s*(.*)")


def clase(op: str) -> str | None:
    """Clase de una instruccion PTX si usa un tipo flotante; None si es entera."""
    partes = op.split(".")
    if not TIPOS_FP.intersection(partes[1:]):
        return None
    base = partes[0]
    if base in ("mov", "ld", "st", "ldu"):
        return "movimiento"
    if base == "cvt":
        return "conversion"
    if base in ("setp", "set", "selp", "slct", "testp"):
        return "comparacion"
    if base in ("mma", "wgmma"):
        return "tensor"
    return "aritmetica"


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


def contratos(texto: str) -> dict[str, dict[str, int]]:
    res = {}
    for nombre, resto in _CONTRATO.findall(texto):
        pares = re.findall(r"(\w+)\s*=\s*(\d+)", resto)
        if not pares and resto.strip() != "0":
            raise ValueError(f"contrato PTX-FP ilegible para {nombre}: {resto!r}")
        res[nombre] = {c: 0 for c in CLASES} | {c: int(n) for c, n in pares}
    return res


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
        "--estricto", action="store_true", help="falla si falta un contrato"
    )
    ap.add_argument(
        "--json", default="", help="ademas guarda el resultado en este archivo"
    )
    args, defs = ap.parse_known_args()
    if any(not d.startswith(("-D", "-I")) for d in defs):
        ap.error(f"argumentos desconocidos: {defs}")

    rutas = [pathlib.Path(a) for a in args.archivos] or sorted(CUDA.glob("*.cu"))
    filas, malo = [], False
    print(
        f"{'entrada':<24} {'arit':>5} {'cvt':>5} {'cmp':>5} {'mma':>5} {'mov':>5} "
        f"{'f64':>4}  contrato"
    )
    for ruta in rutas:
        if not ruta.is_file():
            ruta = CUDA / ruta.name
        es_ptx = ruta.suffix == ".ptx"
        ptx = ruta.read_text() if es_ptx else compilar(ruta, defs, args.detalle)
        pactado = {} if es_ptx else contratos(ruta.read_text())
        for nombre, r in auditar(ptx).items():
            if args.entrada and nombre != args.entrada:
                continue
            c = pactado.get(nombre)
            if c is None:
                estado = "FALTA" if args.estricto else "-"
                malo |= args.estricto
            else:
                pasa = [k for k in CLASES if r[k] > c[k]]
                estado = "ok" if not pasa else "SUPERA " + ",".join(pasa)
                malo |= bool(pasa)
            print(
                f"{nombre:<24} {r['aritmetica']:>5} {r['conversion']:>5} "
                f"{r['comparacion']:>5} {r['tensor']:>5} {r['movimiento']:>5} "
                f"{r['f64']:>4}  {estado}"
            )
            lineas = r.pop("lineas")
            if args.detalle:
                for (loc, op), n in sorted(lineas.items()):
                    print(f"    {loc:<28} {n:>4} x {op}")
            filas.append(
                dict(archivo=ruta.name, entrada=nombre, defs=" ".join(defs), **r)
            )
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(filas, indent=1))
    return int(malo)


if __name__ == "__main__":
    sys.exit(main())
