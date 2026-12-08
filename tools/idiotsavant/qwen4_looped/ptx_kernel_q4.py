"""PTX de un kernel propio del Qwen4, para leerlo y dejarlo en el repositorio.

Compila el ``.cu`` como ptx_lab (``nvcc -ptx -arch=sm_86 -O3 --use_fast_math``; sin
placa), guarda el PTX en ``docs/idiotsavant/qwen4_looped/ptx/<archivo>_sm86.ptx`` y da
por entrada: registros, derrame y shared de ``ptxas -v``, lineas del PTX, cuenta de
instrucciones por operacion y el punto flotante contra el contrato del ``.cu``
(``ptx_sin_fp``). Es para la regla "hay que revisar siempre el ptx y dejarlo ahi": la
lectura linea por linea va en la nota ``.md`` de esa carpeta.

    lanzar_q4.py herramienta ptx_kernel --fondo -- sk94_moe_entero.cu

Filas ``fila ptxk ...`` (las toma el panel); la ultima, ``fila ptx_kernel ok|MAL``.
"""

import argparse
import collections
import hashlib
import os
import pathlib
import re
import sys

RAIZ = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "tools" / "idiotsavant"))
DESTINO = RAIZ / "docs" / "idiotsavant" / "qwen4_looped" / "ptx"
_CUDA = "/usr/local/cuda/bin"
_ENTRADA = re.compile(r"^\.visible \.entry (\w+)\(", re.M)
_INSTR = re.compile(r"^\s*(?:@!?%p\d+\s+)?([a-z][\w.:]*)\s")

_mal: list = []


def fila(texto: str, mal: bool = False) -> None:
    if mal:
        _mal.append(texto)
    print(f"fila ptxk {texto}", flush=True)


def cuerpos(ptx: str) -> dict[str, str]:
    """{entrada: su texto} (de su ``.visible .entry`` a la siguiente)."""
    marcas = list(_ENTRADA.finditer(ptx))
    return {m.group(1): ptx[m.start():(marcas[i + 1].start()
                                       if i + 1 < len(marcas) else len(ptx))]
            for i, m in enumerate(marcas)}


def cuenta(texto: str) -> collections.Counter:
    """Instrucciones por operacion (sin directivas, etiquetas ni declaraciones)."""
    c: collections.Counter = collections.Counter()
    for linea in texto.splitlines():
        linea = linea.replace("{", " ").strip()
        m = _INSTR.match(linea + " ")
        if m and not linea.startswith((".", "//", "$")) and not linea.endswith(":"):
            c[m.group(1).rstrip(";")] += 1
    return c


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("archivo", help=".cu de vllm/idiotsavant/kernels/cuda")
    ap.add_argument("--destino", default=str(DESTINO))
    a = ap.parse_args()
    os.environ["PATH"] = f"{_CUDA}:{os.environ.get('PATH', '')}"

    import ptx_sin_fp

    from vllm.idiotsavant.kernels.ptx_lab import Kernel, ruta_cu

    src = ruta_cu(a.archivo)
    fuente = src.read_text()
    nombres = re.findall(r"//\s*PTX-FP\s+(\w+)\s*:", fuente)
    if not nombres:
        fila(f"{src.name}: sin lineas // PTX-FP (no se sabe que entradas mirar)", True)
        print("fila ptx_kernel MAL")
        return 1
    k0 = Kernel(src.name, nombres[0])
    ptx = k0.ptx(forzar=True)
    destino = pathlib.Path(a.destino)
    destino.mkdir(parents=True, exist_ok=True)
    salida = destino / f"{src.stem}_sm86.ptx"
    salida.write_text(ptx)
    fila(f"{src.name}: PTX en {salida} ({len(ptx.splitlines())} lineas, sha256 "
         f"{hashlib.sha256(ptx.encode()).hexdigest()[:16]}; fuente sha256 "
         f"{hashlib.sha256(fuente.encode()).hexdigest()[:16]})")

    partes = cuerpos(ptx)
    medido = ptx_sin_fp.auditar(ptx)
    pactado = ptx_sin_fp.contratos(fuente)
    pactado_s = ptx_sin_fp.contratos(fuente, "SASS-FP", ptx_sin_fp.CLASES_SASS)
    sass = ptx_sin_fp.desensamblar(ptx, False)[0] if ptx_sin_fp.hay_sass() else ""
    medido_s = ptx_sin_fp.auditar_sass(sass)
    if not sass:
        fila("sin ptxas o cuobjdump: no se audita el SASS", True)
    for n in nombres:
        if n not in partes:
            fila(f"{n}: no esta en el PTX", True)
            continue
        r = Kernel(src.name, n).recursos()
        derrame = r["derrame_st"] + r["derrame_ld"]
        fila(f"{n}: {r['registros']} registros, derrame {derrame} B, pila "
             f"{r['stack']} B, shared {r['smem']} B; "
             f"{len(partes[n].splitlines())} lineas de PTX",
             derrame > 0 or r["registros"] == 0)
        c = cuenta(partes[n])
        fila(f"{n}: {sum(c.values())} instrucciones: "
             + ", ".join(f"{op} {v}" for op, v in c.most_common()))
        fp = medido[n]
        e1, m1 = ptx_sin_fp.veredicto(fp, pactado.get(n), ptx_sin_fp.CLASES, True)
        s = medido_s.get(n)
        e2, m2 = ptx_sin_fp.veredicto(s, pactado_s.get(n), ptx_sin_fp.CLASES_SASS,
                                      True)
        ops_ptx = ", ".join(f"{op} {v}" for (_, op), v in sorted(fp["lineas"].items()))
        ops_sass = ", ".join(f"{op} {v}" for op, v in sorted(s["ops"].items())) if s \
            else "-"
        fila(f"{n}: FP del PTX " + " ".join(f"{k}={fp[k]}" for k in ptx_sin_fp.CLASES)
             + f" f64={fp['f64']} ({e1}); SASS "
             + (" ".join(f"{k}={s[k]}" for k in ptx_sin_fp.CLASES_SASS) if s else "-")
             + f" ({e2}); operaciones: {ops_ptx}; SASS: {ops_sass}",
             m1 or m2 or fp["f64"] > 0)
    print(f"fila ptx_kernel {'MAL' if _mal else 'ok'}", flush=True)
    return int(bool(_mal))


if __name__ == "__main__":
    sys.exit(main())
