"""Interprete de PTX en CPU: corre los kernels ``.cu`` del fork sin GPU.

BORRADOR SIN TERMINAR. Se corto a mitad de escribir: no se probo, no tiene tests y
puede no importar. Queda guardado para retomarlo; no usarlo para validar kernels.

Compila como ptx_lab (``nvcc -ptx -arch=sm_86 -O3 --use_fast_math``) y ejecuta el PTX con
numpy, todos los hilos de todos los bloques a la vez (SIMT: en cada paso corre el bloque
basico de menor PC para los hilos que estan parados en el). Sirve para comparar un kernel
contra su emulacion entera antes de tocar la placa.

    k = KernelCPU("sk44_qsa_decode.cu", "sk44_qsa_decode", defs=(), warps=8)
    k.lanzar((gx, gy), [pool, ids, salida, 3], shared=0)   # arreglos numpy = punteros
    assert not k.inexactos        # ninguna instruccion sin garantia de bits corrio
    print(k.cuenta.most_common(5))  # instrucciones dinamicas por opcode

Lo que hace y lo que no:

- Lo entero es exacto segun la PTX ISA (desplazamientos saturados al ancho, division
  truncada, extension de signo, mma s8/u8/s4/u4 con y sin satfinite, ldmatrix, shfl...).
  Una instruccion, modificador o directiva sin implementar levanta NotImplementedError
  con la linea del PTX: nunca se saltea ni se aproxima.
- Memoria con limites: cada arreglo es una region propia; leer o escribir afuera, sin
  alinear o en el espacio equivocado levanta ErrorMemoria con entrada, hilo, linea y
  direccion. La shared es por bloque y arranca con basura, como en la placa.
- Punto flotante: add/sub/mul/fma/div/sqrt con redondeo explicito y las conversiones son
  IEEE exactas. Lo que la placa no garantiza bit a bit (``.approx``, ``div.full``, mma
  flotante, add/mul sin modificador que ptxas puede fundir en fma, subnormales con
  ``.ftz``, satfinite que depende del orden) queda contado en ``inexactos``.
- Division entera por cero o MIN / -1 levanta ErrorPTX (la ISA lo deja sin especificar).
- ``cp.async`` copia en el acto: no detecta una lectura anterior al ``wait_group``.

No depende de CUDA en tiempo de ejecucion; solo de numpy, y de nvcc para compilar.
"""

import collections
import ctypes
import functools
import os
import pathlib
import re
import shutil
import subprocess
import tempfile

import numpy as np

CUDA = pathlib.Path(__file__).resolve().parents[2] / "vllm/idiotsavant/kernels/cuda"
ARCH = 86
MEMORIA_REGISTROS = 768 << 20
_UINT = {8: np.uint8, 16: np.uint16, 32: np.uint32, 64: np.uint64}
_SINT = {8: np.int8, 16: np.int16, 32: np.int32, 64: np.int64}
_FLT = {16: np.float16, 32: np.float32, 64: np.float64}
_TODOS = slice(None)


class ErrorPTX(RuntimeError):
    """Fallo al ejecutar un PTX; el mensaje lleva entrada, linea e hilo si se saben."""

    linea = None
    hilo = None
    direccion = None


class ErrorMemoria(ErrorPTX):
    """Acceso fuera de una region, sin alinear o en el espacio de estado equivocado."""


class ErrorSimt(ErrorPTX):
    """Instruccion colectiva o barrera que el warp o el bloque no puede completar."""


class Tipo:
    """Tipo de instruccion PTX: clase (u, s, b, f), bits y dtypes de numpy."""

    __slots__ = ("nombre", "clase", "bits", "dt", "du")

    def __init__(self, nombre):
        self.nombre = nombre
        self.clase, self.bits = nombre[0], int(nombre[1:])
        self.du = _UINT[self.bits]
        self.dt = {"s": _SINT, "f": _FLT}.get(self.clase, _UINT)[self.bits]

    def __repr__(self):
        return "." + self.nombre


_TIPOS = {
    c + str(b): Tipo(c + str(b))
    for c, anchos in (("b", _UINT), ("u", _UINT), ("s", _SINT), ("f", _FLT))
    for b in anchos
}


def _no(ins, que):
    """Levanta NotImplementedError nombrando lo que falta y la linea del PTX."""
    raise NotImplementedError(
        f"ptx_cpu: {que} sin implementar (linea {ins.linea}: {ins.texto})"
    )


# ── lexico ────────────────────────────────────────────────────────────────────────

_TOK = re.compile(
    r"""(?P<esp>[ \t\r\f]+)|(?P<nl>\n)|(?P<com>//[^\n]*|/\*.*?\*/)|(?P<cad>"[^"\n]*")
    |(?P<num>0[xX][0-9a-fA-F]+U?|0[fF][0-9a-fA-F]{8}|0[dD][0-9a-fA-F]{16}|0[bB][01]+U?
        |\d+\.\d*(?:[eE][-+]?\d+)?|\d+U?)
    |(?P<id>[%$A-Za-z_.][\w$.]*(?:::[\w$]+)*)|(?P<sig>[{}()\[\],;:=+\-|@!<>])""",
    re.X | re.S,
)


def _tokens(texto):
    """Lista de (clase, texto, linea); los comentarios y blancos no salen."""
    toks, linea, pos, n = [], 1, 0, len(texto)
    while pos < n:
        m = _TOK.match(texto, pos)
        if m is None:
            raise ErrorPTX(f"ptx_cpu: caracter inesperado {texto[pos]!r} (linea {linea})")
        clase = m.lastgroup
        if clase == "nl":
            linea += 1
        elif clase == "com":
            linea += m.group().count("\n")
        elif clase != "esp":
            toks.append((clase, m.group(), linea))
        pos = m.end()
    toks.append(("eof", "", linea))
    return toks


class Reg:
    """Operando registro: indice dentro de la funcion."""

    __slots__ = ("i",)

    def __init__(self, i):
        self.i = i


class Inm:
    """Literal entero o flotante tal como viene en el PTX."""

    __slots__ = ("texto",)

    def __init__(self, texto):
        self.texto = texto


class Nom:
    """Nombre sin resolver: etiqueta, variable, funcion o registro especial."""

    __slots__ = ("nombre",)

    def __init__(self, nombre):
        self.nombre = nombre


class VarP:
    """Variable ``.param`` (formal de la funcion o temporal de una llamada)."""

    __slots__ = ("i",)

    def __init__(self, i):
        self.i = i


class Mem:
    """Direccion ``[base+desp]``; la base es Reg, Nom, VarP o None (absoluta)."""

    __slots__ = ("base", "desp")

    def __init__(self, base, desp):
        self.base, self.desp = base, desp


class Vec:
    __slots__ = ("elems",)

    def __init__(self, elems):
        self.elems = elems


class Lista(Vec):
    """Lista entre parentesis de una llamada."""


class Par:
    """Dos destinos ``a|b``."""

    __slots__ = ("a", "b")

    def __init__(self, a, b):
        self.a, self.b = a, b


class Negado:
    __slots__ = ("op",)

    def __init__(self, op):
        self.op = op


class Instr:
    __slots__ = ("op", "base", "mods", "args", "pred", "neg", "linea", "texto", "fuente")

    def __init__(self, op, args, pred, neg, linea, texto, fuente):
        self.op, self.args, self.pred, self.neg = op, args, pred, neg
        partes = op.split(".")
        self.base, self.mods = partes[0], partes[1:]
        self.linea, self.texto, self.fuente = linea, texto, fuente


class Variable:
    """Variable direccionable: de modulo (global/const/shared) o de funcion."""

    __slots__ = ("nombre", "espacio", "alinea", "tam", "datos", "externa", "linea")

    def __init__(self, nombre, espacio, alinea, tam, datos, externa, linea):
        self.nombre, self.espacio, self.alinea, self.tam = nombre, espacio, alinea, tam
        self.datos, self.externa, self.linea = datos, externa, linea


class Funcion:
    """Una ``.entry`` o ``.func`` ya separada en instrucciones."""

    def __init__(self, nombre, es_entrada):
        self.nombre, self.es_entrada = nombre, es_entrada
        self.formales, self.retornos = [], []   # indices en pvars
        self.pvars = []          # (nombre, tam)
        self.regs = []           # (bits, es_pred)
        self.instrs = []
        self.etiquetas = {}      # nombre -> indice de instruccion
        self.tablas = {}         # etiqueta -> destinos de .branchtargets
        self.variables = {}      # locales y shared declaradas adentro
        self.maxntid = None
        self.definida = False


class Modulo:
    def __init__(self):
        self.funciones, self.variables, self.archivos = {}, {}, {}


_ESPACIOS = (".global", ".const", ".shared", ".local")
_RENDIMIENTO = (".maxntid", ".reqntid", ".minnctapersm", ".maxnctapersm", ".maxnreg")


class _Analizador:
    """PTX -> Modulo. Las directivas que no conoce levantan NotImplementedError."""

    def __init__(self, texto):
        self.t = _tokens(texto)
        self.i = 0
        self.mod = Modulo()
        self.fuente = None

    def ver(self, k=0):
        return self.t[min(self.i + k, len(self.t) - 1)]

    def toma(self, esperado=None):
        tok = self.t[self.i]
        if esperado is not None and tok[1] != esperado:
            raise ErrorPTX(
                f"ptx_cpu: se esperaba {esperado!r} y vino {tok[1]!r} (linea {tok[2]})"
            )
        self.i += 1
        return tok

    def _resto_de_linea(self):
        linea = self.t[self.i - 1][2]
        while self.ver()[0] != "eof" and self.ver()[2] == linea:
            self.i += 1

    def _saltar_llaves(self):
        self.toma("{")
        hondo = 1
        while hondo:
            tok = self.toma()
            if tok[0] == "eof":
                raise ErrorPTX("ptx_cpu: llave sin cerrar")
            hondo += (tok[1] == "{") - (tok[1] == "}")

    def modulo(self):
        externa = False
        while self.ver()[0] != "eof":
            tok = self.toma()
            d = tok[1]
            if d in (".version", ".target", ".file"):
                if d == ".file" and self.ver()[0] == "num" and self.ver(1)[0] == "cad":
                    self.mod.archivos[self.ver()[1]] = self.ver(1)[1].strip('"')
                self._resto_de_linea()
            elif d == ".address_size":
                if self.toma()[1] != "64":
                    raise NotImplementedError("ptx_cpu: .address_size distinto de 64")
            elif d == ".section":
                self.toma()
                self._saltar_llaves()
            elif d in (".extern", ".visible", ".weak", ".common"):
                externa = d == ".extern"
                continue
            elif d in (".global", ".const", ".shared"):
                v = self._variable(d[1:], externa, tok[2])
                self.mod.variables[v.nombre] = v
            elif d in (".entry", ".func"):
                self._funcion(d == ".entry")
            else:
                raise NotImplementedError(
                    f"ptx_cpu: directiva {d} sin implementar (linea {tok[2]})"
                )
            externa = False
        return self.mod

    def _variable(self, espacio, externa, linea):
        alinea = None
        if self.ver()[1] == ".align":
            self.toma()
            alinea = int(self.toma()[1])
        tnom = self.toma()[1]
        if tnom[1:] not in _TIPOS:
            raise NotImplementedError(
                f"ptx_cpu: variable de tipo {tnom} sin implementar (linea {linea})"
            )
        tipo = _TIPOS[tnom[1:]]
        nombre = self.toma()[1]
        cuenta, incompleta = 1, False
        while self.ver()[1] == "[":
            self.toma()
            if self.ver()[1] == "]":
                incompleta = True
            else:
                cuenta *= int(self.toma()[1])
            self.toma("]")
        tam = None if incompleta else cuenta * tipo.bits // 8
        datos = None
        if self.ver()[1] == "=":
            self.toma()
            datos = self._inicial(tipo, linea)
            if tam is None:
                tam = len(datos)
            if len(datos) > tam:
                raise ErrorPTX(f"ptx_cpu: inicializador mas largo que {nombre}")
            datos = datos + bytes(tam - len(datos))
        self.toma(";")
        return Variable(nombre, espacio, alinea or tipo.bits // 8, tam, datos, externa,
                        linea)

    def _inicial(self, tipo, linea):
        vals, hondo = [], 0
        while True:
            tok = self.ver()
            if tok[1] == "{":
                hondo += 1
            elif tok[1] == "}":
                hondo -= 1
            elif tok[1] == ",":
                pass
            elif tok[1] == ";" and hondo == 0:
                break
            elif tok[0] == "num" or tok[1] == "-":
                signo = ""
                if tok[1] == "-":
                    self.toma()
                    signo = "-"
                vals.append(_literal(signo + self.ver()[1], tipo))
            else:
                raise NotImplementedError(
                    f"ptx_cpu: inicializador {tok[1]!r} sin implementar (linea {linea})"
                )
            self.toma()
            if hondo == 0 and vals and self.ver()[1] == ";":
                break
        return np.array(vals, dtype=tipo.dt).tobytes()

    def _params(self, f):
        """Lista ``( .param ... , ... )`` -> indices en f.pvars."""
        self.toma("(")
        idx = []
        while self.ver()[1] != ")":
            if self.ver()[1] == ",":
                self.toma()
                continue
            idx.append(self._param(f))
        self.toma(")")
        return idx

    def _param(self, f):
        tok = self.toma(".param")
        tnom, cuenta = None, 1
        while self.ver()[0] == "id" and self.ver()[1].startswith("."):
            d = self.toma()[1]
            if d == ".align":
                self.toma()
            elif d == ".ptr":
                while self.ver()[1] in _ESPACIOS or self.ver()[1] == ".align":
                    if self.toma()[1] == ".align":
                        self.toma()
            elif d[1:] in _TIPOS:
                tnom = d[1:]
            else:
                raise NotImplementedError(
                    f"ptx_cpu: atributo de .param {d} sin implementar (linea {tok[2]})"
                )
        nombre = self.toma()[1]
        while self.ver()[1] == "[":
            self.toma()
            cuenta *= int(self.toma()[1])
            self.toma("]")
        f.pvars.append((nombre, cuenta * _TIPOS[tnom].bits // 8))
        return len(f.pvars) - 1, nombre

    def _funcion(self, es_entrada):
        f = Funcion("", es_entrada)
        ambito = {}
        if not es_entrada and self.ver()[1] == "(":
            for i, nombre in self._params(f):
                f.retornos.append(i)
                ambito[nombre] = VarP(i)
        f.nombre = self.toma()[1]
        if self.ver()[1] == "(":
            for i, nombre in self._params(f):
                f.formales.append(i)
                ambito[nombre] = VarP(i)
        while self.ver()[1] not in ("{", ";"):
            tok = self.toma()
            if tok[1] in _RENDIMIENTO:
                nums = []
                while self.ver()[0] == "num" or self.ver()[1] == ",":
                    if self.ver()[0] == "num":
                        nums.append(int(self.ver()[1]))
                    self.toma()
                if tok[1] == ".maxntid":
                    f.maxntid = nums
            elif tok[1] == ".noreturn":
                pass
            else:
                raise NotImplementedError(
                    f"ptx_cpu: directiva {tok[1]} sin implementar (linea {tok[2]})"
                )
        previa = self.mod.funciones.get(f.nombre)
        if self.ver()[1] == ";":
            self.toma()
            if previa is None:
                self.mod.funciones[f.nombre] = f
            return
        self.toma("{")
        f.definida = True
        self._cuerpo(f, [ambito])
        self.mod.funciones[f.nombre] = f

    def _resuelve(self, nombre, ambitos):
        for a in reversed(ambitos):
            if nombre in a:
                return a[nombre]
        return Nom(nombre)

    def _cuerpo(self, f, ambitos):
        ambitos.append({})
        while True:
            tok = self.toma()
            txt = tok[1]
            if tok[0] == "eof":
                raise ErrorPTX(f"ptx_cpu: {f.nombre} no cierra la llave")
            if txt == "}":
                ambitos.pop()
                if len(ambitos) == 1:
                    return
            elif txt == "{":
                ambitos.append({})
            elif txt == ".reg":
                self._reg(f, ambitos[-1], tok[2])
            elif txt == ".param":
                self.i -= 1
                i, nombre = self._param(f)
                ambitos[-1][nombre] = VarP(i)
                self.toma(";")
            elif txt in (".local", ".shared"):
                v = self._variable(txt[1:], False, tok[2])
                f.variables[v.nombre] = v
            elif txt == ".pragma":
                cad = self.toma()[1]
                if cad != '"nounroll"':
                    raise NotImplementedError(
                        f"ptx_cpu: .pragma {cad} sin implementar (linea {tok[2]})"
                    )
                self.toma(";")
            elif txt == ".loc":
                if self.ver()[0] == "num" and self.ver(1)[0] == "num":
                    arch = self.mod.archivos.get(self.ver()[1], "?")
                    self.fuente = f"{pathlib.Path(arch).name}:{self.ver(1)[1]}"
                self._resto_de_linea()
            elif tok[0] == "id" and self.ver()[1] == ":":
                self.toma()
                if self.ver()[1] == ".branchtargets":
                    self.toma()
                    dest = []
                    while self.ver()[1] != ";":
                        if self.ver()[1] != ",":
                            dest.append(self.ver()[1])
                        self.toma()
                    self.toma()
                    f.tablas[txt] = dest
                else:
                    f.etiquetas[txt] = len(f.instrs)
            elif txt == "@" or (tok[0] == "id" and not txt.startswith(".")):
                self._instruccion(f, tok, ambitos)
            else:
                raise NotImplementedError(
                    f"ptx_cpu: {txt!r} sin implementar en {f.nombre} (linea {tok[2]})"
                )

    def _reg(self, f, ambito, linea):
        tnom = self.toma()[1][1:]
        if tnom != "pred" and tnom not in _TIPOS:
            raise NotImplementedError(
                f"ptx_cpu: .reg .{tnom} sin implementar (linea {linea})"
            )
        bits = 1 if tnom == "pred" else _TIPOS[tnom].bits
        while True:
            nombre = self.toma()[1]
            if self.ver()[1] == "<":
                self.toma()
                n = int(self.toma()[1])
                self.toma(">")
                nombres = [f"{nombre}{k}" for k in range(n)]
            else:
                nombres = [nombre]
            for nm in nombres:
                ambito[nm] = Reg(len(f.regs))
                f.regs.append((bits, tnom == "pred"))
            if self.toma()[1] == ";":
                return

    def _instruccion(self, f, tok, ambitos):
        pred, neg = None, False
        if tok[1] == "@":
            if self.ver()[1] == "!":
                self.toma()
                neg = True
            pred = self._resuelve(self.toma()[1], ambitos)
            if not isinstance(pred, Reg):
                raise ErrorPTX(f"ptx_cpu: predicado desconocido (linea {tok[2]})")
            tok = self.toma()
        op, ini = tok[1], self.i
        grupos, actual, hondo = [], [], 0
        while True:
            t = self.toma()
            if t[0] == "eof":
                raise ErrorPTX(f"ptx_cpu: instruccion sin ';' (linea {tok[2]})")
            if t[1] == ";" and hondo == 0:
                break
            hondo += (t[1] in "{[(") - (t[1] in "}])") if t[0] == "sig" else 0
            if t[1] == "," and hondo == 0:
                grupos.append(actual)
                actual = []
            else:
                actual.append(t)
        if actual:
            grupos.append(actual)
        texto = op + " " + "".join(
            (" " if x[1] == "," else "") + x[1] for x in self.t[ini:self.i - 1]
        ).replace(", ", ", ")
        args = [self._operando(g, ambitos, tok[2]) for g in grupos]
        f.instrs.append(Instr(op, args, pred, neg, tok[2], texto, self.fuente))

    def _operando(self, toks, ambitos, linea):
        t0 = toks[0]
        if t0[1] == "[":
            return self._direccion(toks[1:-1], ambitos, linea)
        if t0[1] in ("{", "("):
            elems, actual, hondo = [], [], 0
            for t in toks[1:-1]:
                hondo += (t[1] in "{[(") - (t[1] in "}])") if t[0] == "sig" else 0
                if t[1] == "," and hondo == 0:
                    elems.append(self._operando(actual, ambitos, linea))
                    actual = []
                else:
                    actual.append(t)
            if actual:
                elems.append(self._operando(actual, ambitos, linea))
            return (Vec if t0[1] == "{" else Lista)(elems)
        if t0[1] == "!":
            return Negado(self._operando(toks[1:], ambitos, linea))
        barras = [k for k, t in enumerate(toks) if t[1] == "|"]
        if barras:
            k = barras[0]
            return Par(self._operando(toks[:k], ambitos, linea),
                       self._operando(toks[k + 1:], ambitos, linea))
        if t0[0] == "num" or t0[1] in "+-":
            return Inm("".join(t[1] for t in toks))
        if t0[0] == "id" and len(toks) == 1:
            return self._resuelve(t0[1], ambitos)
        raise NotImplementedError(
            "ptx_cpu: operando "
            + " ".join(t[1] for t in toks)
            + f" sin implementar (linea {linea})"
        )

    def _direccion(self, toks, ambitos, linea):
        if not toks:
            raise ErrorPTX(f"ptx_cpu: direccion vacia (linea {linea})")
        base, resto = None, toks
        if toks[0][0] == "id":
            base, resto = self._resuelve(toks[0][1], ambitos), toks[1:]
        desp = 0
        if resto:
            txt = "".join(t[1] for t in resto)
            m = re.fullmatch(r"([+-]*)(0[xX][0-9a-fA-F]+|\d+)", txt)
            if m is None:
                raise NotImplementedError(
                    f"ptx_cpu: direccion [{txt}] sin implementar (linea {linea})"
                )
            desp = int(m.group(2), 0) * (-1 if m.group(1).count("-") % 2 else 1)
        return Mem(base, desp)


def _literal(texto, tipo):
    """Valor de un literal PTX como escalar numpy del tipo de la instruccion."""
    neg = texto.count("-") % 2 == 1
    t = texto.lstrip("+-")
    if t[:2] in ("0f", "0F", "0d", "0D") and len(t) in (10, 18):
        ancho = np.uint32 if t[1] in "fF" else np.uint64
        v = np.array(int(t[2:], 16), dtype=ancho).view(_FLT[8 * ancho().nbytes])[()]
        v = -v if neg else v
        if tipo.clase != "f":
            raise ErrorPTX(f"ptx_cpu: literal flotante {texto} en instruccion {tipo}")
        return np.array(v).astype(tipo.dt)[()]
    if "." in t or (("e" in t or "E" in t) and t[:2] not in ("0x", "0X")):
        if tipo.clase != "f":
            raise ErrorPTX(f"ptx_cpu: literal flotante {texto} en instruccion {tipo}")
        return tipo.dt(-float(t) if neg else float(t))
    t = t.rstrip("U")
    if t[:2] in ("0x", "0X"):
        v = int(t, 16)
    elif t[:2] in ("0b", "0B"):
        v = int(t[2:], 2)
    elif len(t) > 1 and t[0] == "0":
        v = int(t, 8)
    else:
        v = int(t)
    v = -v if neg else v
    if tipo.clase == "f":
        raise ErrorPTX(f"ptx_cpu: literal entero {texto} en instruccion {tipo}")
    return np.array(v & ((1 << tipo.bits) - 1), dtype=tipo.du).view(tipo.dt)[()]


@functools.lru_cache(maxsize=64)
def analizar(texto):
    """PTX (texto) -> Modulo, con cache: varias entradas comparten el analisis."""
    return _Analizador(texto).modulo()


# ── memoria ───────────────────────────────────────────────────────────────────────

_BASE_SHARED = 0x0001_0000
_BASE_LOCAL = 0x0080_0000_0000
_BASE_MODULO = 0x0100_0000_0000
_BASE_ARGS = 0x7F00_0000_0000
_PASO_ARGS = 1 << 36
_HUECO = 4096
_ESPACIO_DE = {"global": ("global",), "const": ("const",), "shared": ("shared",),
               "local": ("local",), None: ("global", "const", "shared", "local")}


class Puntero:
    """Argumento puntero al medio de un arreglo: ``Puntero(arr, bytes)``."""

    def __init__(self, arreglo, desplazamiento=0):
        self.arreglo, self.desplazamiento = arreglo, int(desplazamiento)


class Region:
    """Tramo mapeado: global (1 copia), shared (por bloque) o local (por hilo)."""

    __slots__ = ("base", "tam", "clase", "nombre", "datos", "lectura", "por", "_v")

    def __init__(self, base, tam, clase, nombre, datos, lectura=False, por=None):
        self.base, self.tam, self.clase, self.nombre = base, tam, clase, nombre
        self.datos, self.lectura, self.por = datos, lectura, por
        self._v = {}

    def vista(self, nb):
        v = self._v.get(nb)
        if v is None:
            d = self.datos
            if self.por is None:
                d = d[: self.tam // nb * nb]
            v = self._v[nb] = d.view(_UINT[8 * nb])
        return v


class Memoria:
    """Regiones de un lanzamiento; todo acceso se valida contra ellas."""

    def __init__(self, regiones):
        self.regiones = sorted(regiones, key=lambda r: r.base)
        self.bases = np.array([r.base for r in self.regiones], dtype=np.uint64)
        self.fines = np.array([r.base + r.tam for r in self.regiones], dtype=np.uint64)
        self._pybases = [r.base for r in self.regiones]

    def _una(self, dirs, nb, espacio, alin, escribe):
        """Region unica que contiene todos los accesos, o None si hay que ir lento."""
        a0 = int(dirs.flat[0]) if isinstance(dirs, np.ndarray) else int(dirs)
        lo, hi = 0, len(self._pybases)
        while lo < hi:
            mid = (lo + hi) // 2
            if self._pybases[mid] <= a0:
                lo = mid + 1
            else:
                hi = mid
        if lo == 0:
            return None, None
        r = self.regiones[lo - 1]
        if r.tam < nb or r.clase not in _ESPACIO_DE[espacio] or (escribe and r.lectura):
            return None, None
        off = dirs - np.uint64(r.base)
        if isinstance(off, np.ndarray):
            if off.max() > r.tam - nb or (alin > 1 and (off & np.uint64(alin - 1)).any()):
                return None, None
            return r, off.view(np.int64)
        off = int(off)
        if off > r.tam - nb or off % alin:
            return None, None
        return r, off

    def _falla(self, e, s, dirs, nb, espacio, alin, escribe):
        """Arma el ErrorMemoria del primer hilo que accede mal (o None si no hay)."""
        tids = e.idx[s]
        d = np.broadcast_to(np.asarray(dirs, dtype=np.uint64), tids.shape)
        k = np.searchsorted(self.bases, d, side="right").astype(np.int64) - 1
        ok = k >= 0
        kk = np.maximum(k, 0)
        ok &= d + np.uint64(nb) <= self.fines[kk]
        clases = np.array([r.clase in _ESPACIO_DE[espacio] for r in self.regiones])
        solo = np.array([r.lectura for r in self.regiones])
        mal_esp = ok & ~clases[kk]
        mal_lec = ok & clases[kk] & solo[kk] if escribe else np.zeros_like(ok)
        mal_ali = ok & ((d - self.bases[kk]) % np.uint64(alin) != 0)
        malos = ~ok | mal_esp | mal_lec | mal_ali
        if not malos.any():
            return None, k
        j = int(np.flatnonzero(malos)[0])
        a = int(d[j])
        que = "escritura" if escribe else "lectura"
        if not ok[j]:
            cerca = min(self.regiones, key=lambda r: min(abs(a - r.base),
                                                         abs(a - r.base - r.tam)))
            rel = a - cerca.base
            donde = (f"{rel - cerca.tam} bytes despues del fin" if rel >= cerca.tam
                     else f"{-rel} bytes antes del inicio" if rel < 0
                     else f"en el byte {rel} y se pasa del fin")
            detalle = (f"fuera de limites: {donde} de '{cerca.nombre}' "
                       f"({cerca.clase}, {cerca.tam} bytes)")
        else:
            r = self.regiones[int(k[j])]
            if mal_esp[j]:
                detalle = (f"espacio equivocado: la instruccion es .{espacio} y la "
                           f"direccion cae en '{r.nombre}' ({r.clase})")
            elif mal_ali[j]:
                detalle = (f"sin alinear a {alin} bytes: byte {a - r.base} de "
                           f"'{r.nombre}'")
            else:
                detalle = f"sobre '{r.nombre}', que es de solo lectura"
        err = ErrorMemoria(f"{que} de {nb} bytes en 0x{a:x} {detalle}")
        err.hilo, err.direccion = int(tids[j]), a
        return err, k

    def _grupos(self, e, s, dirs, nb, espacio, alin, escribe):
        """Camino lento: valida y devuelve [(region, posiciones, desplazamientos)]."""
        err, k = self._falla(e, s, dirs, nb, espacio, alin, escribe)
        if err is not None:
            raise err
        d = np.broadcast_to(np.asarray(dirs, dtype=np.uint64), k.shape)
        return [(self.regiones[int(i)], np.flatnonzero(k == i),
                 (d[k == i] - self.bases[int(i)]).view(np.int64)) for i in np.unique(k)]

    @staticmethod
    def _filas(e, s, r, pos=None):
        f = e.fila[s] if r.por == "bloque" else e.idx[s]
        return f if pos is None else f[pos]

    def leer(self, e, s, dirs, nb, espacio, alin=None):
        """Valor sin signo de ``nb`` bytes por hilo de la seleccion ``s``."""
        alin = alin or nb
        r, off = self._una(dirs, nb, espacio, alin, False)
        if r is not None:
            if nb > 1:
                off = off >> (nb.bit_length() - 1)
            if r.por is None:
                return r.vista(nb)[off]
            return r.vista(nb)[self._filas(e, s, r), off]
        n = e.idx[s].shape[0]
        sal = np.empty(n, dtype=_UINT[8 * nb])
        for r, pos, off in self._grupos(e, s, dirs, nb, espacio, alin, False):
            off = off >> (nb.bit_length() - 1)
            if r.por is None:
                sal[pos] = r.vista(nb)[off]
            else:
                sal[pos] = r.vista(nb)[self._filas(e, s, r, pos), off]
        return sal

    def escribir(self, e, s, dirs, nb, espacio, val, alin=None):
        """Guarda ``val`` (sin signo, ``nb`` bytes) por hilo de la seleccion."""
        alin = alin or nb
        r, off = self._una(dirs, nb, espacio, alin, True)
        if r is not None:
            if nb > 1:
                off = off >> (nb.bit_length() - 1)
            if r.por is None:
                r.vista(nb)[off] = val
            else:
                r.vista(nb)[self._filas(e, s, r), off] = val
            return
        n = e.idx[s].shape[0]
        val = np.broadcast_to(val, (n,))
        for r, pos, off in self._grupos(e, s, dirs, nb, espacio, alin, True):
            off = off >> (nb.bit_length() - 1)
            if r.por is None:
                r.vista(nb)[off] = val[pos]
            else:
                r.vista(nb)[self._filas(e, s, r, pos), off] = val[pos]

    def leer_bytes(self, e, s, dirs, nb, espacio, alin):
        """Matriz [hilos, nb] de bytes (para cp.async y accesos anchos)."""
        n = e.idx[s].shape[0]
        d = np.broadcast_to(np.asarray(dirs, dtype=np.uint64), (n,))
        sal = np.empty((n, nb), dtype=np.uint8)
        col = np.arange(nb, dtype=np.int64)
        for r, pos, off in self._grupos(e, s, d, nb, espacio, alin, False):
            if r.por is None:
                sal[pos] = r.datos[off[:, None] + col]
            else:
                sal[pos] = r.datos[self._filas(e, s, r, pos)[:, None], off[:, None] + col]
        return sal

    def escribir_bytes(self, e, s, dirs, nb, espacio, alin, val):
        n = e.idx[s].shape[0]
        d = np.broadcast_to(np.asarray(dirs, dtype=np.uint64), (n,))
        col = np.arange(nb, dtype=np.int64)
        for r, pos, off in self._grupos(e, s, d, nb, espacio, alin, True):
            if r.por is None:
                r.datos[off[:, None] + col] = val[pos]
            else:
                r.datos[self._filas(e, s, r, pos)[:, None], off[:, None] + col] = val[pos]


class Estado:
    """Hilos de una tanda de bloques: registros, PC, identidad y memoria propia."""

    def __init__(self, prog, grid, bloque, cta0, ncta):
        bx, by, bz = bloque
        t_real = bx * by * bz
        self.T = T = -(-t_real // 32) * 32
        self.n = n = T * ncta
        self.ncta = ncta
        self.idx = np.arange(n, dtype=np.int64)
        loc = self.idx % T
        self.fila = self.idx // T
        cta = cta0 + self.fila
        gx, gy, gz = grid
        u32 = np.uint32
        self.esp = {
            "%tid.x": (loc % bx).astype(u32), "%tid.y": (loc // bx % by).astype(u32),
            "%tid.z": (loc // (bx * by)).astype(u32),
            "%ctaid.x": (cta % gx).astype(u32), "%ctaid.y": (cta // gx % gy).astype(u32),
            "%ctaid.z": (cta // (gx * gy)).astype(u32),
            "%laneid": (loc % 32).astype(u32), "%warpid": (loc // 32).astype(u32),
        }
        for nombre, v in (("%ntid.x", bx), ("%ntid.y", by), ("%ntid.z", bz),
                          ("%nctaid.x", gx), ("%nctaid.y", gy), ("%nctaid.z", gz),
                          ("%nwarpid", T // 32)):
            self.esp[nombre] = u32(v)
        self.lane = loc % 32
        self.bit = (np.uint32(1) << self.lane.astype(u32)).astype(np.int64)
        self.warp = self.idx // 32
        self.nwarps = n // 32
        self.existe = loc < t_real
        self.R = [np.zeros(n, dtype=np.bool_ if pred else _UINT[bits])
                  for bits, pred in prog.regs]
        self.PV = [np.zeros((n, tam), dtype=np.uint8) for tam in prog.pvars]
        self.pc = np.full(n, prog.pc_entrada, dtype=np.int64)
        self.est = np.where(self.existe, 0, 3).astype(np.int8)
        self.pila = np.zeros((n, 16), dtype=np.int64)
        self.sp = np.zeros(n, dtype=np.int64)
        self.activa = np.zeros((len(prog.funciones), n), dtype=np.bool_)
        self.cf = np.zeros(n, dtype=np.bool_)
        self.en_barrera = np.zeros(ncta, dtype=np.int64)
        self.vivos = np.full(ncta, t_real, dtype=np.int64)
        self.inex = collections.Counter()
        self.visitas = np.zeros(len(prog.instrs) + 1, dtype=np.int64)
        self.mem = None
        self.params = None
        self.cta0 = cta0
        self.grid, self.bloque = grid, bloque

    def hilo(self, i):
        """Coordenadas legibles del hilo ``i`` de la tanda."""
        c = self.cta0 + i // self.T
        gx, gy, _ = self.grid
        loc = i % self.T
        bx, by, _ = self.bloque
        return (f"bloque ({c % gx},{c // gx % gy},{c // (gx * gy)}) "
                f"hilo ({loc % bx},{loc // bx % by},{loc // (bx * by)})")


# ── compilacion a cierres ─────────────────────────────────────────────────────────

_ESPECIALES = ("%tid.x", "%tid.y", "%tid.z", "%ntid.x", "%ntid.y", "%ntid.z",
               "%ctaid.x", "%ctaid.y", "%ctaid.z", "%nctaid.x", "%nctaid.y",
               "%nctaid.z", "%laneid", "%warpid", "%nwarpid")
_REDONDEOS = ("rn", "rz", "rm", "rp")
_M32 = np.uint64(0xFFFFFFFF)
_REV8 = np.array([int(f"{i:08b}"[::-1], 2) for i in range(256)], dtype=np.uint8)
# clases de bloque
_SIGUE, _BRA, _CBRA, _RET, _BAR, _SYNC, _CALL, _BRX = range(8)


class _Mods:
    """Modificadores de una instruccion: cada compilador consume los que entiende."""

    def __init__(self, ins):
        self.ins, self.r = ins, list(ins.mods)

    def toma(self, *opciones):
        for o in opciones:
            if o in self.r:
                self.r.remove(o)
                return o
        return None

    def tipo(self):
        if not self.r or self.r[-1] not in _TIPOS:
            _no(self.ins, f"tipo de {self.ins.op}")
        return _TIPOS[self.r.pop()]

    def fin(self):
        if self.r:
            _no(self.ins, "modificador ." + ".".join(self.r))


def _u(bits):
    return _TIPOS[f"u{bits}"]


def _s(bits):
    return _TIPOS[f"s{bits}"]


def _mulhi_u64(a, b):
    a0, a1, b0, b1 = a & _M32, a >> np.uint64(32), b & _M32, b >> np.uint64(32)
    t = a1 * b0 + ((a0 * b0) >> np.uint64(32))
    w1 = (t & _M32) + a0 * b1
    return a1 * b1 + (t >> np.uint64(32)) + (w1 >> np.uint64(32))


def _mulhi(a, b, t):
    """Mitad alta del producto de dos valores del tipo ``t`` (dtype de t)."""
    if t.bits < 64:
        ancho = _SINT[2 * t.bits] if t.clase == "s" else _UINT[2 * t.bits]
        p = a.astype(ancho) * b.astype(ancho)
        return (p >> ancho(t.bits)).astype(t.dt)
    au, bu = a.view(np.uint64), b.view(np.uint64)
    h = _mulhi_u64(au, bu)
    if t.clase == "s":
        cero = np.uint64(0)
        h = h - np.where(a < 0, bu, cero) - np.where(b < 0, au, cero)
    return h.view(t.dt)


def _clz(x, bits):
    """Ceros a la izquierda de un arreglo sin signo de ``bits`` bits -> uint32."""
    k = 1
    while k < bits:
        x = x | (x >> x.dtype.type(k))
        k *= 2
    return (bits - np.bitwise_count(x)).astype(np.uint32)


def _div(a, b, t, resto):
    """Division entera de C (trunca hacia cero); cero o desborde levantan ErrorPTX."""
    if np.any(b == 0):
        raise ErrorPTX("division entera por cero (la PTX ISA no especifica el valor)")
    if t.clase != "s":
        return a % b if resto else a // b
    if np.any((a == np.iinfo(t.dt).min) & (b == -1)):
        raise ErrorPTX(f"division entera {np.iinfo(t.dt).min} / -1 (desborda)")
    q = a // b
    q = q + ((a % b != 0) & ((a < 0) != (b < 0))).astype(t.dt)
    return (a - q * b) if resto else q


def _ident(x):
    return x


class _Compilador:
    """Compila las instrucciones de una funcion del programa a cierres ``f(e, s)``."""

    def __init__(self, prog, fi):
        self.p, self.fi = prog, fi
        self.f = prog.funciones[fi]
        self.ro, self.po = prog.ro[fi], prog.po[fi]

    # ── operandos ────────────────────────────────────────────────────────────────

    def _reg(self, op, ins):
        if not isinstance(op, Reg):
            raise ErrorPTX(f"se esperaba un registro (linea {ins.linea}: {ins.texto})")
        bits, pred = self.f.regs[op.i]
        return self.ro + op.i, bits, pred

    def _lee(self, op, t, ins):
        """f(e, s) -> valores del operando con el dtype de ``t``."""
        if isinstance(op, Reg):
            i, bits, pred = self._reg(op, ins)
            if pred or bits < t.bits:
                raise ErrorPTX(
                    f"registro de {bits} bits leido como {t} (linea {ins.linea}: "
                    f"{ins.texto})"
                )
            if bits == t.bits:
                if t.dt is t.du:
                    return lambda e, s: e.R[i][s]
                dt = t.dt
                return lambda e, s: e.R[i][s].view(dt)
            du, dt = t.du, t.dt
            return lambda e, s: e.R[i][s].astype(du).view(dt)
        if isinstance(op, Inm):
            c = _literal(op.texto, t)
            return lambda e, s: c
        if isinstance(op, Nom):
            nombre = op.nombre
            if nombre in _ESPECIALES:
                if t.bits != 32 or t.clase == "f":
                    raise ErrorPTX(f"{nombre} es .u32 (linea {ins.linea})")
                dt = t.dt
                if nombre[1] == "n":
                    return lambda e, s: e.esp[nombre].view(dt)
                return lambda e, s: e.esp[nombre][s].view(dt)
            if nombre.startswith("%"):
                _no(ins, f"registro especial {nombre}")
            dire = self.p.direccion(nombre, self.fi, ins)
            if t.clase == "f" or dire >> t.bits:
                raise ErrorPTX(
                    f"la direccion de {nombre} no entra en {t} (linea {ins.linea})"
                )
            c = t.dt(dire)
            return lambda e, s: c
        _no(ins, f"operando fuente de {ins.op}")

    def _escribe(self, op, t, ins):
        """f(e, s, v): guarda ``v`` (dtype de ``t``) extendiendo al ancho del registro."""
        if isinstance(op, Nom) and op.nombre == "_":
            return lambda e, s, v: None
        i, bits, pred = self._reg(op, ins)
        if pred or bits < t.bits:
            raise ErrorPTX(
                f"registro de {bits} bits escrito como {t} (linea {ins.linea}: "
                f"{ins.texto})"
            )
        dt, du = t.dt, t.du
        if bits == t.bits:

            def igual(e, s, v):
                if v.dtype != dt:
                    raise AssertionError(f"dtype {v.dtype} != {dt} en {ins.texto}")
                e.R[i][s] = v.view(du)

            return igual
        ancho = _UINT[bits]
        if t.clase == "s":
            largo = _SINT[bits]

            def con_signo(e, s, v):
                if v.dtype != dt:
                    raise AssertionError(f"dtype {v.dtype} != {dt} en {ins.texto}")
                e.R[i][s] = v.astype(largo).view(ancho)

            return con_signo

        def con_ceros(e, s, v):
            if v.dtype != dt:
                raise AssertionError(f"dtype {v.dtype} != {dt} en {ins.texto}")
            e.R[i][s] = v.view(du).astype(ancho)

        return con_ceros

    def _lee_pred(self, op, ins):
        neg = isinstance(op, Negado)
        if neg:
            op = op.op
        i, _, pred = self._reg(op, ins)
        if not pred:
            raise ErrorPTX(f"se esperaba un .pred (linea {ins.linea}: {ins.texto})")
        if neg:
            return lambda e, s: ~e.R[i][s]
        return lambda e, s: e.R[i][s]

    def _escribe_pred(self, op, ins):
        if isinstance(op, Nom) and op.nombre == "_":
            return lambda e, s, v: None
        i, _, pred = self._reg(op, ins)
        if not pred:
            raise ErrorPTX(f"se esperaba un .pred (linea {ins.linea}: {ins.texto})")

        def guarda(e, s, v):
            e.R[i][s] = v

        return guarda

    def _dir(self, op, ins):
        """f(e, s) -> direcciones uint64 (arreglo, o escalar si es constante)."""
        if not isinstance(op, Mem):
            raise ErrorPTX(f"se esperaba [direccion] (linea {ins.linea}: {ins.texto})")
        desp = np.uint64(op.desp & 0xFFFFFFFFFFFFFFFF)
        if op.base is None:
            return lambda e, s: desp
        if isinstance(op.base, Reg):
            i, bits, pred = self._reg(op.base, ins)
            if pred or bits < 32:
                raise ErrorPTX(f"direccion en registro de {bits} bits ({ins.texto})")
            if bits == 64:
                if op.desp == 0:
                    return lambda e, s: e.R[i][s]
                return lambda e, s: e.R[i][s] + desp
            return lambda e, s: e.R[i][s].astype(np.uint64) + desp
        if isinstance(op.base, Nom):
            c = np.uint64((self.p.direccion(op.base.nombre, self.fi, ins) + op.desp)
                          & 0xFFFFFFFFFFFFFFFF)
            return lambda e, s: c
        _no(ins, "direccion sobre una variable .param")

    def _elem(self, ins, t, fn, fuentes=None, destino=None):
        """d = fn(a, b, ...) elemento a elemento con los tipos dados."""
        args = ins.args
        fuentes = fuentes or [t] * (len(args) - 1)
        if len(fuentes) != len(args) - 1:
            raise ErrorPTX(f"cantidad de operandos (linea {ins.linea}: {ins.texto})")
        lec = [self._lee(a, ts, ins) for a, ts in zip(args[1:], fuentes)]
        esc = self._escribe(args[0], destino or t, ins)
        if len(lec) == 1:
            a, = lec
            return lambda e, s: esc(e, s, fn(a(e, s)))
        if len(lec) == 2:
            a, b = lec
            return lambda e, s: esc(e, s, fn(a(e, s), b(e, s)))
        if len(lec) == 3:
            a, b, c = lec
            return lambda e, s: esc(e, s, fn(a(e, s), b(e, s), c(e, s)))
        return lambda e, s: esc(e, s, fn(*[x(e, s) for x in lec]))

    # ── aritmetica entera ────────────────────────────────────────────────────────

    def _sumar(self, ins, resta):
        m = _Mods(ins)
        if m.r[-1] in ("f16x2", "bf16x2"):
            return self._flot_x2(ins, m, "sub" if resta else "add")
        t = m.tipo()
        if t.clase == "f":
            return self._flot_bin(ins, m, t, "sub" if resta else "add")
        cc, sat = m.toma("cc"), m.toma("sat")
        m.fin()
        tu = _u(t.bits)
        if sat:
            if t.nombre != "s32":
                _no(ins, ".sat fuera de .s32")
            lo, hi = np.int64(-(2**31)), np.int64(2**31 - 1)

            def saturada(a, b):
                a, b = a.astype(np.int64), b.astype(np.int64)
                return np.clip(a - b if resta else a + b, lo, hi).astype(np.int32)

            return self._elem(ins, t, saturada)
        if cc:
            return self._acarreo(ins, t, resta, False, True)
        if resta:
            return self._elem(ins, tu, lambda a, b: a - b)
        return self._elem(ins, tu, lambda a, b: a + b)

    def _acarreo(self, ins, t, resta, entra, sale):
        """add.cc / addc / sub.cc / subc con la bandera de acarreo por hilo."""
        if t.bits not in (32, 64):
            _no(ins, "acarreo fuera de 32 y 64 bits")
        tu = _u(t.bits)
        a, b = (self._lee(x, tu, ins) for x in ins.args[1:3])
        esc = self._escribe(ins.args[0], tu, ins)
        uno = tu.dt(1)

        def f(e, s):
            x, y = a(e, s), b(e, s)
            c = e.cf[s].astype(tu.dt) if entra else tu.dt(0)
            if resta:
                r = x - y - c
                cf = (x < y) | ((x == y) & (c == uno))
            else:
                r = x + y + c
                cf = (r < x) | ((r == x) & (c == uno))
            esc(e, s, np.asarray(r, dtype=tu.dt))
            if sale:
                e.cf[s] = cf

        return f

    def _c_add(self, ins):
        return self._sumar(ins, False)

    def _c_sub(self, ins):
        return self._sumar(ins, True)

    def _c_addc(self, ins):
        m = _Mods(ins)
        t, cc = m.tipo(), m.toma("cc")
        m.fin()
        return self._acarreo(ins, t, False, True, bool(cc))

    def _c_subc(self, ins):
        m = _Mods(ins)
        t, cc = m.tipo(), m.toma("cc")
        m.fin()
        return self._acarreo(ins, t, True, True, bool(cc))

    def _c_mul(self, ins):
        m = _Mods(ins)
        if m.r[-1] in ("f16x2", "bf16x2"):
            return self._flot_x2(ins, m, "mul")
        t = m.tipo()
        if t.clase == "f":
            return self._flot_bin(ins, m, t, "mul")
        modo = m.toma("lo", "hi", "wide")
        m.fin()
        if modo == "lo":
            return self._elem(ins, _u(t.bits), lambda a, b: a * b)
        if modo == "hi":
            return self._elem(ins, t, lambda a, b: _mulhi(a, b, t))
        if modo == "wide" and t.bits in (16, 32):
            ancho = _TIPOS[f"{t.clase}{2 * t.bits}"]
            return self._elem(ins, t, lambda a, b: a.astype(ancho.dt) * b.astype(ancho.dt),
                              destino=ancho)
        _no(ins, "modo de mul")

    def _c_mad(self, ins):
        m = _Mods(ins)
        t = m.tipo()
        if t.clase == "f":
            _no(ins, "mad flotante")
        modo, sat = m.toma("lo", "hi", "wide"), m.toma("sat")
        m.fin()
        tu = _u(t.bits)
        if modo == "lo" and not sat:
            return self._elem(ins, tu, lambda a, b, c: a * b + c)
        if modo == "hi" and not sat:
            return self._elem(ins, t, lambda a, b, c: (_mulhi(a, b, t).view(tu.dt)
                                                       + c.view(tu.dt)).view(t.dt))
        if modo == "hi" and t.nombre == "s32":
            lo, hi = np.int64(-(2**31)), np.int64(2**31 - 1)
            return self._elem(ins, t, lambda a, b, c: np.clip(
                _mulhi(a, b, t).astype(np.int64) + c.astype(np.int64), lo, hi
            ).astype(np.int32))
        if modo == "wide" and t.bits in (16, 32) and not sat:
            ancho = _TIPOS[f"{t.clase}{2 * t.bits}"]
            au = _u(ancho.bits).dt
            return self._elem(
                ins, t,
                lambda a, b, c: ((a.astype(ancho.dt) * b.astype(ancho.dt)).view(au)
                                 + c.view(au)).view(ancho.dt),
                fuentes=[t, t, ancho], destino=ancho)
        _no(ins, "modo de mad")

    def _mul24(self, ins, suma):
        m = _Mods(ins)
        t = m.tipo()
        modo = m.toma("lo", "hi")
        m.fin()
        if t.nombre not in ("u32", "s32") or modo is None:
            _no(ins, "forma de mul24/mad24")
        lim = 1 << 23
        tu = _u(32)

        def f(a, b, c=None):
            x, y = a.astype(np.int64), b.astype(np.int64)
            for v in (x, y):
                fuera = (v < -lim) | (v >= lim) if t.clase == "s" else v >= 2 * lim
                if np.any(fuera):
                    raise ErrorPTX("mul24 con un operando que no entra en 24 bits")
            p = x * y
            r = (p >> np.int64(16) if modo == "hi" else p).astype(np.uint32)
            if c is not None:
                r = r + c.view(np.uint32)
            return r.view(t.dt)

        return self._elem(ins, t, f) if not suma else self._elem(ins, t, f)

    def _c_mul24(self, ins):
        return self._mul24(ins, False)

    def _c_mad24(self, ins):
        return self._mul24(ins, True)

    def _dividir(self, ins, resto):
        m = _Mods(ins)
        t = m.tipo()
        if t.clase == "f":
            if resto:
                _no(ins, "rem flotante")
            return self._flot_div(ins, m, t)
        m.fin()
        if t.clase == "b" or t.bits == 8:
            _no(ins, f"{ins.base} de tipo {t}")
        return self._elem(ins, t, lambda a, b: _div(a, b, t, resto))

    def _c_div(self, ins):
        return self._dividir(ins, False)

    def _c_rem(self, ins):
        return self._dividir(ins, True)

    def _c_neg(self, ins):
        m = _Mods(ins)
        t = m.tipo()
        if t.clase == "f":
            return self._flot_signo(ins, m, t, "neg")
        m.fin()
        if t.clase != "s":
            _no(ins, f"neg de tipo {t}")
        tu = _u(t.bits)
        return self._elem(ins, tu, lambda a: (~a) + tu.dt(1))

    def _c_abs(self, ins):
        m = _Mods(ins)
        t = m.tipo()
        if t.clase == "f":
            return self._flot_signo(ins, m, t, "abs")
        m.fin()
        if t.clase != "s":
            _no(ins, f"abs de tipo {t}")
        return self._elem(ins, t, lambda a: np.where(a < 0, -a, a))

    def _minmax(self, ins, mayor):
        m = _Mods(ins)
        t = m.tipo()
        if t.clase == "f":
            return self._flot_minmax(ins, m, t, mayor)
        m.fin()
        if t.clase == "b":
            _no(ins, f"{ins.base} de tipo {t}")
        return self._elem(ins, t, np.maximum if mayor else np.minimum)

    def _c_min(self, ins):
        return self._minmax(ins, False)

    def _c_max(self, ins):
        return self._minmax(ins, True)

    def _c_sad(self, ins):
        m = _Mods(ins)
        t = m.tipo()
        m.fin()
        if t.clase not in "us":
            _no(ins, f"sad de tipo {t}")
        tu = _u(t.bits).dt
        return self._elem(ins, t, lambda a, b, c: (
            c.view(tu) + np.where(a < b, b.view(tu) - a.view(tu), a.view(tu) - b.view(tu))
        ).view(t.dt))

    def _c_popc(self, ins):
        m = _Mods(ins)
        t = m.tipo()
        m.fin()
        return self._elem(ins, _u(t.bits), lambda a: np.bitwise_count(a).astype(np.uint32),
                          destino=_u(32))

    def _c_clz(self, ins):
        m = _Mods(ins)
        t = m.tipo()
        m.fin()
        return self._elem(ins, _u(t.bits), lambda a: _clz(a, t.bits), destino=_u(32))

    def _c_bfind(self, ins):
        m = _Mods(ins)
        t = m.tipo()
        corr = m.toma("shiftamt")
        m.fin()
        if t.clase not in "us" or t.bits < 32:
            _no(ins, f"bfind de tipo {t}")
        tu = _u(t.bits)

        def f(a):
            if t.clase == "s":
                a = np.where(a.view(t.dt) < 0, ~a, a)
            z = _clz(a, t.bits)
            nada = z == t.bits
            r = z if corr else np.uint32(t.bits - 1) - z
            return np.where(nada, np.uint32(0xFFFFFFFF), r).astype(np.uint32)

        return self._elem(ins, tu, f, destino=_u(32))

    def _c_brev(self, ins):
        m = _Mods(ins)
        t = m.tipo()
        m.fin()
        nb = t.bits // 8
        tu = _u(t.bits)

        def f(a):
            b = _REV8[np.atleast_1d(a).view(np.uint8).reshape(-1, nb)[:, ::-1]]
            return np.ascontiguousarray(b).view(tu.dt).reshape(np.shape(a))

        return self._elem(ins, tu, f)

    def _c_bfe(self, ins):
        m = _Mods(ins)
        t = m.tipo()
        m.fin()
        if t.clase not in "us" or t.bits < 32:
            _no(ins, f"bfe de tipo {t}")
        tu = _u(t.bits)
        n = t.bits

        def f(a, b, c):
            pos = (b & np.uint32(0xFF)).astype(np.int64)
            lon = (c & np.uint32(0xFF)).astype(np.int64)
            a64 = a.astype(np.uint64)
            x = np.where(pos < n, a64 >> np.minimum(pos, n - 1).astype(np.uint64),
                         np.uint64(0))
            k = np.minimum(lon, n)
            masc = np.where(k >= 64, np.uint64(0xFFFFFFFFFFFFFFFF),
                            (np.uint64(1) << np.minimum(k, 63).astype(np.uint64))
                            - np.uint64(1))
            x = x & masc
            if t.clase == "s":
                ps = np.minimum(pos + lon - 1, n - 1)
                sb = (a64 >> np.maximum(ps, 0).astype(np.uint64)) & np.uint64(1)
                sb = np.where(lon == 0, np.uint64(0), sb)
                x = np.where(sb == 1, x | ~masc, x)
            return x.astype(tu.dt)

        return self._elem(ins, tu, f, fuentes=[tu, _u(32), _u(32)])

    def _c_bfi(self, ins):
        m = _Mods(ins)
        t = m.tipo()
        m.fin()
        if t.bits < 32:
            _no(ins, f"bfi de tipo {t}")
        tu = _u(t.bits)
        n = t.bits

        def f(a, b, c, d):
            pos = (c & np.uint32(0xFF)).astype(np.int64)
            lon = (d & np.uint32(0xFF)).astype(np.int64)
            k = np.clip(np.minimum(lon, n - pos), 0, 64)
            masc = np.where(k >= 64, np.uint64(0xFFFFFFFFFFFFFFFF),
                            (np.uint64(1) << np.minimum(k, 63).astype(np.uint64))
                            - np.uint64(1))
            sh = np.minimum(pos, 63).astype(np.uint64)
            masc = np.where(pos < n, masc << sh, np.uint64(0))
            ins_ = (a.astype(np.uint64) << sh) & masc
            return ((b.astype(np.uint64) & ~masc) | ins_).astype(tu.dt)

        return self._elem(ins, tu, f, fuentes=[tu, tu, _u(32), _u(32)])

    def _c_dp4a(self, ins):
        m = _Mods(ins)
        tb, ta = m.tipo(), m.tipo()
        m.fin()
        da, db = (np.int8 if x.clase == "s" else np.uint8 for x in (ta, tb))
        u32 = _u(32)

        def f(a, b, c):
            x = np.atleast_1d(a).view(da).reshape(-1, 4).astype(np.int64)
            y = np.atleast_1d(b).view(db).reshape(-1, 4).astype(np.int64)
            r = (c.astype(np.int64) + (x * y).sum(1)).astype(np.uint32)
            return r.reshape(np.broadcast(a, b, c).shape) if r.size > 1 or np.ndim(
                np.broadcast(a, b, c)) else r[0]

        return self._elem(ins, u32, f)

    def _c_dp2a(self, ins):
        m = _Mods(ins)
        tb, ta = m.tipo(), m.tipo()
        modo = m.toma("lo", "hi")
        m.fin()
        if modo is None:
            _no(ins, "dp2a sin .lo/.hi")
        da = np.int16 if ta.clase == "s" else np.uint16
        db = np.int8 if tb.clase == "s" else np.uint8
        k = 0 if modo == "lo" else 2
        u32 = _u(32)

        def f(a, b, c):
            x = np.atleast_1d(a).view(da).reshape(-1, 2).astype(np.int64)
            y = np.atleast_1d(b).view(db).reshape(-1, 4).astype(np.int64)[:, k:k + 2]
            r = (c.astype(np.int64) + (x * y).sum(1)).astype(np.uint32)
            return r if np.ndim(np.broadcast(a, b, c)) else r[0]

        return self._elem(ins, u32, f)

    # ── logica y desplazamientos ─────────────────────────────────────────────────

    def _logica(self, ins, fn):
        m = _Mods(ins)
        if m.toma("pred"):
            m.fin()
            a, b = (self._lee_pred(x, ins) for x in ins.args[1:3])
            esc = self._escribe_pred(ins.args[0], ins)
            return lambda e, s: esc(e, s, fn(a(e, s), b(e, s)))
        t = m.tipo()
        m.fin()
        if t.clase != "b":
            _no(ins, f"{ins.base} de tipo {t}")
        return self._elem(ins, t, fn)

    def _c_and(self, ins):
        return self._logica(ins, np.bitwise_and)

    def _c_or(self, ins):
        return self._logica(ins, np.bitwise_or)

    def _c_xor(self, ins):
        return self._logica(ins, np.bitwise_xor)

    def _c_not(self, ins):
        m = _Mods(ins)
        if m.toma("pred"):
            m.fin()
            a = self._lee_pred(ins.args[1], ins)
            esc = self._escribe_pred(ins.args[0], ins)
            return lambda e, s: esc(e, s, ~a(e, s))
        t = m.tipo()
        m.fin()
        return self._elem(ins, _u(t.bits), np.invert)

    def _c_cnot(self, ins):
        m = _Mods(ins)
        t = m.tipo()
        m.fin()
        tu = _u(t.bits)
        return self._elem(ins, tu, lambda a: (a == 0).astype(tu.dt))

    def _c_lop3(self, ins):
        m = _Mods(ins)
        t = m.tipo()
        m.fin()
        if t.nombre != "b32" or len(ins.args) != 5 or not isinstance(ins.args[4], Inm):
            _no(ins, "forma de lop3")
        lut = int(_literal(ins.args[4].texto, _u(32)))
        ins.args = ins.args[:4]

        def f(a, b, c):
            r = np.zeros(np.broadcast(a, b, c).shape, dtype=np.uint32)
            for i in range(8):
                if lut >> i & 1:
                    r = r | ((a if i & 4 else ~a) & (b if i & 2 else ~b)
                             & (c if i & 1 else ~c))
            return r

        return self._elem(ins, _u(32), f)

    def _desplazar(self, ins, izquierda):
        m = _Mods(ins)
        t = m.tipo()
        m.fin()
        if t.bits == 8 or t.clase == "f" or (izquierda and t.clase != "b"):
            _no(ins, f"{ins.base} de tipo {t}")
        n = t.bits
        tu = _u(n)
        arit = t.clase == "s"
        tope, top1 = np.uint32(n), tu.dt(n - 1)

        def f(a, b):
            c = np.minimum(b, np.uint32(n - 1)).astype(tu.dt)
            if izquierda:
                return np.where(b >= tope, tu.dt(0), a << c).astype(tu.dt)
            if arit:
                x = a.view(_SINT[n])
                return np.where(b >= tope, x >> top1.astype(_SINT[n]),
                                x >> c.astype(_SINT[n])).astype(_SINT[n]).view(tu.dt)
            return np.where(b >= tope, tu.dt(0), a >> c).astype(tu.dt)

        return self._elem(ins, tu, f, fuentes=[tu, _u(32)])

    def _c_shl(self, ins):
        return self._desplazar(ins, True)

    def _c_shr(self, ins):
        return self._desplazar(ins, False)

    def _c_shf(self, ins):
        m = _Mods(ins)
        t = m.tipo()
        sentido, modo = m.toma("l", "r"), m.toma("clamp", "wrap")
        m.fin()
        if t.nombre != "b32" or sentido is None or modo is None:
            _no(ins, "forma de shf")
        u64 = np.uint64

        def f(a, b, c):
            n = (np.minimum(c, np.uint32(32)) if modo == "clamp"
                 else c & np.uint32(31)).astype(u64)
            v = (b.astype(u64) << u64(32)) | a.astype(u64)
            if sentido == "l":
                return ((v << n) >> u64(32)).astype(np.uint32)
            return (v >> n).astype(np.uint32)

        return self._elem(ins, _u(32), f)

    def _c_prmt(self, ins):
        m = _Mods(ins)
        t = m.tipo()
        if t.nombre != "b32" or m.r:
            _no(ins, "prmt con modo (.f4e, .b4e, .rc8, .ecl, .ecr, .rc16)")

        def f(a, b, c):
            forma = np.broadcast(a, b, c).shape
            a, b, c = (np.broadcast_to(x, forma).reshape(-1) for x in (a, b, c))
            bytes8 = np.stack([a, b], 1).view(np.uint8).reshape(-1, 8)
            fila = np.arange(bytes8.shape[0])
            sal = np.empty((bytes8.shape[0], 4), dtype=np.uint8)
            for k in range(4):
                ctl = (c >> np.uint32(4 * k)) & np.uint32(0xF)
                v = bytes8[fila, (ctl & np.uint32(7)).astype(np.int64)]
                signo = np.where(v & 0x80, 0xFF, 0).astype(np.uint8)
                sal[:, k] = np.where(ctl & np.uint32(8), signo, v)
            return sal.view(np.uint32).reshape(forma)

        return self._elem(ins, _u(32), f)

    # ── punto flotante ───────────────────────────────────────────────────────────

    def _inexacta(self, ins, motivo=""):
        """Marca la instruccion en curso como sin garantia de bits en la placa."""
        self.p.inexactas[self.k] = ins.op + (f" ({motivo})" if motivo else "")

    def _flot_mods(self, ins, m, t, con_sat=True):
        rnd = m.toma(*_REDONDEOS)
        ftz, sat = m.toma("ftz"), m.toma("sat") if con_sat else None
        m.fin()
        if ftz and t.bits != 32:
            _no(ins, ".ftz fuera de .f32")
        return rnd, bool(ftz), bool(sat)

    def _flot_op(self, ins, t, rnd, ftz, sat, exacta, directa):
        """Cierre de una operacion flotante.

        ``directa(*x)`` opera en el dtype de ``t`` (redondeo al mas cercano);
        ``exacta(*x64)`` devuelve (s, err) en float64 con valor exacto s + err.
        """
        if rnd in ("rm", "rp") or (rnd == "rz" and (exacta is None or t.bits == 64)):
            _no(ins, f"redondeo .{rnd} en {ins.base}.{t.nombre}")
        lec = [self._lee(a, t, ins) for a in ins.args[1:]]
        esc = self._escribe(ins.args[0], t, ins)
        clave = ins.op + " (subnormal)"
        dt = t.dt
        por_64 = rnd == "rz" or directa is None or t.bits == 16
        f0, f1 = dt(0), dt(1)

        def f(e, s):
            x = [g(e, s) for g in lec]
            if ftz:
                x = [_ftz(e, v, clave) for v in x]
            if por_64:
                r = _redondea(*exacta(*[np.asarray(v, dtype=np.float64) for v in x]),
                              dt, rnd or "rn")
            else:
                r = directa(*x)
            if ftz:
                r = _ftz(e, r, clave)
            if sat:
                r = np.where(r != r, f0, np.clip(r, f0, f1)).astype(dt)
            esc(e, s, np.asarray(r, dtype=dt) if r.dtype != dt else r)

        return f

    def _flot_bin(self, ins, m, t, op):
        rnd, ftz, sat = self._flot_mods(ins, m, t)
        if rnd is None:
            self._inexacta(ins, "sin redondeo explicito: ptxas puede fundirla en fma")
        if op == "mul":
            return self._flot_op(ins, t, rnd, ftz, sat,
                                 lambda a, b: (a * b, np.float64(0)), lambda a, b: a * b)
        if op == "add":
            return self._flot_op(ins, t, rnd, ftz, sat, _dos_suma, lambda a, b: a + b)
        return self._flot_op(ins, t, rnd, ftz, sat,
                             lambda a, b: _dos_suma(a, -b), lambda a, b: a - b)

    def _flot_x2(self, ins, m, op):
        """add/sub/mul sobre dos .f16 empaquetados en un registro de 32 bits."""
        if m.r.pop() != "f16x2":
            _no(ins, "tipo .bf16x2")
        rnd = m.toma("rn")
        m.fin()
        if rnd is None:
            self._inexacta(ins, "sin redondeo explicito: ptxas puede fundirla en fma")
        u32 = _u(32)
        a, b = (self._lee(x, u32, ins) for x in ins.args[1:3])
        esc = self._escribe(ins.args[0], u32, ins)
        fn = {"add": np.add, "sub": np.subtract, "mul": np.multiply}[op]

        def f(e, s):
            x = np.atleast_1d(a(e, s)).view(np.float16).astype(np.float64)
            y = np.atleast_1d(b(e, s)).view(np.float16).astype(np.float64)
            r = fn(x, y).astype(np.float16)
            esc(e, s, np.ascontiguousarray(r.reshape(-1, 2)).view(np.uint32)[:, 0])

        return f

    def _c_fma(self, ins):
        m = _Mods(ins)
        t = m.tipo()
        rnd, ftz, sat = self._flot_mods(ins, m, t)
        if t.clase != "f" or rnd is None:
            _no(ins, "fma sin redondeo o no flotante")
        if t.bits == 64:
            if rnd != "rn":
                _no(ins, f"fma.{rnd}.f64")
            return self._elem(ins, t, _fma64)

        def exacta(a, b, c):
            return _dos_suma(a * b, c)

        return self._flot_op(ins, t, rnd, ftz, sat, exacta, None)

    def _flot_div(self, ins, m, t):
        modo = m.toma("approx", "full")
        rnd, ftz, _ = self._flot_mods(ins, m, t, con_sat=False)
        if modo:
            self._inexacta(ins)
        elif rnd is None:
            _no(ins, "div flotante sin .approx, .full ni redondeo")
        if rnd not in (None, "rn"):
            _no(ins, f"div.{rnd}")
        return self._flot_op(ins, t, None, ftz, False, None, lambda a, b: a / b)

    def _flot_uno(self, ins, fn, exacta_con_rn):
        """rcp, sqrt, rsqrt, ex2, lg2, sin, cos, tanh: de un operando."""
        m = _Mods(ins)
        t = m.tipo()
        if t.clase != "f" or t.bits == 16:
            _no(ins, f"{ins.base} de tipo {t}")
        approx = m.toma("approx")
        rnd, ftz, _ = self._flot_mods(ins, m, t, con_sat=False)
        if approx or not exacta_con_rn:
            self._inexacta(ins)
        elif rnd is None:
            _no(ins, f"{ins.base} sin .approx ni redondeo")
        if rnd not in (None, "rn"):
            _no(ins, f"{ins.base}.{rnd}")
        dt = t.dt
        return self._flot_op(ins, t, None, ftz, False, None,
                             lambda a: fn(np.asarray(a, dtype=np.float64)).astype(dt)
                             if not exacta_con_rn or approx else fn(a))

    def _c_rcp(self, ins):
        return self._flot_uno(ins, lambda a: a.dtype.type(1) / a, True)

    def _c_sqrt(self, ins):
        return self._flot_uno(ins, np.sqrt, True)

    def _c_rsqrt(self, ins):
        return self._flot_uno(ins, lambda a: 1.0 / np.sqrt(a), False)

    def _c_ex2(self, ins):
        return self._flot_uno(ins, np.exp2, False)

    def _c_lg2(self, ins):
        return self._flot_uno(ins, np.log2, False)

    def _c_sin(self, ins):
        return self._flot_uno(ins, np.sin, False)

    def _c_cos(self, ins):
        return self._flot_uno(ins, np.cos, False)

    def _c_tanh(self, ins):
        return self._flot_uno(ins, np.tanh, False)

    def _flot_signo(self, ins, m, t, op):
        ftz = m.toma("ftz")
        m.fin()
        if ftz and t.bits != 32:
            _no(ins, ".ftz fuera de .f32")
        tu = _u(t.bits)
        signo = tu.dt(1 << (t.bits - 1))
        a = self._lee(ins.args[1], t, ins)
        esc = self._escribe(ins.args[0], tu, ins)
        clave = ins.op + " (subnormal)"

        def f(e, s):
            x = a(e, s)
            if ftz:
                x = _ftz(e, x, clave)
            b = x.view(tu.dt)
            esc(e, s, b ^ signo if op == "neg" else b & ~signo)

        return f

    def _c_copysign(self, ins):
        m = _Mods(ins)
        t = m.tipo()
        m.fin()
        if t.clase != "f" or t.bits == 16:
            _no(ins, f"copysign de tipo {t}")
        tu = _u(t.bits)
        signo = tu.dt(1 << (t.bits - 1))
        return self._elem(ins, tu, lambda a, b: (a & signo) | (b & ~signo))

    def _flot_minmax(self, ins, m, t, mayor):
        ftz = m.toma("ftz")
        m.fin()
        if ftz and t.bits != 32:
            _no(ins, ".ftz fuera de .f32")
        if len(ins.args) != 3:
            _no(ins, f"{ins.base} de tres entradas")
        tu = _u(t.bits).dt
        a, b = (self._lee(x, t, ins) for x in ins.args[1:3])
        esc = self._escribe(ins.args[0], t, ins)
        clave = ins.op + " (subnormal)"
        elige = np.fmax if mayor else np.fmin
        junta = np.bitwise_and if mayor else np.bitwise_or

        def f(e, s):
            x, y = a(e, s), b(e, s)
            if ftz:
                x, y = _ftz(e, x, clave), _ftz(e, y, clave)
            r = elige(x, y)
            ceros = junta(np.asarray(x).view(tu), np.asarray(y).view(tu)).view(t.dt)
            esc(e, s, np.where(x == y, ceros, r))

        return f

    def _c_testp(self, ins):
        m = _Mods(ins)
        t = m.tipo()
        que = m.toma("finite", "infinite", "number", "notanumber", "normal", "subnormal")
        m.fin()
        if t.clase != "f" or t.bits == 16 or que is None:
            _no(ins, "forma de testp")
        a = self._lee(ins.args[1], t, ins)
        esc = self._escribe_pred(ins.args[0], ins)
        tiny = np.finfo(t.dt).tiny

        def f(e, s):
            x = a(e, s)
            sub = (np.abs(x) < tiny) & (x != 0)
            r = {"finite": np.isfinite(x), "infinite": np.isinf(x),
                 "number": ~np.isnan(x), "notanumber": np.isnan(x),
                 "normal": np.isfinite(x) & ~sub, "subnormal": sub}[que]
            esc(e, s, r)

        return f

    # ── comparaciones y seleccion ────────────────────────────────────────────────

    _CMP_ENTERO = {"eq": np.equal, "ne": np.not_equal, "lt": np.less,
                   "le": np.less_equal, "gt": np.greater, "ge": np.greater_equal}
    _CMP_SIN_SIGNO = {"lo": np.less, "ls": np.less_equal, "hi": np.greater,
                      "hs": np.greater_equal}
    _CMP_NAN = {"equ": np.equal, "neu": np.not_equal, "ltu": np.less,
                "leu": np.less_equal, "gtu": np.greater, "geu": np.greater_equal}

    def _comparador(self, ins, m, t):
        """f(a, b) -> bool segun el operador de comparacion de la instruccion."""
        ops = list(self._CMP_ENTERO) + list(self._CMP_SIN_SIGNO) + list(self._CMP_NAN)
        cmp_ = m.toma(*ops, "num", "nan")
        if cmp_ is None:
            _no(ins, "operador de comparacion")
        if t.clase == "f":
            if cmp_ in self._CMP_ENTERO:
                fn = self._CMP_ENTERO[cmp_]
                if cmp_ == "ne":
                    return lambda a, b: (a != b) & (a == a) & (b == b)
                return fn
            if cmp_ in self._CMP_NAN:
                fn = self._CMP_NAN[cmp_]
                return lambda a, b: fn(a, b) | (a != a) | (b != b)
            if cmp_ == "num":
                return lambda a, b: (a == a) & (b == b)
            if cmp_ == "nan":
                return lambda a, b: (a != a) | (b != b)
            _no(ins, f"comparacion {cmp_} flotante")
        if cmp_ in self._CMP_ENTERO:
            if t.clase == "b" and cmp_ not in ("eq", "ne"):
                _no(ins, f"comparacion {cmp_} sobre {t}")
            return self._CMP_ENTERO[cmp_]
        if cmp_ in self._CMP_SIN_SIGNO and t.clase == "u":
            return self._CMP_SIN_SIGNO[cmp_]
        _no(ins, f"comparacion {cmp_} sobre {t}")

    def _comparar(self, ins, m, t):
        """Lectores y cierre comun de setp y set -> g(e, s) -> (t, c | None)."""
        logico = m.toma("and", "or", "xor")
        ftz = m.toma("ftz")
        fn = self._comparador(ins, m, t)
        if ftz and t.nombre != "f32":
            _no(ins, ".ftz fuera de .f32")
        a, b = (self._lee(x, t, ins) for x in ins.args[1:3])
        c = self._lee_pred(ins.args[3], ins) if logico else None
        if (len(ins.args) == 4) != bool(logico):
            raise ErrorPTX(f"operandos de {ins.op} (linea {ins.linea})")
        clave = ins.op + " (subnormal)"
        bop = {"and": np.logical_and, "or": np.logical_or, "xor": np.logical_xor,
               None: None}[logico]

        def g(e, s):
            x, y = a(e, s), b(e, s)
            if ftz:
                x, y = _ftz(e, x, clave), _ftz(e, y, clave)
            r = fn(x, y)
            if bop is None:
                return r, ~r
            z = c(e, s)
            return bop(r, z), bop(~r, z)

        return g

    def _c_setp(self, ins):
        m = _Mods(ins)
        t = m.tipo()
        if t.bits == 8:
            _no(ins, f"setp sobre {t}")
        g = self._comparar(ins, m, t)
        m.fin()
        d = ins.args[0]
        if isinstance(d, Par):
            p, q = self._escribe_pred(d.a, ins), self._escribe_pred(d.b, ins)

            def doble(e, s):
                r, nr = g(e, s)
                p(e, s, r)
                q(e, s, nr)

            return doble
        p = self._escribe_pred(d, ins)
        return lambda e, s: p(e, s, g(e, s)[0])

    def _c_set(self, ins):
        m = _Mods(ins)
        t = m.tipo()
        td = m.tipo()
        if td.nombre not in ("u32", "s32", "f32"):
            _no(ins, f"set con destino {td}")
        g = self._comparar(ins, m, t)
        m.fin()
        esc = self._escribe(ins.args[0], td, ins)
        si = td.dt(1) if td.clase == "f" else np.uint32(0xFFFFFFFF).view(td.dt)
        return lambda e, s: esc(e, s, np.where(g(e, s)[0], si, td.dt(0)))

    def _c_selp(self, ins):
        m = _Mods(ins)
        t = m.tipo()
        m.fin()
        tu = _u(t.bits)
        a, b = (self._lee(x, tu, ins) for x in ins.args[1:3])
        c = self._lee_pred(ins.args[3], ins)
        esc = self._escribe(ins.args[0], tu, ins)
        return lambda e, s: esc(e, s, np.where(c(e, s), a(e, s), b(e, s)))

    def _c_slct(self, ins):
        m = _Mods(ins)
        tc = m.tipo()
        t = m.tipo()
        ftz = m.toma("ftz")
        m.fin()
        if tc.nombre not in ("s32", "f32") or (ftz and tc.nombre != "f32"):
            _no(ins, f"slct con condicion {tc}")
        tu = _u(t.bits)
        a, b = (self._lee(x, tu, ins) for x in ins.args[1:3])
        c = self._lee(ins.args[3], tc, ins)
        esc = self._escribe(ins.args[0], tu, ins)
        clave = ins.op + " (subnormal)"

        def f(e, s):
            z = c(e, s)
            if ftz:
                z = _ftz(e, z, clave)
            esc(e, s, np.where(z >= 0, a(e, s), b(e, s)))

        return f

    # ── mov, cvt, cvta ───────────────────────────────────────────────────────────

    def _c_mov(self, ins):
        m = _Mods(ins)
        if m.toma("pred"):
            m.fin()
            a = self._lee_pred(ins.args[1], ins)
            esc = self._escribe_pred(ins.args[0], ins)
            return lambda e, s: esc(e, s, a(e, s))
        t = m.tipo()
        m.fin()
        d, a = ins.args
        tu = _u(t.bits)
        if isinstance(d, Vec) and not isinstance(a, Vec):
            k = len(d.elems)
            if k not in (2, 4) or t.bits // k < 8:
                _no(ins, "mov a un vector de ese tamano")
            sub = _u(t.bits // k)
            esc = [self._escribe(x, sub, ins) for x in d.elems]
            lee = self._lee(a, tu, ins)

            def partir(e, s):
                v = np.atleast_1d(lee(e, s)).view(sub.dt).reshape(-1, k)
                for j, g in enumerate(esc):
                    g(e, s, v[:, j])

            return partir
        if isinstance(a, Vec) and not isinstance(d, Vec):
            k = len(a.elems)
            if k not in (2, 4) or t.bits // k < 8:
                _no(ins, "mov desde un vector de ese tamano")
            sub = _u(t.bits // k)
            lec = [self._lee(x, sub, ins) for x in a.elems]
            esc = self._escribe(d, tu, ins)

            def juntar(e, s):
                partes = np.broadcast_arrays(*[np.atleast_1d(g(e, s)) for g in lec])
                esc(e, s, np.ascontiguousarray(np.stack(partes, 1)).view(tu.dt)[:, 0])

            return juntar
        if isinstance(a, Inm):
            c = _literal(a.texto, t if t.clase == "f" or "f" not in a.texto[:3].lower()
                         or a.texto[:2].lower() == "0x" else _TIPOS[f"f{t.bits}"])
            c = np.array(c).view(tu.dt)[()]
            esc = self._escribe(d, tu, ins)
            return lambda e, s: esc(e, s, c)
        return self._elem(ins, tu, _ident)

    def _c_cvta(self, ins):
        m = _Mods(ins)
        t = m.tipo()
        m.toma("to")
        if m.toma("global", "shared", "local", "const") is None or t.bits not in (32, 64):
            _no(ins, "forma de cvta")
        m.fin()
        return self._elem(ins, _u(t.bits), _ident)

    def _c_cvt(self, ins):
        m = _Mods(ins)
        if m.r[-2:] == ["f16x2", "f32"]:
            return self._cvt_f16x2(ins, m)
        ts = m.tipo()
        td = m.tipo()
        rnd = m.toma("rn", "rz", "rm", "rp", "rni", "rzi", "rmi", "rpi")
        ftz, sat = m.toma("ftz"), m.toma("sat")
        m.fin()
        if "b" in (ts.clase, td.clase):
            _no(ins, "cvt con tipo .b")
        if ftz and "f32" not in (ts.nombre, td.nombre):
            _no(ins, ".ftz sin .f32")
        clave = ins.op + " (subnormal)"
        fn = self._cvt_fn(ins, ts, td, rnd, bool(sat))
        a = self._lee(ins.args[1], ts, ins)
        esc = self._escribe(ins.args[0], td, ins)
        ftz_e, ftz_s = ftz and ts.nombre == "f32", ftz and td.nombre == "f32"

        def f(e, s):
            x = a(e, s)
            if ftz_e:
                x = _ftz(e, x, clave)
            r = fn(x)
            if ftz_s:
                r = _ftz(e, r, clave)
            esc(e, s, r)

        return f

    def _cvt_fn(self, ins, ts, td, rnd, sat):
        ef, df = ts.clase == "f", td.clase == "f"
        dt = td.dt
        if not ef and not df:
            if rnd:
                _no(ins, "redondeo en cvt entero")
            if not sat:
                return lambda x: x.astype(dt)
            lo, hi = np.iinfo(dt).min, np.iinfo(dt).max
            smin, smax = np.iinfo(ts.dt).min, np.iinfo(ts.dt).max
            if smin >= lo and smax <= hi:
                _no(ins, ".sat donde no puede saturar")
            lo_s, hi_s = ts.dt(max(lo, smin)), ts.dt(min(hi, smax))
            return lambda x: np.clip(x, lo_s, hi_s).astype(dt)
        if not ef and df:
            if rnd not in _REDONDEOS:
                _no(ins, "cvt de entero a flotante sin redondeo")
            exacta = ts.bits - (ts.clase == "s") <= np.finfo(dt).nmant + 1
            if rnd != "rn" and not exacta:
                _no(ins, f"cvt.{rnd} de entero a flotante")
            if sat:
                _no(ins, ".sat con destino flotante")
            return lambda x: x.astype(dt)
        if ef and not df:
            redondea = {"rni": np.rint, "rzi": np.trunc, "rmi": np.floor,
                        "rpi": np.ceil}.get(rnd)
            if redondea is None:
                _no(ins, "cvt de flotante a entero sin redondeo entero")
            lo, hi = np.iinfo(dt).min, np.iinfo(dt).max
            nan = (1 << (td.bits - 1)) if (ts.bits == 64 or td.bits == 64) else 0
            nan = np.array(nan, dtype=td.du).view(dt)[()]
            dos63 = np.float64(2.0**63)

            def a_entero(x):
                r = redondea(np.asarray(x, dtype=np.float64))
                malo = np.isnan(r)
                r = np.where(malo, 0.0, r)
                if td.bits < 64:
                    v = np.clip(r, lo, hi).astype(np.int64).astype(dt)
                elif td.clase == "s":
                    v = np.where(r >= dos63, hi, np.where(
                        r < -dos63, lo, np.clip(r, -dos63, dos63 - 1024).astype(np.int64)))
                    v = v.astype(dt)
                else:
                    alto = r >= dos63
                    bajo = np.clip(np.where(alto, r - dos63, r), 0, dos63 - 1024)
                    v = bajo.astype(np.uint64) + np.where(alto, np.uint64(1 << 63),
                                                          np.uint64(0))
                    v = np.where(r >= 2.0**64, np.uint64(hi), v).astype(dt)
                return np.where(malo, nan, v).astype(dt)

            return a_entero
        if sat:
            _no(ins, ".sat con destino flotante")
        if rnd in ("rni", "rzi", "rmi", "rpi"):
            if ts.bits != td.bits:
                _no(ins, "redondeo entero entre flotantes de distinto ancho")
            return {"rni": np.rint, "rzi": np.trunc, "rmi": np.floor, "rpi": np.ceil}[rnd]
        if td.bits >= ts.bits:
            if rnd:
                _no(ins, "redondeo en cvt que ensancha")
            return lambda x: x.astype(dt)
        if rnd != "rn":
            _no(ins, f"cvt.{rnd} que angosta un flotante")
        return lambda x: x.astype(dt)

    def _cvt_f16x2(self, ins, m):
        m.r = m.r[:-2]
        if m.toma("rn") is None:
            _no(ins, "cvt a .f16x2 sin .rn")
        m.fin()
        f32 = _TIPOS["f32"]
        a, b = (self._lee(x, f32, ins) for x in ins.args[1:3])
        esc = self._escribe(ins.args[0], _u(32), ins)

        def f(e, s):
            alto, bajo = np.broadcast_arrays(np.atleast_1d(a(e, s)), np.atleast_1d(b(e, s)))
            h = np.stack([bajo, alto], 1).astype(np.float16)
            esc(e, s, np.ascontiguousarray(h).view(np.uint32)[:, 0])

        return f
