# SPDX-License-Identifier: Apache-2.0
"""Corre en CPU el codigo Python de un kernel de Triton, programa por programa.

No compila ni copia el kernel: ejecuta la funcion tal como esta en el modulo, con un
``tl`` minimo sobre arreglos de numpy. Prueba la cuenta. **No prueba lo que hace el
compilador**: tipos, anchos, desbordes, mascaras de carga especulativas ni el orden
entre programas. Solo tiene lo que usan los kernels que se prueban; con otra cosa falla.

- ``Kernel(jit, modulo)``: un kernel ``@triton.jit`` de un modulo (``JITFunction.fn``).
- ``TritonFalso``: reemplaza ``triton`` para los kernels que se definen adentro de una
  funcion, como los de ``arbol_borrador``.
"""

from __future__ import annotations

import types

import numpy as np
import torch


class Valor(np.ndarray):
    """Un arreglo de numpy con el ``.to`` de Triton. Los escalares son de 0 ejes."""

    def __array_wrap__(self, x, context=None, return_scalar=False):
        return _valor(x)

    def to(self, tipo):
        return _valor(self.astype(tipo))


def _valor(x) -> Valor:
    return np.asarray(x).view(Valor)


class Puntero:
    """Un puntero a un arreglo plano: suma desplazamientos y no deja salirse."""

    def __init__(self, datos: np.ndarray, lugar=0) -> None:
        self.datos, self.lugar = datos, lugar

    @property
    def dtype(self):
        return types.SimpleNamespace(element_ty=self.datos.dtype)

    def __add__(self, n):
        return Puntero(self.datos, self.lugar + n)

    def indices(self, mascara):
        i = np.asarray(self.lugar)
        usados = i if mascara is None else i[np.broadcast_to(mascara, i.shape)]
        if usados.size and not (
            usados.min() >= 0 and usados.max() < self.datos.size
        ):  # fmt: skip
            raise IndexError(f"{usados} en un arreglo de {self.datos.size}")
        return i


class _Tl:
    """Lo que hace falta de ``triton.language``."""

    int16, int32, int64, float32 = np.int16, np.int32, np.int64, np.float32
    constexpr = object
    range = static_range = staticmethod(range)

    def __init__(self) -> None:
        self.programa: tuple[int, ...] = (0,)

    def program_id(self, eje):
        return _valor(self.programa[eje])

    @staticmethod
    def load(p, mask=None, other=0):
        i = p.indices(mask)
        if mask is None:
            return _valor(p.datos[i])
        mask = np.broadcast_to(mask, i.shape)
        out = np.full(i.shape, other, p.datos.dtype)
        out[mask] = p.datos[i[mask]]
        return _valor(out)

    @staticmethod
    def store(p, valor, mask=None):
        i = p.indices(mask)
        if mask is None:
            p.datos[i] = valor
        else:
            mask = np.broadcast_to(mask, i.shape)
            p.datos[i[mask]] = np.broadcast_to(valor, i.shape)[mask]

    arange = staticmethod(lambda a, b: _valor(np.arange(a, b)))
    where = staticmethod(lambda c, a, b: _valor(np.where(c, a, b)))
    full = staticmethod(lambda forma, x, tipo: _valor(np.full(forma, x, tipo)))
    zeros = staticmethod(lambda forma, tipo: _valor(np.zeros(forma, tipo)))
    max = staticmethod(lambda x, axis: _valor(np.max(x, axis=axis)))
    sum = staticmethod(lambda x, axis: _valor(np.sum(x, axis=axis)))
    argmax = staticmethod(lambda x, axis: _valor(np.argmax(x, axis=axis)))
    exp = staticmethod(lambda x: _valor(np.exp(x)))
    log = staticmethod(lambda x: _valor(np.log(x)))


class _Lanzable:
    """Se lanza igual que el de Triton: ``kernel[(n,)](args, CONST=...)``."""

    def __init__(self, fn, tl) -> None:
        self.fn, self.tl = fn, tl

    def __call__(self, *args, **kw):  # desde otro kernel
        return self.fn(*args, **kw)

    def __getitem__(self, grilla):
        def lanzar(*args, num_warps=None, **kw):
            # ``reshape`` comparte la memoria solo si es contiguo
            assert all(a.is_contiguous() for a in args if isinstance(a, torch.Tensor))
            args = [
                Puntero(a.numpy().reshape(-1)) if isinstance(a, torch.Tensor) else a
                for a in args
            ]
            for programa in np.ndindex(*grilla):
                self.tl.programa = programa
                self.fn(*args, **kw)

        return lanzar


class Kernel(_Lanzable):
    def __init__(self, jit, modulo) -> None:
        tl = _Tl()
        globales = dict(vars(modulo), tl=tl)
        # las funciones @triton.jit que llama el kernel
        for nombre, f in vars(modulo).items():
            if hasattr(f, "fn") and isinstance(f.fn, types.FunctionType):
                globales[nombre] = types.FunctionType(
                    f.fn.__code__, globales, nombre, f.fn.__defaults__
                )
        super().__init__(globales[jit.fn.__name__], tl)


class TritonFalso:
    def __init__(self) -> None:
        self.tl = _Tl()

    def jit(self, fn):
        return _Lanzable(fn, self.tl)

    @staticmethod
    def next_power_of_2(n):
        return 1 << max(0, int(n) - 1).bit_length()
