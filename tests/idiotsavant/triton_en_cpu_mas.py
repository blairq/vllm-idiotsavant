# SPDX-License-Identifier: Apache-2.0
"""Lo que le falta a ``triton_en_cpu`` para los kernels del muestreo. Se agrega al
importarlo."""

import numpy as np
from triton_en_cpu import Puntero, _Tl, _valor

_Tl.debug_barrier = staticmethod(lambda: None)
_Tl.maximum = staticmethod(lambda a, b: _valor(np.maximum(a, b)))
_Tl.max = staticmethod(lambda x, axis=None: _valor(np.max(x, axis=axis)))
_Tl.sum = staticmethod(lambda x, axis=None: _valor(np.sum(x, axis=axis)))
Puntero.__sub__ = lambda p, n: Puntero(p.datos, p.lugar - n)
