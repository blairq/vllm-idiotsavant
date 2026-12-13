"""Emulacion (numpy) de sk96_suma_u8.cu: la suma de bytes entre las dos placas.

La cuenta del kernel, de a 4 bytes en un registro de 32 bits sin acarreo entre bytes:

    s = ((a & 0x7f7f7f7f) + (b & 0x7f7f7f7f)) ^ ((a ^ b) & 0x80808080)

``sumar_registros`` es esa formula tal cual; ``sumar_bytes`` es la referencia (suma
uint8 con vuelta, lo que da el all-reduce SUM sobre int8). El protocolo de lineas es el
de SK-24ll (``sk24ll_emu``): ``lineas`` y ``datos`` aca son los mismos con bytes.
"""

import numpy as np
import sk24ll_emu as ll

bandera = ll.bandera
aceptar = ll.aceptar
partir = ll.partir


def sumar_bytes(a, b) -> np.ndarray:
    """Referencia: a + b byte a byte, modulo 256."""
    a = np.ascontiguousarray(a).view(np.uint8)
    b = np.ascontiguousarray(b).view(np.uint8)
    return (a.astype(np.uint16) + b.astype(np.uint16)).astype(np.uint8)


def sumar_registros(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """La formula del kernel sobre registros uint32."""
    a = a.astype(np.uint64)
    b = b.astype(np.uint64)
    bajos = ((a & 0x7F7F7F7F) + (b & 0x7F7F7F7F)) & 0xFFFFFFFF
    return (bajos ^ ((a ^ b) & 0x80808080)).astype(np.uint32)


def suma(x0, x1) -> np.ndarray:
    """Lo que deja SK-96 en las dos placas: bytes de x0 + x1 (largo multiplo de 16)."""
    a = np.ascontiguousarray(x0).view(np.uint8).reshape(-1)
    b = np.ascontiguousarray(x1).view(np.uint8).reshape(-1)
    assert a.size == b.size and a.size % 16 == 0, (a.size, b.size)
    return sumar_registros(a.view(np.uint32), b.view(np.uint32)).view(np.uint8)


def lineas(x, epoca: int) -> np.ndarray:
    """bytes (multiplo de 8) -> lineas uint32 [n, 4] con la bandera de ``epoca``."""
    d = np.ascontiguousarray(x).view(np.uint8).reshape(-1).view(np.uint32)
    d = d.reshape(-1, 2)
    out = np.empty((d.shape[0], 4), np.uint32)
    out[:, 0], out[:, 2] = d[:, 0], d[:, 1]
    out[:, 1] = out[:, 3] = bandera(epoca)
    return out


def datos(lin: np.ndarray) -> np.ndarray:
    """lineas aceptadas -> bytes."""
    return np.ascontiguousarray(lin[:, [0, 2]]).reshape(-1).view(np.uint8)
