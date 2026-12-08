"""Emulacion (numpy) de sk24ll_ar_ll.cu: el protocolo de lineas y la cuenta.

La cuenta es la de SK-24bf / SK-24bfs (``sk24bfs_emu.sumar_placas`` y ``sk24bfs``): las
dos entradas de SK-24ll dan esos mismos bits. Lo propio de SK-24ll es el protocolo:

    linea = [d0, bandera, d1, bandera]   (4 x uint32; d = dos bf16, bandera = epoca + 1)

Cada salida uint4 (8 bf16) del hilo i viaja en las lineas 2 i y 2 i + 1 de la ranura
(epoca & 1). El que recibe acepta una linea solo si las dos banderas valen epoca + 1;
una mitad de 8 bytes con bandera vieja (linea partida, o todavia no llego) se vuelve a
leer. Una ranura se reescribe dos epocas despues, asi que la bandera vieja que puede
quedar es epoca - 1 (o 0 al arrancar), nunca epoca + 1.
"""

import numpy as np
import sk24bfs_emu as base

sumar_placas = base.sumar_placas
sk24bfs = base.sk24bfs


def bandera(epoca: int) -> np.uint32:
    """epoca + 1 en 32 bits, salteando el 0 (la memoria arranca en ceros)."""
    f = (epoca + 1) & 0xFFFFFFFF
    return np.uint32(f or 1)


def lineas(x_bits, epoca: int) -> np.ndarray:
    """bits bf16 [..., 2048] -> lineas uint32 [n, 4] con la bandera de epoca."""
    planos = np.ascontiguousarray(x_bits, np.uint16).reshape(-1)
    d = planos.view(np.uint32).reshape(-1, 2)
    f = bandera(epoca)
    out = np.empty((d.shape[0], 4), np.uint32)
    out[:, 0], out[:, 2] = d[:, 0], d[:, 1]
    out[:, 1] = out[:, 3] = f
    return out


def aceptar(lin: np.ndarray, epoca: int) -> np.ndarray:
    """Mascara por linea: las dos banderas son las de ``epoca`` (lo que se acepta)."""
    f = bandera(epoca)
    return (lin[:, 1] == f) & (lin[:, 3] == f)


def datos(lin: np.ndarray) -> np.ndarray:
    """lineas aceptadas -> bits bf16 planos."""
    return np.ascontiguousarray(lin[:, [0, 2]]).reshape(-1).view(np.uint16)


def partir(nueva: np.ndarray, vieja: np.ndarray, mitad: int) -> np.ndarray:
    """Una linea a medio llegar: la mitad ``mitad`` (0 o 1) nueva y la otra vieja."""
    out = vieja.copy()
    cols = [0, 1] if mitad == 0 else [2, 3]
    out[:, cols] = nueva[:, cols]
    return out
