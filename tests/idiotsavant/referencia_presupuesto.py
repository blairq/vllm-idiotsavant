# SPDX-License-Identifier: Apache-2.0
"""Referencia de ``thinking_token_budget`` con el borrador en arbol o en cadena.

No usa el kernel ni los bits de ancestros, y solo necesita la biblioteca estandar.
"""

from __future__ import annotations


def fuerza_el_cierre(
    confirmados, padres, nodos, presupuesto: int, abre: int, cierra: int
) -> list[bool]:
    """En que nodos ``thinking_token_budget`` tiene que forzar el cierre (de un token).

    Sigue los padres y mira solo la secuencia de cada camino: lo confirmado, que termina
    en el ancla, sus ancestros y el mismo. ``nodos`` no trae el ancla."""
    out = []
    for j in range(len(padres)):
        camino, k = [], j
        while k > 0:
            camino.append(nodos[k - 1])
            k = padres[k]
        texto = [*confirmados, *camino[::-1]]
        n = len(texto)
        ult = {t: i for i, t in enumerate(texto) if t in (abre, cierra)}
        abierto = abre in ult and ult[abre] > ult.get(cierra, -1)
        out.append(abierto and n - ult[abre] - 1 >= presupuesto)
    return out
