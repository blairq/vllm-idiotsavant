# SPDX-License-Identifier: Apache-2.0
"""Compactacion del arbol del borrador por grupo de KV (CPU, no hace falta GPU).

    python3 -m pytest -q tests/idiotsavant/test_arbol_kv.py
"""
import torch


def test_compactacion_agrupa_capas_de_atencion_por_grupo_de_kv():
    """Con el loop (16 + 4 capas de atencion) y PN146 (``group_size=8``) son 3 grupos de KV; la capa ``j``
    de cada grupo comparte memoria con la ``j`` de los otros. Cada grupo se compacta con su propio slot
    mapping: agrupar por direccion o usar el mapeo del primero deja grupos sin compactar."""
    from vllm.idiotsavant.arbol_runner import agrupar_kv

    atencion = [3 + 4 * i for i in range(16)] + [f"b{i}" for i in (27, 31, 35, 39)]
    grupos = [atencion[g::3] for g in range(3)]          # como kv_cache_utils: 7, 7 y 6 capas
    pool = [torch.zeros(4) for _ in range(8)]
    capas, grupo = [], {}
    for g, nombres in enumerate(grupos):
        for j, n in enumerate(nombres):
            capas.append((f"capa{n}", pool[j]))
            grupo[f"capa{n}"] = g + 6          # los grupos GDN van antes
    out = agrupar_kv(sorted(capas, key=lambda c: str(c[0])), grupo)
    assert [sorted(n) for n, _ in out] == [sorted(f"capa{n}" for n in ns) for ns in grupos]
    for nombres, ptrs in out:
        assert len(set(ptrs)) == len(ptrs) == len(nombres)
    assert len({p for _, ps in out for p in ps}) == 7


def test_compactacion_pn146_dos_grupos():
    """Sin loop, como en main: 16 capas de atencion y PN146 (``group_size=8``) son 2 grupos de 8 capas
    que comparten las mismas 8 direcciones; cada grupo sale con sus 8 capas y su propio mapeo."""
    from vllm.idiotsavant.arbol_runner import agrupar_kv

    atencion = [3 + 4 * i for i in range(16)]
    grupos = [atencion[g::2] for g in range(2)]
    pool = [torch.zeros(4) for _ in range(8)]
    capas, grupo = [], {}
    for g, nombres in enumerate(grupos):
        for j, n in enumerate(nombres):
            capas.append((f"capa{n}", pool[j]))
            grupo[f"capa{n}"] = g + 6
    out = agrupar_kv(sorted(capas, key=lambda c: str(c[0])), grupo)
    assert len(out) == 2
    assert [sorted(n) for n, _ in out] == [sorted(f"capa{n}" for n in ns) for ns in grupos]
    assert [sorted(p) for _, p in out][0] == [sorted(p) for _, p in out][1]
