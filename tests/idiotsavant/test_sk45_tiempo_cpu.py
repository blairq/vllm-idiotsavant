# SPDX-License-Identifier: Apache-2.0
"""sk45_tiempo.py sin la placa: lo que hizo fallar la corrida del 07-12.

* Ningun nombre que lee una funcion anidada de ``main`` (los lanzamientos que se miden
  despues, dentro de un grafo) se vuelve a asignar en ``main``: el lazo ``for tv in
  (2, 4, 8)`` piso el ``tv`` de l47 y sk47 recibio el entero 8 como puntero (acceso
  ilegal en ``medir``, despues de sk45 frio).
* ``llaves_q4.revisar_vllm``: ok con el vllm de este arbol, MAL y corta con otro (la
  primera corrida cargo el vllm del arbol principal y su fila ``codigo`` decia ok).
* Toda excepcion de ``main`` deja una fila MAL antes de salir.

    .venv/bin/python -m pytest -q --confcutdir=tests/idiotsavant -p no:cacheprovider \\
        tests/idiotsavant/test_sk45_tiempo_cpu.py
"""

import ast
import pathlib
import sys

import pytest

RAIZ = pathlib.Path(__file__).resolve().parents[2]
Q4 = RAIZ / "tools/idiotsavant/qwen4_looped"
sys.path.insert(0, str(Q4))


def _main():
    arbol = ast.parse((Q4 / "sk45_tiempo.py").read_text())
    return next(n for n in arbol.body if isinstance(n, ast.FunctionDef)
                and n.name == "main")


_ALCANCES = (ast.FunctionDef, ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp,
             ast.GeneratorExp)


def _hijos(nodo):
    """Los nodos de ``nodo`` sin entrar en funciones ni comprensiones (que se dan)."""
    pila, propios, anidadas = list(ast.iter_child_nodes(nodo)), [], []
    while pila:
        n = pila.pop()
        if isinstance(n, _ALCANCES):
            anidadas.append(n)
            continue
        propios.append(n)
        pila.extend(ast.iter_child_nodes(n))
    return propios, anidadas


def _asignados(nodo) -> list[str]:
    propios, anidadas = _hijos(nodo)
    out = [n.id for n in propios if isinstance(n, ast.Name)
           and isinstance(n.ctx, ast.Store)]
    return out + [f.name for f in anidadas if isinstance(f, ast.FunctionDef)]


def _libres(f) -> set[str]:
    """Nombres que ``f`` (o algo anidado en ella) lee de afuera."""
    propios, anidadas = _hijos(f)
    leidos = {n.id for n in propios if isinstance(n, ast.Name)
              and isinstance(n.ctx, ast.Load)}
    for g in anidadas:
        leidos |= _libres(g)
    args = f.args.args if hasattr(f, "args") and hasattr(f.args, "args") else []
    if isinstance(f, ast.GeneratorExp | ast.ListComp | ast.SetComp | ast.DictComp):
        args = []
        leidos -= {n.id for c in f.generators for n in ast.walk(c.target)
                   if isinstance(n, ast.Name)}
    return leidos - set(_asignados(f)) - {a.arg for a in args}


def test_las_clausuras_no_se_pisan():
    main = _main()
    asignados = _asignados(main)
    veces = {n: asignados.count(n) for n in set(asignados)}
    _, anidadas = _hijos(main)
    leidos = set().union(*(_libres(f) for f in anidadas
                           if isinstance(f, ast.FunctionDef | ast.Lambda)))
    pisados = sorted(n for n in leidos if veces.get(n, 0) > 1)
    assert not pisados, f"leidos por funciones anidadas y reasignados: {pisados}"


class _Panel:
    def __init__(self):
        self.filas = []

    def anotar(self, f):
        self.filas.append(f)


def test_revisar_vllm(tmp_path):
    import llaves_q4

    p = _Panel()
    llaves_q4.revisar_vllm(p, RAIZ)
    assert p.filas[-1].startswith("vllm         ok ")
    with pytest.raises(SystemExit, match="no se mide"):
        llaves_q4.revisar_vllm(p, tmp_path)
    assert p.filas[-1].startswith("vllm         MAL")


def test_excepcion_deja_fila_mal():
    main = _main()
    manejadores = [h for n in ast.walk(main) if isinstance(n, ast.Try)
                   for h in n.handlers if isinstance(h.type, ast.Name)
                   and h.type.id == "BaseException"]
    textos = [ast.unparse(h) for h in manejadores]
    assert any("MAL excepcion" in t and "raise" in t for t in textos), textos
