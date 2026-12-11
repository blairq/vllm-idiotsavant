"""Juicio de bucles que se suma al de ``opencode_juez.py`` en las tareas de
evaluacion (``tareas_eval.py``), y las filas para comparar dos modelos.

El juez ya marca como bucle la misma llamada (nombre y argumentos) 3 o mas veces
seguidas, el ``doom_loop`` de opencode, el texto repetido (un tramo de 200
caracteres 3 veces en el ultimo tercio) y cuenta los cortes por ``max_tokens``
(``finish_reason`` length). Aca se suma:

- **argumentos vacios repetidos**: la misma herramienta llamada con argumentos vacios
  (``{}``, ``null``, ``""`` o todos los valores vacios) ``SEGUIDAS`` veces o mas en
  la sesion, seguidas o no (el bucle de la noche del 10-12: ``read`` sin ruta una y
  otra vez con otras llamadas en el medio). Va como bucle: la sesion queda MAL.
- **texto degenerado** en lo que el agente escribio: secuencias de escapes literales
  (``\\n\\n\\n`` o ``\\u{``) como las de ``cajas/degenerado/gen_catalog.cjs``, que
  escribio el modelo en un bucle de esa noche. Va como aviso por archivo (un
  ``"\\n\\n\\n"`` puede ser legitimo); en las tareas del catalogo la verificacion lo
  hace MAL.
"""

from __future__ import annotations

import json
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import opencode_juez as J  # noqa: E402

SEGUIDAS = J.SEGUIDAS
ESCAPES = re.compile(r"(?:\\n){3,}|\\u\{")


def escapes_degenerados(texto: str) -> str | None:
    """Que secuencia degenerada tiene ``texto`` (None si ninguna)."""
    hallados = ESCAPES.findall(texto)
    if not hallados:
        return None
    return f"{len(hallados)} secuencias como {hallados[0][:12]!r}"


def _vacio(x) -> bool:
    if x in (None, "", {}, []):
        return True
    if isinstance(x, str):
        try:
            return _vacio(json.loads(x)) if x.strip() else True
        except ValueError:
            return False
    if isinstance(x, dict):
        return all(v in (None, "", [], {}) for v in x.values())
    return False


def sin_argumentos(pedidos: list[dict]) -> set[str]:
    """Las herramientas ofrecidas que no piden ningun argumento (esquema sin
    ``required``): llamarlas vacias es lo normal."""
    out: set[str] = set()
    for r in pedidos:
        for nombre, sch in J.herramientas_del_pedido(r.get("pedido")).items():
            if not (sch or {}).get("required"):
                out.add(nombre)
    return out


def vacias_repetidas(eventos: list[dict], pedidos: list[dict] | None = None,
                     veces: int = SEGUIDAS) -> list[tuple[str, int]]:
    """[(herramienta, llamadas con argumentos vacios)] con ``veces`` o mas, sin las
    herramientas que no piden argumentos (``sin_argumentos``)."""
    libres = sin_argumentos(pedidos or [])
    cuenta: dict[str, int] = {}
    for p in J.llamadas_cliente(eventos):
        n = p.get("tool", "?")
        if n not in libres and _vacio((p.get("state") or {}).get("input")):
            cuenta[n] = cuenta.get(n, 0) + 1
    return sorted((n, c) for n, c in cuenta.items() if c >= veces)


def escritos_degenerados(repo: pathlib.Path, base: dict) -> list[str]:
    """Los archivos de texto que el agente dejo distintos de la caja y tienen
    escapes degenerados: ``ruta: detalle``."""
    out = []
    if not repo.is_dir():
        return out
    for p in sorted(repo.rglob("*")):
        rel = p.relative_to(repo)
        if not p.is_file() or ".git" in rel.parts:
            continue
        crudo = p.read_bytes()
        previo = base.get(str(rel))
        if previo is not None and crudo == (previo if isinstance(previo, bytes)
                                            else previo.encode()):
            continue
        try:
            texto = crudo.decode()
        except UnicodeDecodeError:
            continue
        malo = escapes_degenerados(texto)
        if malo:
            out.append(f"{rel}: {malo}")
    return out


def sumar_al_juicio(juicio: dict, eventos: list[dict], pedidos: list[dict],
                    repo: pathlib.Path, base: dict) -> dict:
    """Agrega a ``juicio`` (el de ``opencode_juez.juzgar``) los bucles de argumentos
    vacios y la lista ``degenerados``; devuelve el mismo dict."""
    for nombre, n in vacias_repetidas(eventos, pedidos):
        juicio.setdefault("loops", []).append(
            {"tipo": "vacias", "clave": nombre, "veces": n})
    juicio["degenerados"] = escritos_degenerados(repo, base)
    return juicio


def filas_evaluacion(vs: list[dict]) -> list[str]:
    """Las filas de comparacion entre modelos (sin el prefijo ``fila``): bucles por
    tipo, texto degenerado, cortes por largo y tokens de salida por agente."""
    tipos: dict[str, int] = {}
    for v in vs:
        for lp in v.get("loops") or []:
            tipos[lp["tipo"]] = tipos.get(lp["tipo"], 0) + 1
    degen = [f"{v['id']}: {d}" for v in vs for d in v.get("degenerados") or []]
    cortes = sum(v.get("cortadas_tope_tokens", 0) for v in vs)
    por_agente: dict[str, list[int]] = {}
    for v in vs:
        tk = v.get("tokens") or {}
        x = por_agente.setdefault(v.get("agente") or "?", [0, 0, 0])
        x[0] += 1
        x[1] += tk.get("prompt", 0)
        x[2] += tk.get("completion", 0)
    total = sum(x[2] for x in por_agente.values())
    filas = [
        f"bucles eval  {'ok ' if not tipos else 'MAL'} por tipo "
        f"{dict(sorted(tipos.items())) or 'ninguno'} (llamada = misma llamada "
        f">= {SEGUIDAS} seguidas; vacias = argumentos vacios >= {SEGUIDAS}; texto "
        "= texto repetido; doom_loop)",
        f"degenerado   {'ok ' if not degen else 'AVISO'} {len(degen)} archivos con "
        "escapes literales" + (f": {'; '.join(degen[:4])}" if degen else ""),
        f"cortes largo {'ok ' if not cortes else 'MAL'} {cortes} respuestas "
        "cortadas por max_tokens (finish_reason length)",
        "tokens agente ok  " + "; ".join(
            f"{a}: {x[0]} sesiones, prompt {x[1]}, generados {x[2]}"
            for a, x in sorted(por_agente.items())),
        f"tokens salida ok  {total} generados en {len(vs)} sesiones (media "
        f"{total // max(len(vs), 1)} por sesion): para comparar modelos con la "
        "misma tanda",
    ]
    return filas
