"""Fila ``llave arbol`` (``--arbol``, VLLM_Q4_ARBOL; DECISIONES fila 81), con el
servidor arriba, leyendo su registro EN LOS DOS RANGOS de TP: el runner del arbol del
Qwen4 quedo instalado (``[Q4 ARBOL] instalado en el runner v2: forma con hojas de
...``), con la forma que se sirve.
"""

import pathlib
import re

import registro_servidor

TP = 2
_INSTALADO = re.compile(r"Worker_TP(\d+).*?\[Q4 ARBOL\] instalado en el runner v2: "
                        r"forma con hojas de (.+)$", re.M)


def revisar_texto(texto: str) -> tuple[bool, str]:
    vistos = {int(r): forma.strip() for r, forma in _INSTALADO.findall(texto)}
    ok = sorted(vistos) == list(range(TP)) and len(set(vistos.values())) == 1
    partes = "; ".join(f"r{r}: {f}" for r, f in sorted(vistos.items()))
    return ok, (f"llave arbol {'ok ' if ok else 'MAL'} VLLM_Q4_ARBOL=1: "
                + (partes or "sin la linea [Q4 ARBOL] instalado"))


def revisar_arbol(log: pathlib.Path, panel) -> None:
    ok, fila = revisar_texto(registro_servidor.leer(log))
    panel.anotar(fila)
    if not ok:
        raise SystemExit(f"VLLM_Q4_ARBOL=1 no llego a los dos rangos: ver {log}")


_HOJAS = re.compile(r"Worker_TP(\d+).*?\[Q4 ARBOL\] hojas aceptadas (\d+) en (\d+) "
                    r"pasos con hojas")


def revisar_texto_hojas(texto: str, sin_aceptar: bool = False) -> tuple[bool, str]:
    """Fila ``arbol hojas`` (``--arbol-hojas``): la ultima cuenta de cada rango;
    MAL si un rango no acepto ninguna hoja (el camino de la hoja no se ejercito).
    Con ``sin_aceptar`` (``--arbol-sin-aceptar``): MAL si acepto alguna o si no hubo
    pasos con hojas."""
    ultimas = {int(r): (int(h), int(p)) for r, h, p in _HOJAS.findall(texto)}
    ok = (sorted(ultimas) == list(range(TP))
          and all((h == 0 and p > 0) if sin_aceptar else h > 0
                  for h, p in ultimas.values()))
    partes = "; ".join(f"r{r}: {h} hojas en {p} pasos con hojas"
                       for r, (h, p) in sorted(ultimas.items()))
    return ok, (f"arbol hojas {'ok ' if ok else 'MAL'} aceptadas: "
                + (partes or "sin la linea [Q4 ARBOL] hojas aceptadas"))


def revisar_hojas(log: pathlib.Path, panel, sin_aceptar: bool = False) -> None:
    ok, fila = revisar_texto_hojas(registro_servidor.leer(log), sin_aceptar)
    panel.anotar(fila)
    if not ok:
        raise SystemExit(f"VLLM_Q4_ARBOL_HOJAS: cuenta de hojas aceptadas MAL "
                         f"(sin aceptar: {sin_aceptar}): ver {log}")


def _revisar_diag(log: pathlib.Path, panel, nombre: str, variable: str,
                  marca: str) -> None:
    vistos = {int(r): f.strip() for r, f in _INSTALADO.findall(
        registro_servidor.leer(log))}
    ok = (sorted(vistos) == list(range(TP))
          and all(marca in f for f in vistos.values()))
    panel.anotar(f"llave {nombre} {'ok ' if ok else 'MAL'} {variable}=1: "
                 + ("; ".join(f"r{r}: {f}" for r, f in sorted(vistos.items()))
                    or "sin la linea [Q4 ARBOL] instalado"))
    if not ok:
        raise SystemExit(f"{variable}=1 no llego a los dos rangos: ver {log}")


def revisar_sin_aceptar(log: pathlib.Path, panel) -> None:
    """Fila ``llave arbol sin aceptar`` (``--arbol-sin-aceptar``): los dos rangos
    instalaron el arbol con hojas y el diagnostico prendido."""
    _revisar_diag(log, panel, "arbol sin aceptar", "VLLM_Q4_ARBOL_SIN_ACEPTAR",
                  "sin aceptar (diagnostico)")


def revisar_espejo(log: pathlib.Path, panel) -> None:
    """Fila ``llave arbol espejo`` (``--arbol-espejo``): lo mismo con el espejo."""
    _revisar_diag(log, panel, "arbol espejo", "VLLM_Q4_ARBOL_ESPEJO",
                  "espejo (diagnostico)")
