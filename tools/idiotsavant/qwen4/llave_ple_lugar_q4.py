"""Filas ``llave PLE VRAM``, ``llave PLE disco`` y ``llave soltar`` de pruebas_q4.py
(DECISIONES 62).

Leen el registro del servidor (vllm/idiotsavant/ple_lugar_q4.py y ple_int4g32m.py):

* ``--ple-vram``: en los dos rangos de TP la tabla int4g32m quedo ``(placa)`` y la
  KV que vLLM reservo (``GPU KV cache size: N tokens``) llega a M = max_model_len x
  max_num_seqs de su linea de argumentos. (Sin tocar el motor, compartido con el 27B:
  si no entra max_model_len, vLLM ya corta al arrancar.)
* ``--soltar-carga``: los dos rangos dijeron ``[Q4 soltar carga] DONTNEED sobre N
  safetensors``.
* ``--ple-disco``: en los dos rangos la tabla quedo ``(disco)`` y mapeada (``[PLE
  disco] tabla de este rango en disco``); la fila avisa que los tiempos de prefill de
  la corrida no valen y anota lo residente que dijo el hilo (si ya hablo).
"""

import pathlib
import re

import registro_servidor

TP = 2
_TABLA = re.compile(r"Worker_TP(\d+)[^\n]*\[PLE int4g32m\] tabla de este rango: (\d+) "
                    r"filas de (\d+) B \(([^)]*)\)")
_KV = re.compile(r"GPU KV cache size: ([\d,]+) tokens")
_LARGO = re.compile(r"'max_model_len': (\d+)")
_PEDIDOS = re.compile(r"'max_num_seqs': (\d+)")
_DISCO = re.compile(r"Worker_TP(\d+)[^\n]*\[PLE disco\] tabla de este rango en disco: "
                    r"(\S+), (\d+) filas")
_RESIDENTE = re.compile(r"Worker_TP(\d+)[^\n]*\[PLE disco\] residente (\d+) MiB "
                        r"\(max (\d+), tope (\d+)\), soltada (\d+) veces")


def _tablas(texto: str) -> dict[int, tuple[int, int, str]]:
    return {int(r): (int(n), int(b), donde) for r, n, b, donde in _TABLA.findall(texto)}


def revisar_vram_texto(texto: str) -> tuple[bool, str]:
    tablas = _tablas(texto)
    donde = [tablas.get(r, (0, 0, "-"))[2] for r in range(TP)]
    gib = [round(tablas[r][0] * tablas[r][1] / 2**30, 2) if r in tablas else None
           for r in range(TP)]
    kv, largo, pedidos = (_KV.findall(texto), _LARGO.findall(texto),
                          _PEDIDOS.findall(texto))
    tokens = int(kv[-1].replace(",", "")) if kv else None
    minimo = int(largo[0]) * int(pedidos[0]) if largo and pedidos else None
    ok = (donde == ["placa"] * TP and tokens is not None and minimo is not None
          and tokens >= minimo)
    n = "?" if tokens is None else f"{tokens:,}"
    m = "?" if minimo is None else f"{minimo:,}"
    fila = (f"llave PLE VRAM {'ok ' if ok else 'MAL'} tabla por rango en {donde} "
            f"({gib} GiB), KV {n} tokens (minimo {m} = max_model_len x "
            "max_num_seqs)")
    return ok, fila


def revisar_disco_texto(texto: str) -> tuple[bool, str]:
    tablas = _tablas(texto)
    donde = [tablas.get(r, (0, 0, "-"))[2] for r in range(TP)]
    mapeadas = {int(r): ruta for r, ruta, _ in _DISCO.findall(texto)}
    residente = {int(r): (int(a), int(m), int(t), int(s))
                 for r, a, m, t, s in _RESIDENTE.findall(texto)}
    errores = texto.count("VLLM_Q4_PLE_DISCO:")
    ok = donde == ["disco"] * TP and set(mapeadas) == set(range(TP)) and not errores
    res = ", ".join(f"r{r} {a} MiB (max {m}, tope {t}, soltada {s})"
                    for r, (a, m, t, s) in sorted(residente.items())) or "sin medir aun"
    fila = (f"llave PLE disco {'ok ' if ok else 'MAL'} SOLO PRUEBA, los tiempos de "
            f"prefill de esta corrida NO valen: tabla por rango en {donde}, mapeada en "
            f"los rangos {sorted(mapeadas)}; residente {res}; {errores} errores")
    return ok, fila


_SOLTAR = re.compile(r"Worker_TP(\d+)[^\n]*\[Q4 soltar carga\] DONTNEED sobre "
                     r"(\d+) safetensors \(([\d.]+) GiB\)")


def revisar_soltar_texto(texto: str) -> tuple[bool, str]:
    """``--soltar-carga``: los dos rangos soltaron cada safetensors al cerrarlo."""
    por_rango = {int(r): (int(n), float(g)) for r, n, g in _SOLTAR.findall(texto)}
    ok = set(por_rango) == set(range(TP)) and all(n > 0 for n, _ in
                                                  por_rango.values())
    fila = (f"llave soltar  {'ok ' if ok else 'MAL'} VLLM_Q4_SOLTAR_CARGA=1: por rango "
            f"{[por_rango.get(r) for r in range(TP)]} (archivos, GiB) soltados "
            "mientras cargaba; el pico va en la fila scope")
    return ok, fila


def revisar_soltar_carga(log: pathlib.Path, panel) -> None:
    ok, fila = revisar_soltar_texto(registro_servidor.leer(log))
    panel.anotar(fila)
    if not ok:
        raise SystemExit(f"VLLM_Q4_SOLTAR_CARGA=1 no llego a la carga: ver {log}")


def revisar_ple_vram(log: pathlib.Path, panel) -> None:
    """Con la firma de las revisiones de pruebas_q4.py: anota la fila y corta si MAL."""
    ok, fila = revisar_vram_texto(registro_servidor.leer(log))
    panel.anotar(fila)
    if not ok:
        raise SystemExit(f"VLLM_Q4_PLE_VRAM=1 no llego entero al modelo: ver {log}")


def revisar_ple_disco(log: pathlib.Path, panel) -> None:
    ok, fila = revisar_disco_texto(registro_servidor.leer(log))
    panel.anotar(fila)
    if not ok:
        raise SystemExit(f"VLLM_Q4_PLE_DISCO=1 no llego entero al modelo: ver {log}")
