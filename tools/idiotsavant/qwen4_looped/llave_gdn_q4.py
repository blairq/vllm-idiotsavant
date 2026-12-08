"""Filas ``llave GDN`` de pruebas_q4.py: VLLM_Q4_GDN_SIN_CEROS / VLLM_Q4_GDN_SK70
llegaron enteras al servidor.

Con el servidor arriba, lee su registro y comprueba EN LOS DOS RANGOS de TP la linea
``[SK-70] GDN decode: N capas sin rellenos, M por sk70_gdn_decode1, S sin juntar`` de
vllm/idiotsavant/gdn_sk70_q4.py: N + S = 30 (las GDN), S <= 1 (con --a8 la capa 0 no
se junta: su in_proj_ba no comparte escala global con qkvz, COMO_PROBAR "W4A8") y
M = N con --gdn-sk70 o 0 sin ella. MAL tambien si un paso de decode volvio a Triton
con SK-70 prendida (``VLLM_Q4_GDN_SK70=1 pero``).
"""

import pathlib
import re

TP = 2
CAPAS_GDN = 30
_CARGA = re.compile(
    r"Worker_TP(\d+).*?\[SK-70\] GDN decode: (\d+) capas sin rellenos, (\d+) por "
    r"sk70_gdn_decode1, (\d+) sin juntar")
SUELTAS_MAX = 1
_PREFIJOS = re.compile(r"^((?:\(Worker_TP\d+ pid=\d+\) )+)")
_UNO = re.compile(r"\(Worker_TP\d+ pid=\d+\) ")
_NIVEL = re.compile(r"^(INFO|WARNING|ERROR|DEBUG) \d\d-\d\d ")


def con_rangos(texto: str) -> str:
    """vLLM escribe el prefijo ``(Worker_TPn pid=…) `` aparte del texto: con los dos
    rangos a la vez sale ``(Worker_TP0 …) (Worker_TP1 …) INFO <de TP0>`` y en el renglon
    siguiente ``INFO <de TP1>`` sin prefijo (visto el 07-12 en la carga de SK-71). El
    texto va con el primer prefijo y cada renglon de log sin prefijo que sigue toma, en
    orden, los que sobraron."""
    out, sobran = [], []
    for linea in texto.splitlines():
        m = _PREFIJOS.match(linea)
        if m:
            prefijos = _UNO.findall(m.group(1))
            sobran = prefijos[1:]
            linea = prefijos[0] + linea[m.end():]
        elif sobran and _NIVEL.match(linea):
            linea = sobran.pop(0) + linea
        out.append(linea)
    return "\n".join(out)


def _leer(log: pathlib.Path) -> str:
    return con_rangos(log.read_text(errors="replace"))


def revisar_texto(texto: str, sk70: bool) -> tuple[bool, str]:
    rangos = {int(r): (int(n), int(m), int(s)) for r, n, m, s in _CARGA.findall(texto)}
    triton = texto.count("VLLM_Q4_GDN_SK70=1 pero")
    ok = (sorted(rangos) == list(range(TP)) and triton == 0
          and all(n + s == CAPAS_GDN and s <= SUELTAS_MAX and m == (n if sk70 else 0)
                  for n, m, s in rangos.values()))
    nombre = "VLLM_Q4_GDN_SK70" if sk70 else "VLLM_Q4_GDN_SIN_CEROS"
    partes = [f"r{r}: {n} sin rellenos, {m} por sk70, {s} sin juntar"
              for r, (n, m, s) in sorted(rangos.items())]
    fila = (f"llave GDN    {'ok ' if ok else 'MAL'} {nombre}=1: "
            + ("; ".join(partes) if partes else "sin linea de carga")
            + f" (de {CAPAS_GDN}, a lo sumo {SUELTAS_MAX} sin juntar)"
            + (f"; {triton} pasos de decode por Triton" if triton else ""))
    return ok, fila


def _revisar(log: pathlib.Path, panel, sk70: bool) -> None:
    ok, fila = revisar_texto(_leer(log), sk70)
    panel.anotar(fila)
    if not ok:
        raise SystemExit(f"la llave del GDN no llego entera al modelo: ver {log}")


def revisar_gdn_sin_ceros(log: pathlib.Path, panel) -> None:
    """Firma de las revisiones de pruebas_q4.py; con --gdn-sk70 la fila la hace
    revisar_gdn_sk70 (esta no se queja de las 30 por sk70)."""
    texto = _leer(log)
    sk70 = bool(re.search(r"\[SK-70\] GDN decode: \d+ capas sin rellenos, [1-9]",
                          texto))
    if not sk70:
        _revisar(log, panel, False)


def revisar_gdn_sk70(log: pathlib.Path, panel) -> None:
    _revisar(log, panel, True)


# ───────────── VLLM_Q4_GDN_SK71 ─────────────
_CARGA71 = re.compile(
    r"Worker_TP(\d+).*?\[SK-71\] GDN: (\d+) capas por sk71_gdn_verif con (\d+) filas "
    r"por pedido, (\d+) sin juntar")
_PASO71 = re.compile(r"Worker_TP(\d+).*?\[SK-71\] paso de (\d+) pedidos con T=(\d+) "
                     r"filas")


def revisar_texto_sk71(texto: str) -> tuple[bool, str]:
    """Carga en los dos rangos (N + S = 30, S <= 1, las filas por pedido del modo) y al
    menos un paso por SK-71 en cada rango con esas filas; ningun error de SK-71."""
    carga = {int(r): (int(n), int(t), int(s)) for r, n, t, s in _CARGA71.findall(texto)}
    pasos: dict = {}
    for r, n, t in _PASO71.findall(texto):
        pasos.setdefault(int(r), set()).add(int(t))
    errores = texto.count("VLLM_Q4_GDN_SK71=1 pero")
    ok = (sorted(carga) == list(range(TP)) and errores == 0
          and all(n + s == CAPAS_GDN and s <= SUELTAS_MAX for n, _, s in carga.values())
          and all(carga[r][1] in pasos.get(r, set()) for r in carga))
    partes = [f"r{r}: {n} por sk71 con {t} filas, {s} sin juntar, pasos con T="
              + (",".join(map(str, sorted(pasos.get(r, set())))) or "ninguno")
              for r, (n, t, s) in sorted(carga.items())]
    fila = (f"llave GDN    {'ok ' if ok else 'MAL'} VLLM_Q4_GDN_SK71=1: "
            + ("; ".join(partes) if partes else "sin linea de carga")
            + f" (de {CAPAS_GDN}, a lo sumo {SUELTAS_MAX} sin juntar)"
            + (f"; {errores} errores de SK-71" if errores else ""))
    return ok, fila


def revisar_gdn_sk71(log: pathlib.Path, panel) -> None:
    """Los pasos se anotan la primera vez que se ven (en la captura de los grafos
    tambien): dicen que la forma paso por SK-71, no cuantas veces corrio."""
    ok, fila = revisar_texto_sk71(_leer(log))
    panel.anotar(fila)
    if not ok:
        raise SystemExit(f"la llave SK-71 del GDN no llego entera al modelo: ver {log}")


# ───────────── VLLM_Q4_GDN_SK71_Q8 ─────────────
_CARGA71Q8 = re.compile(
    r"Worker_TP(\d+).*?\[SK-71\] GDN: (\d+) capas por sk71_gdn_verif con \d+ filas "
    r"por pedido, \d+ sin juntar[^,]*, (\d+) con la entrada int8 de out_proj")


def revisar_texto_sk71_q8(texto: str) -> tuple[bool, str]:
    """Rotacion fundida de SK-71: en los dos rangos, todas las capas por SK-71 escriben
    tambien la entrada int8 de out_proj (Q = N), sin errores de SK-71."""
    carga = {int(r): (int(n), int(q)) for r, n, q in _CARGA71Q8.findall(texto)}
    errores = texto.count("VLLM_Q4_GDN_SK71=1 pero")
    ok = (sorted(carga) == list(range(TP)) and errores == 0
          and all(q == n > 0 for n, q in carga.values()))
    partes = [f"r{r}: {q} de {n} capas SK-71 con la entrada int8 de out_proj"
              for r, (n, q) in sorted(carga.items())]
    fila = (f"llave GDN q8 {'ok ' if ok else 'MAL'} VLLM_Q4_GDN_SK71_Q8=1: "
            + ("; ".join(partes) if partes else "sin linea de carga")
            + (f"; {errores} errores de SK-71" if errores else ""))
    return ok, fila


def revisar_gdn_sk71_q8(log: pathlib.Path, panel) -> None:
    ok, fila = revisar_texto_sk71_q8(_leer(log))
    panel.anotar(fila)
    if not ok:
        raise SystemExit(f"VLLM_Q4_GDN_SK71_Q8=1 no llego entera al modelo: ver {log}")
