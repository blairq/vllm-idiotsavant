"""Filas ``llave ar ll`` y ``llave sk56b`` de pruebas_q4.py: VLLM_Q4_AR_LL y
VLLM_Q4_LM_HEAD_SK56B llegaron a las dos placas.

* AR LL: ``[Q4 AR LL] rango R: P2P listo`` y ``[Q4 AR LL] rango R: primera suma por
  SK-24ll`` en los dos rangos (vllm/idiotsavant/ar_ll_q4.py).
* SK-56b: ``[Q4 LM HEAD SK56B] dispositivo D`` en las dos placas
  (vllm/idiotsavant/lm_head_int8_q4.py).

Que den los mismos bits lo dicen las pruebas de kernel y los hashes de la corrida.
"""

import pathlib
import re

import registro_servidor

TP = 2
_LISTO = re.compile(r"\[Q4 AR LL\] rango (\d+): P2P listo")
_PRIMERA = re.compile(
    r"\[Q4 AR LL\] rango (\d+): primera suma por SK-24ll \((\w+), (\d+)"
)
_SK56B = re.compile(r"\[Q4 LM HEAD SK56B\] dispositivo (\d+): ")
_DIAG = re.compile(r"\[Q4 DIAG ESPERA\] dispositivo (\d+): (\d+) ciclos")
_HUELLAS = re.compile(
    r"\[Q4 DIAG HUELLAS\] dispositivo cuda:(\d+): huellas por paso en (\S+)")


def revisar_ar_ll_texto(texto: str) -> tuple[bool, str]:
    listo = sorted({int(r) for r in _LISTO.findall(texto)})
    primera = {int(r): (e, int(t)) for r, e, t in _PRIMERA.findall(texto)}
    ok = listo == list(range(TP)) and sorted(primera) == list(range(TP))
    partes = [f"r{r}: {e} con {t} filas" for r, (e, t) in sorted(primera.items())]
    return ok, (f"llave ar ll {'ok ' if ok else 'MAL'} VLLM_Q4_AR_LL=1: listo en "
                f"{listo or 'ninguno'}; " + ("; ".join(partes) or "sin primera suma"))


def revisar_sk56b_texto(texto: str) -> tuple[bool, str]:
    vistos = sorted({int(d) for d in _SK56B.findall(texto)})
    ok = len(vistos) == TP
    return ok, (f"llave sk56b {'ok ' if ok else 'MAL'} VLLM_Q4_LM_HEAD_SK56B=1: "
                f"dispositivos {vistos or 'ninguno'}")


_EMB_P2P = re.compile(
    r"\[Q4 EMB P2P\] rango (\d+): primera suma del embedding por P2P \((\d+)")
_PLE_P2P = re.compile(
    r"\[Q4 PLE P2P\] rango (\d+): primera suma de la tabla por SK-96 \((\d+)")


def _revisar_cruce_texto(patron, fila: str, variable: str,
                         texto: str) -> tuple[bool, str]:
    vistos = {int(r): int(t) for r, t in patron.findall(texto)}
    ok = sorted(vistos) == list(range(TP))
    partes = [f"r{r}: {t} filas" for r, t in sorted(vistos.items())]
    return ok, (f"{fila} {'ok ' if ok else 'MAL'} {variable}=1: primera suma por P2P "
                + ("; ".join(partes) or "en ningun rango"))


def revisar_emb_p2p_texto(texto: str) -> tuple[bool, str]:
    return _revisar_cruce_texto(_EMB_P2P, "llave emb p2p", "VLLM_Q4_EMB_P2P", texto)


def revisar_ple_p2p_texto(texto: str) -> tuple[bool, str]:
    return _revisar_cruce_texto(_PLE_P2P, "llave ple p2p", "VLLM_Q4_PLE_P2P", texto)


def revisar_diag_espera_texto(texto: str) -> tuple[bool, str]:
    vistos = {int(d): int(c) for d, c in _DIAG.findall(texto)}
    ok = len(vistos) == TP and all(c > 0 for c in vistos.values())
    return ok, (f"llave diag espera {'ok ' if ok else 'MAL'} "
                f"VLLM_Q4_DIAG_ESPERA_CICLOS: {vistos or 'sin linea'}")


_VIVO = re.compile(r"\[Q4 VIVO\] dispositivo \S+: instalado; rango (\d+), control "
                   r"(\d+) %, captura nivel (\d+)")
_VIVO_RUTAS = re.compile(r"\[Q4 VIVO\] rutas: (.*)")


def revisar_vivo_texto(texto: str) -> tuple[bool, str]:
    """Bien si los dos rangos instalaron el borrador vivo (mismo por ciento de
    control) y el proceso de la API registro sus rutas."""
    vistos = {int(r): (int(c), int(n)) for r, c, n in _VIVO.findall(texto)}
    rutas = _VIVO_RUTAS.findall(texto)
    controles = {c for c, _ in vistos.values()}
    ok = sorted(vistos) == list(range(TP)) and len(controles) == 1 and bool(rutas)
    partes = [f"r{r}: control {c} %, captura {n}"
              for r, (c, n) in sorted(vistos.items())]
    return ok, (f"llave vivo {'ok ' if ok else 'MAL'} VLLM_Q4_VIVO=1: "
                + ("; ".join(partes) or "en ningun rango")
                + f"; rutas {rutas[-1] if rutas else 'sin registrar'}")


def revisar_vivo(log: pathlib.Path, panel) -> None:
    _revisar(revisar_vivo_texto, log, panel, "VLLM_Q4_VIVO")


def _revisar(fn, log: pathlib.Path, panel, variable: str) -> None:
    ok, fila = fn(registro_servidor.leer(log))
    panel.anotar(fila)
    if not ok:
        raise SystemExit(f"{variable}=1 no llego a las dos placas: ver {log}")


def revisar_ar_ll(log: pathlib.Path, panel) -> None:
    _revisar(revisar_ar_ll_texto, log, panel, "VLLM_Q4_AR_LL")


def revisar_sk56b(log: pathlib.Path, panel) -> None:
    _revisar(revisar_sk56b_texto, log, panel, "VLLM_Q4_LM_HEAD_SK56B")


def revisar_emb_p2p(log: pathlib.Path, panel) -> None:
    _revisar(revisar_emb_p2p_texto, log, panel, "VLLM_Q4_EMB_P2P")


def revisar_ple_p2p(log: pathlib.Path, panel) -> None:
    _revisar(revisar_ple_p2p_texto, log, panel, "VLLM_Q4_PLE_P2P")


def revisar_diag_espera(log: pathlib.Path, panel) -> None:
    _revisar(revisar_diag_espera_texto, log, panel, "VLLM_Q4_DIAG_ESPERA_CICLOS")


_BORRADOR = re.compile(
    r"\[Q4 BORRADOR MUESTREO\] dispositivo (\d+): recorrido propio instalado; "
    r"penalizaciones (si|no), filtros (si|no), borrador (\w+), arbol (si|no)")
_BORRADOR_PRIMER = re.compile(
    r"\[Q4 BORRADOR MUESTREO\] dispositivo (\d+): primer recorrido propio")


def _revisar_borrador_texto(texto: str, cual: str) -> tuple[bool, str]:
    """``cual``: ``penal`` o ``filtros``. Bien si los dos dispositivos instalaron el
    recorrido propio con esa opcion (los filtros, con el borrador probabilistico) y
    lo corrieron al menos una vez."""
    instalado = {int(d): (pen, fil, met)
                 for d, pen, fil, met, _ in _BORRADOR.findall(texto)}
    primer = sorted({int(d) for d in _BORRADOR_PRIMER.findall(texto)})
    if cual == "penal":
        bien_d = [d for d, (pen, _, _) in instalado.items() if pen == "si"]
        variable = "VLLM_Q4_BORRADOR_PENAL"
    else:
        bien_d = [d for d, (_, fil, met) in instalado.items()
                  if fil == "si" and met == "probabilistic"]
        variable = "VLLM_Q4_BORRADOR_FILTROS"
    ok = sorted(bien_d) == list(range(TP)) and primer == list(range(TP))
    partes = [f"d{d}: penalizaciones {p}, filtros {f}, borrador {m}"
              for d, (p, f, m) in sorted(instalado.items())]
    return ok, (f"llave borrador {cual} {'ok ' if ok else 'MAL'} {variable}=1: "
                + ("; ".join(partes) or "sin instalar")
                + f"; primer recorrido en {primer or 'ninguno'}")


def revisar_borrador_penal_texto(texto: str) -> tuple[bool, str]:
    return _revisar_borrador_texto(texto, "penal")


def revisar_borrador_filtros_texto(texto: str) -> tuple[bool, str]:
    return _revisar_borrador_texto(texto, "filtros")


_SPEC_ARGS = re.compile(r"non-default args: .*?'speculative_config': (\{[^}]*\})")


def revisar_borrador_sorteado_texto(texto: str) -> tuple[bool, str]:
    """Bien si la configuracion con que arranco el motor (la linea ``non-default
    args`` de vLLM; una sola para las dos placas) trae ``draft_sample_method``
    probabilistic y ningun dispositivo instalo el recorrido propio con los filtros
    (con las penalizaciones si puede: --borrador-penal va en la candidata,
    DECISIONES 69). Sin fila por dispositivo: sin opciones no anota nada."""
    specs = _SPEC_ARGS.findall(texto)
    spec = specs[-1] if specs else ""
    sortea = "'draft_sample_method': 'probabilistic'" in spec
    filtros = sorted({int(d) for d, _, fil, *_ in _BORRADOR.findall(texto)
                      if fil == "si"})
    penal = sorted({int(d) for d, pen, *_ in _BORRADOR.findall(texto)
                    if pen == "si"})
    ok = sortea and not filtros
    return ok, (f"llave borrador sorteado {'ok ' if ok else 'MAL'} "
                "BORRADOR_MUESTREO=probabilistic: draft_sample_method "
                + ("probabilistic" if sortea else "sin pedir" if spec
                   else "sin la linea non-default args")
                + " en la configuracion del motor (una para las dos placas); "
                "filtros " + (f"instalados en {filtros}" if filtros else "no")
                + "; penalizaciones " + (f"en {penal}" if penal else "no"))


def revisar_borrador_sorteado(log: pathlib.Path, panel) -> None:
    _revisar(revisar_borrador_sorteado_texto, log, panel, "BORRADOR_MUESTREO")


def revisar_borrador_penal(log: pathlib.Path, panel) -> None:
    _revisar(revisar_borrador_penal_texto, log, panel, "VLLM_Q4_BORRADOR_PENAL")


def revisar_borrador_filtros(log: pathlib.Path, panel) -> None:
    _revisar(revisar_borrador_filtros_texto, log, panel, "VLLM_Q4_BORRADOR_FILTROS")


_BORRADOR_CONTADORES = re.compile(
    r"\[Q4 BORRADOR MUESTREO\] dispositivo (\d+): contadores filas (\d+), "
    r"penalizaciones cambiaron (\d+), filtros cambiaron (\d+)")


def revisar_borrador_contadores_texto(texto: str, penal: bool,
                                      filtros: bool) -> tuple[bool, str]:
    """Al final de la prueba del modelo: el ultimo contador de cada dispositivo
    (filas que recorrio el recorrido propio y en cuantas las penalizaciones o los
    filtros cambiaron algun puntaje). Bien si los dos dispositivos recorrieron
    filas y, por cada opcion prendida, cambio al menos una. Los contadores se
    copian cada 32 pasos: pueden atrasar hasta ~64 pasos."""
    ultimo: dict[int, tuple[int, int, int]] = {}
    for d, f, p, fi in _BORRADOR_CONTADORES.findall(texto):
        ultimo[int(d)] = (int(f), int(p), int(fi))
    ok = sorted(ultimo) == list(range(TP))
    for f, p, fi in ultimo.values():
        ok = ok and f > 0 and (p > 0 or not penal) and (fi > 0 or not filtros)
    partes = [f"d{d}: filas {f}, penalizaciones cambiaron {p}, filtros cambiaron {fi}"
              for d, (f, p, fi) in sorted(ultimo.items())]
    return ok, (f"borrador contadores {'ok ' if ok else 'MAL'} "
                + ("; ".join(partes) or "sin contadores en el registro"))


def revisar_borrador_contadores(log: pathlib.Path, panel, penal: bool,
                                filtros: bool) -> bool:
    """Anota la fila; no corta la prueba (se lee al final)."""
    ok, fila = revisar_borrador_contadores_texto(registro_servidor.leer(log), penal,
                                                 filtros)
    panel.anotar(fila)
    return ok


_CALENTADO = re.compile(r"\[Q4 VIVO\] corrector calentado: (\d+) lanzamientos en "
                        r"([\d.]+) s \(([^)]*)\)")
_VIVO_ARBOL = re.compile(r"\[Q4 VIVO ARBOL\] (.*)")
_ERRORES_CAPA = re.compile(
    r"KeyError|\[Q4 VIVO\] corrector captura: \w+(Error|Exception)")


def revisar_vivo_corrector_texto(texto: str) -> tuple[bool, str]:
    """Al arrancar con la capa correctora (``VLLM_Q4_VIVO_CORRECTOR``): las lineas
    del calentamiento de cada rango (lanzamientos; el rango 0 con la captura, y con
    el arbol 9 mas: ``arbol_vivo.CapturaArbol.calentar``). Bien si hay dos."""
    vistos = _CALENTADO.findall(texto)
    ok = len(vistos) >= TP
    partes = [f"{n} lanzamientos en {s} s ({que})" for n, s, que in vistos]
    return ok, (f"llave vivo corrector {'ok ' if ok else 'MAL'} "
                "VLLM_Q4_VIVO_CORRECTOR=1: calentado "
                + ("; ".join(partes) or "sin linea"))


def revisar_vivo_corrector(log: pathlib.Path, panel) -> None:
    _revisar(revisar_vivo_corrector_texto, log, panel, "VLLM_Q4_VIVO_CORRECTOR")


def revisar_vivo_arbol_texto(texto: str) -> tuple[bool, str]:
    """Al final de la prueba del modelo con la capa y el arbol: la ultima linea
    ``[Q4 VIVO ARBOL]`` (contadores por version de la capa de lo capturado) y los
    errores de la captura (``KeyError``, avisos ``corrector captura: ...Error``).
    Bien si hay linea, ningun error, ninguna hoja sin correspondencia (la fila de
    hoja del paso distinta de la capturada al proponer) y, si hubo pasos con arbol
    y temperatura > 0, alguna hoja evaluada (sumado sobre las versiones)."""
    lineas = _VIVO_ARBOL.findall(texto)
    errores = len(_ERRORES_CAPA.findall(texto))
    ultima = lineas[-1] if lineas else ""
    evaluadas = sum(int(a) + int(b) for a, b in re.findall(
        r"cambiando el orden (\d+)/\d+, sin cambiarlo (\d+)/", ultima))
    sin_corr = sum(int(x) for x in re.findall(r"sin correspondencia (\d+)", ultima))
    arbol_t = sum(int(x) for x in re.findall(r"pasos con arbol y T > 0 (\d+)",
                                             ultima))
    ok = (bool(lineas) and errores == 0 and sin_corr == 0
          and not (arbol_t > 0 and evaluadas == 0))
    return ok, (f"vivo arbol {'ok ' if ok else 'MAL'} lineas {len(lineas)}, errores "
                f"de la captura {errores}; " + (ultima or "sin linea [Q4 VIVO ARBOL]"))


def revisar_vivo_arbol(log: pathlib.Path, panel) -> bool:
    """Anota la fila; no corta la prueba (se lee al final)."""
    ok, fila = revisar_vivo_arbol_texto(registro_servidor.leer(log))
    panel.anotar(fila)
    return ok


def revisar_diag_huellas_texto(texto: str) -> tuple[bool, str]:
    vistos = {int(d): c for d, c in _HUELLAS.findall(texto)}
    ok = sorted(vistos) == list(range(TP)) and len(set(vistos.values())) == 1
    return ok, (f"llave diag huellas {'ok ' if ok else 'MAL'} VLLM_Q4_DIAG_HUELLAS: "
                f"{vistos or 'sin linea'}")


def revisar_diag_huellas(log: pathlib.Path, panel) -> None:
    _revisar(revisar_diag_huellas_texto, log, panel, "VLLM_Q4_DIAG_HUELLAS")


_CAPAS = re.compile(
    r"\[Q4 DIAG HUELLAS CAPAS\] dispositivo cuda:(\d+): (\d+) puntos por capa")
_ESTADO = re.compile(
    r"\[Q4 DIAG HUELLAS ESTADO\] dispositivo cuda:(\d+) paso (\d+): (\d+) capas de "
    r"atencion y (\d+) de estado \(mamba\), ventana (\d+)-(\d+)")


def revisar_diag_huellas_capas_texto(texto: str,
                                     estado_pedido: bool = True) -> tuple[bool, str]:
    """Bien si cada rango declaro los mismos puntos por capa (mas de cero) y, con
    ``estado_pedido``, anoto el estado (atencion y mamba, mas de cero de cada uno) en
    la ventana. El estado se anota en los pasos de la ventana (600-700): al arrancar
    todavia no hay linea, se pide despues de la bateria."""
    capas = {int(d): int(n) for d, n in _CAPAS.findall(texto)}
    estado = {int(m[0]): tuple(int(x) for x in m[1:]) for m in _ESTADO.findall(texto)}
    ok_capas = (sorted(capas) == list(range(TP)) and len(set(capas.values())) == 1
                and min(capas.values()) > 0)
    ok_estado = (sorted(estado) == list(range(TP))
                 and len({e[1:] for e in estado.values()}) == 1
                 and all(e[1] > 0 and e[2] > 0 and e[3] <= e[0] <= e[4]
                         for e in estado.values()))
    ok = ok_capas and (ok_estado or not estado_pedido)
    fila = "llave diag huellas capas" if not estado_pedido else "diag huellas estado"
    falta = "sin linea" if estado_pedido else "despues de la bateria"
    return ok, (f"{fila} {'ok ' if ok else 'MAL'} "
                f"VLLM_Q4_DIAG_HUELLAS_CAPAS: puntos por capa {capas or 'sin linea'}; "
                f"estado (paso, atencion, mamba, ventana) {estado or falta}")


def revisar_diag_huellas_capas(log: pathlib.Path, panel) -> None:
    """Al arrancar: los puntos por capa."""
    _revisar(lambda t: revisar_diag_huellas_capas_texto(t, False), log, panel,
             "VLLM_Q4_DIAG_HUELLAS_CAPAS")


def revisar_diag_huellas_estado(log: pathlib.Path, panel) -> None:
    """Despues de la bateria: los puntos por capa y el estado de la ventana. Solo
    anota (ok o MAL): es del instrumento y no corta la corrida, que tiene que dejar
    su fila en pruebas.tsv para ``--igual-que``."""
    panel.anotar(revisar_diag_huellas_capas_texto(registro_servidor.leer(log))[1])


_W8_APAGADO = re.compile(
    r"\[Q4 BORRADOR W8\] dispositivo (\d+): apagado \(VLLM_Q4_BORRADOR_W8=0\)")
_W8_PRENDIDO = re.compile(r"\[Q4 BORRADOR W8\] dispositivo (\d+): \d+ lineales")


def revisar_sin_borrador_w8_texto(texto: str) -> tuple[bool, str]:
    """Bien si las dos placas dejaron el borrador sin W8 y ninguna lo armo."""
    apagado = sorted({int(d) for d in _W8_APAGADO.findall(texto)})
    prendido = sorted({int(d) for d in _W8_PRENDIDO.findall(texto)})
    ok = apagado == list(range(TP)) and not prendido
    return ok, (f"llave sin borrador w8 {'ok ' if ok else 'MAL'} "
                f"VLLM_Q4_BORRADOR_W8=0: apagado en {apagado or 'ninguno'}, "
                f"armado en {prendido or 'ninguno'}")


_PN172 = re.compile(r"\[PN172\] desalojo por rol (prendido|apagado)")


def revisar_sin_desalojo_sesion_texto(texto: str) -> tuple[bool, str]:
    """Bien si el planificador (uno solo) dijo apagado y nunca prendido."""
    vistos = _PN172.findall(texto)
    ok = "apagado" in vistos and "prendido" not in vistos
    return ok, (f"llave sin desalojo sesion {'ok ' if ok else 'MAL'} "
                f"VLLM_ISV_PN172_DESALOJO_SESION=0: {vistos or 'sin linea'}")


def revisar_sin_borrador_w8(log: pathlib.Path, panel) -> None:
    _revisar(revisar_sin_borrador_w8_texto, log, panel, "VLLM_Q4_BORRADOR_W8")


def revisar_sin_desalojo_sesion(log: pathlib.Path, panel) -> None:
    _revisar(revisar_sin_desalojo_sesion_texto, log, panel,
             "VLLM_ISV_PN172_DESALOJO_SESION")
