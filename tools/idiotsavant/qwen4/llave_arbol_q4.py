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
                    r"pasos con hojas(?:, (\d+) descartadas)?")


def revisar_texto_hojas(texto: str, sin_aceptar: bool = False) -> tuple[bool, str]:
    """Fila ``arbol hojas`` (``--arbol-hojas``): la ultima cuenta de cada rango;
    MAL si un rango no acepto ninguna hoja (el camino de la hoja no se ejercito).
    Con ``sin_aceptar`` (``--arbol-sin-aceptar``): MAL si acepto alguna o si no hubo
    pasos con hojas. Anota tambien las hojas que coincidian y se descartaron por
    cerrar grupo de QSA en su posicion real."""
    ultimas = {int(r): (int(h), int(p), c)
               for r, h, p, c in _HOJAS.findall(texto)}
    ok = (sorted(ultimas) == list(range(TP))
          and all((h == 0 and p > 0) if sin_aceptar else h > 0
                  for h, p, _ in ultimas.values()))
    partes = "; ".join(f"r{r}: {h} hojas en {p} pasos con hojas"
                       + (f", {c} descartadas por cerrar grupo" if c else "")
                       for r, (h, p, c) in sorted(ultimas.items()))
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


_RESIDUO = re.compile(r"Worker_TP(\d+).*?\[Q4 RESIDUO SK-104\] (llamadas .*)$", re.M)


def revisar_texto_hoja_unica(texto: str) -> tuple[bool, str]:
    """Fila ``llave arbol hoja unica`` (``--arbol-hoja-unica``): los dos rangos
    instalaron el arbol con la hoja determinista; anota la ultima linea ``[Q4 RESIDUO
    SK-104]`` de cada rango (hojas deterministas evaluadas y aceptadas)."""
    vistos = {int(r): f.strip() for r, f in _INSTALADO.findall(texto)}
    ok = (sorted(vistos) == list(range(TP)) and all(
        "hoja determinista con un solo candidato" in f for f in vistos.values()))
    res = {int(r): t.strip() for r, t in _RESIDUO.findall(texto)}
    return ok, (f"llave arbol hoja unica {'ok ' if ok else 'MAL'} "
                f"VLLM_Q4_ARBOL_HOJA_UNICA=1: "
                + ("; ".join(f"r{r}: {f}" for r, f in sorted(vistos.items()))
                   or "sin la linea [Q4 ARBOL] instalado")
                + "; residuo: "
                + ("; ".join(f"r{r}: {t}" for r, t in sorted(res.items()))
                   or "sin la linea [Q4 RESIDUO SK-104] todavia"))


def revisar_residuo(log: pathlib.Path, panel) -> None:
    """Fila ``arbol residuo`` (``--arbol-residuo``, despues de la bateria): la ultima
    linea ``[Q4 RESIDUO SK-104]`` de cada rango (cada 256 llamadas; con
    ``--arbol-hoja-unica``, tambien las hojas deterministas). Solo anota."""
    res = {int(r): t.strip() for r, t in _RESIDUO.findall(registro_servidor.leer(log))}
    panel.anotar("arbol residuo " + ("; ".join(f"r{r}: {t}" for r, t in
                                               sorted(res.items()))
                                     or "- (menos de 256 llamadas)"))


def revisar_hoja_unica(log: pathlib.Path, panel) -> None:
    ok, fila = revisar_texto_hoja_unica(registro_servidor.leer(log))
    panel.anotar(fila)
    if not ok:
        raise SystemExit(f"VLLM_Q4_ARBOL_HOJA_UNICA=1 no llego a los dos rangos: ver "
                         f"{log}")


def revisar_presupuesto(log: pathlib.Path, panel) -> None:
    """Fila ``llave arbol presupuesto`` (``--arbol-presupuesto``): los dos rangos
    instalaron el arbol con el presupuesto de pensamiento por camino."""
    _revisar_diag(log, panel, "arbol presupuesto", "VLLM_Q4_ARBOL_PRESUPUESTO",
                  "presupuesto de pensamiento por camino")


def revisar_espejo(log: pathlib.Path, panel) -> None:
    """Fila ``llave arbol espejo`` (``--arbol-espejo``): lo mismo con el espejo."""
    _revisar_diag(log, panel, "arbol espejo", "VLLM_Q4_ARBOL_ESPEJO",
                  "espejo (diagnostico)")


_ESPEJO = re.compile(r"Worker_TP(\d+).*?\[Q4 ARBOL ESPEJO\] pasos (\d+); (.*?); "
                     r"primera: (.*)$", re.M)


def revisar_texto_espejo_dif(texto: str) -> tuple[bool, str]:
    """Fila ``arbol espejo dif`` (``--arbol-espejo``): la ultima linea de cada rango
    con los pasos con hoja espejo que tuvieron diferencias entre la fila hoja y su
    nodo gemelo, por rubro, y la primera diferencia. Bien si hubo pasos y todo en 0."""
    ultimas = {int(r): (int(p), c, pr) for r, p, c, pr in _ESPEJO.findall(texto)}
    ok = sorted(ultimas) == list(range(TP)) and all(
        p > 0 and all(x.endswith("=0") for x in c.split())
        for p, c, _ in ultimas.values())
    partes = "; ".join(f"r{r}: {p} pasos, {c}, primera: {pr.strip()}"
                       for r, (p, c, pr) in sorted(ultimas.items()))
    return ok, (f"arbol espejo dif {'ok ' if ok else 'MAL'} hoja contra su nodo: "
                + (partes or "sin la linea [Q4 ARBOL ESPEJO]"))


def revisar_espejo_dif(log: pathlib.Path, panel) -> None:
    """Solo anota: es diagnostico y la corrida tiene que dejar su fila."""
    panel.anotar(revisar_texto_espejo_dif(registro_servidor.leer(log))[1])


_PARES = re.compile(r"Worker_TP(\d+).*?\[Q4 ARBOL PARES\] pasos (\d+); primera: "
                    r"(.*?); por etapa: (.*)$", re.M)
_ANOT = re.compile(r"Worker_TP(\d+).*?\[Q4 ARBOL PARES\] anotaciones de la capa 0: "
                   r"(.*)$", re.M)


def revisar_texto_pares(texto: str) -> tuple[bool, str]:
    """Fila ``arbol pares`` (``--diag-pares`` con ``--arbol-espejo``): la ultima linea
    de cada rango: el primer punto por capa donde la fila hoja difiere de su nodo
    gemelo y, por etapa, capas con diferencia / capas; y cuantas veces se anoto cada
    punto de la capa 0. Bien si no hay ninguno distinto y en cada rango se anoto la
    salida del GDN de la capa 0 (``gdn_sal``: 0 anotaciones es no medido)."""
    ultimas = {int(r): (int(p), pr.strip(), e.strip())
               for r, p, pr, e in _PARES.findall(texto)}
    anot = {int(r): dict(x.split("=") for x in a.split())
            for r, a in _ANOT.findall(texto)}
    ok = sorted(ultimas) == list(range(TP)) and all(
        p > 0 and pr == "ninguna" for p, pr, _ in ultimas.values()) and all(
        int(anot.get(r, {}).get("gdn_sal", 0)) > 0 for r in range(TP))
    cuentas = {r: " ".join(f"{k}={v}" for k, v in a.items()) for r, a in anot.items()}
    partes = "; ".join(f"r{r}: {p} pasos, primera {pr}, por etapa {e}, anotaciones "
                       f"de la capa 0 {cuentas.get(r) or 'ninguna'}"
                       for r, (p, pr, e) in sorted(ultimas.items()))
    return ok, (f"arbol pares {'ok ' if ok else 'MAL'} hoja contra su nodo por capa: "
                + (partes or "sin la linea [Q4 ARBOL PARES]"))

def revisar_pares(log: pathlib.Path, panel) -> None:
    """Solo anota: es diagnostico y la corrida tiene que dejar su fila."""
    panel.anotar(revisar_texto_pares(registro_servidor.leer(log))[1])


_LEIDO = re.compile(r"Worker_TP(\d+).*?\[Q4 ARBOL LEIDO\] paso (\d+) .*?\| armar padre "
                    r"(\[.*?\]) \| placa padre (\[.*?\]) salto (\[.*?\]) .*?capas GDN con "
                    r"estos buffers: (\d+) de (\d+)", re.M)


def revisar_texto_leido(texto: str) -> tuple[bool, str]:
    """Fila ``arbol leido`` (``--arbol-espejo``): en los primeros pasos con hojas, lo
    que hay en la placa justo antes del forward. Bien si el ``padre`` de la placa es
    el que armo ``armar`` y todas las capas GDN leen los buffers de ``placa``."""
    por = {}
    for r, paso, pa, pp, salto, k, m in _LEIDO.findall(texto):
        por.setdefault(int(r), []).append(
            (int(paso), pa == pp, int(k) == int(m) > 0, salto))
    ok = sorted(por) == list(range(TP)) and all(
        a and b for v in por.values() for _, a, b, _ in v)
    partes = "; ".join(
        f"r{r}: {len(v)} pasos, padre igual {sum(a for _, a, _, _ in v)}, buffers "
        f"GDN iguales {sum(b for _, _, b, _ in v)}, primer salto {v[0][3]}"
        for r, v in sorted(por.items()))
    return ok, (f"arbol leido {'ok ' if ok else 'MAL'} placa antes del forward: "
                + (partes or "sin la linea [Q4 ARBOL LEIDO]"))


def revisar_leido(log: pathlib.Path, panel) -> None:
    """Solo anota: es diagnostico y la corrida tiene que dejar su fila."""
    panel.anotar(revisar_texto_leido(registro_servidor.leer(log))[1])


_TIEMPOS = re.compile(r"Worker_TP(\d+).*?\[Q4 ARBOL TIEMPOS\] (.*)$", re.M)


def revisar_texto_tiempos(texto: str) -> tuple[bool, str]:
    """Fila ``arbol tiempos`` (``--arbol-tiempos``): la ultima linea de cada rango."""
    ultimas = {int(r): t.strip() for r, t in _TIEMPOS.findall(texto)}
    ok = sorted(ultimas) == list(range(TP))
    partes = "; ".join(f"r{r}: {t}" for r, t in sorted(ultimas.items()))
    return ok, (f"arbol tiempos {'ok ' if ok else 'MAL'} "
                + (partes or "sin la linea [Q4 ARBOL TIEMPOS]"))


def revisar_tiempos(log: pathlib.Path, panel) -> None:
    """Solo anota: es diagnostico y la corrida tiene que dejar su fila."""
    panel.anotar(revisar_texto_tiempos(registro_servidor.leer(log))[1])


_FORMA = re.compile(
    r"Worker_TP(\d+).*?\[Q4 ARBOL FORMA\] pasos por forma: (.*?); tok/paso por "
    r"forma: (.*?); tok/paso ([\d.]+) en (\d+) pedidos-paso; hojas propuestas (\d+) "
    r"evaluadas (\d+) aceptadas (\d+); descartadas por cierre (\d+)", re.M)


def revisar_texto_forma(texto: str) -> tuple[bool, str]:
    """Fila ``arbol forma`` (``--arbol-forma``): la ultima linea de cada rango, con los
    pedidos-paso por forma elegida, tok/paso por forma y en total, y las hojas
    propuestas, evaluadas (se llego a su nodo y la cadena fallo ahi) y aceptadas. MAL
    si falta un rango, si no hubo pedidos-paso o si alguna hoja que coincidia se
    descarto por cierre de grupo: SK-101 elige con la base real del paso siguiente y
    ``aceptar`` la vuelve a mirar, asi que las descartadas tienen que ser 0."""
    ultimas = {int(r): m for r, *m in _FORMA.findall(texto)}
    ok = sorted(ultimas) == list(range(TP)) and all(
        int(m[3]) > 0 and int(m[7]) == 0 for m in ultimas.values())
    partes = "; ".join(
        f"r{r}: tok/paso {m[2]} en {m[3]} pedidos-paso; por forma {m[0]}; tok/paso "
        f"por forma {m[1]}; hojas propuestas {m[4]} evaluadas {m[5]} aceptadas {m[6]}; "
        f"descartadas por cierre {m[7]}" for r, m in sorted(ultimas.items()))
    return ok, (f"arbol forma {'ok ' if ok else 'MAL'} "
                + (partes or "sin la linea [Q4 ARBOL FORMA]"))


def revisar_forma(log: pathlib.Path, panel) -> None:
    ok, fila = revisar_texto_forma(registro_servidor.leer(log))
    panel.anotar(fila)
    if not ok:
        raise SystemExit(f"VLLM_Q4_ARBOL_FORMA: fila arbol forma MAL: ver {log}")


_PASOS = re.compile(r"Worker_TP(\d+).*?\[Q4 ARBOL\] (\d+ pasos, .*)$", re.M)


def revisar_pasos(log: pathlib.Path, panel) -> None:
    """Fila ``arbol pasos`` (``--arbol-forma``): la ultima linea ``[Q4 ARBOL] N
    pasos`` de cada rango (cada 2000 pasos): los pasos con hojas y los que fueron
    enteros por la cadena, por motivo (``arbol_runner_q4.motivo_cadena``). Solo
    anota."""
    ultimas = {int(r): t.strip() for r, t in _PASOS.findall(
        registro_servidor.leer(log))}
    panel.anotar("arbol pasos " + ("; ".join(f"r{r}: {t}" for r, t in
                                             sorted(ultimas.items()))
                                   or "- (menos de 2000 pasos)"))


_CALIB = re.compile(r"Worker_TP(\d+).*?\[Q4 ARBOL CALIBRACION\] (tablas .*)$", re.M)
_CALIB_VIG = re.compile(r"Worker_TP(\d+).*?\[Q4 ARBOL CALIBRACION\] (vigentes: .*)$",
                        re.M)


def revisar_calibracion(log: pathlib.Path, panel) -> None:
    """Fila ``arbol calibracion`` (``--arbol-forma``): la ultima linea de cada rango
    (tablas iniciales o recalibradas; f y g por posicion y por tramo, aceptados /
    propuestos) y, con ``--arbol-forma-recalibrar``, la ultima de las tablas
    vigentes y las muestras de la calibracion. Solo anota."""
    texto = registro_servidor.leer(log)
    ultimas = {int(r): t.strip() for r, t in _CALIB.findall(texto)}
    vig = {int(r): t.strip() for r, t in _CALIB_VIG.findall(texto)}
    ok = sorted(ultimas) == list(range(TP))
    panel.anotar(f"arbol calibracion {'ok ' if ok else 'MAL'} "
                 + ("; ".join(f"r{r}: {t}" + (f"; {vig[r]}" if r in vig else "")
                              for r, t in sorted(ultimas.items()))
                    or "sin la linea [Q4 ARBOL CALIBRACION]"))


_TOPK = re.compile(r"Worker_TP(\d+).*?\[Q4 TOPK SK-103\] instalado", re.M)
_TOPK_RUTAS = re.compile(r"Worker_TP(\d+).*?\[Q4 TOPK SK-103\] llamadas (.*)$", re.M)


def revisar_texto_topk(texto: str) -> tuple[bool, str]:
    vistos = sorted({int(r) for r in _TOPK.findall(texto)})
    ok = vistos == list(range(TP))
    return ok, (f"llave topk-sk {'ok ' if ok else 'MAL'} VLLM_Q4_TOPK_SK=1 instalado "
                f"en los rangos {vistos}")


def revisar_topk(log: pathlib.Path, panel) -> None:
    ok, fila = revisar_texto_topk(registro_servidor.leer(log))
    panel.anotar(fila)
    if not ok:
        raise SystemExit(f"VLLM_Q4_TOPK_SK=1 no llego a los dos rangos: ver {log}")


def revisar_texto_topk_rutas(texto: str) -> tuple[bool, str]:
    """Fila ``topk rutas``: la ultima linea de cada rango (llamadas y filas por ruta
    de SK-103)."""
    ultimas = {int(r): t.strip() for r, t in _TOPK_RUTAS.findall(texto)}
    ok = sorted(ultimas) == list(range(TP))
    partes = "; ".join(f"r{r}: llamadas {t}" for r, t in sorted(ultimas.items()))
    return ok, (f"topk rutas {'ok ' if ok else 'MAL'} "
                + (partes or "sin la linea [Q4 TOPK SK-103] llamadas"))


def revisar_topk_rutas(log: pathlib.Path, panel) -> None:
    """Solo anota: la corrida tiene que dejar su fila."""
    panel.anotar(revisar_texto_topk_rutas(registro_servidor.leer(log))[1])


def revisar_tiempos_carga(panel) -> None:
    """Al arrancar: la linea de tiempos sale en los pasos con hojas de la bateria."""
    panel.anotar("arbol tiempos se anota despues de la bateria")
