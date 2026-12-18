"""Diagnostico de la forma del arbol por version de la capa, sobre una captura del
engine con el arbol (DECISIONES 84; CPU, sin placa ni servidor).

Por version servida y tramo (el de la posicion 0 de la fila, como ``[Q4 VIVO
TRAMO]``), sobre todas las filas guardables de la carpeta:

* ``forma``: reparto de la forma elegida por SK-101 (los nodos con hoja: las
  posiciones j con ``hoja_tok`` >= 0; ``c`` = cadena) y cuantas filas tienen hoja en
  cada j.
* ``corte``: la posicion tau donde se corta la cadena (propuestas de la cadena
  aceptadas: ns - 1 - hoja aceptada; tau = nb: todo aceptado).
* ``rescate j``: para j = 0..3, filas con corte en j (tau = j < nb), de esas cuantas
  tenian hoja en j, cuantas la evaluaron (``hoja_eval``) y cuantas se aceptaron.
* ``aceptacion j``: para j = 0..3, de las filas que llegaron a j (tau >= j), la
  cadena aceptada en j (tau > j), la rescatada por la hoja (``origen`` BONO en j) y
  el total; ademas la p1 media del token de la cadena en j con los puntajes que lee
  SK-101 (s + tau * T * g, la g servida recortada al tope) y con los crudos (s), con
  softmax(puntaje / T) (T = 1 si la temperatura es 0), como ``sk101_arbol_forma.cu``
  con las tablas iniciales (f = centro del tramo de p1).
* ``tabla f jN`` / ``tabla g jN``: las tablas medidas, en tramos de 0,1: la cadena
  aceptada en j dado que llego, por tramo de esa p1; la hoja de j aceptada dada
  evaluada, por tramo de q = p(hoja) / (1 - p1) con los mismos puntajes (lo que
  SK-101 con las tablas iniciales toma como el centro del tramo).
* ``control``: la hoja aceptada (``hoja_origen`` BONO en j) esta en tau y
  ``origen`` la marca en tau + 1; y pasos, hojas evaluadas y aceptadas, que se
  comparan con ``[Q4 VIVO TRAMO]``.

Con ``--politicas TRAMO`` (solo ese tramo, filas con temperatura > 0): la cadena
aceptada en j0 y j1 por tramo fino de la p1 que lee SK-101 y de la cruda, la
aceptacion esperada de una hoja sorteada en el corte (regla del residuo con la fila
verificada del Qwen4, colgada o no) y, por version, el valor fuera de linea de
politicas de la forma (la servida, la cadena, la mejor fija y SK-101 con tablas de 20
tramos o finas sobre la senal leida o la cruda, con la regla medible), con tablas
ajustadas en una mitad de los pedidos y evaluadas en la otra; entran todos los pasos
del tramo con borrador, con la cadena servida de min(nb, P - hojas) nodos (la captura
escribe nb = P, el largo del borrador); controles: la esperada de la hoja contra las
aceptadas de las hojas evaluadas de verdad, y el esperado con la forma servida
contra el emitido real (difieren solo en esas hojas). Supuestos: la cadena
se acepta igual con cualquier forma (mismo corte tau mientras quepa); la hoja vale
su esperada en el corte; lo de mas alla de la cadena servida (tau = nb) se imputa
con las tablas finas de la p1 leida en todas las politicas; sin la regla del cierre
de grupo de QSA (la base no esta en la captura).

Uso (por el panel): ``lanzar_q4.py herramienta vivo_arbol_diag --fondo -- DIR
[DIR ...] [--resumen | --politicas respuesta]``.
"""

from __future__ import annotations

import argparse
import collections
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from vivo import corrector_vivo as CV  # noqa: E402

FMT = CV.FMT
P, K = FMT.P, FMT.K
TRAMOS = CV.TRAMOS
JMAX = 4


def _fila(texto: str) -> None:
    print(f"fila arbol_diag {texto}", flush=True)


def _pc(a: float, b: float) -> str:
    return f"{100.0 * a / b:.1f} % ({int(a)} de {int(b)})" if b else "- (0 de 0)"


def con_arbol(fr: dict) -> np.ndarray:
    """[n] bool: el paso fue con el arbol, como lo cuenta el entrenador (``origenes``,
    ``hojas_residuo``) y el engine (``pasos_arbol_t``): alguna hoja verificada
    (``hoja_origen`` no SIN), evaluada (``hoja_eval``) o una posicion de origen BONO.
    ``hoja_idx`` y ``hoja_tok`` quedan escritos tambien en pasos que fueron por la
    cadena: no sirven para decidirlo. Un paso con el arbol que eligio la forma solo
    cadena no tiene hojas y no se distingue de uno sin arbol."""
    n = len(fr["meta"])
    if "hoja_origen" not in fr:
        return np.zeros(n, bool)
    return ((fr["hoja_origen"] != FMT.HOJA_SIN).any(1)
            | (fr["hoja_eval"] != 0).any(1)
            | (fr["origen"] == FMT.ORIGEN_BONO).any(1))


def hojas_servidas(fr: dict) -> np.ndarray:
    """[n, P] bool: hoja servida en el nodo j (``hoja_tok`` >= 0 solo en los pasos
    con el arbol, ``con_arbol``)."""
    if "hoja_tok" not in fr:
        return np.zeros((len(fr["meta"]), P), bool)
    return (fr["hoja_tok"] >= 0) & con_arbol(fr)[:, None]


def p1_cadena(fr: dict, corregido: bool) -> np.ndarray:
    """[n, P] p1 del token de la cadena en cada j con softmax(puntaje / T)."""
    m = fr["meta"]
    temp = m["temp"].astype(np.float64)
    T_ = np.where(temp != 0, temp, 1.0)
    s = fr["s"].astype(np.float64)
    if corregido:
        tope = m["tope"].astype(np.float64)
        G = np.where(np.isfinite(tope) & (tope > 0), tope, np.inf)[:, None, None]
        g = np.clip(fr["g"].astype(np.float64), -G, G)
        s = s + (m["tau"].astype(np.float64) * T_[:, None])[..., None] * g
    x = s / T_[:, None, None]
    x = np.where(np.isfinite(x), x, -np.inf)
    mx = x.max(-1, keepdims=True)
    mx = np.where(np.isfinite(mx), mx, 0.0)
    e = np.exp(x - mx)
    q = e / np.maximum(e.sum(-1, keepdims=True), 1e-300)
    idx = fr["idx"].astype(np.int64)
    if FMT.CAMPO_IDX_CADENA in fr:
        # con la hoja de j aceptada, ``idx[j]`` es el de la hoja y el de la cadena
        # queda en ``idx_cadena[j]``
        bono = fr["hoja_origen"] == FMT.HOJA_BONO
        idx = np.where(bono, fr[FMT.CAMPO_IDX_CADENA].astype(np.int64), idx)
    idx = np.clip(idx, 0, K - 1)
    p1 = np.take_along_axis(q, idx[..., None], -1)[..., 0]
    if not corregido:
        return p1
    # la de la hoja colgada en j dado que la cadena fallo ahi: p(hoja) / (1 - p1)
    hidx = np.clip(fr["hoja_idx"].astype(np.int64), 0, K - 1)
    ph = np.take_along_axis(q, hidx[..., None], -1)[..., 0]
    return p1, np.clip(ph / np.maximum(1.0 - p1, 1e-12), 0.0, 1.0)


NBC = 10  # tramos de la tabla medida (0,1 cada uno; SK-101 usa 20)


def _tramo(x: np.ndarray) -> np.ndarray:
    return np.clip(np.nan_to_num(x * NBC, nan=0.0).astype(np.int64), 0, NBC - 1)


def acumular(fr: dict, acc: dict, solo_arbol: bool = False) -> None:
    """Las cuentas por (version, tramo); las hojas solo de los pasos con el arbol
    (``hojas_servidas``). ``solo_arbol``: solo esos pasos (``--resumen``); los otros
    se cuentan en ``sin_arbol``."""
    m = fr["meta"]
    n = len(m)
    if n == 0 or "hoja_tok" not in fr:
        return
    ns = m["ns"].astype(np.int64)
    nb = np.minimum(m["nb"].astype(np.int64), P)
    # la hoja aceptada: ``hoja_origen[j]`` BONO en su nodo j; ``origen`` marca BONO
    # en j + 1 (la fila siguiente pasa a ser la de la hoja; no existe si j = P - 1)
    horig = fr["hoja_origen"]
    bono = horig == FMT.HOJA_BONO
    hay_bono = bono.any(1)
    pos_o = np.where((fr["origen"] == FMT.ORIGEN_BONO).any(1),
                     (fr["origen"] == FMT.ORIGEN_BONO).argmax(1) - 1, -1)
    tau = np.clip(ns - 1 - hay_bono, 0, None)
    tau = np.minimum(tau, nb)
    arbol = con_arbol(fr)
    htok = np.where(hojas_servidas(fr), fr["hoja_tok"], -1)
    heval = fr["hoja_eval"].astype(bool)
    tramo = np.minimum(m["tramo"][:, 0].astype(np.int64), len(TRAMOS) - 1)
    (p1s, qh), p1c = p1_cadena(fr, True), p1_cadena(fr, False)
    bs, bh = _tramo(p1s), _tramo(qh)
    for v in np.unique(m["version"]):
        for t in np.unique(tramo):
            sel = (m["version"] == v) & (tramo == t)
            if not sel.any():
                continue
            a = acc[(int(v), int(t))]
            if solo_arbol:
                a["sin_arbol"] += int((sel & ~arbol).sum())
                sel = sel & arbol
                if not sel.any():
                    continue
            a["filas"] += int(sel.sum())
            a["nb_corto"] += int((sel & (nb < P)).sum())
            for fila in np.nonzero(sel)[0]:
                forma = tuple(int(j) for j in np.nonzero(htok[fila] >= 0)[0])
                a["forma"][forma] += 1
            for j in range(P):
                a[f"hoja_en_{j}"] += int((sel & (htok[:, j] >= 0)).sum())
            for c in range(P + 1):
                a[f"tau_{c}"] += int((sel & (tau == c)).sum())
            for j in range(JMAX):
                corte = sel & (tau == j) & (j < nb)
                a[f"corte_{j}"] += int(corte.sum())
                a[f"corte_hoja_{j}"] += int((corte & (htok[:, j] >= 0)).sum())
                a[f"corte_eval_{j}"] += int((corte & heval[:, j]).sum())
                a[f"corte_acep_{j}"] += int((corte & (horig[:, j]
                                                      == FMT.HOJA_BONO)).sum())
                llega = sel & (tau >= j) & (j < nb)
                a[f"llega_{j}"] += int(llega.sum())
                a[f"cadena_{j}"] += int((llega & (tau > j)).sum())
                a[f"rescate_{j}"] += int((llega & bono[:, j]).sum())
                ok = llega & np.isfinite(p1s[:, j]) & np.isfinite(p1c[:, j])
                a[f"p1_n_{j}"] += int(ok.sum())
                a[f"p1s_{j}"] += float(p1s[ok, j].sum())
                a[f"p1c_{j}"] += float(p1c[ok, j].sum())
                # tablas medidas: f = cadena aceptada en j dado que llego, por tramo
                # de p1; g = hoja de j aceptada dada evaluada, por tramo de q
                ev = sel & heval[:, j] & (htok[:, j] >= 0)
                for b in range(NBC):
                    mb = ok & (bs[:, j] == b)
                    a[f"fn_{j}_{b}"] += int(mb.sum())
                    a[f"fa_{j}_{b}"] += int((mb & (tau > j)).sum())
                    eb = ev & (bh[:, j] == b)
                    a[f"gn_{j}_{b}"] += int(eb.sum())
                    a[f"ga_{j}_{b}"] += int((eb & bono[:, j]).sum())
            # control
            # la hoja aceptada esta en tau y ``origen`` la marca en tau + 1 (salvo
            # una hoja en P - 1, sin fila siguiente)
            pos_b = np.where(hay_bono, bono.argmax(1), -1)
            a["bono_filas"] += int((sel & hay_bono).sum())
            a["bono_en_tau"] += int((sel & hay_bono & (pos_b == tau)
                                     & ((pos_o == tau) | (tau == P - 1))).sum())
            a["eval"] += int((heval & sel[:, None]).sum())
            a["eval_acep"] += int((heval & sel[:, None]
                                   & (horig == FMT.HOJA_BONO)).sum())
            a["emitidos"] += int(ns[sel].sum())
            # la cola (j >= JMAX) con sorteo: cadena aceptada en j dado que llego,
            # como la cuenta SK-102 para la tasa conjunta de la posicion: solo los
            # nodos que existen en la forma servida (la cadena tiene P - hojas; la
            # captura escribe nb = P)
            sorteo = sel & (m["temp"] > 0)
            nb_forma = np.minimum(nb, P - (htok >= 0).sum(1))
            for j in range(JMAX, P):
                llega = sorteo & (tau >= j) & (j < nb_forma)
                a[f"cola_llega_{j}"] += int(llega.sum())
                a[f"cola_cadena_{j}"] += int((llega & (tau > j)).sum())


def informe_cola(acc: dict, nombre: str) -> None:
    """Por version, todos los tramos juntos y solo filas con T > 0: la cadena
    aceptada en j >= JMAX dado que llego (la tasa conjunta de la posicion que la
    recalibracion pone en la cola de f, DECISIONES 86)."""
    for v in sorted({k[0] for k in acc}):
        partes = []
        for j in range(JMAX, P):
            ll = sum(int(acc[k][f"cola_llega_{j}"]) for k in acc if k[0] == v)
            ca = sum(int(acc[k][f"cola_cadena_{j}"]) for k in acc if k[0] == v)
            partes.append(f"j{j} {ca / ll:.4f} ({ca} de {ll})" if ll
                          else f"j{j} - (0 de 0)")
        _fila(f"{nombre} v{v} cola con sorteo, todos los tramos: cadena aceptada "
              f"dado que llego " + "; ".join(partes))


def informe(acc: dict, nombre: str, resumen: bool = False) -> None:
    if not resumen:
        informe_cola(acc, nombre)
    for (v, t) in sorted(acc):
        a = {k: (x if k == "forma" else int(x) if not k.startswith("p1")
                 else x) for k, x in acc[(v, t)].items()}
        a = collections.defaultdict(int, a)
        n = a["filas"]
        pre = f"{nombre} v{v} {TRAMOS[t]}"
        if resumen:
            ll = a["llega_0"]
            _fila(f"resumen {pre}: solo pasos con el arbol (alguna hoja verificada, "
                  f"evaluada o aceptada; sin arbol, dejados, {a['sin_arbol']}; los de "
                  f"forma solo cadena no se distinguen y quedan afuera): pasos {n}, "
                  f"tok/paso "
                  f"{a['emitidos'] / max(n, 1):.3f}; solo cadena "
                  f"{_pc(a['forma'].get((), 0), n)}; hoja en j0 "
                  f"{_pc(a['hoja_en_0'], n)}; j0 cadena {_pc(a['cadena_0'], ll)}, "
                  f"rescate {_pc(a['rescate_0'], ll)}; p1 j0 que lee SK-101 "
                  f"{a['p1s_0'] / max(a['p1_n_0'], 1):.4f} contra la cadena real "
                  f"{a['cadena_0'] / max(ll, 1):.4f}")
            continue
        formas = sorted(a["forma"].items(), key=lambda x: -x[1])
        _fila(f"{pre} forma: filas {n} (nb < P {a['nb_corto']}), tok/paso "
              f"{a['emitidos'] / max(n, 1):.3f}; "
              + ", ".join(f"{'+'.join(map(str, f)) or 'c'} {_pc(c, n)}"
                          for f, c in formas[:8])
              + "; hoja en j: " + " ".join(
                  f"{j}:{100.0 * a[f'hoja_en_{j}'] / max(n, 1):.1f}%"
                  for j in range(P)))
        _fila(f"{pre} corte tau: " + " ".join(
            f"{c}:{100.0 * a[f'tau_{c}'] / max(n, 1):.1f}%" for c in range(P + 1)))
        for j in range(JMAX):
            c = a[f"corte_{j}"]
            _fila(f"{pre} rescate j{j}: corte en j {_pc(c, n)}; con hoja en j "
                  f"{_pc(a[f'corte_hoja_{j}'], c)}; evaluada "
                  f"{_pc(a[f'corte_eval_{j}'], c)}; aceptada "
                  f"{_pc(a[f'corte_acep_{j}'], a[f'corte_eval_{j}'])} de las "
                  f"evaluadas ({_pc(a[f'corte_acep_{j}'], c)} de los cortes)")
        for j in range(JMAX):
            ll = a[f"llega_{j}"]
            pn = max(a[f"p1_n_{j}"], 1)
            _fila(f"{pre} aceptacion j{j}: llegan {ll}; cadena "
                  f"{_pc(a[f'cadena_{j}'], ll)}; rescate "
                  f"{_pc(a[f'rescate_{j}'], ll)}; total "
                  f"{_pc(a[f'cadena_{j}'] + a[f'rescate_{j}'], ll)}; p1 media que "
                  f"lee SK-101 {a[f'p1s_{j}'] / pn:.4f}, cruda "
                  f"{a[f'p1c_{j}'] / pn:.4f}")
        for tabla, nom, que in (("f", "p1", "cadena aceptada"),
                                ("g", "q de la hoja", "hoja aceptada")):
            for j in range(JMAX):
                partes = []
                for b in range(NBC):
                    nn, aa = a[f"{tabla}n_{j}_{b}"], a[f"{tabla}a_{j}_{b}"]
                    if nn:
                        partes.append(f"{b / NBC:.1f}-{(b + 1) / NBC:.1f} "
                                      f"{aa / nn:.3f} ({nn})")
                _fila(f"{pre} tabla {tabla} j{j}: {que} por tramo de {nom} (la "
                      f"identidad: el centro del tramo): " + (" | ".join(partes)
                                                              or "-"))
        ok = a["bono_en_tau"] == a["bono_filas"]
        _fila(f"{pre} control {'ok ' if ok else 'MAL'} hoja aceptada en tau "
              f"{a['bono_en_tau']} de {a['bono_filas']}; pasos {n}; hojas evaluadas "
              f"{a['eval']} aceptadas {a['eval_acep']}")


# --- --politicas: resolucion de la senal de SK-101 y valor de otras politicas ---------

# tramos finos de p1 (y de m1 en j = 3): los de 0,05 de SK-101 parten 0,95-1,0 en uno
FINOS = np.array([0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.97, 0.99, 0.997, 0.999, 1.0])
NB_SK = 20  # arbol_q4.NB


def _arbol_q4():
    """``vllm/idiotsavant/arbol_q4.py`` cargado por ruta (FORMAS y valor_forma, la
    referencia de SK-101) sin el paquete ``vllm`` entero."""
    import importlib.util
    ruta = CV.RAIZ_REPO / "vllm" / "idiotsavant" / "arbol_q4.py"
    spec = importlib.util.spec_from_file_location("_arbol_q4_diag", ruta)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _logits(fr: dict, corregido: bool) -> np.ndarray:
    """[n, P, K] puntaje / T (los que lee SK-101 o los crudos), -inf los no finitos."""
    m = fr["meta"]
    temp = m["temp"].astype(np.float64)
    T_ = np.where(temp != 0, temp, 1.0)
    s = fr["s"].astype(np.float64)
    if corregido:
        tope = m["tope"].astype(np.float64)
        G = np.where(np.isfinite(tope) & (tope > 0), tope, np.inf)[:, None, None]
        g = np.clip(fr["g"].astype(np.float64), -G, G)
        s = s + (m["tau"].astype(np.float64) * T_[:, None])[..., None] * g
    x = s / T_[:, None, None]
    return np.where(np.isfinite(x), x, -np.inf)


def _senales(fr: dict, corregido: bool) -> tuple[np.ndarray, np.ndarray]:
    """([n, P] la senal de f de SK-101 con la regla medible: p1 de la cadena en j < 3,
    m1 = max de q en j = 3, nada (NaN) en j > 3; [n, P] la de g: m2 / (1 - m1))."""
    x = _logits(fr, corregido)
    xs = -np.sort(-x, axis=-1)
    x1, x2 = xs[..., 0:1], xs[..., 1:2]
    with np.errstate(invalid="ignore", over="ignore"):
        m1 = 1.0 / np.exp(x - np.where(np.isfinite(x1), x1, 0.0)).sum(-1)
        resto = np.exp(xs[..., 1:] - np.where(np.isfinite(x2), x2, 0.0)).sum(-1)
        qm = np.where(np.isfinite(xs[..., 1]), np.minimum(1.0, 1.0 / resto), 0.0)
    p1 = p1_cadena(fr, corregido)
    p1 = p1[0] if corregido else p1
    f = np.full(p1.shape, np.nan)
    f[:, :3] = p1[:, :3]
    f[:, 3] = m1[:, 3]
    return f, qm


def _logits_filtrados(fr: dict) -> np.ndarray:
    """[n, P, K] lo que lee SK-101 en el engine (``_selector_scores`` / T): s + tau T
    g (g recortada al tope), las penalizaciones del recorrido (lo capturado mas lo
    sorteado antes de j en el paso, como ``corrector_vivo.posiciones``), los filtros
    del borrador sobre eso / T (min_p efectivo, top_k, top_p: ``borrador.filtrar``),
    dividido por tau T; -inf lo filtrado. Filas con T = 0: sin filtros."""
    m = fr["meta"]
    n = len(m)
    temp = m["temp"].astype(np.float32)
    T_ = np.where(temp != 0, temp, np.float32(1.0)).astype(np.float32)
    tope = m["tope"].astype(np.float32)
    G = np.where(np.isfinite(tope) & (tope > 0), tope, np.inf)[:, None, None]
    g = np.clip(fr["g"].astype(np.float32), -G, G)
    esc = (m["tau"].astype(np.float32) * T_[:, None]).astype(np.float32)  # [n, P]
    s1 = (fr["s"].astype(np.float32) + esc[..., None] * g).astype(np.float32)
    cand = fr["cand"].astype(np.int64)
    idx = fr["idx"].astype(np.int64)
    elegido = np.where(idx >= 0, np.take_along_axis(
        cand, np.maximum(idx, 0)[..., None], 2)[..., 0], -1)
    cuenta = fr["pen_cuenta"].astype(np.int64).copy()
    for j in range(1, P):
        cuenta[:, j] += (cand[:, j, :, None] == elegido[:, None, :j]).sum(-1)
    flag = (fr["pen_prompt"] != 0) | (cuenta > 0)
    sp = CV.B.penalizar(s1, flag, cuenta, m["rep"], m["frec"], m["pres"])
    mp = CV.B.minp_efectivo(m["min_p"], m["minp_mult"])  # [n, P]
    rep = lambda x: np.repeat(np.asarray(x), P)  # noqa: E731
    sf = CV.B.filtrar(sp.reshape(n * P, -1), rep(temp), rep(m["top_k"]),
                      rep(m["top_p"]), mp.reshape(-1)).reshape(sp.shape)
    with np.errstate(invalid="ignore", divide="ignore"):
        x = sf.astype(np.float64) / esc[..., None].astype(np.float64)
    return np.where(np.isfinite(x), x, -np.inf)


def _senales_filtradas(fr: dict) -> tuple[np.ndarray, np.ndarray]:
    """``_senales`` con lo que lee SK-101 en el engine (``_logits_filtrados``): p1 de
    la cadena en j < 3, m1 en j = 3 y qm = m2 / (1 - m1) de los candidatos vivos
    (con un solo candidato vivo p1 = m1 = 1 y qm = 0: tramo 0 de g), como
    ``sk101_arbol_forma.cu`` con la regla medible."""
    x = _logits_filtrados(fr)
    xs = -np.sort(-x, axis=-1)
    x1, x2 = xs[..., 0:1], xs[..., 1:2]
    with np.errstate(invalid="ignore", over="ignore"):
        e = np.exp(x - np.where(np.isfinite(x1), x1, 0.0))
        m1 = 1.0 / e.sum(-1)
        resto = np.exp(xs[..., 1:] - np.where(np.isfinite(x2), x2, 0.0)).sum(-1)
        qm = np.where(np.isfinite(xs[..., 1]), np.minimum(1.0, 1.0 / resto), 0.0)
        q = e / e.sum(-1, keepdims=True)
    idx = fr["idx"].astype(np.int64)
    if FMT.CAMPO_IDX_CADENA in fr:
        bono = fr["hoja_origen"] == FMT.HOJA_BONO
        idx = np.where(bono, fr[FMT.CAMPO_IDX_CADENA].astype(np.int64), idx)
    p1 = np.take_along_axis(q, np.clip(idx, 0, K - 1)[..., None], -1)[..., 0]
    f = np.full(p1.shape, np.nan)
    f[:, :3] = p1[:, :3]
    f[:, 3] = m1[:, 3]
    return f, qm


# por que una fila con corte tiene o no la esperada de la hoja
MOTIVOS = ("calculada", "sin la fila verificada", "sin el indice de la cadena",
           "Z = 0", "q de la cadena = 1")
SIN_CORTE = -1


def esperada_en_el_corte(fr: dict, tau: np.ndarray, nb: np.ndarray,
                         extra: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """([n] aceptacion esperada de una hoja sorteada en el nodo del corte tau (< nb,
    el largo de la cadena servida), colgada o no: la regla del residuo
    (``corrector_vivo.regla_hoja``) con la p del Qwen4 de la fila verificada del
    corte, la q servida y p_tau = prod min(p/q, 1) de la cadena aceptada antes (como
    ``corrector_vivo.hojas_residuo``); [n] el motivo, indice de ``MOTIVOS`` o
    ``SIN_CORTE``). NaN sin corte o sin la fila; 0 si la regla no evalua (Z = 0, o q
    del token de la cadena = 1: no hay hoja que sortear). ``extra``: {medida: [n]}
    de ``MEDIDAS``, que se llenan en cada corte con la fila (``_medir_corte``)."""
    n = len(fr["meta"])
    out = np.full(n, np.nan)
    mot = np.full(n, SIN_CORTE, np.int64)
    mot[tau < nb] = 1
    pos, _ = CV.posiciones(fr)
    if not len(pos.get("p", ())):
        return out, mot
    mapa = np.full((n, P), -1, np.int64)
    mapa[pos["fila"], pos["j"]] = np.arange(len(pos["p"]))
    q_s = np.exp(CV.log_q(pos, pos["g_serv"].astype(np.float32)))
    q_mas = _q_variantes(pos) if extra is not None else None
    icad = fr.get(FMT.CAMPO_IDX_CADENA)
    for r_ in np.nonzero(tau < nb)[0].tolist():
        j_ = int(tau[r_])
        us = mapa[r_, :j_ + 1]
        if (us < 0).any():
            continue
        acept = int(fr["hoja_origen"][r_, j_]) == FMT.HOJA_BONO
        k1 = int(icad[r_, j_]) if acept and icad is not None else (
            -1 if acept else int(fr["idx"][r_, j_]))
        if k1 < 0:
            mot[r_] = 2
            continue
        log_tau = 0.0
        for i in range(j_):
            u = int(us[i])
            c = pos["cand"][u]
            igual = c == c[int(fr["idx"][r_, i])]
            px, qx = float(pos["p"][u][igual].sum()), float(q_s[u][igual].sum())
            if px <= 0 or qx <= 0:
                log_tau = -np.inf
                break
            log_tau = min(log_tau + np.log(px) - np.log(qx), 0.0)
        u = int(us[j_])
        c = pos["cand"][u]
        prim1 = int(np.argmax(c == c[k1]))
        qs = CV._por_token(c, q_s[u])
        p_u = CV._por_token(c, pos["p"][u])
        p_tau = float(np.exp(log_tau))
        regla = CV.regla_hoja(p_tau, p_u, qs, qs, prim1)
        if regla is None:
            out[r_] = 0.0
            mot[r_] = 4 if qs[prim1] >= 1 else 3
        else:
            out[r_] = regla[0]
            mot[r_] = 0
        if extra is not None:
            _medir_corte(extra, r_, u, c, prim1, p_tau, p_u, qs, pos, q_mas)
    return out, mot


# medidas por corte de ``esperada_en_el_corte(..., extra)`` (NaN sin corte o sin fila)
MEDIDAS = ("e_sin_filtro", "e_determinista", "e_determinista_cruda", "otros_vivos",
           "l1m_filtrada", "l1m_srv", "l1m_cruda", "q1_cruda_filtrada",
           "q1_solo_min_p", "q1_solo_top_k", "q1_solo_top_p", "temp", "min_p",
           "top_k", "tope", "tau_capa", "dg")


def _q_variantes(pos: dict) -> dict:
    """q de las posiciones (exp de ``corrector_vivo.log_q``) sin los filtros (con
    la g servida y con g = 0), con la cruda filtrada y con un solo filtro a la vez
    (g servida)."""
    M = len(pos["s"])
    g_s = pos["g_serv"].astype(np.float32)
    g_0 = np.zeros_like(pos["s"])
    sin = {"min_p": np.zeros(M, np.float32), "top_k": np.full(M, -1, np.int32),
           "top_p": np.ones(M, np.float32)}
    with np.errstate(divide="ignore"):
        return {
            "f_s": CV.log_q(pos, g_s),
            "nf_s": CV.log_q({**pos, **sin}, g_s),
            "nf_0": CV.log_q({**pos, **sin}, g_0),
            "f_0": np.exp(CV.log_q(pos, g_0)),
            "solo_min_p": np.exp(CV.log_q({**pos, "top_k": sin["top_k"],
                                           "top_p": sin["top_p"]}, g_s)),
            "solo_top_k": np.exp(CV.log_q({**pos, "min_p": sin["min_p"],
                                           "top_p": sin["top_p"]}, g_s)),
            "solo_top_p": np.exp(CV.log_q({**pos, "min_p": sin["min_p"],
                                           "top_k": sin["top_k"]}, g_s)),
        }


def _lse(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    if not len(x):
        return -np.inf
    m = x.max()
    return float(m + np.log(np.exp(x - m).sum()))


def _medir_corte(ex: dict, r_: int, u: int, c: np.ndarray, prim1: int, p_tau: float,
                 p_u: np.ndarray, qs: np.ndarray, pos: dict, qm: dict) -> None:
    """Las ``MEDIDAS`` de un corte: la esperada de una hoja sorteada de q sin filtros
    (g servida y penalizaciones; sin el token de la cadena), contra el mismo residuo
    r del bloque (con la q filtrada servida, la del sorteo de la cadena); log(1 - q1)
    sin filtros en logaritmos (servida y cruda); si q1 = 1 con la cruda filtrada y
    con un solo filtro; candidatos fuera de la cadena que el filtro deja y log(1 -
    q1) filtrada; temperatura, min_p efectivo, top_k, tope, tau de la capa y g del
    primero menos g del segundo por el puntaje crudo."""
    otros = c != c[prim1]
    # candidatos fuera de la cadena que el filtro deja (log q finito): con alguno y
    # q1 = 1 en float32, el 1 es redondeo
    ex["otros_vivos"][r_] = float(np.isfinite(qm["f_s"][u][otros]).sum())
    ex["l1m_filtrada"][r_] = _lse(qm["f_s"][u][otros]) - _lse(qm["f_s"][u])
    ex["l1m_srv"][r_] = _lse(qm["nf_s"][u][otros]) - _lse(qm["nf_s"][u])
    ex["l1m_cruda"][r_] = _lse(qm["nf_0"][u][otros]) - _lse(qm["nf_0"][u])
    for k, q in (("q1_cruda_filtrada", qm["f_0"]), ("q1_solo_min_p", qm["solo_min_p"]),
                 ("q1_solo_top_k", qm["solo_top_k"]),
                 ("q1_solo_top_p", qm["solo_top_p"])):
        ex[k][r_] = float(CV._por_token(c, q[u])[prim1] >= 1)
    # la hoja de q sin filtros (cualquier propuesta para el segundo candidato deja
    # la ley r); r con la q filtrada servida
    res = np.maximum(p_tau * p_u - qs, 0.0)
    Z = res.sum() + p_tau * max(1.0 - float(p_u.sum()), 0.0)
    q2 = CV._por_token(c, np.exp(qm["nf_s"][u]))
    q2[prim1] = 0.0
    if Z > 0 and q2.sum() > 0:
        ex["e_sin_filtro"][r_] = float(np.minimum(q2 / q2.sum(), res / Z).sum())
    else:
        ex["e_sin_filtro"][r_] = 0.0
    # la hoja determinista (propuesta delta(x2): se acepta con r(x2)): x2 = el
    # segundo token por puntaje sin filtros, con penalizaciones y la g servida, o por
    # el puntaje crudo s
    for k, x in (("e_determinista", q2),
                 ("e_determinista_cruda",
                  CV._por_token(c, np.exp(pos["s"][u] - pos["s"][u].max())))):
        x = x.copy()
        x[prim1] = 0.0
        ex[k][r_] = float(res[int(np.argmax(x))] / Z) if Z > 0 and x.max() > 0 \
            else 0.0
    ex["temp"][r_] = pos["temp"][u]
    ex["min_p"][r_] = pos["min_p"][u]
    ex["top_k"][r_] = pos["top_k"][u]
    ex["tope"][r_] = pos["G"][u]
    ex["tau_capa"][r_] = pos["tau"][u]
    # q = softmax(s / (tau T) + g) (``corrector_vivo.log_q``): g ya esta en nats
    orden = np.argsort(-pos["s"][u], kind="stable")
    g = pos["g_serv"][u].astype(np.float64)
    ex["dg"][r_] = g[orden[0]] - g[orden[1]]


CUENTAS = ("descartadas", "tramo", "nb_P", "nb_cadena", "nb_otro")
# (c'): SK-101 de 20 tramos con la p1 y la q' de los puntajes filtrados (lo que lee
# el kernel en el engine, ``_senales_filtradas``)
FILTRADA = "(c') 20 tramos filtrada"


def filas_politicas(fr: dict, tramo_sel: int) -> dict | None:
    """Por fila del tramo (posicion 0) con temperatura > 0 y borrador (nb > 0):
    version, pedido, nb (el largo de la cadena servida: min(nb, P - hojas
    servidas)), tau, hojas servidas, emitidos, la hoja evaluada y aceptada en tau,
    senales leidas y crudas y la esperada de la hoja en el corte con su motivo. Y las
    cuentas: filas del tramo, descartadas y como viene ``nb`` en la captura (P, el
    largo de la cadena u otro)."""
    m = fr["meta"]
    if not len(m) or "hoja_tok" not in fr:
        return None
    ns = m["ns"].astype(np.int64)
    hojas = hojas_servidas(fr)
    nb_cap = np.minimum(m["nb"].astype(np.int64), P)
    nb = np.minimum(nb_cap, P - hojas.sum(1))
    bono = fr["hoja_origen"] == FMT.HOJA_BONO
    tau = np.minimum(np.clip(ns - 1 - bono.any(1), 0, None), nb)
    tramo = np.minimum(m["tramo"][:, 0].astype(np.int64), len(TRAMOS) - 1)
    en_tramo = tramo == tramo_sel
    sel = en_tramo & (m["temp"] > 0) & (nb > 0)
    if not sel.any():
        return None
    fl, gl = _senales(fr, True)
    fc, gc = _senales(fr, False)
    fF, gF = _senales_filtradas(fr)
    ex = {k: np.full(len(m), np.nan) for k in MEDIDAS}
    e, mot = esperada_en_el_corte(fr, tau, nb, ex)
    filas = np.arange(len(m))
    tt = np.minimum(tau, P - 1)
    ev = (fr["hoja_eval"][filas, tt] != 0) & (tau < nb)
    # 2: la hoja determinista con un solo candidato (VLLM_Q4_ARBOL_HOJA_UNICA)
    ev_unica = (fr["hoja_eval"][filas, tt] == 2) & (tau < nb)
    ac = ev & bono[filas, tt]
    return {"version": m["version"][sel].astype(np.int64),
            "pedido": m["pedido"][sel].astype(np.int64), "nb": nb[sel],
            "tau": tau[sel], "hojas": hojas[sel], "ns": ns[sel],
            "fl": fl[sel], "gl": gl[sel], "fc": fc[sel], "gc": gc[sel],
            "fF": fF[sel], "gF": gF[sel], "e": e[sel],
            "mot": mot[sel], "ev": ev[sel], "ev_unica": ev_unica[sel], "ac": ac[sel],
            **{k: x[sel] for k, x in ex.items()},
            "tramo": int(en_tramo.sum()), "descartadas": int((en_tramo & ~sel).sum()),
            "nb_P": int((sel & (nb_cap == P)).sum()),
            "nb_cadena": int((sel & (nb_cap == nb) & (nb_cap < P)).sum()),
            "nb_otro": int((sel & (nb_cap != nb) & (nb_cap < P)).sum())}


def _bins(x: np.ndarray, fino: bool) -> np.ndarray:
    if fino:
        return np.clip(np.searchsorted(FINOS, np.nan_to_num(x), side="right") - 1,
                       0, len(FINOS) - 2)
    return np.clip(np.nan_to_num(x * NB_SK).astype(np.int64), 0, NB_SK - 1)


def ajustar(d: dict, sel: np.ndarray, senal: str, fino: bool) -> dict:
    """Tablas f [P][tramo] (cadena aceptada en j dado que llego, j < nb, por tramo de
    la senal de j; j > 3: la media de la posicion) y g [P][tramo de q] (la esperada
    de la hoja en el corte j); los tramos vacios toman la media de la posicion."""
    nbf = len(FINOS) - 1 if fino else NB_SK
    fs, gs = d["f" + senal], d["g" + senal]
    F = np.zeros((P, nbf))
    G = np.zeros((P, NB_SK))
    for j in range(P):
        ll = sel & (d["tau"] >= j) & (j < d["nb"])
        ac = ll & (d["tau"] > j)
        fm = ac.sum() / max(ll.sum(), 1)
        F[j] = fm
        if j <= 3:
            b = _bins(fs[:, j], fino)
            nn = np.bincount(b[ll], minlength=nbf)
            aa = np.bincount(b[ac], minlength=nbf)
            F[j] = np.where(nn > 0, aa / np.maximum(nn, 1), fm)
        cut = sel & (d["tau"] == j) & (j < d["nb"]) & np.isfinite(d["e"])
        gm = d["e"][cut].mean() if cut.any() else 0.0
        b = _bins(gs[:, j], False)
        nn = np.bincount(b[cut], minlength=NB_SK)
        ss = np.bincount(b[cut], weights=d["e"][cut], minlength=NB_SK)
        G[j] = np.where(nn > 0, ss / np.maximum(nn, 1), gm)
    return {"F": F, "G": G, "senal": senal, "fino": fino}


def fg_de(d: dict, t: dict) -> tuple[np.ndarray, np.ndarray]:
    """[n, P] f y g de cada fila con las tablas ``t``."""
    fs, gs = d["f" + t["senal"]], d["g" + t["senal"]]
    n = len(d["tau"])
    f = np.empty((n, P))
    g = np.empty((n, P))
    for j in range(P):
        f[:, j] = (t["F"][j][_bins(fs[:, j], t["fino"])] if j <= 3
                   else t["F"][j][0])
        g[:, j] = t["G"][j][_bins(gs[:, j], False)]
    return f, g


def valores_formas(AQ, f: np.ndarray, g: np.ndarray) -> np.ndarray:
    """[n, S] aceptados esperados de cada forma (``arbol_q4.valor_forma``)."""
    n = len(f)
    llegar = np.ones((n, P + 1))
    for s in range(P):
        llegar[:, s + 1] = llegar[:, s] * f[:, s]
    out = np.zeros((n, len(AQ.FORMAS)))
    for k, h in enumerate(AQ.FORMAS):
        c = AQ.T - len(h)
        v = llegar[:, 1:c].sum(1)
        for j in h:
            v = v + llegar[:, j] * (1.0 - f[:, j]) * g[:, j]
        out[:, k] = v
    return out


def valor_politica(AQ, d: dict, forma: np.ndarray, f_imp: np.ndarray,
                   g_imp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """([n] tokens esperados por paso con la forma ``forma`` [n] (indice de FORMAS),
    [n] la parte imputada). Con el corte visto (tau < nb servido) y la cadena de la
    forma mas larga que tau: tau + la esperada de la hoja si la forma cuelga una en
    tau; con la cadena de la forma mas corta: toda su cadena. Con la cadena servida
    aceptada entera (tau = nb) y la de la forma mas larga: lo de mas con ``f_imp`` y
    ``g_imp`` de la fila. Mas el token del Qwen4."""
    n = len(forma)
    v = np.zeros(n)
    imp = np.zeros(n)
    tau, nb, e = d["tau"], d["nb"], d["e"]
    for k, h in enumerate(AQ.FORMAS):
        m = forma == k
        if not m.any():
            continue
        nbp = P - len(h)
        visto = m & (tau < nb)
        corto = visto & (tau >= nbp)
        v[corto] = nbp
        dentro = visto & (tau < nbp)
        hoja = np.zeros(n, bool)
        for j in h:
            hoja |= tau == j
        ee = np.where(np.isfinite(e), e, g_imp[np.arange(n), np.minimum(tau, P - 1)])
        v[dentro] = tau[dentro] + np.where(hoja, ee, 0.0)[dentro]
        todo = m & (tau >= nb)
        v[todo & (nbp <= nb)] = nbp
        for r_ in np.nonzero(todo & (nbp > nb))[0].tolist():
            L, x = 1.0, 0.0
            for i in range(int(nb[r_]), nbp):
                if i in h:
                    x += L * (1.0 - f_imp[r_, i]) * g_imp[r_, i]
                L *= f_imp[r_, i]
                x += L
            v[r_] = nb[r_] + x
            imp[r_] = x
    return v + 1.0, imp


def _media_ic(x: np.ndarray, ped: np.ndarray) -> str:
    """Media y error estandar por pedido (sumas por pedido)."""
    if not len(x):
        return "-"
    u, inv = np.unique(ped, return_inverse=True)
    sx = np.bincount(inv, weights=x)
    sn = np.bincount(inv).astype(np.float64)
    mu = sx.sum() / sn.sum()
    if len(u) < 2:
        return f"{mu:+.4f}"
    se = np.sqrt(len(u) / (len(u) - 1) * ((sx - mu * sn) ** 2).sum()) / sn.sum()
    return f"{mu:+.4f} (+- {1.96 * se:.4f}, {len(u)} pedidos)"


def politicas(raiz: pathlib.Path, tramo_nom: str) -> int:
    AQ = _arbol_q4()
    t_sel = TRAMOS.index(tramo_nom)
    partes = []
    for dd in FMT.fragmentos(raiz):
        fr = FMT.leer_fragmento(dd, x_otra_version=True)
        fr["_numero"] = int(dd.name)
        # como lo arma el entrenador (``orden`` de cada fila para ``posiciones``)
        x = filas_politicas(CV.juntar([fr]), t_sel)
        if x is not None:
            partes.append(x)
    if not partes:
        _fila(f"{raiz.name} MAL sin filas del arbol en {tramo_nom}")
        return 1
    d = {k: (sum(p[k] for p in partes) if k in CUENTAS
             else np.concatenate([p[k] for p in partes])) for k in partes[0]}
    # la forma servida (indice de FORMAS); una que no esta en FORMAS no entra
    indice = {h: k for k, h in enumerate(AQ.FORMAS)}
    d["serv"] = np.array([indice.get(tuple(np.nonzero(h)[0].tolist()), -1)
                          for h in d["hojas"]], np.int64)
    fuera = int((d["serv"] < 0).sum())
    d = {k: (x[d["serv"] >= 0] if isinstance(x, np.ndarray) else x)
         for k, x in d.items()}
    _fila(f"{raiz.name} politicas {tramo_nom}: entran {len(d['tau'])} de "
          f"{d['tramo']} pasos del tramo (fuera {d['descartadas']} con T = 0 o sin "
          f"borrador y {fuera} con una forma que no esta en FORMAS); nb de la "
          f"captura: P en {d['nb_P']}, el largo de la cadena servida en "
          f"{d['nb_cadena']}, otro en {d['nb_otro']} (la cadena servida se toma como "
          f"min(nb, P - hojas)); con hojas servidas {int(d['hojas'].any(1).sum())}")
    cortes = d["tau"] < d["nb"]
    for v in np.unique(d["version"]):
        sv = d["version"] == v
        pre = f"{raiz.name} v{v} {tramo_nom}"
        mot = collections.Counter(d["mot"][sv & cortes].tolist())
        _fila(f"{pre} esperada de la hoja en el corte: cortes "
              f"{int((sv & cortes).sum())}; "
              + ", ".join(f"{MOTIVOS[k]} {mot.get(k, 0)}" for k in range(len(MOTIVOS))))
        # control de la esperada: sobre las hojas evaluadas de verdad en el corte,
        # la media de la esperada contra la parte aceptada
        for nom, mj in (("j0", d["tau"] == 0), ("todas", np.ones_like(sv))):
            ev = sv & d["ev"] & mj & np.isfinite(d["e"])
            ac = int((ev & d["ac"]).sum())
            _fila(f"{pre} control de la esperada {nom}: hojas evaluadas {int(ev.sum())}"
                  f", aceptadas {ac} ({ac / max(int(ev.sum()), 1):.4f}), esperada "
                  f"{d['e'][ev].sum():.1f} ({d['e'][ev].mean() if ev.any() else 0:.4f})"
                  f"; sin la esperada {int((sv & d['ev'] & mj).sum() - ev.sum())}")
        # con la hoja determinista (VLLM_Q4_ARBOL_HOJA_UNICA): las evaluadas con un
        # solo candidato vivo (q de la cadena = 1) contra su esperada r(x2), y las
        # demas contra la de la hoja sorteada
        if d["ev_unica"][sv].any():
            for nom, mk, e_ in (
                    ("un solo candidato", d["ev_unica"], d["e_determinista"]),
                    ("con otros candidatos", d["ev"] & ~d["ev_unica"], d["e"])):
                ev = sv & mk & np.isfinite(e_)
                ac = int((ev & d["ac"]).sum())
                _fila(f"{pre} control de la esperada {nom}: hojas evaluadas "
                      f"{int(ev.sum())}, aceptadas {ac} "
                      f"({ac / max(int(ev.sum()), 1):.4f}), esperada "
                      f"{e_[ev].sum():.1f} ({e_[ev].mean() if ev.any() else 0:.4f})"
                      f"; sin la esperada {int((sv & mk).sum() - ev.sum())}")
    # (a) y (b): f de j0 por tramo fino de la p1 leida y de la cruda
    for v in np.unique(d["version"]):
        sv = d["version"] == v
        pre = f"{raiz.name} v{v} {tramo_nom}"
        for j in range(2):
            for senal, nom in (("l", "leida por SK-101"), ("c", "cruda")):
                ll = sv & (d["tau"] >= j) & (j < d["nb"])
                b = _bins(d["f" + senal][:, j], True)
                txt = []
                for k in range(len(FINOS) - 1):
                    mb = ll & (b == k)
                    if mb.any():
                        txt.append(f"{FINOS[k]:g}-{FINOS[k + 1]:g} "
                                   f"{(mb & (d['tau'] > j)).sum() / mb.sum():.3f} "
                                   f"({100.0 * mb.sum() / max(ll.sum(), 1):.1f} %)")
                _fila(f"{pre} fino j{j} p1 {nom}: cadena aceptada por tramo (parte de "
                      f"los que llegan, {int(ll.sum())}): " + " | ".join(txt))
        cut = sv & (d["tau"] < d["nb"]) & np.isfinite(d["e"])
        _fila(f"{pre} hoja en el corte: esperada media {d['e'][cut].mean():.4f} en "
              f"{int(cut.sum())} cortes; en j0 "
              f"{d['e'][cut & (d['tau'] == 0)].mean():.4f} "
              f"({int((cut & (d['tau'] == 0)).sum())})")
    corte_q1(d, raiz.name, tramo_nom)
    valor_politicas(AQ, d, f"{raiz.name}", tramo_nom, "")
    # el techo: con la hoja sorteada de q sin filtros donde la q filtrada de la
    # cadena es 1 (hoy no se evalua ahi)
    techo = dict(d, e=np.where(d["mot"] == 4, d["e_sin_filtro"], d["e"]))
    valor_politicas(AQ, techo, f"{raiz.name}", tramo_nom,
                    " techo con la hoja sin filtro donde q1 = 1")
    det = dict(d, e=np.where(d["mot"] == 4, d["e_determinista"], d["e"]))
    valor_politicas(AQ, det, f"{raiz.name}", tramo_nom,
                    " con la hoja determinista donde q1 = 1")
    return 0


def _cuantiles(x: np.ndarray) -> str:
    x = x[np.isfinite(x)]
    if not len(x):
        return "-"
    p10, p50, p90 = np.percentile(x, [10, 50, 90])
    return f"mediana {p50:.4g} (p10 {p10:.4g}, p90 {p90:.4g}; {len(x)})"


def corte_q1(d: dict, nombre: str, tramo_nom: str) -> None:
    """Filas de los cortes con q (filtrada) del token de la cadena = 1 contra los
    demas: que filtro lo deja en 1, si la cruda filtrada tambien, log10(1 - q1) sin
    filtros, temperatura, min_p, top_k, tope, tau de la capa y la diferencia de g
    entre los dos primeros por puntaje crudo; y la esperada de la hoja sin filtro."""
    cortes = (d["tau"] < d["nb"]) & np.isfinite(d["l1m_srv"])
    q1 = d["mot"] == 4
    for v in np.unique(d["version"]):
        pre = f"{nombre} v{v} {tramo_nom}"
        sv = (d["version"] == v) & cortes
        for nom, m in (("q1 = 1", sv & q1), ("q1 < 1", sv & ~q1)):
            n = int(m.sum())
            if not n:
                continue
            filtros = ", ".join(
                f"{k[3:]} {int(np.nansum(d[k][m]))}" for k in
                ("q1_solo_min_p", "q1_solo_top_k", "q1_solo_top_p"))
            topk = collections.Counter(d["top_k"][m].astype(np.int64).tolist())
            _fila(f"{pre} corte {nom}: {n} cortes ({100.0 * n / max(sv.sum(), 1):.1f} "
                  f"%); en 1 con un solo filtro: {filtros}; en 1 con la cruda "
                  f"filtrada {int(np.nansum(d['q1_cruda_filtrada'][m]))}; con otros "
                  f"candidatos que el filtro deja (q1 = 1 por redondeo) "
                  f"{int((d['otros_vivos'][m] > 0).sum())}, log10(1 - q1) filtrada "
                  f"{_cuantiles(d['l1m_filtrada'][m] / np.log(10))}; "
                  f"log10(1 - q1) sin filtros, servida "
                  f"{_cuantiles(d['l1m_srv'][m] / np.log(10))}, cruda "
                  f"{_cuantiles(d['l1m_cruda'][m] / np.log(10))}")
            _fila(f"{pre} corte {nom} parametros: T {_cuantiles(d['temp'][m])}; min_p "
                  f"efectivo {_cuantiles(d['min_p'][m])}; top_k "
                  + ", ".join(f"{k} {c}" for k, c in topk.most_common(4))
                  + f"; tope {_cuantiles(d['tope'][m])}; tau de la capa "
                  f"{_cuantiles(d['tau_capa'][m])}; g del primero menos g del "
                  f"segundo (nats) {_cuantiles(d['dg'][m])}")
            m0 = m & (d["tau"] == 0)
            _fila(f"{pre} corte {nom} hoja sin filtro: esperada "
                  f"{np.nanmean(d['e_sin_filtro'][m]):.4f}, con la regla de hoy "
                  f"{np.nanmean(d['e'][m]):.4f}; en j0 "
                  f"{np.nanmean(d['e_sin_filtro'][m0]):.4f} ({int(m0.sum())})")
            _fila(f"{pre} corte {nom} hoja determinista (segundo por puntaje sin "
                  f"filtros, aceptada con r(x2)): esperada "
                  f"{np.nanmean(d['e_determinista'][m]):.4f} (en j0 "
                  f"{np.nanmean(d['e_determinista'][m0]):.4f}); con el segundo por "
                  f"el puntaje crudo {np.nanmean(d['e_determinista_cruda'][m]):.4f} "
                  f"(en j0 {np.nanmean(d['e_determinista_cruda'][m0]):.4f})")


def valor_politicas(AQ, d: dict, nombre: str, tramo_nom: str, etiqueta: str) -> None:
    """(4): valor de cada politica, dos mitades por pedido (ajusta en una, evalua en
    la otra); la parte de mas alla de la cadena servida se imputa igual en todas con
    las tablas finas de la p1 leida."""
    for v in np.unique(d["version"]):
        sv = d["version"] == v
        pre = f"{nombre} v{v} {tramo_nom}{etiqueta}"
        nom_pol = ["servida", "cadena", "mejor fija", "SK-101 20 tramos leida",
                   "(i) fina leida", "(ii) fina cruda", "(iii) 20 tramos cruda",
                   FILTRADA]
        vals = {k: np.zeros(int(sv.sum())) for k in nom_pol}
        # la forma elegida por cada politica en cada paso (para la coincidencia)
        elec = {k: np.zeros(int(sv.sum()), np.int64) for k in nom_pol}
        imps = {k: np.zeros(int(sv.sum())) for k in nom_pol}
        reparto = {k: collections.Counter() for k in nom_pol}
        idx_v = np.nonzero(sv)[0]
        ped = d["pedido"][idx_v]
        serv = d["serv"][idx_v]
        for mitad in (0, 1):
            ev = (ped % 2) == mitad
            aj = np.zeros(len(d["tau"]), bool)
            aj[idx_v[~ev]] = True
            de = {k: x[idx_v[ev]] for k, x in d.items() if isinstance(x, np.ndarray)}
            t_imp = ajustar(d, aj, "l", True)
            f_imp, g_imp = fg_de(de, t_imp)
            tablas = {"SK-101 20 tramos leida": ajustar(d, aj, "l", False),
                      "(i) fina leida": t_imp,
                      "(ii) fina cruda": ajustar(d, aj, "c", True),
                      "(iii) 20 tramos cruda": ajustar(d, aj, "c", False),
                      FILTRADA: ajustar(d, aj, "F", False)}
            ne = int(ev.sum())
            elegidas = {"servida": serv[ev], "cadena": np.zeros(ne, np.int64)}
            # la mejor forma fija, elegida en la mitad de ajuste
            de_aj = {k: x[idx_v[~ev]] for k, x in d.items()
                     if isinstance(x, np.ndarray)}
            fa, ga = fg_de(de_aj, t_imp)
            mf = [valor_politica(AQ, de_aj, np.full(len(de_aj["tau"]), k), fa, ga)[0]
                  .mean() for k in range(len(AQ.FORMAS))]
            elegidas["mejor fija"] = np.full(ne, int(np.argmax(mf)))
            for nom, t in tablas.items():
                f, g = fg_de(de, t)
                elegidas[nom] = valores_formas(AQ, f, g).argmax(1)
            for nom, fo in elegidas.items():
                val, im = valor_politica(AQ, de, fo, f_imp, g_imp)
                vals[nom][ev] = val
                imps[nom][ev] = im
                elec[nom][ev] = fo
                reparto[nom].update(fo.tolist())
        real = d["ns"][idx_v].mean()
        base = vals["SK-101 20 tramos leida"]
        for nom in nom_pol:
            rep = ", ".join(f"{'+'.join(map(str, AQ.FORMAS[k])) or 'c'} "
                            f"{100.0 * c / len(idx_v):.1f}%"
                            for k, c in reparto[nom].most_common(4))
            _fila(f"{pre} politica {nom}: tok/paso esperado {vals[nom].mean():.4f} "
                  f"(imputado {imps[nom].mean():.4f}); contra SK-101 20 tramos leida "
                  f"{_media_ic(vals[nom] - base, ped)}; formas {rep}")
        # paso por paso: la forma servida contra la que eligen (c) y (c') con las tablas
        # ajustadas en la otra mitad
        nombre_f = ["+".join(map(str, h)) or "c" for h in AQ.FORMAS]
        for nom in ("SK-101 20 tramos leida", FILTRADA) if not etiqueta else ():
            igual = elec[nom] == serv
            cruz = collections.Counter(zip(serv.tolist(), elec[nom].tolist()))
            tabla = ", ".join(f"{nombre_f[a]}->{nombre_f[b]} "
                              f"{100.0 * c / len(serv):.1f}%"
                              for (a, b), c in cruz.most_common(8))
            _fila(f"{pre} coincidencia servida con {nom}: "
                  f"{_pc(igual.sum(), len(serv))}; servida->elegida mas frecuentes: "
                  f"{tabla}")
        # el esperado de la servida difiere del real solo en las hojas evaluadas en el
        # corte (esperada en lugar de la aceptacion sorteada)
        hc = d["ev"][idx_v]
        dif = (np.where(hc, np.nan_to_num(d["e"][idx_v]), 0.0)
               - d["ac"][idx_v]).mean()
        _fila(f"{pre} control: tok/paso emitido real {real:.4f}, esperado con la "
              f"servida {vals['servida'].mean():.4f}; esperada menos aceptada de las "
              f"hojas en el corte {dif:+.4f} por paso")


TAUS = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1)


def posiciones_cadena(fr: dict, G: float = CV.G_DEFECTO) -> dict | None:
    """Las posiciones verificadas del grupo vivo con T > 0 (``CV.posiciones``) de
    la cadena: fuera las de origen BONO (la fila de la hoja aceptada) y los nodos que
    no existen en la forma servida (la cadena tiene P - hojas servidas, solo en los
    pasos con el arbol; la captura escribe nb = P). ``{"pos", "real", "arbol",
    "sin_pedido"}``: ``real`` 1.0 si la propuesta de la cadena en j se acepto (j <
    ns - 1 - hoja aceptada: el rescate por la hoja no es de la cadena), ``arbol`` el
    paso fue con el arbol (``con_arbol``). None sin posiciones."""
    d = CV.juntar([fr])
    pos, sin_pedido = CV.posiciones(d, G)
    if not len(pos.get("p", ())):
        return None
    m = d["meta"]
    bono = (d["hoja_origen"] == FMT.HOJA_BONO).any(1) if "hoja_origen" in d \
        else np.zeros(len(m), bool)
    tau_fila = m["ns"].astype(np.int64) - 1 - bono
    nh = hojas_servidas(d).sum(1)
    cad = (pos["origen"] != FMT.ORIGEN_BONO) & (pos["j"] < P - nh[pos["fila"]])
    pos = {k: v[cad] for k, v in pos.items()}
    if not len(pos["p"]):
        return None
    return {"pos": pos,
            "real": (pos["j"] < tau_fila[pos["fila"]]).astype(np.float64),
            "arbol": con_arbol(d)[pos["fila"]], "sin_pedido": sin_pedido}


def _posiciones_tau(fr: dict, taus) -> dict | None:
    """Por posicion verificada del grupo vivo con T > 0 (``CV.posiciones``) de la
    cadena (fuera las filas de la hoja aceptada): version, tramo, j, pedido, la
    aceptacion esperada sum min(p, q_tau) con cada tau (``CV.aceptacion``: la q del
    engine, g servida escalada por tau T, penalizaciones y filtros sobre s / T y la
    division por tau T despues) y si la cadena se acepto en j (j < ns - 1 - hoja
    aceptada); solo los nodos que existen en la forma servida (la cadena tiene P -
    hojas; la captura escribe nb = P). Para ``--techo``: sum p del Qwen4 en los 16
    (por token), la p del primero del borrador (el de mayor q servida), la
    aceptacion servida (tau registrada) y el puesto en el orden del borrador del
    argmax de p entre los 16 (0 si no es seguro que sea el del vocabulario: max p
    de los 16 < 1 - sum p). ``arbol``: la posicion es de un paso con el arbol
    (``con_arbol``)."""
    x = posiciones_cadena(fr)
    if x is None:
        return None
    pos = x["pos"]
    g = pos["g_serv"].astype(np.float32)
    acc = np.stack([CV.aceptacion({**pos, "tau": np.full(len(pos["tau"]), t,
                                                          np.float32)}, g)
                    for t in taus], 1)
    # techo: p por token (la de la primera aparicion), orden del borrador por q
    p = pos["p"].astype(np.float64)
    c = pos["cand"]
    p_tok = ((c[:, :, None] == c[:, None, :]) * p[:, None, :]).sum(-1)
    lq = CV.log_q(pos, g)
    orden = np.argsort(-np.where(np.isfinite(lq), lq, -np.inf), axis=1,
                       kind="stable")
    p_orden = np.take_along_axis(p_tok, orden, 1)
    suma = p.sum(-1)
    k_max = p_orden.argmax(1)
    seguro = p_orden.max(1) > 1.0 - suma
    return {"version": pos["version"].astype(np.int64),
            "tramo": pos["tramo"].astype(np.int64),
            "j": pos["j"].astype(np.int64), "pedido": pos["pedido"],
            "acc": acc, "real": x["real"], "arbol": x["arbol"],
            "tau_reg": pos["tau"].astype(np.float64),
            "suma_p": suma, "p_primero": p_orden[:, 0],
            "servida": CV.aceptacion(pos, g),
            "puesto": np.where(seguro, k_max + 1, 0).astype(np.int64)}


PUESTOS = (("1", 1, 1), ("2", 2, 2), ("3-4", 3, 4), ("5-16", 5, K))


def techo(raiz: pathlib.Path) -> int:
    """``--techo``: por version, tramo y j, en las posiciones de ``--tau``: sum p del
    Qwen4 en los 16 (el maximo de sum min(p, q) con q libre sobre ellos), la p del
    primero del borrador (q = delta en el primero), la aceptacion servida y donde
    cae el argmax de p en el orden del borrador."""
    partes = []
    for dd in FMT.fragmentos(raiz):
        fr = FMT.leer_fragmento(dd, x_otra_version=True)
        fr["_numero"] = int(dd.name)
        x = _posiciones_tau(fr, (1.0,))
        if x is not None:
            partes.append(x)
    if not partes:
        _fila(f"{raiz.name} techo MAL sin posiciones verificadas con T > 0")
        return 1
    d = {k: np.concatenate([p[k] for p in partes]) for k in partes[0]}
    sin_arbol = int((~d["arbol"]).sum())
    d = {k: v[d["arbol"]] for k, v in d.items()}
    _fila(f"{raiz.name} techo: {len(d['j'])} posiciones verificadas de la cadena con "
          f"T > 0, solo de pasos con el arbol (alguna hoja verificada, evaluada o "
          f"aceptada; de pasos sin arbol, dejadas, {sin_arbol}; los de forma solo "
          f"cadena no se distinguen y quedan afuera); sum p en los 16 = lo maximo "
          f"que da cualquier q sobre esos 16 (reordenar, lo que puede aprender una "
          f"capa); 1 - sum p = lo que queda fuera de ellos (ninguna correccion de "
          f"los 16 lo alcanza); el argmax de p cuenta como entre los 16 solo si su "
          f"p supera 1 - sum p (si no, 'sin saber')")
    for v in np.unique(d["version"]):
        for t in np.unique(d["tramo"]):
            sel = (d["version"] == v) & (d["tramo"] == t)
            pre = f"{raiz.name} v{v} {TRAMOS[min(int(t), len(TRAMOS) - 1)]}"
            for j in range(P):
                s = sel & (d["j"] == j)
                n = int(s.sum())
                if not n:
                    continue
                pu = d["puesto"][s]
                reparto = ", ".join(
                    f"{nom} {100.0 * ((pu >= a) & (pu <= b)).mean():.1f}%"
                    for nom, a, b in PUESTOS)
                _fila(f"{pre} techo j{j}: {n} posiciones; servida "
                      f"{d['servida'][s].mean():.4f}; q = delta en el primero (su p) "
                      f"{d['p_primero'][s].mean():.4f}; techo sobre los 16 "
                      f"{d['suma_p'][s].mean():.4f}; argmax de p en el puesto del "
                      f"borrador {reparto}, sin saber "
                      f"{100.0 * (pu == 0).mean():.1f}%")
    return 0


def cuentas_rinde(fr: dict, entrenador: bool = False
                  ) -> dict[tuple[int, int], np.ndarray]:
    """Por (version, tramo de la posicion 0): [pasos, pasos con el arbol, cadena
    aceptada en j (P), hoja aceptada en el nodo j (P), sum (ns - 1)]. Solo conteos:
    el corte tau = ns - 1 - hoja aceptada (tope nb); la cadena se acepto en j si j <
    tau; la hoja de j, si ``hoja_origen`` es BONO. ``entrenador``: solo los pasos con
    T > 0 del grupo vivo (los que usa el entrenador)."""
    m = fr["meta"]
    n = len(m)
    out: dict = {}
    if not n:
        return out
    usa = ((m["temp"] > 0) & (m["grupo"] == CV.GRUPO_VIVO) if entrenador
           else np.ones(n, bool))
    ns = m["ns"].astype(np.int64)
    nb = np.minimum(m["nb"].astype(np.int64), P)
    bono = (fr["hoja_origen"] == FMT.HOJA_BONO) if "hoja_origen" in fr \
        else np.zeros((n, P), bool)
    tau = np.minimum(np.clip(ns - 1 - bono.any(1), 0, None), nb)
    cad = np.arange(P)[None, :] < tau[:, None]
    arbol = con_arbol(fr)
    tramo = np.minimum(m["tramo"][:, 0].astype(np.int64), len(TRAMOS) - 1)
    for v in np.unique(m["version"]):
        for t in np.unique(tramo):
            s = (m["version"] == v) & (tramo == t) & usa
            if s.any():
                out[(int(v), int(t))] = np.concatenate([
                    [s.sum(), (s & arbol).sum()], cad[s].sum(0), bono[s].sum(0),
                    [(ns[s] - 1).sum()]]).astype(np.int64)
    return out


def rinde(raiz: pathlib.Path) -> int:
    """``--rinde``: tokens que rinde cada fila de verificacion por paso, por version
    y tramo (y todas las versiones juntas): la cadena aceptada en j por paso (la
    fraccion de pasos con j aceptado), la hoja aceptada en el nodo j por paso con el
    arbol, la suma de las dos por paso y, de control, la media de ns - 1 (los
    aceptados registrados): tienen que coincidir. Dos tablas: todos los pasos
    capturados y solo los de T > 0 del grupo vivo (los del entrenador)."""
    tablas = {False: collections.defaultdict(
        lambda: np.zeros(2 + 2 * P + 1, np.int64)), True: collections.defaultdict(
        lambda: np.zeros(2 + 2 * P + 1, np.int64))}
    for dd in FMT.fragmentos(raiz):
        fr = FMT.leer_fragmento(dd, x_otra_version=True)
        for ent, acc in tablas.items():
            for k, c in cuentas_rinde(fr, ent).items():
                acc[k] += c
                acc[("todas", k[1])] += c
    if not tablas[False]:
        _fila(f"{raiz.name} rinde MAL sin pasos")
        return 1
    malos = 0
    for ent, acc in tablas.items():
        malos += _filas_rinde(raiz, acc, "T > 0 grupo vivo" if ent
                              else "todos los pasos")
    return 1 if malos else 0


def _filas_rinde(raiz: pathlib.Path, acc: dict, que: str) -> int:
    malos = 0
    total = sum(c[0] for k, c in acc.items() if k[0] == "todas")
    _fila(f"{raiz.name} rinde ({que}): {total} pasos; por paso: cadena aceptada en "
          f"j = fraccion de pasos con la propuesta de la cadena en j aceptada (j < "
          f"ns - 1 - hoja aceptada); hoja en el nodo j = aceptadas por paso con el "
          f"arbol (alguna hoja verificada, evaluada o aceptada); suma = cadena + "
          f"hojas por paso (todos los pasos de la tabla); control = media de ns - 1")
    orden = sorted(acc, key=lambda k: (k[0] == "todas", str(k[0]), k[1]))
    for k in orden:
        c = acc[k]
        n, na = int(c[0]), int(c[1])
        cad, hoj = c[2:2 + P] / max(n, 1), c[2 + P:2 + 2 * P]
        suma = (c[2:2 + P].sum() + hoj.sum()) / max(n, 1)
        ctl = c[-1] / max(n, 1)
        ok = abs(suma - ctl) < 1e-9
        malos += not ok
        v = "todas las versiones" if k[0] == "todas" else f"v{k[0]}"
        _fila(f"{raiz.name} rinde ({que}) {v} {TRAMOS[k[1]]}: pasos {n} (con el "
              f"arbol {na}); "
              f"cadena j0..j{P - 1} " + "/".join(f"{x:.3f}" for x in cad)
              + f" (suma {cad.sum():.3f}); hoja j0..j{P - 1} por paso con el arbol "
              + "/".join(f"{x / max(na, 1):.3f}" for x in hoj)
              + f" (suma {hoj.sum() / max(na, 1):.3f}; por paso de todos "
              f"{hoj.sum() / max(n, 1):.3f}); aceptados por paso {suma:.3f}; control "
              f"{'ok' if ok else 'MAL'} media de ns - 1 {ctl:.3f}")
    return malos


def _cadena(a: np.ndarray) -> float:
    """Cadena esperada por paso con tasas condicionales a_j: 1 + sum prod a_<=k."""
    return 1.0 + float(np.cumprod(a).sum())


def rejilla_tau(raiz: pathlib.Path, taus) -> int:
    """``--tau``: por version, tramo y j, sum min(p, q_tau) medio en las posiciones
    verificadas para cada tau (absoluta: reemplaza la registrada), el tau que la
    maximiza con su ganancia contra tau = 1 (IC por pedido) y la cadena esperada por
    paso con esas tasas; control con tau = 1 contra la aceptacion real de la cadena
    en las mismas posiciones."""
    taus = tuple(taus)
    if 1.0 not in taus:
        taus = tuple(sorted(taus + (1.0,)))
    i1 = taus.index(1.0)
    partes = []
    for dd in FMT.fragmentos(raiz):
        fr = FMT.leer_fragmento(dd, x_otra_version=True)
        fr["_numero"] = int(dd.name)
        x = _posiciones_tau(fr, taus)
        if x is not None:
            partes.append(x)
    if not partes:
        _fila(f"{raiz.name} tau MAL sin posiciones verificadas con T > 0")
        return 1
    d = {k: np.concatenate([p[k] for p in partes]) for k in partes[0]}
    otra = int((np.abs(d["tau_reg"] - 1.0) > 1e-6).sum())
    _fila(f"{raiz.name} tau: {len(d['j'])} posiciones verificadas de la cadena con "
          f"T > 0 (grupo vivo; la tau registrada distinta de 1 en {otra}); taus "
          + ", ".join(f"{t:g}" for t in taus) + "; limites: (1) solo los 16 "
          "candidatos: la q del borrador solo pone masa en ellos, asi que la suma "
          "sobre los 16 es la aceptacion entera si la p capturada es la del Qwen4 "
          "en todo el vocabulario (lo dice el control con tau 1); un token repetido "
          "entre los 16 cuenta la q de su primera aparicion sola (subestima, mas "
          "con tau alto, que reparte q entre mas filas); (2) solo las posiciones "
          "alcanzadas con la tau servida: tasas condicionales, el reparto de las "
          "posiciones que llegan a j cambiaria con otra tau")
    malos = 0
    for v in np.unique(d["version"]):
        for t in np.unique(d["tramo"]):
            sel = (d["version"] == v) & (d["tramo"] == t)
            if not sel.any():
                continue
            pre = f"{raiz.name} v{v} {TRAMOS[min(int(t), len(TRAMOS) - 1)]}"
            medias = np.zeros((P, len(taus)))
            reales = np.zeros(P)
            for j in range(P):
                s = sel & (d["j"] == j)
                n = int(s.sum())
                if not n:
                    medias[j] = np.nan
                    reales[j] = np.nan
                    continue
                medias[j] = d["acc"][s].mean(0)
                reales[j] = d["real"][s].mean()
                ped = d["pedido"][s]
                # control: con tau = 1 la esperada contra la aceptada real
                dif = d["acc"][s, i1] - d["real"][s]
                ic = _media_ic(dif, ped)
                k = int(np.argmax(medias[j]))
                _fila(f"{pre} tau j{j}: {n} posiciones; sum min(p, q_tau) "
                      + " ".join(f"{tt:g}={medias[j, i]:.4f}"
                                 for i, tt in enumerate(taus))
                      + f"; mejor tau {taus[k]:g} ganancia contra 1 "
                      + _media_ic(d["acc"][s, k] - d["acc"][s, i1], ped)
                      + f"; control tau 1 contra la aceptada real {reales[j]:.4f}: "
                        f"esperada menos real {ic}")
            ok = np.isfinite(medias).all(1)
            nok = int(np.argmin(ok)) if not ok.all() else P
            mej = np.nanmax(medias[:nok], 1) if nok else np.zeros(0)
            _fila(f"{pre} tau cadena esperada por paso (solo cadena, sin hojas; "
                  f"posiciones 0..{nok - 1}): "
                  + " ".join(f"{tt:g}={_cadena(medias[:nok, i]):.3f}"
                             for i, tt in enumerate(taus))
                  + f"; con el mejor tau de cada posicion {_cadena(mej):.3f}; con "
                    f"las tasas reales {_cadena(reales[:nok]):.3f}")
    return malos


MUESTRA_TRAMO = 1  # respuesta
MUESTRA_CORTES = (1, 2)
CAMPOS_TOKEN = ("cand", "emit", "hoja_tok")


def _tokenizador():
    """El tokenizador oficial (sin placa) o None con su fila."""
    try:
        import candado_gpu
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(candado_gpu.datos() / "q4-tok-oficial",
                                             trust_remote_code=True)
    except Exception as e:  # noqa: BLE001 - la muestra sigue con los ids
        _fila(f"muestra tokenizador no cargado ({type(e).__name__}: {e}); solo ids")
        return None


def _elegir_muestras(raiz: pathlib.Path) -> dict:
    """{aceptada: (carpeta, fila, corte)}: la primera fila con T > 0, tramo
    respuesta, corte de la cadena en j = 1 o 2 (j < nb) y la hoja de j evaluada, con
    la hoja aceptada (True) y sin (False)."""
    out: dict = {}
    for dd in FMT.fragmentos(raiz):
        fr = FMT.leer_fragmento(dd, x_otra_version=True)
        if "hoja_tok" not in fr:
            continue
        m = fr["meta"]
        hay_bono = (fr["hoja_origen"] == FMT.HOJA_BONO).any(1)
        tau = np.minimum(np.clip(m["ns"].astype(np.int64) - 1 - hay_bono, 0, None),
                         np.minimum(m["nb"].astype(np.int64), P))
        for i in np.nonzero((m["temp"] > 0) & (m["tramo"][:, 0] == MUESTRA_TRAMO)
                            & np.isin(tau, MUESTRA_CORTES)
                            & (tau < m["nb"]))[0]:
            c = int(tau[i])
            if not fr["hoja_eval"][i, c]:
                continue
            acept = bool(fr["hoja_origen"][i, c] == FMT.HOJA_BONO)
            out.setdefault(acept, (dd, int(i), c))
        if len(out) == 2:
            break
    return out


def _texto_token(tok, t: int) -> str:
    return "" if t < 0 else tok.decode([int(t)])


def escribir_muestra(dd: pathlib.Path, i: int, corte: int, ruta: pathlib.Path,
                     tok) -> None:
    """La fila ``i`` del fragmento ``dd`` entera en CSV: ``campo,valores``; los
    [P, K] una linea por posicion; ``x`` una por posicion y senal."""
    import csv

    fr = FMT.leer_fragmento(dd, x_otra_version=True)
    m = fr["meta"][i]
    D = fr["x"].shape[-1]
    nombres = (FMT.SENALES_VIVO if len(FMT.SENALES_VIVO) == D
               else tuple(f"senal{k}" for k in range(D)))
    acept = fr["hoja_origen"][i, corte] == FMT.HOJA_BONO

    def num(v) -> str:
        v = float(v)
        return "nan" if np.isnan(v) else f"{v:.6g}"

    with ruta.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["#captura", str(dd.parent)])
        w.writerow(["#fragmento", dd.name])
        w.writerow(["#fila", i])
        w.writerow(["#eleccion", f"T > 0, tramo respuesta, corte de la cadena en "
                    f"j = {corte}, hoja de j {corte} evaluada y "
                    f"{'aceptada' if acept else 'no aceptada'}"])
        w.writerow(["#formas", f"P {P}, K {K}, senales {D}"])
        for k in FMT.META.names:
            w.writerow([f"meta.{k}", *np.atleast_1d(m[k]).tolist()])
        claves = [*FMT.CAMPOS, *(k for k in FMT.CAMPOS_ARBOL if k in fr),
                  *(k for k in (FMT.CAMPO_IDX_CADENA, FMT.CAMPO_H) if k in fr)]
        for k in claves:
            a = fr[k][i]
            if a.ndim == 3 and k == "x":
                for j in range(a.shape[0]):
                    for s, nom in enumerate(nombres):
                        w.writerow([f"{k}[{j}][{nom}]", *map(num, a[j, :, s])])
            elif a.ndim == 2:
                for j in range(a.shape[0]):
                    w.writerow([f"{k}[{j}]", *(map(num, a[j]) if a.dtype.kind == "f"
                                               else a[j].tolist())])
                    if k in ("lp", "lp_hoja"):
                        w.writerow([f"p{k[2:]}[{j}]",
                                    *("nan" if np.isnan(x) else f"{np.exp(x):.4f}"
                                      for x in a[j])])
                    if k in CAMPOS_TOKEN and tok is not None:
                        w.writerow([f"{k}_texto[{j}]",
                                    *(_texto_token(tok, t) for t in a[j])])
            else:
                w.writerow([k, *(map(num, a) if a.dtype.kind == "f" else a.tolist())])
                if k in CAMPOS_TOKEN and tok is not None:
                    w.writerow([f"{k}_texto", *(_texto_token(tok, t) for t in a)])


def muestra(raiz: pathlib.Path) -> int:
    """``--muestra``: una fila con la hoja aceptada y otra sin, enteras en CSV en
    ``datos/t/adj``."""
    import candado_gpu

    elegidas = _elegir_muestras(raiz)
    if not elegidas:
        _fila(f"{raiz.name} muestra MAL ninguna fila con T > 0, respuesta, corte en "
              f"j = 1 o 2 y la hoja evaluada")
        return 1
    tok = _tokenizador()
    adj = candado_gpu.datos() / "t" / "adj"
    adj.mkdir(parents=True, exist_ok=True)
    for acept in (True, False):
        if acept not in elegidas:
            _fila(f"{raiz.name} muestra sin fila con la hoja "
                  f"{'aceptada' if acept else 'no aceptada'}")
            continue
        dd, i, c = elegidas[acept]
        ruta = adj / (f"arbol_muestra_{raiz.name}_"
                      f"{'hoja_aceptada' if acept else 'hoja_no_aceptada'}.csv")
        escribir_muestra(dd, i, c, ruta, tok)
        _fila(f"{raiz.name} muestra hoja {'aceptada' if acept else 'no aceptada'}: "
              f"fragmento {dd.name} fila {i}, corte en j = {c}, tramo respuesta, "
              f"T > 0; {sum(1 for _ in ruta.open())} lineas"
              f"{'' if tok is not None else ' (sin textos)'} -> {ruta}")
    return 0


# --- tokens por paso: la ecuacion contra lo contado (--ecuacion) ----------------------


def _por_token_lote(cand: np.ndarray, x: np.ndarray) -> np.ndarray:
    """``corrector_vivo._por_token`` por filas: [M, K]."""
    igual = cand[:, :, None] == cand[:, None, :]
    prim = ~np.tril(igual, -1).any(-1)
    return np.where(prim, (igual * x[:, None, :]).sum(-1), 0.0)


def _primera(cand: np.ndarray, k: np.ndarray) -> np.ndarray:
    """[R, P]: la primera aparicion entre los 16 del token del indice ``k``."""
    tok = np.take_along_axis(cand, np.clip(k, 0, K - 1)[..., None], -1)
    return (cand == tok).argmax(-1)


def esperanza_paso(pt: np.ndarray, qt: np.ndarray, k1: np.ndarray, n: np.ndarray,
                   hk: np.ndarray, unica: bool, acep: np.ndarray) -> dict:
    """Tokens por paso esperados de filas capturadas, con la aceptacion del engine.

    Args:
        pt, qt: [R, P, K] p del Qwen4 y q servida por token (primera aparicion; el
            Qwen4 fuera de los 16 suma 1 - sum p, el borrador no tiene masa ahi).
        k1: [R, P] el token de la cadena en j (indice de su primera aparicion).
        n: [R] nodos de la cadena (borradores que van al bloque).
        hk: [R, P] la hoja del nodo j que se puede aceptar (indice de su primera
            aparicion; -1 sin hoja o con cierre de grupo de QSA).
        unica: la hoja con q = 0 es la determinista (``hoja_unica_q4``).
        acep: [R, P] sum_k min(p_k, q_k) por candidato (la cuenta del entrenador).

    Returns:
        ``kernel``: E[ns | fila] con el bloque de upstream (h_i de
        ``rejection_sampler_utils``, L = la ultima i con u_i <= h_i) y la hoja de
        SK-104 en el corte (min(1, r(x2) / q'(x2)), o r(x2) si es determinista);
        ``beta``: P(hoja aceptada en un nodo j < n - 1 | fila); ``kernel_cond``:
        E[ns | fila, sin eso]; ``ecuacion``: 1 + sum A_j + sum Z_j b_j;
        ``hoy``: 1 + sum_m prod_{j<m} acep_j; ``PL`` [R, P + 1] P(L = m); ``a``
        [R, P] la aceptacion de la hoja dado el corte en j.
    """
    R = pt.shape[0]
    f = np.arange(R)
    en = np.arange(P)[None, :] < n[:, None]
    logpi = np.zeros((R, P + 1))
    Rj, A, a, zb = (np.zeros((R, P)) for _ in range(4))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for j in range(P):
            pj, qj = pt[:, j].astype(np.float64), qt[:, j].astype(np.float64)
            pi = np.exp(logpi[:, j])
            fuera = np.maximum(1.0 - pj.sum(-1), 0.0)
            res = np.maximum(pi[:, None] * pj - qj, 0.0)
            Rj[:, j] = res.sum(-1) + pi * fuera
            A[:, j] = np.minimum(qj, pi[:, None] * pj).sum(-1)
            c1 = k1[:, j]
            p1, q1 = pj[f, c1], qj[f, c1]
            dif = np.log(p1) - np.log(q1)
            logpi[:, j + 1] = np.where(np.isnan(dif), -np.inf,
                                       np.minimum(logpi[:, j] + dif, 0.0))
            hay = hk[:, j] >= 0
            c2 = np.maximum(hk[:, j], 0)
            Z = Rj[:, j]
            r = res / Z[:, None]
            q2, p2 = qj[f, c2], pj[f, c2]
            distinta = c2 != c1
            det = unica & (q2 <= 0) & distinta
            vivo = (q1 < 1) & (q2 > 0) & distinta
            qp = qj / (1.0 - q1)[:, None]
            qp[f, c1] = 0.0
            ok = hay & (Z > 0)
            a[:, j] = np.where(ok & det, r[f, c2],
                               np.where(ok & vivo,
                                        np.minimum(1.0, r[f, c2] / qp[f, c2]), 0.0))
            b = np.minimum(qp, r).sum(-1)
            zb[:, j] = np.where(hay & det, pi * p2,
                                np.where(ok & vivo, (pi - A[:, j]) * b, 0.0))
        pis = np.exp(logpi)
        h = np.zeros((R, P))
        for i in range(P):
            if i + 1 < P:
                Rn = Rj[:, i + 1]
                den = Rn + 1.0 - pis[:, i + 1]
                hm = np.where(den > 0, Rn / den, 1.0)
            else:
                hm = np.zeros(R)
            h[:, i] = np.where(i < n - 1, hm, np.where(i == n - 1, pis[:, i + 1], 0.0))
    suf = np.ones((R, P + 1))
    for i in range(P - 1, -1, -1):
        suf[:, i] = suf[:, i + 1] * (1.0 - h[:, i])
    PL = suf.copy()
    PL[:, 1:] = h * suf[:, 1:]
    a = np.where(en, a, 0.0)
    m = np.arange(P + 1)
    kernel = 1.0 + (PL * m).sum(1) + (PL[:, :P] * a).sum(1)
    temprano = np.arange(P)[None, :] < (n - 1)[:, None]
    pa = PL[:, :P] * a * temprano
    beta = pa.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        kernel_cond = (kernel - (pa * (np.arange(P) + 2)).sum(1)) / (1.0 - beta)
    cp = np.cumprod(np.where(en, acep, 0.0), 1)
    return {"kernel": kernel, "beta": beta, "kernel_cond": kernel_cond,
            "ecuacion": 1.0 + np.where(en, A + zb, 0.0).sum(1),
            "hoy": 1.0 + np.where(en, cp, 0.0).sum(1), "PL": PL, "a": a}


def filas_ecuacion(fr: dict, unica: bool) -> dict | None:
    """Por fila de un fragmento con T > 0 del grupo vivo, pedido y borrador: lo
    contado (ns, tau) y lo esperado (``esperanza_paso``) con las filas de la cadena
    verificadas y su cola (``corrector_vivo.posiciones``). ``motivo``: 0 completa;
    1 hoja aceptada en un nodo j < n - 1 (la fila j + 1 de la cadena la reemplazo la
    de la hoja: entra en lo contado y lo esperado va ponderado); 2 falta una fila de
    la cadena; 3 hoja sin correspondencia; 4 hoja aceptada sin el indice de la
    cadena."""
    d = CV.juntar([fr])
    m = d["meta"]
    R = len(m)
    if not R:
        return None
    arbol = "hoja_origen" in d
    hoja = hojas_servidas(d)
    nb = np.minimum(m["nb"].astype(np.int64), P)
    n = np.minimum(nb, P - hoja.sum(1))
    ns = m["ns"].astype(np.int64)
    horig = d["hoja_origen"] if arbol else np.zeros((R, P), np.uint8)
    bono = horig == FMT.HOJA_BONO
    hay_bono = bono.any(1)
    tau = np.clip(ns - 1 - hay_bono, 0, None)
    pobl = ((m["temp"] > 0) & (m["grupo"] == CV.GRUPO_VIVO) & (m["pedido"] >= 0)
            & (n > 0))
    if not pobl.any():
        return None
    pt = np.full((R, P, K), np.nan)
    qt = np.full((R, P, K), np.nan)
    ac = np.full((R, P), np.nan)
    tiene = np.zeros((R, P), bool)
    for cola in (0, P):
        pos, _ = CV.posiciones(d, cola=cola)
        if not len(pos.get("p", ())):
            continue
        q = np.exp(CV.log_q(pos, pos["g_serv"].astype(np.float32)))
        ok = pos["origen"] != FMT.ORIGEN_BONO
        fi, j = pos["fila"][ok], pos["j"][ok].astype(np.int64)
        c = pos["cand"][ok]
        pt[fi, j] = _por_token_lote(c, pos["p"][ok].astype(np.float64))
        qt[fi, j] = _por_token_lote(c, q[ok].astype(np.float64))
        ac[fi, j] = np.minimum(pos["p"][ok], q[ok]).sum(-1)
        tiene[fi, j] = True
    cand = d["cand"].astype(np.int64)
    idx = d["idx"].astype(np.int64)
    icad = d.get(FMT.CAMPO_IDX_CADENA)
    sin_icad = np.zeros(R, bool)
    if hay_bono.any():
        if icad is None:
            sin_icad = hay_bono.copy()
        else:
            idx = np.where(bono, icad.astype(np.int64), idx)
    jj = np.arange(P)[None, :]
    en = jj < n[:, None]
    tiene &= idx >= 0
    k1 = _primera(cand, idx)
    cierre = horig == FMT.HOJA_CIERRE
    sin_corr = (horig == FMT.HOJA_SIN_CORRESPONDENCIA).any(1)
    hidx = d["hoja_idx"].astype(np.int64) if arbol else np.full((R, P), -1)
    hk = np.where(hoja & ~cierre & en & (hidx >= 0), _primera(cand, hidx), -1)
    temprano = hay_bono & (tau < n - 1)
    completa = (tiene | ~en).all(1)
    motivo = np.where(sin_icad, 4, np.where(sin_corr, 3, np.where(
        temprano, 1, np.where(completa, 0, 2))))
    e = esperanza_paso(np.nan_to_num(pt, nan=0.0), np.nan_to_num(qt, nan=1.0), k1,
                       n, hk, unica, np.nan_to_num(ac, nan=0.0))
    # la hoja en el corte: necesita las filas 0..tau de la cadena
    tt = np.minimum(tau, P - 1)
    f = np.arange(R)
    hasta = np.cumprod(tiene, 1).astype(bool)[f, tt]
    heval = d["hoja_eval"][f, tt] if arbol else np.zeros(R, np.uint8)
    ev = (heval != 0) & (tau < n) & hasta & (hk[f, tt] >= 0)
    sel = pobl
    return {"version": m["version"][sel].astype(np.int64),
            "tramo": np.minimum(m["tramo"][sel, 0].astype(np.int64), len(TRAMOS) - 1),
            "pedido": m["pedido"][sel].astype(np.int64),
            "forma": (hoja[sel] * (1 << np.arange(P))).sum(1),
            "ns": ns[sel].astype(np.float64), "tau": tau[sel], "n": n[sel],
            "motivo": motivo[sel],
            **{k: e[k][sel] for k in ("kernel", "beta", "kernel_cond", "ecuacion",
                                      "hoy", "PL")},
            "hoja_ev": ev[sel], "hoja_a": e["a"][f, tt][sel],
            "hoja_det": (heval == 2)[sel], "hoja_acep": (ev & bono[f, tt])[sel]}


def _dif_ic(X: np.ndarray, wE: np.ndarray, C: np.ndarray, wC: np.ndarray,
            ped: np.ndarray) -> tuple[float, float, float, float, int]:
    """(E, C, E - C, medio ancho del IC95, pedidos): E = sum wE X / sum wE, C = sum
    wC C / sum wC; el IC por pedido (linealizacion de los dos cocientes)."""
    u, inv = np.unique(ped, return_inverse=True)
    X = np.where(wE > 0, X, 0.0)
    ew = np.bincount(inv, weights=wE * X)
    sw = np.bincount(inv, weights=wE)
    ec = np.bincount(inv, weights=wC * C)
    sc = np.bincount(inv, weights=wC)
    E, Cm = ew.sum() / sw.sum(), ec.sum() / sc.sum()
    infl = (ew - E * sw) / sw.sum() - (ec - Cm * sc) / sc.sum()
    G = len(u)
    se = np.sqrt(G / (G - 1) * (infl ** 2).sum()) if G > 1 else np.inf
    return float(E), float(Cm), float(E - Cm), float(1.96 * se), G


def _fila_ecuacion(pre: str, nombre: str, X, wE, C, wC, ped) -> None:
    E, Cm, D, ic, G = _dif_ic(X, wE, C, wC, ped)
    ok = abs(D) <= ic
    _fila(f"{pre} {nombre} {'ok' if ok else 'MAL'} esperado {E:.4f} contra contado "
          f"{Cm:.4f} (dif {D:+.4f} [{D - ic:+.4f}, {D + ic:+.4f}]; "
          f"{int((wE > 0).sum())} pasos con la fila entera de "
          f"{int((wC > 0).sum())} contados, {G} pedidos)")


FORMA_MIN = 300  # pasos por forma para su fila


def _grupo_ecuacion(pre: str, x: dict, sel: np.ndarray, formas: bool) -> None:
    mot = x["motivo"]
    ent = sel & (mot <= 1)
    comp = ent & (mot == 0)
    w = np.where(comp, 1.0 / (1.0 - np.where(comp, x["beta"], 0.0)), 0.0)
    uno = np.ones(len(w))
    ped, C = x["pedido"], x["ns"]
    if not comp.any():
        _fila(f"{pre} MAL sin pasos con la fila entera")
        return
    _fila(f"{pre}: {int(sel.sum())} pasos; entran {int(ent.sum())} (fila entera "
          f"{int(comp.sum())}, hoja aceptada antes del ultimo nodo "
          f"{int((ent & (mot == 1)).sum())}: contados, y lo esperado de las enteras "
          f"pondera 1 / (1 - P(eso)), peso max {w.max():.3f}); fuera: falta una fila "
          f"de la cadena {int((sel & (mot == 2)).sum())}, hoja sin correspondencia "
          f"{int((sel & (mot == 3)).sum())}, sin el indice de la cadena "
          f"{int((sel & (mot == 4)).sum())}")
    for nombre, clave in (("kernel", "kernel"), ("ecuacion", "ecuacion"),
                          ("cuenta de hoy", "hoy")):
        _fila_ecuacion(pre, nombre, x[clave], w, C, ent * uno, ped)
    _fila_ecuacion(pre, "kernel condicionada (solo filas enteras)", x["kernel_cond"],
                   comp * uno, C, comp * uno, ped)
    PLe = (w[:, None] * np.where(comp[:, None], x["PL"], 0.0)).sum(0) / w.sum()
    PLc = np.array([((x["tau"] == k) & ent).sum() for k in range(P + 1)]) / ent.sum()
    _fila(f"{pre} corte esperado/contado " + ", ".join(
        f"j{k} {PLe[k]:.4f}/{PLc[k]:.4f}" for k in range(P + 1)))
    ev = sel & (mot <= 1) & x["hoja_ev"]
    for nom, s in (("sorteadas", ev & ~x["hoja_det"]), ("deterministas",
                                                         ev & x["hoja_det"])):
        if s.any():
            _fila_ecuacion(pre, f"hoja en el corte {nom}", x["hoja_a"], s * uno,
                           x["hoja_acep"].astype(np.float64), s * uno, ped)
    if formas:
        for fm, cu in collections.Counter(x["forma"][ent].tolist()).most_common():
            if cu < FORMA_MIN:
                break
            s = sel & (x["forma"] == fm)
            nodos = tuple(int(j) for j in range(P) if fm >> j & 1)
            e2 = s & (mot <= 1)
            for nombre, clave in (("kernel", "kernel"), ("ecuacion", "ecuacion")):
                _fila_ecuacion(f"{pre} forma {nodos}", nombre, x[clave],
                               np.where(e2, w, 0.0), C, e2 * uno, ped)


def ecuacion(raiz: pathlib.Path) -> int:
    """``--ecuacion``: tokens por paso esperados de cada fila capturada (el bloque
    de upstream, la hoja de SK-104, la ecuacion del revisor y la cuenta del
    entrenador; ``esperanza_paso``) contra los contados (ns), por version y tramo
    de la posicion 0, todos los tramos juntos y por forma."""
    frs = FMT.fragmentos(raiz)
    unica = any(int((np.load(dd / "hoja_eval.npy") == 2).sum()) > 0
                for dd in frs if (dd / "hoja_eval.npy").exists())
    partes = []
    for dd in frs:
        fr = FMT.leer_fragmento(dd, x_otra_version=True)
        fr["_numero"] = int(dd.name)
        x = filas_ecuacion(fr, unica)
        if x is not None:
            partes.append(x)
    if not partes:
        _fila(f"{raiz.name} ecuacion MAL sin pasos con T > 0 y borrador")
        return 1
    x = {k: np.concatenate([p[k] for p in partes]) for k in partes[0]}
    _fila(f"{raiz.name} ecuacion: {len(frs)} fragmentos, {len(x['ns'])} pasos con "
          f"T > 0, grupo vivo y borrador; hoja determinista "
          f"{'presente' if unica else 'ausente'}; contado = ns (aceptados de la "
          f"cadena + hoja aceptada + el token del rechazo o el bono)")
    for v in np.unique(x["version"]):
        sv = x["version"] == v
        for t in np.unique(x["tramo"][sv]):
            _grupo_ecuacion(f"{raiz.name} ecuacion v{v} {TRAMOS[t]}",
                            x, sv & (x["tramo"] == t), False)
        _grupo_ecuacion(f"{raiz.name} ecuacion v{v} todos los tramos", x, sv, True)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("carpetas", nargs="+")
    ap.add_argument("--resumen", action="store_true",
                    help="una fila por version y tramo (la del cierre de "
                         "vivo_engine carga)")
    ap.add_argument("--politicas", action="append", default=[], choices=TRAMOS,
                    help="en ese tramo (repetible): f de j0 y j1 por tramo fino de la "
                         "p1 leida y de la cruda, y el valor fuera de linea de otras "
                         "politicas de la forma")
    ap.add_argument("--tau", nargs="?", const=",".join(f"{t:g}" for t in TAUS),
                    help="rejilla de la temperatura del borrador (lista con comas; "
                         "sin valor: " + ",".join(f"{t:g}" for t in TAUS) + ")")
    ap.add_argument("--rinde", action="store_true",
                    help="tokens que rinde cada fila de verificacion por paso (cadena "
                         "por j y hoja por nodo), por version y tramo; solo conteos")
    ap.add_argument("--techo", action="store_true",
                    help="techo de una correccion sobre los 16 candidatos por tramo y "
                         "posicion")
    ap.add_argument("--muestra", action="store_true",
                    help="una fila de respuesta con corte en j = 1 o 2 y la hoja "
                         "evaluada (aceptada y no), entera en CSV en datos/t/adj")
    ap.add_argument("--ecuacion", action="store_true",
                    help="tokens por paso esperados (bloque, hoja de SK-104, ecuacion "
                         "del revisor, cuenta del entrenador) contra los contados")
    a = ap.parse_args(argv)
    malos = 0
    for c in a.carpetas:
        raiz = pathlib.Path(c)
        frs = FMT.fragmentos(raiz)
        if not frs:
            _fila(f"{raiz.name} MAL sin fragmentos en {raiz}")
            malos += 1
            continue
        if a.muestra:
            malos += muestra(raiz)
            continue
        if a.ecuacion:
            malos += ecuacion(raiz)
            continue
        if a.rinde:
            malos += rinde(raiz)
            continue
        if a.tau or a.techo:
            if a.tau:
                malos += rejilla_tau(raiz, [float(x) for x in a.tau.split(",")])
            if a.techo:
                malos += techo(raiz)
            continue
        if a.politicas:
            malos += sum(politicas(raiz, t) for t in a.politicas)
            continue
        acc: dict = collections.defaultdict(
            lambda: collections.defaultdict(float, forma=collections.Counter()))
        sin_arbol = 0
        for d in frs:
            fr = FMT.leer_fragmento(d, x_otra_version=True)
            if "hoja_tok" not in fr:
                sin_arbol += 1
                continue
            acumular(fr, acc, solo_arbol=a.resumen)
        _fila(f"{raiz.name} fragmentos {len(frs)} (sin campos del arbol "
              f"{sin_arbol})")
        informe(acc, raiz.name, a.resumen)
        malos += any(acc[k]["bono_en_tau"] != acc[k]["bono_filas"] for k in acc)
    return 1 if malos else 0


if __name__ == "__main__":
    sys.exit(main())
