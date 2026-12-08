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


def revisar_diag_huellas_capas_texto(texto: str) -> tuple[bool, str]:
    """Bien si cada rango declaro los mismos puntos por capa (mas de cero) y anoto
    el estado (atencion y mamba, mas de cero de cada uno) en la ventana."""
    capas = {int(d): int(n) for d, n in _CAPAS.findall(texto)}
    estado = {int(m[0]): tuple(int(x) for x in m[1:]) for m in _ESTADO.findall(texto)}
    ok = (sorted(capas) == list(range(TP)) and len(set(capas.values())) == 1
          and min(capas.values()) > 0 and sorted(estado) == list(range(TP))
          and len({e[1:] for e in estado.values()}) == 1
          and all(e[1] > 0 and e[2] > 0 and e[3] <= e[0] <= e[4]
                  for e in estado.values()))
    return ok, (f"llave diag huellas capas {'ok ' if ok else 'MAL'} "
                f"VLLM_Q4_DIAG_HUELLAS_CAPAS: puntos por capa {capas or 'sin linea'}; "
                "estado (paso, atencion, mamba, ventana) "
                f"{estado or 'sin linea'}")


def revisar_diag_huellas_capas(log: pathlib.Path, panel) -> None:
    _revisar(revisar_diag_huellas_capas_texto, log, panel,
             "VLLM_Q4_DIAG_HUELLAS_CAPAS")
