"""Fila ``llave QSA prefill`` de pruebas_q4.py: VLLM_Q4_QSA_PREFILL_SK llego al
servidor.

Con el servidor arriba, lee su registro y comprueba EN LOS DOS RANGOS de TP la linea
``[Q4 QSA prefill] <capa> rank R: prefill por sk57 ...`` de
vllm/models/qwen4_exp/nvidia/qsa_kv_int8.py en cada capa QSA con la KV int8: las 10 del
config de q4-w4 y, con mtpN, las del MTP (que siempre eligen). MAL tambien si la capa no
aceptaba el bloque (``VLLM_Q4_QSA_PREFILL_SK=1: sk58 pide``).
"""

import json
import pathlib
import re

import registro_servidor

TP = 2
_LINEA = re.compile(
    r"\[Q4 QSA prefill\] (\S+) rank (\d+): prefill por sk57 \(causal, (\d+) tokens por "
    r"bloque\) y sk58 \(lista\)")
_MTP = re.compile(r"(^|\.)mtp\.")


def revisar_texto(texto: str, qsa: int, mtp: int) -> tuple[bool, str]:
    capas: dict[int, set[str]] = {r: set() for r in range(TP)}
    for capa, r, _ in _LINEA.findall(texto):
        capas.setdefault(int(r), set()).add(capa)
    cuentas = {r: (sum(1 for c in v if not _MTP.search(c)),
                   sum(1 for c in v if _MTP.search(c))) for r, v in capas.items()}
    bloque = texto.count("VLLM_Q4_QSA_PREFILL_SK=1: sk58 pide")
    ok = (sorted(cuentas) == list(range(TP)) and bloque == 0
          and all(c == (qsa, mtp) for c in cuentas.values())
          and capas[0] == capas[1])
    fila = (f"llave QSA prefill {'ok ' if ok else 'MAL'} VLLM_Q4_QSA_PREFILL_SK=1: "
            f"(QSA, MTP) por rango {[cuentas[r] for r in sorted(cuentas)]} de "
            f"({qsa}, {mtp}), {bloque} sin tabla para sk58")
    return ok, fila


def revisar_qsa_prefill(log: pathlib.Path, panel, datos: pathlib.Path,
                        modo: str, modelo: pathlib.Path | None = None) -> None:
    """Con la firma de las revisiones de pruebas_q4.py: anota la fila y corta si MAL.
    Las capas, del checkpoint servido (``llaves_q4.config_servido``)."""
    import llaves_q4

    qsa = llaves_q4.config_servido(datos, modelo)["layer_types"].count(
        "full_attention")
    mtp = 0
    if modo.startswith("mtp"):
        cm = json.loads((datos / "q4-w4-mtp" / "config.json").read_text())
        mtp = cm.get("text_config", cm).get("mtp_num_hidden_layers") or 1
    ok, fila = revisar_texto(registro_servidor.leer(log), qsa, mtp)
    panel.anotar(fila)
    if not ok:
        raise SystemExit(
            f"VLLM_Q4_QSA_PREFILL_SK=1 no llego entero al modelo: ver {log}")
