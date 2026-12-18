# SPDX-License-Identifier: Apache-2.0
"""La cabecera de forma de los kernels propios del Qwen4 contra lo que se sirve.

Regla: cada kernel nuevo del Qwen4 lleva una linea

    // FORMA <entrada>: tp=2 dtype=bf16 filas=1-8 estado=fp32 conv=bf16 cabezas_k=8 ...

con la forma para la que esta escrito. Esta prueba la lee y la compara con:

- el candidato: TP de ``servir_q4.sh`` y cabezas, dtype y dtype del estado del
  checkpoint ``datos/q4-w4r368`` (si esta; si no, solo lo que sale de servir_q4.sh);
- los modos de servir: ``base`` (1 fila por pedido) y ``dflash`` (num_speculative_tokens
  + 1 filas por pedido, de servir_q4.sh).

y fija la tabla de que kernel sirve en que modo. Si alguien cambia el borrador (mas
filas) o el TP, falla aca antes de llegar a la placa.

    .venv/bin/python -m pytest -q --confcutdir=tests/idiotsavant -p no:cacheprovider \
        tests/idiotsavant/test_formas_q4.py
"""

import json
import pathlib
import re

import pytest

RAIZ = pathlib.Path(__file__).resolve().parents[2]
CUDA = RAIZ / "vllm/idiotsavant/kernels/cuda"
SERVIR = RAIZ / "tools/idiotsavant/qwen4/servir_q4.sh"
CANDIDATO = RAIZ.parents[1] / "datos/q4-w4r368/config.json"

# los kernels con cabecera obligatoria (los del Qwen4 desde SK-70)
CON_CABECERA = ("sk70_gdn_decode1.cu", "sk71_gdn_verif.cu", "sk97_gdn_arbol.cu")
# en que modo de servir se puede prender cada uno
SIRVE = {"sk70_gdn_decode1": {"base"}, "sk71_gdn_verif": {"base", "dflash"},
         "sk97_gdn_arbol": {"base", "dflash"}}


def cabeceras():
    out = {}
    for nombre in CON_CABECERA:
        texto = (CUDA / nombre).read_text()
        m = re.findall(r"^// FORMA (\w+): (.+)$", texto, re.M)
        assert len(m) == 1, f"{nombre}: falta la linea // FORMA (o hay mas de una)"
        entrada, campos = m[0]
        out[entrada] = dict(c.split("=", 1) for c in campos.split())
    return out


def filas(campo):
    a, _, b = campo.partition("-")
    return int(a), int(b or a)


def servido():
    texto = SERVIR.read_text()
    tp = int(re.search(r"--tensor-parallel-size (\d+)", texto).group(1))
    k = int(re.search(r'\\"method\\":\\"dflash\\".*?num_speculative_tokens\\":(\d+)',
                      texto).group(1))
    return tp, {"base": 1, "dflash": k + 1}


def test_cada_kernel_tiene_cabecera_completa():
    for entrada, c in cabeceras().items():
        assert {"tp", "dtype", "filas", "estado"} <= set(c), entrada
        filas(c["filas"])


def test_cabecera_igual_al_candidato():
    tp, _ = servido()
    cfg = None
    if CANDIDATO.exists():
        cfg = json.loads(CANDIDATO.read_text())
        cfg = cfg.get("text_config", cfg)
    for entrada, c in cabeceras().items():
        assert int(c["tp"]) == tp, entrada
        if cfg is None:
            continue
        assert c["dtype"] == {"bfloat16": "bf16"}[cfg["dtype"]], entrada
        assert c["estado"] == {"float32": "fp32"}[cfg["mamba_ssm_dtype"]], entrada
        assert int(c["cabezas_k"]) * tp == cfg["linear_num_key_heads"], entrada
        assert int(c["cabezas_v"]) * tp == cfg["linear_num_value_heads"], entrada
    if cfg is None:
        pytest.skip(f"sin {CANDIDATO}: solo se comparo el TP")


def test_que_kernel_sirve_en_que_modo():
    _, modos = servido()
    for entrada, c in cabeceras().items():
        lo, hi = filas(c["filas"])
        sirve = {m for m, n in modos.items() if lo <= n <= hi}
        assert sirve == SIRVE[entrada], (entrada, c["filas"], modos)
