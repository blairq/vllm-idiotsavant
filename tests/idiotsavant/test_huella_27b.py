"""La huella de la compilacion del 27B no se mueve con las llaves del Qwen4 (DECISIONES
fila 35).

``envs.compile_factors`` entra en la clave de la cache de torch.compile de todos los
modelos. Cada ``VLLM_Q4_*`` declarada en envs.py entraba aunque estuviera apagada: el
27B recompilaba. Con todas apagadas la huella tiene que ser la de envs.py antes de la
primera llave del Qwen4 (``REFERENCIA``, el padre de e7dc66150e), y prender cualquiera
la tiene que mover (si no, un grafo compilado con la llave se usaria sin ella).

Corre en un proceso con el entorno vacio (solo PATH y HOME): la huella depende de las
variables del entorno.
"""

import json
import os
import pathlib
import subprocess
import sys

RAIZ = pathlib.Path(__file__).resolve().parents[2]
REFERENCIA = "e7dc66150e^"
# hash_factors(compile_factors()) del envs.py de REFERENCIA con el entorno vacio,
# calculado el 2026-12-07; el de antes del arreglo con las 11 llaves apagadas era
# 19573090662c16371bb3557af726204b4470220e675ce2e73d1d943e7f0d201d.
HUELLA_27B = "3f7b8df38dd8810a822108d6cfa7940368b3734a63599f23d6910c2e4e2cff65"

_GUION = r"""
import importlib.util, json, os, sys
from vllm.config.utils import hash_factors
import vllm.envs as envs
out = {"head": hash_factors(envs.compile_factors()), "prendidas": {}}
spec = importlib.util.spec_from_file_location("envs_ref", sys.argv[1])
ref = importlib.util.module_from_spec(spec)
sys.modules["envs_ref"] = ref
spec.loader.exec_module(ref)
out["referencia"] = hash_factors(ref.compile_factors())
for k in sorted(envs.environment_variables):
    if k.startswith("VLLM_Q4_"):
        os.environ[k] = "1"
        out["prendidas"][k] = hash_factors(envs.compile_factors())
        del os.environ[k]
print(json.dumps(out))
"""


def _huellas(tmp_path) -> dict:
    ref = tmp_path / "envs_ref.py"
    ref.write_bytes(subprocess.run(
        ["git", "-C", str(RAIZ), "show", f"{REFERENCIA}:vllm/envs.py"],
        check=True, capture_output=True).stdout)
    entorno = {"PATH": "/usr/bin:/bin", "HOME": os.environ.get("HOME", "/tmp")}
    r = subprocess.run([sys.executable, "-c", _GUION, str(ref)], env=entorno,
                       cwd=RAIZ, check=True, capture_output=True, text=True)
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_huella_del_27b_igual_a_la_de_antes_del_qwen4(tmp_path):
    h = _huellas(tmp_path)
    assert h["referencia"] == HUELLA_27B
    assert h["head"] == HUELLA_27B, (
        "una variable nueva de envs.py movio la huella de la compilacion del 27B "
        "(VLLM_Q4_* apagadas no entran: ver compile_factors)")
    assert h["prendidas"], "no hay llaves VLLM_Q4_ en envs.py"
    quietas = [k for k, v in h["prendidas"].items() if v == HUELLA_27B]
    assert not quietas, f"prendidas y sin mover la huella: {quietas}"
