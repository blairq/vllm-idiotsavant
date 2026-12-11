"""La huella de la compilacion del 27B no se mueve con el trabajo del Qwen4 (DECISIONES
fila 35). La clave de la cache de torch.compile tiene tres partes: el entorno
(``envs.compile_factors``), la configuracion (``VllmConfig.compute_hash``) y el
contenido de los archivos que traza el modelo.

``envs.compile_factors`` entra en la clave de la cache de torch.compile de todos los
modelos. Cada ``VLLM_Q4_*`` declarada en envs.py entraba aunque estuviera apagada: el
27B recompilaba. Con todas apagadas la huella tiene que ser la de envs.py antes de la
primera llave del Qwen4 (``REFERENCIA``, el padre de e7dc66150e), y prender cualquiera
la tiene que mover (si no, un grafo compilado con la llave se usaria sin ella).

Corre en un proceso con el entorno vacio (solo PATH y HOME): la huella depende de las
variables del entorno.

La configuracion del 27B se compara contra el arbol de antes del trabajo del Qwen4
(``ANTES_QWEN4``, exportado con ``git archive``) en la plataforma CPU (sin placa: lo
que la plataforma CUDA agrega a la configuracion no entra). Los archivos de vllm/
fuera de qwen4_exp e idiotsavant que difieren de ese arbol tienen que estar en
``FUERA_DE_LA_TRAZA`` (no los traza ningun modelo): uno que traza el 27B
(qwen_gdn_linear_attn.py) cambiado movia la huella.
"""

import json
import os
import pathlib
import subprocess
import sys

import pytest

RAIZ = pathlib.Path(__file__).resolve().parents[2]
REFERENCIA = "e7dc66150e^"
ANTES_QWEN4 = "c7123984b6^"
MODELO_27B = pathlib.Path(
    "/home/usuario/Proyectos/models-cache/qwen3.8_27b_idiotSavant_sm_86")
# Cambiados por el Qwen4 fuera de su codigo, y por que no mueven la huella del 27B.
FUERA_DE_LA_TRAZA = {
    "vllm/envs.py": "las VLLM_Q4_* apagadas no entran (compile_factors)",
    "vllm/model_executor/layers/quantization/utils/marlin_utils.py":
        "get_marlin_input_dtype corre al crear los pesos, no en el forward",
    "vllm/renderers/qwen4.py": "render nativo del chat del Qwen4 (API, archivo nuevo)",
    "vllm/renderers/registry.py": "registro del render qwen4 (API)",
    "vllm/tokenizers/registry.py": "registro del modo de tokenizer qwen4 (API)",
    "vllm/config/model.py": "tokenizer_mode qwen4 solo para las arquitecturas del "
        "Qwen4; la configuracion del 27B se compara aca",
    "vllm/model_executor/models/config.py":
        "solo la clase de config del Qwen4; la configuracion del 27B se compara aca",
    "vllm/v1/worker/gpu/spec_decode/dflash/speculator.py":
        "el proponente de DFlash: ninguna clase con support_torch_compile y ningun "
        "modelo compilado lo importa; traced_files son el forward compilado y lo que "
        "Dynamo inlinea (compilation/decorators.py), y este archivo solo llama a "
        "esos modulos; los ganchos de VLLM_Q4_DIAG_HUELLAS no hacen nada apagada",
    "vllm/v1/worker/gpu/spec_decode/dflash2/speculator.py":
        "el proponente de DFlash2, igual que el de DFlash: llama a la cabeza y al "
        "CandidateSelector compilados (qwen3_dflash2.py, ese si se traza y no se "
        "toca), no lo traza nadie; los ganchos no hacen nada apagada; load_model "
        "llama a borrador_w8_q4 solo si la arquitectura es Qwen4",
    "vllm/v1/worker/gpu/model_runner.py":
        "el runner no se compila (los bloques de VLLM_Q4_VERIF_VOLCAR y de "
        "VLLM_Q4_CAPTURA_TAPS van en sample, "
        "fuera del grafo)",
    "vllm/entrypoints/openai/completion/protocol.py": "la API, no el modelo",
    "vllm/v1/attention/backends/short_conv_attn.py":
        "metadatos de la PLE del Qwen4 (DECISIONES 52), fuera del grafo; el 27B no "
        "tiene PLE",
    "vllm/v1/core/sched/scheduler.py":
        "el planificador no se traza; la rama [Q4-PREFIJO] (DECISIONES 53) solo con "
        "VLLM_Q4_PREFIJO=1; planificador_q4.instalar (PN115 por grupo de KV y "
        "PN172) no hace nada si la arquitectura no es Qwen4",
    "vllm/config/vllm.py":
        "P66: es_qwen4.p66_pedidos devuelve el mismo 4 si la arquitectura no es "
        "Qwen4; la configuracion del 27B se compara aca",
    "vllm/sampling_params.py":
        "PN147: es_qwen4.validar_spec_decode hace la misma llamada si la "
        "arquitectura no es Qwen4 (min_p se anula como antes); la API, no el modelo",
    "vllm/v1/worker/gpu/model_states/mamba_hybrid.py":
        "estado del runner, no se compila; PN122 (v2_fijar_slots) solo con "
        "arquitectura Qwen4, resuelta al iniciar: el 27B, el camino de antes",
    "vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py":
        "muestreo de rechazo V2: kernels Triton fuera de la traza; sin NaN, misma "
        "salida; guarda de lectura fuera de rango en el ultimo pedido",
    "vllm/v1/core/kv_cache_manager.py":
        "el gestor de KV no se traza; el tope [Q4-PREFIJO] (DECISIONES 53) solo con "
        "VLLM_Q4_PREFIJO=1",
    "vllm/model_executor/layers/fused_moe/moe_align_block_size.py":
        "solo comentario (aviso del orden por atomicAdd); el 27B es denso y no lo usa",
    # Analizadores qwen4 de llamadas y de razonamiento, copiados de vLLM main
    # 3d9b063e66 (archivos nuevos y su registro): la API, no el modelo.
    "vllm/parser/qwen4.py": "analizador de la API (archivo nuevo de upstream)",
    "vllm/tool_parsers/qwen4_engine_tool_parser.py": "analizador de la API (nuevo)",
    "vllm/reasoning/qwen4_engine_reasoning_parser.py": "analizador de la API (nuevo)",
    "vllm/parser/engine/registered_adapters.py": "registro de analizadores (API)",
    "vllm/tool_parsers/__init__.py": "registro de analizadores (API)",
    "vllm/reasoning/__init__.py": "registro de analizadores (API)",
}
# VllmConfig.compute_hash del 27B en CPU (max_model_len 8192, TP 1), 2026-12-07.
CONFIG_27B = "c85e7cd92b"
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


_CONFIG = r"""
import json, sys
from vllm.engine.arg_utils import EngineArgs
vc = EngineArgs(model=sys.argv[1], tensor_parallel_size=1,
                max_model_len=8192).create_engine_config()
cc = vc.compilation_config
print("JSON " + json.dumps({
    "vllm_config": vc.compute_hash(), "model": vc.model_config.compute_hash(),
    "compilation": cc.compute_hash(), "splitting_ops": sorted(cc.splitting_ops or []),
    "attention_ops": sorted(getattr(type(cc), "_attention_ops", []) or [])}))
"""


def _config(raiz: pathlib.Path) -> dict:
    entorno = {"PATH": "/usr/bin:/bin", "HOME": os.environ.get("HOME", "/tmp"),
               "CUDA_VISIBLE_DEVICES": "", "VLLM_TARGET_DEVICE": "cpu",
               "PYTHONPATH": str(raiz)}
    r = subprocess.run([sys.executable, "-c", _CONFIG, str(MODELO_27B)], env=entorno,
                       cwd="/", check=True, capture_output=True, text=True)
    linea = next(x for x in r.stdout.splitlines() if x.startswith("JSON "))
    return json.loads(linea[5:])


def test_archivos_compartidos_cambiados_fuera_de_la_traza():
    r = subprocess.run(
        ["git", "-C", str(RAIZ), "diff", "--name-only", ANTES_QWEN4, "--", "vllm/",
         ":!vllm/models/qwen4_exp", ":!vllm/idiotsavant"],
        check=True, capture_output=True, text=True)
    sin_anotar = sorted(set(r.stdout.split()) - set(FUERA_DE_LA_TRAZA))
    assert not sin_anotar, (
        f"cambiados fuera del Qwen4 sin anotar: {sin_anotar}"
        " (si el 27B los traza, mueven la huella: el cambio va en una subclase del "
        "Qwen4)")


@pytest.mark.skipif(not (MODELO_27B / "config.json").is_file(),
                    reason="sin el config del 27B")
def test_configuracion_del_27b_igual_a_la_de_antes_del_qwen4(tmp_path):
    antes = tmp_path / "antes"
    antes.mkdir()
    arch = subprocess.run(["git", "-C", str(RAIZ), "archive", ANTES_QWEN4, "vllm"],
                          check=True, capture_output=True).stdout
    subprocess.run(["tar", "-x", "-C", str(antes)], input=arch, check=True)
    for so in (RAIZ / "vllm").glob("*.so"):
        (antes / "vllm" / so.name).symlink_to(so)
    ahora, previa = _config(RAIZ), _config(antes)
    assert ahora == previa
    assert ahora["vllm_config"] == CONFIG_27B
