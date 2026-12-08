# ruff: noqa: E402
# %% [markdown]
# # Ajuste LoRA del Qwen4-35B-A3B en Colab (una placa de 96 GB)
#
# Guion autocontenido, por celdas (`# %%`): se pega en un cuaderno de Colab o se
# corre celda por celda. Lo corre el dueño; nada de esta máquina salvo el código público
# de la rama del fork. Sin credenciales escritas: el token de Hugging Face, si hace
# falta, se pide con `getpass`.
#
# Orden: (1) placa, RAM y disco; (2) dependencias; (3) código del fork en un commit
# fijo; (4) base editada por revisión fija, con el sha256 de cada shard; (5) tokenizer
# oficial; (6) dataset por revisión; (7) datos con `ajuste_datos_q4.py` (camino sin
# vLLM, exigiendo los mismos bytes que el camino del servidor); (8) piloto de 20 pasos
# que informa segundos por paso y memoria pico, y para; (9) recién después, el
# entrenamiento con reanudación (el estado en Google Drive: las sesiones se cortan).

# %%
# Parámetros. FORK_COMMIT: el commit de la rama con estas herramientas, una vez
# publicada (claude/qwen4-ajuste); hasta entonces este guion no tiene de dónde sacarlas.
FORK_REPO = "https://github.com/blairq/vllm-idiotsavant.git"
FORK_COMMIT = "COMPLETAR"  # el hash de la rama publicada
BASE_REPO = "yanauto/Qwen4-35B-A3B-Heretic"
BASE_REV = "dbf507377795c4c67242b4b1b5aa64e34f2c9688"
TOK_REPO = "Qwen/Qwen4-35B-A3B"
TOK_REV = "849378c8db0d4537b7c6731738147378729d8920"
DATOS_REPO = "wolfiesch/omp-v3-sft-deepseek-flash"
DATOS_REV = "2882b3ec30069e271eb0734108279a11e91d3b5f"
RAIZ = "/content/ajuste"
ESTADO = "/content/drive/MyDrive/qwen4-ajuste"  # persiste entre sesiones
VERIFICAR_SHA_BASE = True  # unos 114 GB: varios minutos
MIN_PLACA_GIB, MIN_RAM_GIB, MIN_DISCO_GB = 90, 64, 135

# %%
# (1) Placa, RAM y disco.
import json
import os
import pathlib
import shutil
import subprocess
import sys

import torch

assert torch.cuda.is_available(), "no hay placa"
prop = torch.cuda.get_device_properties(0)
placa_gib = prop.total_memory / 2**30
with open("/proc/meminfo") as f:
    ram_gib = int(next(x for x in f if x.startswith("MemTotal")).split()[1]) / 2**20
pathlib.Path(RAIZ).mkdir(parents=True, exist_ok=True)
disco_gb = shutil.disk_usage(RAIZ).free / 1e9
print(f"placa {prop.name}, {placa_gib:.1f} GiB, sm_{prop.major}{prop.minor}; RAM "
      f"{ram_gib:.0f} GiB; disco libre {disco_gb:.0f} GB; torch {torch.__version__}")
subprocess.run(["nvidia-smi"], check=False)
falta = []
if placa_gib < MIN_PLACA_GIB:
    falta.append(f"placa {placa_gib:.0f} < {MIN_PLACA_GIB} GiB")
if ram_gib < MIN_RAM_GIB:
    falta.append(f"RAM {ram_gib:.0f} < {MIN_RAM_GIB} GiB (la tabla PLE son 41 GB)")
if disco_gb < MIN_DISCO_GB:
    falta.append(f"disco {disco_gb:.0f} < {MIN_DISCO_GB} GB (la base son 114 GB)")
if falta:
    raise SystemExit("no alcanza: " + "; ".join(falta))

# %%
# (2) Dependencias: transformers 5.26 (la de las pruebas y la de omp-lora); peft NO
# hace falta (la LoRA es la del fork y guarda en formato peft).
# Versiones de las pruebas de CPU de la rama; tiktoken lo pide el tokenizer oficial.
# flash-linear-attention 0.6.1 es la de las corridas validadas de omp-lora (docs de
# omp-lora, tools/box_setup.sh:34-35): sin ella la regla delta del GDN va por el camino
# de torch, mucho más lento. La fila "modelo" del entrenamiento dice cuál quedó (GDN fla
# o torch). Si no instala o falla en esta placa, USAR_FLA = False y comparar el piloto.
USAR_FLA = True
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.26.0",
                "tokenizers==0.23.3", "tiktoken==0.14.0", "safetensors==0.8.0",
                "huggingface_hub==2.6.0", "numpy"]
               + (["flash-linear-attention==0.6.1"] if USAR_FLA else []), check=True)

# %%
# (3) Código del fork, solo tools/idiotsavant/qwen4_looped, en el commit fijo.
assert FORK_COMMIT != "COMPLETAR", "poné el commit de la rama publicada"
FORK = pathlib.Path(RAIZ) / "fork"
if not FORK.exists():
    subprocess.run(["git", "clone", "--filter=blob:none", "--no-checkout", FORK_REPO,
                    str(FORK)], check=True)
    subprocess.run(["git", "-C", str(FORK), "sparse-checkout", "set",
                    "tools/idiotsavant/qwen4_looped"], check=True)
subprocess.run(["git", "-C", str(FORK), "checkout", "-q", FORK_COMMIT], check=True)
HERR = FORK / "tools/idiotsavant/qwen4_looped"
for n in ("ajuste_datos_q4.py", "entrenar_ajuste_q4.py", "adaptador_q4.py",
          "topk_q4.py", "fusionar_ajuste_q4.py", "candado_gpu.py",
          "colab/esperado_datos.json", "colab/esperado_base.json"):
    assert (HERR / n).is_file(), n

# %%
# (4) Base editada: el repo público de la edición, en su revisión fija. Trae los 33
# shards bf16 (los 1-14, 29 y 30 son iguales a los del oficial; la tabla PLE está en
# los 1-10). Es la misma base que datos/q4-base de la receta, más esos shards.
import getpass
import hashlib

from huggingface_hub import hf_hub_download, snapshot_download

token = os.environ.get("HF_TOKEN") or None


def pedir_token():
    global token
    if token is None:
        token = getpass.getpass("token de Hugging Face (vacío si no hace falta): ") \
            or None
    return token


BASE = pathlib.Path(RAIZ) / "base"
esperado_base = json.loads((HERR / "colab/esperado_base.json").read_text())
assert esperado_base["revision"] == BASE_REV
try:
    snapshot_download(BASE_REPO, revision=BASE_REV, local_dir=str(BASE), token=token,
                      allow_patterns=["model-*.safetensors",
                                      "model.safetensors.index.json", "config.json",
                                      "generation_config.json", "configuration.json"])
except Exception as e:  # repo con acceso restringido: pedir el token y reintentar
    print(f"sin token: {type(e).__name__}")
    snapshot_download(BASE_REPO, revision=BASE_REV, local_dir=str(BASE),
                      token=pedir_token(),
                      allow_patterns=["model-*.safetensors",
                                      "model.safetensors.index.json", "config.json",
                                      "generation_config.json", "configuration.json"])


def sha(ruta):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


for nombre, e in sorted(esperado_base["shards"].items()):
    p = BASE / nombre
    assert p.stat().st_size == e["bytes"], f"{nombre}: tamaño"
    if VERIFICAR_SHA_BASE:
        assert sha(p) == e["sha256"], f"{nombre}: sha256 distinto"
print(f"base ok: {len(esperado_base['shards'])} shards "
      f"({'con' if VERIFICAR_SHA_BASE else 'sin'} sha256)")

# %%
# (5) Tokenizer oficial (para la plantilla y la máscara), con sus sha256.
esperado_datos = json.loads((HERR / "colab/esperado_datos.json").read_text())
TOK = pathlib.Path(RAIZ) / "tok"
for n in ("tokenization_qwen4.py", "encoding_qwen4.py", "qwen4_detector.py",
          "tiktoken.model", "tokenizer_config.json"):
    hf_hub_download(TOK_REPO, n, revision=TOK_REV, local_dir=str(TOK), token=token)
for n, s in esperado_datos["tokenizer"].items():
    assert sha(TOK / n) == s, f"tokenizer {n}: sha256 distinto"

# %%
# (6) Dataset por revisión, con sus sha256.
DSET = pathlib.Path(RAIZ) / "dataset"
for n in ("train.jsonl", "validation.jsonl"):
    hf_hub_download(DATOS_REPO, n, revision=DATOS_REV, repo_type="dataset",
                    local_dir=str(DSET), token=token)
for parte, e in esperado_datos["entradas"].items():
    assert sha(DSET / e["archivo"]) == e["sha256"], f"{parte}: sha256 distinto"

# %%
# (7) ids y máscara. Camino sin vLLM; --igual-que exige los bytes del camino del
# servidor (esperado_datos.json): si algo difiere, corta.
DATOS = pathlib.Path(RAIZ) / "datos"
o = esperado_datos["opciones"]
subprocess.run([sys.executable, str(HERR / "ajuste_datos_q4.py"),
                "--entrenamiento", str(DSET / "train.jsonl"),
                "--validacion", str(DSET / "validation.jsonl"),
                "--salida", str(DATOS), "--tokenizer", str(TOK),
                "--excluir-maestros", o["excluir_maestros"],
                "--largo-max", str(o["largo_max"]), "--recorte", o["recorte"],
                "--cierre-pensamiento", o["cierre_pensamiento"],
                "--esfuerzo", o["esfuerzo"], "--camino", "codificador",
                "--igual-que", str(HERR / "colab/esperado_datos.json")], check=True)

# %%
# (8) Piloto: 20 pasos, sin estado que valga para la corrida larga (otra carpeta).
# Mirar en las filas: s/paso, tok/s, "placa pico" y "reservada" (si pasan de ~90 GiB
# no hay margen), RSS (la tabla PLE en la RAM) y que la pérdida sea finita.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
ENTRENAR = [sys.executable, str(HERR / "entrenar_ajuste_q4.py"), "--modo", "una-placa",
            "--base", str(BASE), "--base-nombre", f"{BASE_REPO}@{BASE_REV}",
            "--datos", str(DATOS)]
PILOTO = pathlib.Path(RAIZ) / "piloto"
r = subprocess.run(ENTRENAR + ["--salida", str(PILOTO), "--pasos", "20",
                               "--guardar-cada", "0", "--validar-ventanas", "4"],
                   check=False, capture_output=True, text=True)
filas = [x for x in r.stdout.splitlines() if x.startswith("fila ")]
print("\n".join(filas))
print(r.stderr[-4000:])
assert r.returncode == 0, "el piloto falló: no seguir"
print("PILOTO TERMINADO: revisar s/paso y la memoria pico antes de la celda 9.")

# %%
# (9) Entrenamiento: 1 época (378 pasos de 4 ventanas), estado cada 10 pasos en Drive,
# validación cada 50 pasos sobre 16 ventanas y al final sobre las 72. Si la sesión se
# corta, volver a correr (2), (3) y esta celda: sigue desde el último estado.
# --tiempo-max-min deja margen para guardar antes del corte de la sesión.
from google.colab import drive

drive.mount("/content/drive")
SALIDA = pathlib.Path(RAIZ) / "corrida"
subprocess.run(ENTRENAR + ["--salida", str(SALIDA), "--estado", f"{ESTADO}/estado",
                           "--epocas", "1", "--guardar-cada", "10",
                           "--validar-cada", "50", "--validar-ventanas", "16",
                           "--tiempo-max-min", "600"], check=True)
shutil.copytree(SALIDA / "adaptador", f"{ESTADO}/adaptador", dirs_exist_ok=True)
shutil.copy(SALIDA / "metricas.jsonl", f"{ESTADO}/metricas.jsonl")
print(f"adaptador en {ESTADO}/adaptador")
