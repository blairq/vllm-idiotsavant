"""Compila el Marlin propio del Qwen4 (marlin_q4) como extension aparte.

Es una COPIA del Marlin denso de vLLM (csrc/libtorch_stable/quantization/marlin, el
mismo fuente que el _C precompilado) con tres cambios, todos del lado del host:

* op propio ``torch.ops.idiotsavant_marlin_q4.marlin_gemm_q4`` = la firma de
  ``marlin_gemm`` mas cuatro enteros: thread_k, thread_n, bloques y etapas
  (-1 = lo de siempre: heuristica de vLLM, un bloque por SM, 4 etapas);
* con mas bloques que SM se lanza pidiendo solo la shared que usa el pipeline;
* instancias solo bf16 x uint4b8 x bf16, grupo 128, M <= 16, etapas 3, 4, 6 y 8.

El kernel (marlin_template.h) no se toca. No comparte nada con marlin_s16 (el de la
27B): otro nombre de extension, otro espacio de nombres C++ (marlin_q4) y otra
biblioteca de ops.

    .venv/bin/python vllm/idiotsavant/kernels/marlin_q4/build.py [carpeta]
"""
import glob
import os
import subprocess
import sys
import time

import torch
from torch.utils import cpp_extension

AQUI = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(AQUI, "src")
BUILD = sys.argv[1] if len(sys.argv) > 1 else os.path.join(AQUI, "build")
os.makedirs(BUILD, exist_ok=True)
if not os.environ.get("TORCH_CUDA_ARCH_LIST"):
    if torch.cuda.is_available():
        _maj, _min = torch.cuda.get_device_capability(0)
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{_maj}.{_min}"
    else:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "8.6"
t0 = time.time()
gen = os.path.join(BUILD, "gen")
os.makedirs(gen, exist_ok=True)
# el generador escribe al lado de si mismo: copiar las fuentes a gen/
for f in glob.glob(os.path.join(SRC, "*")):
    if os.path.isfile(f):
        subprocess.check_call(["cp", f, gen])
subprocess.check_call([sys.executable, os.path.join(gen, "generate_kernels.py"), "8.6"])
# Una sola unidad de traduccion (como marlin_s16): las instanciaciones explicitas
# quedan con enlace local en el .o del kernel y el link de la .so no las ve.
kernels = sorted(glob.glob(os.path.join(gen, "sm80_kernel_*.cu")))
with open(os.path.join(gen, "marlin.cu"), "a") as f:
    for k in kernels:
        f.write(f'\n#include "{os.path.basename(k)}"\n')
fuentes = [os.path.join(gen, "marlin.cu")]
print("fuentes:", [os.path.basename(f) for f in fuentes], kernels, flush=True)
banderas = ["-O3", "-std=c++17", "-DTORCH_TARGET_VERSION=0x020c000000000000",
            "-DUSE_CUDA"]
cpp_extension.load(
    name="idiotsavant_marlin_q4",
    sources=fuentes,
    build_directory=BUILD,
    extra_include_paths=[gen, os.path.join(AQUI, "inc")],
    extra_cflags=banderas,
    extra_cuda_cflags=banderas + ["-DMARLIN_NAMESPACE_NAME=marlin_q4",
                                  "-Xcompiler", "-fvisibility=default"],
    is_python_module=False,
    verbose=True,
)
print(f"listo en {time.time() - t0:.0f}s:",
      hasattr(torch.ops.idiotsavant_marlin_q4, "marlin_gemm_q4"))
