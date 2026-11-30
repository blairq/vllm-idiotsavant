#!/bin/bash
# Corre en CPU, en la imagen del fork y sin red, test_presupuesto_arbol.py: el codigo Python de los kernels de
# Triton de este arbol, sin compilar. Los argumentos van a pytest; DOCKER_ARGS, a docker run (por ejemplo,
# "--cpus 4"). Para correr los mismos casos con los kernels compilados: PRESUPUESTO_GPU=1 (ver el test).
R=$(cd "$(dirname "$0")/../.." && pwd)
docker run --rm ${DOCKER_ARGS:-} --network none -e CUDA_VISIBLE_DEVICES= -e VLLM_TARGET_DEVICE=cpu \
  -v "$R/vllm:/src/vllm:ro" -v "$R/tests/idiotsavant:/ws/tests/idiotsavant:ro" -w /ws --entrypoint bash \
  ghcr.io/blairq/vllm-idiotsavant:v0.29.0-idiotsavant.1 \
  -c 'cp -a /src/vllm/. /usr/local/lib/python3.12/dist-packages/vllm/ \
      && nice -n 19 python3 -m pytest -q -p no:cacheprovider --noconftest \
      tests/idiotsavant/test_presupuesto_arbol.py "$@"' _ "$@"
