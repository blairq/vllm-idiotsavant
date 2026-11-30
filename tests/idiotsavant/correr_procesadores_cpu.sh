#!/bin/bash
# Corre en CPU, en la imagen del fork y sin red, los tests de los procesadores de logits en arbol que haya en
# este arbol (logprobs, min_tokens y bad_words): el codigo Python de los kernels, sin compilar. Los argumentos
# van a pytest; DOCKER_ARGS, a docker run (por ejemplo, "--cpus 4").
R=$(cd "$(dirname "$0")/../.." && pwd)
docker run --rm ${DOCKER_ARGS:-} --network none -e CUDA_VISIBLE_DEVICES= -e VLLM_TARGET_DEVICE=cpu \
  -v "$R/vllm:/src/vllm:ro" -v "$R/tests/idiotsavant:/ws/tests/idiotsavant:ro" -w /ws --entrypoint bash \
  ghcr.io/blairq/vllm-idiotsavant:v0.29.0-idiotsavant.1 \
  -c 'cp -a /src/vllm/. /usr/local/lib/python3.12/dist-packages/vllm/
      F=$(ls tests/idiotsavant/test_{logprobs,min_tokens,bad_words}_arbol.py \
        tests/idiotsavant/test_procesadores_juntos.py 2>/dev/null)
      nice -n 19 python3 -m pytest -q -p no:cacheprovider --noconftest $F "$@"' _ "$@"
