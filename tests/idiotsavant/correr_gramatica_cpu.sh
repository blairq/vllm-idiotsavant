#!/bin/bash
# Corre en CPU, en la imagen del fork y sin red, test_gramatica_arbol.py. create_scheduler() lee el config.json
# de facebook/opt-125m: se arma una cache de HF con solo ese archivo. Los argumentos van a pytest; DOCKER_ARGS,
# a docker run (por ejemplo, "--cpus 4").
R=$(cd "$(dirname "$0")/../.." && pwd)
OPT='{"architectures": ["OPTForCausalLM"], "model_type": "opt", "activation_function": "relu",
 "bos_token_id": 2, "eos_token_id": 2, "pad_token_id": 1, "do_layer_norm_before": true,
 "ffn_dim": 3072, "hidden_size": 768, "word_embed_proj_dim": 768, "num_attention_heads": 12,
 "num_hidden_layers": 12, "max_position_embeddings": 2048, "vocab_size": 50272,
 "torch_dtype": "float16"}'
SNAP=/tmp/hf/hub/models--facebook--opt-125m
docker run --rm ${DOCKER_ARGS:-} --network none -e CUDA_VISIBLE_DEVICES= -e VLLM_TARGET_DEVICE=cpu \
  -e HF_HOME=/tmp/hf -e HF_HUB_OFFLINE=1 -e OPT="$OPT" -v "$R/vllm:/src/vllm:ro" -v "$R/tests:/ws/tests:ro" \
  -w /ws --entrypoint bash ghcr.io/blairq/vllm-idiotsavant:v0.29.0-idiotsavant.1 \
  -c 'cp -a /src/vllm/. /usr/local/lib/python3.12/dist-packages/vllm/ \
      && mkdir -p '$SNAP'/refs '$SNAP'/snapshots/0 && echo -n 0 > '$SNAP'/refs/main \
      && echo "$OPT" > '$SNAP'/snapshots/0/config.json \
      && nice -n 19 python3 -m pytest -q -p no:cacheprovider --noconftest \
      tests/idiotsavant/test_gramatica_arbol.py "$@"' _ "$@"
