#!/bin/bash
# Corre en CPU, dentro de la imagen del fork (sin --gpus ni red), las pruebas de prompt_logprobs
# por memoria libre: tests/idiotsavant/test_prompt_logprobs.py (kernels Triton en el interprete)
# y la del scheduler que termina con error un pedido de failed_req_ids. Monta sobre el paquete
# instalado solo los archivos que cambian. create_scheduler() lee el config.json de
# facebook/opt-125m: sin red, se arma una cache de HF con solo ese archivo (no hay pesos ni
# tokenizer; el scheduler no los usa).
R=$(cd "$(dirname "$0")/../.." && pwd)
SITE=/usr/local/lib/python3.12/dist-packages/vllm
OPT='{"architectures": ["OPTForCausalLM"], "model_type": "opt", "activation_function": "relu",
 "bos_token_id": 2, "eos_token_id": 2, "pad_token_id": 1, "do_layer_norm_before": true,
 "ffn_dim": 3072, "hidden_size": 768, "word_embed_proj_dim": 768, "num_attention_heads": 12,
 "num_hidden_layers": 12, "max_position_embeddings": 2048, "vocab_size": 50272,
 "torch_dtype": "float16"}'
SNAP=/tmp/hf/hub/models--facebook--opt-125m
docker run --rm --name loopw-pl-test-$$ --network none \
  -e CUDA_VISIBLE_DEVICES= -e VLLM_TARGET_DEVICE=cpu -e TRITON_INTERPRET=1 \
  -e HF_HOME=/tmp/hf -e HF_HUB_OFFLINE=1 \
  -v $R/vllm/v1/worker/gpu/sample/prompt_logprob.py:$SITE/v1/worker/gpu/sample/prompt_logprob.py:ro \
  -v $R/vllm/v1/outputs.py:$SITE/v1/outputs.py:ro \
  -v $R/vllm/v1/core/sched/scheduler.py:$SITE/v1/core/sched/scheduler.py:ro \
  -v $R/tests:/ws/tests:ro -w /ws \
  --entrypoint bash ghcr.io/blairq/vllm-idiotsavant:v0.29.0-idiotsavant.1 \
  -c "mkdir -p $SNAP/refs $SNAP/snapshots/0 && echo -n 0 > $SNAP/refs/main \
      && echo '$OPT' > $SNAP/snapshots/0/config.json \
      && python3 -m pytest -q -p no:cacheprovider --noconftest \
      tests/idiotsavant/test_prompt_logprobs.py \
      'tests/v1/core/test_scheduler.py::test_worker_failed_request_finishes_only_that_request' $*"
