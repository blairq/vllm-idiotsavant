#!/usr/bin/env bash
# Levanta el Qwen4 servido para las pruebas (PLAN: "Cómo se prueba").
#
#   servir_q4.sh [base | mtp1..mtp9 | dflash] [argumentos extra de vllm serve]
#
# Un pedido por vez, TP=2, tabla PLE en RAM fijada, 131.072 tokens de contexto.
# Las cachés de compilación (~/.cache/vllm, ~/.triton, ~/.cache/flashinfer) quedan en
# el disco entre arranques: el segundo arranque con la misma config no recompila.
set -euo pipefail
R=$(cd "$(dirname "$0")/../../.." && pwd)
D=${DATOS:-$(dirname "$R")/datos}
modo=${1:-base}
[ $# -gt 0 ] && shift
# MODELO: otro checkpoint para base (pruebas_q4/perfil_q4 --a8 lo ponen en q4-w4r).
# AGENTE=1: como para un agente (chat con tools): los analizadores qwen4 de vLLM main.
# Sin plantilla Jinja: el render del chat es el nativo (vllm/renderers/qwen4.py, modo
# de tokenizer qwen4 por la arquitectura). Apagado por defecto: la bateria de
# velocidad no cambia.
agente=()
[ "${AGENTE:-0}" = 1 ] && agente=(--enable-auto-tool-choice --tool-call-parser qwen4
  --reasoning-parser qwen4)
# PREFIJO=1: cache de prefijos por la rejilla de 2048 (DECISIONES 58): bloque de 4096
# (multiplo de --max-num-batched-tokens: los trozos del prefill quedan donde estaban) y
# VLLM_Q4_PREFIJO=1 (solo se guarda el prompt; el planificador valida al arrancar).
# Apagado por defecto: sin cache de prefijos, como siempre.
cache=(--no-enable-prefix-caching)
if [ "${PREFIJO:-0}" = 1 ]; then
  cache=(--enable-prefix-caching --block-size 4096)
  export VLLM_Q4_PREFIJO=1
fi
modelo=${MODELO:-$D/q4-w4}
spec=()
case $modo in
  base) ;;
  mtp[1-9])
    modelo=$D/q4-w4-mtp
    spec=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${modo#mtp}}")
    ;;
  dflash)
    # BORRADOR_MUESTREO=probabilistic: el borrador sortea de su distribucion (y la
    # verificacion usa sus logits) en vez del argmax; lo pide --borrador-filtros.
    # Sin la variable, el spec de siempre.
    muestreo=""
    [ -n "${BORRADOR_MUESTREO:-}" ] && muestreo=",\"draft_sample_method\":\"$BORRADOR_MUESTREO\""
    spec=(--speculative-config "{\"method\":\"dflash\",\"model\":\"${BORRADOR:-/home/usuario/Proyectos/hf/qwen4-35b-a3b-idiotsavant/dflash2}\",\"num_speculative_tokens\":${Q4_NUM_SPEC_TOKENS:-7},\"rejection_sample_method\":\"block\"$muestreo}")
    ;;
  *) echo "modo: base | mtpN | dflash" >&2; exit 2 ;;
esac
# El .venv es el del arbol principal (los worktrees no tienen) y el vllm, el de este
# arbol: PYTHONPATH le gana al editable del .venv. La linea de abajo la lee
# llaves_q4.revisar_vllm_servidor (MAL y corta si es de otro arbol).
# SIN_VENV=1 (el engine en contenedor, servir_candidata_q4.py): python, vllm y nvcc
# son los de la imagen; el vllm sigue siendo el de este arbol, por PYTHONPATH.
if [ "${SIN_VENV:-0}" != 1 ]; then
  P=$(cd "$(git -C "$R" rev-parse --git-common-dir)/.." && pwd)
  export PATH=$P/.venv/bin:/usr/local/cuda-12.8/bin:$PATH
fi
export PYTHONPATH="$R${PYTHONPATH:+:$PYTHONPATH}"
echo "servir_q4: vllm de $(python3 -c 'import os, vllm; print(os.path.dirname(os.path.realpath(vllm.__file__)))') (lanzado desde $R)"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Cachés fijas en el disco (si algún día va en contenedor, se montan estas mismas):
# torch.compile y grafos de vLLM, kernels Triton, JIT de FlashInfer.
export VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-$HOME/.cache/vllm}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$HOME/.triton/cache}
# TOKENIZADOR: otra carpeta con los mismos archivos (el repo HF: su raiz).
exec vllm serve "$modelo" --tokenizer "${TOKENIZADOR:-$D/q4-tok-oficial}" --trust-remote-code \
  --served-model-name q4 --port "${PUERTO:-8010}" --tensor-parallel-size 2 \
  --max-model-len "${MAX_LEN:-131072}" --max-num-batched-tokens 2048 --max-num-seqs 1 \
  --gpu-memory-utilization 0.96 "${cache[@]}" \
  --hf-overrides '{"text_config":{"ple_en_ram":true}}' "${spec[@]}" "${agente[@]}" "$@"
