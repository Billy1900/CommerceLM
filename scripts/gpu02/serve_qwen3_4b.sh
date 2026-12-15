#!/bin/bash
# Serve Qwen3-4B with vLLM on one GPU. NOT YET RUN: written from the model card, to be checked on gpu02.
# Usage: GPU=3 PORT=8000 bash scripts/gpu02/serve_qwen3_4b.sh
# Before running: `nvidia-smi` and pick a free GPU (the server is shared).
set -euo pipefail
GPU=${GPU:?set GPU to a free GPU index}
PORT=${PORT:-8000}
export CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=4
# Flags to confirm with `vllm serve --help` for the installed version:
#   --reasoning-parser : the model card (vllm>=0.8.5) says "--enable-reasoning --reasoning-parser deepseek_r1";
#                        later releases dropped --enable-reasoning and added a qwen3 parser.
#   tool calling       : needed by the MPF runner only (ShoppingBench uses its own text protocol).
exec vllm serve Qwen/Qwen3-4B \
  --revision "${QWEN_REVISION:?pin the Hugging Face commit hash and record it in the report}" \
  --served-model-name Qwen/Qwen3-4B qwen3-4b \
  --port "$PORT" --dtype bfloat16 --max-model-len 32768 --gpu-memory-utilization 0.85 \
  --seed 0 --enable-auto-tool-choice --tool-call-parser hermes \
  ${REASONING_FLAGS:---reasoning-parser qwen3}
