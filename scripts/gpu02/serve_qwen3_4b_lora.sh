#!/bin/bash
# Serve Qwen3-4B plus LoRA adapters. Usage: GPU=6 bash serve_qwen3_4b_lora.sh name=path [name=path ...]
# The base model stays available as Qwen/Qwen3-4B; each adapter is selected by its name as `model`.
source ~/shop_RL/venv-vllm/bin/activate
export VLLM_USE_FLASHINFER_SAMPLER=0 USE_HUB_KERNELS=NO VLLM_ALLOW_RUNTIME_LORA_UPDATING=True
export CUDA_VISIBLE_DEVICES=${GPU:-2} OMP_NUM_THREADS=4 RAYON_NUM_THREADS=1
exec vllm serve Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c \
  --served-model-name Qwen/Qwen3-4B qwen3-4b --port ${PORT:-8311} --host 127.0.0.1 \
  --dtype bfloat16 --max-model-len 32768 --gpu-memory-utilization ${MEM:-0.5} --seed 0 \
  --enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3 \
  --enable-lora --max-lora-rank 64 --lora-modules "$@"
