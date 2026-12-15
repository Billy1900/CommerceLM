#!/bin/bash
# Train one SFT adapter and evaluate it (greedy) on the 500-task evaluation set and the 200 smoke tasks.
# Usage: TAG=sft_v5 NAME=mpf-sft-v5 GPU=2 PORT=8312 bash pipeline_sft_eval.sh
cd ~/shop_RL/CommerceLM; source ../venv-vllm/bin/activate
export HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO
log(){ echo "[$(date "+%F %T")] $*" >> ~/shop_RL/pipeline.log; }
CK=$PWD/checkpoints/qwen3-4b_mpf_$TAG
CUDA_VISIBLE_DEVICES=$GPU python training/sft_lora.py --config configs/sft/qwen3-4b_mpf_$TAG.json > ~/shop_RL/train_$TAG.out 2>&1
log "$TAG training exit $?"
[ -d $CK/final ] || { log "$TAG: no adapter, stopping"; exit 1; }
GPU=$GPU PORT=$PORT nohup bash scripts/gpu02/serve_qwen3_4b_lora.sh $NAME=$CK/final > ~/shop_RL/serve_$TAG.log 2>&1 < /dev/null &
SP=$!
until curl -sf -m 5 127.0.0.1:$PORT/v1/models > /dev/null; do sleep 10; kill -0 $SP 2>/dev/null || { log "$TAG server died"; exit 1; }; done
for C in eval_v1_qwen3-4b_${TAG}_greedy qwen3-4b_${TAG}_greedy eval_v2_qwen3-4b_${TAG}_greedy; do
  [ -f configs/mpf/$C.json ] || continue
  python -m evaluation.run_mpf_agent --config configs/mpf/$C.json > results/$C.log 2>&1; log "$TAG eval $C exit $?"
done
pkill -P $SP; kill $SP; sleep 3; kill $(pgrep -u $USER -f "[v]llm serve.*--port $PORT") 2>/dev/null
log "${TAG}_DONE"
