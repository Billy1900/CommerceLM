#!/bin/bash
# Self-distillation arm: wait for the voting run, sample SFT v4 on the RL tasks (8 per task, temperature 1),
# keep one verifier-accepted rollout per task, train from the base model on SFT v4 data plus these, evaluate.
cd ~/shop_RL/CommerceLM; source ../venv-vllm/bin/activate
export HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO
log(){ echo "[$(date "+%F %T")] $*" >> ~/shop_RL/pipeline.log; }
G=${GPU:-1}
until grep -q "VOTE_DONE\|VOTE server died" ~/shop_RL/pipeline.log; do sleep 30; done; sleep 20
GPU=$G MEM=0.9 nohup bash scripts/gpu02/serve_qwen3_4b_lora.sh mpf-sft-v4=$PWD/checkpoints/qwen3-4b_mpf_sft_v4/final > ~/shop_RL/serve_distill_sample.log 2>&1 < /dev/null &
SP=$!
until curl -sf -m 5 127.0.0.1:8311/v1/models > /dev/null; do sleep 10; kill -0 $SP 2>/dev/null || { log "distill sampling server died"; exit 1; }; done
python -m training.distill_sample --config configs/rl/distill_v1_sample.json > ~/shop_RL/distill_sample.out 2>&1
log "distill sampling exit $?"
pkill -P $SP; kill $SP; sleep 5; kill $(pgrep -u $USER -f "[v]llm serve.*--port 8311") 2>/dev/null; sleep 20
cat data/sft/mpf_sft_v4/train.jsonl data/sft/mpf_distill_v1/self_train.jsonl > data/sft/mpf_distill_v1/train.jsonl
log "distill train rows $(wc -l < data/sft/mpf_distill_v1/train.jsonl)"
TAG=distill_v1 NAME=mpf-distill-v1 GPU=$G PORT=8311 bash scripts/gpu02/pipeline_sft_eval.sh
