#!/bin/bash
# Self-distillation from SFT v6: sample v6 on the RL tasks on two GPUs (8 per task, temperature 1), keep one
# verifier-accepted rollout per task (its failed first rankings masked from the loss), train from the base
# model on SFT v6 data plus these, evaluate. Usage: GPUS="1 2" bash pipeline_distill_v2.sh
cd ~/shop_RL/CommerceLM; source ../venv-vllm/bin/activate
export HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO
log(){ echo "[$(date "+%F %T")] $*" >> ~/shop_RL/pipeline.log; }
set -- ${GPUS:-1 2}; N=$#; i=0; SPS=""; JOBS=""
for g in "$@"; do
  port=$((8311 + i))
  GPU=$g PORT=$port MEM=0.9 nohup bash scripts/gpu02/serve_qwen3_4b_lora.sh mpf-sft-v6=$PWD/checkpoints/qwen3-4b_mpf_sft_v6/final > ~/shop_RL/serve_distill2_$i.log 2>&1 < /dev/null &
  SPS="$SPS $!"; i=$((i + 1))
done
for i in $(seq 0 $((N - 1))); do
  port=$((8311 + i))
  until curl -sf -m 5 127.0.0.1:$port/v1/models > /dev/null; do sleep 10; done
  python -m training.distill_sample --config configs/rl/distill_v2_sample.json --shard $i/$N --base-url http://127.0.0.1:$port/v1 > ~/shop_RL/distill2_sample_$i.out 2>&1 &
  JOBS="$JOBS $!"
done
wait $JOBS; log "distill v2 sampling done"
for sp in $SPS; do pkill -P $sp; kill $sp; done; sleep 5
for i in $(seq 0 $((N - 1))); do kill $(pgrep -u $USER -f "[v]llm serve.*--port $((8311 + i))") 2>/dev/null; done; sleep 20
cat data/sft/mpf_sft_v6/train.jsonl data/sft/mpf_distill_v2/self_train_*.jsonl > data/sft/mpf_distill_v2/train.jsonl
log "distill v2 train rows $(wc -l < data/sft/mpf_distill_v2/train.jsonl)"
TAG=distill_v2 NAME=mpf-distill-v2 GPU=$1 PORT=8311 bash scripts/gpu02/pipeline_sft_eval.sh
