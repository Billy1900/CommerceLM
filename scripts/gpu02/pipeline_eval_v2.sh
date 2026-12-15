#!/bin/bash
# Evaluate the four adapters once on the second held-out set (data/tasks/mpf_eval_v2). Waits for an idle GPU.
cd ~/shop_RL/CommerceLM; source ../venv-vllm/bin/activate
export HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO
log(){ echo "[$(date "+%F %T")] $*" >> ~/shop_RL/pipeline.log; }
free_gpu(){ nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2 < 1000 {print $1}' | head -n 1; }
while :; do g=$(free_gpu); [ "$(ls ~/shop_RL/locks | wc -l)" -lt 2 ] && [ -n "$g" ] && sleep 45 && [ "$(free_gpu)" = "$g" ] && mkdir ~/shop_RL/locks/gpu$g 2>/dev/null && break; sleep 200; done
log "eval v2 starts on GPU $g"
CK=$PWD/checkpoints; ADS=""
for t in sft_v4 sft_v6 distill_v1 distill_v2; do ADS="$ADS mpf-${t//_/-}=$CK/qwen3-4b_mpf_$t/final"; done
GPU=$g PORT=8316 nohup bash scripts/gpu02/serve_qwen3_4b_lora.sh $ADS > ~/shop_RL/serve_eval_v2.log 2>&1 < /dev/null &
SP=$!
until curl -sf -m 5 127.0.0.1:8316/v1/models > /dev/null; do sleep 10; kill -0 $SP 2>/dev/null || { log "eval v2 server died"; rmdir ~/shop_RL/locks/gpu$g; exit 1; }; done
mkdir -p results/mpf_eval_v2
for t in distill_v2 sft_v6 distill_v1 sft_v4; do
  python -m evaluation.run_mpf_agent --config configs/mpf/eval_v2_qwen3-4b_${t}_greedy.json > results/mpf_eval_v2/$t.log 2>&1; log "eval v2 $t exit $?"
done
pkill -P $SP; kill $SP; sleep 3; kill $(pgrep -u $USER -f "[v]llm serve.*--port 8316") 2>/dev/null
rmdir ~/shop_RL/locks/gpu$g
log "EVAL_V2_DONE"
