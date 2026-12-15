#!/bin/bash
# Evaluate finished adapters whose evaluation did not run (for example the server could not start because
# another job took the GPU). Arguments: TAG:NAME:PORT ... One at a time, each on an idle GPU; my jobs hold
# at most two GPUs (lock directories in ~/shop_RL/locks). Retries a tag whose server dies.
cd ~/shop_RL/CommerceLM; source ../venv-vllm/bin/activate
export HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO
log(){ echo "[$(date "+%F %T")] $*" >> ~/shop_RL/pipeline.log; }
free_gpu(){ nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2 < 1000 {print $1}' | head -n 1; }
for spec in "$@"; do
  IFS=: read TAG NAME PORT <<< "$spec"
  [ -d checkpoints/qwen3-4b_mpf_$TAG/final ] || { log "eval-only $TAG: no adapter"; continue; }
  for attempt in 1 2 3 4 5 6; do
    while :; do g=$(free_gpu); [ "$(ls ~/shop_RL/locks | wc -l)" -lt 2 ] && [ -n "$g" ] && sleep 45 && [ "$(free_gpu)" = "$g" ] && mkdir ~/shop_RL/locks/gpu$g 2>/dev/null && break; sleep 200; done
    GPU=$g PORT=$PORT nohup bash scripts/gpu02/serve_qwen3_4b_lora.sh $NAME=$PWD/checkpoints/qwen3-4b_mpf_$TAG/final > ~/shop_RL/serve_$TAG.log 2>&1 < /dev/null &
    SP=$!; up=1
    until curl -sf -m 5 127.0.0.1:$PORT/v1/models > /dev/null; do sleep 10; kill -0 $SP 2>/dev/null || { up=0; break; }; done
    if [ $up = 1 ]; then
      for C in eval_v1_qwen3-4b_${TAG}_greedy qwen3-4b_${TAG}_greedy eval_v2_qwen3-4b_${TAG}_greedy; do
        [ -f configs/mpf/$C.json ] || continue
        python -m evaluation.run_mpf_agent --config configs/mpf/$C.json > results/$C.log 2>&1; log "$TAG eval $C exit $?"
      done
      pkill -P $SP; kill $SP; sleep 3; kill $(pgrep -u $USER -f "[v]llm serve.*--port $PORT") 2>/dev/null
    fi
    rmdir ~/shop_RL/locks/gpu$g
    [ $up = 1 ] && { log "${TAG}_EVAL_DONE"; break; }
    log "eval-only $TAG: server died on GPU $g (attempt $attempt)"; sleep 120
  done
done
log "EVAL_ONLY_DONE"
