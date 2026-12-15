#!/bin/bash
# A lock directory per GPU (~/shop_RL/locks) keeps my own queued jobs off the same GPU.
# Run pipeline_sft_eval.sh for each TAG:NAME:PORT argument, each on a GPU that is idle (under 1 GB in use
# at two checks a minute apart); waits while every GPU is taken. My jobs hold at most two GPUs at once.
cd ~/shop_RL/CommerceLM
log(){ echo "[$(date "+%F %T")] $*" >> ~/shop_RL/pipeline.log; }
free_gpu(){ nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2 < 1000 {print $1}' | grep -v -x -F "${TAKEN:-none}" | head -n 1; }
PIDS=""; TAKEN=""
for spec in "$@"; do
  IFS=: read tag name port <<< "$spec"
  while :; do
    g=$(free_gpu); [ "$(ls ~/shop_RL/locks | wc -l)" -lt 2 ] && [ -n "$g" ] && sleep 60 && [ "$(free_gpu)" = "$g" ] && mkdir ~/shop_RL/locks/gpu$g 2>/dev/null && break
    sleep 240
  done
  log "queue: $tag starts on GPU $g"
  (TAG=$tag NAME=$name GPU=$g PORT=$port bash scripts/gpu02/pipeline_sft_eval.sh; rmdir ~/shop_RL/locks/gpu$g) &
  PIDS="$PIDS $!"; TAKEN=$g; sleep 300
done
wait $PIDS; log "QUEUE_SEEDS_DONE"
