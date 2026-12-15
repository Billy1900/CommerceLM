#!/bin/bash
# After SFT v3 finishes: serve the base model with the v1/v2/v3 adapters and evaluate all of them on
# the 500-task evaluation set (data/tasks/mpf_eval_v1). GPU=<index>. Stops its server at the end.
cd ~/shop_RL/CommerceLM; source ../venv-vllm/bin/activate
export HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO
log(){ echo "[$(date "+%F %T")] $*" >> ~/shop_RL/pipeline.log; }
until grep -q "SFT_V3_DONE\|SFT v3 server died\|SFT v3: no adapter" ~/shop_RL/pipeline.log; do sleep 30; done
sleep 20
CK=$PWD/checkpoints; ADS="mpf-sft-v1=$CK/qwen3-4b_mpf_sft_v1/final mpf-sft-v2=$CK/qwen3-4b_mpf_sft_v2/final"
[ -d $CK/qwen3-4b_mpf_sft_v3/final ] && ADS="$ADS mpf-sft-v3=$CK/qwen3-4b_mpf_sft_v3/final"
GPU=${GPU:-3} nohup bash scripts/gpu02/serve_qwen3_4b_lora.sh $ADS > ~/shop_RL/serve_eval_v1.log 2>&1 < /dev/null &
SP=$!
until curl -sf -m 5 127.0.0.1:8311/v1/models > /dev/null; do sleep 10; kill -0 $SP 2>/dev/null || { log "EVAL v1 server died"; exit 1; }; done
mkdir -p results/mpf_eval_v1
for C in qwen3-4b_sft_v3_greedy qwen3-4b_sft_v2_greedy qwen3-4b_sft_v1_greedy qwen3-4b_think_s1; do
  [ -f configs/mpf/eval_v1_$C.json ] || continue
  python -m evaluation.run_mpf_agent --config configs/mpf/eval_v1_$C.json > results/mpf_eval_v1/$C.log 2>&1; log "EVAL v1 $C exit $?"
done
kill $(pgrep -u $USER -f "[v]llm serve")
log "EVAL_V1_DONE (model server stopped)"
