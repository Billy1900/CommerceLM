#!/bin/bash
# RL v1 (GRPO from SFT v4): sampling server on GPU $SGPU, trainer on GPU $TGPU, then evaluate the adapter
# with the best validation score on the 500-task evaluation set and the 200 smoke tasks.
cd ~/shop_RL/CommerceLM; source ../venv-vllm/bin/activate
export HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO
log(){ echo "[$(date "+%F %T")] $*" >> ~/shop_RL/pipeline.log; }
CFG=${CFG:-configs/rl/grpo_v1.json}; OUT=$(python -c "import json,sys;print(json.load(open('$CFG'))['out'])")
GPU=${SGPU:-1} MEM=0.85 nohup bash scripts/gpu02/serve_qwen3_4b_lora.sh mpf-sft-v4=$PWD/checkpoints/qwen3-4b_mpf_sft_v4/final > ~/shop_RL/serve_rl_v1.log 2>&1 < /dev/null &
SP=$!
until curl -sf -m 5 127.0.0.1:8311/v1/models > /dev/null; do sleep 10; kill -0 $SP 2>/dev/null || { log "RL v1 server died"; exit 1; }; done
CUDA_VISIBLE_DEVICES=${TGPU:-2} python -m training.rl_grpo --config $CFG > ~/shop_RL/rl_v1_train.out 2>&1
log "RL v1 training exit $?"
BEST=$(python -c "import json;d=json.load(open('$OUT/done.json'));print('iter%03d'%d['best_iter'] if d['best_iter'] else '')" 2>/dev/null)
if [ -n "$BEST" ] && [ -d "$OUT/$BEST" ]; then
  curl -s -X POST 127.0.0.1:8311/v1/load_lora_adapter -H "Content-Type: application/json" -d "{\"lora_name\":\"mpf-rl-v1-best\",\"lora_path\":\"$PWD/$OUT/$BEST\"}" > /dev/null
  for C in eval_v1_qwen3-4b_rl_v1_best qwen3-4b_rl_v1_best_greedy; do
    python -m evaluation.run_mpf_agent --config configs/mpf/$C.json > results/$C.log 2>&1; log "RL v1 eval $C ($BEST) exit $?"
  done
else
  log "RL v1: no checkpoint beat the starting adapter on validation (best_iter=0); nothing new to evaluate"
fi
kill $(pgrep -u $USER -f "[v]llm serve")
log "RL_V1_DONE (model server stopped)"
