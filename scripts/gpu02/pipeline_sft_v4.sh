#!/bin/bash
# SFT v4: train the LoRA, serve it, evaluate on the 200 MPF smoke tasks (non-thinking), stop the server.
# Run on GPU02 from ~/shop_RL/CommerceLM after data/sft/mpf_sft_v4/{train,val}.jsonl are in place. GPU=<index>.
cd ~/shop_RL/CommerceLM; source ../venv-vllm/bin/activate
export HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO
log(){ echo "[$(date "+%F %T")] $*" >> ~/shop_RL/pipeline.log; }
G=${GPU:-6}
CUDA_VISIBLE_DEVICES=$G python training/sft_lora.py --config configs/sft/qwen3-4b_mpf_sft_v4.json > checkpoints_sft_v4_train.out 2>&1
log "SFT v4 training exit $?"
[ -d checkpoints/qwen3-4b_mpf_sft_v4/final ] || { log "SFT v4: no adapter, stopping"; exit 1; }
CK=$PWD/checkpoints/qwen3-4b_mpf_sft_v4
GPU=$G nohup bash scripts/gpu02/serve_qwen3_4b_lora.sh mpf-sft-v4=$CK/final mpf-sft-v4-e1=$CK/epoch1 > ~/shop_RL/serve_sft_v4.log 2>&1 < /dev/null &
SP=$!
until curl -sf -m 5 127.0.0.1:8311/v1/models > /dev/null; do sleep 10; kill -0 $SP 2>/dev/null || { log "SFT v4 server died"; exit 1; }; done
mkdir -p results/mpf_eval_v1
python -m evaluation.run_mpf_agent --config configs/mpf/eval_v1_qwen3-4b_sft_v4_greedy.json > results/mpf_eval_v1/qwen3-4b_sft_v4_greedy.log 2>&1; log "EVAL v1 qwen3-4b_sft_v4_greedy exit $?"
for C in qwen3-4b_sft_v4_greedy qwen3-4b_sft_v4_nothink; do
  python -m evaluation.run_mpf_agent --config configs/mpf/$C.json > results/mpf_$C.log 2>&1; log "SFT v4 eval $C exit $?"
done
kill $(pgrep -u $USER -f "[v]llm serve")
log "SFT_V4_DONE (model server stopped)"
