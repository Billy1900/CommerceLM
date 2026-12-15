#!/bin/bash
# ShoppingBench baseline with a locally served Qwen3-4B. NOT YET RUN.
# Run from the ShoppingBench checkout (commit 204dfba) after `init_env.sh` has built the Lucene
# index and started the search server on :5631, and after serve_qwen3_4b.sh is up.
# Usage: bash run_shoppingbench.sh <asshipped|modelcard> [base_url]
# Covers the product, shop and voucher intents (750 of the 900 test instructions). The knowledge
# intent is left out: it needs a paid Serper web-search key, and run_rollout.py as released removes
# the web_search tool unless task == "knowledge" while the shipped config says task == "web".
set -euo pipefail
VARIANT=${1:?asshipped or modelcard}
BASE_URL=${2:-http://127.0.0.1:8000/v1}
mkdir -p config/ours logs
for TASK in product shop voucher; do
  CFG=config/ours/${TASK}_qwen3-4b_${VARIANT}.json
  python - "$TASK" "$VARIANT" "$BASE_URL" > "$CFG" <<'PY'
import json, sys
task, variant, base_url = sys.argv[1:]
# asshipped: the repository's config/rollout/qwen3-4b.json (temperature 0, thinking on), with the
#            thinking switch moved to chat_template_kwargs because vLLM does not read
#            extra_body.enable_thinking (that is the hosted-API form).
# modelcard: the sampling settings Qwen recommends for thinking mode (greedy decoding is discouraged).
mc = {"model": "qwen3-4b", "max_tokens": 8192, "stream": True,
      "extra_body": {"chat_template_kwargs": {"enable_thinking": True}}}
mc.update({"temperature": 0} if variant == "asshipped" else
          {"temperature": 0.6, "top_p": 0.95, "seed": 0, "extra_body": {**mc["extra_body"], "top_k": 20}})
print(json.dumps({"task": task, "system_prompt_file": "src/agent/prompt/rollout.md",
                  "synthesize_file": f"data/synthesize_{task}_test.jsonl",
                  "rollout_file": f"data/ours_rollout_{task}_qwen3-4b_{variant}.jsonl",
                  "threads": 8, "base_url": base_url, "api_key": "None", "model_config": mc}, indent=2))
PY
  python src/agent/run_rollout.py "$CFG" > "logs/ours_rollout_${TASK}_${VARIANT}.log" 2>&1
  python src/agent/run_evaluate.py "$CFG" | tee "logs/ours_eval_${TASK}_${VARIANT}.log"
done
