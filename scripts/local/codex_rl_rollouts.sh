#!/bin/bash
# Teacher rollouts (Codex CLI) on the RL tasks that the self-distillation run used; one config per snapshot.
# The runner resumes from its output file, so each config is repeated until every episode has a record.
cd "$(dirname "$0")/../.."
for v in v1 v2 v3; do
  cfg=configs/mpf/codex_gpt-6-astra_rl_train_$v.json
  for attempt in 1 2 3 4 5 6; do
    uv run python -m evaluation.run_mpf_codex --config $cfg > data/sft/mpf_codex_rl_v1/run_$v.log 2>&1
    python3 - "$cfg" <<'PY' && break
import json, sys
c = json.load(open(sys.argv[1]))
rows = [json.loads(l) for l in open(c["out"])]
sys.exit(0 if len(rows) == len(c["task_ids"]) and all(r.get("metrics") is not None for r in rows) else 1)
PY
    sleep 60
  done
  echo "[$(date '+%F %T')] $v attempt $attempt done" >> data/sft/mpf_codex_rl_v1/progress.log
done
echo CODEX_RL_DONE >> data/sft/mpf_codex_rl_v1/progress.log
