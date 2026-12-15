"""Self-distillation data: sample the current policy, keep what the verifier accepts.

For every task, G rollouts are sampled at a temperature; one strict-success rollout per task (the first
by sample index) is written as an SFT conversation, text unchanged. Tasks with no success contribute
nothing. This turns correct answers that are a minority among the samples into training targets, which
plurality voting cannot do.

  python -m training.distill_sample --config configs/rl/distill_v1_sample.json
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from training.rollout import Pool, Renderer, completions, sample


def failed_rankings(text: str) -> list[str]:
    """The "Ranked:" lines whose following "Check:" line marks a pair NO (working formats v5 and v6)."""
    lines = text.split("\n")
    return [a for a, b in zip(lines, lines[1:])
            if a.startswith("Ranked:") and b.startswith("Check:") and " NO" in b]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--shard", default=None, help='"i/n": sample every n-th task starting at i')
    ap.add_argument("--base-url", default=None)
    a = ap.parse_args()
    from transformers import AutoTokenizer

    cfg = json.loads(Path(a.config).read_text())
    tok = AutoTokenizer.from_pretrained(cfg["model"], revision=cfg.get("revision"))
    render = Renderer(tok, json.loads(Path(cfg["tools"]).read_text()))
    pool = Pool(cfg["tasks"], cfg["snapshots"])
    ids = sorted(pool.tasks)[: cfg.get("limit") or None]
    if a.shard:                                              # "i/n": every n-th task, for parallel servers
        i, n = map(int, a.shard.split("/"))
        ids, cfg["base_url"] = ids[i::n], (a.base_url or cfg["base_url"])
    sfx = "_" + a.shard.replace("/", "of") if a.shard else ""
    out = Path(cfg["out"])
    out.mkdir(parents=True, exist_ok=True)
    stats, per_task = Counter(), {}
    with open(out / f"self_train{sfx}.jsonl", "w") as f:
        for i in range(0, len(ids), cfg.get("chunk", 96)):
            chunk = ids[i:i + cfg.get("chunk", 96)]
            recs = sample(pool, [(t, k) for t in chunk for k in range(cfg["group_size"])], render,
                          completions(cfg["base_url"]), cfg["generation"], cfg.get("concurrency", 96))
            for t in chunk:
                gs = sorted((r for r in recs if r["task_id"] == t and r["metrics"] is not None), key=lambda r: r["k"])
                wins = [r for r in gs if r["metrics"]["strict_success"]]
                per_task[t] = [len(wins), len(gs)]
                stats["episodes"] += len(gs)
                stats["strict_successes"] += len(wins)
                stats["tasks"] += 1
                stats["tasks_all_success"] += bool(gs) and len(wins) == len(gs)
                stats["tasks_no_success"] += not wins
                if not wins:
                    continue
                msgs = wins[0]["messages"]
                while msgs and msgs[-1]["role"] != "assistant":      # drop the observation after submit_answer
                    msgs = msgs[:-1]
                task = pool.tasks[t]
                flawed = failed_rankings(msgs[-1].get("content") or "")
                if flawed:                                   # the model's own wrong first rankings: not a target
                    msgs = msgs[:-1] + [{**msgs[-1], "no_loss": flawed}]
                    stats["rows_with_masked_rankings"] += 1
                f.write(json.dumps({"task_id": t, "family": task.family, "split": "train",
                                    "snapshot_id": task.snapshot_id, "source": "self",
                                    "group_successes": len(wins), "messages": msgs}) + "\n")
                stats["rows_written"] += 1
                stats["rows_from_mixed_groups"] += len(wins) < len(gs)
            f.flush()
            print(json.dumps(dict(stats)), flush=True)
    (out / f"self_manifest{sfx}.json").write_text(json.dumps({"config": cfg, "stats": dict(stats),
                                                        "successes_per_task": per_task}, indent=2) + "\n")


if __name__ == "__main__":
    main()
