"""Capability hold-out table: a model trained without one capability, scored on the tasks that need it.

  python -m evaluation.holdout_report        # reads results/{mpf_eval_v1,mpf_eval_v2,mpf}/qwen3-4b_holdout_*_greedy.jsonl
"""
import json
import os
from collections import Counter

from commerce_gym.env import load_tasks

SETS = {"mpf_eval_v1": "data/tasks/mpf_eval_v1/tasks_hidden.jsonl",
        "mpf_eval_v2": "data/tasks/mpf_eval_v2/tasks_hidden.jsonl",
        "mpf": "data/tasks/mpf_smoke_v1/tasks_hidden.jsonl"}
TOOL = {"share": "get_creator_metrics", "attr": "get_product_details"}
FULL = "control_v2"


def ok(r):
    return bool(r["metrics"] and r["metrics"]["strict_success"]) and not r.get("endpoint_error")


def needs(task) -> set:
    s, f = task.spec, set()
    if s.top1_share_bp_lte is not None:
        f.add("share")
    if s.attributes:
        f.add("attr")
    if s.growth_bp_gt is not None or s.sort == "growth_30d_desc":
        f.add("growth")
    if task.family == "MPF-06":
        f.add("retry")
    return f


def load(path):
    return {json.loads(line)["task_id"]: json.loads(line) for line in open(path)}


def main():
    for h in ("share", "attr", "growth", "retry"):
        tot, cats = Counter(), Counter()
        for d, tf in SETS.items():
            p = f"results/{d}/qwen3-4b_holdout_{h}_greedy.jsonl"
            if not os.path.exists(p):
                continue
            tasks, H, B = load_tasks(tf), load(p), load(f"results/{d}/qwen3-4b_{FULL}_greedy.jsonl")
            for t in H:
                g = "in" if h in needs(tasks[t]) else "out"
                tot[g] += 1
                tot[g + "_holdout"] += ok(H[t])
                tot[g + "_full"] += ok(B[t])
                if g == "in":
                    cats[H[t]["category"]] += not ok(H[t])
                    names = [c["function"]["name"] for m in H[t]["messages"] if m["role"] == "assistant"
                             for c in (m.get("tool_calls") or [])]
                    tot["tool_used"] += TOOL.get(h) in names
        print(json.dumps({"held_out": h, **tot, "failures_on_held_out": dict(cats.most_common(5))}))


if __name__ == "__main__":
    main()
