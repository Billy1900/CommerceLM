"""Retry hold-out: MPF-06 success and how often a failed observation is cited, for several models.

  python -m evaluation.retry_holdout_compare holdout_retry holdout_retry_ids ...
"""
import json
import os
import sys
from collections import Counter
from math import comb

from commerce_gym.env import load_tasks
from evaluation.holdout_report import SETS, load, ok


def main(tags):
    base, wins = None, {}
    for tag in tags:
        c, cats, w = Counter(), Counter(), {}
        for d, tf in SETS.items():
            p = f"results/{d}/qwen3-4b_{tag}_greedy.jsonl"
            if not os.path.exists(p):
                c["missing_sets"] += 1
                continue
            tasks = load_tasks(tf)
            for t, r in load(p).items():
                g = "held_out" if tasks[t].family == "MPF-06" else "other"
                c[g] += 1
                c[g + "_ok"] += ok(r)
                if g == "other":
                    continue
                w[(d, t)] = ok(r)
                cats[r["category"]] += not ok(r)
                bad = {json.loads(m["content"]).get("obs_id") for m in r["messages"]
                       if m["role"] == "tool" and '"error"' in str(m["content"])[:160]}
                sub = [x for m in r["messages"] if m["role"] == "assistant" for x in (m.get("tool_calls") or [])
                       if x["function"]["name"] == "submit_answer"]
                if sub:
                    a = sub[-1]["function"]["arguments"]
                    a = json.loads(a) if isinstance(a, str) else a
                    c["cites_failed_observation"] += bool({e for p_ in a.get("products", []) for e in p_.get("evidence", [])} & bad)
        out = {"model": tag, **c, "failures": dict(cats.most_common(4))}
        if base is not None and set(w) == set(wins[base]):
            g = sum(w[k] and not wins[base][k] for k in w)
            lo = sum(wins[base][k] and not w[k] for k in w)
            n = g + lo
            out[f"vs_{base}"] = f"+{g} -{lo} p={min(1, 2 * sum(comb(n, i) for i in range(min(g, lo) + 1)) / 2 ** n):.4f}"
        wins[tag] = w
        base = base or tag
        print(json.dumps(out))


if __name__ == "__main__":
    main(sys.argv[1:])
