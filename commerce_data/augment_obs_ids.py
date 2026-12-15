"""Training-data augmentation: break the link between an observation's id and its position.

In error-free rollouts the n-th tool result always has id "o<n>", so a model can cite evidence by
counting calls instead of reading the id in the tool result; it then cites the wrong observation as soon
as a failed call shifts the numbering (report 8o). This rewrites the ids of a random half of the
conversations to an increasing sequence with gaps (for example o2, o3, o6), consistently in the tool
results, in the written working and in the submitted evidence. No error example is added.

  python -m commerce_data.augment_obs_ids --in data/sft/A/train.jsonl --out data/sft/B/train.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path


def renumber(row: dict, rng: random.Random) -> dict:
    ids, n = {}, rng.randint(0, 2)
    for m in row["messages"]:
        if m["role"] == "tool":
            old = json.loads(m["content"]).get("obs_id")
            n += rng.choice((1, 1, 2, 3))
            ids[old] = f"o{n}"
    swap = lambda text: re.sub(r"\bo(\d+)\b", lambda k: ids.get(k.group(0), k.group(0)), text)
    out = []
    for m in row["messages"]:
        m = dict(m)
        if m["role"] == "tool":
            d = json.loads(m["content"])
            d["obs_id"] = ids[d["obs_id"]]
            m["content"] = json.dumps(d)
        elif m["role"] == "assistant":
            if m.get("content"):
                m["content"] = swap(m["content"])
            if m.get("no_loss"):
                m["no_loss"] = [swap(x) for x in m["no_loss"]]
            calls = json.loads(json.dumps(m.get("tool_calls") or []))
            for c in calls:
                for p in (c["function"]["arguments"].get("products") or []) if c["function"]["name"] == "submit_answer" else []:
                    p["evidence"] = [ids[e] for e in p["evidence"]]
            if calls:
                m["tool_calls"] = calls
        out.append(m)
    return {**row, "messages": out, "obs_ids_renumbered": True}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--share", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    n = k = 0
    with open(a.out, "w") as f:
        for line in open(a.src):
            row = json.loads(line)
            rng = random.Random(f"{a.seed}:{row['task_id']}")
            n += 1
            if rng.random() < a.share:
                row, k = renumber(row, rng), k + 1
            f.write(json.dumps(row) + "\n")
    print(json.dumps({"rows": n, "renumbered": k}))


if __name__ == "__main__":
    main()
