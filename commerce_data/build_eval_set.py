"""Build a held-out evaluation set: a new snapshot, templated tasks with no instruction shared with
any other task set, every task in a test split, and a random half chosen for paraphrasing.

  python -m commerce_data.build_eval_set --snapshot-id synth_us_20261001_eval_v2 --snapshot-seed 88003 \
      --out data/tasks/mpf_eval_v2 --n 500 --seed 303
Then: python -m commerce_data.paraphrase_codex --tasks <out>/templated/tasks_hidden.jsonl \
      --ids <out>/paraphrase_ids.json --out <out>
"""
from __future__ import annotations

import argparse
import dataclasses
import glob
import json
import random
from pathlib import Path

from commerce_data.generate_tasks import generate, write_tasks
from commerce_gym.snapshot import SnapshotConfig, build_snapshot


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--snapshot-id", required=True)
    ap.add_argument("--snapshot-seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--paraphrase", type=int, default=250)
    a = ap.parse_args()
    snap = f"data/snapshots/{a.snapshot_id}.sqlite"
    manifest = build_snapshot(snap, SnapshotConfig(snapshot_id=a.snapshot_id, seed=a.snapshot_seed))
    Path(snap).with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    out = Path(a.out)
    seen = set()
    for f in glob.glob("data/tasks/**/tasks_public.jsonl", recursive=True):
        if not Path(f).resolve().is_relative_to(out.resolve()):
            seen |= {json.loads(line)["instruction"] for line in open(f)}
    tasks, stats = generate(snap, a.n + 60, a.seed)
    fresh = [t for t in tasks if t.public()["instruction"] not in seen][: a.n]
    assert len(fresh) == a.n, f"only {len(fresh)} unseen instructions"
    fresh = [t if t.split.startswith("test_") else dataclasses.replace(t, split="test_id") for t in fresh]
    stats = {**stats, "n_tasks": len(fresh), "snapshot_seed": a.snapshot_seed, "generator_seed": a.seed,
             "by_split": {s: sum(t.split == s for t in fresh) for s in sorted({t.split for t in fresh})},
             "by_family": {s: sum(t.family == s for t in fresh) for s in sorted({t.family for t in fresh})},
             "note": "instructions deduplicated against every other task set; counts other than by_split, "
                     "by_family and n_tasks describe the generator output before deduplication"}
    write_tasks(fresh, out / "templated", stats)
    ids = sorted(random.Random(a.seed).sample([t.task_id for t in fresh], a.paraphrase))
    (out / "paraphrase_ids.json").write_text(json.dumps(ids) + "\n")
    print(json.dumps({k: stats[k] for k in ("n_tasks", "by_split", "by_family")}), len(ids))


if __name__ == "__main__":
    main()
