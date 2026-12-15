"""Answer-first MPF task generator (section 7.1 of the specification, steps 1-3 and the split).

For each task: sample a structured spec from the frozen snapshot, compute the oracle in SQL,
keep it only if it is non-trivial, render the instruction from a template, then confirm that the
scripted reference policy solves it through the public tools within the turn budget.

Teacher paraphrasing and teacher rollouts (steps 4-7) are intentionally not part of this stage.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from dataclasses import replace
from pathlib import Path

from commerce_gym import TOOL_SCHEMA_VERSION, VERIFIER_ID
from commerce_gym import oracle
from commerce_gym.env import MPFEnv
from commerce_gym.reference_policy import run as run_reference
from commerce_gym.snapshot import CATEGORIES, content_checksum, open_readonly, read_meta
from commerce_gym.tasks import Task, TaskSpec, render_instruction

GENERATOR_VERSION = "mpf_taskgen_v1"
TASK_VERSION = "v1"
FAMILIES = {"MPF-01": 1, "MPF-02": 1, "MPF-04": 3, "MPF-06": 4}
DEFAULT_MIX = {"MPF-01": 0.25, "MPF-02": 0.25, "MPF-04": 0.35, "MPF-06": 0.15}
OOD_CATEGORY = "pet grooming glove"        # held out entirely from train/val
OOD_TEMPLATE = "T3"                        # never used for train/val tasks
EMPTY_TARGET = 0.08                        # share of tasks whose correct answer is an empty list


def _threshold(rng, values, boundary_p=0.5):
    """Pick a threshold from observed values: often exactly on a value (boundary case)."""
    v = rng.choice(values)
    if rng.random() < boundary_p:
        return v
    return v + rng.choice([-1, 1]) * rng.randint(1, max(2, abs(v) // 20 + 1))


def sample_spec(rng: random.Random, family: str, category: str, rows: list[dict]) -> TaskSpec:
    us = [r for r in rows if r["market"] == "US"]
    prices = sorted(r["price_cents"] for r in us)
    spec = TaskSpec(category=category, top_k=rng.choice([1, 3, 3, 5, 5, 10]))
    lo_i = rng.randrange(0, len(prices) // 2)
    hi_i = rng.randrange(len(prices) // 2, len(prices))
    price_mode = rng.choice(["between", "between", "max", "none"])
    if price_mode == "between":
        spec = replace(spec, price_min_cents=prices[lo_i], price_max_cents=prices[hi_i])
    elif price_mode == "max":
        spec = replace(spec, price_max_cents=prices[hi_i])

    if family == "MPF-01":
        attrs = CATEGORIES[category][1]
        keys = rng.sample(sorted(attrs), rng.choice([1, 1, 2]))
        spec = replace(spec, attributes={k: rng.choice(attrs[k]) for k in keys},
                       sort=rng.choice(["price_asc", "units_30d_desc"]))
        return spec

    units = [r["units_30d"] for r in us]
    growths = [r["growth_bp"] for r in us if r["growth_bp"] is not None]
    use_units = rng.random() < 0.5
    use_growth = (not use_units) or rng.random() < 0.6
    if use_units:
        spec = replace(spec, units_30d_gte=max(1, _threshold(rng, units)))
    if use_growth:
        # round to whole percent so the instruction reads naturally; boundary cases still occur
        g = _threshold(rng, growths)
        spec = replace(spec, growth_bp_gt=(g // 100) * 100 if rng.random() < 0.5 else g)
    spec = replace(spec, sort=rng.choice(["units_30d_desc", "units_30d_desc", "growth_30d_desc", "price_asc"]))
    if family in ("MPF-04", "MPF-06"):
        shares = [r["top1_share_bp"] for r in us if r["top1_share_bp"] is not None]
        s = _threshold(rng, shares)
        spec = replace(spec, top1_share_bp_lte=min(10_000, max(0, (s // 100) * 100 if rng.random() < 0.5 else s)))
    return spec


def nontrivial(spec: TaskSpec, res: oracle.OracleResult, rows: list[dict]) -> bool:
    """Reject tasks with no distractors: some product in the category/market must fail a constraint."""
    pool = [r for r in rows if r["market"] == spec.market]
    return len(res.eligible_ids) < len(pool)


def assign_split(spec: TaskSpec, template: str) -> str:
    if spec.category == OOD_CATEGORY:
        return "test_ood_category"
    if template == OOD_TEMPLATE:
        return "test_ood_template"
    h = int(hashlib.sha256(spec.key().encode()).hexdigest(), 16) % 100
    return "train" if h < 70 else "val" if h < 85 else "test_id"


def generate(snapshot_path: str, n: int, seed: int, mix: dict[str, float] = DEFAULT_MIX,
             max_turns: int = 12) -> tuple[list[Task], dict]:
    con = open_readonly(snapshot_path)
    meta = read_meta(con)
    table = oracle.metrics_table(con, meta["as_of"])
    by_cat: dict[str, list[dict]] = {}
    for r in table.values():
        by_cat.setdefault(r["category"], []).append(r)
    rng = random.Random(seed)
    fams = list(mix)
    quota = {f: round(n * mix[f]) for f in fams}
    quota[fams[-1]] += n - sum(quota.values())
    empty_quota = round(n * EMPTY_TARGET)

    tasks: list[Task] = []
    seen: set[str] = set()
    rejects = Counter()
    n_empty = 0
    env = MPFEnv(snapshot_path, {}, max_turns=max_turns)
    for family in fams:
        made, attempts = 0, 0
        while made < quota[family]:
            attempts += 1
            if attempts > quota[family] * 400 + 2000:
                raise RuntimeError(f"could not fill quota for {family}; rejects={dict(rejects)}")
            category = rng.choice(sorted(by_cat))
            spec = sample_spec(rng, family, category, by_cat[category])
            if spec.price_min_cents is not None and spec.price_max_cents is not None \
                    and spec.price_min_cents > spec.price_max_cents:
                rejects["bad_price_range"] += 1
                continue
            if spec.key() in seen:
                rejects["duplicate_spec"] += 1
                continue
            res = oracle.solve(con, meta["as_of"], spec)
            if not res.expected_ids:
                if n_empty >= empty_quota:
                    rejects["empty_over_quota"] += 1
                    continue
            if not nontrivial(spec, res, by_cat[category]):
                rejects["no_distractor"] += 1
                continue
            template = rng.choice(["T1", "T1", "T1", "T2", "T2", "T2", "T3"])
            split = assign_split(spec, template)
            if split in ("train", "val") and template == OOD_TEMPLATE:
                template = rng.choice(["T1", "T2"])
            fault_plan = []
            if family == "MPF-06":
                tools = ["product_search", "get_sales_metrics", "get_creator_metrics"]
                fault_plan = [{"tool": t, "call_index": 1} for t in rng.sample(tools, rng.choice([1, 2]))]
            task = Task(
                task_id=f"MPF_{len(tasks) + 1:06d}", task_version=TASK_VERSION, family=family,
                difficulty=FAMILIES[family], snapshot_id=meta["snapshot_id"], as_of=meta["as_of"],
                instruction=render_instruction(spec, template), spec=spec,
                expected_product_ids=res.expected_ids, fault_plan=fault_plan, split=split,
                template_family=template,
                provenance={"source": "synthetic", "generator_version": GENERATOR_VERSION,
                            "snapshot_generator_version": meta["generator_version"],
                            "verifier_id": VERIFIER_ID, "tool_schema_version": TOOL_SCHEMA_VERSION,
                            "training_rights_status": meta["training_rights_status"], "seed": seed})
            env.tasks = {task.task_id: task}
            m = run_reference(env, task.task_id, spec)
            if not m["strict_success"]:
                rejects["reference_policy_failed:" + str(m["failure_gate"] or "wrong_answer")] += 1
                continue
            seen.add(spec.key())
            tasks.append(task)
            made += 1
            n_empty += not res.expected_ids
    stats = {
        "n_tasks": len(tasks), "seed": seed, "generator_version": GENERATOR_VERSION,
        "snapshot_id": meta["snapshot_id"], "snapshot_content_sha256": content_checksum(con),
        "max_turns": max_turns,
        "by_family": dict(Counter(t.family for t in tasks)),
        "by_split": dict(Counter(t.split for t in tasks)),
        "by_template": dict(Counter(t.template_family for t in tasks)),
        "by_category": dict(Counter(t.spec.category for t in tasks)),
        "empty_answer_tasks": sum(not t.expected_product_ids for t in tasks),
        "partial_list_tasks": sum(0 < len(t.expected_product_ids) < t.spec.top_k for t in tasks),
        "rejects": dict(rejects),
    }
    env.close()
    con.close()
    return tasks, stats


def write_tasks(tasks: list[Task], out_dir: str | Path, stats: dict):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "tasks_hidden.jsonl", "w") as f:       # full records: never give to a policy
        for t in tasks:
            f.write(json.dumps(t.to_json(), sort_keys=True) + "\n")
    with open(out / "tasks_public.jsonl", "w") as f:       # policy-visible fields only
        for t in tasks:
            f.write(json.dumps(t.public(), sort_keys=True) + "\n")
    (out / "manifest.json").write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    tasks, stats = generate(a.snapshot, a.n, a.seed)
    write_tasks(tasks, a.out, stats)
    print(json.dumps(stats, indent=2, sort_keys=True))
