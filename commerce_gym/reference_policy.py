"""Scripted reference policy: solves a task through the public tools, given the structured spec.

It is NOT a baseline for natural-language understanding (it reads the hidden spec). It exists to
prove that every generated task is solvable with the tool interface inside the turn budget, and
that tools, oracle and verifier agree end to end.
"""
from __future__ import annotations

from .env import MPFEnv
from .tasks import TaskSpec
from .tools import DETAILS_BATCH_MAX, METRICS_BATCH_MAX

BP = 10_000


def _to_bp(ratio):                      # tools report bp/10000 with 4 decimals
    return None if ratio is None else round(ratio * BP)


def run(env: MPFEnv, task_id: str, spec: TaskSpec, seed: int = 0) -> dict:
    env.reset(task_id, seed)
    ev: dict[str, list[str]] = {}

    def call(name, args):
        for _ in range(3):
            obs, _, done, _ = env.step({"name": name, "arguments": args})
            if done:
                return None
            if "error" in obs:
                if obs["error"]["retryable"]:
                    continue
                raise RuntimeError(f"reference policy made an invalid call: {obs['error']}")
            return obs
        return None

    def batches(ids, n):
        return [ids[i:i + n] for i in range(0, len(ids), n)]

    try:
        cand: dict[str, dict] = {}
        args = {"category": spec.category, "market": spec.market}
        if spec.price_min_cents is not None:
            args["price_min"] = spec.price_min_cents / 100
        if spec.price_max_cents is not None:
            args["price_max"] = spec.price_max_cents / 100
        cursor = None
        while True:
            obs = call("product_search", {**args, **({"cursor": cursor} if cursor else {})})
            if obs is None:
                return env.result
            for r in obs["results"]:
                cand[r["product_id"]] = {"price_cents": round(r["price_usd"] * 100)}
                ev.setdefault(r["product_id"], []).append(obs["obs_id"])
            cursor = obs["next_cursor"]
            if not cursor:
                break
        ids = sorted(cand)
        if spec.attributes and ids:
            keep = []
            for b in batches(ids, DETAILS_BATCH_MAX):
                obs = call("get_product_details", {"product_ids": b})
                if obs is None:
                    return env.result
                for p in obs["products"]:
                    ev[p["product_id"]].append(obs["obs_id"])
                    if all(p["attributes"].get(k) == v for k, v in spec.attributes.items()):
                        keep.append(p["product_id"])
            ids = keep
        if spec.needs_sales() and ids:
            keep = []
            for b in batches(ids, METRICS_BATCH_MAX):
                obs = call("get_sales_metrics", {"product_ids": b})
                if obs is None:
                    return env.result
                for m in obs["metrics"]:
                    pid, g = m["product_id"], _to_bp(m["growth_30d"])
                    ev[pid].append(obs["obs_id"])
                    cand[pid].update(units=m["units_30d"], growth_bp=g)
                    if spec.units_30d_gte is not None and m["units_30d"] < spec.units_30d_gte:
                        continue
                    if spec.growth_bp_gt is not None and (g is None or g <= spec.growth_bp_gt):
                        continue
                    if spec.sort == "growth_30d_desc" and g is None:
                        continue
                    keep.append(pid)
            ids = keep
        if spec.needs_creators() and ids:
            keep = []
            for b in batches(ids, METRICS_BATCH_MAX):
                obs = call("get_creator_metrics", {"product_ids": b})
                if obs is None:
                    return env.result
                for m in obs["metrics"]:
                    pid, s = m["product_id"], _to_bp(m["top1_creator_share"])
                    ev[pid].append(obs["obs_id"])
                    if s is not None and s <= spec.top1_share_bp_lte:
                        keep.append(pid)
            ids = keep
        key = {"units_30d_desc": lambda p: (-cand[p]["units"], p),
               "growth_30d_desc": lambda p: (-cand[p]["growth_bp"], p),
               "price_asc": lambda p: (cand[p]["price_cents"], p)}[spec.sort]
        top = sorted(ids, key=key)[: spec.top_k]
        env.step({"name": "submit_answer",
                  "arguments": {"products": [{"product_id": p, "evidence": ev[p]} for p in top]}})
    except RuntimeError:
        if not env.done:
            raise
    return env.result
