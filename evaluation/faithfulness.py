"""Grounding of the written working: is every value the model cites one that a tool returned?

Independent of success. For each candidate line of the final turn's working (formats v4 to v7),
  P00054: price 24.00 ok; units 5830 ok; share 0.4188 ok -> KEEP units 5830
each "label value" is a claim. A claim is `supported` if the episode's observations contain that value
for that product, `wrong_value` if they contain a different one, `unobserved` if no tool returned that
field for that product (the value was made up). The task specification and the answer are not used.

  python -m evaluation.faithfulness results/mpf_eval_v1/qwen3-4b_control_v2_greedy.jsonl [more.jsonl ...]
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter

LINE = re.compile(r"^(P\d+)(?: \[[^\]]*\])?: (.*)$")      # v8 lines carry "[o1, o3]" after the id
PART = re.compile(r"^(\S+) (.*?)(?: (?:<=|>=|>|<|=|in) .*| present)? (ok|fail)$")   # v8: "units 87 >= 590 fail"
MISSING = object()


def observations(messages: list[dict]) -> dict[tuple[str, str], object]:
    """(product_id, field) -> value, from every tool message of the episode."""
    obs = {}
    for m in messages:
        if m.get("role") != "tool":
            continue
        try:
            d = json.loads(m["content"])
        except (TypeError, ValueError):
            continue
        if not isinstance(d, dict):
            continue
        for x in d.get("results") or []:
            obs[(x["product_id"], "price")] = f"{x['price_usd']:.2f}"
        for x in d.get("products") or []:
            for k, v in (x.get("attributes") or {}).items():
                obs[(x["product_id"], k)] = v
            obs[(x["product_id"], "__details__")] = True
        for x in d.get("metrics") or []:
            if "units_30d" in x:
                obs[(x["product_id"], "units")] = x["units_30d"]
                obs[(x["product_id"], "growth")] = x.get("growth_30d")
            if "top1_creator_share" in x:
                obs[(x["product_id"], "share")] = x["top1_creator_share"]
    return obs


def show(v) -> str:
    return "null" if v is None else str(v)


def claims(text: str) -> list[tuple[str, str, str]]:
    """(product_id, label, value) for every value cited on a candidate line."""
    out = []
    for line in text.split("\n"):
        m = LINE.match(line)
        if not m:
            continue
        pid, body = m.groups()
        body, _, keep = body.partition(" -> KEEP")
        for part in re.split(r"(?:(?<= ok)|(?<= fail))[;,] ", body):      # some models write "," for ";"
            mm = PART.match(part)
            if mm:
                out.append((pid, mm.group(1), mm.group(2)))
        mm = re.match(r"^ (price|units|growth) (\S+)$", keep)
        if mm:
            out.append((pid, mm.group(1), mm.group(2)))
    return out


def grade(messages: list[dict]) -> dict:
    final = next((m for m in reversed(messages) if m.get("role") == "assistant"), None)
    text = (final or {}).get("content") or ""
    obs, c = observations(messages), Counter()
    for pid, label, value in claims(text):
        seen = obs.get((pid, label), MISSING)
        if seen is MISSING and label not in ("price", "units", "growth", "share") and (pid, "__details__") in obs:
            seen = None                                    # details were returned; this attribute is absent
        if seen is MISSING:
            c["unobserved"] += 1
        elif show(seen) == value:
            c["supported"] += 1
        else:
            c["wrong_value"] += 1
    n = sum(c.values())
    return {"has_working": text.lstrip().startswith("Conditions:"), "claims": n, **{k: c[k] for k in
            ("supported", "wrong_value", "unobserved")}, "fully_grounded": n > 0 and c["supported"] == n}


def summarize(path: str) -> dict:
    t, eps = Counter(), 0
    for line in open(path):
        r = json.loads(line)
        if r.get("endpoint_error") or not r.get("messages"):
            t["episodes_skipped_endpoint_error"] += 1
            continue
        g, eps = grade(r["messages"]), eps + 1
        ok = bool(r["metrics"] and r["metrics"]["strict_success"])
        for k in ("claims", "supported", "wrong_value", "unobserved"):
            t[k] += g[k]
        t["episodes_with_claims"] += g["claims"] > 0
        t["episodes_fully_grounded"] += g["fully_grounded"]
        t["episodes_with_unobserved"] += g["unobserved"] > 0
        t["episodes_with_wrong_value"] += g["wrong_value"] > 0
        t["success_but_not_grounded"] += ok and g["claims"] > 0 and not g["fully_grounded"]
        t["grounded_but_failed"] += (not ok) and g["fully_grounded"]
        t["success"] += ok
    return {"file": path, "episodes": eps, **t,
            "claim_grounding_rate": round(t["supported"] / t["claims"], 4) if t["claims"] else None,
            "episode_grounding_rate": round(t["episodes_fully_grounded"] / t["episodes_with_claims"], 4)
            if t["episodes_with_claims"] else None}


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(json.dumps(summarize(p)))
