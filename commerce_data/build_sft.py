"""Turn verified teacher rollouts into SFT conversations.

Input: rollout records with an environment `trace` and verifier `metrics` (run_mpf_codex.py or
run_mpf_agent.py output). Only episodes the verifier scores as strict successes, and that used no
tool other than the MPF tools, are kept. Each kept episode becomes one conversation in exactly the
message format the evaluation runner feeds the student (system prompt, instruction, one tool call
per assistant turn, tool observations as JSON), so training and evaluation prompts match.

  python -m commerce_data.build_sft --rollouts <rollouts.jsonl> --tasks <tasks_hidden.jsonl> --out <dir>
"""
from __future__ import annotations

import argparse
import random
import json
from collections import Counter
from pathlib import Path

from commerce_gym.env import SYSTEM_PROMPT, load_tasks


SORT_LABEL = {"units_30d_desc": "units_30d, highest first", "growth_30d_desc": "growth_30d, highest first",
              "price_asc": "price, lowest first"}


def working_text(spec, trace: list[dict], style: str = "v2") -> tuple[str, list[str], list[str]] | None:
    """The filter-and-sort working for the final answer, written from the observations in `trace` only.

    Returns (text, ranked top-k ids, spans to exclude from the loss), or None when the trace does not contain a value the working needs.
    Conditions are checked in a fixed order and a candidate's line stops at its first failure.
    style "v2": KEEP lines, a counted "Kept N" list, a full ranking. style "v3" (after the v2 error
    analysis: wrong counts and wrong long rankings): the sort key is on every KEEP line, the kept list
    has no count, and only the top-k are ranked. style "v5" (after v4: rankings fail by swaps of close
    neighbours): v4 plus a pairwise check of neighbours after the ranking; in half of the examples with
    3 or more kept products a flawed ranking comes first, the check marks it, and a correct ranking and
    a clean check follow (the flawed line is excluded from the loss). style "v6" (after v5: on a failed
    check the model often rewrote the same ranking, repeating until the token limit): as v5, but a failed
    check is followed by a "Fix" line naming each failing pair to swap, and the next ranking applies
    exactly those swaps. "v7" (handled in to_messages; after the 8j/8k error analysis: on paraphrased
    instructions the model sometimes never looks up the attributes it must check): the v6 working, and
    the first turn states the conditions, the ranking rule and the tools to use before its tool call.
    "v8" (after the capability hold-out, 8n: a strict ">" was judged as ">=", and after an unseen tool
    error the failed observation was cited): v7, and every check names its comparison ("growth 0.17 >
    0.17 fail"), every candidate line names the observations its values were read from, and the answer
    cites exactly those. style "v4" (after v3: picking the top-k directly was
    worse than ranking everything): as v3, but with the full ranking of v2."""
    price, attrs, sales, share, src = {}, {}, {}, {}, {}
    for st in trace:
        res = st["result"] if isinstance(st["result"], dict) else {}
        if st["name"] == "product_search":
            for x in res.get("results") or []:
                price[x["product_id"]] = x["price_usd"]
                src[(x["product_id"], "search")] = st.get("obs_id")
        elif st["name"] == "get_product_details":
            for x in res.get("products") or []:
                attrs[x["product_id"]] = x["attributes"]
                src[(x["product_id"], "details")] = st.get("obs_id")
        elif st["name"] == "get_sales_metrics":
            for x in res.get("metrics") or []:
                sales[x["product_id"]] = x
                src[(x["product_id"], "sales")] = st.get("obs_id")
        elif st["name"] == "get_creator_metrics":
            for x in res.get("metrics") or []:
                share[x["product_id"]] = x["top1_creator_share"]
                src[(x["product_id"], "creators")] = st.get("obs_id")
    v8, cited = style == "v8", {}
    bp = lambda r: None if r is None else round(r * 10000)
    conds = []
    lo, hi = spec.price_min_cents, spec.price_max_cents
    if lo is not None or hi is not None:
        conds.append("price " + (f"{lo / 100:.2f}-{hi / 100:.2f}" if lo is not None and hi is not None
                                 else f">= {lo / 100:.2f}" if lo is not None else f"<= {hi / 100:.2f}"))
    for k, v in sorted(spec.attributes.items()):
        conds.append(f'{k} = "{v}"')
    if spec.units_30d_gte is not None:
        conds.append(f"units_30d >= {spec.units_30d_gte}")
    if spec.growth_bp_gt is not None:
        conds.append(f"growth_30d > {spec.growth_bp_gt / 10000:g}")
    elif spec.sort == "growth_30d_desc":
        conds.append("growth_30d not null")
    if spec.top1_share_bp_lte is not None:
        conds.append(f"top1_creator_share <= {spec.top1_share_bp_lte / 10000:g}")
    lines = ["Conditions: " + ("; ".join(conds) if conds else "none") + ".",
             f"Rank by {SORT_LABEL[spec.sort]}, then product_id ascending. Keep at most {spec.top_k}.",
             f"Check each candidate ({len(price)}):"]
    kept, no_loss = [], []
    name = {"price_asc": "price", "units_30d_desc": "units", "growth_30d_desc": "growth"}[spec.sort]
    fmt = (lambda v: f"{v:.2f}") if spec.sort == "price_asc" and style != "v2" else str

    for pid in sorted(price):
        parts, ok, used = [], True, {"search"}

        def check(label, value, passed, rel="", source="search"):
            nonlocal ok
            used.add(source)
            parts.append(f"{label} {'null' if value is None else value} "
                         + (rel + " " if v8 else "") + ("ok" if passed else "fail"))
            ok = passed

        cents = round(price[pid] * 100)
        if lo is not None or hi is not None:
            check("price", f"{price[pid]:.2f}", (lo is None or cents >= lo) and (hi is None or cents <= hi),
                  f"in {lo / 100:.2f}-{hi / 100:.2f}" if lo is not None and hi is not None
                  else f">= {lo / 100:.2f}" if lo is not None else f"<= {hi / 100:.2f}")
        for k, v in sorted(spec.attributes.items()):
            if not ok:
                break
            if pid not in attrs:
                return None
            check(k, attrs[pid].get(k), attrs[pid].get(k) == v, f"= {v}", "details")
        need_sales = spec.needs_sales()
        if ok and need_sales and pid not in sales:
            return None
        if ok and spec.units_30d_gte is not None:
            check("units", sales[pid]["units_30d"], sales[pid]["units_30d"] >= spec.units_30d_gte,
                  f">= {spec.units_30d_gte}", "sales")
        if ok and spec.growth_bp_gt is not None:
            g = sales[pid]["growth_30d"]
            check("growth", g, g is not None and bp(g) > spec.growth_bp_gt, f"> {spec.growth_bp_gt / 10000:g}", "sales")
        elif ok and spec.sort == "growth_30d_desc":
            g = sales[pid]["growth_30d"]
            check("growth", g, g is not None, "present", "sales")
        if ok and spec.top1_share_bp_lte is not None:
            if pid not in share:
                return None
            check("share", share[pid], share[pid] is not None and bp(share[pid]) <= spec.top1_share_bp_lte,
                  f"<= {spec.top1_share_bp_lte / 10000:g}", "creators")
        if ok:
            key = (price[pid] if spec.sort == "price_asc" else
                   sales[pid]["units_30d"] if spec.sort == "units_30d_desc" else sales[pid]["growth_30d"])
            kept.append((pid, key))
        keep = "" if not ok else " -> KEEP" if style == "v2" else f" -> KEEP {name} {fmt(kept[-1][1])}"
        if ok and spec.sort != "price_asc":
            used.add("sales")
        cited[pid] = sorted({src[(pid, u)] for u in used}, key=lambda o: int(o[1:])) if v8 else []
        lines.append(pid + (f" [{', '.join(cited[pid])}]" if v8 else "") + ": "
                     + ("; ".join(parts) if parts else "no conditions") + keep)
    if style == "v2":
        lines.append(f"Kept {len(kept)}" + (": " + ", ".join(f"{p} ({name} {k})" for p, k in kept) if kept else "."))
    else:
        lines.append("Kept: " + (", ".join(f"{p} ({fmt(k)})" for p, k in kept) if kept else "none"))
    ranked = sorted(kept, key=(lambda x: (round(x[1] * 100), x[0])) if spec.sort == "price_asc"
                    else (lambda x: (-(x[1] if spec.sort == "units_30d_desc" else bp(x[1])), x[0])))
    if len(kept) > 1 and style == "v2":
        lines.append("Ranked: " + ", ".join(f"{p} ({k})" for p, k in ranked))
    elif len(kept) > 1 and style == "v4":
        lines.append("Ranked: " + ", ".join(f"{p} ({fmt(k)})" for p, k in ranked))
    elif len(kept) > 1 and style in ("v5", "v6", "v8"):
        show = lambda lst: "Ranked: " + ", ".join(f"{p} ({fmt(k)})" for p, k in lst)
        op = "<=" if spec.sort == "price_asc" else ">="
        order = {p: i for i, (p, _) in enumerate(ranked)}

        def check(lst):
            parts = []
            for (pa, ka), (pb, kb) in zip(lst, lst[1:]):
                verdict = "ok" if order[pa] < order[pb] else "NO"
                parts.append(f"{fmt(ka)}={fmt(kb)} tie {pa}<{pb} {verdict}" if fmt(ka) == fmt(kb)
                             else f"{fmt(ka)}{op}{fmt(kb)} {verdict}")
            return "Check: " + "; ".join(parts)

        rng = random.Random(spec.key())
        if len(ranked) >= 3 and rng.random() < 0.5:      # a flawed first attempt, found by the check
            draft, r = list(ranked), rng.random()
            i = rng.randrange(len(draft) - 1)
            draft[i], draft[i + 1] = draft[i + 1], draft[i]
            if r > 0.6 and len(draft) >= 4:              # a second swap or a two-place move
                j = rng.randrange(len(draft) - 1)
                draft[j], draft[j + 1] = draft[j + 1], draft[j]
            if draft != ranked:
                no_loss.append(show(draft))               # never train the model to write the flawed line
                lines += [show(draft), check(draft)]
                while style in ("v6", "v8"):                      # name each failing pair, swap it, check again
                    bad = [(a, b) for a, b in zip(draft, draft[1:]) if order[a[0]] > order[b[0]]]
                    for a, b in bad:
                        i, j = draft.index(a), draft.index(b)
                        draft[i], draft[j] = b, a
                    lines.append("Fix: " + "; ".join(f"swap {a[0]} ({fmt(a[1])}) and {b[0]} ({fmt(b[1])})"
                                                     for a, b in bad))
                    if draft == ranked:
                        break
                    lines += [show(draft), check(draft)]
        lines += [show(ranked), check(ranked)]
    elif len(kept) > 1:
        lines.append(f"Top {min(spec.top_k, len(kept))} by {name}: "
                     + ", ".join(f"{p} ({fmt(k)})" for p, k in ranked[: spec.top_k]))
    top = [p for p, _ in ranked[: spec.top_k]]
    lines.append("Answer: " + (", ".join(top) if top else "empty list"))
    if v8:
        no_loss = no_loss + [{"evidence": {p: cited[p] for p in top}}]     # for to_messages; not a text span
    return "\n".join(lines), top, no_loss


def to_messages(task, trace: list[dict], max_turns: int, working: str | None = None) -> list[dict] | None:
    msgs = [{"role": "system", "content": SYSTEM_PROMPT.format(max_turns=max_turns)},
            {"role": "user", "content": task.public()["instruction"]}]
    for i, step in enumerate(trace):
        call_id = f"call_{i + 1}"
        msgs.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": call_id, "type": "function",
             "function": {"name": step["name"], "arguments": step["arguments"]}}]})
        if step["name"] == "submit_answer":
            if working:
                w = working_text(task.spec, trace, "v6" if working == "v7" else working)
                if w is not None and working == "v8":      # cite exactly the observations named on each line
                    ev = w[2][-1]["evidence"]
                    w = (w[0], w[1], w[2][:-1])
                    msgs[-1]["tool_calls"][0]["function"]["arguments"] = {
                        "products": [{"product_id": p, "evidence": ev[p]} for p in w[1]]}
                submitted = [p["product_id"] for p in step["arguments"]["products"]]
                if w is None or w[1] != submitted:
                    return None                      # the working cannot be derived from this trace
                msgs[-1]["content"] = w[0]
                if w[2]:
                    msgs[-1]["no_loss"] = w[2]            # text spans the trainer must not learn
                if working in ("v7", "v8"):               # a plan before the first tool call
                    used = list(dict.fromkeys(st["name"] for st in trace if st["name"] != "submit_answer"))
                    msgs[2]["content"] = "\n".join(w[0].split("\n")[:2] + ["Lookups: " + ", ".join(used) + "."])
            break
        obs = {"obs_id": step["obs_id"], "tool": step["name"], **step["result"]}
        msgs.append({"role": "tool", "tool_call_id": call_id, "content": json.dumps(obs)})
    return msgs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-turns", type=int, default=12)
    ap.add_argument("--working", choices=["v2", "v3", "v4", "v5", "v6", "v7", "v8"], default=None,
                    help="write the filter-and-sort working as the text of the final turn")
    a = ap.parse_args()
    tasks = load_tasks(a.tasks)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    drop, kept = Counter(), {"train": [], "val": []}
    for line in open(a.rollouts):
        r = json.loads(line)
        m = r.get("metrics")
        if m is None:
            drop["no_record"] += 1
        elif r.get("contaminated"):
            drop["used_other_tools"] += 1
        elif not m["strict_success"]:
            drop[r.get("category", "not_strict_success")] += 1
        elif not r["trace"] or r["trace"][-1]["name"] != "submit_answer":
            drop["no_final_submit"] += 1
        else:
            t = tasks[r["task_id"]]
            msgs = to_messages(t, r["trace"], a.max_turns, a.working)
            if msgs is None:
                drop["working_not_derivable"] += 1
                continue
            kept[t.split].append({"task_id": t.task_id, "family": t.family, "split": t.split,
                                  "snapshot_id": t.snapshot_id, "messages": msgs})
    for split, rows in kept.items():
        with open(out / f"{split}.jsonl", "w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
    stats = {"rollouts": a.rollouts, "tasks": a.tasks, "working": a.working, "kept": {k: len(v) for k, v in kept.items()},
             "dropped": dict(drop),
             "by_family": dict(Counter(r["family"] for v in kept.values() for r in v)),
             "assistant_turns": sum(sum(m["role"] == "assistant" for m in r["messages"])
                                    for v in kept.values() for r in v)}
    (out / "manifest.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
