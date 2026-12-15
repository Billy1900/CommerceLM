"""Paraphrase task instructions with a CLI model (Codex) and check that no constraint was lost.

The model only rewrites text: it gets no tools and never sees the hidden spec or the answer. A
paraphrase is accepted only if a static check finds every hard token of the original in it (category,
attribute values, dollar amounts, percentages, unit thresholds, the result limit). Rejected ones keep
the templated instruction and are reported.

  python -m commerce_data.paraphrase_codex --tasks <dir>/templated/tasks_hidden.jsonl --ids <ids.json> \
      --out <dir> --model gpt-6-astra
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import re
import subprocess
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from commerce_data.generate_tasks import write_tasks
from commerce_gym.env import load_tasks

PROMPT = """Rewrite each numbered request below the way a different real online seller might type it to an
assistant. Vary tone, sentence structure and length between requests (some terse, some chatty, some as a
short list). Rules, all mandatory:
- Keep every requirement: the product category (keep its exact name in double quotes), the market, every
  attribute requirement (keep attribute values exactly, in double quotes), every price bound, every sales,
  growth and creator-share threshold with the same number and the same strictness (at least / at most /
  strictly above / inclusive), the ranking rule, the tie-break by product ID ascending, the maximum number
  of results, what to do when fewer qualify or none qualify, and any rule about undefined growth.
- Do not add requirements, do not drop any, do not change any number, do not answer the request.
- Do not use tools or read files. Reply with only a JSON array of objects {"id": ..., "text": ...}.

Requests:
"""


def hard_tokens(task) -> list[str]:
    s = task.spec
    toks = [f'"{s.category}"', str(s.top_k)] + [f'"{v}"' for v in s.attributes.values()]
    for c in (s.price_min_cents, s.price_max_cents):
        if c is not None:
            toks.append(f"{c / 100:.2f}")
    if s.units_30d_gte is not None:
        toks.append(str(s.units_30d_gte))
    for bp in (s.growth_bp_gt, s.top1_share_bp_lte):
        if bp is not None:
            toks.append(f"{bp / 100:g}%")
    return toks


def check(task, text: str) -> list[str]:
    flat = text.replace(",", "").replace("“", '"').replace("”", '"').replace("−", "-")
    missing = [t for t in hard_tokens(task) if t not in flat and t.rstrip("0").rstrip(".") not in flat
               and not (t.endswith("%") and t[:-1] + " percent" in flat)]
    if "ID" not in text and "id" not in text.lower():
        missing.append("tie-break")
    return missing


def ask(batch, model: str, effort: str) -> dict[str, str]:
    prompt = PROMPT + "\n".join(f'{t.task_id}: {t.instruction}' for t in batch)
    with tempfile.TemporaryDirectory(prefix="para_") as d:
        last = Path(d) / "last.txt"
        subprocess.run(["codex", "exec", "--skip-git-repo-check", "--ephemeral", "-s", "read-only", "-C", d,
                        "-m", model, "-c", f'model_reasoning_effort="{effort}"', "-o", str(last), prompt],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                       timeout=900)
        raw = last.read_text() if last.exists() else ""
    m = re.search(r"\[.*\]", raw, flags=re.S)
    try:
        return {x["id"]: x["text"] for x in json.loads(m.group(0))} if m else {}
    except (json.JSONDecodeError, KeyError, TypeError):
        return {}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--ids", required=True, help="JSON list of task ids to paraphrase")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="gpt-6-astra")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--batch", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--keep-split", action="store_true", help="training sets: leave the split unchanged")
    a = ap.parse_args()
    tasks = load_tasks(a.tasks)
    todo = [tasks[i] for i in json.loads(Path(a.ids).read_text())]
    accepted, rejected = {}, {}
    for _ in range(a.rounds):
        pend = [t for t in todo if t.task_id not in accepted]
        if not pend:
            break
        groups = [pend[i:i + a.batch] for i in range(0, len(pend), a.batch)]
        with ThreadPoolExecutor(4) as ex:
            for group, res in zip(groups, ex.map(lambda g: ask(g, a.model, a.effort), groups)):
                for t in group:
                    text = res.get(t.task_id)
                    miss = ["no output"] if not text else check(t, text)
                    if miss:
                        rejected[t.task_id] = {"text": text, "missing": miss}
                    else:
                        accepted[t.task_id] = text
                        rejected.pop(t.task_id, None)
    out = []
    for t in tasks.values():
        if t.task_id in accepted:
            split = t.split if a.keep_split or t.split == "test_ood_category" else "test_paraphrase"
            t = dataclasses.replace(t, instruction=accepted[t.task_id], template_family="PARA", split=split,
                                    provenance={**t.provenance, "paraphrase_model": a.model,
                                                "templated_instruction": t.instruction})
        out.append(t)
    stats = {"n_tasks": len(out), "paraphrased": len(accepted), "paraphrase_rejected": len(rejected),
             "paraphrase_model": a.model, "by_split": dict(Counter(t.split for t in out)),
             "by_family": dict(Counter(t.family for t in out)),
             "by_template": dict(Counter(t.template_family for t in out)),
             "snapshot_id": out[0].snapshot_id, "source": a.tasks}
    write_tasks(out, a.out, stats)
    (Path(a.out) / "paraphrase_rejected.json").write_text(json.dumps(rejected, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
