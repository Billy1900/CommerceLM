"""Raw-completion rollouts for RL: the policy's exact output text is kept for every turn.

The chat endpoint returns parsed messages, from which the generated tokens cannot be recovered exactly.
Here the prompt is rendered with the model's chat template (non-thinking), sent to /v1/completions, and
the tool call is parsed from the raw text. Each turn is stored as (prompt, target), the same form the
SFT trainer uses, so a policy-gradient update scores exactly the tokens that were sampled.

Diagnostic CLI (no training): sample G rollouts per task and report pass@1 against pass@G.
  python -m training.rollout --config configs/rl/diag_v4.json
"""
from __future__ import annotations

import argparse
import json
import random
import re
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from commerce_gym.env import MPFEnv, load_tasks
from commerce_gym.rewards import rl_reward

IM_END = "<|im_end|>"
CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)


def completions(base_url: str, timeout: int = 900):
    def call(payload: dict) -> dict:
        req = urllib.request.Request(base_url.rstrip("/") + "/completions", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json", "Authorization": "Bearer none"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    return call


def parse_turn(raw: str) -> tuple[str, list[dict | None]]:
    """(text before the first tool call, tool calls). A call that is not valid JSON is None."""
    calls = []
    for body in CALL_RE.findall(raw):
        try:
            c = json.loads(body)
            calls.append(c if isinstance(c, dict) else None)
        except json.JSONDecodeError:
            calls.append(None)
    return raw.split("<tool_call>")[0].strip(), calls


class Renderer:
    def __init__(self, tok, tools):
        self.tok, self.tools = tok, tools

    def __call__(self, messages) -> str:
        return self.tok.apply_chat_template(messages, tools=self.tools, tokenize=False,
                                            add_generation_prompt=True, enable_thinking=False)


def run_episode(env: MPFEnv, task_id: str, render, complete, gen: dict, seed: int = 0) -> dict:
    obs = env.reset(task_id, 0)
    messages = [{"role": "system", "content": obs["system_prompt"]},
                {"role": "user", "content": obs["instruction"]}]
    turns, gen_tokens, n_call = [], 0, 0
    while not env.done:
        prompt = render(messages)
        resp = complete({**gen, "prompt": prompt, "seed": seed * 1000 + len(turns), "stop": [IM_END],
                         "skip_special_tokens": False})
        ch = resp["choices"][0]
        raw = ch["text"].replace(IM_END, "")
        gen_tokens += (resp.get("usage") or {}).get("completion_tokens", 0)
        turns.append({"prompt": prompt, "target": raw + (IM_END if ch.get("finish_reason") != "length" else "")})
        content, calls = parse_turn(raw)
        tool_calls = []
        for c in calls:
            n_call += 1
            tool_calls.append({"id": f"call_{n_call}", "type": "function", "function": {
                "name": (c or {}).get("name") or "invalid", "arguments": (c or {}).get("arguments") or {}}})
        messages.append({"role": "assistant", "content": content,
                         **({"tool_calls": tool_calls} if tool_calls else {})})
        if not calls:
            o, *_ = env.step({"name": None, "arguments": None})
            if not env.done:
                messages.append({"role": "user", "content":
                                 "No tool call was received. Call a tool, or call submit_answer to finish. "
                                 + json.dumps(o)})
            continue
        for c, tc in zip(calls, tool_calls):
            if env.done:
                messages.append({"role": "tool", "tool_call_id": tc["id"],
                                 "content": json.dumps({"error": {"code": "episode_over"}})})
                continue
            o, *_ = env.step({"name": (c or {}).get("name"), "arguments": (c or {}).get("arguments")})
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": json.dumps(o)})
    m = env.result
    sub = env.trace[-1]["arguments"] if env.trace and env.trace[-1]["name"] == "submit_answer" else None
    prods = (sub or {}).get("products") if isinstance(sub, dict) else None
    n_ev = [len(p.get("evidence") or []) for p in prods] if isinstance(prods, list) and all(
        isinstance(p, dict) for p in prods) else []
    answer = [p.get("product_id") for p in prods] if n_ev or prods == [] else None
    return {"task_id": task_id, "metrics": m, "reward": rl_reward(m), "turns": turns, "messages": messages, "answer": answer,
            "gen_tokens": gen_tokens, "evidence_per_product": sum(n_ev) / len(n_ev) if n_ev else None,
            "final_has_working": turns[-1]["target"].lstrip().startswith("Conditions:")}


class Pool:
    """Environments for tasks that live on several snapshots."""

    def __init__(self, task_files: list[str], snapshots: dict[str, str], max_turns: int = 12):
        self.tasks = {}
        for f in task_files:
            self.tasks.update(load_tasks(f))
        self.max_turns = max_turns
        self.base = {sid: MPFEnv(path, {k: t for k, t in self.tasks.items() if t.snapshot_id == sid})
                     for sid, path in snapshots.items()}

    def env(self, task_id: str) -> MPFEnv:
        b = self.base[self.tasks[task_id].snapshot_id]
        return MPFEnv(None, b.tasks, max_turns=self.max_turns, share_from=b)


def sample(pool: Pool, jobs: list[tuple[str, int]], render, complete, gen: dict, concurrency: int) -> list[dict]:
    """jobs: (task_id, sample index). Failed requests are returned with metrics None."""
    def work(job):
        tid, k = job
        env = pool.env(tid)
        try:
            return {**run_episode(env, tid, render, complete, gen, seed=gen.get("seed", 0) * 100 + k), "k": k}
        except Exception as e:                           # endpoint failure
            return {"task_id": tid, "k": k, "metrics": None, "error": f"{type(e).__name__}: {e}"}
        finally:
            env.close()
    with ThreadPoolExecutor(concurrency) as ex:
        return list(ex.map(work, jobs))


def vote_stats(groups: dict[str, list[dict]]) -> dict:
    """Plurality vote over the submitted ID lists of a task's samples (ties: lowest sample index).
    The voted answer is scored by the first sample that submitted it, evidence included."""
    if not groups or max(len(g) for g in groups.values()) < 2:
        return {}
    strict = correct = share = 0
    for gs in groups.values():
        gs = sorted(gs, key=lambda r: r["k"])
        keys = [json.dumps(r.get("answer")) for r in gs]
        top = max(dict.fromkeys(keys), key=lambda k: (keys.count(k), -keys.index(k)))
        rep = gs[keys.index(top)]
        strict += rep["metrics"]["strict_success"]
        correct += rep["metrics"]["answer_correct"]
        share += keys.count(top) / len(keys)
    n = len(groups)
    return {"vote_strict": round(strict / n, 4), "vote_answer_correct": round(correct / n, 4),
            "mean_plurality_share": round(share / n, 4)}


def group_stats(records: list[dict]) -> dict:
    groups = {}
    for r in records:
        if r["metrics"] is not None:
            groups.setdefault(r["task_id"], []).append(r)
    n = len(groups)
    ok = {t: [g["metrics"]["strict_success"] for g in gs] for t, gs in groups.items()}
    rew = {t: [g["reward"] for g in gs] for t, gs in groups.items()}
    flat = [x for v in ok.values() for x in v]
    ev = [r["evidence_per_product"] for r in records if r.get("evidence_per_product") is not None]
    return {"tasks": n, "episodes": len(flat), "endpoint_errors": sum(r["metrics"] is None for r in records),
            "pass_at_1": round(sum(flat) / max(len(flat), 1), 4),
            "pass_at_G": round(sum(any(v) for v in ok.values()) / max(n, 1), 4),
            "all_pass": round(sum(all(v) for v in ok.values()) / max(n, 1), 4),
            "mixed_success_groups": round(sum(any(v) and not all(v) for v in ok.values()) / max(n, 1), 4),
            "groups_with_reward_variance": round(sum(max(v) - min(v) > 1e-9 for v in rew.values()) / max(n, 1), 4),
            "mean_reward": round(sum(x for v in rew.values() for x in v) / max(len(flat), 1), 4),
            "mean_gen_tokens": round(sum(r["gen_tokens"] for r in records if r["metrics"]) / max(len(flat), 1), 1),
            "mean_evidence_per_product": round(sum(ev) / max(len(ev), 1), 3),
            "final_turn_has_working": round(sum(r["final_has_working"] for r in records if r["metrics"])
                                            / max(len(flat), 1), 4),
            **vote_stats(groups),
            "outcomes_of_failures": dict(Counter(
                r["metrics"]["failure_gate"] or ("answer_correct_evidence_incomplete" if r["metrics"]["answer_correct"]
                                                 else "wrong_list")
                for r in records if r["metrics"] and not r["metrics"]["strict_success"]).most_common())}


def main():
    from transformers import AutoTokenizer
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    tok = AutoTokenizer.from_pretrained(cfg["model"], revision=cfg.get("revision"))
    render = Renderer(tok, json.loads(Path(cfg["tools"]).read_text()))
    pool = Pool(cfg["tasks"], cfg["snapshots"])
    ids = sorted(pool.tasks)
    random.Random(cfg.get("task_seed", 0)).shuffle(ids)
    ids = ids[: cfg.get("limit") or None]
    out = Path(cfg["out"])
    out.parent.mkdir(parents=True, exist_ok=True)
    report = {}
    for name, run in cfg["runs"].items():
        jobs = [(t, k) for t in ids for k in range(run["samples"])]
        recs = sample(pool, jobs, render, completions(cfg["base_url"]), run["generation"], cfg.get("concurrency", 32))
        with open(out.with_name(out.stem + f"_{name}.jsonl"), "w") as f:
            for r in recs:
                f.write(json.dumps({k: v for k, v in r.items() if k not in ("turns", "messages")}) + "\n")
        report[name] = group_stats(recs)
        print(name, json.dumps(report[name]), flush=True)
    out.write_text(json.dumps({"config": cfg, "report": report}, indent=2) + "\n")


if __name__ == "__main__":
    main()
