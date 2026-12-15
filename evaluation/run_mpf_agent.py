"""Run an LLM agent (any OpenAI-compatible chat endpoint with tool calling) on MPF tasks.

Not yet executed against a real model: validated only with a scripted fake endpoint
(tests/test_agent_runner.py). Standard library only.
"""
from __future__ import annotations

import argparse
import json
import random
import time
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from commerce_gym.env import MPFEnv, load_tasks


def http_chat(base_url: str, api_key: str, timeout: int = 600):
    def chat(payload: dict) -> dict:
        req = urllib.request.Request(
            base_url.rstrip("/") + "/chat/completions", data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    return chat


def run_episode(env: MPFEnv, task_id: str, chat, gen: dict, seed: int = 0,
                system_prompt_suffix: str = "") -> dict:
    """One episode. `chat(payload) -> response` follows the OpenAI chat-completions shape.

    `system_prompt_suffix` is appended to the environment's system prompt (prompt ablations only)."""
    obs = env.reset(task_id, seed)
    system = obs["system_prompt"] + (" " + system_prompt_suffix if system_prompt_suffix else "")
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": obs["instruction"]}]
    usage = Counter()
    model_calls, no_tool_call_turns, bad_json_args, error = 0, 0, 0, None
    t0 = time.time()
    while not env.done:
        try:
            resp = chat({**gen, "messages": messages, "tools": obs["tools"], "tool_choice": "auto"})
        except Exception as e:                       # endpoint failure: recorded, not scored as model error
            error = f"{type(e).__name__}: {e}"
            break
        model_calls += 1
        for k in ("prompt_tokens", "completion_tokens"):
            usage[k] += (resp.get("usage") or {}).get(k, 0) or 0
        msg = resp["choices"][0]["message"]
        calls = msg.get("tool_calls") or []
        # Reasoning text is not fed back (Qwen3 guidance); only content and tool calls are kept.
        messages.append({"role": "assistant", "content": msg.get("content") or "",
                         **({"tool_calls": calls} if calls else {})})
        if not calls:
            no_tool_call_turns += 1
            o, *_ = env.step({"name": None, "arguments": None})
            if not env.done:
                messages.append({"role": "user", "content":
                                 "No tool call was received. Call a tool, or call submit_answer to finish. "
                                 + json.dumps(o)})
            continue
        for c in calls:
            if env.done:                             # calls after the terminal one are ignored
                messages.append({"role": "tool", "tool_call_id": c.get("id", ""),
                                 "content": json.dumps({"error": {"code": "episode_over"}})})
                continue
            fn = c.get("function") or {}
            raw = fn.get("arguments")
            try:
                args = json.loads(raw) if isinstance(raw, str) else raw
            except json.JSONDecodeError:
                args, bad_json_args = None, bad_json_args + 1
            o, *_ = env.step({"name": fn.get("name"), "arguments": args})
            messages.append({"role": "tool", "tool_call_id": c.get("id", ""), "content": json.dumps(o)})
    metrics = env.result if env.done else env.verify(None, env.trace, task_id)
    return {"task_id": task_id, "metrics": metrics, "category": failure_category(metrics, error),
            "model_calls": model_calls, "no_tool_call_turns": no_tool_call_turns,
            "bad_json_arguments": bad_json_args, "endpoint_error": error, "usage": dict(usage),
            "seconds": round(time.time() - t0, 3), "messages": messages, "trace": env.trace}


def failure_category(m: dict, endpoint_error: str | None = None) -> str:
    """Mutually exclusive outcome label, most specific first."""
    if endpoint_error:
        return "endpoint_error"
    if m["strict_success"]:
        return "success"
    if m["failure_gate"]:
        return m["failure_gate"]
    if m["answer_correct"]:
        return "evidence_incomplete"
    if m["constraint_score"] < 1:
        return "constraint_violation"        # returned a product that breaks a hard constraint
    if m["recall"] == 1 and m["precision"] == 1:
        return "wrong_order"
    if m["precision"] == 1:
        return "missed_items"                # all returned items belong, but some are missing
    return "wrong_selection"                 # eligible products, but not the top-k


def bootstrap_ci(values: list[float], n: int = 2000, seed: int = 0) -> tuple[float, float]:
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(n))
    return (round(means[int(0.025 * n)], 4), round(means[int(0.975 * n) - 1], 4))


def summarize(records: list[dict], tasks: dict) -> dict:
    def block(rs):
        ok = [float(r["metrics"]["strict_success"]) for r in rs]
        n = len(rs)
        calls = sum(r["metrics"]["tool_calls"] for r in rs)
        return {"n": n, "strict_asr": round(sum(ok) / n, 4), "strict_asr_ci95": bootstrap_ci(ok),
                "answer_correct": round(sum(r["metrics"]["answer_correct"] for r in rs) / n, 4),
                "mean_reward": round(sum(r["metrics"]["reward"] for r in rs) / n, 4),
                "mean_tool_calls": round(calls / n, 2),
                "invalid_tool_call_rate": round(sum(r["metrics"]["invalid_tool_calls"] for r in rs) / max(calls, 1), 4),
                "mean_prompt_tokens": round(sum(r["usage"].get("prompt_tokens", 0) for r in rs) / n, 1),
                "mean_completion_tokens": round(sum(r["usage"].get("completion_tokens", 0) for r in rs) / n, 1),
                "outcomes": dict(Counter(r["category"] for r in rs).most_common())}
    scored = [r for r in records if not r["endpoint_error"]]
    out = {"overall": block(scored) if scored else {}, "endpoint_errors": len(records) - len(scored)}
    for name, key in (("by_family", lambda t: t.family), ("by_split", lambda t: t.split)):
        groups = defaultdict(list)
        for r in scored:
            groups[key(tasks[r["task_id"]])].append(r)
        out[name] = {k: block(v) for k, v in sorted(groups.items())}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, help="JSON run config, see configs/mpf/")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    tasks = load_tasks(cfg["tasks"])
    ids = [t.task_id for t in tasks.values() if not cfg.get("splits") or t.split in cfg["splits"]]
    ids = ids[: cfg.get("limit") or None]
    chat = http_chat(cfg["base_url"], cfg.get("api_key", "none"))
    out = Path(cfg["out"])
    out.parent.mkdir(parents=True, exist_ok=True)

    base = MPFEnv(cfg["snapshot"], tasks)          # snapshot is loaded once and shared by all episodes

    def work(tid):
        env = MPFEnv(cfg["snapshot"], tasks, max_turns=cfg.get("max_turns", 12), share_from=base)
        try:
            return run_episode(env, tid, chat, cfg["generation"], cfg.get("seed", 0),
                               cfg.get("system_prompt_suffix", ""))
        finally:
            env.close()

    with ThreadPoolExecutor(cfg.get("concurrency", 8)) as ex, open(out, "w") as f:
        records = []
        for rec in ex.map(work, ids):
            records.append(rec)
            f.write(json.dumps(rec) + "\n")
            f.flush()
    summary = {"config": cfg, **summarize(records, tasks)}
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "config"}, indent=2))


if __name__ == "__main__":
    main()
