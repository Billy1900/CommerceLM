"""MPF baseline with a CLI agent (Codex CLI) as the policy; tools are served by mpf_mcp_server.py.

Differences from run_mpf_agent.py, which matter when comparing numbers:
  * the agent runs inside the CLI's own harness and system prompt; our system prompt and the task
    instruction are sent together as the user prompt;
  * the CLI also has a shell tool. It runs in an empty directory, and every episode's event log is
    scanned: any non-MPF tool use marks the episode `contaminated` and it is excluded from scoring.

  python -m evaluation.run_mpf_codex --config configs/mpf/codex_gpt-6-astra.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from commerce_gym.env import SYSTEM_PROMPT, load_tasks
from evaluation.run_mpf_agent import failure_category, summarize

ROOT = Path(__file__).resolve().parents[1]


def run_episode(task, cfg: dict, workdir: Path) -> dict:
    out = workdir / f"{task.task_id}.json"
    events = workdir / f"{task.task_id}.events.jsonl"
    empty = Path(tempfile.mkdtemp(prefix="mpf_codex_"))
    server_args = ["-m", "evaluation.mpf_mcp_server", "--tasks", str(ROOT / cfg["tasks"]),
                   "--snapshot", str(ROOT / cfg["snapshot"]), "--task-id", task.task_id, "--out", str(out),
                   "--max-turns", str(cfg.get("max_turns", 12)), "--seed", str(cfg.get("seed", 0))]
    prompt = (SYSTEM_PROMPT.format(max_turns=cfg.get("max_turns", 12))
              + " Use only the `mpf` tools; do not run shell commands or read files.\n\nRequest: "
              + task.public()["instruction"])
    cmd = ["codex", "exec", "--json", "--skip-git-repo-check", "--ephemeral", "-s", "read-only",
           "-C", str(empty), "-m", cfg["model"],
           "-c", f'model_reasoning_effort="{cfg.get("reasoning_effort", "medium")}"',
           "-c", f'mcp_servers.mpf.command="{sys.executable}"',
           "-c", f"mcp_servers.mpf.args={json.dumps(server_args)}",
           "-c", f'mcp_servers.mpf.cwd="{ROOT}"',
           *cfg.get("extra_args", []), prompt]
    t0, error = time.time(), None
    try:
        with open(events, "w") as ev:
            p = subprocess.run(cmd, stdout=ev, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
                               text=True, timeout=cfg.get("timeout", 900))
        if p.returncode != 0:
            error = f"codex exit {p.returncode}: {p.stderr[-300:]}"
    except subprocess.TimeoutExpired:
        error = "timeout"
    except OSError as e:                                 # e.g. the CLI binary being replaced by a self-update
        error = f"{type(e).__name__}: {e}"
    rec = json.loads(out.read_text()) if out.exists() else None
    if not events.exists():
        events.write_text("")
    other_tools, mcp_calls, usage = [], 0, {}
    for line in events.read_text().splitlines():
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        item = e.get("item") or {}
        if e.get("type") == "item.completed":
            if item.get("type") == "mcp_tool_call":
                mcp_calls += 1
                if item.get("server") != "mpf":
                    other_tools.append(f"mcp:{item.get('server')}")
            elif item.get("type") not in ("agent_message", "reasoning", "error", None):
                other_tools.append(item.get("type"))
        if e.get("type") == "turn.completed":
            u = e.get("usage") or {}
            usage = {"prompt_tokens": usage.get("prompt_tokens", 0) + u.get("input_tokens", 0),
                     "completion_tokens": usage.get("completion_tokens", 0) + u.get("output_tokens", 0)}
    if rec is None or (error and not rec["trace"]):
        return {"task_id": task.task_id, "metrics": None, "category": "endpoint_error",
                "endpoint_error": error or "no episode record", "seconds": round(time.time() - t0, 1)}
    return {"task_id": task.task_id, "metrics": rec["metrics"], "category": failure_category(rec["metrics"]),
            "endpoint_error": None, "cli_error": error, "contaminated": bool(other_tools),
            "other_tools": other_tools, "mcp_calls": mcp_calls, "usage": usage,
            "seconds": round(time.time() - t0, 1), "trace": rec["trace"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    tasks = load_tasks(ROOT / cfg["tasks"])
    ids = cfg.get("task_ids") or [t.task_id for t in tasks.values()
                                  if not cfg.get("splits") or t.split in cfg["splits"]]
    ids = ids[: cfg.get("limit") or None]
    out = ROOT / cfg["out"]
    workdir = out.parent / (out.stem + "_episodes")
    workdir.mkdir(parents=True, exist_ok=True)
    done = {}
    if out.exists():                                     # resume: keep scored episodes
        for line in out.read_text().splitlines():
            r = json.loads(line)
            if r.get("metrics") is not None:
                done[r["task_id"]] = r
    with ThreadPoolExecutor(cfg.get("concurrency", 4)) as ex, open(out, "w") as f:
        records = []
        for rec in ex.map(lambda tid: done.get(tid) or run_episode(tasks[tid], cfg, workdir), ids):
            records.append(rec)
            f.write(json.dumps(rec) + "\n")
            f.flush()
    clean = [r for r in records if r.get("metrics") is not None and not r.get("contaminated")]
    bad = [r for r in records if r.get("metrics") is None]
    summary = {"config": cfg, "episodes": len(records), "contaminated": len(records) - len(clean) - len(bad),
               **summarize(clean + bad, tasks)}
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "config"}, indent=2))


if __name__ == "__main__":
    main()
