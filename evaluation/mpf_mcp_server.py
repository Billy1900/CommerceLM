"""Serve one MPF episode's tools over MCP (stdio, newline-delimited JSON-RPC), for agent CLIs.

Used by run_mpf_codex.py: the CLI agent is the policy, this process is the environment. After every
tool call the episode record (trace, metrics so far) is rewritten to --out, so an agent that never
calls submit_answer is still scored (as no_submission).

  python -m evaluation.mpf_mcp_server --tasks <tasks_hidden.jsonl> --snapshot <sqlite> --task-id <id> --out <json>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from commerce_gym.env import MPFEnv, load_tasks


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--task-id", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-turns", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    env = MPFEnv(a.snapshot, load_tasks(a.tasks), max_turns=a.max_turns)
    obs = env.reset(a.task_id, a.seed)
    tools = [{"name": t["function"]["name"], "description": t["function"]["description"],
              "inputSchema": t["function"]["parameters"]} for t in obs["tools"]]
    out = Path(a.out)

    def save():
        metrics = env.result if env.done else env.verify(None, env.trace, a.task_id)
        out.write_text(json.dumps({"task_id": a.task_id, "done": env.done, "metrics": metrics,
                                   "trace": env.trace}) + "\n")

    def send(msg):
        sys.stdout.write(json.dumps(msg) + "\n")
        sys.stdout.flush()

    save()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        rid, method = req.get("id"), req.get("method")
        if rid is None:                                   # notification
            continue
        if method == "initialize":
            result = {"protocolVersion": (req.get("params") or {}).get("protocolVersion", "2024-11-05"),
                      "capabilities": {"tools": {}}, "serverInfo": {"name": "mpf", "version": "1"}}
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {"tools": tools}
        elif method == "tools/call":
            p = req.get("params") or {}
            if env.done:
                o = {"error": {"code": "episode_over"}}
            else:
                o, *_ = env.step({"name": p.get("name"), "arguments": p.get("arguments")})
                save()
            result = {"content": [{"type": "text", "text": json.dumps(o)}], "isError": False}
        else:
            send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": f"unknown method {method}"}})
            continue
        send({"jsonrpc": "2.0", "id": rid, "result": result})


if __name__ == "__main__":
    main()
