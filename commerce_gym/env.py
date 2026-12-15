"""Episode contract for MPF: reset / step / verify (section 8.2 of the specification)."""
from __future__ import annotations

import copy
import json
from pathlib import Path

from . import TOOL_SCHEMA_VERSION, VERIFIER_ID
from . import oracle as oracle_mod
from .snapshot import open_readonly, read_meta
from .tasks import Task
from .tools import TOOL_NAMES, TOOL_SCHEMAS, ToolBox, ToolError
from .verifier import verify

DEFAULT_MAX_TURNS = 12

SYSTEM_PROMPT = (
    "You are a product-scouting agent for a merchant. Work only from the tools provided, which read a "
    "fixed market snapshot. Never invent product IDs or metric values. Every tool result has an obs_id. "
    "Finish by calling submit_answer with the ranked products; for each product, list in `evidence` the "
    "obs_id of every tool result that supports it (search or details for category, market and price; "
    "details for attributes; sales metrics; creator metrics, whichever the request depends on). "
    "A tool may fail with a retryable error; if so, call it again. "
    "You have at most {max_turns} tool calls including the final submit_answer."
)


def load_tasks(path: str | Path) -> dict[str, Task]:
    tasks = {}
    with open(path) as f:
        for line in f:
            if line.strip():
                t = Task.from_json(json.loads(line))
                tasks[t.task_id] = t
    return tasks


class MPFEnv:
    """One environment instance serves one episode at a time over an immutable snapshot."""

    def __init__(self, snapshot_path: str | Path, tasks: dict[str, Task], max_turns: int = DEFAULT_MAX_TURNS,
                 share_from: "MPFEnv | None" = None):
        """`share_from`: reuse another env's loaded snapshot (read-only, safe across threads), so that
        many concurrent episodes do not each re-read the database."""
        self._owns_con = share_from is None
        if share_from is None:
            self.con = open_readonly(snapshot_path)
            self.meta = read_meta(self.con)
            self.toolbox = ToolBox(self.con, self.meta["as_of"])
        else:
            self.con, self.meta, self.toolbox = share_from.con, share_from.meta, share_from.toolbox
        self.tasks = tasks
        self.max_turns = max_turns
        self.known_ids = set(self.toolbox.products)
        self._task: Task | None = None

    # -- episode -------------------------------------------------------------
    def reset(self, task_id: str, seed: int = 0) -> dict:
        task = self.tasks[task_id]
        if task.snapshot_id != self.meta["snapshot_id"]:
            raise ValueError(f"task {task_id} belongs to snapshot {task.snapshot_id}, "
                             f"not {self.meta['snapshot_id']}")
        self._task, self.seed = task, seed
        self.trace: list[dict] = []
        self.turn, self.done, self.final_answer, self.result = 0, False, None, None
        self._calls: dict[str, int] = {}
        self._faults = {(f["tool"], f["call_index"]) for f in task.fault_plan}
        return {**task.public(), "system_prompt": SYSTEM_PROMPT.format(max_turns=self.max_turns),
                "tools": copy.deepcopy(TOOL_SCHEMAS), "tool_schema_version": TOOL_SCHEMA_VERSION,
                "limits": {"max_turns": self.max_turns}}

    def step(self, action: dict) -> tuple[dict, float, bool, dict]:
        """`action` = {"name": tool name, "arguments": object}. Every call costs one turn."""
        if self._task is None or self.done:
            raise RuntimeError("call reset() before step(); the episode is over")
        self.turn += 1
        obs_id = f"o{self.turn}"
        name = action.get("name") if isinstance(action, dict) else None
        args = action.get("arguments") if isinstance(action, dict) else None
        info: dict = {"turn": self.turn, "invalid_action": False}

        if name == "submit_answer":
            self.final_answer = args if args is not None else {}   # submitted, but malformed
            self._record(obs_id, name, args, {"status": "submitted"})
            return self._finish(obs_id, info)

        try:
            if not isinstance(name, str) or name not in TOOL_NAMES:
                raise ToolError("unknown_tool", f"no tool named {name!r}; available: {TOOL_NAMES}")
            if not isinstance(args, dict):
                raise ToolError("invalid_arguments", "arguments must be a JSON object")
            n = self._calls.get(name, 0) + 1
            self._calls[name] = n
            if (name, n) in self._faults:
                raise ToolError("transient_unavailable", "temporary failure, retry the same call", True)
            result = self.toolbox.call(name, args)
        except ToolError as e:
            result = e.to_obs()
            info["invalid_action"] = e.code != "transient_unavailable"
        self._record(obs_id, name, args, result)
        obs = {"obs_id": obs_id, "tool": name, **result}
        if self.turn >= self.max_turns:
            obs["notice"] = "turn budget exhausted"
            _, reward, _, info = self._finish(obs_id, info)
            return obs, reward, True, info
        return obs, 0.0, False, info

    def _record(self, obs_id, name, args, result):
        self.trace.append({"obs_id": obs_id, "turn": self.turn, "name": name,
                           "arguments": copy.deepcopy(args), "result": result})

    def _finish(self, obs_id: str, info: dict):
        self.done = True
        self.result = self.verify(self.final_answer, self.trace, self._task.task_id)
        info["metrics"] = self.result
        return {"obs_id": obs_id, "status": "episode_over"}, self.result["reward"], True, info

    # -- scoring -------------------------------------------------------------
    def verify(self, final_answer, trace: list[dict], task_id: str) -> dict:
        """Independent scorer: recomputes the oracle from the snapshot, never trusts the stored list."""
        task = self.tasks[task_id]
        orc = oracle_mod.solve(self.con, task.as_of, task.spec)
        if orc.expected_ids != task.expected_product_ids:
            raise RuntimeError(f"stored oracle for {task_id} disagrees with the snapshot")
        m = verify(final_answer, trace, task.spec, orc, self.known_ids)
        calls = [s for s in trace if s["name"] != "submit_answer"]
        m.update({"verifier_id": VERIFIER_ID, "task_id": task_id, "family": task.family,
                  "tool_calls": len(calls),
                  "error_observations": sum("error" in s["result"] for s in calls),
                  "invalid_tool_calls": sum(
                      "error" in s["result"] and s["result"]["error"]["code"] != "transient_unavailable"
                      for s in calls)})
        return m

    def close(self):
        if self._owns_con:
            self.con.close()
