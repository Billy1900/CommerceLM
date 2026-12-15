"""RL reward for MPF episodes, computed from verifier metrics only (rl_reward_v1).

  strict success                                   -> 1.0
  failure gate (no submission, malformed answer,
  too many products, duplicate or fabricated IDs)  -> 0.0
  otherwise                                        -> 0.7 * (0.6 nDCG + 0.25 constraint + 0.15 evidence)
  each invalid tool call                           -> -0.02

Partial credit is capped at 0.7, so no near miss outscores a strict success. An empty list for a task
with a non-empty answer scores 0 on all three terms in the verifier, so it earns nothing here.
"""
from __future__ import annotations

PARTIAL_CAP = 0.7
PARTIAL_WEIGHTS = {"ndcg": 0.6, "constraint_score": 0.25, "evidence_score": 0.15}
INVALID_CALL_COST = 0.02
REWARD_ID = "rl_reward_v1"


def rl_reward(m: dict, binary: bool = False) -> float:
    """`m` is the verifier's metrics dict (with the tool-call counters the environment adds)."""
    cost = INVALID_CALL_COST * m.get("invalid_tool_calls", 0)
    if m["strict_success"]:
        return 1.0 - cost
    if binary or m["failure_gate"]:
        return 0.0 - cost
    return PARTIAL_CAP * sum(w * m[k] for k, w in PARTIAL_WEIGHTS.items()) - cost
