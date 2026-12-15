"""Independent scorer for MPF episodes (verifier id mpf_v1).

Strict success (the primary metric) requires all of:
  - a well-formed answer with no duplicate and no unknown product IDs
  - the submitted ID list equals the oracle list exactly, including order
  - every submitted product cites valid evidence (see _evidence_ok)

The shaped training reward follows section 8.3 of the specification:
  R = 0.5 * ranking + 0.3 * constraint_score + 0.2 * evidence_score
with a failure gate (R = 0) for malformed answers, duplicates and fabricated IDs.
Cost terms are not applied yet (lambda_tool = lambda_token = 0).
"""
from __future__ import annotations

import math

from .oracle import OracleResult
from .tasks import TaskSpec
from .tools import product_ids_in

REWARD_WEIGHTS = {"ranking": 0.5, "constraint": 0.3, "evidence": 0.2}


def parse_answer(answer) -> tuple[list[dict] | None, str | None]:
    if not isinstance(answer, dict) or not isinstance(answer.get("products"), list):
        return None, "answer must be an object with a `products` array"
    out = []
    for item in answer["products"]:
        if (not isinstance(item, dict) or not isinstance(item.get("product_id"), str)
                or not isinstance(item.get("evidence"), list)
                or not all(isinstance(e, str) for e in item["evidence"])):
            return None, "each product needs a string `product_id` and an `evidence` array of obs_id strings"
        out.append({"product_id": item["product_id"], "evidence": item["evidence"]})
    return out, None


def _evidence_ok(pid: str, cited: list[str], trace_by_id: dict, spec: TaskSpec) -> bool:
    """Cited observations must exist, be successful, report on this product, and together
    cover every data source the task depends on."""
    if not cited:
        return False
    seen_tools = set()
    for oid in cited:
        step = trace_by_id.get(oid)
        if step is None or "error" in step["result"]:
            return False
        if pid not in product_ids_in(step["result"]):
            return False
        seen_tools.add(step["name"])
    need = [{"product_search", "get_product_details"}]          # category / market / price
    if spec.attributes:
        need.append({"get_product_details"})
    if spec.needs_sales():
        need.append({"get_sales_metrics"})
    if spec.needs_creators():
        need.append({"get_creator_metrics"})
    return all(seen_tools & group for group in need)


def _ndcg(submitted: list[str], expected: list[str]) -> float:
    if not expected:
        return 1.0 if not submitted else 0.0
    n = len(expected)
    gain = {pid: n - i for i, pid in enumerate(expected)}
    dcg = sum(gain.get(pid, 0) / math.log2(i + 2) for i, pid in enumerate(submitted[:n]))
    idcg = sum((n - i) / math.log2(i + 2) for i in range(n))
    return dcg / idcg


def verify(answer, trace: list[dict], spec: TaskSpec, oracle: OracleResult,
           known_ids: set[str]) -> dict:
    """Score a final answer. `answer` is None when the episode ended without a submission."""
    expected = oracle.expected_ids
    m = {"strict_success": False, "answer_correct": False, "submitted": answer is not None,
         "well_formed": False, "failure_gate": None, "n_submitted": 0, "n_expected": len(expected),
         "precision": 0.0, "recall": 0.0, "ndcg": 0.0, "constraint_score": 0.0, "evidence_score": 0.0,
         "fabricated_ids": [], "reward": 0.0}
    if answer is None:
        m["failure_gate"] = "no_submission"
        return m
    items, err = parse_answer(answer)
    if items is None:
        m["failure_gate"] = "malformed_answer"
        m["detail"] = err
        return m
    ids = [it["product_id"] for it in items]
    m["n_submitted"] = len(ids)
    if len(ids) > spec.top_k:
        m["failure_gate"] = "too_many_products"
        return m
    if len(set(ids)) != len(ids):
        m["failure_gate"] = "duplicate_ids"
        return m
    fabricated = [i for i in ids if i not in known_ids]
    if fabricated:
        m["fabricated_ids"] = fabricated
        m["failure_gate"] = "fabricated_ids"
        return m
    m["well_formed"] = True

    eligible, exp_set = set(oracle.eligible_ids), set(expected)
    hit = len(set(ids) & exp_set)
    if ids:
        m["precision"] = hit / len(ids)
        m["constraint_score"] = sum(i in eligible for i in ids) / len(ids)
    else:
        m["precision"] = 1.0 if not expected else 0.0
        m["constraint_score"] = 1.0 if not expected else 0.0
    m["recall"] = hit / len(expected) if expected else 1.0
    m["ndcg"] = _ndcg(ids, expected)

    trace_by_id = {s["obs_id"]: s for s in trace}
    if ids:
        m["evidence_score"] = sum(_evidence_ok(it["product_id"], it["evidence"], trace_by_id, spec)
                                  for it in items) / len(ids)
    else:
        m["evidence_score"] = 1.0 if not expected else 0.0

    m["answer_correct"] = ids == expected
    m["strict_success"] = m["answer_correct"] and m["evidence_score"] == 1.0
    w = REWARD_WEIGHTS
    m["reward"] = round(w["ranking"] * m["ndcg"] + w["constraint"] * m["constraint_score"]
                        + w["evidence"] * m["evidence_score"], 6)
    return m
