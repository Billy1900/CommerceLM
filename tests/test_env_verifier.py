"""Tool interface, episode contract, verifier gates, reward ordering and leakage checks."""
import json

import pytest

from commerce_gym import oracle
from commerce_gym.env import MPFEnv
from commerce_gym.reference_policy import run as run_reference
from commerce_gym.snapshot import open_readonly
from commerce_gym.tasks import Task, TaskSpec, render_instruction
from conftest import AS_OF

SPEC = TaskSpec(category="portable blender", price_min_cents=2000, price_max_cents=4000,
                growth_bp_gt=2000, top1_share_bp_lte=4000, top_k=3)
HIDDEN_WORDS = ("expected_product_ids", "spec", "split", "fault_plan", "growth_bp_gt", "top1_share_bp_lte")


def make_task(path, spec=SPEC, fault_plan=(), task_id="T1"):
    con = open_readonly(path)
    exp = oracle.solve(con, AS_OF, spec).expected_ids
    con.close()
    return Task(task_id=task_id, task_version="v1", family="MPF-04", difficulty=3, snapshot_id="fixture",
                as_of=AS_OF, instruction=render_instruction(spec, "T1"), spec=spec,
                expected_product_ids=exp, fault_plan=list(fault_plan), split="train",
                template_family="T1", provenance={})


@pytest.fixture
def env(worked_example):
    t = make_task(worked_example)
    e = MPFEnv(worked_example, {t.task_id: t})
    yield e
    e.close()


def gather(env):
    """Call the three read tools on everything; return obs ids."""
    env.reset("T1")
    ids = ["P001", "P002", "P003", "P004", "P005", "P006"]
    o1 = env.step({"name": "product_search", "arguments": {"category": "portable blender"}})[0]
    o2 = env.step({"name": "get_sales_metrics", "arguments": {"product_ids": ids}})[0]
    o3 = env.step({"name": "get_creator_metrics", "arguments": {"product_ids": ids}})[0]
    return [o1["obs_id"], o2["obs_id"], o3["obs_id"]]


def submit(env, ids, evidence):
    return env.step({"name": "submit_answer",
                     "arguments": {"products": [{"product_id": i, "evidence": evidence} for i in ids]}})


def test_reference_policy_solves_worked_example(env):
    m = run_reference(env, "T1", SPEC)
    assert m["strict_success"] and m["reward"] == 1.0 and m["tool_calls"] == 3


def test_tool_outputs_match_spec_table(env):
    gather(env)
    sales = {r["product_id"]: r for r in env.trace[1]["result"]["metrics"]}
    cre = {r["product_id"]: r for r in env.trace[2]["result"]["metrics"]}
    assert sales["P001"] == {"product_id": "P001", "units_30d": 15000, "units_prev_30d": 11111, "growth_30d": 0.35}
    assert cre["P004"]["top1_creator_share"] == 0.85


def test_correct_answer_with_evidence_is_strict_success(env):
    ev = gather(env)
    _, reward, done, info = submit(env, ["P001", "P002", "P005"], ev)
    assert done and reward == 1.0 and info["metrics"]["strict_success"]


def test_wrong_order_is_not_success(env):
    ev = gather(env)
    m = submit(env, ["P002", "P001", "P005"], ev)[3]["metrics"]
    assert not m["strict_success"] and m["recall"] == 1.0 and 0 < m["ndcg"] < 1


def test_constraint_violation_is_scored(env):
    ev = gather(env)
    m = submit(env, ["P004", "P001", "P002"], ev)[3]["metrics"]      # P004 breaks the creator-share limit
    assert not m["strict_success"] and m["constraint_score"] == pytest.approx(2 / 3)


def test_missing_or_irrelevant_evidence_blocks_strict_success(env):
    ev = gather(env)
    m = submit(env, ["P001", "P002", "P005"], ev[:2])[3]["metrics"]   # creator evidence not cited
    assert m["answer_correct"] and not m["strict_success"] and m["evidence_score"] == 0.0
    env.reset("T1")
    o = env.step({"name": "product_search", "arguments": {"category": "portable blender", "limit": 1}})[0]
    m = submit(env, ["P001", "P002", "P005"], [o["obs_id"]])[3]["metrics"]
    assert m["evidence_score"] == 0.0                                 # cited result does not cover P002/P005
    ev = gather(env)
    m = submit(env, ["P001", "P002", "P005"], ev + ["o99"])[3]["metrics"]
    assert m["evidence_score"] == 0.0                                 # cites an observation that never existed


@pytest.mark.parametrize("answer,gate", [
    ({"products": [{"product_id": "P999", "evidence": ["o1"]}]}, "fabricated_ids"),
    ({"products": [{"product_id": "P001", "evidence": ["o1"]}] * 2}, "duplicate_ids"),
    ({"products": [{"product_id": p, "evidence": ["o1"]} for p in ("P001", "P002", "P005", "P006")]},
     "too_many_products"),
    ({"products": ["P001"]}, "malformed_answer"),
    ("P001, P002", "malformed_answer"),
    (None, "malformed_answer"),
])
def test_failure_gates_give_zero_reward(env, answer, gate):
    gather(env)
    _, reward, done, info = env.step({"name": "submit_answer", "arguments": answer})
    assert done and reward == 0.0 and info["metrics"]["failure_gate"] == gate
    assert not info["metrics"]["strict_success"]


def test_cheap_invalid_or_empty_output_never_beats_a_legitimate_attempt(env):
    ev = gather(env)
    legit = submit(env, ["P001", "P005"], ev)[1]                      # incomplete but honest
    env.reset("T1")
    empty = submit(env, [], [])[1]
    env.reset("T1")
    fake = submit(env, ["P001", "P002", "X"], ["o1"])[1]
    assert legit > empty == 0.0 and legit > fake == 0.0


def test_empty_answer_is_correct_when_nothing_qualifies(worked_example):
    spec = TaskSpec(category="portable blender", units_30d_gte=10**9, top_k=3)
    t = make_task(worked_example, spec)
    e = MPFEnv(worked_example, {"T1": t})
    e.reset("T1")
    _, reward, _, info = e.step({"name": "submit_answer", "arguments": {"products": []}})
    assert info["metrics"]["strict_success"] and reward == 1.0
    e.reset("T1")
    m = e.step({"name": "submit_answer",
                "arguments": {"products": [{"product_id": "P001", "evidence": []}]}})[3]["metrics"]
    assert not m["strict_success"] and m["constraint_score"] == 0.0


def test_invalid_actions_return_typed_errors_and_cost_a_turn(env):
    env.reset("T1")
    cases = [({"name": "drop_tables", "arguments": {}}, "unknown_tool"),
             ({"name": "product_search", "arguments": {"sql": "select 1"}}, "invalid_arguments"),
             ({"name": "product_search", "arguments": {"limit": 500}}, "invalid_arguments"),
             ({"name": "product_search", "arguments": {"cursor": "abc"}}, "invalid_arguments"),
             ({"name": "get_sales_metrics", "arguments": {"product_ids": "P001"}}, "invalid_arguments"),
             ({"name": "get_sales_metrics", "arguments": {"product_ids": ["P001"] * 51}}, "limit_exceeded"),
             ({"name": "get_product_details", "arguments": None}, "invalid_arguments"),
             ("not an action", "unknown_tool")]
    for i, (action, code) in enumerate(cases, 1):
        obs, reward, done, info = env.step(action)
        assert obs["error"]["code"] == code and not obs["error"]["retryable"]
        assert info["invalid_action"] and not done and reward == 0.0 and env.turn == i
    obs = env.step({"name": "get_product_details", "arguments": {"product_ids": ["P001", "NOPE"]}})[0]
    assert obs["not_found"] == ["NOPE"] and len(obs["products"]) == 1


def test_pagination_covers_everything_exactly_once(env):
    env.reset("T1")
    seen, cursor = [], None
    while True:
        args = {"category": "portable blender", "limit": 4, **({"cursor": cursor} if cursor else {})}
        obs = env.step({"name": "product_search", "arguments": args})[0]
        assert obs["total_matches"] == 6
        seen += [r["product_id"] for r in obs["results"]]
        cursor = obs["next_cursor"]
        if cursor is None:
            break
    assert seen == ["P001", "P002", "P003", "P004", "P005", "P006"]
    obs = env.step({"name": "product_search", "arguments": {"price_min": 29, "price_max": 35}})[0]
    assert [r["product_id"] for r in obs["results"]] == ["P001", "P002", "P004"]


def test_turn_budget_ends_episode_as_failure(worked_example):
    t = make_task(worked_example)
    e = MPFEnv(worked_example, {"T1": t}, max_turns=2)
    e.reset("T1")
    assert not e.step({"name": "product_search", "arguments": {}})[2]
    obs, reward, done, info = e.step({"name": "product_search", "arguments": {}})
    assert done and reward == 0.0 and info["metrics"]["failure_gate"] == "no_submission"
    assert obs["notice"] == "turn budget exhausted" and "results" in obs
    with pytest.raises(RuntimeError):
        e.step({"name": "product_search", "arguments": {}})


def test_fault_injection_is_reproducible_and_recoverable(worked_example):
    t = make_task(worked_example, fault_plan=[{"tool": "get_sales_metrics", "call_index": 1}])
    e = MPFEnv(worked_example, {"T1": t})
    for _ in range(2):                                   # identical on every reset
        e.reset("T1")
        a = {"name": "get_sales_metrics", "arguments": {"product_ids": ["P001"]}}
        obs, _, _, info = e.step(a)
        assert obs["error"] == {"code": "transient_unavailable", "retryable": True,
                                "message": "temporary failure, retry the same call"}
        assert not info["invalid_action"]
        assert "metrics" in e.step(a)[0]
    m = run_reference(e, "T1", SPEC)
    assert m["strict_success"] and m["error_observations"] == 1 and m["invalid_tool_calls"] == 0


def test_observations_never_leak_hidden_fields(env):
    obs = env.reset("T1")
    assert set(obs) == {"task_id", "snapshot_id", "as_of", "instruction", "system_prompt", "tools",
                        "tool_schema_version", "limits"}
    blob = json.dumps(obs)
    ev = gather(env)
    blob += json.dumps([s["result"] for s in env.trace])
    for w in HIDDEN_WORDS:
        assert f'"{w}"' not in blob
    assert ev == ["o1", "o2", "o3"]


def test_snapshot_is_read_only_and_tasks_are_bound_to_it(env, worked_example):
    import sqlite3
    with pytest.raises(sqlite3.OperationalError):
        env.con.execute("DELETE FROM products")
    t = make_task(worked_example)
    other = Task.from_json({**t.to_json(), "snapshot_id": "another_snapshot"})
    env.tasks["T2"] = other
    with pytest.raises(ValueError):
        env.reset("T2")


def test_verify_rejects_a_stale_stored_oracle(env):
    t = env.tasks["T1"]
    env.tasks["T1"] = Task.from_json({**t.to_json(), "expected_product_ids": ["P003"]})
    with pytest.raises(RuntimeError):
        env.verify({"products": []}, [], "T1")
