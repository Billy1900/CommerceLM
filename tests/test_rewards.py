from commerce_gym.rewards import PARTIAL_CAP, rl_reward

BASE = {"strict_success": False, "failure_gate": None, "ndcg": 0.0, "constraint_score": 0.0,
        "evidence_score": 0.0, "invalid_tool_calls": 0}


def test_strict_success_dominates_any_partial():
    best_partial = rl_reward({**BASE, "ndcg": 1.0, "constraint_score": 1.0, "evidence_score": 1.0})
    assert abs(best_partial - PARTIAL_CAP) < 1e-9
    assert rl_reward({**BASE, "strict_success": True}) == 1.0 > best_partial


def test_gates_and_empty_list_earn_nothing():
    assert rl_reward({**BASE, "failure_gate": "no_submission"}) == 0.0
    assert rl_reward({**BASE, "failure_gate": "fabricated_ids", "ndcg": 0.9}) == 0.0
    assert rl_reward(BASE) == 0.0                     # empty list for a non-empty task: all terms are 0


def test_partial_orders_near_misses_and_costs_invalid_calls():
    swap = rl_reward({**BASE, "ndcg": 0.95, "constraint_score": 1.0, "evidence_score": 1.0})
    junk = rl_reward({**BASE, "ndcg": 0.2, "constraint_score": 0.4, "evidence_score": 1.0})
    assert swap > junk > 0
    assert rl_reward({**BASE, "strict_success": True, "invalid_tool_calls": 2}) == 0.96
    assert rl_reward({**BASE, "ndcg": 0.5}, binary=True) == 0.0
