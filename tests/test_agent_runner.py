"""The LLM runner, driven by a scripted fake endpoint (no model involved)."""
import json

from evaluation.run_mpf_agent import failure_category, run_episode, summarize
from commerce_gym.env import MPFEnv
from test_env_verifier import make_task

IDS = ["P001", "P002", "P003", "P004", "P005", "P006"]


def tool_call(name, args, i=0, raw=None):
    return {"id": f"call{i}", "type": "function",
            "function": {"name": name, "arguments": raw if raw is not None else json.dumps(args)}}


def scripted(turns):
    it = iter(turns)
    seen = []

    def chat(payload):
        seen.append(payload)
        calls = next(it)
        return {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": calls}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 10}}
    chat.seen = seen
    return chat


def env_for(path):
    t = make_task(path)
    return MPFEnv(path, {"T1": t}), {"T1": t}


def test_scripted_agent_succeeds_and_messages_are_well_formed(worked_example):
    env, tasks = env_for(worked_example)
    ans = {"products": [{"product_id": p, "evidence": ["o1", "o2", "o3"]} for p in ("P001", "P002", "P005")]}
    chat = scripted([[tool_call("product_search", {"category": "portable blender"})],
                     [tool_call("get_sales_metrics", {"product_ids": IDS}, 1),
                      tool_call("get_creator_metrics", {"product_ids": IDS}, 2)],     # two calls in one turn
                     [tool_call("submit_answer", ans, 3)]])
    rec = run_episode(env, "T1", chat, {"model": "fake", "temperature": 0})
    assert rec["category"] == "success" and rec["model_calls"] == 3 and rec["metrics"]["tool_calls"] == 3
    assert rec["usage"] == {"prompt_tokens": 300, "completion_tokens": 30}
    roles = [m["role"] for m in rec["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "assistant", "tool", "tool", "assistant", "tool"]
    assert json.loads(rec["messages"][3]["content"])["obs_id"] == "o1"
    first = chat.seen[0]
    assert first["model"] == "fake" and [t["function"]["name"] for t in first["tools"]][-1] == "submit_answer"
    blob = json.dumps(chat.seen)
    assert "expected_product_ids" not in blob and "growth_bp_gt" not in blob
    s = summarize([rec], tasks)
    assert s["overall"]["strict_asr"] == 1.0 and s["by_family"]["MPF-04"]["n"] == 1


def test_no_tool_call_and_bad_json_consume_turns_and_end_as_failure(worked_example):
    env, tasks = env_for(worked_example)
    env.max_turns = 3
    chat = scripted([[], [tool_call("product_search", None, raw="{not json")], []])
    rec = run_episode(env, "T1", chat, {"model": "fake"})
    assert rec["category"] == "no_submission" and rec["no_tool_call_turns"] == 2
    assert rec["bad_json_arguments"] == 1 and rec["metrics"]["invalid_tool_calls"] == 3
    assert summarize([rec], tasks)["overall"]["outcomes"] == {"no_submission": 1}


def test_endpoint_failure_is_reported_separately(worked_example):
    env, tasks = env_for(worked_example)

    def chat(payload):
        raise ConnectionError("down")
    rec = run_episode(env, "T1", chat, {"model": "fake"})
    assert rec["category"] == "endpoint_error" and not rec["metrics"]["strict_success"]
    assert summarize([rec], tasks)["endpoint_errors"] == 1


def test_failure_categories():
    base = {"strict_success": False, "failure_gate": None, "answer_correct": False,
            "constraint_score": 1.0, "recall": 1.0, "precision": 1.0}
    assert failure_category({**base, "strict_success": True}) == "success"
    assert failure_category({**base, "failure_gate": "fabricated_ids"}) == "fabricated_ids"
    assert failure_category({**base, "answer_correct": True}) == "evidence_incomplete"
    assert failure_category({**base, "constraint_score": 0.5}) == "constraint_violation"
    assert failure_category(base) == "wrong_order"
    assert failure_category({**base, "recall": 0.5}) == "missed_items"
    assert failure_category({**base, "recall": 0.5, "precision": 0.5}) == "wrong_selection"


def test_shared_snapshot_envs_run_concurrently(worked_example):
    from concurrent.futures import ThreadPoolExecutor
    from commerce_gym.reference_policy import run as run_reference
    from test_env_verifier import SPEC
    base, tasks = env_for(worked_example)

    def work(_):
        e = MPFEnv(worked_example, tasks, share_from=base)
        m = run_reference(e, "T1", SPEC)
        e.close()
        return m["strict_success"]
    with ThreadPoolExecutor(8) as ex:
        assert all(ex.map(work, range(64)))
    base.reset("T1")                      # closing a sharing env must not close the shared snapshot
