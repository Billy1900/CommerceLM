"""Raw-completion rollouts: parsing, turn records, and agreement with the SFT message format."""
import json

from commerce_data.build_sft import to_messages
from commerce_gym import reference_policy
from commerce_gym.env import MPFEnv
from test_env_verifier import make_task
from training.rollout import IM_END, parse_turn, run_episode


def test_parse_turn():
    content, calls = parse_turn('Conditions: none.\n<tool_call>\n{"name": "f", "arguments": {"x": 1}}\n</tool_call>')
    assert content == "Conditions: none." and calls == [{"name": "f", "arguments": {"x": 1}}]
    assert parse_turn("<tool_call>\n{broken\n</tool_call>")[1] == [None]
    assert parse_turn("just text") == ("just text", [])


def test_replayed_reference_episode_scores_and_matches_sft_messages(worked_example):
    t = make_task(worked_example)
    tasks = {t.task_id: t}
    env = MPFEnv(worked_example, tasks)
    assert reference_policy.run(env, t.task_id, t.spec, 0)["strict_success"]
    msgs = to_messages(t, env.trace, env.max_turns)
    turns = [m for m in msgs if m["role"] == "assistant"]
    seen = []

    def render(messages):
        seen.append(json.loads(json.dumps(messages)))
        return f"PROMPT{len(seen)}"

    def complete(payload):
        c = turns[len(seen) - 1]["tool_calls"][0]["function"]
        return {"choices": [{"text": "<tool_call>\n" + json.dumps({"name": c["name"], "arguments": c["arguments"]})
                             + "\n</tool_call>", "finish_reason": "stop"}], "usage": {"completion_tokens": 7}}

    rec = run_episode(MPFEnv(worked_example, tasks), t.task_id, render, complete, {})
    assert rec["metrics"]["strict_success"] and rec["reward"] == 1.0
    assert len(rec["turns"]) == len(turns) and all(x["target"].endswith(IM_END) for x in rec["turns"])
    # the message history fed to the template is the SFT conversation prefix (ids aside)
    strip = lambda ms: [(m["role"], m["content"], [c["function"] for c in m.get("tool_calls", [])]) for m in ms]
    for k, hist in enumerate(seen):
        assert strip(hist) == strip(msgs[: msgs.index(turns[k])])


def test_vote_takes_plurality_and_scores_its_first_sample():
    from training.rollout import vote_stats
    ok = {"strict_success": True, "answer_correct": True}
    bad = {"strict_success": False, "answer_correct": False}
    g = {"T": [{"k": 0, "answer": ["P2", "P1"], "metrics": bad}, {"k": 1, "answer": ["P1", "P2"], "metrics": ok},
               {"k": 2, "answer": ["P1", "P2"], "metrics": ok}],
         "U": [{"k": 0, "answer": ["P9"], "metrics": bad}, {"k": 1, "answer": [], "metrics": ok}]}   # tie: lowest k
    assert vote_stats(g) == {"vote_strict": 0.5, "vote_answer_correct": 0.5, "mean_plurality_share": round((2 / 3 + 0.5) / 2, 4)}
