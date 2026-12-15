"""SFT conversations must replay to a strict success and match the runner's message format."""
import json

from commerce_data.build_sft import to_messages
from commerce_gym import reference_policy
from commerce_gym.env import MPFEnv
from evaluation.run_mpf_agent import run_episode
from test_env_verifier import make_task


def test_reference_trace_converts_and_replays(worked_example):
    snapshot_path = worked_example
    t = make_task(worked_example)
    tasks, tid = {t.task_id: t}, t.task_id
    env = MPFEnv(snapshot_path, tasks)
    m = reference_policy.run(env, tid, tasks[tid].spec, 0)
    assert m["strict_success"]
    msgs = to_messages(tasks[tid], env.trace, env.max_turns)
    assert msgs[-1]["tool_calls"][0]["function"]["name"] == "submit_answer"
    turns = [x for x in msgs if x["role"] == "assistant"]

    def chat(payload):                      # a "model" that replays the SFT conversation
        k = sum(x["role"] == "assistant" for x in payload["messages"])
        # the prompt the student sees must equal the SFT prefix for that turn
        want = msgs[: msgs.index(turns[k])]
        assert [(x["role"], x["content"]) for x in payload["messages"]] == [(x["role"], x["content"]) for x in want]
        c = turns[k]["tool_calls"][0]
        return {"choices": [{"message": {"content": "", "tool_calls": [
            {"id": c["id"], "type": "function",
             "function": {"name": c["function"]["name"], "arguments": json.dumps(c["function"]["arguments"])}}]}}]}

    rec = run_episode(MPFEnv(snapshot_path, tasks), tid, chat, {})
    assert rec["metrics"]["strict_success"]
