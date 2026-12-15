import json
import random

from commerce_data.augment_obs_ids import renumber


def test_ids_change_consistently_everywhere():
    tool = lambda i: {"role": "tool", "content": json.dumps({"obs_id": f"o{i}", "tool": "t", "results": []})}
    row = {"task_id": "T", "messages": [
        {"role": "user", "content": "find o1 things"}, tool(1), tool(2),
        {"role": "assistant", "content": "P00001 [o1, o2]: price 9.00 <= 10.00 ok", "tool_calls": [{"function": {
            "name": "submit_answer", "arguments": {"products": [{"product_id": "P00001", "evidence": ["o1", "o2"]}]}}}]}]}
    out = renumber(row, random.Random(3))
    new = [json.loads(m["content"])["obs_id"] for m in out["messages"] if m["role"] == "tool"]
    assert int(new[0][1:]) < int(new[1][1:]) and new != ["o1", "o2"]
    last = out["messages"][-1]
    assert last["tool_calls"][0]["function"]["arguments"]["products"][0]["evidence"] == new
    assert last["content"] == f"P00001 [{new[0]}, {new[1]}]: price 9.00 <= 10.00 ok"
    assert out["messages"][0]["content"] == "find o1 things" and row["messages"][1]["content"].count('"o1"') == 1
