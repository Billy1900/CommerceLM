"""Task generator: determinism, solvability, split hygiene, instruction fidelity, leakage."""
import json

import pytest

from commerce_data.generate_tasks import OOD_CATEGORY, OOD_TEMPLATE, generate, write_tasks
from commerce_gym import oracle
from commerce_gym.env import MPFEnv, load_tasks
from commerce_gym.reference_policy import run as run_reference
from commerce_gym.snapshot import SnapshotConfig, build_snapshot, open_readonly
from commerce_gym.tasks import TaskSpec, constraint_phrases, render_instruction

N = 120


@pytest.fixture(scope="module")
def generated(synth_path):
    oracle.clear_cache()
    return generate(synth_path, N, seed=7)


def test_snapshot_build_is_deterministic(tmp_path):
    a = build_snapshot(tmp_path / "a.sqlite", SnapshotConfig())
    b = build_snapshot(tmp_path / "b.sqlite", SnapshotConfig())
    assert a["content_sha256"] == b["content_sha256"] and a["rows"] == b["rows"]


def test_generation_is_deterministic(synth_path, generated):
    again, _ = generate(synth_path, N, seed=7)
    assert [t.to_json() for t in again] == [t.to_json() for t in generated[0]]
    other, _ = generate(synth_path, 20, seed=8)
    assert [t.spec for t in other] != [t.spec for t in generated[0][:20]]


def test_every_task_is_unique_nontrivial_and_matches_the_oracle(synth_path, generated):
    tasks, stats = generated
    assert len(tasks) == N == len({t.spec.key() for t in tasks}) == len({t.task_id for t in tasks})
    con = open_readonly(synth_path)
    for t in tasks:
        res = oracle.solve(con, t.as_of, t.spec)
        assert res.expected_ids == t.expected_product_ids
        assert len(t.expected_product_ids) <= t.spec.top_k
    assert stats["empty_answer_tasks"] > 0 and stats["partial_list_tasks"] > 0
    assert set(stats["by_family"]) == {"MPF-01", "MPF-02", "MPF-04", "MPF-06"}
    assert all(t.fault_plan for t in tasks if t.family == "MPF-06")
    assert not any(t.fault_plan for t in tasks if t.family != "MPF-06")


def test_reference_policy_solves_every_task_through_the_tools(synth_path, generated):
    tasks, _ = generated
    env = MPFEnv(synth_path, {t.task_id: t for t in tasks})
    for t in tasks:
        m = run_reference(env, t.task_id, t.spec)
        assert m["strict_success"] and m["reward"] == 1.0, t.task_id
        assert m["invalid_tool_calls"] == 0 and m["tool_calls"] < env.max_turns


def test_split_hygiene(generated):
    tasks, _ = generated
    for t in tasks:
        if t.spec.category == OOD_CATEGORY:
            assert t.split == "test_ood_category"
        if t.split in ("train", "val"):
            assert t.template_family != OOD_TEMPLATE and t.spec.category != OOD_CATEGORY
    assert {t.split for t in tasks} >= {"train", "val", "test_id", "test_ood_category", "test_ood_template"}


def test_instruction_states_every_constraint(generated):
    tasks, _ = generated
    for t in tasks:
        text = t.instruction.lower()
        assert f'"{t.spec.category}"' in text and t.spec.market in t.instruction
        for phrase in constraint_phrases(t.spec):
            assert phrase.lower() in text, (t.task_id, phrase)
        assert "break ties by product id" in text


def test_rendering_examples():
    s = TaskSpec(category="portable blender", price_min_cents=2000, price_max_cents=4000,
                 growth_bp_gt=2000, top1_share_bp_lte=4000, top_k=3)
    assert render_instruction(s, "T1") == (
        'Find up to 3 products in the "portable blender" category on US TikTok Shop that meet all of these: '
        "price between $20.00 and $40.00 inclusive; 30-day sales growth strictly above 20%; "
        "top-1 creator sales share at most 40%. Rank by units sold in the last 30 days, highest first; "
        "break ties by product ID in ascending order. If fewer than 3 qualify, return only those that do; "
        "if none qualify, return an empty list.")
    assert "strictly above 12.34%" in render_instruction(TaskSpec(category="x", growth_bp_gt=1234), "T3")
    assert "strictly above -5%" in render_instruction(TaskSpec(category="x", growth_bp_gt=-500), "T2")


def test_public_file_holds_only_policy_visible_fields(tmp_path, generated):
    tasks, stats = generated
    write_tasks(tasks, tmp_path, stats)
    for line in open(tmp_path / "tasks_public.jsonl"):
        assert set(json.loads(line)) == {"task_id", "snapshot_id", "as_of", "instruction"}
    loaded = load_tasks(tmp_path / "tasks_hidden.jsonl")
    assert [t.to_json() for t in loaded.values()] == [t.to_json() for t in tasks]
