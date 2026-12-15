from training.distill_sample import failed_rankings


def test_failed_rankings_are_only_those_with_a_failing_check():
    text = "Kept: a\nRanked: B, A\nCheck: 1>=2 NO\nFix: swap B and A\nRanked: A, B\nCheck: 2>=1 ok\nAnswer: A"
    assert failed_rankings(text) == ["Ranked: B, A"]
    assert failed_rankings("Ranked: A, B\nAnswer: A") == []
