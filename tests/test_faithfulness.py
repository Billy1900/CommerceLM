import json

from evaluation.faithfulness import claims, grade


def msgs(working):
    tool = lambda d: {"role": "tool", "content": json.dumps(d)}
    return [tool({"results": [{"product_id": "P1", "price_usd": 24.0}, {"product_id": "P2", "price_usd": 9.5}]}),
            tool({"products": [{"product_id": "P1", "attributes": {"material": "steel"}}]}),
            tool({"metrics": [{"product_id": "P1", "units_30d": 87, "growth_30d": None}]}),
            {"role": "assistant", "content": working}]


def test_claims_parse_values_and_keep_key():
    assert claims("P1: price 24.00 ok; material stainless steel ok -> KEEP units 87") == [
        ("P1", "price", "24.00"), ("P1", "material", "stainless steel"), ("P1", "units", "87")]


def test_grounded_working():
    g = grade(msgs("Conditions: x.\nP1: price 24.00 ok; material steel ok; growth null fail\nP2: price 9.50 fail"))
    assert g["claims"] == 4 and g["fully_grounded"]


def test_made_up_and_wrong_values_are_separated():
    g = grade(msgs("Conditions: x.\nP1: price 25.00 ok; units 87 ok\nP2: price 9.50 ok; material steel ok -> KEEP units 5"))
    assert (g["supported"], g["wrong_value"], g["unobserved"]) == (2, 1, 2) and not g["fully_grounded"]


def test_comma_separator_is_accepted():
    assert claims("P1: price 24.00 ok, side pair fail") == [("P1", "price", "24.00"), ("P1", "side", "pair")]


def test_v8_lines_with_sources_and_comparisons():
    line = "P1 [o1, o3]: price 24.00 <= 28.00 ok; bristle natural = synthetic fail"
    assert claims(line) == [("P1", "price", "24.00"), ("P1", "bristle", "natural")]
    assert claims("P1 [o1]: growth null present fail; price 9.00 in 5.00-10.00 ok -> KEEP units 87") == [
        ("P1", "growth", "null"), ("P1", "price", "9.00"), ("P1", "units", "87")]
