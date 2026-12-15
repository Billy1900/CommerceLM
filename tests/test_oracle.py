"""Oracle correctness: worked example, threshold boundaries, ties, missingness, empty results,
point-in-time rules, and agreement with the independently implemented tools."""
import sqlite3

from commerce_gym import oracle
from commerce_gym.snapshot import open_readonly
from commerce_gym.tasks import TaskSpec
from commerce_gym.tools import ToolBox
from conftest import AS_OF, CUR_DAY, EARLY, creators, make_db, sales

CAT = "portable blender"


def solve(path, **kw):
    con = open_readonly(path)
    try:
        return oracle.solve(con, AS_OF, TaskSpec(category=CAT, **kw))
    finally:
        con.close()


def test_worked_example_from_spec(worked_example):
    res = solve(worked_example, price_min_cents=2000, price_max_cents=4000, growth_bp_gt=2000,
                top1_share_bp_lte=4000, top_k=3, sort="units_30d_desc")
    assert res.expected_ids == ["P001", "P002", "P005"]
    con = open_readonly(worked_example)
    m = oracle.metrics_table(con, AS_OF)
    assert [m[p]["growth_bp"] for p in sorted(m)] == [3500, 2200, 4000, 4500, 2800, 800]
    assert [m[p]["top1_share_bp"] for p in sorted(m)] == [2400, 1800, 1500, 8500, 1200, 2000]


def test_price_bounds_are_inclusive(tmp_path):
    prods = [(f"P{i}", CAT, "US", c, {}) for i, c in enumerate([1999, 2000, 3000, 4000, 4001])]
    p = make_db(tmp_path / "a.sqlite", prods, [r for x in prods for r in sales(x[0], 10, 10)])
    assert solve(p, price_min_cents=2000, price_max_cents=4000, top_k=10, sort="price_asc").expected_ids \
        == ["P1", "P2", "P3"]


def test_growth_is_strict_and_share_is_inclusive(tmp_path):
    prods = [(pid, CAT, "US", 1000, {}) for pid in ("A", "B", "C", "D", "E")]
    daily = (sales("A", 120, 100) + sales("B", 121, 100)      # growth exactly 20% / 21%
             + sales("C", 300, 100) + sales("D", 300, 100) + sales("E", 300, 100))
    cre = (creators("A", [1, 9]) + creators("B", [1, 9]) + creators("C", [40, 60])
           + creators("D", [40, 30, 30]) + creators("E", [41, 30, 29]))  # top-1 60% / 40% / 41%
    p = make_db(tmp_path / "b.sqlite", prods, daily, cre)
    assert solve(p, growth_bp_gt=2000, top_k=10).eligible_ids == ["C", "D", "E", "B"]
    assert solve(p, growth_bp_gt=2000, top1_share_bp_lte=4000, top_k=10).eligible_ids == ["D"]


def test_ties_break_by_product_id(tmp_path):
    prods = [(pid, CAT, "US", 1000, {}) for pid in ("P3", "P1", "P2", "P4")]
    daily = sales("P3", 50, 10) + sales("P1", 50, 10) + sales("P2", 50, 10) + sales("P4", 70, 10)
    p = make_db(tmp_path / "c.sqlite", prods, daily)
    assert solve(p, top_k=3).expected_ids == ["P4", "P1", "P2"]
    assert solve(p, top_k=3, sort="price_asc").expected_ids == ["P1", "P2", "P3"]


def test_undefined_metrics_never_satisfy_thresholds(tmp_path):
    prods = [(pid, CAT, "US", 1000, {}) for pid in ("NEW", "ZERO", "NOCRE", "OK")]
    daily = (sales("NEW", 500, None) + sales("ZERO", 500, 0)   # no / zero previous-window sales
             + sales("NOCRE", 500, 100) + sales("OK", 500, 100))
    cre = creators("NEW", [1, 1]) + creators("ZERO", [1, 1]) + creators("OK", [1, 1])
    p = make_db(tmp_path / "d.sqlite", prods, daily, cre)
    con = open_readonly(p)
    m = oracle.metrics_table(con, AS_OF)
    assert m["NEW"]["growth_bp"] is None and m["ZERO"]["growth_bp"] is None
    assert m["NOCRE"]["top1_share_bp"] is None
    assert solve(p, growth_bp_gt=-9999, top_k=10).eligible_ids == ["NOCRE", "OK"]
    assert solve(p, top1_share_bp_lte=10000, top_k=10).eligible_ids == ["NEW", "OK", "ZERO"]
    # no threshold on growth: products with undefined growth stay eligible ...
    assert set(solve(p, top_k=10).eligible_ids) == {"NEW", "ZERO", "NOCRE", "OK"}
    # ... unless the ranking itself needs growth
    assert solve(p, top_k=10, sort="growth_30d_desc").eligible_ids == ["NOCRE", "OK"]


def test_no_sales_rows_means_zero_units(tmp_path):
    p = make_db(tmp_path / "e.sqlite", [("A", CAT, "US", 1000, {}), ("B", CAT, "US", 1000, {})],
                sales("B", 5, 5))
    assert solve(p, top_k=5).eligible_ids == ["B", "A"]
    assert solve(p, units_30d_gte=1, top_k=5).eligible_ids == ["B"]


def test_empty_and_partial_results(tmp_path):
    prods = [(pid, CAT, "US", 1000, {}) for pid in ("A", "B")]
    p = make_db(tmp_path / "f.sqlite", prods, sales("A", 10, 10) + sales("B", 20, 10))
    assert solve(p, units_30d_gte=1000, top_k=3).expected_ids == []
    assert solve(p, units_30d_gte=15, top_k=3).expected_ids == ["B"]


def test_market_category_and_attribute_filters(tmp_path):
    prods = [("A", CAT, "US", 1000, {"capacity": "300 ml"}), ("B", CAT, "UK", 1000, {"capacity": "300 ml"}),
             ("C", "yoga mat", "US", 1000, {"capacity": "300 ml"}), ("D", CAT, "US", 1000, {"capacity": "600 ml"})]
    p = make_db(tmp_path / "g.sqlite", prods)
    assert solve(p, attributes={"capacity": "300 ml"}, top_k=5, sort="price_asc").eligible_ids == ["A"]


def test_point_in_time_ignores_late_and_future_records(tmp_path):
    prods = [("A", CAT, "US", 1000, {})]
    daily = sales("A", 100, 100) + [
        ("A", CUR_DAY, "2026-09-20T00:00:00Z", 150, "estimated", 2),     # revision in time: used
        ("A", CUR_DAY, "2026-10-05T00:00:00Z", 9999, "estimated", 3),    # late correction: ignored
        ("A", "2026-10-01", "2026-10-02T08:00:00Z", 777, "estimated", 1),  # event on/after as_of
        ("A", "2026-09-30", "2026-10-01T08:00:00Z", 555, "estimated", 1),  # in window, published late
    ]
    cre = creators("A", [10, 10]) + [("A", "C000", CUR_DAY, "2026-10-03T00:00:00Z", 9000, 2)]
    p = make_db(tmp_path / "h.sqlite", prods, daily, cre)
    con = open_readonly(p)
    m = oracle.metrics_table(con, AS_OF)["A"]
    assert (m["units_30d"], m["units_prev_30d"], m["growth_bp"], m["top1_share_bp"]) == (150, 100, 5000, 5000)
    t = ToolBox(con, AS_OF)
    assert t.sales_int("A") == {"units_30d": 150, "units_prev_30d": 100, "growth_bp": 5000}
    assert t.creator_int("A")["top1_share_bp"] == 5000


def test_window_edges(tmp_path):
    def row(day, u):
        return ("A", day, EARLY if day < "2026-09-16" else "2026-09-30T23:00:00Z", u, "estimated", 1)
    # windows: previous 08-02..08-31, current 09-01..09-30
    daily = [row("2026-08-01", 1000), row("2026-08-02", 1), row("2026-08-31", 2),
             row("2026-09-01", 10), row("2026-09-30", 20)]
    p = make_db(tmp_path / "i.sqlite", [("A", CAT, "US", 1000, {})], daily)
    con = open_readonly(p)
    m = oracle.metrics_table(con, AS_OF)["A"]
    assert (m["units_prev_30d"], m["units_30d"]) == (3, 30)
    assert ToolBox(con, AS_OF).sales_int("A")["units_prev_30d"] == 3


def test_sql_oracle_agrees_with_python_tools_on_every_product(synth_path):
    con = open_readonly(synth_path)
    table = oracle.metrics_table(con, AS_OF)
    tools = ToolBox(con, AS_OF)
    assert len(table) == 384
    n_null_growth = n_null_share = 0
    for pid, m in table.items():
        s, c = tools.sales_int(pid), tools.creator_int(pid)
        assert (m["units_30d"], m["units_prev_30d"], m["growth_bp"]) == \
               (s["units_30d"], s["units_prev_30d"], s["growth_bp"]), pid
        assert m["top1_share_bp"] == c["top1_share_bp"], pid
        n_null_growth += m["growth_bp"] is None
        n_null_share += m["top1_share_bp"] is None
    assert n_null_growth > 5 and n_null_share > 5      # the hazards are really present


def test_synthetic_snapshot_contains_records_published_after_as_of(synth_path):
    con = sqlite3.connect(synth_path)
    late = con.execute("SELECT COUNT(*) FROM product_daily WHERE available_at > ?", (AS_OF,)).fetchone()[0]
    assert late > 100
