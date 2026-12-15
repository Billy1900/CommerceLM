"""Deterministic SQL oracle for MPF.

Independent of tools.py: the oracle aggregates in SQL, the tools aggregate in
Python from raw rows. tests/ and the task generator check that both agree.
"""
from __future__ import annotations

import sqlite3
import threading
from dataclasses import dataclass

from .metrics import windows
from .tasks import TaskSpec

_METRICS_SQL = """
WITH pd AS (
    SELECT d.product_id, d.event_date, d.units
    FROM product_daily d
    WHERE d.available_at <= :as_of
      AND d.event_date BETWEEN :prev_start AND :cur_end
      AND d.revision_version = (
          SELECT MAX(d2.revision_version) FROM product_daily d2
          WHERE d2.product_id = d.product_id AND d2.event_date = d.event_date
            AND d2.available_at <= :as_of)
),
sales AS (
    SELECT product_id,
           SUM(CASE WHEN event_date >= :cur_start THEN units ELSE 0 END) AS units_30d,
           SUM(CASE WHEN event_date <= :prev_end  THEN units ELSE 0 END) AS units_prev_30d
    FROM pd GROUP BY product_id
),
cr AS (
    SELECT c.product_id, c.creator_id, SUM(c.units) AS u
    FROM product_creator_daily c
    WHERE c.available_at <= :as_of
      AND c.event_date BETWEEN :cur_start AND :cur_end
      AND c.revision_version = (
          SELECT MAX(c2.revision_version) FROM product_creator_daily c2
          WHERE c2.product_id = c.product_id AND c2.creator_id = c.creator_id
            AND c2.event_date = c.event_date AND c2.available_at <= :as_of)
    GROUP BY c.product_id, c.creator_id
),
crs AS (
    SELECT product_id, MAX(u) AS top1_units, SUM(u) AS attributed_units FROM cr GROUP BY product_id
),
m AS (
    SELECT p.product_id, p.category, p.market, p.price_cents, p.attributes,
           COALESCE(s.units_30d, 0) AS units_30d,
           COALESCE(s.units_prev_30d, 0) AS units_prev_30d,
           CASE WHEN COALESCE(s.units_prev_30d, 0) > 0
                THEN (COALESCE(s.units_30d, 0) * 10000) / s.units_prev_30d - 10000 END AS growth_bp,
           CASE WHEN COALESCE(c.attributed_units, 0) > 0
                THEN (c.top1_units * 10000) / c.attributed_units END AS top1_share_bp
    FROM products p
    LEFT JOIN sales s ON s.product_id = p.product_id
    LEFT JOIN crs c ON c.product_id = p.product_id
)
"""

_ORDER = {
    "units_30d_desc": "units_30d DESC, product_id ASC",
    "growth_30d_desc": "growth_bp DESC, product_id ASC",
    "price_asc": "price_cents ASC, product_id ASC",
}


@dataclass(frozen=True)
class OracleResult:
    eligible_ids: list[str]     # every qualifying product, in ranked order
    expected_ids: list[str]     # the first top_k of eligible_ids


def _where(spec: TaskSpec) -> tuple[str, dict]:
    clauses = ["category = :category", "market = :market"]
    params: dict = {"category": spec.category, "market": spec.market}
    for i, (k, v) in enumerate(sorted(spec.attributes.items())):
        if not k.replace("_", "").isalnum():
            raise ValueError(f"bad attribute name {k!r}")
        clauses.append(f"json_extract(attributes, '$.{k}') = :attr{i}")
        params[f"attr{i}"] = v
    if spec.price_min_cents is not None:
        clauses.append("price_cents >= :pmin"); params["pmin"] = spec.price_min_cents
    if spec.price_max_cents is not None:
        clauses.append("price_cents <= :pmax"); params["pmax"] = spec.price_max_cents
    if spec.units_30d_gte is not None:
        clauses.append("units_30d >= :ugte"); params["ugte"] = spec.units_30d_gte
    if spec.growth_bp_gt is not None:
        clauses.append("growth_bp IS NOT NULL AND growth_bp > :ggt"); params["ggt"] = spec.growth_bp_gt
    if spec.top1_share_bp_lte is not None:
        clauses.append("top1_share_bp IS NOT NULL AND top1_share_bp <= :slte")
        params["slte"] = spec.top1_share_bp_lte
    if spec.sort == "growth_30d_desc":
        clauses.append("growth_bp IS NOT NULL")
    return " AND ".join(clauses), params


_CACHE: dict[tuple[str, str], sqlite3.Connection] = {}
_LOCK = threading.RLock()      # one shared connection per snapshot: serialise access across threads


def _metrics_db(con: sqlite3.Connection, as_of: str) -> sqlite3.Connection:
    """Materialise the per-product metric table `m` once per (snapshot file, as_of).

    The aggregation itself always runs in SQL on the snapshot; only its result is cached,
    in a private in-memory database, so that repeated task queries stay fast.
    """
    path = con.execute("PRAGMA database_list").fetchone()[2]
    key = (path, as_of)
    if key not in _CACHE:
        cur = con.execute(f"{_METRICS_SQL} SELECT * FROM m ORDER BY product_id",
                          {"as_of": as_of, **windows(as_of)})
        cols = [c[0] for c in cur.description]
        mem = sqlite3.connect(":memory:", check_same_thread=False)
        mem.execute(f"CREATE TABLE m ({', '.join(cols)})")
        mem.executemany(f"INSERT INTO m VALUES ({', '.join('?' * len(cols))})",
                        [tuple(r) for r in cur.fetchall()])
        _CACHE[key] = mem
    return _CACHE[key]


def clear_cache():
    for mem in _CACHE.values():
        mem.close()
    _CACHE.clear()


def solve(con: sqlite3.Connection, as_of: str, spec: TaskSpec) -> OracleResult:
    where, params = _where(spec)
    with _LOCK:
        rows = _metrics_db(con, as_of).execute(
            f"SELECT product_id FROM m WHERE {where} ORDER BY {_ORDER[spec.sort]}", params).fetchall()
    ids = [r[0] for r in rows]
    return OracleResult(eligible_ids=ids, expected_ids=ids[: spec.top_k])


def metrics_table(con: sqlite3.Connection, as_of: str) -> dict[str, dict]:
    """All canonical metrics per product, as computed by SQL (for cross-checks and generation)."""
    cur = _metrics_db(con, as_of).execute("SELECT * FROM m ORDER BY product_id")
    cols = [c[0] for c in cur.description]
    return {r[0]: dict(zip(cols, r)) for r in cur.fetchall()}
