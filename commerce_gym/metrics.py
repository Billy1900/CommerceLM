"""Canonical metric definitions for the Merchant Product Finder (MPF) task.

Every metric is defined in integers so that the SQL oracle, the Python tools and
the verifier agree exactly, with no floating-point boundary cases.

Windows, for a snapshot whose `as_of` falls on calendar day D (UTC):
  current window  = event dates D-30 .. D-1   (30 days)
  previous window = event dates D-60 .. D-31  (30 days)

Point-in-time rule: a record counts only if `available_at <= as_of`. Where a
(product, date) has several revisions, the highest available `revision_version`
is used.

units_30d       sum of daily units in the current window (0 if no rows)
units_prev_30d  sum of daily units in the previous window (0 if no rows)
growth_bp       (units_30d * 10000) // units_prev_30d - 10000, in basis points,
                truncated toward zero on the ratio. NULL when units_prev_30d == 0
                (growth from zero is undefined, never treated as infinite).
top1_share_bp   (largest single creator's attributed units * 10000)
                // (all creator-attributed units), both in the current window.
                The denominator is creator-attributed units, NOT total product
                units, because part of a product's sales is not attributed to
                any creator. NULL when no units are creator-attributed.
price_cents     list price in US cents.

A NULL metric never satisfies a threshold on that metric.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta

WINDOW_DAYS = 30
BP = 10_000


def as_of_day(as_of: str) -> date:
    """Calendar day (UTC) of an ISO-8601 `as_of` timestamp ending in 'Z'."""
    return datetime.strptime(as_of, "%Y-%m-%dT%H:%M:%SZ").date()


def windows(as_of: str) -> dict[str, str]:
    """ISO start/end dates (inclusive) of the current and previous windows."""
    d = as_of_day(as_of)
    return {
        "cur_start": (d - timedelta(days=WINDOW_DAYS)).isoformat(),
        "cur_end": (d - timedelta(days=1)).isoformat(),
        "prev_start": (d - timedelta(days=2 * WINDOW_DAYS)).isoformat(),
        "prev_end": (d - timedelta(days=WINDOW_DAYS + 1)).isoformat(),
    }


def growth_bp(units_cur: int, units_prev: int) -> int | None:
    if units_prev <= 0:
        return None
    return (units_cur * BP) // units_prev - BP


def share_bp(top1_units: int, attributed_units: int) -> int | None:
    if attributed_units <= 0:
        return None
    return (top1_units * BP) // attributed_units


def bp_to_ratio(bp: int | None) -> float | None:
    """Display form: basis points -> ratio with exactly 4 decimals."""
    return None if bp is None else bp / BP
