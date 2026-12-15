"""Local, read-only tool interface for MPF (tool schema version mpf_tools_v1).

Metrics are aggregated here in Python from raw rows, independently of the SQL
oracle. The tools never read task specs, oracle output or split labels.
"""
from __future__ import annotations

import json
import sqlite3
from collections import defaultdict

from .metrics import bp_to_ratio, growth_bp, share_bp, windows

SEARCH_PAGE_MAX = 20
DETAILS_BATCH_MAX = 20
METRICS_BATCH_MAX = 50

_IDS = {"type": "array", "items": {"type": "string"}}

TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "product_search",
        "description": ("Search the market snapshot. All given filters must hold. Results are ordered by "
                        "product_id and paginated; pass next_cursor back as cursor to get the next page. "
                        "Returns product_id, title, category, market and price_usd only. Titles do not "
                        "reliably state product attributes; use get_product_details for attributes."),
        "parameters": {"type": "object", "additionalProperties": False, "properties": {
            "keyword": {"type": "string", "description": "Words that must all appear in the title."},
            "category": {"type": "string", "description": "Exact category name, e.g. \"yoga mat\"."},
            "market": {"type": "string", "description": "Market code, e.g. \"US\". Omit to search all markets."},
            "price_min": {"type": "number", "description": "Minimum price in USD, inclusive."},
            "price_max": {"type": "number", "description": "Maximum price in USD, inclusive."},
            "cursor": {"type": "string", "description": "next_cursor from the previous page."},
            "limit": {"type": "integer", "description": f"Page size, 1-{SEARCH_PAGE_MAX} (default {SEARCH_PAGE_MAX})."},
        }}}},
    {"type": "function", "function": {
        "name": "get_product_details",
        "description": f"Structured attributes and metadata for up to {DETAILS_BATCH_MAX} products.",
        "parameters": {"type": "object", "additionalProperties": False, "required": ["product_ids"],
                       "properties": {"product_ids": _IDS}}}},
    {"type": "function", "function": {
        "name": "get_sales_metrics",
        "description": (f"Point-in-time sales for up to {METRICS_BATCH_MAX} products: units_30d (last 30 days), "
                        "units_prev_30d (the 30 days before that) and growth_30d = units_30d / units_prev_30d - 1, "
                        "truncated to 4 decimals. growth_30d is null when units_prev_30d is 0; a null metric "
                        "never satisfies a threshold."),
        "parameters": {"type": "object", "additionalProperties": False, "required": ["product_ids"],
                       "properties": {"product_ids": _IDS}}}},
    {"type": "function", "function": {
        "name": "get_creator_metrics",
        "description": (f"Creator attribution for up to {METRICS_BATCH_MAX} products over the last 30 days: "
                        "top1_creator_share = units of the largest creator / all creator-attributed units, "
                        "truncated to 4 decimals. It is null when no units are attributed to creators; a null "
                        "metric never satisfies a threshold."),
        "parameters": {"type": "object", "additionalProperties": False, "required": ["product_ids"],
                       "properties": {"product_ids": _IDS}}}},
    {"type": "function", "function": {
        "name": "submit_answer",
        "description": ("Submit the final ranked list and end the episode. Each product must cite, in "
                        "`evidence`, the obs_id of every tool result you relied on for that product."),
        "parameters": {"type": "object", "additionalProperties": False, "required": ["products"],
                       "properties": {"products": {"type": "array", "items": {
                           "type": "object", "additionalProperties": False,
                           "required": ["product_id", "evidence"],
                           "properties": {"product_id": {"type": "string"},
                                          "evidence": {"type": "array", "items": {"type": "string"}}}}}}}}},
]
TOOL_NAMES = [t["function"]["name"] for t in TOOL_SCHEMAS]


class ToolError(Exception):
    def __init__(self, code: str, message: str, retryable: bool = False):
        super().__init__(message)
        self.code, self.message, self.retryable = code, message, retryable

    def to_obs(self) -> dict:
        return {"error": {"code": self.code, "message": self.message, "retryable": self.retryable}}


def _ids_arg(args: dict, limit: int) -> list[str]:
    ids = args.get("product_ids")
    if not isinstance(ids, list) or not ids or not all(isinstance(x, str) for x in ids):
        raise ToolError("invalid_arguments", "product_ids must be a non-empty array of strings")
    if len(ids) > limit:
        raise ToolError("limit_exceeded", f"at most {limit} product_ids per call")
    return list(dict.fromkeys(ids))


def _check_keys(args: dict, allowed: set[str]):
    if not isinstance(args, dict):
        raise ToolError("invalid_arguments", "arguments must be a JSON object")
    extra = set(args) - allowed
    if extra:
        raise ToolError("invalid_arguments", f"unknown argument(s): {sorted(extra)}")


def _cents(x, name: str) -> int:
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise ToolError("invalid_arguments", f"{name} must be a number")
    return round(x * 100)


class ToolBox:
    """Executes the four read tools against one immutable snapshot."""

    def __init__(self, con: sqlite3.Connection, as_of: str):
        self.as_of = as_of
        self.w = windows(as_of)
        self.products: dict[str, dict] = {}
        for r in con.execute("SELECT product_id, title, category, brand, market, price_cents, attributes "
                             "FROM products ORDER BY product_id"):
            self.products[r[0]] = {"product_id": r[0], "title": r[1], "category": r[2], "brand": r[3],
                                   "market": r[4], "price_cents": r[5], "attributes": json.loads(r[6])}
        # Latest revision available at as_of, resolved in Python.
        latest: dict[tuple, tuple[int, int]] = {}
        for pid, day, units, rev in con.execute(
                "SELECT product_id, event_date, units, revision_version FROM product_daily "
                "WHERE available_at <= ?", (as_of,)):
            k = (pid, day)
            if k not in latest or rev > latest[k][0]:
                latest[k] = (rev, units)
        self._cur, self._prev = defaultdict(int), defaultdict(int)
        for (pid, day), (_, units) in latest.items():
            if self.w["cur_start"] <= day <= self.w["cur_end"]:
                self._cur[pid] += units
            elif self.w["prev_start"] <= day <= self.w["prev_end"]:
                self._prev[pid] += units
        clatest: dict[tuple, tuple[int, int]] = {}
        for pid, cid, day, units, rev in con.execute(
                "SELECT product_id, creator_id, event_date, units, revision_version "
                "FROM product_creator_daily WHERE available_at <= ?", (as_of,)):
            if not (self.w["cur_start"] <= day <= self.w["cur_end"]):
                continue
            k = (pid, cid, day)
            if k not in clatest or rev > clatest[k][0]:
                clatest[k] = (rev, units)
        self._creator: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for (pid, cid, _), (_, units) in clatest.items():
            self._creator[pid][cid] += units

    # -- canonical integer metrics (also used by tests to cross-check the oracle) --
    def sales_int(self, pid: str) -> dict:
        cur, prev = self._cur.get(pid, 0), self._prev.get(pid, 0)
        return {"units_30d": cur, "units_prev_30d": prev, "growth_bp": growth_bp(cur, prev)}

    def creator_int(self, pid: str) -> dict:
        per = self._creator.get(pid, {})
        tot = sum(per.values())
        return {"creator_count": sum(1 for u in per.values() if u > 0), "attributed_units": tot,
                "top1_share_bp": share_bp(max(per.values(), default=0), tot)}

    # -- tools ---------------------------------------------------------------
    def product_search(self, args: dict) -> dict:
        _check_keys(args, {"keyword", "category", "market", "price_min", "price_max", "cursor", "limit"})
        limit = args.get("limit", SEARCH_PAGE_MAX)
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= SEARCH_PAGE_MAX:
            raise ToolError("invalid_arguments", f"limit must be an integer in 1..{SEARCH_PAGE_MAX}")
        for k in ("keyword", "category", "market", "cursor"):
            if k in args and not isinstance(args[k], str):
                raise ToolError("invalid_arguments", f"{k} must be a string")
        pmin = _cents(args["price_min"], "price_min") if "price_min" in args else None
        pmax = _cents(args["price_max"], "price_max") if "price_max" in args else None
        tokens = args.get("keyword", "").lower().split()
        cat = args.get("category", "").strip().lower() or None
        market = args.get("market", "").strip().upper() or None
        hits = []
        for p in self.products.values():
            if cat and p["category"] != cat:
                continue
            if market and p["market"] != market:
                continue
            if pmin is not None and p["price_cents"] < pmin:
                continue
            if pmax is not None and p["price_cents"] > pmax:
                continue
            title = p["title"].lower()
            if any(t not in title for t in tokens):
                continue
            hits.append(p)
        start = 0
        if args.get("cursor"):
            try:
                start = int(args["cursor"])
            except ValueError:
                raise ToolError("invalid_arguments", "cursor is not valid") from None
            if not 0 <= start <= len(hits):
                raise ToolError("invalid_arguments", "cursor is out of range")
        page = hits[start:start + limit]
        nxt = start + limit
        return {"total_matches": len(hits),
                "results": [{"product_id": p["product_id"], "title": p["title"], "category": p["category"],
                             "market": p["market"], "price_usd": p["price_cents"] / 100} for p in page],
                "next_cursor": str(nxt) if nxt < len(hits) else None}

    def get_product_details(self, args: dict) -> dict:
        _check_keys(args, {"product_ids"})
        ids = _ids_arg(args, DETAILS_BATCH_MAX)
        out, missing = [], []
        for pid in ids:
            p = self.products.get(pid)
            if p is None:
                missing.append(pid)
                continue
            out.append({"product_id": pid, "title": p["title"], "category": p["category"], "brand": p["brand"],
                        "market": p["market"], "price_usd": p["price_cents"] / 100, "attributes": p["attributes"]})
        return {"products": out, "not_found": missing}

    def get_sales_metrics(self, args: dict) -> dict:
        _check_keys(args, {"product_ids"})
        ids = _ids_arg(args, METRICS_BATCH_MAX)
        out, missing = [], []
        for pid in ids:
            if pid not in self.products:
                missing.append(pid)
                continue
            s = self.sales_int(pid)
            out.append({"product_id": pid, "units_30d": s["units_30d"], "units_prev_30d": s["units_prev_30d"],
                        "growth_30d": bp_to_ratio(s["growth_bp"])})
        return {"window": {"current": [self.w["cur_start"], self.w["cur_end"]],
                           "previous": [self.w["prev_start"], self.w["prev_end"]]},
                "measurement_type": "estimated", "metrics": out, "not_found": missing}

    def get_creator_metrics(self, args: dict) -> dict:
        _check_keys(args, {"product_ids"})
        ids = _ids_arg(args, METRICS_BATCH_MAX)
        out, missing = [], []
        for pid in ids:
            if pid not in self.products:
                missing.append(pid)
                continue
            c = self.creator_int(pid)
            out.append({"product_id": pid, "creator_count": c["creator_count"],
                        "creator_attributed_units_30d": c["attributed_units"],
                        "top1_creator_share": bp_to_ratio(c["top1_share_bp"])})
        return {"window": {"current": [self.w["cur_start"], self.w["cur_end"]]},
                "metrics": out, "not_found": missing}

    def call(self, name: str, args: dict) -> dict:
        if name not in ("product_search", "get_product_details", "get_sales_metrics", "get_creator_metrics"):
            raise ToolError("unknown_tool", f"no tool named {name!r}")
        return getattr(self, name)(args)


def product_ids_in(result: dict) -> set[str]:
    """Product IDs that a (non-error) tool result actually reports on."""
    out: set[str] = set()
    for key in ("results", "products", "metrics"):
        for row in result.get(key, []) or []:
            out.add(row["product_id"])
    return out
