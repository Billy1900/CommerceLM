"""Task specification for Merchant Product Finder (MPF) and its public/hidden split."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field

SORTS = ("units_30d_desc", "growth_30d_desc", "price_asc")


@dataclass(frozen=True)
class TaskSpec:
    """Structured, hidden definition of what the merchant asked for.

    All thresholds are integers (cents, units, basis points); see metrics.py.
    """
    category: str
    market: str = "US"
    attributes: dict[str, str] = field(default_factory=dict)   # equality on structured attributes
    price_min_cents: int | None = None      # inclusive
    price_max_cents: int | None = None      # inclusive
    units_30d_gte: int | None = None        # inclusive
    growth_bp_gt: int | None = None         # strict
    top1_share_bp_lte: int | None = None    # inclusive
    top_k: int = 3
    sort: str = "units_30d_desc"            # ties always broken by product_id ascending

    def __post_init__(self):
        if self.sort not in SORTS:
            raise ValueError(f"unknown sort {self.sort!r}")
        if self.top_k < 1:
            raise ValueError("top_k must be >= 1")

    def needs_sales(self) -> bool:
        return (self.units_30d_gte is not None or self.growth_bp_gt is not None
                or self.sort in ("units_30d_desc", "growth_30d_desc"))

    def needs_creators(self) -> bool:
        return self.top1_share_bp_lte is not None

    def key(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:16]


@dataclass(frozen=True)
class Task:
    task_id: str
    task_version: str
    family: str                  # MPF-01 / MPF-02 / MPF-04 / MPF-06
    difficulty: int
    snapshot_id: str
    as_of: str
    instruction: str             # the ONLY task text the policy sees
    spec: TaskSpec               # hidden
    expected_product_ids: list[str]   # hidden oracle output
    fault_plan: list[dict]       # hidden; [{"tool": name, "call_index": n}] transient failures
    split: str                   # hidden
    template_family: str
    provenance: dict

    def public(self) -> dict:
        """What may be shown to a policy. Never includes spec, oracle, split or fault plan."""
        return {"task_id": self.task_id, "snapshot_id": self.snapshot_id, "as_of": self.as_of,
                "instruction": self.instruction}

    def to_json(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_json(d: dict) -> "Task":
        d = dict(d)
        d["spec"] = TaskSpec(**d["spec"])
        return Task(**d)


# --------------------------------------------------------------------------- rendering

def _usd(cents: int) -> str:
    return f"${cents / 100:.2f}"


def _pct(bp: int) -> str:
    return f"{bp / 100:g}%"


SORT_TEXT = {
    "units_30d_desc": "units sold in the last 30 days, highest first",
    "growth_30d_desc": "30-day sales growth, highest first",
    "price_asc": "price, lowest first",
}


def constraint_phrases(spec: TaskSpec) -> list[str]:
    out = []
    for k, v in sorted(spec.attributes.items()):
        out.append(f"{k.replace('_', ' ')} is \"{v}\"")
    lo, hi = spec.price_min_cents, spec.price_max_cents
    if lo is not None and hi is not None:
        out.append(f"price between {_usd(lo)} and {_usd(hi)} inclusive")
    elif lo is not None:
        out.append(f"price at least {_usd(lo)}")
    elif hi is not None:
        out.append(f"price at most {_usd(hi)}")
    if spec.units_30d_gte is not None:
        out.append(f"at least {spec.units_30d_gte} units sold in the last 30 days")
    if spec.growth_bp_gt is not None:
        out.append(f"30-day sales growth strictly above {_pct(spec.growth_bp_gt)}")
    if spec.top1_share_bp_lte is not None:
        out.append(f"top-1 creator sales share at most {_pct(spec.top1_share_bp_lte)}")
    return out


def render_instruction(spec: TaskSpec, template: str) -> str:
    """Deterministic English rendering. Every hard constraint appears explicitly."""
    cons = constraint_phrases(spec)
    k = spec.top_k
    tail = (f"Rank by {SORT_TEXT[spec.sort]}; break ties by product ID in ascending order. "
            f"If fewer than {k} qualify, return only those that do; if none qualify, return an empty list.")
    if spec.sort == "growth_30d_desc":
        tail += " Products whose growth is undefined cannot be ranked and must be left out."
    if template == "T1":
        body = (f"Find up to {k} products in the \"{spec.category}\" category on {spec.market} TikTok Shop"
                + (" that meet all of these: " + "; ".join(cons) + "." if cons else "."))
    elif template == "T2":
        body = (f"I sell on TikTok Shop {spec.market}. In the \"{spec.category}\" category, which products"
                + (" satisfy every one of the following? " + "; ".join(c[0].upper() + c[1:] for c in cons) + "."
                   if cons else " are there?")
                + f" I want at most {k}.")
    elif template == "T3":
        body = (f"Product scouting request, market {spec.market}, category \"{spec.category}\", "
                f"maximum {k} results."
                + (" Requirements: " + ", ".join(cons) + "." if cons else ""))
    else:
        raise ValueError(template)
    return f"{body} {tail}"
