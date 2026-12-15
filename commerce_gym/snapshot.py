"""Synthetic, seeded, point-in-time market snapshot stored in SQLite.

This is a stand-in for an authorized FastMoss extract. It is fully synthetic:
no real product, shop or creator data is used. The schema follows section 3.2
of the specification (event_time / available_at / revision_version).

Deliberate hazards planted in the data, so the oracle and tools can be tested:
  - records and revisions that only become available after `as_of`
  - products with no previous-window sales (growth undefined)
  - products with no creator-attributed sales (creator share undefined)
  - products in another market (UK) that match the same categories
  - titles that omit or do not state the structured attributes
"""
from __future__ import annotations

import hashlib
import json
import random
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from .metrics import as_of_day

GENERATOR_VERSION = "snapshot_gen_v1"

SCHEMA = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE products (
    product_id   TEXT PRIMARY KEY,
    title        TEXT NOT NULL,
    category     TEXT NOT NULL,
    brand        TEXT NOT NULL,
    market       TEXT NOT NULL,
    price_cents  INTEGER NOT NULL,
    attributes   TEXT NOT NULL          -- JSON object
);
CREATE TABLE product_daily (
    product_id       TEXT NOT NULL,
    event_date       TEXT NOT NULL,     -- ISO date, UTC
    available_at     TEXT NOT NULL,     -- ISO timestamp, UTC
    units            INTEGER NOT NULL,
    measurement_type TEXT NOT NULL,     -- 'estimated'
    revision_version INTEGER NOT NULL,
    PRIMARY KEY (product_id, event_date, revision_version)
);
CREATE TABLE product_creator_daily (
    product_id       TEXT NOT NULL,
    creator_id       TEXT NOT NULL,
    event_date       TEXT NOT NULL,
    available_at     TEXT NOT NULL,
    units            INTEGER NOT NULL,
    revision_version INTEGER NOT NULL,
    PRIMARY KEY (product_id, creator_id, event_date, revision_version)
);
CREATE INDEX idx_pd ON product_daily (event_date, product_id);
CREATE INDEX idx_pcd ON product_creator_daily (event_date, product_id);
"""

# category -> (price range in cents, {attribute: [values]})
CATEGORIES: dict[str, tuple[tuple[int, int], dict[str, list[str]]]] = {
    "portable blender": ((1500, 5500), {"power_source": ["usb rechargeable", "battery", "corded"],
                                         "capacity": ["300 ml", "400 ml", "600 ml"]}),
    "led strip lights": ((800, 4000), {"length": ["5 m", "10 m", "20 m"],
                                       "control": ["remote", "app", "voice"]}),
    "yoga mat": ((1200, 6000), {"material": ["tpe", "pvc", "natural rubber"],
                                "thickness": ["4 mm", "6 mm", "8 mm"]}),
    "phone case": ((500, 3000), {"material": ["silicone", "leather", "clear tpu"],
                                 "feature": ["magnetic", "card holder", "shockproof"]}),
    "water bottle": ((900, 4500), {"material": ["stainless steel", "glass", "tritan plastic"],
                                   "capacity": ["500 ml", "750 ml", "1 l"]}),
    "wireless earbuds": ((1500, 9000), {"noise_cancelling": ["yes", "no"],
                                        "battery_life": ["6 h", "8 h", "12 h"]}),
    "makeup brush set": ((700, 4000), {"piece_count": ["8 piece", "12 piece", "18 piece"],
                                       "bristle": ["synthetic", "natural"]}),
    "pet grooming glove": ((600, 2500), {"pet_type": ["dog", "cat", "dog and cat"],
                                         "side": ["single", "pair"]}),
}
BRANDS = ["Aurelo", "Brixa", "Cavani", "Doremi", "Elvano", "Fintra", "Gusto", "Havel",
          "Ionix", "Jarvo", "Kelda", "Lumora"]


@dataclass(frozen=True)
class SnapshotConfig:
    snapshot_id: str = "synth_us_20261001_v1"
    as_of: str = "2026-10-01T00:00:00Z"
    seed: int = 20261001
    products_per_category: int = 48
    creators: int = 400


def _ts(day, hour: int = 8) -> str:
    return datetime(day.year, day.month, day.day, hour).strftime("%Y-%m-%dT%H:%M:%SZ")


def build_snapshot(path: str | Path, cfg: SnapshotConfig = SnapshotConfig()) -> dict:
    """Create the SQLite snapshot at `path` and return its manifest."""
    path = Path(path)
    if path.exists():
        path.unlink()
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(cfg.seed)
    d0 = as_of_day(cfg.as_of)
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)

    products, daily, creator_daily = [], [], []
    pid_n = 0
    for category, ((plo, phi), attrs) in CATEGORIES.items():
        for _ in range(cfg.products_per_category):
            pid_n += 1
            pid = f"P{pid_n:05d}"
            brand = rng.choice(BRANDS)
            a = {k: rng.choice(v) for k, v in attrs.items()}
            # Titles state each attribute only some of the time (keyword search is lossy).
            shown = [v for v in a.values() if rng.random() < 0.6]
            title = " ".join([brand, category.title(), *[s.title() for s in shown],
                              rng.choice(["Pro", "Mini", "Plus", "Lite", "Max", "Go"])])
            market = "UK" if rng.random() < 0.12 else "US"
            # Round prices to .x9/.x0 so several products share an exact price boundary.
            price = rng.randrange(plo, phi + 1, 100) + rng.choice([0, 0, 99, 49])
            products.append((pid, title, category, brand, market, price, json.dumps(a, sort_keys=True)))

            # --- daily sales -------------------------------------------------
            kind = rng.random()
            base = rng.choice([3, 8, 20, 60, 150, 400])
            trend = rng.choice([0.5, 0.8, 1.0, 1.0, 1.2, 1.25, 1.5, 2.2])
            new_listing = kind < 0.08        # no previous-window sales
            for off in range(75, -4, -1):    # also a few dates on/after as_of (future)
                day = d0 - timedelta(days=off)
                in_cur = off <= 30
                if new_listing and not in_cur:
                    continue
                level = base * (trend if in_cur else 1.0)
                units = max(0, int(rng.gauss(level, level * 0.25)))
                if rng.random() < 0.03:
                    continue                 # missing day
                avail = day + timedelta(days=1)
                daily.append((pid, day.isoformat(), _ts(avail), units, "estimated", 1))
                r = rng.random()
                if r < 0.04:                 # revision published in time
                    daily.append((pid, day.isoformat(), _ts(avail + timedelta(days=2)),
                                  max(0, units + rng.randint(-3, 9)), "estimated", 2))
                elif r < 0.07 and off <= 20:  # late correction, published after as_of
                    daily.append((pid, day.isoformat(), _ts(d0 + timedelta(days=rng.randint(1, 9))),
                                  units * 3 + 50, "estimated", 2))

            # --- creator attribution (current window + a little before/after) --
            if rng.random() < 0.07:
                continue                     # no creator-attributed sales at all
            n_cre = rng.choice([1, 2, 2, 3, 4, 6, 9])
            ids = rng.sample(range(cfg.creators), n_cre)
            weights = [rng.random() ** rng.choice([1, 2, 4]) + 0.02 for _ in ids]
            tot_w = sum(weights)
            attributed_frac = rng.uniform(0.3, 0.9)
            for off in range(34, -3, -1):
                day = d0 - timedelta(days=off)
                level = base * (trend if off <= 30 else 1.0) * attributed_frac
                for cid, w in zip(ids, weights):
                    u = max(0, int(rng.gauss(level * w / tot_w, 1 + level * w / tot_w * 0.3)))
                    if u == 0 and rng.random() < 0.5:
                        continue
                    creator_daily.append((pid, f"C{cid:04d}", day.isoformat(),
                                          _ts(day + timedelta(days=1)), u, 1))
                    if off <= 10 and rng.random() < 0.02:   # late correction, after as_of
                        creator_daily.append((pid, f"C{cid:04d}", day.isoformat(),
                                              _ts(d0 + timedelta(days=3)), u * 5 + 40, 2))

    con.executemany("INSERT INTO products VALUES (?,?,?,?,?,?,?)", products)
    con.executemany("INSERT INTO product_daily VALUES (?,?,?,?,?,?)", daily)
    con.executemany("INSERT INTO product_creator_daily VALUES (?,?,?,?,?,?)", creator_daily)
    meta = {
        "snapshot_id": cfg.snapshot_id, "as_of": cfg.as_of, "seed": str(cfg.seed),
        "generator_version": GENERATOR_VERSION, "source": "synthetic",
        "currency": "USD", "timezone": "UTC", "measurement_type": "estimated",
        "training_rights_status": "synthetic_no_restriction",
    }
    con.executemany("INSERT INTO meta VALUES (?,?)", list(meta.items()))
    con.commit()
    counts = {t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
              for t in ("products", "product_daily", "product_creator_daily")}
    checksum = content_checksum(con)
    con.close()
    return {**meta, "rows": counts, "content_sha256": checksum, "path": str(path)}


def content_checksum(con: sqlite3.Connection) -> str:
    """Checksum of logical content (independent of SQLite file layout)."""
    h = hashlib.sha256()
    for table, order in (("meta", "key"), ("products", "product_id"),
                         ("product_daily", "product_id, event_date, revision_version"),
                         ("product_creator_daily", "product_id, creator_id, event_date, revision_version")):
        for row in con.execute(f"SELECT * FROM {table} ORDER BY {order}"):
            h.update(repr(tuple(row)).encode())
    return h.hexdigest()


def open_readonly(path: str | Path) -> sqlite3.Connection:
    con = sqlite3.connect(f"file:{Path(path).resolve()}?mode=ro", uri=True, check_same_thread=False)
    con.row_factory = sqlite3.Row
    return con


def read_meta(con: sqlite3.Connection) -> dict[str, str]:
    return {r[0]: r[1] for r in con.execute("SELECT key, value FROM meta")}
