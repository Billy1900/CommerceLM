import json
import sqlite3

import pytest

from commerce_gym import oracle
from commerce_gym.snapshot import SCHEMA, SnapshotConfig, build_snapshot

AS_OF = "2026-10-01T00:00:00Z"
CUR_DAY, PREV_DAY = "2026-09-15", "2026-08-15"      # one day inside each window
EARLY = "2026-09-16T08:00:00Z"                      # available before AS_OF


def make_db(path, products, daily=(), creator=()):
    """Hand-built snapshot. products: (id, category, market, price_cents, attrs)."""
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    con.executemany("INSERT INTO products VALUES (?,?,?,?,?,?,?)",
                    [(pid, f"{cat} {pid}", cat, "Brand", mkt, price, json.dumps(attrs))
                     for pid, cat, mkt, price, attrs in products])
    con.executemany("INSERT INTO product_daily VALUES (?,?,?,?,?,?)", list(daily))
    con.executemany("INSERT INTO product_creator_daily VALUES (?,?,?,?,?,?)", list(creator))
    con.executemany("INSERT INTO meta VALUES (?,?)",
                    [("snapshot_id", "fixture"), ("as_of", AS_OF), ("generator_version", "handmade"),
                     ("training_rights_status", "synthetic_no_restriction")])
    con.commit()
    con.close()
    return str(path)


def sales(pid, cur, prev):
    rows = [(pid, CUR_DAY, EARLY, cur, "estimated", 1)]
    if prev is not None:
        rows.append((pid, PREV_DAY, "2026-08-16T08:00:00Z", prev, "estimated", 1))
    return rows


def creators(pid, units):
    return [(pid, f"C{i:03d}", CUR_DAY, EARLY, u, 1) for i, u in enumerate(units)]


@pytest.fixture(autouse=True)
def _fresh_oracle_cache():
    oracle.clear_cache()
    yield
    oracle.clear_cache()


@pytest.fixture(scope="session")
def synth_path(tmp_path_factory):
    p = tmp_path_factory.mktemp("snap") / "synth.sqlite"
    build_snapshot(p, SnapshotConfig())
    return str(p)


@pytest.fixture
def worked_example(tmp_path):
    """Section 6.1 of the specification: six portable blenders, oracle = [P001, P002, P005]."""
    cat = "portable blender"
    data = {  # id: (price_cents, units, prev_units, creator units)  -> growth, top-1 share
        "P001": (2900, 15000, 11111, [24, 20, 20, 20, 16]),            # .35, .24
        "P002": (3500, 8000, 6557, [18, 17, 17, 16, 16, 16]),          # .22, .18
        "P003": (1900, 20000, 14285, [15, 15, 14, 14, 14, 14, 14]),    # .40, .15  price too low
        "P004": (3200, 18000, 12413, [85, 15]),                        # .45, .85  share too high
        "P005": (2500, 5000, 3906, [12] * 8 + [4]),                    # .28, .12
        "P006": (3900, 9000, 8333, [20] * 5),                          # .08, .20  growth too low
    }
    products = [(pid, cat, "US", v[0], {}) for pid, v in data.items()]
    daily = [r for pid, v in data.items() for r in sales(pid, v[1], v[2])]
    cre = [r for pid, v in data.items() for r in creators(pid, v[3])]
    return make_db(tmp_path / "worked.sqlite", products, daily, cre)
