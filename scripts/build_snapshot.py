"""Build the synthetic snapshot and write its manifest next to it."""
import argparse
import json
from pathlib import Path

from commerce_gym.snapshot import SnapshotConfig, build_snapshot

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/snapshots/synth_us_20261001_v1.sqlite")
    a = ap.parse_args()
    manifest = build_snapshot(a.out, SnapshotConfig())
    Path(a.out).with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=2, sort_keys=True))
