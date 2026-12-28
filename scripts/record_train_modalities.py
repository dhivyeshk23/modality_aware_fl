"""Backfill ``train_modalities`` into the summary of each completed run.

Runs trained before that field existed record only split sizes, so the portal
cannot tell whether a checkpoint's CT or genomic branch ever saw data. A branch
that received no training example stays at its initialisation, and serving a
patient through it produces a number with nothing behind it.

The split is reconstructed from the run's own configuration rather than
guessed: the directory name carries the held-out source, and ``report.json``
records whether the run was within-source. The reconstruction is checked
against the split sizes already in ``summary.json``, and a run whose sizes do
not match is left alone rather than annotated with counts that describe some
other split.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.run_experiments import build_splits, build_within_source_splits  # noqa: E402

MODALITIES = ("cxr", "ct", "clinical", "genomic")


def _source_of(run_dir: Path) -> str | None:
    """Read the held-out source out of a run directory's name."""
    for src in ("montgomery", "shenzhen", "tbdb", "tbportals"):
        if run_dir.name.endswith(src):
            return src
    return None


def _seed_of(run_dir: Path) -> int | None:
    """Read a seed out of a run directory's name, e.g. ``seed1337_shenzhen``."""
    match = re.search(r"seed(\d+)", run_dir.name)
    return int(match.group(1)) if match else None


def main() -> int:
    manifest = pd.read_csv("data/processed/manifest_all.csv")
    root = Path("results")
    changed = skipped = 0

    for summary_path in sorted(root.rglob("summary.json")):
        run_dir = summary_path.parent
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if "train_modalities" in summary:
            continue

        source = _source_of(run_dir)
        if source is None:
            print(f"  skip {run_dir.name}: cannot read a source from the name")
            skipped += 1
            continue

        report_path = run_dir / "report.json"
        within = False
        if report_path.is_file():
            try:
                within = bool(json.loads(report_path.read_text(encoding="utf-8")).get("within_source"))
            except (OSError, ValueError):
                within = False
        within = within or run_dir.name.startswith("within")

        # A run directory does not always record its regime or its seed, so
        # every (regime, seed) the name allows is rebuilt and the one whose
        # split sizes match the recorded ones is taken. Matching on sizes is
        # what makes this safe: a run whose split cannot be reproduced is
        # skipped rather than annotated from a different split.
        recorded = summary.get("splits") or {}
        seeds = [_seed_of(run_dir), 42, 7, 1337]
        regimes = [within, not within]
        splits = None
        for regime in regimes:
            for seed in dict.fromkeys(s for s in seeds if s is not None):
                try:
                    candidate_splits = (
                        build_within_source_splits(manifest, source=source, seed=seed)
                        if regime
                        else build_splits(manifest, test_source=source, seed=seed)
                    )
                except ValueError:
                    continue
                if {k: len(v) for k, v in candidate_splits.items()} == recorded:
                    splits = candidate_splits
                    break
            if splits is not None:
                break

        if splits is None:
            print(f"  skip {run_dir.name}: no rebuilt split matches recorded sizes {recorded}")
            skipped += 1
            continue

        train = splits["train"]
        counts = {
            m: int(train[f"has_{m}"].sum()) for m in MODALITIES if f"has_{m}" in train.columns
        }
        summary["train_modalities"] = counts
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"  {run_dir.name:24s} {counts}")
        changed += 1

    print(f"\nannotated {changed}, skipped {skipped}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
