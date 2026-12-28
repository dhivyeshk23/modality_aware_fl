"""Print a comparison table across result directories, straight from the JSON.

Hand-copying numbers out of `summary.json` into the docs is how a stale figure
survives a rerun. This reads the files instead::

    python scripts/compare_runs.py results/aug2_shenzhen results/gen_shenzhen
    python scripts/compare_runs.py --markdown results/genseed*_shenzhen

For the TB head it reports held-out test AUC. For the resistance head it
reports validation AUC, both final-epoch and best-epoch, because the held-out
public collections carry no resistance labels at all (``n_resistance = 0``).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

RUNS = ("centralised", "federated_modality_aware", "federated_fedavg")
LABEL = {
    "centralised": "Centralised",
    "federated_modality_aware": "FL, modality-aware",
    "federated_fedavg": "FL, plain FedAvg",
}


def read(path: Path) -> dict:
    """Load one run's summary, returning the metrics this script reports."""
    summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    out: dict[str, dict[str, float]] = {}
    for key in RUNS:
        if key not in summary:
            continue
        block = summary[key]
        history = block.get("history") or []
        res = [e.get("res_auc") for e in history
               if e.get("res_auc") is not None and not math.isnan(e["res_auc"])]
        test = block.get("test") or {}
        out[key] = {
            "test_tb_auc": test.get("tb_auc", float("nan")),
            "test_tb_sens": test.get("tb_sens", float("nan")),
            "test_tb_spec": test.get("tb_spec", float("nan")),
            "val_tb_auc": history[-1].get("tb_auc", float("nan")) if history else float("nan"),
            "val_res_final": res[-1] if res else float("nan"),
            "val_res_best": max(res) if res else float("nan"),
        }
    return out


def spread(values: list[float]) -> str:
    """Format mean ± sample sd over repeated runs."""
    vals = [v for v in values if not math.isnan(v)]
    if not vals:
        return "—"
    if len(vals) == 1:
        return f"{vals[0]:.4f}"
    mean = sum(vals) / len(vals)
    sd = (sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5
    return f"{mean:.4f} ± {sd:.4f}"


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dirs", nargs="+", help="result directories to compare")
    ap.add_argument("--markdown", action="store_true", help="emit a markdown table")
    ap.add_argument("--aggregate", action="store_true",
                    help="treat the directories as repeats and report mean ± sd")
    a = ap.parse_args()

    data = {Path(d).name: read(Path(d)) for d in a.dirs}

    if a.aggregate:
        header = ["Run", "test TB AUC", "val res AUC (best)"]
        rows = [
            [LABEL[k],
             spread([v[k]["test_tb_auc"] for v in data.values() if k in v]),
             spread([v[k]["val_res_best"] for v in data.values() if k in v])]
            for k in RUNS if any(k in v for v in data.values())
        ]
        print(f"{len(data)} runs: {', '.join(data)}\n")
    else:
        header = ["Run"] + [f"{name}" for name in data]
        rows = []
        for k in RUNS:
            if not any(k in v for v in data.values()):
                continue
            rows.append([LABEL[k]] + [
                (f"{v[k]['test_tb_auc']:.4f} / {v[k]['val_res_best']:.4f}"
                 if k in v else "—")
                for v in data.values()
            ])
        print("cell = held-out test TB AUC / best validation resistance AUC\n")

    if a.markdown:
        print("| " + " | ".join(header) + " |")
        print("|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|")
        for row in rows:
            print("| " + " | ".join(row) + " |")
    else:
        widths = [max(len(str(r[i])) for r in [header, *rows]) for i in range(len(header))]
        for row in [header, *rows]:
            print("  ".join(str(c).ljust(w) for c, w in zip(row, widths)))


if __name__ == "__main__":
    main()
