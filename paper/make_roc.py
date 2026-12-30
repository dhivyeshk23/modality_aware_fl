"""Score the within-source checkpoints and draw the headline ROC curve.

No per-patient score was stored with the runs, only summary metrics, so the
curve cannot be drawn from the results files alone. This script reloads each
checkpoint, rebuilds that run's own split from its recorded seed, re-scores
the held-out test patients, and draws the ROC from those scores.

As a guard against drawing a curve that does not belong to the reported
number, each recomputed AUC is checked against the ``test.tb_auc`` already in
that run's ``summary.json``. A mismatch beyond 1e-6 aborts rather than
plotting, because a figure that disagrees with the tables is worse than no
figure.

The threshold is chosen on each run's own validation split at the target
sensitivity and then applied unchanged to test, which is the same procedure
``src/eval/report.py`` uses.

Usage:
    python paper/make_roc.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset import TBDataset, collate                      # noqa: E402
from src.data.manifest import encode_clinical, encode_genomic, load_encoding  # noqa: E402
from src.eval.calibrate import metrics_at, threshold_for_sensitivity  # noqa: E402
from src.eval.report import predict                                   # noqa: E402
from src.models.encoders import (CTEncoder, CXREncoder, ClinicalEncoder,  # noqa: E402
                                 GenomicEncoder)
from src.models.fusion import MultimodalTBNet                     # noqa: E402
from src.run_experiments import build_within_source_splits            # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "figures"
MANIFEST = ROOT / "data/processed/manifest_all.csv"
CXR_DIR = ROOT / "data/processed/cxr"
CT_DIR = ROOT / "data/processed/ct"
TARGET_SENS = 0.90

RUNS = [("seed42_shenzhen", 42), ("seed7_shenzhen", 7), ("seed1337_shenzhen", 1337)]


def score_run(run: str, seed: int, device: str) -> dict[str, object]:
    """Rebuild one run's split, re-score it, and return its curve inputs.

    Args:
        run: Directory name under ``results/``.
        seed: Seed that run was trained with, which also fixes its split.
        device: Torch device.

    Returns:
        Dict with test probabilities and labels, the validation-chosen
        threshold, and the recomputed AUC.

    Raises:
        SystemExit: If the recomputed AUC disagrees with the stored summary.
    """
    from sklearn.metrics import roc_auc_score

    run_dir = ROOT / "results" / run
    manifest = pd.read_csv(MANIFEST, low_memory=False)
    splits = build_within_source_splits(manifest, source="shenzhen", seed=seed)

    enc = load_encoding(run_dir / "clinical_encoding.json")
    gen_path = run_dir / "genomic_encoding.json"
    genomic_enc = load_encoding(gen_path) if gen_path.is_file() else None

    state = torch.load(run_dir / "centralised.pt", map_location=device)
    if "model" in state and "encoders.cxr.net.conv1.weight" not in state:
        state = state["model"]
    model = MultimodalTBNet(
        CXREncoder(pretrained=False), CTEncoder(),
        ClinicalEncoder(int(state["encoders.clinical.net.0.weight"].shape[1])),
        GenomicEncoder(int(state["encoders.genomic.net.0.weight"].shape[1])),
        tb_modalities=("cxr", "ct"),
    ).to(device)
    model.load_state_dict(state)

    def loader(frame: pd.DataFrame) -> DataLoader:
        x, _ = encode_clinical(frame, enc)
        g = encode_genomic(frame, genomic_enc)[0] if genomic_enc is not None else None
        return DataLoader(
            TBDataset(frame, CXR_DIR, CT_DIR, clinical=x, genomic=g, augment=False),
            batch_size=32, collate_fn=collate)

    val_p, val_y, _ = predict(model, loader(splits["val"]), device)
    test_p, test_y, _ = predict(model, loader(splits["test"]), device)

    auc = float(roc_auc_score(test_y, test_p))
    stored = json.loads((run_dir / "summary.json").read_text(
        encoding="utf-8"))["centralised"]["test"]["tb_auc"]
    if abs(auc - stored) > 1e-6:
        raise SystemExit(
            f"ABORT: {run} recomputed AUC {auc:.6f} but summary.json says "
            f"{stored:.6f}. The split or checkpoint does not match the run.")

    threshold = threshold_for_sensitivity(val_p, val_y, TARGET_SENS)
    point = metrics_at(test_p, test_y, threshold).to_dict()
    print(f"  {run:20s} AUC {auc:.4f}  (matches summary)  "
          f"sens {point['sensitivity']:.3f} spec {point['specificity']:.3f}")
    return {"run": run, "seed": seed, "probs": test_p, "labels": test_y,
            "auc": auc, "threshold": threshold, "point": point}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / "roc_within_source.json"
    if "--replot" in sys.argv and cache.is_file():
        print(f"Replotting from {cache} (pass no flag to re-score)")
        raw = json.loads(cache.read_text(encoding="utf-8"))
        scored = [{"run": r["run"], "seed": r["seed"],
                   "probs": np.asarray(r["probs"], dtype=float),
                   "labels": np.asarray(r["labels"], dtype=int),
                   "auc": r["auc"], "threshold": r["threshold"],
                   "point": r["operating_point"]} for r in raw["runs"]]
        plot_simple(scored)
        plot(scored)
        return 0

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Scoring the within-source checkpoints on {device} ...")
    scored = [score_run(run, seed, device) for run, seed in RUNS]

    payload = {
        "description": "Within-source (Shenzhen) held-out test ROC, three seeds",
        "n_test": int(len(scored[0]["labels"])),
        "target_sensitivity": TARGET_SENS,
        "runs": [{"run": s["run"], "seed": s["seed"], "auc": s["auc"],
                  "threshold": s["threshold"], "operating_point": s["point"],
                  "labels": s["labels"].astype(int).tolist(),
                  "probs": s["probs"].astype(float).tolist()} for s in scored],
    }
    data_path = cache
    data_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"  wrote {data_path}")

    plot_simple(scored)
    plot(scored)
    return 0


def plot(scored: list[dict[str, object]]) -> None:
    """Draw the ROC figure from already-scored runs."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager
    from matplotlib.patches import Rectangle
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    have = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = [f for f in ("DejaVu Sans", "Segoe UI", "Arial")
                                   if f in have] or ["sans-serif"]

    INK, MUTE, LINE = "#16202B", "#5B6B7B", "#1A6DBF"
    OKAY, SEED = "#2F7A4F", "#9DB8CE"

    grid = np.linspace(0.0, 1.0, 501)
    tprs = []
    fig, ax = plt.subplots(figsize=(9.6, 8.4))
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    # WHO triage-test target region: sensitivity >= 0.90, specificity >= 0.70.
    ax.add_patch(Rectangle((0.0, 0.90), 0.30, 0.10, facecolor=OKAY, alpha=0.11,
                           edgecolor=OKAY, linewidth=1.0, linestyle=(0, (4, 2)),
                           zorder=1))
    ax.text(0.118, 0.980, "WHO triage-test target", ha="center", va="center",
            fontsize=10.0, color=OKAY, fontweight="bold", zorder=4)
    ax.text(0.118, 0.957, "≥ 90 % sens.  ·  ≥ 70 % spec.",
            ha="center", va="center", fontsize=8.8, color=OKAY, zorder=4)

    for s in scored:
        fpr, tpr, _ = roc_curve(s["labels"], s["probs"])
        tprs.append(np.interp(grid, fpr, tpr))
        ax.plot(fpr, tpr, color=SEED, lw=1.5, zorder=2,
                label=f"seed {s['seed']}  —  AUC {s['auc']:.4f}")
    for t in tprs:
        t[0] = 0.0

    mean_tpr = np.mean(tprs, axis=0)
    sd_tpr = np.std(tprs, axis=0)
    aucs = np.array([s["auc"] for s in scored], dtype=float)
    ax.fill_between(grid, np.clip(mean_tpr - sd_tpr, 0, 1),
                    np.clip(mean_tpr + sd_tpr, 0, 1), color=LINE, alpha=0.16,
                    zorder=2, label="± 1 SD across seeds")
    ax.plot(grid, mean_tpr, color=LINE, lw=3.4, zorder=5,
            label=f"mean ROC  —  AUC {aucs.mean():.4f} ± {aucs.std(ddof=1):.4f}")
    ax.plot([0, 1], [0, 1], color=MUTE, lw=1.3, ls=(0, (5, 4)), zorder=1,
            label="chance  —  AUC 0.5000")

    # Operating points actually achieved, at each run's own validation-chosen
    # threshold. These are the numbers the screening portal uses.
    sens = np.array([s["point"]["sensitivity"] for s in scored])
    spec = np.array([s["point"]["specificity"] for s in scored])
    ax.scatter(1 - spec, sens, s=70, facecolor="#FFFFFF", edgecolor=OKAY,
               linewidth=2.0, zorder=6)
    inside = int(np.sum((sens >= 0.90) & (spec >= 0.70)))
    ax.scatter([1 - spec.mean()], [sens.mean()], s=165, marker="*",
               facecolor=OKAY, edgecolor="#FFFFFF", linewidth=1.3, zorder=7)
    ax.annotate(
        f"Mean operating point over the same 3 seeds\n"
        f"sensitivity {sens.mean():.3f} · specificity {spec.mean():.3f}\n"
        f"threshold chosen on validation, applied unchanged to test\n"
        f"{inside} of 3 seeds land inside the target region",
        xy=(1 - spec.mean(), sens.mean()), xytext=(0.40, 0.655),
        fontsize=9.6, color=INK, ha="left", zorder=8,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#FFFFFF",
                  edgecolor=OKAY, linewidth=1.4),
        arrowprops=dict(arrowstyle="-|>", color=OKAY, linewidth=1.6,
                        connectionstyle="arc3,rad=-0.25"))

    # The headline number, given its own weight.
    ax.text(0.97, 0.175, f"AUC  {aucs.mean():.4f}", ha="right", va="bottom",
            fontsize=30, fontweight="bold", color=LINE, zorder=7)
    ax.text(0.97, 0.125, f"± {aucs.std(ddof=1):.4f}  over 3 seeds",
            ha="right", va="bottom", fontsize=13, color=LINE, zorder=7)
    ax.text(0.97, 0.055, "Within-source held-out test · n = "
            f"{len(scored[0]['labels'])} patients\n"
            "one hospital, one scanner, both classes present", ha="right",
            va="bottom", fontsize=9.6, color=MUTE, zorder=7)

    ax.set_xlim(-0.012, 1.012)
    ax.set_ylim(-0.012, 1.012)
    ax.set_xlabel("False positive rate   (1 − specificity)", fontsize=12,
                  color=INK, labelpad=9)
    ax.set_ylabel("True positive rate   (sensitivity)", fontsize=12,
                  color=INK, labelpad=9)
    ax.set_title("Tuberculosis detection — receiver operating characteristic",
                 fontsize=15.5, fontweight="bold", color=INK, pad=14)
    ax.grid(True, color="#E3E8EE", lw=0.9, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#C6CFD8")
    ax.tick_params(colors=MUTE, labelsize=10)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.255), fontsize=10,
              frameon=True, facecolor="#FFFFFF", edgecolor="#D6DCE3",
              borderpad=0.7, labelspacing=0.55)

    fig.tight_layout()
    for ext, kw in (("png", {"dpi": 300}), ("svg", {}), ("pdf", {})):
        path = OUT / f"roc_within_source_detailed.{ext}"
        fig.savefig(path, facecolor="#FFFFFF", **kw)
        print(f"  wrote {path}")
    plt.close(fig)


def plot_simple(scored: list[dict[str, object]]) -> None:
    """Draw the plain ROC figure: one curve, chance line, AUC in the legend.

    This is the version for the slide and the paper. The annotated variant in
    :func:`plot` carries the seed curves, the spread band and the target
    region, which is more than a results slide needs.
    """
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    have = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = [f for f in ("DejaVu Sans", "Segoe UI", "Arial")
                                   if f in have] or ["sans-serif"]

    INK, MUTE, LINE = "#16202B", "#6B7A88", "#1A6DBF"

    grid = np.linspace(0.0, 1.0, 501)
    tprs = []
    for s in scored:
        fpr, tpr, _ = roc_curve(s["labels"], s["probs"])
        t = np.interp(grid, fpr, tpr)
        t[0] = 0.0
        tprs.append(t)
    mean_tpr = np.mean(tprs, axis=0)
    aucs = np.array([s["auc"] for s in scored], dtype=float)

    fig, ax = plt.subplots(figsize=(7.0, 6.2))
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    ax.plot([0, 1], [0, 1], color=MUTE, lw=1.2, ls=(0, (5, 4)), zorder=2,
            label="Chance (AUC = 0.500)")
    ax.plot(grid, mean_tpr, color=LINE, lw=2.4, zorder=3,
            label=f"ROC (AUC = {aucs.mean():.3f} ± {aucs.std(ddof=1):.3f})")

    sens = float(np.mean([s["point"]["sensitivity"] for s in scored]))
    spec = float(np.mean([s["point"]["specificity"] for s in scored]))
    ax.plot([1 - spec], [sens], marker="o", markersize=7, color=LINE,
            markerfacecolor="#FFFFFF", markeredgewidth=1.8, zorder=4,
            linestyle="none",
            label=f"Operating point (sens. {sens:.2f}, spec. {spec:.2f})")

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("False positive rate  (1 − specificity)", fontsize=11.5,
                  color=INK, labelpad=8)
    ax.set_ylabel("True positive rate  (sensitivity)", fontsize=11.5,
                  color=INK, labelpad=8)
    ax.set_title("ROC — tuberculosis detection", fontsize=13.5,
                 fontweight="bold", color=INK, pad=24)
    ax.text(0.5, 1.018, f"Within-source held-out test  ·  n = "
            f"{len(scored[0]['labels'])} patients  ·  mean of 3 seeds",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=9.4,
            color=MUTE)
    ax.grid(True, color="#E6EAEF", lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#C6CFD8")
    ax.tick_params(colors=MUTE, labelsize=10)
    ax.legend(loc="lower right", fontsize=10, frameon=True,
              facecolor="#FFFFFF", edgecolor="#D6DCE3", borderpad=0.6)
    fig.tight_layout()
    for ext, kw in (("png", {"dpi": 300}), ("svg", {}), ("pdf", {})):
        path = OUT / f"roc_within_source.{ext}"
        fig.savefig(path, facecolor="#FFFFFF", **kw)
        print(f"  wrote {path}")
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
