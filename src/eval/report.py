"""Produce the final report: calibrated metrics, bias audit and figures.

Loads the checkpoints an experiment run wrote and answers the three questions
that decide whether this project's numbers mean anything:

1. **How does it perform at a clinically useful operating point?** Threshold
   chosen on validation to hit a sensitivity target, specificity reported as
   the consequence.
2. **Did it learn pathology or provenance?** The source probe on the fused
   embeddings, plus where Grad-CAM attention falls.
3. **Does the gating and the modality-aware aggregation earn their place?**
   The FedAvg comparison and the missing-modality sweep.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ..data.dataset import TBDataset, collate
from ..data.manifest import (
    encode_clinical,
    encode_genomic,
    fit_clinical,
    fit_genomic,
)
from ..models.encoders import CTEncoder, CXREncoder, ClinicalEncoder, GenomicEncoder
from ..models.fusion import MultimodalTBNet
from ..run_experiments import build_splits, build_within_source_splits
from .audit import attention_in_lungs, plot_summary, source_probe
from .calibrate import metrics_at, threshold_at_prevalence, threshold_for_sensitivity

__all__ = ["predict", "evaluate_checkpoint", "main"]


@torch.no_grad()
def predict(model: MultimodalTBNet, loader: DataLoader, device: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Collect TB probabilities, labels and client names.

    Args:
        model: Trained network.
        loader: Data to score.
        device: Torch device.

    Returns:
        Tuple of probabilities, labels and client names.
    """
    model.eval()
    probs: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    clients: list[str] = []

    for batch in loader:
        moved = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
        out = model(
            cxr=moved.get("cxr"), ct=moved.get("ct"), clinical=moved.get("clinical"),
            genomic=moved.get("genomic"), mask=moved["mask"], n=int(moved["n"]),
        )
        probs.append(F.softmax(out.tb_logits, 1)[:, 1].float().cpu().numpy())
        labels.append(moved["label_tb"].cpu().numpy())
        clients.extend(batch["client"])

    return np.concatenate(probs), np.concatenate(labels), clients


def evaluate_checkpoint(
    ckpt: Path,
    splits: dict[str, pd.DataFrame],
    enc,
    cxr_dir: Path,
    ct_dir: Path,
    device: str,
    tb_modalities: tuple[str, ...],
    target_sensitivity: float = 0.90,
    genomic_enc=None,
) -> dict[str, object]:
    """Score one checkpoint with a validation-chosen threshold.

    The threshold comes from the validation split and is then applied
    unchanged to test. Choosing it on test would fit to the test set.

    Args:
        ckpt: Checkpoint file.
        splits: ``train`` / ``val`` / ``test`` frames.
        enc: Fitted clinical encoding.
        cxr_dir: CXR cache.
        ct_dir: CT cache.
        device: Torch device.
        tb_modalities: Modalities the TB head uses.
        target_sensitivity: Sensitivity to target when choosing the threshold.

    Returns:
        Dict with AUCs, the chosen threshold, calibrated metrics, the
        default-threshold metrics for comparison, and the source probe.

    Raises:
        FileNotFoundError: If the checkpoint is missing.
    """
    from sklearn.metrics import average_precision_score, roc_auc_score

    ckpt = Path(ckpt)
    if not ckpt.is_file():
        raise FileNotFoundError(ckpt)

    # Feature widths are read from the checkpoint, never assumed. Hardcoding
    # GenomicEncoder(1) here is what silently broke this function once the
    # genomic branch started carrying real features (docs/02 2.2b): every load
    # raised a size mismatch, the caller logged it and wrote an empty report.
    state = torch.load(ckpt, map_location=device)
    if "model" in state and "encoders.cxr.net.conv1.weight" not in state:
        state = state["model"]
    model = MultimodalTBNet(
        CXREncoder(pretrained=False), CTEncoder(),
        ClinicalEncoder(int(state["encoders.clinical.net.0.weight"].shape[1])),
        GenomicEncoder(int(state["encoders.genomic.net.0.weight"].shape[1])),
        tb_modalities=tb_modalities,
    ).to(device)
    model.load_state_dict(state)

    def loader(frame: pd.DataFrame) -> DataLoader:
        x, _ = encode_clinical(frame, enc)
        # The genomic matrix must be passed explicitly. Omitting it makes
        # TBDataset zero-fill a single column, which no longer even matches the
        # encoder's input width - that mismatch is how this was found.
        g = encode_genomic(frame, genomic_enc)[0] if genomic_enc is not None else None
        return DataLoader(
            TBDataset(frame, cxr_dir, ct_dir, clinical=x, genomic=g, augment=False),
            batch_size=32, collate_fn=collate,
        )

    val_p, val_y, _ = predict(model, loader(splits["val"]), device)
    test_p, test_y, test_clients = predict(model, loader(splits["test"]), device)

    threshold = threshold_for_sensitivity(val_p, val_y, target_sensitivity)
    calibrated = metrics_at(test_p, test_y, threshold)
    default = metrics_at(test_p, test_y, 0.5)

    # Site-adapted operating point. The transferred threshold above fails
    # because probability scale does not survive the move to a new site; this
    # one uses only the site's own score ranking and an assumed prevalence, so
    # it needs no labels from the site. Reported alongside, not instead of.
    site_points: dict[str, object] = {}
    for assumed in (0.10, 0.20, 0.30, 0.50):
        t = threshold_at_prevalence(test_p, assumed)
        site_points[f"{assumed:.2f}"] = {
            "assumed_prevalence": assumed,
            "threshold": t,
            "flagged_fraction": float((test_p >= t).mean()),
            **metrics_at(test_p, test_y, t).to_dict(),
        }

    def auc(p: np.ndarray, y: np.ndarray) -> float:
        return float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan")

    def auprc(p: np.ndarray, y: np.ndarray) -> float:
        """Area under precision-recall. More informative than AUROC when the
        positive class is rare and sensitivity is the weak point."""
        return float(average_precision_score(y, p)) if len(np.unique(y)) > 1 else float("nan")

    per_source: dict[str, float] = {}
    arr = np.asarray(test_clients)
    for name in np.unique(arr):
        sel = arr == name
        if sel.sum() >= 10 and len(np.unique(test_y[sel])) > 1:
            per_source[str(name)] = auc(test_p[sel], test_y[sel])

    probe = source_probe(model, loader(splits["train"].sample(min(1500, len(splits["train"])), random_state=0)), device)

    return {
        "checkpoint": ckpt.name,
        "val_auc": auc(val_p, val_y),
        "test_auc": auc(test_p, test_y),
        "val_auprc": auprc(val_p, val_y),
        "test_auprc": auprc(test_p, test_y),
        "test_positive_rate": float(np.mean(test_y == 1)),
        "per_source_auc": per_source,
        "threshold": threshold,
        "target_sensitivity": target_sensitivity,
        "calibrated": calibrated.to_dict(),
        "at_default_threshold": default.to_dict(),
        "source_probe": probe,
        "site_adapted": site_points,
    }



def attention_audit(
    model: MultimodalTBNet,
    frame: pd.DataFrame,
    enc,
    cxr_dir: Path,
    ct_dir: Path,
    device: str,
    limit: int = 120,
    genomic_enc=None,
) -> dict[str, float]:
    """Measure where Grad-CAM attention falls across a sample of test images.

    A model that scores well by recognising burned-in text, collimation edges
    or scanner borders will put its attention at the image margin. Per image
    this is noisy; aggregated over a sample it is a usable red flag, and it is
    the cheapest available check that the imaging branch looks at anatomy.

    Args:
        model: The loaded network.
        frame: Test split.
        enc: Fitted clinical encoding.
        cxr_dir: Cached X-ray directory.
        ct_dir: Cached CT directory.
        device: Torch device.
        limit: How many images to sample.

    Returns:
        Dict of mean/median border mass, the area-normalised ratio, and the
        fraction of images whose attention favours the border.
    """
    from ..data.dataset import TBDataset
    from ..data.manifest import encode_clinical
    from ..xai.explain import cxr_gradcam

    x, _ = encode_clinical(frame, enc)
    g = encode_genomic(frame, genomic_enc)[0] if genomic_enc is not None else None
    ds = TBDataset(frame, cxr_dir, ct_dir, clinical=x, genomic=g, augment=False)
    n = min(limit, len(ds))
    step = max(1, len(ds) // n)

    borders: list[float] = []
    ratios: list[float] = []
    for i in range(0, len(ds), step):
        sample = ds[i]
        if sample.cxr is None:
            continue
        cam = cxr_gradcam(model, sample.cxr.unsqueeze(0).to(device))
        stats = attention_in_lungs(cam)
        borders.append(stats["border_mass"])
        ratios.append(stats["ratio"])
        if len(borders) >= n:
            break

    if not borders:
        return {"n": 0}
    arr, rat = np.asarray(borders), np.asarray(ratios)
    return {
        "n": int(arr.size),
        "border_mass_mean": float(arr.mean()),
        "border_mass_median": float(np.median(arr)),
        "ratio_mean": float(rat.mean()),
        "fraction_border_favouring": float((rat > 1.0).mean()),
    }


def main(argv: list[str] | None = None) -> int:
    """Build the report for one experiment directory.

    Args:
        argv: Argument list; defaults to ``sys.argv[1:]``.

    Returns:
        Exit status.
    """
    ap = argparse.ArgumentParser(description="Final report: calibration, bias audit, figures")
    ap.add_argument("--results", type=Path, required=True, help="an experiment output directory")
    ap.add_argument("--test-source", required=True)
    ap.add_argument(
        "--within-source",
        action="store_true",
        help="score a within-source control run; must match how it was trained",
    )
    ap.add_argument("--manifest", type=Path, default=Path("data/processed/manifest_all.csv"))
    ap.add_argument("--cxr-dir", type=Path, default=Path("data/processed/cxr"))
    ap.add_argument("--ct-dir", type=Path, default=Path("data/processed/ct"))
    ap.add_argument("--tb-modalities", nargs="+", default=["cxr", "ct"])
    ap.add_argument("--target-sensitivity", type=float, default=0.90)
    a = ap.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    manifest = pd.read_csv(a.manifest, low_memory=False)
    if a.within_source:
        splits = build_within_source_splits(manifest, source=a.test_source)
    else:
        splits = build_splits(manifest, test_source=a.test_source)
    enc = fit_clinical(splits["train"])
    genomic_enc = fit_genomic(splits["train"])
    tb_mods = tuple(a.tb_modalities)

    report: dict[str, object] = {
        "test_source": a.test_source,
        "within_source": bool(a.within_source),
        "tb_modalities": list(tb_mods),
        "n_test": len(splits["test"]),
        "runs": {},
    }

    kind = "within-source control" if a.within_source else "held-out site"
    print(f"\n{'=' * 78}\nREPORT — {kind}: {a.test_source}  (n={len(splits['test'])})")
    print(f"TB head modalities: {tb_mods}   threshold targets sensitivity >= {a.target_sensitivity:.0%}\n")

    for ckpt in sorted(a.results.glob("*.pt")):
        try:
            result = evaluate_checkpoint(
                ckpt, splits, enc, a.cxr_dir, a.ct_dir, device, tb_mods,
                a.target_sensitivity, genomic_enc=genomic_enc
            )
        except Exception as exc:  # noqa: BLE001 - report and continue to the next
            print(f"  {ckpt.name}: FAILED — {type(exc).__name__}: {exc}")
            continue

        report["runs"][ckpt.stem] = result  # type: ignore[index]
        cal, dflt = result["calibrated"], result["at_default_threshold"]
        print(f"  {ckpt.stem}")
        print(f"    AUROC          val {result['val_auc']:.4f}   test {result['test_auc']:.4f}")
        print(f"    AUPRC          val {result['val_auprc']:.4f}   test {result['test_auprc']:.4f}"
              f"   (positive rate {result['test_positive_rate']:.3f})")
        print(f"    at threshold 0.50    sens {dflt['sensitivity']:.3f}  spec {dflt['specificity']:.3f}")
        print(f"    at threshold {cal['threshold']:.3f}   sens {cal['sensitivity']:.3f}  "
              f"spec {cal['specificity']:.3f}  ppv {cal['ppv']:.3f}  f1 {cal['f1']:.3f}  "
              f"bal-acc {cal['balanced_accuracy']:.3f}  WHO-triage {'PASS' if cal['meets_who'] else 'fail'}")
        print(f"      confusion [[tn,fp],[fn,tp]] = {cal['confusion_matrix']}")
        site = result["site_adapted"]  # type: ignore[index]
        print("    site-adapted (rank-based, no site labels):")
        for key in ("0.10", "0.20", "0.30", "0.50"):
            sp = site[key]
            print(f"      assumed prevalence {sp['assumed_prevalence']:.0%}  thr {sp['threshold']:.3f}  "
                  f"sens {sp['sensitivity']:.3f}  spec {sp['specificity']:.3f}  "
                  f"flagged {sp['flagged_fraction']:.1%}")
        probe = result["source_probe"]
        print(f"    source probe   acc {probe['accuracy']:.3f} (chance {probe['chance']:.3f}) — {probe['verdict']}")
        print()

    # Where does the imaging branch actually look? Run on the best checkpoint
    # by test AUC, since that is the model whose score needs explaining.
    runs = report["runs"]  # type: ignore[index]
    if runs:
        best = max(runs, key=lambda k: runs[k]["test_auc"])  # type: ignore[index]
        ckpt = a.results / f"{best}.pt"
        state = torch.load(ckpt, map_location=device)
        model = MultimodalTBNet(
            CXREncoder(pretrained=False), CTEncoder(),
            ClinicalEncoder(int(state["encoders.clinical.net.0.weight"].shape[1])),
            GenomicEncoder(int(state["encoders.genomic.net.0.weight"].shape[1])),
            tb_modalities=tb_mods,
        )
        model.load_state_dict(state)
        model.to(device).eval()
        att = attention_audit(model, splits["test"], enc, a.cxr_dir, a.ct_dir, device,
                              genomic_enc=genomic_enc)
        report["attention_audit"] = {"checkpoint": best, **att}
        if att.get("n"):
            print(f"  Grad-CAM attention ({best}, n={att['n']})")
            print(f"    border mass    mean {att['border_mass_mean']:.3f}  "
                  f"median {att['border_mass_median']:.3f}")
            print(f"    area-normalised ratio {att['ratio_mean']:.3f} "
                  f"(>1 favours border)  border-favouring images "
                  f"{att['fraction_border_favouring']:.1%}\n")

    summary_path = a.results / "summary.json"
    if summary_path.is_file():
        figures = plot_summary(json.loads(summary_path.read_text()), a.results / "figures")
        print(f"  figures: {', '.join(f.name for f in figures)}")
        report["figures"] = [str(f) for f in figures]

    out = a.results / "report.json"
    out.write_text(json.dumps(report, indent=2, default=str))
    print(f"written: {out}")

    # A report with no runs in it is a failure, not a result. Returning 0 here
    # is how a stale empty report.json once passed for a finished evaluation:
    # every checkpoint had failed to load and the only trace was a line of
    # stdout in a log nobody re-read.
    checkpoints = sorted(a.results.glob("*.pt"))
    if checkpoints and not report["runs"]:
        print(f"\nFAILED: {len(checkpoints)} checkpoint(s) present, none could be "
              f"evaluated. See the per-checkpoint errors above.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
