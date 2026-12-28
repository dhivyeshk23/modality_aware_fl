"""Average several cross-site runs' predictions and score the ensemble.

Ensembling cuts the run-to-run variance that makes the federated comparisons
hard to read (docs/03 3.3): on fold B a single method's test AUC moves by up to
0.110 on seed alone. Averaging the probabilities of several runs is the cheapest
way to get a figure that does not depend on which seed was drawn.

**Only valid for cross-site runs, and this is not a detail.** `build_splits`
holds out the whole of one collection, so every seed sees an identical test set
and no model was ever trained on another's test patients. `build_within_source_splits`
re-draws the split from one collection, so the seeds disagree: seed 42 and seed
1337 share only 54 of 199 test patients, and **112 of seed 42's test patients
are in seed 7's training set**. Ensembling the within-source seeds would be
training-set leakage wearing an ensemble's clothes, which is why this script
refuses anything but a cross-site split.

Usage::

    python scripts/ensemble.py --test-source shenzhen \\
        --runs results/gen_shenzhen results/genseed1337_shenzhen \\
        --checkpoint federated_modality_aware.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset import TBDataset, collate  # noqa: E402
from src.data.manifest import (  # noqa: E402
    encode_clinical,
    encode_genomic,
    fit_clinical,
    fit_genomic,
)
from src.eval.report import predict  # noqa: E402
from src.models.encoders import (  # noqa: E402
    CTEncoder,
    CXREncoder,
    ClinicalEncoder,
    GenomicEncoder,
)
from src.models.fusion import TB_MODALITIES, MultimodalTBNet  # noqa: E402
from src.run_experiments import build_splits  # noqa: E402


def load_model(ckpt: Path, device: str) -> tuple[MultimodalTBNet, int]:
    """Load a checkpoint, reading every feature width from the weights.

    Args:
        ckpt: Path to the ``.pt`` file.
        device: Torch device.

    Returns:
        The model in eval mode, and its genomic input width - which differs
        between runs made before and after the genomic fix (1 against 24), and
        determines what the loader must feed it.
    """
    state = torch.load(ckpt, map_location=device)
    if "model" in state and "encoders.cxr.net.conv1.weight" not in state:
        state = state["model"]
    genomic_dim = int(state["encoders.genomic.net.0.weight"].shape[1])
    model = MultimodalTBNet(
        CXREncoder(pretrained=False), CTEncoder(),
        ClinicalEncoder(int(state["encoders.clinical.net.0.weight"].shape[1])),
        GenomicEncoder(genomic_dim),
        tb_modalities=TB_MODALITIES,
    ).to(device)
    model.load_state_dict(state)
    model.eval()
    return model, genomic_dim


def main() -> int:
    """Score each run and their probability-averaged ensemble."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", default="data/processed/manifest_all.csv")
    ap.add_argument("--cxr-dir", type=Path, default=Path("data/processed/cxr"))
    ap.add_argument("--ct-dir", type=Path, default=Path("data/processed/ct"))
    ap.add_argument("--test-source", default="shenzhen")
    ap.add_argument("--runs", nargs="+", required=True, help="result directories")
    ap.add_argument("--checkpoint", default="federated_modality_aware.pt")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    from sklearn.metrics import roc_auc_score

    device = "cuda" if torch.cuda.is_available() else "cpu"
    manifest = pd.read_csv(a.manifest)
    splits = build_splits(manifest, test_source=a.test_source, seed=42)
    test = splits["test"]
    enc = fit_clinical(splits["train"])
    genomic_enc = fit_genomic(splits["train"])

    x, _ = encode_clinical(test, enc)
    g_full, _ = encode_genomic(test, genomic_enc)

    print(f"ensemble over {len(a.runs)} runs | test site {a.test_source} (n={len(test)})")
    print(f"checkpoint: {a.checkpoint}\n")

    probs: list[np.ndarray] = []
    labels: np.ndarray | None = None
    rows: list[dict[str, object]] = []

    for run in a.runs:
        ckpt = Path(run) / a.checkpoint
        if not ckpt.is_file():
            print(f"  {run}: no {a.checkpoint}, skipped")
            continue
        model, genomic_dim = load_model(ckpt, device)
        # A pre-fix checkpoint expects one constant column; TBDataset's own
        # zero-fill is exactly that, so pass None rather than the real matrix.
        g = g_full if genomic_dim == g_full.shape[1] else None
        loader = DataLoader(
            TBDataset(test, a.cxr_dir, a.ct_dir, clinical=x, genomic=g, augment=False),
            batch_size=32, collate_fn=collate,
        )
        p, y, _ = predict(model, loader, device)
        auc = float(roc_auc_score(y, p))
        probs.append(p)
        labels = y
        rows.append({"run": Path(run).name, "genomic_dim": genomic_dim, "auc": auc})
        print(f"  {Path(run).name:<26} genomic_dim {genomic_dim:>2}   AUC {auc:.4f}")

    if len(probs) < 2 or labels is None:
        print("\nneed at least two runs to ensemble")
        return 1

    mean_p = np.mean(np.stack(probs), axis=0)
    ens = float(roc_auc_score(labels, mean_p))
    singles = [r["auc"] for r in rows]
    best = max(singles)
    avg = sum(singles) / len(singles)

    print(f"\n  {'mean of the individual AUCs':<26}      {avg:.4f}")
    print(f"  {'best single run':<26}      {best:.4f}")
    print(f"  {'ENSEMBLE (averaged probs)':<26}      {ens:.4f}")
    print(f"\n  gain over the average run: {ens - avg:+.4f}")
    print(f"  gain over the best run:    {ens - best:+.4f}")

    if a.out:
        Path(a.out).write_text(json.dumps(
            {"test_source": a.test_source, "checkpoint": a.checkpoint,
             "runs": rows, "mean_auc": avg, "best_auc": best, "ensemble_auc": ens},
            indent=2), encoding="utf-8")
        print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
