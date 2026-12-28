"""Measure what the CT branch contributes, where it can be measured at all.

The held-out test sites are public chest X-ray collections: **zero** of their
patients have a CT volume, and zero carry a drug-resistance label. The CT
encoder and the resistance head are therefore trained but never scored by the
main evaluation - ``res_auc`` is ``nan`` on test, and the missing-modality
sweep only ever drops X-rays.

The only place both exist is the validation split, where 26-30 patients have a
CT volume *and* a resistance label. That is a small sample and the numbers below
carry wide uncertainty, but measuring the CT branch on 29 patients is more
honest than claiming it works on the strength of the architecture diagram.

Method: score the CT-bearing patients twice with the same weights, once with
the CT volume supplied and once with it masked out, and compare. A branch that
contributes nothing produces identical scores.

Run as::

    python -m src.eval.ct_contribution --results results/aug2_shenzhen --test-source shenzhen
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
from ..data.manifest import encode_clinical, encode_genomic, fit_clinical, fit_genomic
from ..models.encoders import CTEncoder, CXREncoder, ClinicalEncoder, GenomicEncoder
from ..models.fusion import MultimodalTBNet
from ..run_experiments import build_splits

__all__ = ["ct_contribution"]


def _score(
    model: MultimodalTBNet,
    loader: DataLoader,
    device: str,
    drop_ct: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Score a loader, optionally masking CT out.

    Args:
        model: The loaded network.
        loader: Batches to score.
        device: Torch device.
        drop_ct: When true, present the batch as if no CT volume existed.

    Returns:
        Tuple of TB probabilities, resistance probabilities and resistance
        labels (``nan`` where unlabelled).
    """
    tb, res, lab = [], [], []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            inputs = {
                k: (v.to(device) if torch.is_tensor(v) else v)
                for k, v in batch.items()
                if k in ("cxr", "ct", "clinical", "genomic", "mask")
            }
            if drop_ct:
                inputs["ct"] = None
                if inputs.get("mask") is not None:
                    mask = inputs["mask"].clone()
                    mask[:, 1] = 0.0
                    inputs["mask"] = mask
            out = model(**inputs)
            tb.append(F.softmax(out.tb_logits, dim=1)[:, 1].cpu().numpy())
            res.append(F.softmax(out.resistance_logits, dim=1)[:, 1].cpu().numpy())
            y = batch.get("label_resistance")
            # The dataset marks an undefined resistance label with -1, not NaN.
            arr = y.cpu().numpy().astype(float) if torch.is_tensor(y) else np.full(len(tb[-1]), -1.0)
            arr[arr < 0] = np.nan
            lab.append(arr)
    return np.concatenate(tb), np.concatenate(res), np.concatenate(lab)


def ct_contribution(
    ckpt: Path,
    manifest: pd.DataFrame,
    test_source: str,
    cxr_dir: Path,
    ct_dir: Path,
    device: str,
) -> dict[str, object]:
    """Compare scores with and without the CT volume, on CT-bearing patients.

    Args:
        ckpt: Checkpoint to score with.
        manifest: Combined manifest.
        test_source: Which site the run held out, so the splits match training.
        cxr_dir: Cached X-ray directory.
        ct_dir: Cached CT directory.
        device: Torch device.

    Returns:
        Dict with the cohort size and, where labels allow, resistance AUC with
        and without CT, plus the mean absolute change in each probability.

    Raises:
        FileNotFoundError: If the checkpoint is absent.
        ValueError: If no validation patient has a CT volume.
    """
    from sklearn.metrics import roc_auc_score

    ckpt = Path(ckpt)
    if not ckpt.is_file():
        raise FileNotFoundError(ckpt)

    splits = build_splits(manifest, test_source=test_source)
    enc = fit_clinical(splits["train"])
    genomic_enc = fit_genomic(splits["train"])

    frame = splits["val"]
    with_ct = frame[frame["has_ct"].astype(bool)].reset_index(drop=True)
    if with_ct.empty:
        raise ValueError("no validation patient has a CT volume")

    state = torch.load(ckpt, map_location=device)
    model = MultimodalTBNet(
        CXREncoder(pretrained=False), CTEncoder(),
        ClinicalEncoder(int(state["encoders.clinical.net.0.weight"].shape[1])),
        GenomicEncoder(int(state["encoders.genomic.net.0.weight"].shape[1])),
    )
    model.load_state_dict(state)
    model.to(device)

    x, _ = encode_clinical(with_ct, enc)
    # Must match the encoder width read from the checkpoint above; omitting it
    # makes TBDataset zero-fill one column and the forward pass fails.
    g, _ = encode_genomic(with_ct, genomic_enc)
    loader = DataLoader(
        TBDataset(with_ct, cxr_dir, ct_dir, clinical=x, genomic=g, augment=False),
        batch_size=16, collate_fn=collate,
    )

    tb_on, res_on, labels = _score(model, loader, device, drop_ct=False)
    tb_off, res_off, _ = _score(model, loader, device, drop_ct=True)

    labelled = np.isfinite(labels)
    result: dict[str, object] = {
        "checkpoint": ckpt.name,
        "n_with_ct": int(len(with_ct)),
        "n_with_ct_and_resistance_label": int(labelled.sum()),
        "mean_abs_change_tb_prob": float(np.abs(tb_on - tb_off).mean()),
        "mean_abs_change_resistance_prob": float(np.abs(res_on - res_off).mean()),
        "max_abs_change_resistance_prob": float(np.abs(res_on - res_off).max()),
    }
    if labelled.sum() >= 10 and len(np.unique(labels[labelled])) > 1:
        result["resistance_auc_with_ct"] = float(roc_auc_score(labels[labelled], res_on[labelled]))
        result["resistance_auc_without_ct"] = float(roc_auc_score(labels[labelled], res_off[labelled]))
        result["resistance_auc_delta"] = (
            result["resistance_auc_with_ct"] - result["resistance_auc_without_ct"]  # type: ignore[operator]
        )
    return result


def main(argv: list[str] | None = None) -> int:
    """Measure the CT branch for every checkpoint in a results directory.

    Args:
        argv: Argument list; defaults to ``sys.argv[1:]``.

    Returns:
        Exit status.
    """
    ap = argparse.ArgumentParser(description="What does the CT branch contribute?")
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--test-source", required=True)
    ap.add_argument("--manifest", type=Path, default=Path("data/processed/manifest_all.csv"))
    ap.add_argument("--cxr-dir", type=Path, default=Path("data/processed/cxr"))
    ap.add_argument("--ct-dir", type=Path, default=Path("data/processed/ct"))
    a = ap.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    manifest = pd.read_csv(a.manifest, low_memory=False)

    out: dict[str, object] = {}
    print(f"\n{'=' * 78}\nCT BRANCH CONTRIBUTION — validation patients holding a CT volume")
    print("The held-out test sites have none, so this is the only place it can be measured.\n")
    for ckpt in sorted(a.results.glob("*.pt")):
        try:
            r = ct_contribution(ckpt, manifest, a.test_source, a.cxr_dir, a.ct_dir, device)
        except Exception as exc:  # noqa: BLE001 - report and continue
            print(f"  {ckpt.stem}: FAILED — {type(exc).__name__}: {exc}")
            continue
        out[ckpt.stem] = r
        print(f"  {ckpt.stem}  (n={r['n_with_ct']}, labelled={r['n_with_ct_and_resistance_label']})")
        print(f"    mean |change| masking CT out:  TB {r['mean_abs_change_tb_prob']:.4f}   "
              f"resistance {r['mean_abs_change_resistance_prob']:.4f} "
              f"(max {r['max_abs_change_resistance_prob']:.4f})")
        if "resistance_auc_with_ct" in r:
            print(f"    resistance AUC   with CT {r['resistance_auc_with_ct']:.4f}   "
                  f"without {r['resistance_auc_without_ct']:.4f}   "
                  f"delta {r['resistance_auc_delta']:+.4f}")
        print()

    dest = a.results / "ct_contribution.json"
    dest.write_text(json.dumps(out, indent=2, default=str))
    print(f"written: {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
