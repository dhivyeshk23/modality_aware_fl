"""Run the full experiment suite and write results for the report.

Four runs, in this order:

1. **Centralised** - all data pooled. The upper bound; every federated number
   is meaningful only relative to this.
2. **Federated, modality-aware aggregation** - the proposed method.
3. **Federated, plain FedAvg** - the ablation. The gap between 2 and 3 is the
   contribution.
4. **Missing-modality stress test** - modalities dropped at increasing rates
   at inference, measuring graceful degradation.

Evaluation protocol, which matters more than the numbers themselves:

* **Shenzhen and Montgomery are held out entirely** as the honest test set.
  They are the only sources whose TB and non-TB images come from the same
  institution on the same equipment, so an AUC there reflects pathology rather
  than scanner signature.
* ``tbdb`` is reported separately and labelled as inflated: its TB images come
  from NLM/Belarus and its normals from the RSNA pneumonia challenge, so part
  of any score there is dataset discrimination.
* TB Portals clients hold no negatives, so the TB head cannot be evaluated on
  them at all. They supply positives and the resistance labels.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .data.dataset import TBDataset, collate, make_clients
from .data.manifest import (
    encode_clinical,
    encode_genomic,
    fit_clinical,
    fit_genomic,
    save_encoding,
)
from .models.encoders import CTEncoder, CXREncoder, ClinicalEncoder, GenomicEncoder
from .models.fusion import MultimodalTBNet
from .train import TrainConfig, class_weights, evaluate, run_centralised, run_federated

__all__ = ["HOLDOUT_SOURCES", "build_splits", "main"]

#: Sources reserved for the honest test set: within-source negatives.
HOLDOUT_SOURCES: tuple[str, ...] = ("shenzhen", "montgomery")


def build_splits(
    manifest: pd.DataFrame,
    test_source: str = "montgomery",
    val_fraction: float = 0.12,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Split into train / val / test, holding out one whole site.

    **Why one site rather than both.** Shenzhen and Montgomery are the only
    collections whose TB and non-TB images come from the same institution on
    the same equipment. Holding *both* out leaves a training set in which
    source predicts the label perfectly - every negative from ``tbdb``, every
    TB Portals case positive - so the cheapest way to fit the data is to
    recognise the collection rather than the disease. Measured, that gap was
    stark: validation AUC 1.00 against held-out AUC 0.78.

    Putting one of them in training supplies the only data where source
    carries no label information, which is what forces the network toward
    pathology. The other is still an entirely unseen site, so the test remains
    an honest measure of transfer.

    Run it both ways (``test_source="montgomery"`` then ``"shenzhen"``) and
    report both folds: Montgomery is small (138) so its interval is wide,
    while Shenzhen (662) gives the tighter estimate.

    Args:
        manifest: Combined manifest.
        test_source: Which site to hold out entirely for testing.
        val_fraction: Fraction of the remainder used for validation.
        seed: Random seed.

    Returns:
        Dict with ``train``, ``val``, ``test`` frames.

    Raises:
        ValueError: If ``test_source`` is absent, or holding it out would
            leave no within-source negatives in training.
    """
    from sklearn.model_selection import train_test_split

    source = manifest["source"].astype(str)
    if test_source not in set(source):
        raise ValueError(f"source {test_source!r} not in manifest; have {sorted(set(source))}")

    remaining = [s for s in HOLDOUT_SOURCES if s != test_source]
    if not any(s in set(source) for s in remaining):
        raise ValueError(
            f"holding out {test_source!r} leaves no within-source negatives in training; "
            f"expected one of {remaining} to be present"
        )

    test = manifest[source == test_source].reset_index(drop=True)
    rest = manifest[source != test_source].reset_index(drop=True)

    strat = rest["label_tb"] if rest["label_tb"].nunique() > 1 else None
    train, val = train_test_split(rest, test_size=val_fraction, random_state=seed, stratify=strat)

    return {
        "train": train.reset_index(drop=True),
        "val": val.reset_index(drop=True),
        "test": test.reset_index(drop=True),
    }



def build_within_source_splits(
    manifest: pd.DataFrame,
    source: str = "shenzhen",
    val_fraction: float = 0.15,
    test_fraction: float = 0.30,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Split a single collection into train / val / test.

    This is the decisive control for §1.6. Shenzhen and Montgomery are the only
    collections whose TB and non-TB images were acquired at one institution on
    one set of equipment, so *within* either of them the source of an image
    carries no information about its label. A model trained and tested here
    cannot score by recognising the collection; whatever AUC it reaches is
    attributable to the image content.

    The cross-site folds cannot settle this. They mix collections in training,
    and the source probe shows the resulting representation identifies the
    collection at 0.78-0.80 accuracy against 0.41-0.47 chance, so part of their
    headline number may be dataset discrimination. This split removes that
    possibility by construction, at the cost of a far smaller sample.

    Args:
        manifest: Combined manifest.
        source: Which collection to use, in and out.
        val_fraction: Fraction held out for validation.
        test_fraction: Fraction held out for test.
        seed: Random seed.

    Returns:
        Dict with ``train``, ``val``, ``test`` frames, all from ``source``.

    Raises:
        ValueError: If the collection is absent or has only one class.
    """
    from sklearn.model_selection import train_test_split

    col = manifest["source"].astype(str)
    if source not in set(col):
        raise ValueError(f"source {source!r} not in manifest; have {sorted(set(col))}")

    frame = manifest[col == source].reset_index(drop=True)
    if frame["label_tb"].nunique() < 2:
        raise ValueError(f"source {source!r} has only one class; a within-source split is meaningless")

    rest, test = train_test_split(
        frame, test_size=test_fraction, random_state=seed, stratify=frame["label_tb"]
    )
    train, val = train_test_split(
        rest,
        test_size=val_fraction / (1.0 - test_fraction),
        random_state=seed,
        stratify=rest["label_tb"],
    )
    return {
        "train": train.reset_index(drop=True),
        "val": val.reset_index(drop=True),
        "test": test.reset_index(drop=True),
    }


def _loader(
    frame: pd.DataFrame,
    enc,
    cxr_dir: Path,
    ct_dir: Path,
    batch_size: int,
    augment: bool,
    genomic_enc=None,
) -> DataLoader:
    """Build a loader for one frame using shared feature encodings.

    Args:
        frame: Manifest rows.
        enc: Fitted clinical encoding.
        cxr_dir: CXR cache.
        ct_dir: CT cache.
        batch_size: Batch size.
        augment: Whether to augment and shuffle.
        genomic_enc: Fitted genomic encoding. When ``None`` the dataset falls
            back to a single zero column, which is what it did for every run
            before this was wired up - the genomic encoder was being trained on
            a constant. Pass one.

    Returns:
        A ``DataLoader`` over the frame.
    """
    x, _ = encode_clinical(frame, enc)
    g = encode_genomic(frame, genomic_enc)[0] if genomic_enc is not None else None
    ds = TBDataset(frame, cxr_dir, ct_dir, clinical=x, genomic=g, augment=augment)
    return DataLoader(ds, batch_size=batch_size, shuffle=augment, collate_fn=collate)


def distribute_negatives(
    train: pd.DataFrame, seed: int = 42, source: str = "tbdb"
) -> pd.DataFrame:
    """Give every federated client a share of the TB-negative patients.

    TB Portals publishes only confirmed TB cases, so each country client holds
    positives alone. A client with one class trains the model to answer "TB"
    unconditionally, and federated averaging then propagates that collapse to
    the global model - the federated result would be poor for a reason that
    has nothing to do with federation.

    A real TB clinic does of course also see patients who turn out not to have
    TB; those cases simply were not published. Reassigning a proportional share
    of the public negatives to each client models the data a participating
    hospital would actually hold.

    **This is a simulation assumption and must be stated as one in the report.**
    The negatives are physically from other collections, so this models the
    *label distribution* a real client would see, not its imaging
    characteristics. The honest holdout (Shenzhen, Montgomery) is untouched by
    this, which is why it remains the headline metric.

    Args:
        train: Training rows.
        seed: Random seed for the assignment.
        source: Which source's negatives to redistribute.

    Returns:
        A copy of ``train`` with the ``client`` column reassigned for the
        redistributed negatives.

    Raises:
        ValueError: If no negatives from ``source`` are available.
    """
    out = train.copy()
    is_neg = (out["label_tb"] == 0) & (out["source"].astype(str) == source)
    if not bool(is_neg.any()):
        raise ValueError(f"no negatives from {source!r} to distribute")

    positive_clients = (
        out.loc[out["label_tb"] == 1, "client"].astype(str).value_counts()
    )
    # Clients that already hold negatives need no help.
    has_neg = set(out.loc[out["label_tb"] == 0, "client"].astype(str).unique()) - {source}
    targets = [c for c in positive_clients.index if c not in has_neg]
    if not targets:
        return out

    weights = positive_clients[targets].to_numpy(dtype=float)
    weights = weights / weights.sum()

    neg_index = np.array(out.index[is_neg].to_numpy(), copy=True)
    rng = np.random.RandomState(seed)
    rng.shuffle(neg_index)

    # Keep a third with the original source so it remains a real client too.
    keep = int(len(neg_index) * 0.33)
    to_assign = neg_index[keep:]
    assignment = rng.choice(targets, size=len(to_assign), p=weights)
    out.loc[to_assign, "client"] = assignment

    return out


def _client_modalities(frame: pd.DataFrame) -> tuple[frozenset[str], dict[str, int]]:
    """Determine which modalities a client holds and how many of each.

    Args:
        frame: That client's rows.

    Returns:
        Tuple of the modality set and per-modality sample counts. ``clinical``
        is always present because age and sex are imputed for every row; the
        imaging and genomic modalities are counted from their presence flags.
    """
    counts = {
        "cxr": int(pd.to_numeric(frame.get("has_cxr", 0), errors="coerce").fillna(0).sum()),
        "ct": int(pd.to_numeric(frame.get("has_ct", 0), errors="coerce").fillna(0).sum()),
        "clinical": len(frame),
        "genomic": int(pd.to_numeric(frame.get("has_genomic", 0), errors="coerce").fillna(0).sum()),
    }
    held = frozenset(m for m, n in counts.items() if n > 0)
    return held, {m: n for m, n in counts.items() if n > 0}


@torch.no_grad()
def missing_modality_sweep(
    model: MultimodalTBNet,
    frame: pd.DataFrame,
    enc,
    cxr_dir: Path,
    ct_dir: Path,
    cfg: TrainConfig,
    rates: tuple[float, ...] = (0.0, 0.25, 0.5, 0.8),
    seed: int = 0,
    genomic_enc=None,
) -> list[dict[str, float]]:
    """Measure degradation as modalities are withheld at inference.

    Drops the CXR for a random fraction of patients, leaving clinical data
    only, and reports how performance falls. A gated fusion head should
    degrade gracefully where naive concatenation collapses.

    Args:
        model: Trained network.
        frame: Evaluation rows.
        enc: Fitted clinical encoding.
        cxr_dir: CXR cache.
        ct_dir: CT cache.
        cfg: Training configuration, for device and loss settings.
        rates: Fractions of patients to strip the X-ray from.
        seed: Random seed for which patients lose their image.
        genomic_enc: Fitted genomic encoding, so the sweep encodes features the
            same way training did.

    Returns:
        One record per rate with ``rate``, ``tb_auc`` and ``tb_acc``.
    """
    out: list[dict[str, float]] = []
    rng = np.random.RandomState(seed)

    for rate in rates:
        dropped = frame.copy()
        if rate > 0:
            idx = rng.choice(len(dropped), int(len(dropped) * rate), replace=False)
            dropped.loc[dropped.index[idx], "cxr_path"] = ""
            dropped.loc[dropped.index[idx], "has_cxr"] = 0
        loader = _loader(dropped, enc, cxr_dir, ct_dir, batch_size=32, augment=False,
                         genomic_enc=genomic_enc)
        m = evaluate(model, loader, cfg)
        out.append({"rate": rate, "tb_auc": m.tb_auc, "tb_acc": m.tb_acc})
        print(f"    drop {rate:.0%}: auc {m.tb_auc:.4f}  acc {m.tb_acc:.4f}", flush=True)

    return out


def main(argv: list[str] | None = None) -> int:
    """Run the experiment suite.

    Args:
        argv: Argument list; defaults to ``sys.argv[1:]``.

    Returns:
        Exit status.
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=Path("data/processed/manifest_all.csv"))
    ap.add_argument("--cxr-dir", type=Path, default=Path("data/processed/cxr"))
    ap.add_argument("--ct-dir", type=Path, default=Path("data/processed/ct"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--local-epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--min-client", type=int, default=60)
    ap.add_argument("--skip", nargs="*", default=[], choices=["centralised", "modality_aware", "fedavg", "sweep"])
    ap.add_argument("--tb-modalities", nargs="+", default=["cxr", "ct"],
                    help="modalities the TB head may use; add 'clinical' to reproduce the leak ablation")
    ap.add_argument("--seed", type=int, default=42,
                    help="seed for the split and for torch; vary it to measure run-to-run spread")
    ap.add_argument(
        "--within-source",
        action="store_true",
        help="train and test inside one collection, where source cannot predict the label",
    )
    ap.add_argument("--test-source", default="montgomery", help="site held out entirely for testing")
    ap.add_argument("--positive-only-clients", action="store_true",
                    help="leave TB Portals clients with no negatives (the extreme label-skew ablation)")
    a = ap.parse_args(argv)

    torch.manual_seed(42)
    np.random.seed(42)
    a.out.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(a.manifest, low_memory=False)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    if a.within_source:
        splits = build_within_source_splits(manifest, source=a.test_source, seed=a.seed)
    else:
        splits = build_splits(manifest, test_source=a.test_source, seed=a.seed)
    enc = fit_clinical(splits["train"])
    clinical_dim = len(enc.columns)
    save_encoding(enc, a.out / "clinical_encoding.json")

    # Genomic features: strain lineage and a count of non-resistance variants,
    # fitted on training rows only. Everything in GENOMIC_LEAKY is excluded by
    # construction, because those columns are the resistance label restated.
    genomic_enc = fit_genomic(splits["train"])
    genomic_dim = len(genomic_enc.columns)
    save_encoding(genomic_enc, a.out / "genomic_encoding.json")

    print("=" * 70)
    kind = "within-source control" if a.within_source else "held-out test site"
    print(f"SPLITS  ({kind}: {a.test_source})")
    for name, frame in splits.items():
        pos = int(frame.label_tb.sum())
        print(f"  {name:5} {len(frame):5d}  tb={pos:5d}  neg={len(frame) - pos:5d}  "
              f"sources={sorted(set(frame.source.astype(str)))}")

    cfg = TrainConfig(
        epochs=a.epochs, rounds=a.rounds, local_epochs=a.local_epochs,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    weight = class_weights(splits["train"].label_tb.to_numpy(), cfg.device)
    n_gen = int(pd.to_numeric(splits["train"].get("has_genomic", 0), errors="coerce").fillna(0).sum())
    print(f"\nclinical features: {clinical_dim} | genomic features: {genomic_dim} "
          f"({n_gen} sequenced patients in train) | class weights: "
          f"{None if weight is None else weight.cpu().numpy().round(3)} | device: {cfg.device}")

    train_loader = _loader(splits["train"], enc, a.cxr_dir, a.ct_dir, a.batch_size,
                           augment=True, genomic_enc=genomic_enc)
    val_loader = _loader(splits["val"], enc, a.cxr_dir, a.ct_dir, a.batch_size,
                         augment=False, genomic_enc=genomic_enc)
    test_loader = _loader(splits["test"], enc, a.cxr_dir, a.ct_dir, a.batch_size,
                          augment=False, genomic_enc=genomic_enc)

    tb_mods = tuple(a.tb_modalities)
    print(f"TB head modalities: {tb_mods}")

    def make_model() -> MultimodalTBNet:
        return MultimodalTBNet(
            CXREncoder(), CTEncoder(), ClinicalEncoder(clinical_dim),
            GenomicEncoder(genomic_dim),
            tb_modalities=tb_mods,
        )

    # Which modalities the training set actually contained, not just which the
    # architecture has encoders for. A branch that never saw a single example
    # stays at its initialisation, so serving a patient through it is
    # meaningless - the portal reads this to avoid exactly that (see
    # ``app.multimodal_case.pick_model``).
    train_df = splits["train"]
    results: dict[str, object] = {
        "splits": {k: len(v) for k, v in splits.items()},
        "train_modalities": {
            m: int(train_df[f"has_{m}"].sum())
            for m in ("cxr", "ct", "clinical", "genomic")
            if f"has_{m}" in train_df.columns
        },
    }

    if "centralised" not in a.skip:
        print("\n" + "=" * 70 + "\nCENTRALISED BASELINE")
        model = make_model()
        results["centralised"] = run_centralised(
            model, train_loader, val_loader, test_loader, cfg, a.out, weight
        )

    # Skip the whole federated setup when no federated run is wanted. The
    # within-source control draws train and test from one collection, so there
    # is nothing to federate and no pool of public negatives to redistribute -
    # building the clients anyway raises before the centralised result is
    # reported.
    wants_federated = any(m not in a.skip for m in ("modality_aware", "fedavg"))
    clients: dict[str, pd.DataFrame] = {}
    client_mods: dict[str, frozenset[str]] = {}
    client_counts: dict[str, dict[str, int]] = {}
    loaders: dict[str, DataLoader] = {}

    if wants_federated:
        fl_train = splits["train"]
        if not a.positive_only_clients:
            fl_train = distribute_negatives(fl_train)
            print("\nnegatives redistributed across clients (simulation assumption; see docstring)")
        clients = make_clients(fl_train, min_patients=a.min_client)
        print("\n" + "=" * 70 + "\nFEDERATED CLIENTS")
    for name, frame in clients.items():
        mods, counts = _client_modalities(frame)
        client_mods[name] = mods
        client_counts[name] = counts
        loaders[name] = _loader(frame, enc, a.cxr_dir, a.ct_dir, a.batch_size,
                                augment=True, genomic_enc=genomic_enc)
        pos = int(frame.label_tb.sum())
        print(f"  {name:14} n={len(frame):5d}  tb={pos:5d}  neg={len(frame) - pos:5d}  "
              f"modalities={sorted(mods)}")

    for mode in ("modality_aware", "fedavg"):
        if mode in a.skip:
            continue
        print("\n" + "=" * 70 + f"\nFEDERATED — {mode}")
        results[f"federated_{mode}"] = run_federated(
            make_model, loaders, client_mods, val_loader, test_loader, cfg, a.out,
            aggregator=mode, tb_weight=weight, client_counts=client_counts,
        )

    if "sweep" not in a.skip:
        print("\n" + "=" * 70 + "\nMISSING-MODALITY SWEEP (on the held-out test set)")
        model = make_model().to(cfg.device)
        ckpt = a.out / "federated_modality_aware.pt"
        if not ckpt.is_file():
            ckpt = a.out / "centralised.pt"
        if ckpt.is_file():
            model.load_state_dict(torch.load(ckpt, map_location=cfg.device))
            results["missing_modality_sweep"] = missing_modality_sweep(
                model, splits["test"], enc, a.cxr_dir, a.ct_dir, cfg,
                genomic_enc=genomic_enc
            )
        else:
            print("  no checkpoint found; skipping")

    summary = a.out / "summary.json"
    summary.write_text(json.dumps(results, indent=2, default=str))

    print("\n" + "=" * 70 + "\nSUMMARY")
    for key in ("centralised", "federated_modality_aware", "federated_fedavg"):
        r = results.get(key)
        if isinstance(r, dict) and isinstance(r.get("test"), dict):
            t = r["test"]
            print(f"  {key:28} test AUC {t.get('tb_auc', float('nan')):.4f}  "
                  f"acc {t.get('tb_acc', float('nan')):.4f}  "
                  f"sens {t.get('tb_sens', float('nan')):.3f}  spec {t.get('tb_spec', float('nan')):.3f}")
            if t.get("per_client"):
                print(f"  {'':28} per-source: "
                      f"{ {k: round(v, 3) for k, v in t['per_client'].items()} }")
    print(f"\nwritten: {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
