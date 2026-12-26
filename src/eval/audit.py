"""Bias audit and report figures.

Two questions this answers, both of which a reviewer will ask:

1. **Did the model learn pathology or acquisition?** Mixing sources means a
   network can separate TB from non-TB by recognising which hospital a film
   came from. Three probes: per-source AUC, a source-prediction test, and
   where Grad-CAM attention actually falls.

2. **Does the gated fusion earn its place?** The missing-modality sweep and
   the FedAvg comparison belong here as plots, not just numbers.

The source-prediction probe is the sharpest of these. Train a small classifier
on the *embeddings* to predict which dataset an image came from. If it
succeeds easily, the representation encodes provenance, and any TB performance
built on it is partly provenance detection.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

__all__ = ["source_probe", "attention_in_lungs", "per_source_table", "plot_summary"]


@torch.no_grad()
def _embed(model, loader, device: str, limit: int = 2000) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Collect fused embeddings and their labels.

    Args:
        model: Trained network.
        loader: Data to embed.
        device: Torch device.
        limit: Stop after this many samples.

    Returns:
        Tuple of embeddings ``(n, d)``, TB labels ``(n,)`` and client names.
    """
    model.eval()
    xs, ys, cs = [], [], []
    n = 0
    for batch in loader:
        b = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
        out = model(
            cxr=b.get("cxr"), ct=b.get("ct"), clinical=b.get("clinical"),
            genomic=b.get("genomic"), mask=b["mask"], n=int(b["n"]),
        )
        xs.append(out.fused.float().cpu().numpy())
        ys.append(b["label_tb"].cpu().numpy())
        cs.extend(batch["client"])
        n += int(b["n"])
        if n >= limit:
            break
    return np.concatenate(xs), np.concatenate(ys), cs


def source_probe(model, loader, device: str, limit: int = 2000) -> dict[str, float]:
    """Test whether the learned representation encodes which dataset a case came from.

    Fits a logistic regression on the fused embeddings to predict the source.
    High accuracy means the embedding carries provenance, so a TB classifier
    built on it can exploit that shortcut instead of pathology.

    Interpretation: chance level is 1/n_sources. Accuracy near chance is the
    good outcome. Accuracy near 1.0 means the representation is substantially
    a dataset detector.

    Args:
        model: Trained network.
        loader: Data spanning several sources.
        device: Torch device.
        limit: Maximum samples to use.

    Returns:
        Dict with ``accuracy``, ``chance``, ``n_sources``, ``n`` and
        ``verdict``.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score

    x, _, clients = _embed(model, loader, device, limit)
    y = np.asarray(clients)
    uniq = np.unique(y)
    if len(uniq) < 2:
        return {"accuracy": float("nan"), "chance": float("nan"), "n_sources": len(uniq), "n": len(y), "verdict": "single source"}

    counts = pd.Series(y).value_counts()
    chance = float(counts.max() / counts.sum())
    clf = LogisticRegression(max_iter=1000)
    scores = cross_val_score(clf, x, y, cv=min(5, int(counts.min())) if counts.min() >= 2 else 2)
    acc = float(scores.mean())

    if acc < chance + 0.10:
        verdict = "representation does not strongly encode source"
    elif acc < chance + 0.30:
        verdict = "some source information present; interpret per-source metrics carefully"
    else:
        verdict = "representation substantially encodes source — results may reflect dataset discrimination"

    return {"accuracy": acc, "chance": chance, "n_sources": int(len(uniq)), "n": int(len(y)), "verdict": verdict}


def attention_in_lungs(cam: np.ndarray, border_fraction: float = 0.12) -> dict[str, float]:
    """Measure how much Grad-CAM attention falls outside the plausible lung field.

    A crude but effective check. Burned-in annotations, collimation edges and
    scanner artefacts live at the image border; a model keying on those rather
    than on anatomy shows high border mass. This is not lung segmentation, and
    is not meant to be - it is a cheap red flag.

    Args:
        cam: ``(H, W)`` saliency map in [0, 1].
        border_fraction: Width of the border band, as a fraction of each edge.

    Returns:
        Dict with ``border_mass``, ``centre_mass`` and ``ratio``. A ratio above
        roughly 1.0 means attention favours the border over the centre.

    Raises:
        ValueError: If ``cam`` is not 2-D.
    """
    if cam.ndim != 2:
        raise ValueError(f"expected a 2-D map, got {cam.ndim}-D")

    h, w = cam.shape
    bh, bw = max(1, int(h * border_fraction)), max(1, int(w * border_fraction))
    mask = np.zeros_like(cam, dtype=bool)
    mask[:bh, :] = mask[-bh:, :] = True
    mask[:, :bw] = mask[:, -bw:] = True

    total = float(cam.sum()) or 1.0
    border = float(cam[mask].sum()) / total
    centre = float(cam[~mask].sum()) / total
    border_area = mask.mean()

    # Normalise by area so a wide border band is not penalised by its size.
    expected = float(border_area)
    return {
        "border_mass": border,
        "centre_mass": centre,
        "ratio": border / expected if expected else float("nan"),
    }


def per_source_table(results: dict[str, object]) -> pd.DataFrame:
    """Flatten the experiment summary into a per-source comparison table.

    Args:
        results: Parsed ``summary.json``.

    Returns:
        Frame indexed by run with one column per source, plus overall metrics.
    """
    rows: list[dict[str, object]] = []
    for key, value in results.items():
        if not isinstance(value, dict) or not isinstance(value.get("test"), dict):
            continue
        test = value["test"]
        row: dict[str, object] = {
            "run": key,
            "auc": test.get("tb_auc"),
            "acc": test.get("tb_acc"),
            "sens": test.get("tb_sens"),
            "spec": test.get("tb_spec"),
            "res_auc": test.get("res_auc"),
        }
        for source, auc in (test.get("per_client") or {}).items():
            row[f"auc_{source}"] = auc
        rows.append(row)

    return pd.DataFrame(rows).set_index("run") if rows else pd.DataFrame()


def plot_summary(results: dict[str, object], out_dir: Path) -> list[Path]:
    """Write the report figures from a parsed summary.

    Produces: federated convergence per aggregator, centralised vs federated
    per-source bars, and the missing-modality degradation curve.

    Args:
        results: Parsed ``summary.json``.
        out_dir: Destination directory.

    Returns:
        Paths of the figures written.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    # 1. Federated convergence.
    curves = {
        k: v["history"]
        for k, v in results.items()
        if isinstance(v, dict) and k.startswith("federated_") and v.get("history")
    }
    if curves:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for name, hist in curves.items():
            rounds = [h["round"] for h in hist]
            aucs = [h.get("tb_auc", float("nan")) for h in hist]
            ax.plot(rounds, aucs, marker="o", markersize=3, label=name.replace("federated_", ""))
        central = results.get("centralised")
        if isinstance(central, dict) and isinstance(central.get("test"), dict):
            ax.axhline(central["test"].get("tb_auc", float("nan")), ls="--", c="grey",
                       label="centralised (test)")
        ax.set_xlabel("federated round")
        ax.set_ylabel("validation TB AUC")
        ax.set_title("Federated convergence by aggregation method")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        p = out_dir / "fig_convergence.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        written.append(p)

    # 2. Per-source comparison.
    table = per_source_table(results)
    src_cols = [c for c in table.columns if c.startswith("auc_")]
    if not table.empty and src_cols:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        width = 0.8 / max(len(table), 1)
        x = np.arange(len(src_cols))
        for i, (run, row) in enumerate(table.iterrows()):
            ax.bar(x + i * width, [row.get(c, np.nan) for c in src_cols], width, label=str(run))
        ax.set_xticks(x + width * (len(table) - 1) / 2)
        ax.set_xticklabels([c.replace("auc_", "") for c in src_cols])
        ax.axhline(0.5, ls=":", c="red", lw=1, label="chance")
        ax.set_ylabel("TB AUC")
        ax.set_title("Per-source performance (held-out sites)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3, axis="y")
        fig.tight_layout()
        p = out_dir / "fig_per_source.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        written.append(p)

    # 3. Missing-modality degradation.
    sweep = results.get("missing_modality_sweep")
    if isinstance(sweep, list) and sweep:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot([s["rate"] for s in sweep], [s["tb_auc"] for s in sweep], marker="o")
        ax.set_xlabel("fraction of patients with the X-ray withheld")
        ax.set_ylabel("TB AUC")
        ax.set_title("Graceful degradation under missing modalities")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        p = out_dir / "fig_missing_modality.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        written.append(p)

    return written
