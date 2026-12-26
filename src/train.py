"""Training: a centralised baseline and a federated simulation.

The centralised run pools every client's data and is the upper bound the
federated result is measured against. A federated number alone says nothing -
"0.89 AUC" is good or bad only relative to what pooling the same data
achieves.

Both heads train together::

    L = L_tb  +  lambda * L_resistance

with the resistance term masked per sample, so patients without a resistance
label contribute nothing to it. Class imbalance is handled with weighted
cross-entropy rather than resampling, which would change the per-client
sample counts that federated averaging depends on.

Federated rounds run clients sequentially rather than in parallel: on a 6 GB
laptop GPU, holding several client models at once is the first thing to break.
"""

from __future__ import annotations

import copy
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .fl.aggregation import ClientUpdate, fedavg, modality_aware_average
from .models.fusion import MultimodalTBNet

__all__ = ["TrainConfig", "EpochMetrics", "evaluate", "train_local", "run_centralised", "run_federated"]


@dataclass
class TrainConfig:
    """Hyper-parameters shared by both training modes.

    Attributes:
        lr: Adam learning rate.
        weight_decay: Adam weight decay.
        lambda_resistance: Weight on Head B's loss.
        local_epochs: Epochs each client trains per federated round.
        rounds: Number of federated rounds.
        epochs: Epochs for the centralised baseline.
        amp: Use mixed precision.
        grad_clip: Max gradient norm; 0 disables clipping.
        device: Torch device string.
        seed: Random seed.
    """

    lr: float = 1e-4
    weight_decay: float = 1e-5
    lambda_resistance: float = 0.3
    local_epochs: int = 2
    rounds: int = 30
    epochs: int = 15
    amp: bool = True
    grad_clip: float = 5.0
    device: str = "cuda"
    seed: int = 42


@dataclass
class EpochMetrics:
    """Metrics from one evaluation pass.

    Attributes:
        loss: Mean total loss.
        tb_auc: ROC AUC for the TB head; ``nan`` if only one class present.
        tb_acc: Accuracy for the TB head.
        tb_sens: Sensitivity (recall on TB-positive).
        tb_spec: Specificity (recall on TB-negative).
        res_auc: ROC AUC for the resistance head over labelled samples.
        n: Number of samples evaluated.
        n_resistance: Number with a resistance label.
        per_client: Optional per-client AUC, for the bias audit.
    """

    loss: float = float("nan")
    tb_auc: float = float("nan")
    tb_acc: float = float("nan")
    tb_sens: float = float("nan")
    tb_spec: float = float("nan")
    res_auc: float = float("nan")
    n: int = 0
    n_resistance: int = 0
    per_client: dict[str, float] = field(default_factory=dict)


def _move(batch: dict[str, object], device: str) -> dict[str, object]:
    """Move a collated batch's tensors to a device, leaving metadata alone.

    Args:
        batch: Output of ``src.data.dataset.collate``.
        device: Target device.

    Returns:
        The same mapping with tensors relocated.
    """
    out = dict(batch)
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device, non_blocking=True)
    return out


def _losses(
    out, batch: dict[str, object], cfg: TrainConfig, tb_weight: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute the combined loss and its two components.

    The resistance term is masked to samples that actually carry a label;
    when a batch has none, it contributes exactly zero rather than ``nan``.

    Args:
        out: A ``FusionOutput``.
        batch: The collated batch, on-device.
        cfg: Training configuration.
        tb_weight: Optional class weights for the TB head.

    Returns:
        Tuple of ``(total, tb_loss, resistance_loss)``.
    """
    y_tb = batch["label_tb"]
    tb_loss = F.cross_entropy(out.tb_logits, y_tb, weight=tb_weight)

    y_res = batch["label_resistance"]
    labelled = y_res >= 0
    if bool(labelled.any()):
        res_loss = F.cross_entropy(out.resistance_logits[labelled], y_res[labelled])
    else:
        res_loss = out.resistance_logits.sum() * 0.0

    return tb_loss + cfg.lambda_resistance * res_loss, tb_loss, res_loss


@torch.no_grad()
def evaluate(
    model: MultimodalTBNet,
    loader: DataLoader,
    cfg: TrainConfig,
    tb_weight: torch.Tensor | None = None,
    by_client: bool = False,
) -> EpochMetrics:
    """Evaluate a model over a loader.

    Args:
        model: The network.
        loader: Evaluation data.
        cfg: Training configuration.
        tb_weight: Class weights used for the reported loss.
        by_client: Also compute per-client TB AUC, which is how site bias
            shows itself - a model that learned acquisition rather than
            pathology scores very unevenly across sites.

    Returns:
        Populated metrics. AUCs are ``nan`` where a split holds a single class,
        which is normal for TB Portals-only clients.
    """
    from sklearn.metrics import roc_auc_score

    model.eval()
    probs_tb: list[np.ndarray] = []
    true_tb: list[np.ndarray] = []
    probs_res: list[np.ndarray] = []
    true_res: list[np.ndarray] = []
    clients: list[str] = []
    total_loss, n = 0.0, 0

    for batch in loader:
        b = _move(batch, cfg.device)
        out = model(
            cxr=b.get("cxr"), ct=b.get("ct"), clinical=b.get("clinical"),
            genomic=b.get("genomic"), mask=b["mask"], n=int(b["n"]),
        )
        loss, _, _ = _losses(out, b, cfg, tb_weight)
        bs = int(b["n"])
        total_loss += float(loss) * bs
        n += bs

        probs_tb.append(F.softmax(out.tb_logits, 1)[:, 1].float().cpu().numpy())
        true_tb.append(b["label_tb"].cpu().numpy())
        mask = (b["label_resistance"] >= 0).cpu().numpy()
        if mask.any():
            probs_res.append(F.softmax(out.resistance_logits, 1)[:, 1].float().cpu().numpy()[mask])
            true_res.append(b["label_resistance"].cpu().numpy()[mask])
        clients.extend(batch["client"])

    if n == 0:
        return EpochMetrics()

    p = np.concatenate(probs_tb)
    y = np.concatenate(true_tb)
    m = EpochMetrics(loss=total_loss / n, n=n)

    pred = (p >= 0.5).astype(int)
    m.tb_acc = float((pred == y).mean())
    if len(np.unique(y)) > 1:
        m.tb_auc = float(roc_auc_score(y, p))
        m.tb_sens = float(pred[y == 1].mean()) if (y == 1).any() else float("nan")
        m.tb_spec = float((1 - pred[y == 0]).mean()) if (y == 0).any() else float("nan")

    if probs_res:
        pr, yr = np.concatenate(probs_res), np.concatenate(true_res)
        m.n_resistance = len(yr)
        if len(np.unique(yr)) > 1:
            m.res_auc = float(roc_auc_score(yr, pr))

    if by_client and clients:
        arr = np.asarray(clients)
        for c in np.unique(arr):
            sel = arr == c
            if sel.sum() >= 10 and len(np.unique(y[sel])) > 1:
                m.per_client[str(c)] = float(roc_auc_score(y[sel], p[sel]))

    return m


def train_local(
    model: MultimodalTBNet,
    loader: DataLoader,
    cfg: TrainConfig,
    epochs: int,
    tb_weight: torch.Tensor | None = None,
    optimiser: torch.optim.Optimizer | None = None,
) -> float:
    """Train a model in place for a number of epochs.

    Args:
        model: The network, modified in place.
        loader: Training data.
        cfg: Training configuration.
        epochs: Epochs to run.
        tb_weight: Class weights for the TB head.
        optimiser: Reuse an existing optimiser; one is created if ``None``.
            Federated clients create a fresh optimiser each round, since Adam
            moments from a previous round refer to different global weights.

    Returns:
        Mean training loss over the final epoch.
    """
    model.train()
    opt = optimiser or torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    use_amp = cfg.amp and cfg.device.startswith("cuda")
    scaler = torch.amp.GradScaler(cfg.device, enabled=use_amp)

    last = float("nan")
    for _ in range(epochs):
        total, n = 0.0, 0
        for batch in loader:
            b = _move(batch, cfg.device)
            with torch.autocast(cfg.device, dtype=torch.float16, enabled=use_amp):
                out = model(
                    cxr=b.get("cxr"), ct=b.get("ct"), clinical=b.get("clinical"),
                    genomic=b.get("genomic"), mask=b["mask"], n=int(b["n"]),
                )
                loss, _, _ = _losses(out, b, cfg, tb_weight)

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if cfg.grad_clip > 0:
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(opt)
            scaler.update()

            bs = int(b["n"])
            total += float(loss) * bs
            n += bs
        last = total / max(n, 1)

    return last


def class_weights(labels: np.ndarray, device: str) -> torch.Tensor | None:
    """Inverse-frequency class weights for cross-entropy.

    Args:
        labels: Integer labels.
        device: Target device.

    Returns:
        A 2-element weight tensor, or ``None`` when a class is absent.
    """
    counts = np.bincount(labels.astype(int), minlength=2).astype(np.float64)
    if (counts == 0).any():
        return None
    w = counts.sum() / (2.0 * counts)
    return torch.tensor(w, dtype=torch.float32, device=device)


def run_centralised(
    model: MultimodalTBNet,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    cfg: TrainConfig,
    out_dir: Path,
    tb_weight: torch.Tensor | None = None,
) -> dict[str, object]:
    """Train on pooled data: the upper bound for the federated comparison.

    Keeps the checkpoint with the best validation TB AUC rather than the last,
    since the small per-site validation sets here make late epochs noisy.

    Args:
        model: The network.
        train_loader: Pooled training data.
        val_loader: Validation data.
        test_loader: Held-out test data.
        cfg: Training configuration.
        out_dir: Where to write the checkpoint and history.
        tb_weight: Class weights for the TB head.

    Returns:
        Dict with ``history``, ``best_val``, ``test`` metrics and timing.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.to(cfg.device)

    opt = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    history: list[dict[str, object]] = []
    best_auc, best_state = -1.0, None
    started = time.time()

    for epoch in range(1, cfg.epochs + 1):
        loss = train_local(model, train_loader, cfg, epochs=1, tb_weight=tb_weight, optimiser=opt)
        val = evaluate(model, val_loader, cfg, tb_weight)
        history.append({"epoch": epoch, "train_loss": loss, **asdict(val)})
        print(f"  epoch {epoch:2d}  loss {loss:.4f}  val_auc {val.tb_auc:.4f}  val_acc {val.tb_acc:.4f}", flush=True)

        if np.isfinite(val.tb_auc) and val.tb_auc > best_auc:
            best_auc = val.tb_auc
            best_state = copy.deepcopy(model.state_dict())

    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save(model.state_dict(), out_dir / "centralised.pt")

    test = evaluate(model, test_loader, cfg, tb_weight, by_client=True)
    result = {
        "mode": "centralised",
        "history": history,
        "best_val_auc": best_auc,
        "test": asdict(test),
        "seconds": time.time() - started,
    }
    (out_dir / "centralised.json").write_text(json.dumps(result, indent=2))
    return result


def run_federated(
    make_model: Callable[[], MultimodalTBNet],
    client_loaders: dict[str, DataLoader],
    client_modalities: dict[str, frozenset[str]],
    val_loader: DataLoader,
    test_loader: DataLoader,
    cfg: TrainConfig,
    out_dir: Path,
    aggregator: str = "modality_aware",
    tb_weight: torch.Tensor | None = None,
    client_counts: dict[str, dict[str, int]] | None = None,
) -> dict[str, object]:
    """Run a federated simulation.

    Each round every client starts from the current global weights, trains
    locally, and returns its full ``state_dict``; the server aggregates and
    broadcasts. Clients run sequentially so only one model occupies the GPU at
    a time.

    Args:
        make_model: Factory producing a fresh network, used for the global
            model and for each client's local copy.
        client_loaders: Training loader per client.
        client_modalities: Which modalities each client holds, which is what
            the modality-aware aggregator keys on.
        val_loader: Validation data, evaluated each round.
        test_loader: Held-out test data, evaluated once at the end.
        cfg: Training configuration.
        out_dir: Where to write the checkpoint and history.
        aggregator: ``modality_aware`` or ``fedavg``.
        tb_weight: Class weights for the TB head.
        client_counts: Optional per-client, per-modality sample counts, so a
            client with 6,000 patients but 40 CTs does not dominate the CT
            encoder.

    Returns:
        Dict with ``history``, ``test`` metrics, communication cost and timing.

    Raises:
        ValueError: If ``aggregator`` is unknown or there are no clients.
    """
    if aggregator not in {"modality_aware", "fedavg"}:
        raise ValueError(f"unknown aggregator: {aggregator!r}")
    if not client_loaders:
        raise ValueError("no clients")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    global_model = make_model().to(cfg.device)
    global_state = copy.deepcopy(global_model.state_dict())

    trainable_bytes = 4 * sum(p.numel() for p in global_model.parameters() if p.requires_grad)
    history: list[dict[str, object]] = []
    best_auc, best_state = -1.0, None
    started = time.time()

    local = make_model().to(cfg.device)

    for rnd in range(1, cfg.rounds + 1):
        updates: list[ClientUpdate] = []
        for name, loader in client_loaders.items():
            local.load_state_dict(global_state)
            train_local(local, loader, cfg, epochs=cfg.local_epochs, tb_weight=tb_weight)
            updates.append(
                ClientUpdate(
                    name=name,
                    state={k: v.detach().cpu().clone() for k, v in local.state_dict().items()},
                    n_samples=len(loader.dataset),  # type: ignore[arg-type]
                    modalities=client_modalities.get(name, frozenset()),
                    n_by_modality=(client_counts or {}).get(name, {}),
                )
            )

        if aggregator == "fedavg":
            global_state = fedavg(updates)
        else:
            global_state = modality_aware_average(updates, global_state)

        global_model.load_state_dict(global_state)
        val = evaluate(global_model, val_loader, cfg, tb_weight)
        history.append({"round": rnd, **asdict(val)})
        print(f"  round {rnd:2d}  val_auc {val.tb_auc:.4f}  val_acc {val.tb_acc:.4f}  loss {val.loss:.4f}", flush=True)

        if np.isfinite(val.tb_auc) and val.tb_auc > best_auc:
            best_auc = val.tb_auc
            best_state = copy.deepcopy(global_state)

    if best_state is not None:
        global_model.load_state_dict(best_state)
    torch.save(global_model.state_dict(), out_dir / f"federated_{aggregator}.pt")

    test = evaluate(global_model, test_loader, cfg, tb_weight, by_client=True)
    result = {
        "mode": f"federated_{aggregator}",
        "clients": {k: len(v.dataset) for k, v in client_loaders.items()},  # type: ignore[arg-type]
        "history": history,
        "best_val_auc": best_auc,
        "test": asdict(test),
        "bytes_per_client_per_round": trainable_bytes,
        "total_upload_bytes": trainable_bytes * len(client_loaders) * cfg.rounds,
        "seconds": time.time() - started,
    }
    (out_dir / f"federated_{aggregator}.json").write_text(json.dumps(result, indent=2))
    return result
