"""Federated aggregation that respects which modalities a client actually has.

Plain FedAvg averages every parameter across every client, weighted by sample
count. That is wrong here. A client in Ukraine holds no CT scans at all, so its
CT encoder never receives a gradient and its weights stay at their initial
value. FedAvg would nonetheless average those untouched weights into the global
CT encoder, dragging it back toward initialisation in proportion to how large
the CT-less clients are. With Ukraine at 6,508 patients and the entire CT
cohort at 1,944, the CT encoder would be dominated by clients that have never
seen a CT scan.

The fix is to average each modality's encoder only across the clients that
hold that modality, while the fusion head and heads - which every client
trains - are averaged across all of them.

This module is deliberately framework-free: it operates on plain
``state_dict`` mappings, so it works under Flower, under a hand-rolled
simulation loop, or in a unit test.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

import torch

__all__ = ["ClientUpdate", "parameter_group", "fedavg", "modality_aware_average"]

#: Maps a parameter-name prefix to the modality that owns it. Anything not
#: matching one of these is shared and averaged across every client.
_MODALITY_PREFIXES: tuple[tuple[str, str], ...] = (
    ("encoders.cxr.", "cxr"),
    ("encoders.ct.", "ct"),
    ("encoders.clinical.", "clinical"),
    ("encoders.genomic.", "genomic"),
)


@dataclass
class ClientUpdate:
    """One client's contribution to a federated round.

    Attributes:
        name: Client identifier, for logging and per-client reporting.
        state: The client's ``state_dict`` after local training.
        n_samples: Number of patients trained on, used as the averaging weight.
        modalities: Which modalities this client actually holds. A client
            contributes to a modality's encoder only if that modality appears
            here.
        n_by_modality: Optional per-modality sample counts. When a client has
            6,000 patients but only 40 with CT, weighting its CT encoder by
            6,000 would swamp a smaller CT-rich client. Falls back to
            ``n_samples``.
    """

    name: str
    state: Mapping[str, torch.Tensor]
    n_samples: int
    modalities: frozenset[str]
    n_by_modality: Mapping[str, int] = field(default_factory=dict)

    def weight_for(self, modality: str | None) -> float:
        """Averaging weight for a given parameter group.

        Args:
            modality: Modality owning the parameter, or ``None`` for shared
                parameters.

        Returns:
            The sample count to weight by; ``0.0`` when this client holds
            nothing for that modality.
        """
        if modality is None:
            return float(self.n_samples)
        if modality not in self.modalities:
            return 0.0
        return float(self.n_by_modality.get(modality, self.n_samples))


def parameter_group(name: str) -> str | None:
    """Identify which modality a parameter belongs to.

    Args:
        name: Parameter name from a ``state_dict``.

    Returns:
        The modality name, or ``None`` when the parameter is shared across all
        clients (fusion gate, heads, and anything else).
    """
    for prefix, modality in _MODALITY_PREFIXES:
        if name.startswith(prefix):
            return modality
    return None


def _weighted_mean(
    tensors: Sequence[torch.Tensor], weights: Sequence[float]
) -> torch.Tensor:
    """Average tensors by weight, preserving integer buffers exactly.

    Integer state - ``num_batches_tracked`` and similar - cannot be averaged
    meaningfully; the first contributor's value is kept instead of silently
    truncating a fractional mean to zero.

    Args:
        tensors: Tensors to combine; all the same shape.
        weights: Non-negative weights, same length as ``tensors``.

    Returns:
        The weighted mean, or the first tensor when all weights are zero.

    Raises:
        ValueError: If the sequences differ in length or are empty.
    """
    if not tensors:
        raise ValueError("no tensors to average")
    if len(tensors) != len(weights):
        raise ValueError(f"{len(tensors)} tensors but {len(weights)} weights")

    total = float(sum(weights))
    if total <= 0:
        return tensors[0].clone()

    if not tensors[0].is_floating_point():
        # Keep the value from the highest-weighted contributor.
        return tensors[max(range(len(weights)), key=weights.__getitem__)].clone()

    out = torch.zeros_like(tensors[0], dtype=torch.float32)
    for t, w in zip(tensors, weights):
        if w > 0:
            out += t.to(torch.float32) * (w / total)
    return out.to(tensors[0].dtype)


def fedavg(updates: Sequence[ClientUpdate]) -> dict[str, torch.Tensor]:
    """Plain FedAvg: average every parameter across every client.

    Provided as the baseline the modality-aware method is compared against.
    It is expected to underperform here; that gap is the experimental result.

    Args:
        updates: Client updates for this round.

    Returns:
        The aggregated ``state_dict``.

    Raises:
        ValueError: If ``updates`` is empty.
    """
    if not updates:
        raise ValueError("no client updates to aggregate")

    keys = list(updates[0].state.keys())
    weights = [float(u.n_samples) for u in updates]
    return {
        k: _weighted_mean([u.state[k] for u in updates if k in u.state], weights)
        for k in keys
    }


def modality_aware_average(
    updates: Sequence[ClientUpdate],
    global_state: Mapping[str, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """Average each modality encoder only over clients holding that modality.

    Shared parameters - the gating network, both heads, and the learned
    missing-modality tokens - are averaged across every client, since every
    client trains them.

    When no client in a round holds a given modality, that encoder is left
    exactly as it was rather than being replaced by an average of stale
    copies. This is why ``global_state`` is worth passing: without it the
    function falls back to the first client's weights, which is arbitrary.

    Args:
        updates: Client updates for this round.
        global_state: The current global model, used to carry forward any
            modality no client contributed to.

    Returns:
        The aggregated ``state_dict``.

    Raises:
        ValueError: If ``updates`` is empty.
    """
    if not updates:
        raise ValueError("no client updates to aggregate")

    keys: list[str] = []
    for u in updates:
        for k in u.state:
            if k not in keys:
                keys.append(k)

    out: dict[str, torch.Tensor] = {}
    for key in keys:
        modality = parameter_group(key)
        tensors: list[torch.Tensor] = []
        weights: list[float] = []
        for u in updates:
            if key not in u.state:
                continue
            w = u.weight_for(modality)
            if w > 0:
                tensors.append(u.state[key])
                weights.append(w)

        if tensors:
            out[key] = _weighted_mean(tensors, weights)
        elif global_state is not None and key in global_state:
            out[key] = global_state[key].clone()
        else:
            out[key] = next(u.state[key] for u in updates if key in u.state).clone()

    return out


def contribution_report(updates: Iterable[ClientUpdate]) -> dict[str, dict[str, float]]:
    """Summarise who contributed to what, as a share of each modality.

    Useful in the write-up: it shows concretely that the CT encoder is trained
    by the two sites that actually have CT, rather than diluted by the ones
    that do not.

    Args:
        updates: Client updates for this round.

    Returns:
        Nested mapping ``{modality_or_'shared': {client: fraction}}``, each
        inner mapping summing to 1.
    """
    updates = list(updates)
    groups = ["cxr", "ct", "clinical", "genomic", "shared"]
    report: dict[str, dict[str, float]] = {}

    for g in groups:
        modality = None if g == "shared" else g
        raw = {u.name: u.weight_for(modality) for u in updates}
        total = sum(raw.values())
        report[g] = {k: (v / total if total else 0.0) for k, v in raw.items()}

    return report
