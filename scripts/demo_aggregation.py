"""Show, in isolation, why plain FedAvg fails on this data.

The project's core contribution is a modality-aware aggregation rule. On the
real folds its effect is small (+0.014 and +0.030 AUC) because only 2.3 % of
patients have a CT scan, so the mechanism is easier to see in isolation - which
is what this prints.

The situation is taken from the data, not invented. Belarus has 920 CT patients
and trains the CT encoder. Ukraine has 6,508 CXR patients and **two** CT scans,
so its CT encoder never receives a meaningful gradient and sits at its
initialisation. Plain FedAvg averages both, weighted by patient count, and
Ukraine's untrained copy outvotes Belarus's trained one.

Run as::

    python scripts/demo_aggregation.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.fl.aggregation import (  # noqa: E402
    ClientUpdate,
    contribution_report,
    fedavg,
    modality_aware_average,
)

#: The value Belarus's local training reaches on the CT encoder.
TRAINED = 9.0
#: Where Ukraine's CT encoder sits, never having seen a CT scan.
UNTRAINED = 0.0


def _state(ct: float, cxr: float, head: float) -> dict[str, torch.Tensor]:
    """Build a toy state dict with one parameter per group.

    Args:
        ct: Value for the CT encoder parameter.
        cxr: Value for the CXR encoder parameter.
        head: Value for the shared head parameter.

    Returns:
        A state dict keyed the way the real model keys its parameters.
    """
    return {
        "encoders.ct.net.0.weight": torch.tensor([ct]),
        "encoders.cxr.trunk.layer4.0.weight": torch.tensor([cxr]),
        "tb_head.0.weight": torch.tensor([head]),
    }


def main() -> int:
    """Print the comparison.

    Returns:
        0 on success, 1 if the demonstration does not behave as documented.
    """
    ukraine = ClientUpdate(
        name="ukraine",
        state=_state(ct=UNTRAINED, cxr=2.0, head=1.0),
        n_samples=6508,
        modalities=frozenset({"cxr", "clinical"}),      # no CT
    )
    belarus = ClientUpdate(
        name="belarus",
        state=_state(ct=TRAINED, cxr=4.0, head=3.0),
        n_samples=1203,
        modalities=frozenset({"cxr", "ct", "clinical"}),
    )
    updates = [ukraine, belarus]
    global_state = _state(ct=5.0, cxr=1.0, head=1.0)

    plain = fedavg(updates)
    aware = modality_aware_average(updates, global_state)

    key = "encoders.ct.net.0.weight"
    plain_ct = float(plain[key])
    aware_ct = float(aware[key])
    lost = 1.0 - plain_ct / TRAINED

    print("=" * 74)
    print("WHY PLAIN FEDAVG FAILS ON THIS DATA")
    print("=" * 74)
    print(f"  Ukraine: {ukraine.n_samples:,} patients, modalities {sorted(ukraine.modalities)}")
    print(f"           its CT encoder never trained, so it sits at {UNTRAINED}")
    print(f"  Belarus: {belarus.n_samples:,} patients, modalities {sorted(belarus.modalities)}")
    print(f"           its CT encoder trained to {TRAINED}")
    print()
    print("  CT encoder after one round")
    print(f"    plain FedAvg        {plain_ct:.3f}      <- {lost:.0%} of the learned signal destroyed")
    print(f"    modality-aware      {aware_ct:.3f}      <- preserved")
    print()
    print("  Ukraine has 5.4x the patients, so its untrained copy dominates the mean.")
    print("  Modality-aware averaging only lets clients that hold CT vote on the CT encoder.")
    print()

    print("  Parameters both rules agree on (every client holds these)")
    for name in ("encoders.cxr.trunk.layer4.0.weight", "tb_head.0.weight"):
        print(f"    {name:40} fedavg {float(plain[name]):.4f}   aware {float(aware[name]):.4f}")
    print()

    print("  Who is allowed to train what")
    for group, shares in contribution_report(updates).items():
        print(f"    {group:10} " + "  ".join(f"{k} {v:.2f}" for k, v in sorted(shares.items())))
    print()

    # A round in which no sampled client holds CT must carry the encoder
    # forward, not reset it to a stale copy.
    only_ukraine = modality_aware_average([ukraine], global_state)
    carried = float(only_ukraine[key])
    print("  Round where no sampled client holds CT")
    print(f"    global CT encoder was 5.000 -> {carried:.3f} "
          f"({'carried forward' if carried == 5.0 else 'LOST'})")
    print()

    ok = plain_ct < TRAINED and aware_ct == TRAINED and carried == 5.0
    print("=" * 74)
    print("Behaves as documented." if ok else "UNEXPECTED: the demonstration does not match the docs.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
