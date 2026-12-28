"""Show exactly which parameters the two aggregation rules can disagree on.

`demo_aggregation.py` shows *that* plain FedAvg destroys a sparse modality's
encoder. This shows the complementary fact, which is what bounds the rule's
reachable effect on any held-out score: given one round of identical client
updates, the two rules produce **bit-identical** weights everywhere except the
encoders of modalities that not every client holds.

Run against the real fold-B client composition::

    python scripts/aggregation_scope.py

Why it matters. On this corpus every client holds CXR and clinical data, so
those encoders - and every shared parameter: the gates, both heads, the learned
missing-modality tokens - are averaged over the same clients with the same
weights under both rules. Only the CT and genomic encoders differ. The TB head
reads CXR and CT, and the held-out collections contain **no CT at all**, so a
held-out TB prediction never touches a parameter the two rules aggregate
differently. Whatever difference appears in held-out TB AUC is therefore a
second-order training-dynamics effect, not the rule acting on the prediction
path - which is why that difference sits inside run-to-run noise (docs/03 3.3).
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.fl.aggregation import (  # noqa: E402
    ClientUpdate,
    fedavg,
    modality_aware_average,
    parameter_group,
)
from src.models.encoders import (  # noqa: E402
    CTEncoder,
    CXREncoder,
    ClinicalEncoder,
    GenomicEncoder,
)
from src.models.fusion import MultimodalTBNet  # noqa: E402

#: Real client composition of the cross-site fold whose test site is Shenzhen,
#: read off the manifest. Only the five largest are needed to make the point.
COMPOSITION: tuple[tuple[str, int, dict[str, int]], ...] = (
    ("tbdb", 3695, {"cxr": 3695, "clinical": 3695}),
    ("Ukraine", 1772, {"cxr": 1772, "clinical": 1772, "genomic": 559}),
    ("Georgia", 1069, {"cxr": 1069, "clinical": 1069, "genomic": 724}),
    ("Belarus", 274, {"cxr": 274, "ct": 133, "clinical": 274, "genomic": 179}),
    ("Romania", 125, {"cxr": 125, "ct": 56, "clinical": 125, "genomic": 74}),
)

TOLERANCE = 1e-6


def _model() -> MultimodalTBNet:
    """Build the network at the real feature widths."""
    return MultimodalTBNet(CXREncoder(), CTEncoder(), ClinicalEncoder(36), GenomicEncoder(24))


def main() -> int:
    """Compare the two rules parameter group by parameter group."""
    torch.manual_seed(0)

    updates: list[ClientUpdate] = []
    for name, n, counts in COMPOSITION:
        model = _model()
        with torch.no_grad():
            for param in model.parameters():
                param.add_(torch.randn_like(param) * 0.1)  # a distinct local update
        updates.append(
            ClientUpdate(
                name=name,
                state={k: v.detach().clone() for k, v in model.state_dict().items()},
                n_samples=n,
                modalities=frozenset(counts),
                n_by_modality=counts,
            )
        )

    global_state = {k: v.detach().clone() for k, v in _model().state_dict().items()}
    plain = fedavg(updates)
    aware = modality_aware_average(updates, global_state)

    worst: dict[str, float] = {}
    counts: dict[str, int] = {}
    for key in plain:
        group = parameter_group(key) or "shared"
        delta = (plain[key].float() - aware[key].float()).abs().max().item()
        worst[group] = max(worst.get(group, 0.0), delta)
        counts[group] = counts.get(group, 0) + 1

    print("=" * 74)
    print("WHAT THE TWO AGGREGATION RULES CAN AND CANNOT CHANGE")
    print("=" * 74)
    print("One round, identical client updates, real fold-B client composition.\n")
    print(f"  {'group':<10}{'tensors':>9}{'max |fedavg - modality_aware|':>32}   verdict")
    for group in sorted(worst):
        verdict = "IDENTICAL" if worst[group] < TOLERANCE else "differs"
        print(f"  {group:<10}{counts[group]:>9}{worst[group]:>32.3e}   {verdict}")

    holders = {
        modality: [n for n, _, c in COMPOSITION if modality in c]
        for modality in ("cxr", "ct", "clinical", "genomic")
    }
    print("\n  Who holds what")
    for modality, names in holders.items():
        print(f"    {modality:<9} {len(names)}/{len(COMPOSITION)} clients: {', '.join(names)}")

    print("\n  Reading: the rules can only diverge on an encoder that some client")
    print("  lacks. Every client here holds CXR and clinical data, so those")
    print("  encoders and all shared parameters are bit-identical under both.")
    print("  The held-out collections have no CT, and the TB head reads CXR+CT,")
    print("  so a held-out TB prediction never reads a parameter the two rules")
    print("  aggregate differently. See docs/03 section 3.3.")

    differing = [g for g in worst if worst[g] >= TOLERANCE]
    expected = {"ct", "genomic"}
    if set(differing) != expected:
        print(f"\n  UNEXPECTED: rules differ on {sorted(differing)}, expected {sorted(expected)}")
        return 1
    print("\n  As expected: they differ on the CT and genomic encoders only.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
