"""Check the two structural guarantees that must never drift.

Run after any change to ``src/models/fusion.py``. Both claims are structural
rather than learned, so the expected values are exact, not approximate:

1. Genomic and clinical features cannot influence the TB head. TB Portals'
   genomic data is *M. tuberculosis* isolate sequencing, which exists only for
   TB-positive patients, so letting it reach the TB head leaks the label
   perfectly. The clinical features leak too, through their missingness
   pattern. Both must move the TB logits by exactly 0.0.
2. Absent modalities receive exactly zero gate weight, the remainder
   renormalise, and a row with no modality at all returns zeros rather than
   NaN - a case that does occur in a real batch.

Run as::

    python scripts/verify_guarantees.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.encoders import CTEncoder, CXREncoder, ClinicalEncoder, GenomicEncoder  # noqa: E402
from src.models.fusion import MODALITIES, MultimodalTBNet  # noqa: E402


def main() -> int:
    """Run the checks and report pass or fail.

    Returns:
        0 if every guarantee holds, 1 otherwise.
    """
    torch.manual_seed(0)
    model = MultimodalTBNet(
        CXREncoder(pretrained=False), CTEncoder(), ClinicalEncoder(36), GenomicEncoder(1)
    ).eval()

    cxr = torch.randn(1, 1, 224, 224)
    ct = torch.randn(1, 1, 64, 64, 64)
    clinical = torch.randn(1, 36)
    genomic = torch.randn(1, 1)
    full = torch.ones(1, 4)

    failures: list[str] = []

    print("=" * 72)
    print("STRUCTURAL GUARANTEE 1 — the TB head cannot see genomics or clinical data")
    print(f"  TB head reads: {model.tb_modalities}")
    with torch.no_grad():
        base = model(cxr=cxr, ct=ct, clinical=clinical, genomic=genomic, mask=full).tb_logits

        worst = {"genomic": 0.0, "clinical": 0.0}
        for _ in range(100):
            out_g = model(cxr=cxr, ct=ct, clinical=clinical, genomic=torch.randn(1, 1), mask=full)
            out_c = model(cxr=cxr, ct=ct, clinical=torch.randn(1, 36), genomic=genomic, mask=full)
            worst["genomic"] = max(worst["genomic"], float((out_g.tb_logits - base).abs().max()))
            worst["clinical"] = max(worst["clinical"], float((out_c.tb_logits - base).abs().max()))

        for name, delta in worst.items():
            verdict = "PASS" if delta == 0.0 else "FAIL"
            if delta != 0.0:
                failures.append(f"{name} moved the TB logits by {delta}")
            print(f"  {name:9} scrambled x100 -> max TB logit change {delta}   [{verdict}]")

        # The sanity half: they must still reach the head they belong to.
        r0 = model(cxr=cxr, ct=ct, clinical=clinical, genomic=genomic, mask=full).resistance_logits
        r1 = model(cxr=cxr, ct=ct, clinical=clinical, genomic=torch.randn(1, 1), mask=full).resistance_logits
        reach = float((r1 - r0).abs().max())
        verdict = "PASS" if reach > 0.0 else "FAIL"
        if reach == 0.0:
            failures.append("genomics does not reach the resistance head either - it is simply unused")
        print(f"  genomic -> resistance head change {reach:.6f} (must be > 0)   [{verdict}]")

    print()
    print("=" * 72)
    print("STRUCTURAL GUARANTEE 2 — absent modalities get exactly zero gate weight")
    print(f"  modality order: {MODALITIES}")
    with torch.no_grad():
        for pattern in ([1, 1, 1, 1], [1, 0, 1, 1], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0]):
            mask = torch.tensor([pattern], dtype=torch.float32)
            out = model(cxr=cxr, ct=ct, clinical=clinical, genomic=genomic, mask=mask)
            gate = out.gate_weights[0]
            absent = [i for i, bit in enumerate(pattern) if bit == 0]
            leaked = max((float(gate[i].abs()) for i in absent), default=0.0)
            finite = bool(torch.isfinite(out.tb_logits).all() and torch.isfinite(gate).all())
            ok = leaked == 0.0 and finite
            if not ok:
                failures.append(f"mask {pattern}: leaked {leaked}, finite={finite}")
            print(f"  mask {pattern} -> weight on absent modalities {leaked}  "
                  f"finite {finite}   [{'PASS' if ok else 'FAIL'}]")

    print()
    print("=" * 72)
    if failures:
        print(f"{len(failures)} GUARANTEE(S) BROKEN:")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("All structural guarantees hold.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
