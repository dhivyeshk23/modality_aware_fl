"""Score the demo images and check each against its true label.

Every image in ``demo_images/`` comes from the held-out test split of the
within-source Shenzhen run, so the model was never trained on any of them. Run
this before a demonstration: it confirms the whole chain - DICOM/PNG loading,
quality gate, prediction, uncertainty, modality gating - and tells you what the
portal will show.

Run as::

    python scripts/demo_predict.py
    python scripts/demo_predict.py --checkpoint results/aug2_shenzhen/federated_modality_aware.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.iqa import assess  # noqa: E402
from src.data.manifest import encode_clinical, load_encoding  # noqa: E402
from src.data.preprocess_cxr import load_cxr, preprocess  # noqa: E402
from src.models.encoders import CTEncoder, CXREncoder, ClinicalEncoder, GenomicEncoder  # noqa: E402
from src.models.fusion import MultimodalTBNet  # noqa: E402
from src.xai.explain import collect_evidence  # noqa: E402

#: Threshold chosen on the within-source validation split for 90% sensitivity.
SCREENING_THRESHOLD = 0.039


def main(argv: list[str] | None = None) -> int:
    """Score every demo image and compare with its filename label.

    Args:
        argv: Argument list; defaults to ``sys.argv[1:]``.

    Returns:
        0 if the images were scored, 1 if none were found.
    """
    ap = argparse.ArgumentParser(description="Score the demo images against their true labels")
    ap.add_argument("--images", type=Path, default=Path("demo_images"))
    ap.add_argument("--checkpoint", type=Path,
                    default=Path("results/within_shenzhen/centralised.pt"))
    ap.add_argument("--threshold", type=float, default=0.50,
                    help="decision threshold; 0.039 is the 90%%-sensitivity screening point")
    a = ap.parse_args(argv)

    files = sorted(p for p in a.images.glob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".dcm"})
    if not files:
        print(f"no images under {a.images}")
        return 1

    device = "cuda" if torch.cuda.is_available() else "cpu"
    state = torch.load(a.checkpoint, map_location=device)
    model = MultimodalTBNet(
        CXREncoder(pretrained=False), CTEncoder(),
        ClinicalEncoder(int(state["encoders.clinical.net.0.weight"].shape[1])),
        GenomicEncoder(int(state["encoders.genomic.net.0.weight"].shape[1])),
    )
    model.load_state_dict(state)
    model.to(device).eval()

    enc_path = a.checkpoint.parent / "clinical_encoding.json"
    encoding = load_encoding(enc_path) if enc_path.is_file() else None
    if encoding is None:
        print(f"warning: no clinical schema beside {a.checkpoint.name}; clinical inputs are zeroed")
        clinical = np.zeros(36, dtype=np.float32)
        names = [f"clinical_{i}" for i in range(36)]
    else:
        import pandas as pd

        row = pd.DataFrame([{
            "age_of_onset": 42.0, "bmi": 21.5, "number_of_children": 1.0,
            "number_of_daily_contacts": 5.0, "sex": "Male",
            "case_definition": "New", "education": "Not Reported",
            "employment": "Not Reported",
        }])
        vec, _ = encode_clinical(row, encoding)
        clinical = np.asarray(vec, dtype=np.float32)[0]
        names = list(encoding.columns)

    print(f"\nmodel: {a.checkpoint.parent.name}/{a.checkpoint.stem}  ·  device {device}")
    print(f"threshold: {a.threshold:.3f}"
          f"{'  (90%-sensitivity screening point)' if abs(a.threshold - SCREENING_THRESHOLD) < 1e-9 else ''}\n")

    correct = scored = 0
    for path in files:
        truth = path.name.split("_", 1)[0].upper()
        pixels = load_cxr(path).pixels
        report = assess(pixels)
        if not report.usable:
            print(f"  {path.name:26} gate=REJECT — prediction withheld "
                  f"({'; '.join(report.reasons)})")
            continue

        image = preprocess(pixels)
        evidence = collect_evidence(
            model,
            cxr=torch.from_numpy(image).unsqueeze(0).unsqueeze(0).to(device),
            clinical=torch.from_numpy(clinical).unsqueeze(0).to(device),
            feature_names=names,
            background=torch.zeros(16, clinical.shape[0], device=device),
            quality=report.verdict.value,
            quality_reasons=report.reasons,
        )
        call = "TB" if evidence.tb_prob >= a.threshold else "NORMAL"
        known = truth in {"TB", "NORMAL"}
        if known:
            scored += 1
            correct += call == truth
        verdict = ("OK" if call == truth else "MISS") if known else "—"
        print(f"  {path.name:26} truth={truth:6} p(TB)={evidence.tb_prob:.3f} "
              f"±{evidence.tb_uncertainty:.3f}  call={call:6} {verdict:4} gate={report.verdict.value}")

    if scored:
        print(f"\n{correct}/{scored} correct at threshold {a.threshold:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
