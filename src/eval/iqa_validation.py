"""Validate the image-quality gate by injecting known degradations.

The TB Portals metadata carries a ``normal`` / ``outlier`` column that looked
at first like free ground truth for image quality. It is not: measured over
1,866 real images, every gate metric predicts it at chance (brightness AUC
0.504, contrast 0.395, sharpness 0.562, noise 0.433). It appears to mark
radiologically atypical cases, not badly acquired ones, so it cannot validate
this gate.

What can is a controlled injection study. Take real images the gate currently
accepts, apply one degradation at a known severity, and measure how often the
gate catches it. The false-positive rate on untouched copies of the same
images gives the other half of the picture: a gate that rejects everything
would otherwise score perfectly.

Run as::

    python -m src.eval.iqa_validation --n 300
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from ..data.iqa import ASSESS_LONG_SIDE, Verdict, _as_gray_unit, _standardise_size, assess

__all__ = ["DEGRADATIONS", "degrade", "validate"]

# Severity levels per degradation, weakest first. Chosen so the weakest is
# near-invisible and the strongest is unmistakably unusable, which is what
# makes the resulting curve informative rather than a single pass/fail number.
# Blur sigma is in pixels at the assessment scale (long side
# ``ASSESS_LONG_SIDE``), not at the original resolution, so the same severity
# means the same visible defect for a camera photograph and a 3000-pixel scan.
DEGRADATIONS: dict[str, tuple[float, ...]] = {
    "underexposure": (0.70, 0.50, 0.35, 0.25),
    "overexposure": (1.25, 1.50, 1.80, 2.20),
    "blur": (1.0, 2.0, 4.0, 7.0),
    "low_contrast": (0.60, 0.40, 0.25, 0.15),
    "noise": (0.02, 0.05, 0.09, 0.15),
}


def degrade(image: np.ndarray, kind: str, severity: float, seed: int = 0) -> np.ndarray:
    """Apply one known degradation to a normalised image.

    Args:
        image: ``(H, W)`` image in [0, 1].
        kind: One of the keys of :data:`DEGRADATIONS`.
        severity: The level for that kind; see :data:`DEGRADATIONS`.
        seed: Seed for the noise generator, so runs are reproducible.

    Returns:
        The degraded image, clipped to [0, 1].

    Raises:
        ValueError: If ``kind`` is unknown.
    """
    img = np.asarray(image, dtype=np.float32)
    if kind == "underexposure":
        out = img * severity
    elif kind == "overexposure":
        out = img * severity
    elif kind == "blur":
        out = cv2.GaussianBlur(img, (0, 0), sigmaX=float(severity))
    elif kind == "low_contrast":
        out = (img - img.mean()) * severity + img.mean()
    elif kind == "noise":
        rng = np.random.default_rng(seed)
        out = img + rng.normal(0.0, float(severity), img.shape).astype(np.float32)
    else:
        raise ValueError(f"unknown degradation {kind!r}; expected one of {sorted(DEGRADATIONS)}")
    return np.clip(out, 0.0, 1.0)


def _load_sample(source: Path, n: int, seed: int) -> list[np.ndarray]:
    """Collect images the gate currently accepts.

    Two source kinds are supported. A directory of ``.npy`` files is the
    processed cache - 224x224 and CLAHE-equalised, i.e. what the model reads. A
    directory of DICOMs is the acquisition as it arrived, which is what the
    gate is actually run on in both the converter and the portal, and is
    therefore the representation its thresholds must be calibrated against.

    Args:
        source: Directory of ``.npy`` or DICOM files.
        n: How many accepted images to collect.
        seed: Sampling seed.

    Returns:
        The collected images, normalised to [0, 1] and scaled so the long side
        is at most ``ASSESS_LONG_SIDE`` (512).

    Raises:
        FileNotFoundError: If nothing readable is found, or nothing passes.
    """
    source = Path(source)
    cached = sorted(source.glob("*.npy"))
    if cached:
        paths, loader = cached, lambda p: np.load(p).astype(np.float32)
    else:
        from ..data.preprocess_cxr import load_cxr

        paths = [p for p in sorted(source.rglob("*")) if p.is_file()]
        loader = lambda p: load_cxr(p).pixels.astype(np.float32)  # noqa: E731
    if not paths:
        raise FileNotFoundError(f"nothing readable under {source}")

    rng = np.random.default_rng(seed)
    clean: list[np.ndarray] = []
    for i in rng.permutation(len(paths)):
        try:
            img = loader(paths[i])
        except Exception:  # noqa: BLE001 - a non-image file in the directory
            continue
        if assess(img).verdict is Verdict.ACCEPT:
            # Standardise here so the injected severity is expressed in the
            # units the gate scores in. Blurring a 3000-pixel scan by sigma 1
            # and then scaling it to 512 leaves a blur of sigma 0.17, which is
            # invisible - the severity would not mean what it says.
            clean.append(_standardise_size(_as_gray_unit(img)))
        if len(clean) >= n:
            break
    if not clean:
        raise FileNotFoundError("no images passed the gate; nothing to degrade")
    return clean


def validate(cxr_dir: Path, n: int = 300, seed: int = 0) -> pd.DataFrame:
    """Measure detection rate per degradation and severity.

    Only images the gate already accepts are used, so a detection is
    attributable to the injected defect rather than to a pre-existing one.

    Args:
        cxr_dir: Directory of cached ``.npy`` X-rays or of DICOMs.
        n: How many clean images to sample.
        seed: Sampling seed.

    Returns:
        One row per (degradation, severity) with the fraction caught as flag
        or reject, plus a ``clean`` row giving the false-positive rate.

    Raises:
        FileNotFoundError: If no readable images are found.
    """
    clean = _load_sample(Path(cxr_dir), n, seed)
    rows: list[dict[str, object]] = []
    # Untouched copies: anything caught here is a false positive by construction.
    rows.append({
        "degradation": "clean (control)", "severity": float("nan"),
        "n": len(clean), "flag_rate": 0.0, "reject_rate": 0.0, "caught": 0.0,
    })

    for kind, levels in DEGRADATIONS.items():
        for level in levels:
            flags = rejects = 0
            for j, img in enumerate(clean):
                verdict = assess(degrade(img, kind, level, seed=j)).verdict
                flags += verdict is Verdict.FLAG
                rejects += verdict is Verdict.REJECT
            total = len(clean)
            rows.append({
                "degradation": kind,
                "severity": float(level),
                "n": total,
                "flag_rate": flags / total,
                "reject_rate": rejects / total,
                "caught": (flags + rejects) / total,
            })
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    """Run the injection study and print the table.

    Args:
        argv: Argument list; defaults to ``sys.argv[1:]``.

    Returns:
        Exit status.
    """
    ap = argparse.ArgumentParser(description="Validate the IQA gate by injected degradation")
    ap.add_argument("--cxr-dir", type=Path, default=Path("data/processed/cxr"))
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--out", type=Path, default=Path("results/iqa_validation.csv"))
    a = ap.parse_args(argv)

    table = validate(a.cxr_dir, n=a.n, seed=0)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(a.out, index=False)

    print(f"\nIQA gate validation — {a.n} real images the gate accepts, one defect injected at a time\n")
    for kind, group in table.groupby("degradation", sort=False):
        print(f"  {kind}")
        for _, r in group.iterrows():
            sev = "—" if pd.isna(r.severity) else f"{r.severity:g}"
            print(f"    severity {sev:>5}   flag {r.flag_rate:5.1%}  reject {r.reject_rate:5.1%}"
                  f"  caught {r.caught:5.1%}")
    print(f"\nwritten: {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
