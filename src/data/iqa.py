"""Image-quality assessment gate, run before TB prediction.

The TB Portals ReadMe warns that CXRs arrive in very mixed condition: many are
digitised film, captured either on a flatbed scanner (DICOM modality ``CR``) or
photographed with a camera (modality ``XC``). Dynamic range is either 8-bit
[0, 255] or 16-bit [0, 65535], and camera captures may be colour.

This module scores a *normalised* greyscale image in [0, 1] on four axes and
returns an accept / flag / reject verdict. The intent is not to be a
state-of-the-art IQA model but to be a transparent, defensible gate whose
individual metrics can be shown to a clinician as part of the explanation.

Thresholds are deliberately module-level constants so they can be recalibrated
against a real sample of the data (see ``calibrate``) rather than hard-coded
deep inside the logic.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from enum import Enum
from typing import Any

import cv2
import numpy as np

__all__ = ["Verdict", "QualityReport", "assess", "calibrate", "THRESHOLDS", "ASSESS_LONG_SIDE"]


class Verdict(str, Enum):
    """Outcome of the quality gate."""

    ACCEPT = "accept"
    FLAG = "flag"  # usable, but the prediction should carry a caveat
    REJECT = "reject"  # request re-acquisition; do not predict


# Derived from this corpus, not assumed, and measured on the representation
# the gate actually scores: the loaded original at ``ASSESS_LONG_SIDE``, before
# CLAHE and before the resize to 224. Over 450 originals from CXR part 01:
#
#   brightness  p1 0.037  p5 0.327  median 0.630  p95 0.799  p99 0.887
#   contrast    p1 0.010  p5 0.095  median 0.179  p95 0.272  p99 0.316
#   sharpness   p1 0.038  p5 0.075  median 0.438  p95 1.992  p99 4.055
#   noise       p1 0.000  p5 0.001  median 0.003  p95 0.008  p99 0.012
#   saturation  p1 0.000  p5 0.000  median 0.001  p95 0.089  p99 0.372
#
# Each bound was then chosen from a blur/exposure/contrast/noise injection
# sweep over those same images, trading false positives against detection:
# flag bounds sit near a 3-5% false-positive rate, reject bounds near 1-2%,
# because a flag only attaches a caveat while a reject discards a case. The
# detection each buys is recorded in ``docs/01-data-pipeline.md``; the study
# itself is ``src/eval/iqa_validation.py``.
#
# Two earlier mistakes are worth keeping in view. The original sharpness bounds
# (0.0030 / 0.0008) were set before any data was available and were three
# orders of magnitude too low - a sigma-2 blur, which visibly destroys lung
# markings, was caught 0% of the time. And mean brightness alone is a poor
# over-exposure detector, because clipping an image's highlights can leave its
# mean below any sensible bound; the saturation axis - the fraction of pixels
# at or above 0.99, i.e. detail that cannot be recovered - is what catches it.
THRESHOLDS: dict[str, dict[str, float]] = {
    "brightness": {"reject_lo": 0.12, "flag_lo": 0.26, "flag_hi": 0.82, "reject_hi": 0.92},
    "contrast": {"reject_lo": 0.04, "flag_lo": 0.09},
    "sharpness": {"reject_lo": 0.02, "flag_lo": 0.08},
    "noise": {"flag_hi": 0.015, "reject_hi": 0.030},
    "saturation": {"flag_hi": 0.15, "reject_hi": 0.40},
}


@dataclass(frozen=True)
class QualityReport:
    """Per-image quality metrics and the resulting verdict.

    Attributes:
        brightness: Mean intensity in [0, 1]. Low means under-exposed.
        contrast: Standard deviation of intensity. Low means washed out.
        sharpness: Variance of the Laplacian, normalised by image variance.
            Low means blurred or out of focus.
        noise: Estimated Gaussian noise sigma, in [0, 1] intensity units.
        saturation: Fraction of pixels at or above 0.99, i.e. blown
            highlights whose detail cannot be recovered.
        verdict: Overall gate outcome.
        reasons: Human-readable explanations for any flag or reject. Empty on
            a clean accept.
    """

    brightness: float
    contrast: float
    sharpness: float
    noise: float
    saturation: float
    verdict: Verdict
    reasons: tuple[str, ...]

    @property
    def usable(self) -> bool:
        """True when the image may be passed to the model."""
        return self.verdict is not Verdict.REJECT

    def to_dict(self) -> dict[str, Any]:
        """Flatten to a plain dict, for writing into a manifest row."""
        d = asdict(self)
        d["verdict"] = self.verdict.value
        d["reasons"] = "; ".join(self.reasons)
        return d



#: Long side the image is scaled to before metrics are computed. The sharpness
#: metric - Laplacian variance normalised by image variance - is not
#: resolution-invariant: measured on 450 originals from this corpus it spans
#: 0.017 to 27.6, because a 3000x3000 DX scan carries far more high-frequency
#: detail per unit of image variance than a camera photograph of a film, and
#: over half of these CXRs are camera captures (modality XC). Scoring every
#: image at one size makes a single threshold mean the same thing for both.
#: 512 is large enough that a blur of sigma 1-2 at full resolution is still
#: visible after scaling, and small enough to be quick.
ASSESS_LONG_SIDE: int = 512


def _standardise_size(gray: np.ndarray, long_side: int = ASSESS_LONG_SIDE) -> np.ndarray:
    """Scale an image down so its long side is ``long_side``.

    Only downscales; a smaller image is left alone rather than interpolated up,
    which would invent high-frequency content and inflate the sharpness score.

    Args:
        gray: 2-D float image in [0, 1].
        long_side: Targetlong side in pixels.

    Returns:
        The scaled image, or the input unchanged when already small enough.
    """
    h, w = gray.shape
    longest = max(h, w)
    if longest <= long_side:
        return gray
    scale = long_side / longest
    return cv2.resize(gray, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                      interpolation=cv2.INTER_AREA)


def _as_gray_unit(image: np.ndarray) -> np.ndarray:
    """Coerce an image to single-channel float32 in [0, 1].

    Handles the three forms the TB Portals CXRs arrive in: colour camera
    captures, 8-bit greyscale, and 16-bit high-dynamic-range greyscale.

    Args:
        image: 2-D greyscale or 3-D colour array of any integer or float dtype.

    Returns:
        2-D float32 array scaled to [0, 1].

    Raises:
        ValueError: If the array is empty or not 2- or 3-dimensional.
    """
    if image.size == 0:
        raise ValueError("empty image")

    if image.ndim == 3:
        if image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_RGBA2GRAY)
        elif image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        elif image.shape[2] == 1:
            image = image[:, :, 0]
        else:
            raise ValueError(f"unsupported channel count: {image.shape[2]}")
    elif image.ndim != 2:
        raise ValueError(f"expected a 2-D or 3-D array, got {image.ndim}-D")

    gray = image.astype(np.float32)

    # Scale to [0, 1]. Integer inputs use their nominal range so that a
    # genuinely dark 16-bit image stays dark rather than being stretched.
    if np.issubdtype(image.dtype, np.integer):
        info = np.iinfo(image.dtype)
        gray = (gray - info.min) / max(float(info.max - info.min), 1.0)
    else:
        lo, hi = float(gray.min()), float(gray.max())
        if hi > 1.0 or lo < 0.0:
            gray = (gray - lo) / max(hi - lo, 1e-6)

    return np.clip(gray, 0.0, 1.0)


def _estimate_noise(gray: np.ndarray) -> float:
    """Estimate Gaussian noise sigma via the Immerkaer Laplacian method.

    Convolves with a kernel that annihilates locally linear structure, so the
    residual is dominated by noise rather than by anatomy.

    Args:
        gray: 2-D float32 image in [0, 1].

    Returns:
        Estimated noise standard deviation in intensity units.
    """
    h, w = gray.shape
    if h < 3 or w < 3:
        return 0.0

    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
    residual = cv2.filter2D(gray, cv2.CV_32F, kernel)

    # Drop the border, where filter2D's edge padding fabricates response.
    interior = residual[1:-1, 1:-1]
    if interior.size == 0:
        return 0.0

    sigma = float(np.abs(interior).mean()) * np.sqrt(np.pi / 2.0) / 6.0
    return sigma


def _sharpness(gray: np.ndarray) -> float:
    """Variance of the Laplacian, normalised by overall image variance.

    Normalising keeps the measure from simply tracking contrast: a
    low-contrast but well-focused image should not be called blurry.

    Args:
        gray: 2-D float32 image in [0, 1].

    Returns:
        Normalised focus measure. Larger is sharper.
    """
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    interior = lap[1:-1, 1:-1] if min(gray.shape) > 2 else lap
    image_var = float(gray.var())
    if image_var < 1e-8:
        return 0.0
    return float(interior.var()) / image_var


def assess(image: np.ndarray, thresholds: dict[str, dict[str, float]] | None = None) -> QualityReport:
    """Score one image and decide whether it may be used for prediction.

    Args:
        image: CXR as a 2-D greyscale or 3-D colour array, any dtype.
        thresholds: Override for the module-level ``THRESHOLDS``. Useful after
            calibrating against a real sample.

    Returns:
        A ``QualityReport`` carrying the five metrics, the verdict, and a
        reason for every threshold that was crossed.

    Raises:
        ValueError: If the image is empty or has an unsupported shape.
    """
    t = thresholds if thresholds is not None else THRESHOLDS
    gray = _standardise_size(_as_gray_unit(image))

    brightness = float(gray.mean())
    contrast = float(gray.std())
    sharpness = _sharpness(gray)
    noise = _estimate_noise(gray)
    saturation = float((gray >= 0.99).mean())

    reasons: list[str] = []
    verdict = Verdict.ACCEPT

    def escalate(to: Verdict, reason: str) -> None:
        nonlocal verdict
        reasons.append(reason)
        if to is Verdict.REJECT:
            verdict = Verdict.REJECT
        elif verdict is not Verdict.REJECT:
            verdict = Verdict.FLAG

    tb = t["brightness"]
    if brightness < tb["reject_lo"]:
        escalate(Verdict.REJECT, f"severely under-exposed (brightness {brightness:.3f})")
    elif brightness > tb["reject_hi"]:
        escalate(Verdict.REJECT, f"severely over-exposed (brightness {brightness:.3f})")
    elif brightness < tb["flag_lo"]:
        escalate(Verdict.FLAG, f"under-exposed (brightness {brightness:.3f})")
    elif brightness > tb["flag_hi"]:
        escalate(Verdict.FLAG, f"over-exposed (brightness {brightness:.3f})")

    tc = t["contrast"]
    if contrast < tc["reject_lo"]:
        escalate(Verdict.REJECT, f"almost no contrast (sd {contrast:.3f})")
    elif contrast < tc["flag_lo"]:
        escalate(Verdict.FLAG, f"low contrast (sd {contrast:.3f})")

    ts = t["sharpness"]
    if sharpness < ts["reject_lo"]:
        escalate(Verdict.REJECT, f"severely blurred (focus {sharpness:.5f})")
    elif sharpness < ts["flag_lo"]:
        escalate(Verdict.FLAG, f"soft focus (focus {sharpness:.5f})")

    tn = t["noise"]
    if noise > tn["reject_hi"]:
        escalate(Verdict.REJECT, f"excessive noise (sigma {noise:.4f})")
    elif noise > tn["flag_hi"]:
        escalate(Verdict.FLAG, f"noisy (sigma {noise:.4f})")

    tsat = t.get("saturation")
    if tsat is not None:
        if saturation > tsat["reject_hi"]:
            escalate(Verdict.REJECT, f"highlights blown out ({saturation:.1%} of pixels clipped)")
        elif saturation > tsat["flag_hi"]:
            escalate(Verdict.FLAG, f"clipped highlights ({saturation:.1%} of pixels)")

    return QualityReport(
        brightness=brightness,
        contrast=contrast,
        sharpness=sharpness,
        noise=noise,
        saturation=saturation,
        verdict=verdict,
        reasons=tuple(reasons),
    )


def calibrate(
    images: list[np.ndarray],
    reject_percentile: float = 2.0,
    flag_percentile: float = 10.0,
) -> dict[str, dict[str, float]]:
    """Derive thresholds from the empirical distribution of a real sample.

    The defaults in ``THRESHOLDS`` are guesses. Once a few hundred real CXRs
    are cached, pass them here and the gate becomes relative to this corpus:
    the worst ``reject_percentile`` per cent are rejected and the next band is
    flagged. Report the resulting numbers rather than the defaults.

    Args:
        images: Sample of representative images. A few hundred is plenty.
        reject_percentile: Percentile below (or above) which to reject.
        flag_percentile: Percentile below (or above) which to flag.

    Returns:
        A thresholds dict in the same shape as ``THRESHOLDS``.

    Raises:
        ValueError: If no image in the sample could be scored.
    """
    rows = []
    for img in images:
        try:
            gray = _as_gray_unit(img)
        except ValueError:
            continue
        rows.append(
            (float(gray.mean()), float(gray.std()), _sharpness(gray), _estimate_noise(gray))
        )

    if not rows:
        raise ValueError("no scorable images in the calibration sample")

    arr = np.asarray(rows, dtype=np.float64)
    bright, contrast, sharp, noise = (arr[:, i] for i in range(4))

    return {
        "brightness": {
            "reject_lo": float(np.percentile(bright, reject_percentile)),
            "flag_lo": float(np.percentile(bright, flag_percentile)),
            "flag_hi": float(np.percentile(bright, 100 - flag_percentile)),
            "reject_hi": float(np.percentile(bright, 100 - reject_percentile)),
        },
        "contrast": {
            "reject_lo": float(np.percentile(contrast, reject_percentile)),
            "flag_lo": float(np.percentile(contrast, flag_percentile)),
        },
        "sharpness": {
            "reject_lo": float(np.percentile(sharp, reject_percentile)),
            "flag_lo": float(np.percentile(sharp, flag_percentile)),
        },
        "noise": {
            "flag_hi": float(np.percentile(noise, 100 - flag_percentile)),
            "reject_hi": float(np.percentile(noise, 100 - reject_percentile)),
        },
    }
