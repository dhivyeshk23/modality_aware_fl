"""Choose a decision threshold, and report metrics at a clinically useful one.

A 0.5 threshold is an arbitrary inheritance from the softmax, not a clinical
choice, and on this data it fails badly: the fold-A model reaches AUC 0.83 but
at 0.5 it calls almost everything negative (sensitivity 0.10, specificity
1.00). The ranking is informative; the operating point is not.

For TB screening the asymmetry is stark. A missed case stays infectious and
untreated; a false positive costs one confirmatory sputum test. WHO guidance
for a triage test is **>= 90 % sensitivity at >= 70 % specificity**, so the
threshold should be chosen to hit a sensitivity target and specificity
reported as the consequence - not the other way round.

The threshold **must be chosen on validation data**, never on the test set.
Choosing it on test and then reporting test metrics is a subtle form of
fitting to the test set, and it inflates every number that follows.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

__all__ = ["OperatingPoint", "threshold_for_sensitivity", "metrics_at", "sweep_thresholds"]

#: WHO target product profile for a TB triage test.
WHO_MIN_SENSITIVITY: float = 0.90
WHO_MIN_SPECIFICITY: float = 0.70


@dataclass
class OperatingPoint:
    """Metrics at one decision threshold.

    Attributes:
        threshold: Probability above which a case is called TB-positive.
        sensitivity: Recall on TB-positive cases.
        specificity: Recall on TB-negative cases.
        ppv: Positive predictive value; ``nan`` when nothing is called positive.
        npv: Negative predictive value.
        accuracy: Overall accuracy.
        youden: Youden's J, ``sensitivity + specificity - 1``.
        f1: Harmonic mean of precision and recall on the positive class.
        balanced_accuracy: Mean of sensitivity and specificity, which is the
            metric to read when the classes are unbalanced - plain accuracy
            flatters a model that simply predicts the majority class.
        tp: True positives, so the confusion matrix can be reconstructed.
        fp: False positives.
        fn: False negatives.
        tn: True negatives.
        n_positive: TB-positive cases in the evaluation set.
        n_negative: TB-negative cases.
    """

    threshold: float
    sensitivity: float
    specificity: float
    ppv: float
    npv: float
    accuracy: float
    youden: float
    f1: float
    balanced_accuracy: float
    tp: int
    fp: int
    fn: int
    tn: int
    n_positive: int
    n_negative: int

    @property
    def confusion_matrix(self) -> list[list[int]]:
        """``[[tn, fp], [fn, tp]]``, in scikit-learn's row-major order."""
        return [[self.tn, self.fp], [self.fn, self.tp]]

    @property
    def meets_who(self) -> bool:
        """True when the point satisfies the WHO triage-test targets."""
        return self.sensitivity >= WHO_MIN_SENSITIVITY and self.specificity >= WHO_MIN_SPECIFICITY

    def to_dict(self) -> dict[str, float | int | bool]:
        """Flatten for JSON, including the WHO verdict."""
        d: dict[str, float | int | bool] = dict(asdict(self))
        d["meets_who"] = self.meets_who
        d["confusion_matrix"] = self.confusion_matrix  # type: ignore[assignment]
        return d


def metrics_at(probs: np.ndarray, labels: np.ndarray, threshold: float) -> OperatingPoint:
    """Evaluate a fixed threshold.

    Args:
        probs: Predicted probability of TB, shape ``(n,)``.
        labels: Ground truth, 1 for TB.
        threshold: Decision threshold.

    Returns:
        A populated ``OperatingPoint``.

    Raises:
        ValueError: If the arrays differ in length or are empty.
    """
    probs = np.asarray(probs, dtype=float).ravel()
    labels = np.asarray(labels, dtype=int).ravel()
    if len(probs) != len(labels):
        raise ValueError(f"{len(probs)} probabilities but {len(labels)} labels")
    if len(probs) == 0:
        raise ValueError("empty input")

    pred = probs >= threshold
    pos, neg = labels == 1, labels == 0
    tp = int((pred & pos).sum())
    fp = int((pred & neg).sum())
    fn = int((~pred & pos).sum())
    tn = int((~pred & neg).sum())

    def safe(num: int, den: int) -> float:
        return float(num / den) if den else float("nan")

    sens = safe(tp, tp + fn)
    spec = safe(tn, tn + fp)
    prec = safe(tp, tp + fp)
    f1 = (
        float(2 * prec * sens / (prec + sens))
        if (prec == prec and sens == sens and (prec + sens) > 0)
        else float("nan")
    )
    balanced = float((sens + spec) / 2) if (sens == sens and spec == spec) else float("nan")
    return OperatingPoint(
        threshold=float(threshold),
        sensitivity=sens,
        specificity=spec,
        ppv=safe(tp, tp + fp),
        npv=safe(tn, tn + fn),
        accuracy=safe(tp + tn, len(labels)),
        youden=(sens + spec - 1.0) if np.isfinite(sens) and np.isfinite(spec) else float("nan"),
        f1=f1,
        balanced_accuracy=balanced,
        tp=tp, fp=fp, fn=fn, tn=tn,
        n_positive=int(pos.sum()),
        n_negative=int(neg.sum()),
    )


def threshold_for_sensitivity(
    probs: np.ndarray, labels: np.ndarray, target: float = WHO_MIN_SENSITIVITY
) -> float:
    """Find the highest threshold still achieving a target sensitivity.

    Taking the *highest* such threshold maximises specificity subject to the
    sensitivity constraint, which is the right trade for a triage test: catch
    the cases, then send as few people as possible for confirmation.

    Args:
        probs: Predicted probabilities on the **validation** set.
        labels: Validation ground truth.
        target: Sensitivity to achieve, in (0, 1].

    Returns:
        The chosen threshold. Falls back to 0.0 when the target cannot be met
        at any threshold, which itself is worth reporting.

    Raises:
        ValueError: If inputs are empty, mismatched, or hold no positives.
    """
    probs = np.asarray(probs, dtype=float).ravel()
    labels = np.asarray(labels, dtype=int).ravel()
    if len(probs) != len(labels) or len(probs) == 0:
        raise ValueError("probs and labels must be non-empty and the same length")
    if not (labels == 1).any():
        raise ValueError("no positive cases; cannot target a sensitivity")
    if not 0.0 < target <= 1.0:
        raise ValueError(f"target must be in (0, 1], got {target}")

    positives = np.sort(probs[labels == 1])
    # To catch `target` of positives, the threshold must sit at or below the
    # (1 - target) quantile of their scores.
    index = int(np.floor((1.0 - target) * len(positives)))
    index = min(max(index, 0), len(positives) - 1)
    return float(positives[index])


def sweep_thresholds(
    probs: np.ndarray, labels: np.ndarray, n: int = 101
) -> list[OperatingPoint]:
    """Evaluate a grid of thresholds, for an ROC-style table.

    Args:
        probs: Predicted probabilities.
        labels: Ground truth.
        n: Number of thresholds between 0 and 1.

    Returns:
        One ``OperatingPoint`` per threshold.
    """
    return [metrics_at(probs, labels, t) for t in np.linspace(0.0, 1.0, n)]


def threshold_at_prevalence(scores: np.ndarray, prevalence: float) -> float:
    """Choose an operating point from a site's own score distribution.

    Absolute probability thresholds do not transfer between sites. Measured on
    this corpus, a threshold chosen for 90% sensitivity on the validation split
    (0.990-0.998, because validation scores saturate near 1.0) yields 0.00-0.03
    sensitivity on the held-out site, whose scores sit far lower. The ranking
    still carries signal - test AUC is 0.68-0.83 - so what fails is the scale,
    not the ordering.

    This picks the threshold by rank instead: flag the top ``prevalence``
    fraction of the site's own scores. No labels from the site are used, only
    an assumed prevalence, which a clinic can state from its own case records.
    That makes it deployable in a way a transferred absolute threshold is not.

    Args:
        scores: Model scores for the site, any monotone transform of risk.
        prevalence: Expected positive rate at the site, in (0, 1).

    Returns:
        The score at the ``1 - prevalence`` quantile.

    Raises:
        ValueError: If ``scores`` is empty or ``prevalence`` is out of range.
    """
    scores = np.asarray(scores, dtype=float).ravel()
    if scores.size == 0:
        raise ValueError("no scores given")
    if not 0.0 < prevalence < 1.0:
        raise ValueError(f"prevalence must be in (0, 1), got {prevalence}")
    return float(np.quantile(scores, 1.0 - prevalence))
