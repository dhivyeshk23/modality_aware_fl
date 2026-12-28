"""Explanations for the fused model, and the role-adaptive wording around them.

Three technical explainers:

* **Grad-CAM** over the CXR encoder's last convolutional block.
* **Slice-wise Grad-CAM** over the CT encoder, reduced to the most salient
  axial slices - a 3-D heat map is not something a clinician can read, but
  "these four slices drove the decision" is.
* **Gradient attribution** over the clinical MLP - gradient x (input - baseline),
  giving a signed contribution per feature. Not SHAP; see
  :func:`clinical_attribution` for why the name was dropped.

Plus the thing that actually makes an explanation useful: the gate weights.
The model already emits, per patient, how much each modality contributed. That
is a first-class explanation and costs nothing extra to report.

The same evidence is then rendered two ways. A clinician gets findings,
per-modality contributions, uncertainty and the resistance estimate. A patient
gets a risk band and a next step, in plain language, with no probabilities -
a calibrated number a layperson cannot contextualise is not informative, it is
alarming. Neither view invents evidence the model did not produce.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn

__all__ = [
    "Evidence",
    "cxr_gradcam",
    "ct_gradcam_slices",
    "clinical_attribution",
    "collect_evidence",
    "explain_for_doctor",
    "explain_for_patient",
]

#: Probability bands for the patient-facing summary.
_RISK_BANDS: tuple[tuple[float, str], ...] = (
    (0.20, "low"),
    (0.50, "borderline"),
    (0.80, "raised"),
    (1.01, "high"),
)

#: Above this MC-Dropout spread the prediction is called unreliable.
UNCERTAIN_THRESHOLD: float = 0.15


@dataclass
class Evidence:
    """Everything the explainers produced for one patient.

    Attributes:
        tb_prob: Probability of TB.
        tb_uncertainty: MC-Dropout standard deviation on that probability.
        resistance_prob: Probability of MDR/XDR, or ``None`` when genomics and
            the resistance head were not applicable.
        gate: Per-modality contribution weights for the TB prediction, keyed
            by modality name. Only modalities the TB head may use appear.
        resistance_gate: Per-modality weights for the resistance prediction,
            over all four modalities.
        cxr_cam: ``(224, 224)`` saliency map in [0, 1], or ``None``.
        ct_slices: List of ``(slice_index, score)`` for the most salient axial
            slices, or ``None``.
        clinical: Feature name to signed contribution, or ``None``. Attributed
            against the **resistance** head, which is the only head that reads
            clinical features at all.
        quality: IQA verdict for the X-ray, if one was screened.
        quality_reasons: Why the gate flagged or rejected the image.
    """

    tb_prob: float
    tb_uncertainty: float = float("nan")
    resistance_prob: float | None = None
    gate: dict[str, float] = field(default_factory=dict)
    resistance_gate: dict[str, float] = field(default_factory=dict)
    cxr_cam: np.ndarray | None = None
    ct_slices: list[tuple[int, float]] | None = None
    clinical: dict[str, float] | None = None
    quality: str = ""
    quality_reasons: tuple[str, ...] = ()

    @property
    def uncertain(self) -> bool:
        """True when MC-Dropout spread exceeds the reporting threshold."""
        return bool(np.isfinite(self.tb_uncertainty) and self.tb_uncertainty > UNCERTAIN_THRESHOLD)

    @property
    def risk_band(self) -> str:
        """Coarse risk band for the patient-facing view."""
        for threshold, label in _RISK_BANDS:
            if self.tb_prob < threshold:
                return label
        return "high"


def _normalise(x: np.ndarray) -> np.ndarray:
    """Scale an array to [0, 1], tolerating a constant input.

    Args:
        x: Array to scale.

    Returns:
        Scaled copy; all zeros if the input was constant.
    """
    lo, hi = float(np.min(x)), float(np.max(x))
    if hi - lo < 1e-9:
        return np.zeros_like(x, dtype=np.float32)
    return ((x - lo) / (hi - lo)).astype(np.float32)


def cxr_gradcam(
    model: nn.Module,
    cxr: torch.Tensor,
    target_class: int = 1,
    head: str = "tb",
) -> np.ndarray:
    """Grad-CAM over the CXR encoder's final convolutional block.

    Implemented directly rather than via ``pytorch-grad-cam`` because the
    network takes several inputs and returns a dataclass, which that library's
    wrapper does not accommodate.

    Args:
        model: A ``MultimodalTBNet``.
        cxr: ``(1, 1, 224, 224)`` input.
        target_class: Class index to explain; 1 is TB-positive.
        head: ``tb`` or ``resistance``.

    Returns:
        ``(224, 224)`` saliency map in [0, 1].

    Raises:
        ValueError: If the batch is not a single image, or ``head`` is unknown.
    """
    if cxr.shape[0] != 1:
        raise ValueError(f"expected a single image, got batch of {cxr.shape[0]}")
    if head not in {"tb", "resistance"}:
        raise ValueError(f"unknown head: {head!r}")

    encoder = model.encoders["cxr"]
    layer = encoder.trunk.layer4[-1]

    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []
    h1 = layer.register_forward_hook(lambda _m, _i, o: activations.append(o))
    h2 = layer.register_full_backward_hook(lambda _m, _gi, go: gradients.append(go[0]))

    was_training = model.training
    model.eval()
    try:
        mask = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=cxr.device)
        out = model(cxr=cxr, ct=None, clinical=None, genomic=None, mask=mask, n=1)
        logits = out.tb_logits if head == "tb" else out.resistance_logits
        model.zero_grad(set_to_none=True)
        logits[0, target_class].backward()

        if not activations or not gradients:
            return np.zeros((cxr.shape[-2], cxr.shape[-1]), dtype=np.float32)

        act = activations[-1].detach()[0]          # (C, h, w)
        grad = gradients[-1].detach()[0]           # (C, h, w)
        weights = grad.mean(dim=(1, 2), keepdim=True)
        cam = torch.relu((weights * act).sum(0))
    finally:
        h1.remove()
        h2.remove()
        model.train(was_training)

    cam_np = cam.float().cpu().numpy()
    if cam_np.size == 0:
        return np.zeros((cxr.shape[-2], cxr.shape[-1]), dtype=np.float32)

    import cv2

    resized = cv2.resize(cam_np, (cxr.shape[-1], cxr.shape[-2]), interpolation=cv2.INTER_LINEAR)
    return _normalise(resized)


def ct_gradcam_slices(
    model: nn.Module,
    ct: torch.Tensor,
    target_class: int = 1,
    top_k: int = 4,
    head: str = "resistance",
) -> tuple[np.ndarray, list[tuple[int, float]]]:
    """Grad-CAM over the CT encoder, reduced to the most salient axial slices.

    A volumetric heat map is not readable. Collapsing saliency to a per-slice
    score answers the question a radiologist actually asks: which slices should
    I look at?

    Args:
        model: A ``MultimodalTBNet``.
        ct: ``(1, 1, D, H, W)`` input.
        target_class: Class index to explain.
        top_k: How many slices to return.
        head: ``tb`` or ``resistance``.

    Returns:
        Tuple of the ``(D, H, W)`` saliency volume in [0, 1] and the top slices
        as ``(index, score)`` pairs, most salient first.

    Raises:
        ValueError: If the batch is not a single volume, or ``head`` unknown.
    """
    if ct.shape[0] != 1:
        raise ValueError(f"expected a single volume, got batch of {ct.shape[0]}")
    if head not in {"tb", "resistance"}:
        raise ValueError(f"unknown head: {head!r}")

    encoder = model.encoders["ct"]
    conv_layers = [m for m in encoder.trunk.modules() if isinstance(m, nn.Conv3d)]
    if not conv_layers:
        raise ValueError("CT encoder has no Conv3d layer to hook")
    layer = conv_layers[-1]

    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []
    h1 = layer.register_forward_hook(lambda _m, _i, o: activations.append(o))
    h2 = layer.register_full_backward_hook(lambda _m, _gi, go: gradients.append(go[0]))

    was_training = model.training
    model.eval()
    try:
        mask = torch.tensor([[0.0, 1.0, 0.0, 0.0]], device=ct.device)
        out = model(cxr=None, ct=ct, clinical=None, genomic=None, mask=mask, n=1)
        logits = out.tb_logits if head == "tb" else out.resistance_logits
        model.zero_grad(set_to_none=True)
        logits[0, target_class].backward()

        if not activations or not gradients:
            d, h, w = ct.shape[-3:]
            return np.zeros((d, h, w), np.float32), []

        act = activations[-1].detach()[0]
        grad = gradients[-1].detach()[0]
        weights = grad.mean(dim=(1, 2, 3), keepdim=True)
        cam = torch.relu((weights * act).sum(0))
    finally:
        h1.remove()
        h2.remove()
        model.train(was_training)

    cam = torch.nn.functional.interpolate(
        cam[None, None], size=tuple(ct.shape[-3:]), mode="trilinear", align_corners=False
    )[0, 0]
    volume = _normalise(cam.float().cpu().numpy())

    per_slice = volume.reshape(volume.shape[0], -1).mean(axis=1)
    order = np.argsort(per_slice)[::-1][:top_k]
    return volume, [(int(i), float(per_slice[i])) for i in order]


def clinical_attribution(
    model: nn.Module,
    clinical: torch.Tensor,
    background: torch.Tensor,
    feature_names: Sequence[str],
    head: str = "resistance",
    target_class: int = 1,
) -> dict[str, float]:
    """Signed per-feature contributions for the clinical branch.

    **This is not SHAP.** It is a gradient-times-difference-from-background
    attribution against a single averaged reference - closer to Gradient *
    (input - baseline) than to any Shapley value. It shares SHAP's additive
    intent but none of its axioms: no sampling over coalitions, no efficiency
    guarantee, one reference rather than a distribution. The earlier name,
    ``clinical_shap``, overstated it; the ``shap`` package is not used here and
    is not a dependency. The multi-input model returning a dataclass is what
    made the library awkward, and that is a reason to be honest about the
    substitute rather than to borrow its name.

    **The head matters.** The TB head reads imaging only (see
    ``fusion.TB_MODALITIES``), so a clinical attribution against it is exactly
    zero for every feature - which was measured, and was being rendered as an
    empty "clinical drivers" panel rather than as an explanation that the
    question does not apply. ``head`` therefore defaults to ``resistance``,
    which does read clinical features, and asking for a head that cannot see
    them raises instead of returning a row of zeros.

    Args:
        model: A ``MultimodalTBNet``.
        clinical: ``(1, f)`` feature vector.
        background: ``(b, f)`` reference sample, typically the training mean
            or a random training subset.
        feature_names: Names in column order.
        head: ``tb`` or ``resistance``.
        target_class: Class index to explain.

    Returns:
        Mapping of feature name to signed contribution, largest magnitude
        first.

    Raises:
        ValueError: If shapes disagree with ``feature_names``, or if ``head``
            cannot read clinical features at all.
    """
    allowed = getattr(model, "tb_modalities", ("cxr", "ct", "clinical", "genomic"))
    if head == "tb" and "clinical" not in allowed:
        raise ValueError(
            "the TB head does not read clinical features, so every attribution "
            f"against it is zero; this model's TB head reads {tuple(allowed)}. "
            "Use head='resistance', or train with --tb-modalities including clinical."
        )
    if clinical.shape[0] != 1:
        raise ValueError(f"expected one sample, got {clinical.shape[0]}")
    if clinical.shape[1] != len(feature_names):
        raise ValueError(f"{clinical.shape[1]} features but {len(feature_names)} names")
    if background.shape[1] != clinical.shape[1]:
        raise ValueError("background and input have different widths")

    was_training = model.training
    model.eval()
    baseline = background.mean(dim=0, keepdim=True).to(clinical.device)

    x = clinical.clone().requires_grad_(True)
    mask = torch.tensor([[0.0, 0.0, 1.0, 0.0]], device=clinical.device)
    out = model(cxr=None, ct=None, clinical=x, genomic=None, mask=mask, n=1)
    logits = out.tb_logits if head == "tb" else out.resistance_logits
    model.zero_grad(set_to_none=True)
    logits[0, target_class].backward()

    grad = x.grad.detach()[0] if x.grad is not None else torch.zeros_like(clinical[0])
    contrib = (grad * (clinical[0] - baseline[0])).float().cpu().numpy()
    model.train(was_training)

    pairs = dict(zip(feature_names, (float(v) for v in contrib)))
    return dict(sorted(pairs.items(), key=lambda kv: -abs(kv[1])))


def collect_evidence(
    model: nn.Module,
    cxr: torch.Tensor | None = None,
    ct: torch.Tensor | None = None,
    clinical: torch.Tensor | None = None,
    genomic: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
    feature_names: Sequence[str] | None = None,
    background: torch.Tensor | None = None,
    quality: str = "",
    quality_reasons: Sequence[str] = (),
    mc_passes: int = 20,
) -> Evidence:
    """Run the model and every applicable explainer for one patient.

    Args:
        model: A ``MultimodalTBNet``.
        cxr: ``(1, 1, 224, 224)`` or ``None``.
        ct: ``(1, 1, D, H, W)`` or ``None``.
        clinical: ``(1, f)`` or ``None``.
        genomic: ``(1, g)`` or ``None``.
        mask: ``(1, 4)`` presence flags; inferred when ``None``.
        feature_names: Clinical feature names, needed for SHAP.
        background: Clinical background sample, needed for SHAP.
        quality: IQA verdict for the X-ray.
        quality_reasons: IQA reasons.
        mc_passes: MC-Dropout passes for the uncertainty estimate.

    Returns:
        A populated ``Evidence``.

    Raises:
        ValueError: If no modality was supplied.
    """
    if cxr is None and ct is None and clinical is None:
        raise ValueError("at least one modality is required")

    from ..models.fusion import MODALITIES

    pred = model.predict_with_uncertainty(
        passes=mc_passes, cxr=cxr, ct=ct, clinical=clinical, genomic=genomic, mask=mask
    )
    # Quote the TB head's own gate, not the all-modality one. The all-modality
    # gate feeds the resistance head and routinely assigns 30-40% weight to
    # clinical features; presenting that as the reason for a TB call would be
    # false, because scrambling those features moves the TB logits by exactly
    # zero - the head cannot see them. ``resistance_gate`` keeps the wider view
    # for the resistance explanation, where it is the right one.
    tb_mods = getattr(model, "tb_modalities", MODALITIES)
    gate = {m: float(pred["tb_gate_weights"][0, i]) for i, m in enumerate(tb_mods)}
    resistance_gate = {m: float(pred["gate_weights"][0, i]) for i, m in enumerate(MODALITIES)}

    resistance = None
    if genomic is not None or ct is not None:
        resistance = float(pred["resistance_prob"][0, 1])

    cam = cxr_gradcam(model, cxr) if cxr is not None else None
    slices = ct_gradcam_slices(model, ct)[1] if ct is not None else None

    # Attribute against the resistance head, the one that reads clinical
    # features. Against the TB head every contribution is identically zero.
    attribution = None
    if clinical is not None and feature_names is not None and background is not None:
        attribution = clinical_attribution(
            model, clinical, background, feature_names, head="resistance"
        )

    return Evidence(
        tb_prob=float(pred["tb_prob"][0, 1]),
        tb_uncertainty=float(pred["tb_uncertainty"][0]),
        resistance_prob=resistance,
        gate=gate,
        resistance_gate=resistance_gate,
        cxr_cam=cam,
        ct_slices=slices,
        clinical=attribution,
        quality=quality,
        quality_reasons=tuple(quality_reasons),
    )


def explain_for_doctor(evidence: Evidence, top_features: int = 5) -> dict[str, object]:
    """Render the clinician-facing explanation.

    Reports the probability, its uncertainty, what each modality contributed,
    and the strongest clinical drivers - signed, so a protective factor reads
    as protective rather than merely "important".

    The clinical drivers are returned as ``resistance_drivers``, not as
    ``clinical_drivers``, and that naming is deliberate. They are attributed
    against the resistance head, because the TB head cannot read clinical
    features (§2.2). Listing them beside the TB probability under a neutral
    name is how the bug in §4.1 misled a reader the first time: the number was
    correct for a head nobody realised it belonged to.

    Args:
        evidence: Output of :func:`collect_evidence`.
        top_features: How many clinical features to list.

    Returns:
        Dict with ``headline``, ``probability``, ``uncertainty``,
        ``modality_contributions``, ``resistance_drivers``, ``resistance``,
        ``image_quality`` and ``caveats``.
    """
    used = {k: v for k, v in evidence.gate.items() if v > 1e-6}
    drivers: list[dict[str, object]] = []
    if evidence.clinical:
        for name, value in list(evidence.clinical.items())[:top_features]:
            drivers.append(
                {
                    "feature": name,
                    "contribution": round(value, 4),
                    "direction": "increases" if value > 0 else "decreases",
                }
            )

    caveats: list[str] = []
    if evidence.uncertain:
        caveats.append(
            f"High predictive uncertainty (sd {evidence.tb_uncertainty:.3f}); "
            "treat this probability as indicative only."
        )
    if evidence.quality == "flag":
        caveats.append("Image quality was flagged: " + "; ".join(evidence.quality_reasons))
    if evidence.quality == "reject":
        caveats.append("Image quality was rejected; re-acquisition is advised before relying on this result.")
    if len(used) == 1:
        caveats.append(f"Only one modality was available ({next(iter(used))}); multimodal agreement could not be assessed.")

    return {
        "headline": f"TB probability {evidence.tb_prob:.1%} ({evidence.risk_band} risk)",
        "probability": round(evidence.tb_prob, 4),
        "uncertainty": None if not np.isfinite(evidence.tb_uncertainty) else round(evidence.tb_uncertainty, 4),
        "modality_contributions": {k: round(v, 3) for k, v in sorted(used.items(), key=lambda kv: -kv[1])},
        "resistance_drivers": drivers,
        "ct_salient_slices": [i for i, _ in (evidence.ct_slices or [])],
        "resistance": (
            None
            if evidence.resistance_prob is None
            else {
                "probability_mdr_xdr": round(evidence.resistance_prob, 4),
                "interpretation": (
                    "Elevated likelihood of multi-drug resistance; drug susceptibility testing is advised."
                    if evidence.resistance_prob >= 0.5
                    else "No strong genomic or imaging indication of multi-drug resistance."
                ),
            }
        ),
        "image_quality": {"verdict": evidence.quality, "reasons": list(evidence.quality_reasons)},
        "caveats": caveats,
    }


def explain_for_patient(evidence: Evidence) -> dict[str, object]:
    """Render the patient-facing explanation in plain language.

    Deliberately omits the probability. A calibrated number without a reference
    frame is not informative to a layperson, and a screening result is not a
    diagnosis - the useful content is the risk band and the next step.

    Args:
        evidence: Output of :func:`collect_evidence`.

    Returns:
        Dict with ``summary``, ``what_this_means``, ``next_step``,
        ``what_we_looked_at`` and ``important``.
    """
    band = evidence.risk_band
    summary = {
        "low": "Your screening result does not show signs of tuberculosis.",
        "borderline": "Your screening result is unclear and needs a closer look.",
        "raised": "Your screening result shows some signs that could indicate tuberculosis.",
        "high": "Your screening result shows signs that are often associated with tuberculosis.",
    }[band]

    next_step = {
        "low": "No further action is needed right now. See a doctor if you develop a cough lasting "
               "more than two weeks, fever, night sweats or weight loss.",
        "borderline": "Please arrange to see a doctor so they can review this result and may repeat the test.",
        "raised": "Please see a doctor soon. They will arrange a confirmatory test, usually a sputum sample.",
        "high": "Please see a doctor as soon as you can. They will arrange a confirmatory test. "
                "Tuberculosis is treatable, and starting early gives the best outcome.",
    }[band]

    looked_at = {
        "cxr": "your chest X-ray",
        "ct": "your CT scan",
        "clinical": "your health information",
        "genomic": "your laboratory results",
    }
    used = [looked_at[k] for k, v in evidence.gate.items() if v > 1e-6 and k in looked_at]

    important = [
        "This is a screening tool, not a diagnosis. Only a doctor can confirm whether you have tuberculosis.",
    ]
    if evidence.uncertain:
        important.append("This result is less certain than usual, so a doctor's review matters more here.")
    if evidence.quality == "reject":
        important.append("The image quality was not good enough for a reliable result. The scan should be repeated.")
    elif evidence.quality == "flag":
        important.append("The image was not perfectly clear, which makes this result less certain.")

    return {
        "summary": summary,
        "what_this_means": {
            "low": "Nothing in your scan looked like tuberculosis.",
            "borderline": "Some parts of your scan were hard to read clearly.",
            "raised": "Parts of your lungs showed patterns that can appear in tuberculosis, but also in other conditions.",
            "high": "Several parts of your lungs showed patterns commonly seen in tuberculosis.",
        }[band],
        "next_step": next_step,
        "what_we_looked_at": used,
        "important": important,
    }
