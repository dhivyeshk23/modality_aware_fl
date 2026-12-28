"""TB screening portal: a demonstration interface for the federated model.

Walks one case through the whole pipeline the project describes:

    upload -> image-quality gate -> multimodal fusion -> prediction
           -> role-adaptive explanation

The role switch is the point of the interface. The same evidence is rendered
for a clinician (probabilities, per-modality contributions, uncertainty,
resistance estimate, Grad-CAM) and for a patient (risk band, next step, plain
language). Switching between them side by side is what makes the difference
legible.

Run with::

    streamlit run app/portal.py
"""

from __future__ import annotations

import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.data.iqa import assess  # noqa: E402
from src.data.preprocess_cxr import load_cxr, preprocess  # noqa: E402
from src.models.encoders import CTEncoder, CXREncoder, ClinicalEncoder, GenomicEncoder  # noqa: E402
from src.models.fusion import MultimodalTBNet  # noqa: E402
from src.data.manifest import (  # noqa: E402
    CLINICAL_CATEGORICAL,
    CLINICAL_NUMERIC,
    ClinicalEncoding,
    encode_clinical,
    load_encoding,
)
from src.xai.explain import collect_evidence, explain_for_doctor, explain_for_patient  # noqa: E402

# Preference order within a results directory, used only to break ties when a
# directory has no measured score to rank by.
_CKPT_PREFERENCE = ("federated_modality_aware.pt", "federated_fedavg.pt", "centralised.pt")


def find_checkpoints(root: Path) -> list[dict[str, object]]:
    """List every servable checkpoint, best measured first.

    Experiment runs write into per-fold subdirectories (``results/aug2_shenzhen``
    and so on), so a fixed top-level path finds nothing. Smoke-test output is
    skipped: it is trained for seconds and would otherwise be served as if it
    were a real model.

    Each entry carries the held-out AUC recorded in that run's ``report.json``
    when one exists, so the portal can offer the best-performing model rather
    than the most recently written one - and so the person demonstrating it can
    see what they are serving. The within-source control reaches 0.92 while the
    cross-site folds reach 0.70-0.82; which to show depends on the point being
    made, and that is the operator's call, not a default to be buried.

    Args:
        root: The ``results`` directory.

    Returns:
        Dicts with ``path``, ``label``, ``auc`` (may be ``None``) and
        ``regime``, ordered by measured AUC descending, unscored last.
    """
    if not root.is_dir():
        return []

    found: list[dict[str, object]] = []
    dirs = [d for d in root.iterdir() if d.is_dir() and not d.name.startswith("_")]
    for d in [root, *dirs]:
        report: dict[str, object] = {}
        report_path = d / "report.json"
        if report_path.is_file():
            try:
                report = json.loads(report_path.read_text())
            except (OSError, ValueError):
                report = {}
        runs = report.get("runs") or {}
        within = bool(report.get("within_source"))

        for name in _CKPT_PREFERENCE:
            candidate = d / name
            if not candidate.is_file():
                continue
            entry = runs.get(candidate.stem) or {}
            auc = entry.get("test_auc")
            found.append({
                "path": candidate,
                "label": f"{d.name}/{candidate.stem}" if d != root else candidate.stem,
                "auc": float(auc) if isinstance(auc, (int, float)) else None,
                "regime": "within-source" if within else "cross-site",
                "mtime": candidate.stat().st_mtime,
            })

    found.sort(key=lambda e: (e["auc"] is not None, e["auc"] or 0.0, e["mtime"]), reverse=True)
    return found


def describe_checkpoint(entry: dict[str, object]) -> str:
    """Render one checkpoint as a selector label.

    Args:
        entry: An entry from :func:`find_checkpoints`.

    Returns:
        A label naming the run, its regime and its held-out AUC.
    """
    auc = entry["auc"]
    score = f"AUC {auc:.3f}" if isinstance(auc, float) else "unscored"
    return f"{entry['label']}  ·  {entry['regime']}  ·  {score}"


st.set_page_config(page_title="TB Screening Portal", page_icon="⚕", layout="wide")


@st.cache_resource(show_spinner=False)
def load_model(ckpt: str | None = None) -> tuple[MultimodalTBNet, str, str, ClinicalEncoding | None]:
    """Load a trained model, falling back to an untrained one.

    Encoder widths are read from the checkpoint rather than assumed. The
    clinical feature vector is 36 wide for this corpus, and a portal that
    builds a 24-wide encoder cannot load the checkpoint at all - it fails with
    a shape mismatch and silently serves random weights instead, which is the
    one failure mode a screening demonstration must not have.

    An untrained model is still useful for demonstrating the interface, but the
    caller must say so clearly rather than presenting random output as a
    screening result.

    Args:
        ckpt: Path to a specific checkpoint. When ``None``, the
            best-performing one that :func:`find_checkpoints` reports is used.

    Returns:
        Tuple of the model, the device string, a status message naming which
        checkpoint was loaded, and the clinical encoding that checkpoint was
        trained with (``None`` if no checkpoint was found).
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"

    def build(clinical_dim: int, genomic_dim: int) -> MultimodalTBNet:
        return MultimodalTBNet(
            CXREncoder(pretrained=False),
            CTEncoder(),
            ClinicalEncoder(clinical_dim),
            GenomicEncoder(genomic_dim),
        )

    if ckpt is not None:
        candidates = [Path(ckpt)]
    else:
        candidates = [e["path"] for e in find_checkpoints(_ROOT / "results")]  # type: ignore[misc]

    for path in candidates:
        try:
            state = torch.load(path, map_location=device)
            model = build(
                int(state["encoders.clinical.net.0.weight"].shape[1]),
                int(state["encoders.genomic.net.0.weight"].shape[1]),
            )
            model.load_state_dict(state)
            enc_path = path.parent / "clinical_encoding.json"
            encoding = load_encoding(enc_path) if enc_path.is_file() else None
            note = "" if encoding is not None else " (clinical schema missing - clinical inputs ignored)"
            return (
                model.to(device).eval(),
                device,
                f"Loaded **{path.parent.name}/{path.stem}**{note}",
                encoding,
            )
        except Exception as exc:  # noqa: BLE001 - surface, do not crash the UI
            st.warning(f"Could not load {path.parent.name}/{path.name}: {exc}")

    return (
        build(36, 1).to(device).eval(),
        device,
        "NO TRAINED MODEL - output below is meaningless",
        None,
    )


def sidebar_clinical(encoding: ClinicalEncoding | None) -> tuple[np.ndarray, dict[str, object]]:
    """Collect clinical inputs from the sidebar and encode them.

    The inputs offered are exactly the fields the model was trained on. An
    earlier version built a hand-rolled 24-slot vector with invented positions,
    which meant the controls shown to the user had no connection to the
    features the network reads - the encoding must come from the fitted schema
    or the values are noise.

    Args:
        encoding: The clinical schema the loaded checkpoint was trained with,
            or ``None`` when no schema is available.

    Returns:
        Tuple of the encoded feature vector and the raw values for display.
    """
    st.sidebar.header("Clinical information")
    age = st.sidebar.slider("Age at onset", 0, 100, 42)
    sex = st.sidebar.radio("Sex", ["Male", "Female"], horizontal=True)
    bmi = st.sidebar.slider("BMI", 10.0, 45.0, 21.5, 0.1)
    case_def = st.sidebar.selectbox(
        "Case definition",
        ["New", "Relapse", "Failure", "Chronic TB", "Lost to follow up", "Other", "Unknown"],
    )
    education = st.sidebar.selectbox(
        "Education",
        ["Not Reported", "No education", "Basic school (incl. primary)",
         "Complete school (a-level, gymnasium)", "College (bachelor)", "Higher (university)"],
    )
    employment = st.sidebar.selectbox(
        "Employment",
        ["Not Reported", "Employed", "Unemployed", "Self-employed", "Unofficially employed",
         "Student", "Homemaker", "Retired", "Disabled"],
    )
    contacts = st.sidebar.slider("Daily contacts", 0, 30, 5)
    children = st.sidebar.slider("Number of children", 0, 10, 1)

    raw = {
        "Age at onset": age, "Sex": sex, "BMI": bmi, "Case definition": case_def,
        "Education": education, "Employment": employment,
        "Daily contacts": contacts, "Children": children,
    }

    row = pd.DataFrame([{
        "age_of_onset": float(age),
        "bmi": float(bmi),
        "number_of_children": float(children),
        "number_of_daily_contacts": float(contacts),
        "sex": sex,
        "case_definition": case_def,
        "education": education,
        "employment": employment,
    }])
    if encoding is None:
        return np.zeros(36, dtype=np.float32), raw
    vec, _ = encode_clinical(row, encoding)
    return np.asarray(vec, dtype=np.float32)[0], raw


def overlay_cam(image: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a saliency map over the X-ray for display.

    Args:
        image: ``(H, W)`` greyscale image in [0, 1].
        cam: ``(H, W)`` saliency in [0, 1].
        alpha: Heat-map opacity.

    Returns:
        ``(H, W, 3)`` uint8 RGB image.
    """
    import cv2

    base = (np.clip(image, 0, 1) * 255).astype(np.uint8)
    base_rgb = cv2.cvtColor(base, cv2.COLOR_GRAY2RGB)
    heat = cv2.applyColorMap((np.clip(cam, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(base_rgb, 1 - alpha, heat, alpha, 0)


def main() -> None:
    """Render the portal."""
    st.title("Tuberculosis Screening Portal")
    st.caption(
        "Heterogeneous multimodal federated learning · CXR + CT + clinical + genomic · "
        "explainable and resource-aware"
    )

    available = find_checkpoints(_ROOT / "results")
    chosen: str | None = None
    if available:
        st.sidebar.header("Model")
        picked = st.sidebar.selectbox(
            "Trained checkpoint",
            options=list(range(len(available))),
            format_func=lambda i: describe_checkpoint(available[i]),
            index=0,
            help=(
                "AUC is on data the model never saw. A within-source run was trained and "
                "tested inside one hospital, where the collection cannot hint at the label; "
                "a cross-site run was tested on an entirely unseen hospital."
            ),
        )
        chosen = str(available[picked]["path"])

    model, device, status, encoding = load_model(chosen)
    if status.startswith("NO TRAINED"):
        st.error(
            "⚠ " + status + ". The pipeline below runs end to end, but the numbers are from "
            "randomly initialised weights. Train a model first."
        )
    else:
        st.success(status + f" · running on `{device}`")
        regime = available[picked]["regime"] if available else ""
        if regime == "within-source":
            st.warning(
                "This checkpoint was trained and tested **inside one hospital**. It is the "
                "most accurate model here (AUC 0.92) precisely because the collection could "
                "not hint at the label — but for the same reason it has never seen another "
                "institution's equipment, and it scores confirmed TB cases from TB Portals "
                "as negative. For a film from a different source, pick a cross-site "
                "checkpoint instead."
            )

    clinical_vec, clinical_raw = sidebar_clinical(encoding)
    st.sidebar.divider()
    role = st.sidebar.radio("View as", ["Doctor", "Patient", "Both"], index=2)

    upload = st.file_uploader("Chest X-ray (DICOM, PNG or JPEG)", type=["dcm", "dicom", "png", "jpg", "jpeg", ""])

    if upload is None:
        st.info("Upload a chest X-ray to begin. Clinical details are set in the sidebar.")
        st.subheader("How this works")
        st.markdown(
            """
            1. **Image-quality gate** — brightness, contrast, sharpness and noise are
               scored before any prediction. A poor image is rejected and
               re-acquisition requested, rather than producing an unreliable result.
            2. **Per-modality encoders** — whichever modalities are present are encoded
               to a shared 128-dimensional space.
            3. **Missing-modality-aware fusion** — a gating network weights each
               modality per patient; absent ones receive exactly zero weight.
            4. **Two heads** — TB screening from imaging and clinical data; drug
               resistance additionally from genomics.
            5. **Role-adaptive explanation** — the same evidence, worded for a
               clinician or for a patient.
            """
        )
        return

    tmp = _ROOT / "data" / "interim" / "_upload"
    tmp.mkdir(parents=True, exist_ok=True)
    path = tmp / (upload.name or "upload.dcm")
    path.write_bytes(upload.getbuffer())

    try:
        loaded = load_cxr(path)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not read that file: {exc}")
        return

    report = assess(loaded.pixels)
    image = preprocess(loaded.pixels)

    left, right = st.columns([1, 1])
    with left:
        st.subheader("Image")
        st.image(image, caption=f"{loaded.modality or 'image'} · {loaded.photometric or 'n/a'}", clamp=True)
    with right:
        st.subheader("Quality gate")
        badge = {"accept": "✅ Accepted", "flag": "⚠ Flagged", "reject": "⛔ Rejected"}[report.verdict.value]
        st.markdown(f"### {badge}")
        c1, c2 = st.columns(2)
        c1.metric("Brightness", f"{report.brightness:.3f}")
        c1.metric("Sharpness", f"{report.sharpness:.3f}")
        c1.metric("Clipped highlights", f"{report.saturation:.1%}")
        c2.metric("Contrast", f"{report.contrast:.3f}")
        c2.metric("Noise", f"{report.noise:.4f}")
        for reason in report.reasons:
            st.write("• " + reason)

    if report.verdict.value == "reject":
        st.error(
            "This image was rejected by the quality gate. A prediction is deliberately "
            "**not** produced — please re-acquire the image."
        )
        return

    st.divider()
    with st.spinner("Running multimodal screening…"):
        cxr_t = torch.from_numpy(image).unsqueeze(0).unsqueeze(0).to(device)
        clin_t = torch.from_numpy(clinical_vec).unsqueeze(0).to(device)
        background = torch.zeros(16, clinical_vec.shape[0], device=device)
        names = list(encoding.columns) if encoding is not None else [
            f"clinical_{i}" for i in range(clinical_vec.shape[0])
        ]
        evidence = collect_evidence(
            model, cxr=cxr_t, clinical=clin_t, feature_names=names, background=background,
            quality=report.verdict.value, quality_reasons=report.reasons, mc_passes=20,
        )

    doctor = explain_for_doctor(evidence)
    patient = explain_for_patient(evidence)

    if role in ("Doctor", "Both"):
        st.subheader("Clinician view")
        a, b, c = st.columns(3)
        a.metric("TB probability", f"{evidence.tb_prob:.1%}")
        b.metric("Uncertainty (MC-dropout)", f"{evidence.tb_uncertainty:.3f}")
        c.metric("Risk band", evidence.risk_band)

        st.write("**Modality contributions**")
        st.bar_chart(doctor["modality_contributions"])

        if evidence.cxr_cam is not None:
            st.write("**Grad-CAM — regions driving the prediction**")
            st.image(overlay_cam(image, evidence.cxr_cam), clamp=True)
            st.caption(
                "Check that attention falls on lung fields. Attention on borders or "
                "burned-in text indicates the model is keying on acquisition artefacts."
            )

        if doctor["resistance"]:
            st.write("**Drug resistance**")
            st.info(doctor["resistance"]["interpretation"])

        if doctor["resistance_drivers"]:
            st.write("**Clinical drivers of the resistance estimate**")
            st.dataframe(doctor["resistance_drivers"], use_container_width=True)
            st.caption(
                "These attributions explain the drug-resistance estimate above, "
                "not the TB probability. The TB head reads imaging only, so "
                "clinical features move its output by exactly 0.0 (docs/02 §2.2)."
            )

        for caveat in doctor["caveats"]:
            st.warning(caveat)

    if role in ("Patient", "Both"):
        st.subheader("Patient view")
        st.markdown(f"### {patient['summary']}")
        st.write(patient["what_this_means"])
        st.success("**What to do next** — " + patient["next_step"])
        if patient["what_we_looked_at"]:
            st.write("We looked at: " + ", ".join(patient["what_we_looked_at"]) + ".")
        for note in patient["important"]:
            st.info(note)

    with st.expander("Case summary (clinical inputs)"):
        st.json(clinical_raw)


if __name__ == "__main__":
    main()
