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
    encode_genomic,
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


def operating_point(entry: dict) -> dict:
    """Read the decision threshold and its measured performance for a run.

    A screening result is a call, not a probability, and the call depends
    entirely on where the threshold sits. These models do not share one: the
    within-source run triages at 0.039 because that is where it reaches 90 %
    sensitivity, while a cross-site run needs 0.94 for the same target on its
    own test site. Showing a probability without the threshold it is being
    compared against, or silently assuming 0.5, would misreport every case.

    Args:
        entry: An entry from :func:`find_checkpoints`.

    Returns:
        Dict with ``threshold`` and, when recorded, the sensitivity,
        specificity, PPV, NPV and WHO verdict measured at that threshold on
        held-out data. Empty when the run recorded no threshold.
    """
    report_path = Path(entry["path"]).parent / "report.json"
    if not report_path.is_file():
        return {}
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    run = (report.get("runs") or {}).get(Path(entry["path"]).stem) or {}
    threshold = run.get("threshold")
    if not isinstance(threshold, (int, float)):
        return {}
    cal = run.get("calibrated") or {}
    out = {"threshold": float(threshold), "target_sensitivity": run.get("target_sensitivity")}
    for key in ("sensitivity", "specificity", "ppv", "npv", "meets_who"):
        if key in cal:
            out[key] = cal[key]
    return out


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


def sidebar_clinical(
    encoding: ClinicalEncoding | None,
    prefill: dict | None = None,
) -> tuple[np.ndarray, dict[str, object], pd.DataFrame]:
    """Collect clinical inputs from the sidebar and encode them.

    The inputs offered are exactly the fields the model was trained on. An
    earlier version built a hand-rolled 24-slot vector with invented positions,
    which meant the controls shown to the user had no connection to the
    features the network reads - the encoding must come from the fitted schema
    or the values are noise.

    Args:
        encoding: The clinical schema the loaded checkpoint was trained with,
            or ``None`` when no schema is available.
        prefill: Optional values from a reference case, used as the defaults.

    Returns:
        ``(vector, raw, row)`` - the encoded features, the values for display,
        and the schema-keyed single-row frame they came from.
    """
    pf = prefill or {}

    def _num(key: str, fallback: float) -> float:
        value = pf.get(key)
        return float(value) if value is not None and pd.notna(value) else float(fallback)

    def _pick(key: str, options: list[str]) -> int:
        value = pf.get(key)
        text = str(value) if value is not None and pd.notna(value) else ""
        return options.index(text) if text in options else 0

    st.sidebar.header("Clinical information")
    case_opts = ["New", "Relapse", "Failure", "Chronic TB", "Lost to follow up", "Other", "Unknown"]
    edu_opts = ["Not Reported", "No education", "Basic school (incl. primary)",
                "Complete school (a-level, gymnasium)", "College (bachelor)", "Higher (university)"]
    emp_opts = ["Not Reported", "Employed", "Unemployed", "Self-employed", "Unofficially employed",
                "Student", "Homemaker", "Retired", "Disabled"]
    sex_opts = ["Male", "Female"]

    age = st.sidebar.slider("Age at onset", 0, 100, int(_num("age_of_onset", 42)))
    sex = st.sidebar.radio("Sex", sex_opts, index=_pick("sex", sex_opts), horizontal=True)
    bmi = st.sidebar.slider("BMI", 10.0, 45.0, float(_num("bmi", 21.5)), 0.1)
    case_def = st.sidebar.selectbox("Case definition", case_opts, index=_pick("case_definition", case_opts))
    education = st.sidebar.selectbox("Education", edu_opts, index=_pick("education", edu_opts))
    employment = st.sidebar.selectbox("Employment", emp_opts, index=_pick("employment", emp_opts))
    contacts = st.sidebar.slider("Daily contacts", 0, 30, int(_num("number_of_daily_contacts", 5)))
    children = st.sidebar.slider("Number of children", 0, 10, int(_num("number_of_children", 1)))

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
        return np.zeros(36, dtype=np.float32), raw, row
    vec, _ = encode_clinical(row, encoding)
    return np.asarray(vec, dtype=np.float32)[0], raw, row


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



def demo_case_options() -> "pd.DataFrame | None":
    """Read `demo_cases/REFERENCE.csv`, the prefill source for the sidebar.

    Returns:
        The reference table, or ``None`` when the folder has not been exported.
    """
    path = _ROOT / "demo_cases" / "REFERENCE.csv"
    if not path.is_file():
        return None
    try:
        return pd.read_csv(path)
    except Exception:  # noqa: BLE001 - a missing demo folder must not break the portal
        return None


def sidebar_genomic(encoding, prefill: dict | None = None) -> "tuple[np.ndarray | None, dict]":
    """Collect the genomic profile from dropdowns of the real fitted categories.

    Every option offered is a level the encoder was actually trained on, read
    from the saved schema rather than typed out here - an unseen category would
    silently become ``__unknown`` and quietly weaken the prediction.

    Only strain phylogeny is asked for. The per-drug resistance columns are
    excluded as leaky (docs/02 §2.2b): predicting rifampicin resistance from a
    field naming the rifampicin resistance mutation is not prediction.

    Args:
        encoding: The genomic ``ClinicalEncoding`` loaded from the checkpoint,
            or ``None`` if unavailable.
        prefill: Optional values from a demo case.

    Returns:
        ``(vector, raw)`` - the encoded features and the chosen values, or
        ``(None, {})`` when the clinician says there is no sequencing result.
    """
    st.sidebar.subheader("Genomic profile")
    st.sidebar.caption("From *M. tuberculosis* isolate sequencing, when a culture was sequenced.")

    has_genomic = st.sidebar.checkbox(
        "Sequencing result available",
        value=bool(prefill),
        help=(
            "Only about 22 % of patients have one. With this off the genomic encoder "
            "receives its learned missing-modality token and contributes exactly zero "
            "gate weight — it is not fed zeros."
        ),
    )
    if not has_genomic or encoding is None:
        return None, {}

    prefill = prefill or {}
    values: dict[str, object] = {}
    for field in ("main_lineage", "sub_lineage", "spoligotype_lineage"):
        options = [c for c in encoding.categories.get(field, []) if c != "__unknown"]
        if not options:
            continue
        default = str(prefill.get(field, "")) if prefill.get(field) is not None else ""
        index = options.index(default) if default in options else 0
        values[field] = st.sidebar.selectbox(
            field.replace("_", " ").title(), options, index=index,
            help="Lineage correlates with resistance propensity without encoding the outcome.",
        )

    median = float(encoding.medians.get("num_other_variants", 37.0))
    raw_variants = prefill.get("num_other_variants")
    default_variants = int(raw_variants) if pd.notna(raw_variants) else int(median)
    values["num_other_variants"] = st.sidebar.number_input(
        "Other variants (count)", min_value=0, max_value=5000,
        value=default_variants, step=1,
        help=f"Non-resistance-conferring variants. Corpus median {median:.0f}.",
    )

    vector, _ = encode_genomic(pd.DataFrame([values]), encoding)
    return np.asarray(vector, dtype=np.float32), values


MODALITY_LABEL = {
    "cxr": "Chest radiograph",
    "ct": "CT thorax",
    "clinical": "Clinical findings",
    "genomic": "Sequencing",
}


def _contribution_rows(weights: dict) -> str:
    """Render per-modality contributions as a report table rather than a chart.

    A two-bar chart with a floating baseline reads as a graph of nothing. These
    are shares of one weighting that sums to 1, so they belong in a table as
    percentages, where "0.0 %" for an absent modality is legible as the exact
    zero it is.

    Args:
        weights: Modality name to weight, as returned on the evidence.

    Returns:
        A markdown table.
    """
    lines = ["| Input | Weight | |", "|---|---:|---|"]
    for name, weight in sorted(weights.items(), key=lambda kv: -kv[1]):
        label = MODALITY_LABEL.get(name, name)
        bar = "\u2588" * int(round(weight * 24)) or "\u00b7"
        note = " *(not supplied)*" if weight == 0.0 else ""
        lines.append(f"| {label}{note} | {weight:.1%} | `{bar}` |")
    return "\n".join(lines)


def _render_results(evidence, role: str, cxr_image, ct_volume, truth: dict | None,
                    op: dict | None = None, model_label: str = "") -> None:
    """Render the screening report for one patient.

    Laid out as a report rather than a dashboard: the call first, then the
    numbers behind it, then the recommendation, with the model internals in a
    panel a clinician can ignore and an engineer can open.

    Args:
        evidence: Output of ``collect_evidence``.
        role: Doctor / Patient / Both.
        cxr_image: The 224x224 array that was scored, for the Grad-CAM overlay.
        ct_volume: The CT cube, or ``None``.
        truth: Optional ground truth to display, for demonstration cases.
        op: Operating point from :func:`operating_point`, or ``None``.
        model_label: Which checkpoint produced this, for the audit line.
    """
    doctor = explain_for_doctor(evidence)
    patient = explain_for_patient(evidence)

    op = op or {}
    threshold = op.get("threshold")
    positive = evidence.tb_prob >= threshold if threshold is not None else None

    if role in ("Doctor", "Both"):
        st.subheader("Screening report")

        # ---- the call ---------------------------------------------------- #
        if positive is None:
            st.warning(
                "**RESULT WITHHELD** — this model records no calibrated decision "
                "threshold, so a probability cannot be turned into a screening call."
            )
        elif positive:
            st.error(
                "### \u25cf TB SUSPECTED \u2014 refer for bacteriological confirmation\n"
                "Radiographic features consistent with pulmonary tuberculosis. "
                "This is a **triage result, not a diagnosis.**"
            )
        else:
            st.success(
                "### \u25cb NO RADIOGRAPHIC EVIDENCE OF TB ON THIS SCREEN\n"
                "Below the screening threshold. Manage on clinical grounds; a negative "
                "screen does **not** exclude tuberculosis."
            )

        # ---- the numbers behind it ---------------------------------------- #
        left, right = st.columns([3, 2])
        with left:
            st.markdown("**Result detail**")
            rows = [
                "| | |", "|---|---|",
                f"| Probability of pulmonary TB | **{evidence.tb_prob:.1%}** |",
            ]
            if threshold is not None:
                rows.append(f"| Screening threshold | {threshold:.1%} |")
                rows.append(
                    f"| Call at this threshold | **{'Positive' if positive else 'Negative'}** |"
                )
            rows.append(
                f"| Model uncertainty (SD, 20 passes) | \u00b1{evidence.tb_uncertainty:.3f} |"
            )
            rows.append("| Inputs read by this result | Imaging only \u2014 radiograph and CT |")
            st.markdown("\n".join(rows))
            st.caption(
                "The tuberculosis result is computed from imaging alone. Clinical and "
                "sequencing data are withheld from it by construction, so they cannot "
                "influence this number."
            )
        with right:
            if op.get("sensitivity") is not None:
                st.markdown("**Measured performance at this threshold**")
                perf = [
                    "| | |", "|---|---:|",
                    f"| Sensitivity | {op['sensitivity']:.1%} |",
                    f"| Specificity | {op['specificity']:.1%} |",
                ]
                if isinstance(op.get("ppv"), float) and op["ppv"] == op["ppv"]:
                    perf.append(f"| PPV | {op['ppv']:.1%} |")
                if isinstance(op.get("npv"), float) and op["npv"] == op["npv"]:
                    perf.append(f"| NPV | {op['npv']:.1%} |")
                st.markdown("\n".join(perf))
                if op.get("meets_who") is True:
                    st.success(
                        "Meets the WHO triage-test target "
                        "(\u2265 90 % sensitivity, \u2265 70 % specificity)."
                    )
                elif op.get("meets_who") is False:
                    st.error(
                        "**Does not meet the WHO triage-test target.** Measured on an "
                        "entirely unseen site, this model's sensitivity falls to "
                        f"{op['sensitivity']:.1%}. Not fit for screening use as it stands; "
                        "shown here because the project reports what it measured."
                    )
                st.caption("Measured on the held-out test set, not on this patient.")

        # ---- recommendation ------------------------------------------------ #
        st.markdown("**Recommendation**")
        if positive:
            st.markdown(
                "- Send sputum for **Xpert MTB/RIF Ultra**, the confirmatory test.\n"
                "- Treat the imaging result as a prompt to test, never as grounds to "
                "start treatment.\n"
                "- Record this screen in the patient's notes with the threshold above."
            )
        elif positive is False:
            st.markdown(
                "- No immediate action indicated by this screen.\n"
                "- Investigate on clinical grounds regardless if symptoms persist: a "
                "screening test set for high sensitivity still misses cases, and "
                "extrapulmonary TB is invisible on a chest film."
            )

        for caveat in doctor["caveats"]:
            st.warning(caveat)

        st.divider()

        # ---- drug resistance ---------------------------------------------- #
        st.markdown("#### Drug-resistance assessment")
        if evidence.resistance_prob is None:
            st.info(
                "Not assessed. This assessment requires a CT or a sequencing result; "
                "neither was supplied."
            )
        else:
            behind = [m for m, w in evidence.resistance_gate.items() if w > 0.0]
            rleft, rright = st.columns([3, 2])
            with rleft:
                verdict = (
                    "Suggestive of MDR/XDR" if evidence.resistance_prob >= 0.5
                    else "Suggestive of drug-sensitive disease"
                )
                st.markdown(
                    f"| | |\n|---|---|\n"
                    f"| Probability MDR/XDR | **{evidence.resistance_prob:.1%}** |\n"
                    f"| Interpretation | {verdict} |\n"
                    f"| Inputs read | {len(behind)} of 4 |"
                )
            with rright:
                st.markdown("**Contribution to this assessment**")
                st.markdown(_contribution_rows(evidence.resistance_gate))
            if "genomic" not in behind:
                st.warning(
                    "**No sequencing result supplied, so the sequencing weight is exactly "
                    "0.0 % and this assessment is weak.** Sequencing is the single largest "
                    "driver of resistance prediction. Indicative only \u2014 do not act on it. "
                    "Phenotypic drug-susceptibility testing remains the reference standard."
                )
            else:
                st.caption(
                    "Phenotypic drug-susceptibility testing remains the reference "
                    "standard. This is a prioritisation aid."
                )
            if doctor["resistance_drivers"]:
                with st.expander("Clinical factors behind the resistance assessment"):
                    st.dataframe(doctor["resistance_drivers"], use_container_width=True)
                    st.caption(
                        "These explain the resistance assessment only. The tuberculosis "
                        "result cannot read clinical features at all."
                    )

        # ---- imaging ------------------------------------------------------- #
        images, captions = [], []
        if cxr_image is not None:
            if evidence.cxr_cam is not None:
                images.append(overlay_cam(cxr_image, evidence.cxr_cam))
                captions.append("Radiograph \u00b7 regions driving the result")
            else:
                images.append(np.clip(cxr_image, 0, 1))
                captions.append("Radiograph")
        if ct_volume is not None:
            picks = [i for i, _ in (evidence.ct_slices or [])][:2]
            if not picks:
                picks = [ct_volume.shape[0] // 2]
            for i in picks:
                images.append(np.clip(ct_volume[i], 0, 1))
                captions.append(f"CT \u00b7 axial slice {i}")
        if images:
            st.divider()
            st.markdown("#### Imaging")
            st.image(images, caption=captions, clamp=True, width=260)
            if evidence.cxr_cam is not None:
                st.caption(
                    "The overlay marks what the model weighted, which is not the same as "
                    "a radiological finding. Confirm the highlighted region corresponds "
                    "to lung parenchyma before giving the result any weight."
                )

        if truth:
            st.info(
                f"**Demonstration case \u2014 known answer.** TB: {truth.get('tb')} \u00b7 "
                f"Resistance: {truth.get('resistance')} \u00b7 split: {truth.get('split')}"
            )

        # ---- the engineering, folded away ---------------------------------- #
        with st.expander("Technical detail"):
            if model_label:
                st.markdown(f"**Model:** `{model_label}`")
            st.markdown("**Weighting of inputs for the tuberculosis result**")
            st.markdown(_contribution_rows(evidence.gate))
            spread = (
                max(evidence.gate.values()) - min(evidence.gate.values())
                if evidence.gate else 0.0
            )
            if len(evidence.gate) > 1 and spread < 0.05:
                st.caption(
                    "Near-uniform, and expected rather than a fault: only 2.3 % of "
                    "patients in training had a CT, so this gate rarely saw a case with "
                    "both present. Masking remains exact \u2014 with CT absent it returns "
                    "100 % / 0 %. See docs/04 \u00a74.1b."
                )
            st.caption(
                "The tuberculosis head reads chest radiograph and CT only; clinical and "
                "sequencing inputs are structurally excluded from it and verified so by "
                "scripts/verify_guarantees.py. See docs/02 \u00a72.2."
            )

    if role in ("Patient", "Both"):
        st.divider()
        st.subheader("For the patient")
        st.markdown(f"### {patient['summary']}")
        st.write(patient.get("next_step", ""))
        st.caption(
            "No percentage is shown here deliberately. A probability a person cannot "
            "place in context does not inform them, it frightens them."
        )


def main() -> None:
    """Render the portal: one page that adapts to whatever data is supplied."""
    st.set_page_config(page_title="TB Screening Portal", layout="wide", page_icon="\u2695")
    st.title("Tuberculosis Screening Portal")
    st.caption(
        "Computer-aided triage for pulmonary tuberculosis \u00b7 chest radiograph, CT, "
        "clinical and sequencing inputs"
    )
    st.warning(
        "**Research system. Not a medical device and not for clinical use.** Results are "
        "a triage aid only and do not constitute a diagnosis. Bacteriological "
        "confirmation is required in every case.",
        icon="\u26a0",
    )

    from app.multimodal_case import load_ct_upload, pick_model

    # ---------------- sidebar: demo prefill, then patient data -------------- #
    demo = demo_case_options()
    prefill: dict = {}
    truth: dict | None = None
    # Only the four-modality cases carry clinical and genomic values, so only
    # those can prefill the sidebar. The CXR-only cases are plain uploads.
    if demo is not None and "main_lineage" in demo.columns:
        demo = demo[demo["main_lineage"].notna()].reset_index(drop=True)
    if demo is not None and len(demo):
        st.sidebar.header("Demonstration")
        labels = ["— enter data manually —"] + [
            f"{r.case} ({r.truth_resistance})" for r in demo.itertuples()
        ]
        choice = st.sidebar.selectbox(
            "Pre-fill from a reference case", list(range(len(labels))),
            format_func=lambda i: labels[i], index=0,
            help="Fills the clinical and genomic fields with a real patient's values. "
                 "Upload that case's CXR and CT files from demo_cases/ to match.",
        )
        if choice > 0:
            row = demo.iloc[choice - 1]
            prefill = row.to_dict()
            truth = {
                "tb": str(row.truth_tb),
                "resistance": str(row.truth_resistance),
                "split": str(row.get("split", "unknown")),
            }
            files = f"**{row.cxr_file}**"
            if str(row.get("ct_file", "")).strip():
                files += f" and **{row.ct_file}**"
            st.sidebar.success(f"Upload {files} from `demo_cases/`.")
        st.sidebar.divider()

    role = st.sidebar.radio("View as", ["Doctor", "Patient", "Both"], index=2)
    st.sidebar.divider()

    # ---------------- model: chosen automatically --------------------------- #
    available = find_checkpoints(_ROOT / "results")
    if not available:
        st.error("No trained checkpoint found under `results/`. Train a model first.")
        return

    # A genomic profile constrains which checkpoints can serve this patient, so
    # the schema is read before the sidebar is drawn.
    probe_encoding = None
    probe_clinical = None
    for entry in available:
        run_dir = Path(entry["path"]).parent
        candidate = run_dir / "genomic_encoding.json"
        if candidate.is_file():
            enc = load_encoding(candidate)
            if len(enc.columns) >= 10:
                probe_encoding = enc
                clinical_json = run_dir / "clinical_encoding.json"
                if clinical_json.is_file():
                    probe_clinical = load_encoding(clinical_json)
                break
    if probe_clinical is None:
        for entry in available:
            clinical_json = Path(entry["path"]).parent / "clinical_encoding.json"
            if clinical_json.is_file():
                probe_clinical = load_encoding(clinical_json)
                break

    clinical_vec, clinical_raw, clinical_row = sidebar_clinical(probe_clinical, prefill or None)
    genomic_vec, genomic_raw = sidebar_genomic(probe_encoding, prefill or None)

    # ---------------- inputs ------------------------------------------------ #
    st.subheader("Patient imaging")
    c1, c2 = st.columns(2)
    with c1:
        up_cxr = st.file_uploader(
            "Chest X-ray  ·  required",
            type=["dcm", "dicom", "png", "jpg", "jpeg", ""],
        )
    with c2:
        up_ct = st.file_uploader(
            "CT scan  ·  optional",
            type=["npy", "nii", "gz", "mha", "mhd", "zip"],
            help="A .npy volume from the cache, a NIfTI/MetaImage file, or a .zip of DICOM "
                 "slices. Only 2.3 % of patients have one, so the model is built to work "
                 "without it.",
        )

    if up_cxr is None:
        st.info(
            "Upload a chest X-ray to begin. Clinical details and any sequencing result are "
            "entered in the sidebar; a CT scan is optional. The page adapts to whichever "
            "data you provide — nothing needs to be switched on."
        )
        st.markdown(
            """
            **How a case is processed**

            1. **Quality gate** — brightness, contrast, sharpness, noise and clipping are
               scored before any prediction. A poor film is rejected and re-acquisition
               requested rather than scored unreliably.
            2. **Per-modality encoders** — whichever modalities are present are encoded into
               a shared 128-dimensional space.
            3. **Missing-modality-aware fusion** — a gate weights each modality per patient;
               absent ones receive exactly zero weight and a learned missing token.
            4. **Two heads** — tuberculosis from imaging; drug resistance from all four.
            5. **Role-adaptive explanation** — the same evidence, worded for a clinician or
               for the patient.
            """
        )
        return

    index, reason = pick_model(
        available, needs_genomic=genomic_vec is not None,
        genomic_width=len(probe_encoding.columns) if probe_encoding is not None else 24,
        needs_ct=up_ct is not None,
    )
    entry = available[index]
    model, device, status, encoding = load_model(str(entry["path"]))

    with st.expander(f"Model: **{entry['label']}** · AUC {entry['auc']:.3f} — chosen automatically", expanded=False):
        st.write(reason)
        st.caption(
            "A within-source model is the most accurate (AUC 0.918) but its collection "
            "holds neither sequenced patients nor CT, so its genomic and CT branches "
            "never received a gradient and it cannot serve a patient who has either. A "
            "cross-site model scores lower yet was trained with both. The portal picks "
            "on that basis rather than asking you to."
        )
        if status.startswith("NO TRAINED"):
            st.error(status)

    # Re-encode against the chosen checkpoint's own schema: the sidebar was
    # drawn before the model was picked, and the two schemas can differ in width.
    if encoding is not None:
        clinical_vec = np.asarray(
            encode_clinical(clinical_row, encoding)[0], dtype=np.float32
        ).reshape(-1)

    tmp = _ROOT / "data" / "interim" / "_upload"
    tmp.mkdir(parents=True, exist_ok=True)
    cxr_path = tmp / (up_cxr.name or "upload.dcm")
    cxr_path.write_bytes(up_cxr.getbuffer())

    try:
        loaded = load_cxr(cxr_path)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not read that X-ray: {exc}")
        return

    report = assess(loaded.pixels)
    image = preprocess(loaded.pixels)

    ct_volume = None
    if up_ct is not None:
        ct_path = tmp / (up_ct.name or "upload.npy")
        ct_path.write_bytes(up_ct.getbuffer())
        try:
            ct_volume = load_ct_upload(ct_path)
        except Exception as exc:  # noqa: BLE001
            st.warning(f"CT not used — {exc}")

    # ---------------- quality gate ------------------------------------------ #
    st.subheader("Image quality assurance")
    left, right = st.columns([1, 1])
    with left:
        st.image(
            image,
            caption=f"{loaded.modality or 'image'} · {loaded.photometric or 'n/a'}",
            clamp=True, width=320,
        )
    with right:
        verdict = report.verdict.value
        headline = {
            "accept": "**PASSED** — image is of diagnostic quality.",
            "flag": "**PASSED WITH RESERVATION** — interpret the result with caution.",
            "reject": "**FAILED** — image is not of diagnostic quality.",
        }[verdict]
        {"accept": st.success, "flag": st.warning, "reject": st.error}[verdict](headline)
        st.markdown(
            "| Measure | Value |\n|---|---:|\n"
            f"| Brightness | {report.brightness:.3f} |\n"
            f"| Contrast | {report.contrast:.3f} |\n"
            f"| Sharpness | {report.sharpness:.3f} |\n"
            f"| Noise | {report.noise:.4f} |\n"
            f"| Clipped pixels | {report.saturation:.1%} |"
        )
        for why in report.reasons:
            st.write("\u2022 " + why)

    if report.verdict.value == "reject":
        st.error(
            "### \u26d4 NO RESULT ISSUED\n"
            "The image failed quality assurance, so it has **not** been scored. "
            "Scoring a film of this quality would produce a number the system cannot "
            "stand behind. Please re-acquire the radiograph and resubmit."
        )
        return

    # ---------------- what is actually present ------------------------------ #
    present = {
        "cxr": True,
        "ct": ct_volume is not None,
        "clinical": True,
        "genomic": genomic_vec is not None,
    }
    st.markdown(
        "**Study contents:** "
        + " \u00b7 ".join(
            ("\u2713 " if v else "\u2014 ") + MODALITY_LABEL.get(k, k)
            for k, v in present.items()
        )
    )

    st.divider()
    with st.spinner("Running the multimodal model…"):
        cxr_t = torch.from_numpy(image).unsqueeze(0).unsqueeze(0).to(device)
        ct_t = (
            torch.from_numpy(np.asarray(ct_volume, dtype=np.float32)).unsqueeze(0).unsqueeze(0).to(device)
            if ct_volume is not None else None
        )
        clin_t = torch.from_numpy(clinical_vec).reshape(1, -1).to(device)
        gen_t = (
            torch.from_numpy(genomic_vec).reshape(1, -1).to(device)
            if genomic_vec is not None else None
        )
        mask = torch.tensor(
            [[1.0, 1.0 if present["ct"] else 0.0, 1.0, 1.0 if present["genomic"] else 0.0]],
            device=device,
        )
        names = list(encoding.columns) if encoding is not None else [
            f"clinical_{i}" for i in range(clin_t.shape[1])
        ]
        evidence = collect_evidence(
            model, cxr=cxr_t, ct=ct_t, clinical=clin_t, genomic=gen_t, mask=mask,
            feature_names=names,
            background=torch.zeros(16, clin_t.shape[1], device=device),
            quality=report.verdict.value, quality_reasons=report.reasons, mc_passes=20,
        )

    _render_results(
        evidence, role, image, ct_volume, truth,
        op=operating_point(entry), model_label=str(entry["label"]),
    )


if __name__ == "__main__":
    main()
