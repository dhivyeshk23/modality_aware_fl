"""Draw the system architecture diagram for the paper and the presentation.

Landscape, sized for a 16:9 slide. Every number printed on the diagram is one
measured in this project rather than rounded for effect: parameter counts come
from the model, cohort counts from the patient manifest, and the federated
schedule and outcomes from the run summaries under results/.

Outputs PNG at 300 dpi for slides, plus SVG and PDF for scaling and print.

Usage:
    python paper/make_architecture.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / "figures"

# Canvas is 160 x 100 user units on a 22 x 12.4 inch page, so one x-unit is
# 9.9 pt and one y-unit is 8.9 pt. Every size below is tuned against that.
W, H = 160.0, 100.0
TITLE_GAP = 3.0     # top edge -> first body line
LINE = 1.6          # body line pitch
PAD_BOTTOM = 1.0

INK = "#16202B"
MUTE = "#5B6B7B"
PAPER = "#FFFFFF"
BAND = "#F3F5F8"
STAGE = {
    "data": "#2E6E8E",
    "prep": "#3F7A5B",
    "fed": "#9A6327",
    "model": "#3B4B8C",
    "xai": "#7A3F69",
}
ALERT = "#B23A48"
OKAY = "#2F7A4F"

_have = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams["font.family"] = [f for f in ("DejaVu Sans", "Segoe UI", "Arial")
                               if f in _have] or ["sans-serif"]


def tint(hex_colour: str, amount: float) -> tuple[float, float, float]:
    """Blend a colour toward white.

    Args:
        hex_colour: Base colour as ``#rrggbb``.
        amount: 0 returns the colour unchanged, 1 returns white.

    Returns:
        An RGB triple with components in [0, 1].
    """
    r, g, b = (int(hex_colour[i:i + 2], 16) / 255 for i in (1, 3, 5))
    return tuple(c + (1.0 - c) * amount for c in (r, g, b))


def box_height(n_lines: int) -> float:
    """Height a panel needs to hold `n_lines` body lines under its heading."""
    return TITLE_GAP + max(n_lines, 1) * LINE + PAD_BOTTOM


def box(ax, x, top, w, *, title, lines=(), colour=INK, fill=0.90,
        title_size=11.0, body_size=9.0, lw=1.4, dashed=False, height=None,
        centre_body=False):
    """Draw one rounded panel anchored by its TOP edge.

    Anchoring by the top lets panels stack downward without every height
    having to be known in advance.

    Returns:
        ``(x, bottom, w, height)`` so callers can hang arrows off the panel.
    """
    h = box_height(len(lines)) if height is None else height
    y = top - h
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0,rounding_size=0.45",
        linewidth=lw, edgecolor=colour, facecolor=tint(colour, fill),
        linestyle=(0, (4, 2)) if dashed else "-", zorder=2))
    ax.text(x + w / 2, top - 0.85, title, ha="center", va="top",
            fontsize=title_size, fontweight="bold", color=colour, zorder=3)
    for i, line in enumerate(lines):
        if centre_body:
            ax.text(x + w / 2, top - TITLE_GAP - i * LINE, line, ha="center",
                    va="top", fontsize=body_size, color=INK, zorder=3)
        else:
            ax.text(x + 0.75, top - TITLE_GAP - i * LINE, line, ha="left",
                    va="top", fontsize=body_size, color=INK, zorder=3)
    return x, y, w, h


def arrow(ax, p0, p1, colour=MUTE, lw=1.6, rad=0.0, ls="-", z=5, scale=13):
    """Draw a connector between two points."""
    ax.add_patch(FancyArrowPatch(
        p0, p1, arrowstyle="-|>", mutation_scale=scale, linewidth=lw,
        color=colour, linestyle=ls, zorder=z,
        connectionstyle=f"arc3,rad={rad}", shrinkA=1, shrinkB=1))


def band(ax, x, w, label, colour):
    """Draw one stage's background band, rule and heading."""
    ax.add_patch(Rectangle((x, 9.6), w, 80.9, facecolor=BAND,
                           edgecolor="none", zorder=0))
    ax.add_patch(Rectangle((x, 90.0), w, 0.45, facecolor=colour,
                           edgecolor="none", zorder=3))
    ax.text(x + w / 2, 90.9, label, ha="center", va="bottom", fontsize=12.5,
            fontweight="bold", color=colour, zorder=3)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(22, 12.4))
    fig.patch.set_facecolor(PAPER)
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    ax.text(1.0, 98.4, "Heterogeneous Multimodal Federated Learning for "
            "Explainable, Resource-Aware Tuberculosis Screening",
            fontsize=19.5, fontweight="bold", color=INK, va="top")
    ax.text(1.0, 95.0, "Chest radiograph · CT · clinical · genomic    |    "
            "9,593 patients across 4 collections    |    11,418,970 parameters"
            "    |    site-level cross-validation with a within-source control",
            fontsize=10.5, color=MUTE, va="top")

    for x, w, label, key in [
            (1.0, 26.0, "1 · DATA", "data"),
            (31.0, 26.0, "2 · PREPROCESSING", "prep"),
            (61.0, 23.0, "3 · FEDERATION", "fed"),
            (87.0, 43.0, "4 · MODEL", "model"),
            (132.0, 27.0, "5 · EXPLANATION & OUTPUT", "xai")]:
        band(ax, x, w, label, STAGE[key])

    # ------------------------------------------------------------- 1 · data
    c = STAGE["data"]
    box(ax, 2.5, 88.0, 23.0, colour=c, title="TB Portals   n = 4,593", lines=[
        "All four modalities. 100 % TB-positive.",
        "CXR 4,593 · CT 221 · clinical 4,593",
        "genomic 2,102 · resistance labels",
        "11 countries → the federated clients",
        "Not redistributable (NIAID DUA)"])
    box(ax, 2.5, 70.5, 23.0, colour=c, title="tbdb   n = 4,200", lines=[
        "CXR only.  3,500 TB−  /  700 TB+",
        "TB images from NLM, normals from RSNA",
        "— reported separately and labelled",
        "inflated (provenance carries the label)"])
    box(ax, 2.5, 54.5, 23.0, colour=c, dashed=True,
        title="Shenzhen   n = 662", lines=[
        "CXR only.  326 TB−  /  336 TB+",
        "One hospital, one scanner, both classes",
        "→ provenance carries no label signal"])
    box(ax, 2.5, 40.0, 23.0, colour=c, dashed=True,
        title="Montgomery   n = 138", lines=[
        "CXR only.  80 TB−  /  58 TB+",
        "138 radiologist lung masks available",
        "(not used in training)"])
    ax.text(14.0, 26.2, "dashed = held out entirely, one fold each",
            ha="center", fontsize=8.6, color=ALERT, style="italic", zorder=3)
    box(ax, 2.5, 24.5, 23.0, colour=c, fill=0.80,
        title="Patient-level manifest", lines=[
        "9,593 rows · 5,687 TB+ / 3,906 TB−",
        "CXR 100 %  ·  CT 2.3 %",
        "clinical 56.2 %  ·  genomic 21.9 %",
        "CT and genomic exist for ONE collection,",
        "and every one of those patients is TB+"])

    # rail carrying every cohort into preprocessing
    ax.plot([29.0, 29.0], [15.5, 83.0], color=c, lw=2.0, zorder=4)
    for y in (82.0, 65.0, 48.5, 34.5, 18.5):
        arrow(ax, (25.7, y), (28.9, y), colour=c, lw=1.3)
    ax.text(29.0, 84.0, "all\ncohorts", ha="center", va="bottom", fontsize=8.0,
            color=c, zorder=4)

    # ----------------------------------------------------- 2 · preprocessing
    c = STAGE["prep"]
    cxr = box(ax, 32.5, 88.0, 23.0, colour=c, title="Chest radiograph", lines=[
        "DICOM or PNG → MONOCHROME1 inverted",
        "CLAHE contrast equalisation",
        "resize 224 × 224, scale to [0, 1]",
        "augmentation: flip, rotate, random crop"])
    gate = box(ax, 32.5, 71.5, 23.0, colour=ALERT, fill=0.88,
               title="IMAGE QUALITY GATE", lines=[
        "Five axes scored at 512 px long side:",
        "brightness · contrast · sharpness",
        "noise · clipped pixels",
        "→ accept  /  flag  /  REJECT",
        "A rejected image is NOT scored. The",
        "portal requests re-acquisition instead."])
    ct = box(ax, 32.5, 51.0, 23.0, colour=c, title="CT volume", lines=[
        "Lung window [−1000, 400] HU",
        "scale to [0, 1], resample to 64³",
        "Upload accepts .npy / NIfTI / DICOM zip",
        "(zip entries with .. or / are refused)",
        "Present for TB Portals patients only"])
    clin = box(ax, 32.5, 34.5, 23.0, colour=c,
               title="Clinical   →   36 features", lines=[
        "8 source fields: age, BMI, children,",
        "contacts, sex, case definition,",
        "education, employment",
        "Present for TB Portals patients only"])
    gen = box(ax, 32.5, 21.5, 23.0, colour=c,
              title="Genomic   →   24 features", lines=[
        "main lineage · sub-lineage",
        "spoligotype · variant count",
        "Per-drug resistance columns are",
        "EXCLUDED as leaky (20 columns dropped)",
        "Present for TB Portals patients only"])
    for b, y in ((cxr, 82.0), (ct, 48.5), (clin, 34.5 - 4.6), (gen, 18.5)):
        arrow(ax, (29.1, y), (32.4, y), colour=STAGE["data"], lw=1.3)
    arrow(ax, (44.0, cxr[1]), (44.0, 71.6), colour=ALERT, lw=1.8)

    # ------------------------------------------------------- 3 · federation
    c = STAGE["fed"]
    box(ax, 62.5, 88.0, 20.0, colour=c, title="10 clients", lines=[
        "Natural non-IID split by country:",
        "tbdb 4,200 · Ukraine 2,033",
        "Georgia 1,181 · Kazakhstan 569",
        "Belarus 322 · Kyrgyzstan 198",
        "Romania 141 · smaller sites → 'other'",
        "CT exists in 2 countries only.",
        "Resistance prevalence 0–66 % by site."])
    box(ax, 62.5, 69.5, 20.0, colour=c, title="Local training", lines=[
        "2 local epochs per round, batch 24",
        "minimum client size 60 patients",
        "Raw patient data never leaves its",
        "client — only weights are exchanged"])
    box(ax, 62.5, 54.0, 20.0, colour=c, fill=0.84, title="AGGREGATION", lines=[
        "Modality-aware (proposed):",
        "   θg = Σi wi(g)·θg⁽ⁱ⁾ / Σi wi(g)",
        "   wi(g) = 0 when client i lacks g",
        "   an absent encoder is carried forward",
        "FedAvg (ablation):",
        "   θg = Σi ni·θg⁽ⁱ⁾ / Σi ni",
        "Shared parameters (gates, heads,",
        "missing tokens) are averaged over all",
        "clients under both rules."])
    box(ax, 62.5, 29.5, 20.0, colour=c, title="Schedule & cost", lines=[
        "15 rounds × 2 local epochs",
        "   (a 30 × 1 arm was also measured)",
        "Upload 5.19 GB total",
        "   (30 × 1 costs 10.37 GB)",
        "34.6 MB per client per round",
        "RTX 3050 6 GB · 16–21 min per run"])
    for y in (69.6, 54.1, 29.6):
        arrow(ax, (72.5, y + 0.1), (72.5, y - 1.9), colour=c)

    # --------------------------------------------------------- band bridges
    arrow(ax, (55.7, 49.0), (60.8, 49.0), colour=STAGE["prep"], lw=2.6, scale=18)
    ax.text(58.2, 50.2, "tensors", ha="center", fontsize=8.0, color=STAGE["prep"])
    arrow(ax, (82.7, 49.0), (86.8, 49.0), colour=c, lw=2.6, scale=18)
    ax.text(84.8, 50.2, "global\nmodel", ha="center", va="bottom", fontsize=8.0,
            color=c)

    # ------------------------------------------------------------ 4 · model
    c = STAGE["model"]
    encoders = [
        (88.5, "CXR", ["ResNet-18", "ImageNet init", "1 ch · 224²",
                       "11,236,032 par."]),
        (98.8, "CT", ["3-D conv trunk", "64³ volume", "", "78,224 par."]),
        (109.1, "CLINICAL", ["MLP", "36 → 128", "", "10,944 par."]),
        (119.4, "GENOMIC", ["MLP", "24 → 128", "", "10,176 par."]),
    ]
    for x, name, body in encoders:
        box(ax, x, 88.0, 9.0, colour=c, title=name, lines=body,
            title_size=10.5, body_size=8.2, centre_body=True)
        arrow(ax, (x + 4.5, 77.6), (x + 4.5, 73.0), colour=c)

    ax.add_patch(FancyBboxPatch((88.5, 66.6), 39.9, 5.8,
                                boxstyle="round,pad=0,rounding_size=0.45",
                                linewidth=1.4, edgecolor=c,
                                facecolor=tint(c, 0.80), zorder=2))
    ax.text(108.4, 70.6, "Shared 128-dimensional embedding space",
            ha="center", va="top", fontsize=10.2, fontweight="bold",
            color=c, zorder=3)
    ax.text(108.4, 68.5, "an absent modality → its learned MISSING TOKEN, "
            "so the tensor shape never changes",
            ha="center", va="top", fontsize=8.6, color=INK, zorder=3)

    tb_gate = box(ax, 88.5, 61.0, 19.4, colour=OKAY, fill=0.88,
                  title="TB GATE", lines=[
        "Reads CXR and CT ONLY.  16,706 par.",
        "g = softmax over PRESENT modalities",
        "z = Σ gm · em",
        "An absent modality receives weight",
        "exactly 0.000, verified under every",
        "presence mask.",
        "Clinical + genomic: WIRED OUT."])
    all_gate = box(ax, 109.0, 61.0, 19.4, colour=c, fill=0.88,
                   title="ALL-MODALITY GATE", lines=[
        "Reads all four.  33,348 par.",
        "Conditioned on the embeddings AND",
        "on the presence mask, so it can learn",
        "'CT absent → lean on CXR' instead of",
        "one fixed weighting.",
        "Measured genomic weight: 0.420.",
        ""])
    arrow(ax, (94.0, 66.5), (94.0, 61.1), colour=OKAY, lw=2.0)
    arrow(ax, (102.5, 66.5), (102.5, 61.1), colour=OKAY, lw=2.0)
    ax.text(98.2, 63.9, "cxr · ct", ha="center", fontsize=8.0, color=OKAY)
    for x in (113.0, 124.0):
        arrow(ax, (x, 66.5), (x, 61.1), colour=c, lw=2.0)
    ax.text(118.5, 63.9, "all four", ha="center", fontsize=8.0, color=c)

    tb_head = box(ax, 88.5, 42.0, 19.4, colour=OKAY, fill=0.86,
                  title="TB HEAD", lines=[
        "Input: imaging only",
        "16,770 par. → (n, 2) logits",
        "p(TB) = softmax(·)[:, 1]",
        "Per-run calibrated threshold",
        "(0.039 within-source, not 0.5)"])
    res_head = box(ax, 109.0, 42.0, 19.4, colour=c, fill=0.86,
                   title="RESISTANCE HEAD", lines=[
        "Input: all four modalities",
        "16,770 par. → (n, 2) logits",
        "p(MDR/XDR) = softmax(·)[:, 1]",
        "Genomics is the largest driver",
        "after the radiograph"])
    arrow(ax, (98.2, tb_gate[1]), (98.2, 42.1), colour=OKAY, lw=2.0)
    arrow(ax, (118.7, all_gate[1]), (118.7, 42.1), colour=c, lw=2.0)

    ax.add_patch(FancyBboxPatch((88.5, 15.3), 39.9, 11.7,
                                boxstyle="round,pad=0,rounding_size=0.45",
                                linewidth=1.8, edgecolor=ALERT,
                                facecolor=tint(ALERT, 0.90), zorder=2))
    ax.text(108.4, 26.2, "STRUCTURAL GUARANTEE — not a trained preference",
            ha="center", va="top", fontsize=10.5, fontweight="bold",
            color=ALERT, zorder=3)
    for i, line in enumerate([
            "Clinical and genomic features are wired out of the TB head. Genomics exists only for",
            "TB-positive patients, and the clinical fields leak through their own missingness —",
            "the presence pattern alone predicts TB at AUC 1.000. Scrambling either feature set",
            "100× moves the TB logits by exactly 0.0: a property of the wiring, not of training."]):
        ax.text(108.4, 23.3 - i * 1.55, line, ha="center", va="top",
                fontsize=8.3, color=INK, zorder=3)
    arrow(ax, (98.2, 27.1), (98.2, 29.3), colour=ALERT, lw=1.6)

    # ---------------------------------------------- 5 · explanation & output
    c = STAGE["xai"]
    box(ax, 133.5, 88.0, 24.0, colour=c, title="Post-hoc explanation", lines=[
        "Grad-CAM, CXR — ResNet layer4[-1]:",
        "   gradient-weighted activations → 224²",
        "Grad-CAM, CT — last Conv3d, collapsed",
        "   to per-slice scores → top-k slices",
        "Gradient × (input − baseline) — signed",
        "   per-feature contributions. NOT SHAP,",
        "   and taken against the RESISTANCE head,",
        "   since the TB head cannot read those",
        "   features at all."])
    box(ax, 133.5, 65.5, 24.0, colour=c, fill=0.84,
        title="Intrinsic explanation", lines=[
        "Gate weights are read straight off the",
        "forward pass. They are part of how the",
        "model decides, not an estimate of it.",
        "An absent input reads exactly 0.0 %."])
    box(ax, 133.5, 50.0, 24.0, colour=c, title="Uncertainty", lines=[
        "MC-Dropout: 20 stochastic passes with",
        "dropout forced on. The reported ± is the",
        "standard deviation of the positive-class",
        "probability across those passes."])
    box(ax, 133.5, 34.5, 11.5, colour=OKAY, fill=0.88, title="Clinician view",
        title_size=10.0, body_size=8.2, lines=[
        "Probability ± SD",
        "Threshold in use",
        "Sensitivity /",
        "   specificity",
        "Grad-CAM overlay",
        "Input weights",
        "Recommendation"])
    box(ax, 146.0, 34.5, 11.5, colour=c, fill=0.88, title="Patient view",
        title_size=10.0, body_size=8.2, lines=[
        "Plain sentence",
        "Risk band",
        "Next step",
        "",
        "NO probability —",
        "a bare number",
        "without context",
        "alarms"])
    arrow(ax, (128.6, 49.0), (133.3, 49.0), colour=STAGE["model"], lw=2.6,
          scale=18)
    ax.text(131.0, 50.2, "logits", ha="center", fontsize=8.0,
            color=STAGE["model"])
    arrow(ax, (139.3, 50.0 - 10.4), (139.3, 34.6), colour=c)
    arrow(ax, (151.8, 50.0 - 10.4), (151.8, 34.6), colour=c, rad=-0.0)

    # ---------------------------------------------------------------- footer
    ax.add_patch(Rectangle((1.0, 0.6), 158.0, 8.2, facecolor=tint(INK, 0.95),
                           edgecolor=tint(INK, 0.80), linewidth=1.0, zorder=1))
    ax.text(3.0, 8.3, "MEASURED OUTCOMES", fontsize=9.6, fontweight="bold",
            color=INK, va="top", zorder=3)
    facts = [
        ("Within-source TB AUC", "0.9172 ± 0.0105",
         ["3 seeds, n = 199; sensitivity 0.901 /",
          "specificity 0.806 at the tuned threshold"]),
        ("Cross-site TB AUC", "0.68 – 0.83",
         ["domain shift is real: a source probe recovers",
          "the collection at 0.79 against 0.45 chance"]),
        ("Federated vs centralised", "median +0.009 / +0.016",
         ["parity to within run-to-run noise, and no",
          "patient data ever leaves its client"]),
        ("Synchronisation frequency", "+0.0217 mean AUC",
         ["30×1 against 15×2 at matched compute, 3 of 4",
          "folds — but it costs twice the bandwidth"]),
        ("Modality-aware vs FedAvg", "+0.0072 ± 0.0312",
         ["null, and explained: the two rules are bit-",
          "identical on every parameter a test case reads"]),
    ]
    for i, (k, v, note) in enumerate(facts):
        x = 3.0 + i * 31.2
        ax.text(x, 6.6, k, fontsize=8.4, color=MUTE, va="top", zorder=3)
        ax.text(x, 5.1, v, fontsize=11.5, fontweight="bold", color=INK,
                va="top", zorder=3)
        for j, line in enumerate(note):
            ax.text(x, 2.9 - j * 1.25, line, fontsize=7.5, color=MUTE,
                    va="top", zorder=3)

    fig.subplots_adjust(left=0.004, right=0.996, top=0.996, bottom=0.004)
    for ext, kw in (("png", {"dpi": 300}), ("svg", {}), ("pdf", {})):
        path = OUT / f"architecture.{ext}"
        fig.savefig(path, facecolor=PAPER, **kw)
        print(f"  wrote {path}")
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
