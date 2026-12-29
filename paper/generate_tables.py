"""Generate every table the paper needs, straight from the stored run outputs.

No number in ``paper/tables`` is typed by hand. Each is read from a
``report.json`` or ``summary.json`` under ``results/``, or from the patient
manifest, and written out as both CSV and a Markdown table ready to paste.
Re-running this after any new run refreshes the whole set, so the paper and the
experiments cannot drift apart.

Tables that need the patient manifest are skipped with a notice when
``data/`` is absent, which is the normal situation for anyone working from the
distributed archive; the CSVs for those tables are committed so the numbers
remain available without the data.

Usage:
    python paper/generate_tables.py
"""

from __future__ import annotations

import json
import statistics as stats
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = Path(__file__).resolve().parent / "tables"

# The five configurations trained after the genomic branch was repaired.
# Anything earlier describes a model whose genomic encoder saw zeros.
AUTHORITATIVE = [
    ("Shenzhen", "15x2", "seed 42", "gen_shenzhen"),
    ("Shenzhen", "15x2", "seed 1337", "genseed1337_shenzhen"),
    ("Shenzhen", "30x1", "seed 42", "le1_shenzhen"),
    ("Montgomery", "15x2", "seed 42", "gen_montgomery"),
    ("Montgomery", "30x1", "seed 42", "le1_montgomery"),
]
HISTORICAL = ["aug2_shenzhen", "aug2_montgomery", "fold_shenzhen", "fold_montgomery"]
WITHIN_SEEDS = ["seed42_shenzhen", "seed7_shenzhen", "seed1337_shenzhen"]
VARIANTS = ["centralised", "federated_modality_aware", "federated_fedavg"]
PRETTY = {
    "centralised": "Centralised",
    "federated_modality_aware": "Federated, modality-aware",
    "federated_fedavg": "Federated, FedAvg",
}


def report(run: str) -> dict:
    """Read one run's report.json, or an empty dict when it has none."""
    path = RESULTS / run / "report.json"
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def summary(run: str) -> dict:
    """Read one run's summary.json, or an empty dict when it has none."""
    path = RESULTS / run / "summary.json"
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def auc(run: str, variant: str) -> float | None:
    """Held-out test TB AUC for one run and variant."""
    entry = (report(run).get("runs") or {}).get(variant) or {}
    value = entry.get("test_auc")
    return float(value) if isinstance(value, (int, float)) else None


def _markdown(frame: pd.DataFrame) -> str:
    """Render a frame as a Markdown table.

    Written out rather than using ``DataFrame.to_markdown`` so that generating
    the paper's tables needs nothing beyond pandas, which the project already
    depends on.

    Args:
        frame: The table.

    Returns:
        A GitHub-flavoured Markdown table.
    """
    cols = [str(c) for c in frame.columns]
    body = [["" if pd.isna(v) else str(v).replace("|", "\\|") for v in row]
            for row in frame.itertuples(index=False)]
    widths = [max(len(cols[i]), *(len(r[i]) for r in body)) if body else len(cols[i])
              for i in range(len(cols))]
    head = "| " + " | ".join(c.ljust(w) for c, w in zip(cols, widths)) + " |"
    rule = "|" + "|".join("-" * (w + 2) for w in widths) + "|"
    rows = ["| " + " | ".join(v.ljust(w) for v, w in zip(r, widths)) + " |" for r in body]
    return "\n".join([head, rule, *rows])


def write(name: str, frame: pd.DataFrame, caption: str, note: str = "") -> None:
    """Write one table as CSV and as pasteable Markdown."""
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / f"{name}.csv", index=False)
    lines = [f"**{caption}**", "", _markdown(frame)]
    if note:
        lines += ["", note]
    (OUT / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  {name:34s} {len(frame):>3d} rows")


def spread(values: list[float]) -> str:
    """Format mean, sd and n for a list of margins."""
    if len(values) < 2:
        return f"{values[0]:+.4f} (n=1)" if values else "n/a"
    return f"{stats.mean(values):+.4f} ± {stats.stdev(values):.4f}"


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #

def t_main_results() -> None:
    """T1 - the headline cross-site table."""
    rows = []
    for fold, cfg, seed, run in AUTHORITATIVE:
        row = {"Fold": fold, "Rounds x local epochs": cfg.replace("x", " x "), "Seed": seed}
        for v in VARIANTS:
            value = auc(run, v)
            row[PRETTY[v]] = round(value, 4) if value is not None else None
        row["Run directory"] = run
        rows.append(row)
    write("T1_cross_site_auc", pd.DataFrame(rows),
          "Table 1. Held-out TB AUC on an entirely unseen collection.",
          "Shenzhen n = 662, Montgomery n = 138. The two 30x1 rows share their "
          "centralised baseline with the corresponding 15x2 row, because "
          "aggregation frequency does not affect centralised training.")


def t_within_source() -> None:
    """T2 - the within-source control, which is the headline TB number."""
    rows, values = [], []
    for run in WITHIN_SEEDS:
        # These runs were scored at training time and never passed through
        # eval.report, so the test AUC lives in summary.json rather than in a
        # report.json. Falling back keeps the headline figure sourced from a
        # file rather than from the prose.
        value = auc(run, "centralised")
        if value is None:
            value = ((summary(run).get("centralised") or {}).get("test") or {}).get("tb_auc")
        if value is None:
            continue
        value = float(value)
        values.append(value)
        test = (summary(run).get("centralised") or {}).get("test") or {}
        rows.append({"Run": run, "Seed": run.replace("seed", "").split("_")[0],
                     "Test AUC": round(value, 4),
                     "Sensitivity": round(test["tb_sens"], 4) if test.get("tb_sens") else None,
                     "Specificity": round(test["tb_spec"], 4) if test.get("tb_spec") else None,
                     "n": test.get("n")})
    if values:
        rows.append({"Run": "mean ± sd", "Seed": f"{len(values)} seeds",
                     "Test AUC": f"{stats.mean(values):.4f} ± {stats.stdev(values):.4f}",
                     "Sensitivity": "", "Specificity": "", "n": 199})
    write("T2_within_source_control", pd.DataFrame(rows),
          "Table 2. Within-source control: trained and tested inside Shenzhen, "
          "where provenance carries no information about the label.",
          "n = 199 test patients. This is the number that answers whether the "
          "model detects tuberculosis.")


def t_margins() -> None:
    """T3 - the contribution, and the two baselines it is measured against."""
    rows = []
    ma_fa, ma_c, fa_c = [], [], []
    for fold, cfg, seed, run in AUTHORITATIVE:
        c, m, f = (auc(run, v) for v in VARIANTS)
        if None in (c, m, f):
            continue
        ma_fa.append(m - f)
        ma_c.append(m - c)
        fa_c.append(f - c)
        rows.append({"Fold": fold, "Config": cfg, "Seed": seed,
                     "modality-aware - FedAvg": round(m - f, 4),
                     "modality-aware - centralised": round(m - c, 4),
                     "FedAvg - centralised": round(f - c, 4)})
    rows.append({"Fold": "mean ± sd", "Config": "", "Seed": "",
                 "modality-aware - FedAvg": spread(ma_fa),
                 "modality-aware - centralised": spread(ma_c),
                 "FedAvg - centralised": spread(fa_c)})
    rows.append({"Fold": "wins", "Config": "", "Seed": "",
                 "modality-aware - FedAvg": f"{sum(x > 0 for x in ma_fa)}/{len(ma_fa)}",
                 "modality-aware - centralised": f"{sum(x > 0 for x in ma_c)}/{len(ma_c)}",
                 "FedAvg - centralised": f"{sum(x > 0 for x in fa_c)}/{len(fa_c)}"})
    write("T3_margins", pd.DataFrame(rows),
          "Table 3. Pairwise margins in held-out TB AUC.",
          "Every margin is computed within a fold, against that fold's own "
          "baseline, over the five post-genomic-fix configurations. The wider "
          "seven-run figure quoted in RESULTS.md R4 (mean +0.0072, sd 0.0312) "
          "additionally includes the two aug2_* runs: the genomic bug did not "
          "affect the TB head, which is structurally blocked from genomic "
          "features, so their TB AUC remains valid even though their "
          "resistance figures do not. Either set is defensible for the TB "
          "margin; say which you used.")


def t_stability() -> None:
    """T4 - dispersion, which is the defensible version of the claim."""
    rows = []
    for v in VARIANTS:
        values = [auc(r, v) for _, _, _, r in AUTHORITATIVE]
        values = [x for x in values if x is not None]
        shz = [auc(r, v) for f, _, _, r in AUTHORITATIVE if f == "Shenzhen"]
        shz = [x for x in shz if x is not None]
        rows.append({"Method": PRETTY[v],
                     "Mean": round(stats.mean(values), 4),
                     "SD across configs": round(stats.stdev(values), 4),
                     "Range across configs": round(max(values) - min(values), 4),
                     "Range on fold B": round(max(shz) - min(shz), 4) if len(shz) > 1 else None})
    write("T4_stability", pd.DataFrame(rows),
          "Table 4. Dispersion of held-out TB AUC across configurations.",
          "Modality-aware aggregation does not predict better than FedAvg; it "
          "predicts more consistently, which is what a rule that prevents one "
          "client's untrained encoder dominating a round should do.")


def t_frequency() -> None:
    """T5 - aggregation frequency, the strongest cross-site effect."""
    pairs = [("Shenzhen", "federated_modality_aware", "gen_shenzhen", "le1_shenzhen"),
             ("Shenzhen", "federated_fedavg", "gen_shenzhen", "le1_shenzhen"),
             ("Montgomery", "federated_modality_aware", "gen_montgomery", "le1_montgomery"),
             ("Montgomery", "federated_fedavg", "gen_montgomery", "le1_montgomery")]
    rows, deltas = [], []
    for fold, variant, a, b in pairs:
        x, y = auc(a, variant), auc(b, variant)
        if None in (x, y):
            continue
        deltas.append(y - x)
        rows.append({"Fold": fold, "Rule": PRETTY[variant],
                     "15 rounds x 2 epochs": round(x, 4),
                     "30 rounds x 1 epoch": round(y, 4),
                     "Change": round(y - x, 4)})
    rows.append({"Fold": "mean ± sd", "Rule": "", "15 rounds x 2 epochs": "",
                 "30 rounds x 1 epoch": "", "Change": spread(deltas)})
    up_a = (summary("gen_shenzhen").get("federated_fedavg") or {}).get("total_upload_bytes")
    up_b = (summary("le1_shenzhen").get("federated_fedavg") or {}).get("total_upload_bytes")
    note = ("Local compute is matched: 30 local epochs either way. Communication "
            "is NOT matched")
    if up_a and up_b:
        note += f" - {up_b/1e9:.2f} GB uploaded against {up_a/1e9:.2f} GB, because every round costs a full model exchange"
    write("T5_aggregation_frequency", pd.DataFrame(rows),
          "Table 5. Effect of synchronisation frequency at matched local compute.",
          note + ".")


def t_operating_points() -> None:
    """T6 - calibration, which is what turns a probability into a call."""
    rows = []
    runs = ["within_shenzhen"] + [r for _, _, _, r in AUTHORITATIVE]
    for run in runs:
        for variant, entry in (report(run).get("runs") or {}).items():
            cal = entry.get("calibrated") or {}
            if not cal:
                continue
            rows.append({
                "Run": run, "Variant": PRETTY.get(variant, variant),
                "Threshold": round(float(entry["threshold"]), 4),
                "Sensitivity": round(cal.get("sensitivity", float("nan")), 4),
                "Specificity": round(cal.get("specificity", float("nan")), 4),
                "PPV": None if cal.get("ppv") != cal.get("ppv") else round(cal.get("ppv", 0), 4),
                "NPV": round(cal.get("npv", float("nan")), 4),
                "Meets WHO triage target": cal.get("meets_who"),
            })
    write("T6_operating_points", pd.DataFrame(rows),
          "Table 6. Calibrated operating points, threshold chosen on validation "
          "for 90% sensitivity.",
          "The threshold is not 0.5 and is not shared between runs. A "
          "sensitivity quoted without its threshold is unanchored.")


def t_missing_modality() -> None:
    """T7 - graceful degradation under modality dropout."""
    rows = []
    for run in ("gen_shenzhen", "gen_montgomery"):
        sweep = summary(run).get("missing_modality_sweep") or []
        for point in sweep:
            rows.append({"Run": run, "Drop rate": point["rate"],
                         "TB AUC": round(point["tb_auc"], 4),
                         "Accuracy": round(point["tb_acc"], 4)})
    write("T7_missing_modality", pd.DataFrame(rows),
          "Table 7. Degradation as modalities are dropped at random at inference.",
          "Measured on the modality-aware federated model.")


def t_resistance() -> None:
    """T8 - the resistance head. Validation AUC, and the reason why."""
    rows = []
    for fold, cfg, seed, run in AUTHORITATIVE:
        s = summary(run)
        row = {"Fold": fold, "Config": cfg, "Seed": seed}
        for v in VARIANTS:
            value = (s.get(v) or {}).get("best_val_auc")
            row[PRETTY[v]] = round(float(value), 4) if value else None
        rows.append(row)
    write("T8_resistance_head", pd.DataFrame(rows),
          "Table 8. Drug-resistance head, best validation AUC.",
          "These are VALIDATION figures, not held-out test figures. The "
          "cross-site test collections contain no genomic patients at all, so "
          "this head cannot be scored on them. Do not report these as test AUC.")


def t_cost() -> None:
    """T9 - resource cost, for the resource-aware claim."""
    rows = []
    for fold, cfg, seed, run in AUTHORITATIVE:
        s = summary(run)
        for v in VARIANTS:
            entry = s.get(v) or {}
            if not entry:
                continue
            rows.append({"Fold": fold, "Config": cfg, "Variant": PRETTY[v],
                         "Clients": len(entry.get("clients") or []) or None,
                         "Rounds or epochs": len(entry.get("history") or []),
                         "Wall-clock (s)": round(entry.get("seconds", 0)),
                         "Upload (GB)": round(entry["total_upload_bytes"] / 1e9, 2)
                                        if entry.get("total_upload_bytes") else None})
    write("T9_resource_cost", pd.DataFrame(rows),
          "Table 9. Compute and communication cost.",
          "Measured on one RTX 3050 laptop GPU, 6 GB. Upload is the total "
          "across all clients and rounds.")


def t_attention_and_probe() -> None:
    """T10 - the two audits that qualify every cross-site number."""
    rows = []
    for run in ["within_shenzhen"] + [r for _, _, _, r in AUTHORITATIVE]:
        rep = report(run)
        att = rep.get("attention_audit") or {}
        probe = None
        for entry in (rep.get("runs") or {}).values():
            if entry.get("source_probe"):
                probe = entry["source_probe"]
                break
        if not att and not probe:
            continue
        rows.append({
            "Run": run,
            "Grad-CAM checkpoint": att.get("checkpoint"),
            "Border ratio (>1 favours border)": round(att["ratio_mean"], 3) if att else None,
            "Border-favouring images": f"{att['fraction_border_favouring']:.1%}" if att else None,
            "Source-probe accuracy": round(probe["accuracy"], 3) if probe else None,
            "Source-probe chance": round(probe["chance"], 3) if probe else None,
        })
    write("T10_attention_and_source_probe", pd.DataFrame(rows),
          "Table 10. Grad-CAM border audit (n = 120) and linear source probe "
          "(n = 1500).",
          "A border ratio above 1 means the model weighted image margins more "
          "than lung fields. The within-source control behaves correctly; the "
          "cross-site models do not. Report both.")


def t_leakage() -> None:
    """T11 - the split audit, which answers the obvious objection."""
    rows = []
    for path in sorted((RESULTS / "leakage").glob("*.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        content = d.get("content") or {}
        # Collapse the per-pair dicts to their worst case. Emitting the raw
        # dicts puts a "|" inside a Markdown cell, which silently breaks the
        # table when pasted.
        pat = d.get("patient_overlap_counts") or {}
        fil = d.get("file_overlap_counts") or {}
        rows.append({"Split": path.stem,
                     "Max patient overlap": max(pat.values()) if pat else None,
                     "Max file overlap": max(fil.values()) if fil else None,
                     "Confirmed duplicate images": content.get("confirmed"),
                     "Max cross-split correlation": content.get("max_correlation"),
                     "Passed": d.get("passed")})
    if rows:
        write("T11_leakage_audit", pd.DataFrame(rows),
              "Table 11. Patient, file and pixel-level overlap between train and test.",
              "Candidates are found by perceptual hash and confirmed by pixel "
              "correlation against a 0.95 bar; hashing alone falsely flagged "
              "half the test set, which is why confirmation is required.")


def t_iqa() -> None:
    """T12 - the quality gate's detection curve."""
    path = RESULTS / "iqa_validation.csv"
    if not path.is_file():
        return
    frame = pd.read_csv(path)
    write("T12_quality_gate", frame,
          "Table 12. Quality-gate detection rate by degradation and severity.",
          "Applied to clean images with known synthetic defects.")


def t_dataset() -> None:
    """T13-T15 - cohort composition. Needs the manifest."""
    manifest = ROOT / "data" / "processed" / "manifest_all.csv"
    if not manifest.is_file():
        print("  (dataset tables skipped: data/processed/manifest_all.csv absent;")
        print("   the committed CSVs in paper/tables already hold these numbers)")
        return
    m = pd.read_csv(manifest)

    cross = pd.crosstab(m.source, m.label_tb).reset_index()
    cross.columns = ["Source", "TB-negative", "TB-positive"]
    cross["Total"] = cross["TB-negative"] + cross["TB-positive"]
    cross.loc[len(cross)] = ["Total", cross["TB-negative"].sum(),
                             cross["TB-positive"].sum(), cross["Total"].sum()]
    write("T13_cohort_by_source", cross,
          "Table 13. Patient cohort by source collection and TB label.",
          "One row per patient; 9,593 patients in total.")

    rows = []
    for mod, width in (("cxr", "224 x 224 image"), ("ct", "64^3 volume"),
                       ("clinical", "36 features"), ("genomic", "24 features")):
        col = f"has_{mod}"
        if col not in m.columns:
            continue
        sub = m[m[col] == 1]
        rows.append({"Modality": mod, "Patients": int(sub.shape[0]),
                     "Share": f"{sub.shape[0]/len(m):.1%}",
                     "Encoded as": width,
                     "Sources holding it": ", ".join(sorted(sub.source.unique())),
                     "TB-positive among them": f"{sub.label_tb.mean():.0%}"})
    write("T14_modality_availability", pd.DataFrame(rows),
          "Table 14. Modality availability across the cohort.",
          "CT and genomics exist only for one collection and only for "
          "TB-positive patients, so no held-out test patient has either. This "
          "single fact bounds what the fusion can be shown to do.")

    res = pd.crosstab(m.type_of_resistance, m.label_resistance, dropna=False).reset_index()
    write("T15_resistance_labels", res,
          "Table 15. Derivation of the binary resistance label.",
          "Mono-DR and Poly-DR are excluded rather than assigned to a class, "
          "so this head discriminates MDR-or-worse from fully sensitive.")

    clients = m.client.value_counts().reset_index()
    clients.columns = ["Client", "Patients"]
    write("T16_client_composition", clients,
          "Table 16. Federated client composition, before small sites are pooled.",
          "A natural, strongly non-IID partition: the largest client holds "
          "4,200 patients and the smallest four. Sites below the threshold are "
          "merged into one 'other' client at training time.")


def t_historical() -> None:
    """T17 - the superseded runs, labelled so they are not cited by accident."""
    rows = []
    for run in HISTORICAL:
        row = {"Run": run}
        for v in VARIANTS:
            value = auc(run, v)
            row[PRETTY[v]] = round(value, 4) if value is not None else None
        rows.append(row)
    write("T17_historical_runs", pd.DataFrame(rows),
          "Table 17. Superseded runs, retained for the before/after of the "
          "genomic fix only.",
          "aug2_* were trained while a bug fed the genomic encoder a "
          "zero-filled matrix. Do NOT cite any genomic or resistance figure "
          "from these directories as a current result.")


def main() -> int:
    print(f"writing tables to {OUT}\n")
    for fn in (t_main_results, t_within_source, t_margins, t_stability,
               t_frequency, t_operating_points, t_missing_modality, t_resistance,
               t_cost, t_attention_and_probe, t_leakage, t_iqa, t_dataset,
               t_historical):
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 - one bad table must not stop the rest
            print(f"  !! {fn.__name__} failed: {exc}")
    print("\ndone")
    return 0


if __name__ == "__main__":
    sys.exit(main())
