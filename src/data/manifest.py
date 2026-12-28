"""Assemble one row per patient across every modality.

The training set is a single table in which each row is a patient and each
modality is either present with a cache path or absent with a zero flag. The
presence flags are not bookkeeping: they are fed to the gating network, which
is what lets the model handle a client that has no CT at all.

Label design follows the two-head plan:

``label_tb``
    1 for every TB Portals patient, 0 for public-dataset negatives. TB Portals
    contains no negatives, so this column is only meaningful once public data
    is merged in.

``label_resistance``
    0 = drug-sensitive, 1 = MDR/Pre-XDR/XDR. Defined only for TB Portals
    patients and ``NaN`` elsewhere, so Head B's loss is masked for the rest.
    Mono-DR and Poly-DR are excluded rather than forced into a bucket: they
    are neither cleanly sensitive nor multi-drug resistant, and lumping them
    either way would blur the boundary the head is meant to learn.

Clinical features are kept deliberately small and all are either complete or
explicitly missing-flagged, because a feature present in Ukraine but absent in
Georgia would otherwise let the clinical encoder identify the site.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = [
    "ClinicalEncoding",
    "fit_clinical",
    "CLINICAL_NUMERIC",
    "CLINICAL_CATEGORICAL",
    "GENOMIC_CATEGORICAL",
    "GENOMIC_NUMERIC",
    "GENOMIC_LEAKY",
    "fit_genomic",
    "encode_genomic",
    "RESISTANT",
    "SENSITIVE",
    "build_tbportals",
    "encode_clinical",
]

#: Numeric clinical fields. Each gains a companion ``<name>_missing`` flag.
CLINICAL_NUMERIC: tuple[str, ...] = (
    "age_of_onset",
    "bmi",
    "number_of_children",
    "number_of_daily_contacts",
)

#: Categorical clinical fields, one-hot encoded with an explicit unknown level.
CLINICAL_CATEGORICAL: tuple[str, ...] = (
    "sex",
    "case_definition",
    "education",
    "employment",
)

#: Genomic fields safe to use as features for the resistance head. These are
#: strain phylogeny and a count of variants unrelated to resistance - biology
#: upstream of the phenotype rather than the phenotype restated. Lineage 2
#: (Beijing) is well documented as associated with resistance, so these are
#: legitimate predictors, not shortcuts.
GENOMIC_CATEGORICAL: tuple[str, ...] = (
    "main_lineage",
    "sub_lineage",
    "spoligotype_lineage",
)

#: Numeric genomic fields. Each gains a companion ``<name>_missing`` flag.
GENOMIC_NUMERIC: tuple[str, ...] = ("num_other_variants",)

#: Genomic fields that leak the resistance label and must never become
#: features. Measured over the 9,333 sequenced isolates:
#: ``num_drug_resistant_variants`` has median 0 for Sensitive against 8 for
#: XDR, which is very nearly the label itself; ``drug_resistance_type`` is the
#: label restated in other words; and every per-drug column names the specific
#: resistance-conferring mutation, such as ``rpoB_p.Ser450Leu`` for rifampicin.
#: They are kept in the manifest for auditing and excluded from the matrix.
GENOMIC_LEAKY: tuple[str, ...] = (
    "drug_resistance_type",
    "num_drug_resistant_variants",
    "type_of_resistance",
    "ethambutol", "isoniazid", "rifampicin", "streptomycin", "pyrazinamide",
    "amikacin", "capreomycin", "cycloserine", "kanamycin", "bedaquiline",
    "clofazimine", "delamanid", "ethionamide", "levofloxacin", "linezolid",
    "moxifloxacin", "para_aminosalicylic_acid",
)

#: Resistance categories treated as the positive class for Head B.
RESISTANT: frozenset[str] = frozenset({"MDR non XDR", "Pre-XDR", "XDR"})

#: Resistance categories treated as the negative class for Head B.
SENSITIVE: frozenset[str] = frozenset({"Sensitive"})


def _resistance_label(value: object) -> float:
    """Map a ``type_of_resistance`` string to Head B's binary target.

    Args:
        value: Raw field value.

    Returns:
        ``1.0`` for multi-drug resistant, ``0.0`` for sensitive, ``np.nan`` for
        Mono-DR, Poly-DR, missing, or anything unrecognised.
    """
    s = str(value).strip()
    if s in RESISTANT:
        return 1.0
    if s in SENSITIVE:
        return 0.0
    return float("nan")


@dataclass
class ClinicalEncoding:
    """A fitted clinical encoding, so every split shares one schema.

    ``get_dummies`` produces whatever categories happen to appear in the frame
    it is given, so encoding train and validation separately yields matrices of
    different widths - and, worse, columns that mean different things. The
    medians and standard deviations must likewise come from training data only,
    or statistics from the test set leak into training.

    Attributes:
        columns: Feature names in column order.
        medians: Per-field median used to impute, from the training split.
        means: Per-field mean used to centre.
        stds: Per-field standard deviation used to scale.
        categories: Observed levels per categorical field.
    """

    columns: list[str]
    medians: dict[str, float]
    means: dict[str, float]
    stds: dict[str, float]
    categories: dict[str, list[str]]


def save_encoding(encoding: ClinicalEncoding, path: Path) -> None:
    """Persist a fitted clinical encoding as JSON.

    The encoding is part of the model: a checkpoint trained against a 36-column
    schema cannot be served by a process that builds its own 24-column one. The
    serving portal must therefore read back the exact schema training used,
    rather than re-deriving it and hoping the widths agree.

    Args:
        encoding: The fitted encoding.
        path: Destination JSON file; parent directories are created.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "columns": list(encoding.columns),
                "medians": {k: float(v) for k, v in encoding.medians.items()},
                "means": {k: float(v) for k, v in encoding.means.items()},
                "stds": {k: float(v) for k, v in encoding.stds.items()},
                "categories": {k: list(v) for k, v in encoding.categories.items()},
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def load_encoding(path: Path) -> ClinicalEncoding:
    """Read back an encoding written by :func:`save_encoding`.

    Args:
        path: The JSON file.

    Returns:
        The reconstructed encoding.
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return ClinicalEncoding(
        columns=list(raw["columns"]),
        medians=dict(raw["medians"]),
        means=dict(raw["means"]),
        stds=dict(raw["stds"]),
        categories={k: list(v) for k, v in raw["categories"].items()},
    )


def _as_levels(series: pd.Series) -> pd.Series:
    """Coerce a categorical column to clean strings, with one missing level.

    Missing values arrive as ``NaN``, ``pd.NA`` or the strings ``"nan"`` and
    ``"<NA>"`` depending on dtype backend and whether the frame has been
    through CSV. All of them must collapse to a single level, or sorting the
    level set raises on mixed str/float and the one-hot columns fragment.

    Args:
        series: Raw column.

    Returns:
        A string series using ``__unknown`` for every missing form.
    """
    out = series.astype("object").where(series.notna(), "__unknown").astype(str).str.strip()
    return out.replace({"nan": "__unknown", "<NA>": "__unknown", "none": "__unknown", "": "__unknown"})


def _fit_fields(
    df: pd.DataFrame,
    numeric: tuple[str, ...],
    categorical: tuple[str, ...],
    min_level_count: int = 1,
) -> ClinicalEncoding:
    """Learn an encoding for an arbitrary set of fields.

    Shared by the clinical and genomic encoders, which differ only in which
    columns they read and how aggressively rare levels are folded away.

    Args:
        df: Training rows only.
        numeric: Numeric field names.
        categorical: Categorical field names.
        min_level_count: Categorical levels appearing fewer times than this in
            the training split fold into ``__unknown``. Genomic lineage fields
            have long tails - ``sub_lineage`` alone has 100 levels across
            roughly 2,000 sequenced patients - and a one-hot column seen twice
            in training is noise with a parameter attached.

    Returns:
        A ``ClinicalEncoding``.
    """
    medians: dict[str, float] = {}
    means: dict[str, float] = {}
    stds: dict[str, float] = {}
    columns: list[str] = []

    for col in numeric:
        raw = pd.to_numeric(df[col], errors="coerce") if col in df else pd.Series(np.nan, index=df.index)
        med = raw.median()
        med = float(med) if pd.notna(med) else 0.0
        filled = raw.fillna(med).astype(np.float64)
        medians[col] = med
        means[col] = float(filled.mean())
        sd = float(filled.std())
        stds[col] = sd if sd > 1e-9 else 1.0
        columns.extend([col, f"{col}_missing"])

    categories: dict[str, list[str]] = {}
    for col in categorical:
        if col in df:
            vals = _as_levels(df[col])
            counts = vals.value_counts()
            keep = {str(k) for k, n in counts.items() if n >= min_level_count}
            levels = sorted(keep | {"__unknown"})
        else:
            levels = ["__unknown"]
        categories[col] = levels
        columns.extend([f"{col}_{lvl}" for lvl in levels])

    return ClinicalEncoding(columns, medians, means, stds, categories)


def fit_clinical(df: pd.DataFrame) -> ClinicalEncoding:
    """Learn the clinical encoding from the training split.

    Args:
        df: Training rows only.

    Returns:
        A ``ClinicalEncoding`` to pass to :func:`encode_clinical`.
    """
    return _fit_fields(df, CLINICAL_NUMERIC, CLINICAL_CATEGORICAL)


def fit_genomic(df: pd.DataFrame, min_level_count: int = 20) -> ClinicalEncoding:
    """Learn the genomic encoding from the training split.

    Only the fields in :data:`GENOMIC_CATEGORICAL` and :data:`GENOMIC_NUMERIC`
    are read. Everything in :data:`GENOMIC_LEAKY` is excluded by construction -
    those columns are the resistance label in other clothing, and the whole
    point of this branch is to predict resistance.

    Args:
        df: Training rows only.
        min_level_count: Minimum occurrences for a lineage level to get its own
            column. Default 20, which keeps the handful of lineages that carry
            real sample weight and folds the long tail into ``__unknown``.

    Returns:
        A ``ClinicalEncoding`` to pass to :func:`encode_genomic`.
    """
    return _fit_fields(df, GENOMIC_NUMERIC, GENOMIC_CATEGORICAL, min_level_count)


def _encode_fields(
    df: pd.DataFrame,
    enc: ClinicalEncoding,
    numeric: tuple[str, ...],
    categorical: tuple[str, ...],
) -> tuple[np.ndarray, list[str]]:
    """Encode an arbitrary field set against a fitted encoding.

    Args:
        df: Rows to encode.
        enc: The fitted encoding.
        numeric: Numeric field names, in the order they were fitted.
        categorical: Categorical field names, in the order they were fitted.

    Returns:
        Tuple of the ``(n_rows, n_features)`` float32 matrix and the feature
        names in column order.
    """
    blocks: list[np.ndarray] = []

    for col in numeric:
        raw = pd.to_numeric(df[col], errors="coerce") if col in df else pd.Series(np.nan, index=df.index)
        missing = raw.isna().to_numpy(dtype=np.float32)
        filled = raw.fillna(enc.medians[col]).astype(np.float64)
        scaled = (filled - enc.means[col]) / enc.stds[col]
        blocks.append(scaled.to_numpy(dtype=np.float32)[:, None])
        blocks.append(missing[:, None])

    for col in categorical:
        levels = enc.categories[col]
        vals = _as_levels(df[col]) if col in df else pd.Series("__unknown", index=df.index)
        # A level unseen in training, or too rare to have earned a column,
        # folds into __unknown rather than widening the matrix.
        vals = vals.where(vals.isin(levels), "__unknown")
        onehot = np.zeros((len(df), len(levels)), dtype=np.float32)
        index = {lvl: i for i, lvl in enumerate(levels)}
        for r, v in enumerate(vals.to_numpy()):
            onehot[r, index.get(str(v), index["__unknown"])] = 1.0
        blocks.append(onehot)

    matrix = np.concatenate(blocks, axis=1).astype(np.float32) if blocks else np.zeros((len(df), 0), np.float32)
    return matrix, list(enc.columns)


def encode_genomic(
    df: pd.DataFrame, encoding: ClinicalEncoding | None = None
) -> tuple[np.ndarray, list[str]]:
    """Turn raw genomic columns into a dense float matrix.

    Rows for patients without sequencing encode as median-imputed numerics with
    their missing flag set and ``__unknown`` lineage, which is correct: the
    dataset masks the genomic modality out for those patients anyway, so the
    values are never read. What matters is that patients *with* sequencing get
    their real lineage and variant count instead of the constant zero this
    branch was fed before.

    Args:
        df: Rows to encode.
        encoding: A fitted encoding from :func:`fit_genomic`. When ``None``,
            one is fitted on ``df`` itself, correct only for training rows.

    Returns:
        Tuple of the ``(n_patients, n_features)`` float32 matrix and the
        feature names in column order.
    """
    enc = encoding or fit_genomic(df)
    return _encode_fields(df, enc, GENOMIC_NUMERIC, GENOMIC_CATEGORICAL)


def encode_clinical(
    df: pd.DataFrame, encoding: ClinicalEncoding | None = None
) -> tuple[np.ndarray, list[str]]:
    """Turn raw clinical columns into a dense float matrix.

    Numeric fields are median-imputed and standardised, each paired with a
    missing-indicator column so the model can distinguish "value was absent"
    from "value happened to equal the median". Categorical fields are one-hot
    encoded with an explicit ``__unknown`` level rather than an all-zero row,
    for the same reason.

    Args:
        df: Rows to encode.
        encoding: A fitted encoding from :func:`fit_clinical`. Pass one for
            every split so train, validation and test share a schema and the
            normalisation statistics come from training data alone. When
            ``None``, an encoding is fitted on ``df`` itself, which is only
            correct for the training split.

    Returns:
        Tuple of the ``(n_patients, n_features)`` float32 matrix and the list
        of feature names in column order.
    """
    enc = encoding or fit_clinical(df)
    return _encode_fields(df, enc, CLINICAL_NUMERIC, CLINICAL_CATEGORICAL)


def build_tbportals(
    meta_csv: Path,
    quality_csv: Path,
    genomics_csv: Path | None = None,
    ct_cache: Path | None = None,
    accept_only: bool = True,
) -> pd.DataFrame:
    """Build the TB Portals half of the manifest, one row per patient.

    Where a patient has several CXRs, the earliest by ``imaging_date`` is kept.
    These are TB patients imaged repeatedly through treatment, so later films
    show response to therapy rather than the presentation being screened for;
    taking the baseline keeps the task consistent.

    Args:
        meta_csv: ``TB_Portals_CXRs_March_2026_v2.csv``.
        quality_csv: ``quality.csv`` written by the CXR converter.
        genomics_csv: ``TB_Portals_Genomics_March_2026.csv``, for the genomic
            presence flag and lineage fields.
        ct_cache: Directory of converted CT ``.npy`` volumes, named
            ``<patient>__<series>.npy``.
        accept_only: Drop images the quality gate rejected. Flagged images are
            kept, since the flag is meant to qualify a prediction rather than
            suppress it.

    Returns:
        Patient-level frame with cache paths, presence flags, labels and the
        raw clinical columns.

    Raises:
        FileNotFoundError: If ``meta_csv`` or ``quality_csv`` is absent.
    """
    meta_csv, quality_csv = Path(meta_csv), Path(quality_csv)
    for p in (meta_csv, quality_csv):
        if not p.is_file():
            raise FileNotFoundError(p)

    meta = pd.read_csv(meta_csv, low_memory=False)
    qual = pd.read_csv(quality_csv, low_memory=False)

    # An empty cell round-trips through CSV as NaN, and str(NaN) == "nan",
    # which is three characters long. Testing string length here would drop
    # every successful row. Treat NaN and "" alike as "no error".
    err = qual["error"] if "error" in qual else pd.Series("", index=qual.index)
    is_error = err.notna() & (err.astype(str).str.strip().str.lower().isin(["", "nan"]) == False)  # noqa: E712
    qual = qual[~is_error].copy()
    if accept_only and "verdict" in qual:
        qual = qual[qual.verdict != "reject"].copy()

    qual["key"] = qual["path"].astype(str).str.replace("\\", "/", regex=False)
    meta["key"] = meta["series_instance_content_url"].astype(str).str.replace("\\", "/", regex=False)

    df = qual.merge(meta, on="key", how="inner", suffixes=("_iqa", ""))
    if df.empty:
        return df

    df["imaging_date"] = pd.to_numeric(df.get("imaging_date"), errors="coerce")
    df = df.sort_values(["patient_id", "imaging_date"], na_position="last")
    df = df.drop_duplicates("patient_id", keep="first").reset_index(drop=True)

    out = pd.DataFrame(
        {
            "patient_id": df["patient_id"].astype(str),
            "condition_id": df["condition_id"].astype(str),
            "source": "tbportals",
            "client": df["country"].astype(str),
            "cxr_path": df["cache"].astype(str),
            "cxr_quality": df.get("verdict", pd.Series("accept", index=df.index)).astype(str),
            "cxr_modality": df.get("modality", pd.Series("", index=df.index)).astype(str),
            "label_tb": 1,
        }
    )
    out["label_resistance"] = df["type_of_resistance"].map(_resistance_label).to_numpy()
    out["type_of_resistance"] = df["type_of_resistance"].astype(str)

    for col in (*CLINICAL_NUMERIC, *CLINICAL_CATEGORICAL, "outcome", "comorbidity"):
        if col in df:
            out[col] = df[col]

    if genomics_csv and Path(genomics_csv).is_file():
        gen = pd.read_csv(genomics_csv, low_memory=False)
        first = gen.drop_duplicates("condition_id").set_index(gen.drop_duplicates("condition_id").condition_id.astype(str))
        out["has_genomic"] = out.condition_id.isin(first.index).astype(int)
        # Safe features, plus the leaky columns for auditing only.
        for col in (*GENOMIC_CATEGORICAL, *GENOMIC_NUMERIC,
                    "drug_resistance_type", "num_drug_resistant_variants"):
            if col in first:
                out[col] = out.condition_id.map(first[col])
    else:
        out["has_genomic"] = 0

    if ct_cache and Path(ct_cache).is_dir():
        by_patient: dict[str, str] = {}
        for npy in sorted(Path(ct_cache).glob("*.npy")):
            by_patient.setdefault(npy.name.split("__")[0], npy.name)
        out["ct_path"] = out.patient_id.map(by_patient).fillna("")
    else:
        out["ct_path"] = ""

    out["has_cxr"] = (out.cxr_path.astype(str).str.len() > 0).astype(int)
    out["has_ct"] = (out.ct_path.astype(str).str.len() > 0).astype(int)
    out["has_clinical"] = 1  # age, sex, case_definition etc. are 100 % complete

    return out


def combine(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Concatenate manifests from several sources into one table.

    Columns absent from a source are filled rather than dropped, so a public
    dataset with no genomics still carries ``has_genomic = 0`` instead of
    ``NaN`` - the presence flags must be numeric for the gating network.

    Args:
        frames: Per-source manifests.

    Returns:
        A single frame with a consistent schema.

    Raises:
        ValueError: If no non-empty frame is supplied.
    """
    frames = [f for f in frames if f is not None and not f.empty]
    if not frames:
        raise ValueError("no manifests to combine")

    out = pd.concat(frames, ignore_index=True, sort=False)

    for col in ("has_cxr", "has_ct", "has_clinical", "has_genomic", "label_tb"):
        if col in out:
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0).astype(int)
    for col in ("cxr_path", "ct_path", "client", "source", "sex", "case_definition"):
        if col in out:
            out[col] = out[col].astype(str).replace({"nan": "", "<NA>": ""}).fillna("")
    if "label_resistance" in out:
        out["label_resistance"] = pd.to_numeric(out["label_resistance"], errors="coerce")

    return out


def main(argv: list[str] | None = None) -> int:
    """Build and write the manifest, printing a coverage summary.

    Args:
        argv: Argument list; defaults to ``sys.argv[1:]``.

    Returns:
        Exit status, 0 on success.
    """
    ap = argparse.ArgumentParser(description="Build the patient-level manifest")
    ap.add_argument("--meta", type=Path, default=Path("data/interim/tbportals_meta/TB_Portals_CXRs_March_2026_v2.csv"))
    ap.add_argument("--quality", type=Path, default=Path("data/processed/cxr/quality.csv"))
    ap.add_argument("--genomics", type=Path, default=Path("data/interim/tbportals_meta/TB_Portals_Genomics_March_2026.csv"))
    ap.add_argument("--ct-cache", type=Path, default=Path("data/processed/ct"))
    ap.add_argument("--out", type=Path, default=Path("data/processed/manifest.csv"))
    ap.add_argument("--keep-rejected", action="store_true")
    ap.add_argument("--public", type=Path, nargs="*", default=[], help="public manifests to merge in")
    a = ap.parse_args(argv)

    df = build_tbportals(a.meta, a.quality, a.genomics, a.ct_cache, accept_only=not a.keep_rejected)
    if a.public:
        extra = [pd.read_csv(p, low_memory=False) for p in a.public if Path(p).is_file()]
        if extra:
            df = combine([df, *extra])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)

    print(f"patients: {len(df)}")
    print(f"written : {a.out}")
    if df.empty:
        return 0

    print("\nmodality presence:")
    for col in ("has_cxr", "has_ct", "has_clinical", "has_genomic"):
        print(f"  {col:14} {int(df[col].sum()):6,}  ({100 * df[col].mean():5.1f} %)")

    print("\nper-client (country):")
    agg = df.groupby("client").agg(
        patients=("patient_id", "size"),
        cxr=("has_cxr", "sum"),
        ct=("has_ct", "sum"),
        genomic=("has_genomic", "sum"),
        resistant=("label_resistance", lambda s: int(np.nansum(s.to_numpy(dtype=float)))),
        labelled=("label_resistance", lambda s: int(np.isfinite(s.to_numpy(dtype=float)).sum())),
    )
    print(agg.sort_values("patients", ascending=False).to_string())

    print("\nHead B labels: ", end="")
    lab = df.label_resistance.to_numpy(dtype=float)
    print(f"sensitive={int((lab == 0).sum()):,}  resistant={int((lab == 1).sum()):,}  excluded/NaN={int(np.isnan(lab).sum()):,}")

    x, names = encode_clinical(df)
    print(f"\nclinical feature matrix: {x.shape}  ({len(names)} features)")
    print("  ", ", ".join(names[:10]), "...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
