"""Full-multimodal demonstration: one real patient, all four modalities, both heads.

The upload path in `portal.py` takes a chest X-ray, which exercises Head A on
one modality. That is the right default for a screening portal - a CXR is what a
clinic actually has - but it leaves three encoders and the whole resistance head
unexercised, so it cannot demonstrate the architecture the project is about.

This module supplies the other path: pick a real TB Portals patient who holds
**CXR, CT, clinical and genomic data at once**, load all four from the processed
cache, and run the complete network. 137 patients qualify, 130 of them with a
drug-resistance label, so both heads produce a real number against a known
ground truth.

Two honesty constraints are built in rather than left to the presenter.

**Provenance is labelled on every case.** All 137 are TB Portals patients, and
TB Portals is in *training* for every cross-site run. A case the model trained
on proves the pipeline works, not that the model generalises, so each patient is
tagged `train` or `validation` for the selected checkpoint and validation cases
are offered first. Nothing here is a held-out test case; the held-out evidence is
the 0.917 within-source number and the eight images in `demo_images/`.

**Feature widths come from the checkpoint's own saved encodings.** A checkpoint
trained against a 24-column genomic schema cannot be served by a 5-column one,
and a within-source checkpoint has no usable genomic schema at all (Shenzhen has
zero sequenced patients). The loader reads `clinical_encoding.json` and
`genomic_encoding.json` from the checkpoint's directory and refuses the case
explorer when they do not match, instead of silently feeding zeros - which is
precisely the bug documented in docs/02 2.2b.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

__all__ = ["ALL_FOUR_COLUMNS", "find_full_cases", "load_case_arrays", "case_encodings"]

#: The presence flags a patient must satisfy to exercise every encoder.
ALL_FOUR_COLUMNS: tuple[str, ...] = ("has_cxr", "has_ct", "has_clinical", "has_genomic")


def _flags(frame: pd.DataFrame, column: str) -> pd.Series:
    """Read a presence flag as integers, treating anything unparseable as absent."""
    return pd.to_numeric(frame.get(column, 0), errors="coerce").fillna(0).astype(int)


def find_full_cases(
    manifest: pd.DataFrame,
    cxr_dir: Path,
    ct_dir: Path,
    split_lookup: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Return the patients holding all four modalities, with files on disk.

    Args:
        manifest: The combined manifest.
        cxr_dir: CXR ``.npy`` cache.
        ct_dir: CT ``.npy`` cache.
        split_lookup: Optional patient id to split name, so each case can be
            labelled ``train`` or ``validation`` for the chosen checkpoint.

    Returns:
        The qualifying rows, validation cases first, each with a ``split``
        column and a human-readable ``case_label``.
    """
    mask = np.ones(len(manifest), dtype=bool)
    for column in ALL_FOUR_COLUMNS:
        mask &= _flags(manifest, column).to_numpy() == 1
    frame = manifest[mask].copy()

    on_disk = [
        (cxr_dir / str(row.cxr_path)).is_file() and (ct_dir / str(row.ct_path)).is_file()
        for row in frame.itertuples()
    ]
    frame = frame[on_disk].reset_index(drop=True)

    lookup = split_lookup or {}
    frame["split"] = [lookup.get(str(p), "unknown") for p in frame["patient_id"]]

    def label(row: pd.Series) -> str:
        tb = "TB" if float(row.get("label_tb", 0) or 0) == 1 else "non-TB"
        res = row.get("label_resistance")
        if pd.isna(res):
            resistance = "resistance unlabelled"
        else:
            resistance = "MDR/XDR" if float(res) == 1 else "drug-sensitive"
        return (
            f"[{row['split']}] {str(row['patient_id'])[:8]} · {tb} · {resistance} · "
            f"{row.get('main_lineage', 'lineage ?')}"
        )

    frame["case_label"] = frame.apply(label, axis=1)
    order = {"validation": 0, "train": 1, "unknown": 2}
    frame = frame.sort_values(
        by="split", key=lambda s: s.map(lambda v: order.get(v, 3)), kind="stable"
    ).reset_index(drop=True)
    return frame


def load_case_arrays(row: pd.Series, cxr_dir: Path, ct_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load one patient's cached CXR and CT arrays.

    Args:
        row: A manifest row from :func:`find_full_cases`.
        cxr_dir: CXR cache directory.
        ct_dir: CT cache directory.

    Returns:
        ``(cxr, ct)`` - a 2-D CXR and a 3-D CT volume, both float32.

    Raises:
        FileNotFoundError: If either cached array is missing.
    """
    cxr_path = cxr_dir / str(row["cxr_path"])
    ct_path = ct_dir / str(row["ct_path"])
    for path in (cxr_path, ct_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    return np.load(cxr_path).astype(np.float32), np.load(ct_path).astype(np.float32)


def case_encodings(ckpt_path: Path) -> tuple[object | None, object | None, str]:
    """Load the clinical and genomic encodings saved beside a checkpoint.

    Args:
        ckpt_path: Path to the ``.pt`` file; the encodings sit in its directory.

    Returns:
        ``(clinical_encoding, genomic_encoding, note)``. Either encoding is
        ``None`` when its file is absent, and ``note`` explains what that means
        for the demonstration.
    """
    from src.data.manifest import load_encoding

    run_dir = Path(ckpt_path).parent
    clinical_path = run_dir / "clinical_encoding.json"
    genomic_path = run_dir / "genomic_encoding.json"

    clinical = load_encoding(clinical_path) if clinical_path.is_file() else None
    genomic = load_encoding(genomic_path) if genomic_path.is_file() else None

    if clinical is None or genomic is None:
        note = (
            f"missing encodings in {run_dir.name} "
            f"(clinical={'yes' if clinical else 'NO'}, genomic={'yes' if genomic else 'NO'})"
        )
    elif len(genomic.columns) < 10:
        note = (
            f"{run_dir.name} has only {len(genomic.columns)} genomic columns - this is a "
            "within-source run, whose collection contains no sequenced patients, so its "
            "genomic branch is legitimately dead. Pick a cross-site checkpoint for the "
            "four-modality demonstration."
        )
    else:
        note = (
            f"{run_dir.name}: {len(clinical.columns)} clinical and "
            f"{len(genomic.columns)} genomic features, as trained"
        )
    return clinical, genomic, note


# --------------------------------------------------------------------------- #
# serving helpers: accepting an uploaded CT, and choosing a model to serve with
# --------------------------------------------------------------------------- #

#: Lung window in Hounsfield units, and the cube edge. Must match
#: ``fetch_tbportals.convert_ct`` exactly: a volume windowed or scaled
#: differently from training data is a silent accuracy loss, not an error.
HU_WINDOW: tuple[float, float] = (-1000.0, 400.0)
CT_SIZE: int = 64


def load_ct_upload(path: Path, size: int = CT_SIZE) -> np.ndarray:
    """Read an uploaded CT study into the cube the CT encoder expects.

    Four input forms are accepted, because a demonstration should not require
    the presenter to pre-convert anything:

    * ``.npy`` - an already-preprocessed cube from ``data/processed/ct``. Used
      as-is after a shape check.
    * ``.nii`` / ``.nii.gz`` / ``.mha`` / ``.mhd`` - a single-file volume.
    * ``.zip`` - an archive of DICOM slices, i.e. a CT study as exported from
      PACS. Slices are ordered by geometry, never by filename.

    Everything but the ``.npy`` path is windowed to :data:`HU_WINDOW` and
    resampled to ``size**3``, reproducing the training-time conversion step
    for step.

    Args:
        path: The uploaded file on disk.
        size: Cube edge length.

    Returns:
        float32 array of shape ``(size, size, size)`` in [0, 1].

    Raises:
        ValueError: If the format is unsupported, or a ``.npy`` is not 3-D, or
            a zip holds no readable DICOM series.
    """
    suffixes = [s.lower() for s in path.suffixes]
    name = path.name.lower()

    if name.endswith(".npy"):
        arr = np.load(path).astype(np.float32)
        if arr.ndim != 3:
            raise ValueError(f"expected a 3-D volume in {path.name}, got shape {arr.shape}")
        return arr

    import SimpleITK as sitk

    if name.endswith(".zip"):
        import tempfile
        import zipfile

        tmp = Path(tempfile.mkdtemp(prefix="ct_upload_"))
        with zipfile.ZipFile(path) as zf:
            for member in zf.infolist():
                # Refuse absolute paths and traversal before extracting.
                target = Path(member.filename)
                if target.is_absolute() or ".." in target.parts:
                    continue
                zf.extract(member, tmp)
        reader = sitk.ImageSeriesReader()
        best: list[str] = []
        for folder in sorted({p.parent for p in tmp.rglob("*") if p.is_file()}):
            files = reader.GetGDCMSeriesFileNames(str(folder))
            if len(files) > len(best):
                best = list(files)
        if len(best) < 10:
            raise ValueError("no DICOM series with at least 10 slices found in that archive")
        reader.SetFileNames(best)
        image = reader.Execute()
    elif any(s in {".nii", ".mha", ".mhd", ".gz"} for s in suffixes):
        image = sitk.ReadImage(str(path))
    else:
        raise ValueError(
            f"unsupported CT format {path.suffix!r}; use .npy, .nii, .nii.gz, .mha or a .zip of DICOM slices"
        )

    vol = sitk.GetArrayFromImage(image).astype(np.float32)
    lo, hi = HU_WINDOW
    vol = (np.clip(vol, lo, hi) - lo) / (hi - lo)

    source = sitk.GetImageFromArray(vol)
    resampled = sitk.Resample(
        source,
        [size, size, size],
        sitk.Transform(),
        sitk.sitkLinear,
        source.GetOrigin(),
        [sz * sp / size for sz, sp in zip(source.GetSize(), source.GetSpacing())],
        source.GetDirection(),
        0.0,
        source.GetPixelID(),
    )
    return sitk.GetArrayFromImage(resampled).astype(np.float32)


def _trained_with(entry: dict, modality: str) -> bool:
    """Whether this checkpoint's training set contained the given modality.

    Read from the ``train_modalities`` block that each run writes into its
    ``summary.json``. A run predating that field is assumed to have had the
    modality, because refusing every older checkpoint would leave the portal
    with nothing to serve; the field is backfilled by
    ``scripts/record_train_modalities.py``.

    Args:
        entry: An entry from ``find_checkpoints``.
        modality: One of ``MODALITIES``.

    Returns:
        False only when the run positively records zero training examples
        carrying that modality.
    """
    import json as _json

    summary = Path(entry["path"]).parent / "summary.json"
    if not summary.is_file():
        return True
    try:
        counts = _json.loads(summary.read_text(encoding="utf-8")).get("train_modalities")
    except (OSError, ValueError):
        return True
    if not isinstance(counts, dict) or modality not in counts:
        return True
    return int(counts[modality]) > 0


def pick_model(
    available: list[dict],
    needs_genomic: bool,
    genomic_width: int = 24,
    needs_ct: bool = False,
) -> tuple[int, str]:
    """Choose which trained checkpoint should serve this particular patient.

    There is no single best model here, which is why the portal picks rather
    than asking. The most accurate checkpoint is a within-source run (AUC
    0.918), but its collection holds no sequenced patients, so its genomic
    branch is dead and it cannot serve a patient who has genomic data. A
    cross-site run scores lower on its own test site but carries the full
    24-column genomic schema.

    Args:
        available: Entries from ``find_checkpoints``, best AUC first.
        needs_genomic: Whether this patient supplied genomic features.
        genomic_width: Width the genomic encoder must accept.
        needs_ct: Whether this patient supplied a CT volume. The within-source
            runs score highest but their collections hold no CT at all, so
            their CT branch never received a gradient and sits at its
            initialisation; passing a volume through it would yield a number
            with nothing behind it.

    Returns:
        ``(index, reason)`` - the chosen entry and a one-line explanation to
        show the user.

    Raises:
        ValueError: If ``available`` is empty.
    """
    if not available:
        raise ValueError("no checkpoints available")

    if not needs_genomic:
        if not needs_ct:
            entry = available[0]
            return 0, (
                f"highest-accuracy model (AUC {entry['auc']:.3f}, {entry['regime']}) — "
                "no genomic data supplied, so nothing constrains the choice"
            )
        for i, entry in enumerate(available):
            if _trained_with(entry, "ct"):
                return i, (
                    f"best model whose training set contained CT "
                    f"(AUC {entry['auc']:.3f}, {entry['regime']}) — required because "
                    "this patient has a CT volume, and the higher-scoring "
                    "within-source runs hold no CT at all"
                )
        entry = available[0]
        return 0, (
            f"no checkpoint was trained with CT; falling back to AUC "
            f"{entry['auc']:.3f} and ignoring the CT volume"
        )

    import torch

    for i, entry in enumerate(available):
        run_dir = Path(entry["path"]).parent
        genomic_json = run_dir / "genomic_encoding.json"
        if not genomic_json.is_file():
            continue
        import json as _json

        columns = _json.loads(genomic_json.read_text(encoding="utf-8")).get("columns", [])
        if len(columns) != genomic_width:
            continue
        if needs_ct and not _trained_with(entry, "ct"):
            continue
        state = torch.load(entry["path"], map_location="cpu")
        if "model" in state and "encoders.cxr.net.conv1.weight" not in state:
            state = state["model"]
        if int(state["encoders.genomic.net.0.weight"].shape[1]) != genomic_width:
            continue
        return i, (
            f"best model carrying the full {genomic_width}-feature genomic schema "
            f"(AUC {entry['auc']:.3f}, {entry['regime']}) — required because this "
            "patient has genomic data"
        )

    entry = available[0]
    return 0, (
        f"no checkpoint carries a {genomic_width}-feature genomic schema; falling back to "
        f"AUC {entry['auc']:.3f} and ignoring the genomic input"
    )
