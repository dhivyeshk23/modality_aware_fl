"""Convert the public CXR sets into the same cache and manifest format.

Shenzhen and Montgomery are the only sources in this project that contain
TB-positive *and* TB-negative X-rays acquired at the same institution on the
same equipment. That matters more than their size: a negative class drawn from
a different hospital lets the model separate the classes by scanner signature
instead of by pathology, and it will, because that is the easier problem.

Both sets follow the NLM convention::

    CHNCXR_0001_0.png   trailing 0 -> normal, 1 -> TB
    MCUCXR_0001_1.png

with a free-text clinical note per image in ``ClinicalReadings/``, giving sex
and age. Those two fields overlap with TB Portals, so the clinical encoder
sees the same features on both sides rather than a block of zeros that would
identify the source.
"""

from __future__ import annotations

import argparse
import csv
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = ["PublicCase", "parse_label", "parse_clinical", "find_cases", "convert_public"]

#: Filename pattern: prefix, numeric id, trailing label digit.
_NAME = re.compile(r"^(?P<prefix>[A-Za-z]+)_(?P<id>\d+)_(?P<label>[01])$")

#: Source name inferred from the filename prefix.
_PREFIX_SOURCE = {"CHNCXR": "shenzhen", "MCUCXR": "montgomery"}


@dataclass(frozen=True)
class PublicCase:
    """One public-dataset X-ray and whatever metadata came with it.

    Attributes:
        path: Image file.
        case_id: Identifier, e.g. ``CHNCXR_0001``.
        source: ``shenzhen`` or ``montgomery``.
        label_tb: 1 for TB, 0 for normal.
        sex: ``Male``, ``Female`` or ``""`` when unparsed.
        age: Age in years, or ``None``.
        note: Raw clinical text, kept for audit.
    """

    path: Path
    case_id: str
    source: str
    label_tb: int
    sex: str = ""
    age: float | None = None
    note: str = ""


def parse_label(stem: str) -> tuple[str, str, int] | None:
    """Pull source, case id and TB label out of an NLM-style filename.

    Args:
        stem: File name without extension, e.g. ``CHNCXR_0001_0``.

    Returns:
        Tuple of ``(source, case_id, label)``, or ``None`` if the name does
        not follow the convention.
    """
    m = _NAME.match(stem)
    if not m:
        return None
    prefix = m.group("prefix").upper()
    source = _PREFIX_SOURCE.get(prefix, prefix.lower())
    return source, f"{prefix}_{m.group('id')}", int(m.group("label"))


def parse_clinical(text: str) -> tuple[str, float | None]:
    """Extract sex and age from an NLM clinical reading.

    The notes are free text and inconsistent across the two collections -
    ``"Patient's Sex: M"``, ``"female"``, ``"56 years"``, ``"056Y"`` all occur.
    Anything unrecognised returns empty rather than a guess.

    Args:
        text: Contents of the ``.txt`` note.

    Returns:
        Tuple of sex (``Male``/``Female``/``""``) and age in years or ``None``.
    """
    lowered = text.lower()

    sex = ""
    if re.search(r"\bfemale\b|\bsex\s*[:\-]?\s*f\b|\bf\s*/", lowered):
        sex = "Female"
    elif re.search(r"\bmale\b|\bsex\s*[:\-]?\s*m\b|\bm\s*/", lowered):
        sex = "Male"

    age: float | None = None
    for pattern in (r"(\d{1,3})\s*(?:years?|yrs?|yo)\b", r"\b0?(\d{2,3})\s*y\b", r"age\s*[:\-]?\s*(\d{1,3})"):
        m = re.search(pattern, lowered)
        if m:
            value = float(m.group(1))
            if 0 < value < 120:
                age = value
                break

    return sex, age


def find_cases(root: Path) -> list[PublicCase]:
    """Walk an extracted public dataset and collect its cases.

    Args:
        root: Directory to search recursively.

    Returns:
        Cases found, sorted by id. Files not matching the naming convention
        are skipped silently - these archives contain masks and notes too.
    """
    root = Path(root)
    notes: dict[str, Path] = {}
    for txt in root.rglob("*.txt"):
        parsed = parse_label(txt.stem)
        if parsed:
            notes[parsed[1]] = txt

    cases: list[PublicCase] = []
    seen: set[str] = set()
    for img in sorted(root.rglob("*")):
        if not img.is_file() or img.suffix.lower() not in {".png", ".jpg", ".jpeg", ".dcm"}:
            continue
        # Skip segmentation masks, which share the image naming convention.
        if any(part.lower() in {"masks", "mask", "leftmask", "rightmask"} for part in img.parts):
            continue
        parsed = parse_label(img.stem)
        if not parsed:
            continue
        source, case_id, label = parsed
        if case_id in seen:
            continue
        seen.add(case_id)

        sex, age, note = "", None, ""
        if case_id in notes:
            try:
                note = notes[case_id].read_text(encoding="utf-8", errors="ignore").strip()
                sex, age = parse_clinical(note)
            except OSError:
                pass

        cases.append(PublicCase(img, case_id, source, label, sex, age, note))

    return cases


#: Folder names that denote each class, for datasets labelled by directory.
_FOLDER_LABELS: dict[str, int] = {
    "tuberculosis": 1,
    "tb": 1,
    "normal": 0,
    "healthy": 0,
}


def find_cases_by_folder(root: Path, source: str) -> list[PublicCase]:
    """Collect cases from a dataset whose label is its parent folder name.

    The TB Chest Radiography Database and similar Kaggle collections store
    ``Normal/`` and ``Tuberculosis/`` directories rather than encoding the
    label in the file name.

    **Provenance warning.** In that database the TB images come from NLM and
    Belarus collections while the normal images are drawn from the RSNA
    pneumonia challenge - a different population on different equipment. A
    model can separate those two groups on acquisition characteristics alone.
    Use this source to add training volume, but evaluate on a within-source
    split such as Shenzhen or Montgomery, and report the two separately.

    Args:
        root: Directory to search recursively.
        source: Name recorded as the client/source for these cases.

    Returns:
        Cases found, with no clinical metadata (these datasets ship none).
    """
    root = Path(root)
    cases: list[PublicCase] = []
    for img in sorted(root.rglob("*")):
        if not img.is_file() or img.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            continue
        if any(p.lower() in {"masks", "mask"} for p in img.parts):
            continue

        label: int | None = None
        for part in reversed(img.parts[:-1]):
            key = part.strip().lower()
            if key in _FOLDER_LABELS:
                label = _FOLDER_LABELS[key]
                break
        if label is None:
            continue

        cases.append(PublicCase(img, img.stem, source, label))

    return cases


def convert_public(root: Path, out: Path, manifest_csv: Path, by_folder: str = "") -> dict[str, int]:
    """Convert a public dataset to the shared ``.npy`` cache and a manifest.

    Images pass through the same quality gate and preprocessing as TB Portals,
    so that no systematic difference in scaling or contrast distinguishes the
    two sources. Rejected images are cached anyway but marked, leaving the
    decision to drop them to the manifest builder.

    Args:
        root: Extracted dataset directory.
        out: Destination for the ``.npy`` cache.
        manifest_csv: CSV to write, one row per case.
        by_folder: When non-empty, label cases by parent folder name and
            record this string as the source, instead of parsing file names.

    Returns:
        Counts keyed by ``total``, ``converted``, ``failed``, ``tb``,
        ``normal``, and one entry per source.

    Raises:
        FileNotFoundError: If ``root`` does not exist.
    """
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from data.iqa import assess  # noqa: E402
    from data.preprocess_cxr import load_cxr, preprocess  # noqa: E402

    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(root)

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cases = find_cases_by_folder(root, by_folder) if by_folder else find_cases(root)

    rows: list[dict[str, object]] = []
    counts = {"total": len(cases), "converted": 0, "failed": 0, "tb": 0, "normal": 0}

    for case in cases:
        try:
            loaded = load_cxr(case.path)
            report = assess(loaded.pixels)
            arr = preprocess(loaded.pixels)
        except Exception as exc:  # noqa: BLE001
            counts["failed"] += 1
            rows.append({"case_id": case.case_id, "source": case.source, "error": f"{type(exc).__name__}: {exc}"[:150]})
            continue

        name = f"{case.source}__{case.case_id}.npy"
        np.save(out / name, arr.astype(np.float16))
        counts["converted"] += 1
        counts["tb" if case.label_tb else "normal"] += 1
        counts[case.source] = counts.get(case.source, 0) + 1

        rows.append(
            {
                "patient_id": f"{case.source}_{case.case_id}",
                "condition_id": f"{case.source}_{case.case_id}",
                "source": case.source,
                "client": case.source,
                "cxr_path": name,
                "cxr_quality": report.verdict.value,
                "cxr_modality": loaded.modality or "PNG",
                "label_tb": case.label_tb,
                "label_resistance": "",
                "age_of_onset": "" if case.age is None else case.age,
                "sex": case.sex,
                "bmi": "",
                "case_definition": "New" if case.label_tb else "",
                "has_genomic": 0,
                "has_cxr": 1,
                "has_ct": 0,
                "has_clinical": int(bool(case.sex) or case.age is not None),
                "ct_path": "",
                "error": "",
            }
        )

    if rows:
        fields: list[str] = []
        for r in rows:
            for k in r:
                if k not in fields:
                    fields.append(k)
        manifest_csv = Path(manifest_csv)
        manifest_csv.parent.mkdir(parents=True, exist_ok=True)
        with manifest_csv.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)

    return counts


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point.

    Args:
        argv: Argument list; defaults to ``sys.argv[1:]``.

    Returns:
        Exit status.
    """
    ap = argparse.ArgumentParser(description="Convert public CXR datasets")
    ap.add_argument("--root", required=True, type=Path, help="extracted dataset directory")
    ap.add_argument("--out", type=Path, default=Path("data/processed/cxr_public"))
    ap.add_argument("--manifest", type=Path, default=Path("data/processed/manifest_public.csv"))
    ap.add_argument("--by-folder", default="", help="label by parent folder; value is the source name")
    a = ap.parse_args(argv)

    counts = convert_public(a.root, a.out, a.manifest, by_folder=a.by_folder)
    print(f"cases found : {counts['total']}")
    print(f"converted   : {counts['converted']}  (failed {counts['failed']})")
    print(f"  TB        : {counts['tb']}")
    print(f"  normal    : {counts['normal']}")
    for key in ("shenzhen", "montgomery", a.by_folder):
        if key in counts:
            print(f"  {key:10}: {counts[key]}")
    print(f"manifest    : {a.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
