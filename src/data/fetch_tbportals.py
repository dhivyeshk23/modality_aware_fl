"""Verify, extract and convert TB Portals archives without filling the disk.

The CT archives total ~225 GB across 40 parts and the CXR archives ~61 GB
across 20. Extracting even a handful at once would exhaust the drive, so this
module works one part at a time:

    verify -> extract -> convert to a compact cache -> delete the extracted
    DICOMs (and optionally the archive) -> next part

A 64**3 float16 CT volume is ~0.5 MB against a ~1 GB DICOM series, and a
224x224 float16 CXR is ~100 KB, so the cache that survives is a tiny fraction
of what passes through.

Checksums are not optional here. A 3 GB zip truncated by a dropped transfer
very often still opens and extracts *partially*, which surfaces much later as
an unexplained shortfall in the manifest rather than as an error.

Usage::

    python -m src.data.fetch_tbportals verify  --archives data/raw/tbportals/cxr
    python -m src.data.fetch_tbportals process --archives data/raw/tbportals/cxr \\
        --kind cxr --out data/processed/cxr --interim data/interim/unpack
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

import numpy as np

__all__ = ["md5sum", "read_checksums", "verify_archives", "iter_parts", "process_part"]

_CHUNK = 1 << 20  # 1 MiB


# --------------------------------------------------------------------------- #
# checksums
# --------------------------------------------------------------------------- #


def md5sum(path: Path, chunk: int = _CHUNK) -> str:
    """Compute a file's MD5 without loading it into memory.

    Args:
        path: File to hash.
        chunk: Read size in bytes.

    Returns:
        Lower-case hex digest.
    """
    h = hashlib.md5()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def read_checksums(md5_csv: Path) -> dict[str, str]:
    """Load the ``filename,md5`` table shipped beside the archives.

    Args:
        md5_csv: Path to ``MD5.csv``.

    Returns:
        Mapping of archive file name to expected hex digest.

    Raises:
        FileNotFoundError: If the file is absent.
        ValueError: If the expected columns are missing.
    """
    if not md5_csv.is_file():
        raise FileNotFoundError(md5_csv)

    with md5_csv.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames or "filename" not in reader.fieldnames:
            raise ValueError(f"{md5_csv} has no 'filename' column")
        key = "md5" if "md5" in reader.fieldnames else reader.fieldnames[-1]
        return {r["filename"].strip(): r[key].strip().lower() for r in reader if r.get("filename")}


@dataclass(frozen=True)
class VerifyResult:
    """Outcome of checking one archive.

    Attributes:
        name: Archive file name.
        status: One of ``ok``, ``bad_md5``, ``missing``, ``no_checksum``,
            ``corrupt_zip``.
        detail: Extra context for a failure, else empty.
    """

    name: str
    status: str
    detail: str = ""

    @property
    def ok(self) -> bool:
        """True when the archive is present, hashed and structurally sound."""
        return self.status == "ok"


def verify_archives(
    archive_dir: Path,
    md5_csv: Path | None = None,
    pattern: str = "*.zip",
    deep: bool = True,
) -> list[VerifyResult]:
    """Check every archive in a directory against its published MD5.

    Args:
        archive_dir: Directory holding the downloaded ``.zip`` parts.
        md5_csv: Checksum table. Defaults to ``MD5.csv`` in ``archive_dir``.
        pattern: Glob for archives to check.
        deep: Also run ``ZipFile.testzip`` to catch internal CRC damage that a
            correct MD5 would already rule out, but which matters when no
            checksum is published for a part.

    Returns:
        One ``VerifyResult`` per archive found, in sorted name order.

    Raises:
        FileNotFoundError: If ``archive_dir`` does not exist.
    """
    archive_dir = Path(archive_dir)
    if not archive_dir.is_dir():
        raise FileNotFoundError(archive_dir)

    md5_path = Path(md5_csv) if md5_csv else archive_dir / "MD5.csv"
    try:
        expected = read_checksums(md5_path)
    except FileNotFoundError:
        expected = {}

    results: list[VerifyResult] = []
    for zp in sorted(archive_dir.glob(pattern)):
        want = expected.get(zp.name)
        if want is None:
            status, detail = "no_checksum", "not listed in MD5.csv"
        else:
            got = md5sum(zp)
            if got != want:
                results.append(VerifyResult(zp.name, "bad_md5", f"expected {want}, got {got}"))
                continue
            status, detail = "ok", ""

        if deep:
            try:
                with zipfile.ZipFile(zp) as zf:
                    broken = zf.testzip()
                if broken is not None:
                    status, detail = "corrupt_zip", f"bad CRC on {broken}"
            except zipfile.BadZipFile as exc:
                status, detail = "corrupt_zip", str(exc)

        results.append(VerifyResult(zp.name, status, detail))

    for name in expected:
        if not (archive_dir / name).exists():
            results.append(VerifyResult(name, "missing", "listed in MD5.csv, not on disk"))

    return sorted(results, key=lambda r: r.name)


# --------------------------------------------------------------------------- #
# streaming extraction
# --------------------------------------------------------------------------- #


def _safe_members(zf: zipfile.ZipFile) -> Iterator[zipfile.ZipInfo]:
    """Yield archive members that are safe to write to disk.

    Skips directory entries, absolute paths, and any path escaping the
    extraction root via ``..`` - these archives are downloaded data and are
    treated as untrusted input.

    Args:
        zf: Open archive.

    Yields:
        Members that may be extracted.
    """
    for info in zf.infolist():
        if info.is_dir():
            continue
        name = info.filename.replace("\\", "/")
        if name.startswith("/") or ".." in Path(name).parts:
            continue
        yield info


#: Glob selecting each modality's archives. CXR and CT parts are routinely
#: downloaded into one directory, and their names differ only in a substring
#: and the part count, so a generic ``*_of_*.zip`` would mix them and feed CT
#: slices to the CXR converter.
KIND_PATTERNS: dict[str, str] = {
    "cxr": "*CXR*_of_*.zip",
    "ct": "*CT*_of_*.zip",
}


def iter_parts(archive_dir: Path, pattern: str = "*_of_*.zip") -> list[Path]:
    """List archive parts in numeric order.

    Sorts on the ``NN_of_MM`` index rather than lexically, so part 2 precedes
    part 10.

    Args:
        archive_dir: Directory holding the parts.
        pattern: Glob identifying part archives. Pass a kind-specific pattern
            from ``KIND_PATTERNS`` when both modalities share a directory.

    Returns:
        Sorted list of paths.
    """
    import re

    def key(p: Path) -> tuple[int, str]:
        m = re.search(r"_(\d+)_of_(\d+)", p.name)
        return (int(m.group(1)) if m else 1 << 30, p.name)

    return sorted(Path(archive_dir).glob(pattern), key=key)


def process_part(
    archive: Path,
    interim: Path,
    convert: Callable[[Path, Path], int],
    out: Path,
    keep_archive: bool = True,
) -> int:
    """Extract one part, convert it to the cache, then clear the scratch space.

    The interim directory is removed on the way out whether or not conversion
    succeeded, so a failure cannot silently leave tens of gigabytes behind to
    break the next part.

    Args:
        archive: The ``.zip`` part to process.
        interim: Scratch directory for the unpacked DICOMs. Created fresh and
            deleted afterwards; must not hold anything else.
        convert: Callable ``(unpacked_root, out_dir) -> n_items`` that writes
            the compact cache.
        out: Destination directory for the cache.
        keep_archive: When False, delete the ``.zip`` after a successful
            conversion. Only do this once the cache is known good - the
            download is slow to repeat.

    Returns:
        Number of items the converter wrote.

    Raises:
        FileNotFoundError: If the archive does not exist.
        zipfile.BadZipFile: If the archive cannot be opened.
    """
    archive, interim, out = Path(archive), Path(interim), Path(out)
    if not archive.is_file():
        raise FileNotFoundError(archive)

    if interim.exists():
        shutil.rmtree(interim)
    interim.mkdir(parents=True)
    out.mkdir(parents=True, exist_ok=True)

    try:
        with zipfile.ZipFile(archive) as zf:
            for info in _safe_members(zf):
                target = interim / info.filename.replace("\\", "/")
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst, _CHUNK)

        written = convert(interim, out)
    finally:
        shutil.rmtree(interim, ignore_errors=True)

    if not keep_archive and written > 0:
        archive.unlink(missing_ok=True)

    return written


# --------------------------------------------------------------------------- #
# converters
# --------------------------------------------------------------------------- #


def convert_cxr(unpacked: Path, out: Path) -> int:
    """Convert every extracted CXR DICOM to a 224x224 float16 ``.npy``.

    Each output is named after the patient UUID and the DICOM stem so it can
    be joined back to the metadata CSV on ``series_instance_content_url``.
    Quality metrics are written alongside as a CSV row per image, so the gate's
    verdicts can later be compared against the dataset's own ``normal`` /
    ``outlier`` flag.

    Args:
        unpacked: Root of the extracted part.
        out: Destination for the ``.npy`` cache and ``quality.csv``.

    Returns:
        Number of images successfully converted.
    """
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from data.iqa import assess  # noqa: E402
    from data.preprocess_cxr import load_cxr, preprocess  # noqa: E402

    rows: list[dict[str, object]] = []
    n = 0
    # Not *.dcm: ~0.8 % of TB Portals files carry no extension at all, or an
    # arbitrary one such as "mni123-24,10,2016". Globbing by suffix silently
    # drops them, so every regular file is offered to the loader instead.
    for dcm in sorted(p for p in unpacked.rglob("*") if p.is_file()):
        rel = dcm.relative_to(unpacked).as_posix()
        try:
            loaded = load_cxr(dcm)
            report = assess(loaded.pixels)
            arr = preprocess(loaded.pixels)
        except Exception as exc:  # noqa: BLE001 - one bad file must not stop the run
            rows.append({"path": rel, "error": type(exc).__name__, "detail": str(exc)[:120]})
            continue

        name = f"{rel.split('/')[0]}__{dcm.stem}.npy"
        np.save(out / name, arr.astype(np.float16))
        rows.append({"path": rel, "cache": name, "error": "", **loaded.to_dict(), **report.to_dict()})
        n += 1

    if rows:
        qc = out / "quality.csv"
        fields: list[str] = []
        for r in rows:
            for k in r:
                if k not in fields:
                    fields.append(k)
        write_header = not qc.exists()
        with qc.open("a", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
            if write_header:
                w.writeheader()
            w.writerows(rows)

    return n


def convert_ct(unpacked: Path, out: Path, size: int = 64) -> int:
    """Convert each extracted CT series to a lung-windowed ``size**3`` volume.

    A series is any directory containing DICOM slices. Slices are read with
    SimpleITK, which sorts them by geometry rather than file name - file order
    is not reliable here. Intensities are clipped to a lung window of
    [-1000, 400] HU before scaling, so soft tissue and bone do not compress the
    range the lung parenchyma occupies.

    Args:
        unpacked: Root of the extracted part.
        out: Destination for the ``.npy`` cache.
        size: Edge length of the output cube.

    Returns:
        Number of series successfully converted.
    """
    import SimpleITK as sitk

    # Any directory holding files may be a series: extensions are unreliable
    # here, and GetGDCMSeriesFileNames identifies DICOM by content anyway.
    series_dirs = sorted({p.parent for p in unpacked.rglob("*") if p.is_file()})
    reader = sitk.ImageSeriesReader()
    n = 0

    for d in series_dirs:
        try:
            files = reader.GetGDCMSeriesFileNames(str(d))
            if len(files) < 10:  # too few slices to be a usable volume
                continue
            reader.SetFileNames(files)
            vol = sitk.GetArrayFromImage(reader.Execute()).astype(np.float32)

            vol = np.clip(vol, -1000.0, 400.0)
            vol = (vol + 1000.0) / 1400.0

            z = sitk.GetImageFromArray(vol)
            resampled = sitk.Resample(
                z,
                [size, size, size],
                sitk.Transform(),
                sitk.sitkLinear,
                z.GetOrigin(),
                [sz * sp / size for sz, sp in zip(z.GetSize(), z.GetSpacing())],
                z.GetDirection(),
                0.0,
                z.GetPixelID(),
            )
            cube = sitk.GetArrayFromImage(resampled).astype(np.float16)
        except Exception:  # noqa: BLE001 - skip unreadable series, keep going
            continue

        rel = d.relative_to(unpacked).as_posix().split("/")
        np.save(out / f"{rel[0]}__{rel[-1]}.npy", cube)
        n += 1

    return n


# --------------------------------------------------------------------------- #
# cli
# --------------------------------------------------------------------------- #


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point.

    Args:
        argv: Argument list; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit status: 0 on success, 1 if any archive failed verification.
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    v = sub.add_parser("verify", help="check archives against MD5.csv")
    v.add_argument("--archives", required=True, type=Path)
    v.add_argument("--md5", type=Path, default=None)
    v.add_argument("--quick", action="store_true", help="skip the zip CRC pass")

    p = sub.add_parser("process", help="extract, convert and clean up, part by part")
    p.add_argument("--archives", required=True, type=Path)
    p.add_argument("--kind", required=True, choices=["cxr", "ct"])
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--interim", required=True, type=Path)
    p.add_argument("--parts", default="", help="e.g. 1-6 or 1,3,5; default all present")
    p.add_argument("--pattern", default="", help="override the archive glob; defaults by --kind")
    p.add_argument("--delete-archives", action="store_true", help="remove each zip once converted")

    a = ap.parse_args(argv)

    if a.cmd == "verify":
        results = verify_archives(a.archives, a.md5, deep=not a.quick)
        if not results:
            print("no archives found in", a.archives)
            return 1
        width = max(len(r.name) for r in results)
        for r in results:
            mark = "OK  " if r.ok else "FAIL"
            print(f"{mark} {r.name:<{width}}  {r.status}{('  ' + r.detail) if r.detail else ''}")
        bad = [r for r in results if not r.ok]
        print(f"\n{len(results) - len(bad)}/{len(results)} archives verified")
        if bad:
            print("re-download:", ", ".join(r.name for r in bad))
        return 1 if bad else 0

    wanted: set[int] | None = None
    if a.parts:
        wanted = set()
        for chunk in a.parts.split(","):
            if "-" in chunk:
                lo, hi = chunk.split("-")
                wanted.update(range(int(lo), int(hi) + 1))
            else:
                wanted.add(int(chunk))

    import re

    convert = convert_cxr if a.kind == "cxr" else convert_ct
    pattern = a.pattern or KIND_PATTERNS[a.kind]
    parts = iter_parts(a.archives, pattern)

    skipped = [p.name for p in iter_parts(a.archives) if p not in parts]
    if skipped:
        print(f"ignoring {len(skipped)} archive(s) of another modality, e.g. {skipped[0]}")
    if not parts:
        print(f"no archives matching {pattern!r} in {a.archives}")
        return 1

    total = 0
    for part in parts:
        m = re.search(r"_(\d+)_of_", part.name)
        idx = int(m.group(1)) if m else -1
        if wanted is not None and idx not in wanted:
            continue
        print(f"[part {idx:02d}] {part.name} ...", flush=True)
        written = process_part(
            part, a.interim, convert, a.out, keep_archive=not a.delete_archives
        )
        total += written
        print(f"[part {idx:02d}] wrote {written} items (running total {total})", flush=True)

    print(f"\ndone: {total} items cached in {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
