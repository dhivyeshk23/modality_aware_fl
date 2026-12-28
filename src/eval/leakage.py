"""Audit the splits for patient and image leakage.

Three independent checks, from cheapest to strictest:

1. **Patient identity.** No ``patient_id`` may appear in more than one split.
   This is the check that matters for TB Portals, where one patient can own
   several CXRs and several CT series taken over months of treatment; if two
   films of the same chest land either side of the split, the test score is
   partly a memory test.

2. **File identity.** No cached array path may appear in more than one split,
   and no two manifest rows may point at the same file. A duplicate path means
   two patient records resolve to one image, which would defeat check 1.

3. **Image content.** This is the check that can actually fail on *this*
   corpus: the ``tbdb`` Kaggle collection sources its TB images from NLM, and
   Shenzhen and Montgomery are NLM collections, so a held-out test image may
   well sit inside the training set under a different name.

   It runs in two stages, and the second stage is not optional. A 64-bit
   difference hash is only a *candidate generator* here. Measured on 400
   random images from this corpus, the distance between two unrelated chest
   films has median 21 bits but a 1st percentile of 8, and 0.19% of random
   pairs land within 5 bits - every chest film shares the same coarse layout
   of dark lung fields either side of a bright mediastinum. Taking the nearest
   of 9,455 training hashes, almost every test image therefore has *some*
   neighbour inside a small radius, and a hash-only audit reports about half
   the test set as leaked when none of it is.

   So every hash candidate is confirmed at pixel level: both cached arrays are
   z-scored and correlated, and only a correlation at or above
   ``CONFIRM_CORRELATION`` counts as a duplicate. Two films of the same chest
   survive resizing and re-encoding with a correlation near 1.0; two different
   patients do not.

Run it for whichever split the experiment used::

    python -m src.eval.leakage --test-source shenzhen
    python -m src.eval.leakage --within-source --test-source shenzhen

The exit status is 1 if any check fails, so it can gate a run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = ["dhash", "hash_frame", "content_overlap", "audit_splits"]

#: Hamming radius used to *propose* duplicate candidates. Deliberately
#: generous: recall matters here because stage two throws the false ones out.
NEAR_DUPLICATE_BITS: int = 8

#: Pixel correlation at or above which a candidate is confirmed a duplicate.
#: Unrelated chest films in this corpus correlate around 0.5-0.8; the same
#: film resized and re-encoded correlates above 0.99.
CONFIRM_CORRELATION: float = 0.95

_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def dhash(image: np.ndarray, size: int = 8) -> np.uint64:
    """Compute a 64-bit difference hash of a greyscale image.

    Resizes to ``(size, size + 1)`` and sets one bit per horizontal
    neighbour comparison. Invariant to overall brightness and scale, which is
    what makes it a duplicate detector rather than an equality test.

    Args:
        image: 2-D array, any dtype or range.
        size: Hash side length; 8 gives 64 bits.

    Returns:
        The hash, packed into a ``uint64``.
    """
    import cv2

    small = cv2.resize(
        image.astype(np.float32), (size + 1, size), interpolation=cv2.INTER_AREA
    )
    bits = (small[:, 1:] > small[:, :-1]).reshape(-1)
    packed = np.uint64(0)
    for bit in bits:
        packed = np.uint64(packed << np.uint64(1)) | np.uint64(bool(bit))
    return packed


def hash_frame(frame: pd.DataFrame, cxr_dir: Path) -> tuple[np.ndarray, list[str]]:
    """Hash every cached CXR referenced by a manifest frame.

    Args:
        frame: Manifest rows.
        cxr_dir: Directory holding the ``.npy`` cache.

    Returns:
        ``(hashes, paths)`` for the rows whose file was found on disk.
    """
    hashes: list[np.uint64] = []
    kept: list[str] = []
    for rel in frame["cxr_path"].dropna().astype(str):
        path = cxr_dir / rel
        if not path.exists():
            continue
        try:
            arr = np.load(path)
        except (ValueError, OSError):
            continue
        if arr.ndim == 3:
            arr = arr[arr.shape[0] // 2] if arr.shape[0] < arr.shape[-1] else arr[..., 0]
        hashes.append(dhash(arr))
        kept.append(rel)
    return np.array(hashes, dtype=np.uint64), kept


def _hamming(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise Hamming distance between two uint64 hash arrays."""
    xor = np.bitwise_xor(a[:, None], b[None, :]).view(np.uint8)
    return _POPCOUNT[xor].reshape(len(a), len(b), 8).sum(axis=2)


def _flat(path: Path, size: int = 64) -> np.ndarray | None:
    """Load a cached array as a z-scored flat vector for correlation."""
    import cv2

    try:
        arr = np.load(path)
    except (ValueError, OSError):
        return None
    if arr.ndim == 3:
        arr = arr[arr.shape[0] // 2] if arr.shape[0] < arr.shape[-1] else arr[..., 0]
    small = cv2.resize(arr.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)
    flat = small.reshape(-1)
    sd = float(flat.std())
    if sd < 1e-8:
        return None
    return (flat - float(flat.mean())) / sd


def correlation(a: Path, b: Path) -> float:
    """Pearson correlation between two cached images, or ``nan`` if unreadable."""
    fa, fb = _flat(a), _flat(b)
    if fa is None or fb is None:
        return float("nan")
    return float(np.dot(fa, fb) / len(fa))


def content_overlap(
    test: pd.DataFrame,
    train: pd.DataFrame,
    cxr_dir: Path,
    radius: int = NEAR_DUPLICATE_BITS,
    confirm: float = CONFIRM_CORRELATION,
) -> dict:
    """Find test images that are pixel-level duplicates of training images.

    Stage one proposes candidates by difference hash; stage two confirms each
    by pixel correlation. Only confirmed pairs are counted as leakage - see
    the module docstring for why the hash alone is not enough.

    Args:
        test: Test split rows.
        train: Training split rows (val may be concatenated in).
        cxr_dir: Cache directory.
        radius: Hamming radius used to propose candidates.
        confirm: Correlation at or above which a candidate is a duplicate.

    Returns:
        Dict with candidate and confirmed counts, the strongest correlations
        found, and up to 20 confirmed examples.
    """
    th, tp = hash_frame(test, cxr_dir)
    rh, rp = hash_frame(train, cxr_dir)
    empty = {
        "n_test_hashed": int(len(th)),
        "n_train_hashed": int(len(rh)),
        "radius": int(radius),
        "confirm_correlation": float(confirm),
        "hash_candidates": 0,
        "confirmed": 0,
        "max_correlation": None,
        "top_correlations": [],
        "examples": [],
    }
    if not len(th) or not len(rh):
        return empty

    candidates = 0
    confirmed: list[dict] = []
    best_corr: list[dict] = []
    for start in range(0, len(th), 256):
        block = th[start : start + 256]
        dist = _hamming(block, rh)
        for offset in range(len(block)):
            near = np.flatnonzero(dist[offset] <= radius)
            if not len(near):
                continue
            candidates += len(near)
            # Only the closest few are worth a pixel comparison.
            order = near[np.argsort(dist[offset][near])][:12]
            for j in order:
                corr = correlation(cxr_dir / tp[start + offset], cxr_dir / rp[int(j)])
                if np.isnan(corr):
                    continue
                pair = {
                    "test": tp[start + offset],
                    "train": rp[int(j)],
                    "bits": int(dist[offset][int(j)]),
                    "corr": round(corr, 4),
                }
                best_corr.append(pair)
                if corr >= confirm:
                    confirmed.append(pair)
                    break

    best_corr.sort(key=lambda d: -d["corr"])
    return {
        **empty,
        "hash_candidates": int(candidates),
        "confirmed": len(confirmed),
        "max_correlation": best_corr[0]["corr"] if best_corr else None,
        "top_correlations": best_corr[:10],
        "examples": confirmed[:20],
    }


def audit_splits(
    splits: dict[str, pd.DataFrame],
    cxr_dir: Path,
    ct_dir: Path,
    radius: int = NEAR_DUPLICATE_BITS,
    confirm: float = CONFIRM_CORRELATION,
) -> dict:
    """Run all three checks over a train/val/test split.

    Args:
        splits: Frames keyed ``train``, ``val``, ``test``.
        cxr_dir: CXR cache directory.
        ct_dir: CT cache directory (checked for path reuse only).
        radius: Hamming radius used to propose candidates.
        confirm: Correlation at or above which a candidate is a duplicate.

    Returns:
        A report dict; ``report["passed"]`` is False if anything leaked.
    """
    report: dict = {"sizes": {k: int(len(v)) for k, v in splits.items()}}

    # 1. Patient identity.
    ids = {k: set(v["patient_id"].astype(str)) for k, v in splits.items()}
    pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    report["patient_overlap"] = {
        f"{a}|{b}": sorted(ids[a] & ids[b])[:20] for a, b in pairs
    }
    report["patient_overlap_counts"] = {
        f"{a}|{b}": len(ids[a] & ids[b]) for a, b in pairs
    }

    # 2. File identity.
    file_dupes: dict[str, int] = {}
    for column in ("cxr_path", "ct_path"):
        paths = {
            k: v[column].dropna().astype(str).tolist() for k, v in splits.items()
        }
        for a, b in pairs:
            file_dupes[f"{column}:{a}|{b}"] = len(set(paths[a]) & set(paths[b]))
        allp = [p for v in paths.values() for p in v]
        file_dupes[f"{column}:repeated_rows"] = len(allp) - len(set(allp))
    report["file_overlap_counts"] = file_dupes

    # 3. Image content, test against train+val.
    seen = pd.concat([splits["train"], splits["val"]], ignore_index=True)
    report["content"] = content_overlap(
        splits["test"], seen, cxr_dir, radius=radius, confirm=confirm
    )

    report["passed"] = (
        all(c == 0 for c in report["patient_overlap_counts"].values())
        and all(c == 0 for c in file_dupes.values())
        and report["content"]["confirmed"] == 0
    )
    return report


def main() -> int:
    """CLI entry point. Returns a process exit status."""
    from ..run_experiments import build_splits, build_within_source_splits

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", default="data/processed/manifest_all.csv")
    ap.add_argument("--cxr-dir", default="data/processed/cxr")
    ap.add_argument("--ct-dir", default="data/processed/ct")
    ap.add_argument("--test-source", default="shenzhen")
    ap.add_argument("--within-source", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--radius", type=int, default=NEAR_DUPLICATE_BITS,
                    help="Hamming radius for proposing duplicate candidates")
    ap.add_argument("--confirm", type=float, default=CONFIRM_CORRELATION,
                    help="pixel correlation at or above which a candidate is confirmed")
    ap.add_argument("--out", default=None, help="write the report here as JSON")
    a = ap.parse_args()

    manifest = pd.read_csv(a.manifest)
    if a.within_source:
        splits = build_within_source_splits(manifest, source=a.test_source, seed=a.seed)
    else:
        splits = build_splits(manifest, test_source=a.test_source, seed=a.seed)

    report = audit_splits(
        splits, Path(a.cxr_dir), Path(a.ct_dir), radius=a.radius, confirm=a.confirm
    )

    print(f"split: {'within' if a.within_source else 'cross'}-source, "
          f"test={a.test_source}, sizes={report['sizes']}")
    print("\npatient id overlap")
    for key, count in report["patient_overlap_counts"].items():
        print(f"  {key:<12} {count}")
    print("\ncached file overlap")
    for key, count in report["file_overlap_counts"].items():
        print(f"  {key:<28} {count}")
    content = report["content"]
    print(f"\nimage content (dhash radius {a.radius} bits, then pixel correlation)")
    print(f"  hashed {content['n_test_hashed']} test / {content['n_train_hashed']} seen")
    print(f"  hash candidates     {content['hash_candidates']}  (not leakage by itself)")
    print(f"  confirmed duplicates {content['confirmed']}  (corr >= {a.confirm})")
    print(f"  strongest correlation found: {content['max_correlation']}")
    for ex in (content["examples"] or content["top_correlations"])[:5]:
        tag = "DUPLICATE" if ex["corr"] >= a.confirm else "distinct "
        print(f"    {tag} corr {ex['corr']:.3f} ({ex['bits']:>2} bits)  "
              f"{ex['test']}  ~  {ex['train']}")
    print(f"\nPASSED: {report['passed']}")

    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"wrote {a.out}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
