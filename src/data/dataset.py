"""Torch dataset over the manifest, and the split into federated clients.

A sample is a patient, not an image. Whichever modalities that patient has are
loaded from the ``.npy`` caches; the rest come back as ``None`` with their
presence flag cleared, which is what the gating network consumes.

Two rules here exist to stop the model learning something other than disease:

* **Splitting is by patient, never by image.** A patient with several X-rays
  whose films straddle train and test would let the model recognise the
  patient rather than the pathology.
* **Normalisation statistics come from the training split only**, and are
  shared across clients. Per-client statistics would encode which site a
  patient came from directly into the input.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from .manifest import encode_clinical

__all__ = ["Sample", "TBDataset", "collate", "split_by_patient", "make_clients", "client_loaders"]

#: Modality order, matching ``src.models.fusion.MODALITIES``.
_ORDER = ("cxr", "ct", "clinical", "genomic")


def _augment_cxr(arr: np.ndarray) -> np.ndarray:
    """Augment one X-ray, heavily on photometry and lightly on geometry.

    The augmentation is deliberately lopsided. Measured on this corpus, a
    classifier can identify which collection an image came from with ~0.80
    accuracy against a 0.41 baseline, and the cue is **intensity and texture**
    - digitisation response, film grain, scanner transfer curve - not framing
    or anatomy. Mild brightness jitter does not disturb that; aggressive gamma,
    contrast, grain and blur do, because they force the encoder to find
    features that survive a wide range of acquisition conditions.

    Geometry stays gentle. Horizontal flip in particular is **never** applied:
    it puts the cardiac silhouette on the wrong side, inverts the radiological
    left/right convention, and TB is not a left-right symmetric disease.

    Args:
        arr: ``(H, W)`` float32 image in [0, 1].

    Returns:
        An augmented copy in [0, 1].
    """
    rng = np.random

    # --- photometry: the part that matters here -------------------------
    if rng.rand() < 0.8:  # gamma: reshapes the whole transfer curve
        arr = np.power(np.clip(arr, 1e-4, 1.0), rng.uniform(0.6, 1.6))
    if rng.rand() < 0.8:  # contrast about the image mean, plus brightness
        mean = float(arr.mean())
        arr = (arr - mean) * rng.uniform(0.7, 1.4) + mean + rng.uniform(-0.12, 0.12)
    if rng.rand() < 0.4:  # grain, as digitised film carries
        arr = arr + rng.normal(0.0, rng.uniform(0.01, 0.05), arr.shape)
    if rng.rand() < 0.3:  # defocus / scanner softness
        import cv2

        arr = cv2.GaussianBlur(arr.astype(np.float32), (0, 0), rng.uniform(0.4, 1.6))
    if rng.rand() < 0.2:  # local contrast equalisation, varying strength
        import cv2

        as_u8 = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
        clahe = cv2.createCLAHE(clipLimit=float(rng.uniform(1.0, 4.0)), tileGridSize=(8, 8))
        arr = clahe.apply(as_u8).astype(np.float32) / 255.0

    # --- geometry: gentle ------------------------------------------------
    if rng.rand() < 0.5:
        arr = np.roll(arr, rng.randint(-14, 15, size=2), axis=(0, 1))
    if rng.rand() < 0.3:
        import cv2

        h, w = arr.shape
        angle = float(rng.uniform(-7.0, 7.0))
        scale = float(rng.uniform(0.94, 1.06))
        matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
        arr = cv2.warpAffine(
            arr.astype(np.float32), matrix, (w, h),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
        )

    return np.clip(arr, 0.0, 1.0).astype(np.float32)


@dataclass
class Sample:
    """One patient's available modalities and labels.

    Attributes:
        cxr: ``(1, 224, 224)`` float32, or ``None``.
        ct: ``(1, 64, 64, 64)`` float32, or ``None``.
        clinical: ``(f,)`` float32, or ``None``.
        genomic: ``(g,)`` float32, or ``None``.
        mask: ``(4,)`` float32 presence flags in ``_ORDER``.
        label_tb: 0 or 1.
        label_resistance: 0, 1, or ``-1`` when undefined (masked from the loss).
        patient_id: Identifier, for tracing a prediction back to a case.
        client: Site name this patient belongs to.
    """

    cxr: torch.Tensor | None
    ct: torch.Tensor | None
    clinical: torch.Tensor | None
    genomic: torch.Tensor | None
    mask: torch.Tensor
    label_tb: int
    label_resistance: int
    patient_id: str
    client: str


class TBDataset(Dataset):
    """Patient-level dataset backed by the ``.npy`` caches.

    Attributes:
        frame: The manifest rows this dataset serves.
        clinical_dim: Width of the clinical feature matrix.
        genomic_dim: Width of the genomic feature vector.
    """

    def __init__(
        self,
        frame: pd.DataFrame,
        cxr_dir: Path,
        ct_dir: Path | None = None,
        clinical: np.ndarray | None = None,
        genomic: np.ndarray | None = None,
        augment: bool = False,
    ) -> None:
        """Wrap a slice of the manifest.

        Args:
            frame: Manifest rows, one per patient.
            cxr_dir: Directory holding the CXR ``.npy`` cache.
            ct_dir: Directory holding the CT ``.npy`` cache, if any.
            clinical: Pre-encoded clinical matrix aligned to ``frame``. When
                ``None`` it is built from the frame, which is only correct for
                a frame already standardised against the training split.
            genomic: Pre-encoded genomic matrix aligned to ``frame``.
            augment: Apply light train-time augmentation to X-rays.

        Raises:
            ValueError: If a provided feature matrix does not align with
                ``frame``.
        """
        self.frame = frame.reset_index(drop=True)
        self.cxr_dir = Path(cxr_dir)
        self.ct_dir = Path(ct_dir) if ct_dir else None
        self.augment = augment

        if clinical is None:
            clinical, _ = encode_clinical(self.frame)
        if len(clinical) != len(self.frame):
            raise ValueError(f"clinical matrix has {len(clinical)} rows, frame has {len(self.frame)}")
        self.clinical = clinical.astype(np.float32)

        if genomic is None:
            genomic = np.zeros((len(self.frame), 1), dtype=np.float32)
        if len(genomic) != len(self.frame):
            raise ValueError(f"genomic matrix has {len(genomic)} rows, frame has {len(self.frame)}")
        self.genomic = genomic.astype(np.float32)

        self.clinical_dim = self.clinical.shape[1]
        self.genomic_dim = self.genomic.shape[1]

    def __len__(self) -> int:
        """Number of patients."""
        return len(self.frame)

    def _load_cxr(self, name: str) -> torch.Tensor | None:
        """Load and optionally augment one cached X-ray.

        Args:
            name: Cache file name.

        Returns:
            ``(1, 224, 224)`` tensor, or ``None`` if the file is absent.
        """
        if not name:
            return None
        path = self.cxr_dir / name
        if not path.is_file():
            return None
        arr = np.load(path).astype(np.float32)

        if self.augment:
            arr = _augment_cxr(arr)

        return torch.from_numpy(arr).unsqueeze(0)

    def _load_ct(self, name: str) -> torch.Tensor | None:
        """Load one cached CT volume.

        Args:
            name: Cache file name.

        Returns:
            ``(1, D, H, W)`` tensor, or ``None`` if absent.
        """
        if not name or self.ct_dir is None:
            return None
        path = self.ct_dir / name
        if not path.is_file():
            return None
        return torch.from_numpy(np.load(path).astype(np.float32)).unsqueeze(0)

    def __getitem__(self, idx: int) -> Sample:
        """Build one patient sample.

        Args:
            idx: Row index.

        Returns:
            A populated ``Sample`` whose mask reflects what was actually found
            on disk, not merely what the manifest claimed.
        """
        row = self.frame.iloc[idx]

        cxr = self._load_cxr(str(row.get("cxr_path", "") or ""))
        ct = self._load_ct(str(row.get("ct_path", "") or ""))
        clinical = torch.from_numpy(self.clinical[idx]) if self.clinical_dim else None
        has_gen = bool(row.get("has_genomic", 0))
        genomic = torch.from_numpy(self.genomic[idx]) if (has_gen and self.genomic_dim) else None

        mask = torch.tensor(
            [float(cxr is not None), float(ct is not None), float(clinical is not None), float(genomic is not None)],
            dtype=torch.float32,
        )

        res = row.get("label_resistance", float("nan"))
        res_i = int(res) if pd.notna(res) else -1

        return Sample(
            cxr=cxr,
            ct=ct,
            clinical=clinical,
            genomic=genomic,
            mask=mask,
            label_tb=int(row.get("label_tb", 0)),
            label_resistance=res_i,
            patient_id=str(row.get("patient_id", "")),
            client=str(row.get("client", "")),
        )


def collate(batch: list[Sample]) -> dict[str, object]:
    """Batch samples, keeping a modality ``None`` when no member has it.

    Absent entries are zero-filled so the tensor is well-formed, but their mask
    stays 0 so the gate assigns them no weight. When *no* sample in the batch
    has a modality, the tensor is dropped entirely and the encoder emits its
    learned missing token instead - which is both cheaper and avoids running a
    3-D CNN over a batch of zeros.

    Args:
        batch: Samples from the dataset.

    Returns:
        Dict with ``cxr``, ``ct``, ``clinical``, ``genomic`` (tensor or
        ``None``), ``mask``, ``label_tb``, ``label_resistance``,
        ``patient_id`` and ``client``.

    Raises:
        ValueError: If the batch is empty.
    """
    if not batch:
        raise ValueError("empty batch")

    n = len(batch)
    mask = torch.stack([s.mask for s in batch])
    out: dict[str, object] = {"mask": mask}

    for i, field in enumerate(_ORDER):
        present = [getattr(s, field) for s in batch]
        if not any(p is not None for p in present):
            out[field] = None
            continue
        template = next(p for p in present if p is not None)
        stacked = torch.stack(
            [p if p is not None else torch.zeros_like(template) for p in present]
        )
        out[field] = stacked

    out["label_tb"] = torch.tensor([s.label_tb for s in batch], dtype=torch.long)
    out["label_resistance"] = torch.tensor([s.label_resistance for s in batch], dtype=torch.long)
    out["patient_id"] = [s.patient_id for s in batch]
    out["client"] = [s.client for s in batch]
    out["n"] = n
    return out


def split_by_patient(
    frame: pd.DataFrame,
    test_size: float = 0.2,
    val_size: float = 0.1,
    stratify_on: str = "label_tb",
    holdout_client: str | None = None,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Split the manifest into train / val / test by patient.

    Args:
        frame: Full manifest.
        test_size: Fraction held out for testing, when not using a held-out
            client.
        val_size: Fraction of the remainder held out for validation.
        stratify_on: Column to stratify on; ignored if it has a single value.
        holdout_client: When given, that entire client becomes the test set.
            This is the honest generalisation test - it measures transfer to
            an unseen site rather than to unseen patients at seen sites.
        seed: Random seed.

    Returns:
        Dict with ``train``, ``val`` and ``test`` frames.

    Raises:
        ValueError: If ``holdout_client`` names a client not in the frame.
    """
    from sklearn.model_selection import train_test_split

    frame = frame.reset_index(drop=True)

    if holdout_client is not None:
        if holdout_client not in set(frame["client"].astype(str)):
            raise ValueError(f"no such client: {holdout_client!r}")
        test = frame[frame["client"].astype(str) == holdout_client]
        rest = frame[frame["client"].astype(str) != holdout_client]
    else:
        strat = frame[stratify_on] if stratify_on in frame and frame[stratify_on].nunique() > 1 else None
        rest, test = train_test_split(frame, test_size=test_size, random_state=seed, stratify=strat)

    strat = rest[stratify_on] if stratify_on in rest and rest[stratify_on].nunique() > 1 else None
    train, val = train_test_split(rest, test_size=val_size, random_state=seed, stratify=strat)

    return {
        "train": train.reset_index(drop=True),
        "val": val.reset_index(drop=True),
        "test": test.reset_index(drop=True),
    }


def make_clients(frame: pd.DataFrame, min_patients: int = 50, column: str = "client") -> dict[str, pd.DataFrame]:
    """Group patients into federated clients, pooling tiny sites.

    Sites below ``min_patients`` are merged into a single ``other`` client.
    A client with a handful of patients contributes noise to the aggregate and
    cannot hold out a meaningful validation set of its own.

    Args:
        frame: Manifest rows.
        min_patients: Minimum size for a site to stand alone.
        column: Column naming the site.

    Returns:
        Mapping of client name to its rows, largest first.
    """
    counts = frame[column].astype(str).value_counts()
    big = set(counts[counts >= min_patients].index)

    assigned = frame[column].astype(str).where(frame[column].astype(str).isin(big), "other")
    clients = {name: grp.reset_index(drop=True) for name, grp in frame.groupby(assigned)}
    return dict(sorted(clients.items(), key=lambda kv: -len(kv[1])))


def client_loaders(
    clients: dict[str, pd.DataFrame],
    cxr_dir: Path,
    ct_dir: Path | None,
    batch_size: int = 16,
    augment: bool = True,
    clinical_by_client: dict[str, np.ndarray] | None = None,
    genomic_by_client: dict[str, np.ndarray] | None = None,
    **loader_kwargs: object,
) -> dict[str, DataLoader]:
    """Build one ``DataLoader`` per federated client.

    Args:
        clients: Mapping of client name to manifest rows.
        cxr_dir: CXR cache directory.
        ct_dir: CT cache directory, if any.
        batch_size: Per-client batch size.
        augment: Apply train-time augmentation.
        clinical_by_client: Pre-encoded clinical matrices keyed by client, so
            that every client shares the training split's normalisation.
        genomic_by_client: Pre-encoded genomic matrices keyed by client, on the
            same shared encoding. Leaving this ``None`` makes every client fall
            back to a single zero column - which is exactly the bug documented
            in docs/02 2.2b, where the genomic encoder trained on a constant
            for the whole build. Pass it unless the model has no genomic
            branch.
        **loader_kwargs: Passed through to ``DataLoader``.

    Returns:
        Mapping of client name to its loader.
    """
    out: dict[str, DataLoader] = {}
    for name, frame in clients.items():
        clinical = clinical_by_client.get(name) if clinical_by_client else None
        genomic = genomic_by_client.get(name) if genomic_by_client else None
        ds = TBDataset(
            frame, cxr_dir, ct_dir, clinical=clinical, genomic=genomic, augment=augment
        )
        out[name] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=augment,
            collate_fn=collate,
            **loader_kwargs,  # type: ignore[arg-type]
        )
    return out
