"""Load and normalise chest X-rays into a uniform training cache.

The TB Portals CXRs are the messiest input in this project. Per the dataset
ReadMe they are a mixture of:

* **Modality ``CR``** - flatbed-scanned film, greyscale.
* **Modality ``XC``** - photographed film, often colour.
* **8-bit** images with intensities in [0, 255] and **16-bit** images in
  [0, 65535].
* Either ``MONOCHROME1`` (higher value = darker) or ``MONOCHROME2``
  (higher value = brighter) photometric interpretation.

``MONOCHROME1`` is the dangerous one: read it without inverting and the image
is a photographic negative. The model will still train, and accuracy will
merely be quietly worse, so this must be handled at load time rather than
discovered later.

Public datasets (Shenzhen, Montgomery, TBX11K) arrive as ordinary PNG/JPEG and
go through the same normalisation so that every client sees identically scaled
inputs - otherwise a federated client's intensity statistics become a
site fingerprint for the model to exploit.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

__all__ = ["LoadedCXR", "load_cxr", "normalise", "preprocess", "crop_thorax", "TARGET_SIZE"]

TARGET_SIZE: int = 224

#: DICOM tags read by name through pydicom; listed here for documentation.
_PHOTOMETRIC_INVERTED = {"MONOCHROME1"}


@dataclass(frozen=True)
class LoadedCXR:
    """A decoded X-ray plus the provenance needed to audit it later.

    Attributes:
        pixels: 2-D float32 array in [0, 1], already inverted if the source was
            ``MONOCHROME1``.
        modality: DICOM modality tag, e.g. ``CR`` or ``XC``. ``""`` for
            ordinary image files.
        photometric: DICOM photometric interpretation, or ``""``.
        was_colour: True if the source had three or more channels.
        bit_depth: Nominal bits of the source data, e.g. 8 or 16.
        source: Path the image was read from.
    """

    pixels: np.ndarray
    modality: str
    photometric: str
    was_colour: bool
    bit_depth: int
    source: Path

    def to_dict(self) -> dict[str, Any]:
        """Provenance fields only, for a manifest row."""
        return {
            "modality": self.modality,
            "photometric": self.photometric,
            "was_colour": self.was_colour,
            "bit_depth": self.bit_depth,
            "source": str(self.source),
        }


def _to_gray(arr: np.ndarray) -> tuple[np.ndarray, bool]:
    """Reduce to a single channel, reporting whether the source was colour.

    Args:
        arr: 2-D or 3-D pixel array.

    Returns:
        Tuple of the 2-D array and a flag that is True when channels were
        collapsed.

    Raises:
        ValueError: On an unsupported shape or channel count.
    """
    if arr.ndim == 2:
        return arr, False
    if arr.ndim != 3:
        raise ValueError(f"expected a 2-D or 3-D array, got {arr.ndim}-D")

    channels = arr.shape[2]
    if channels == 1:
        return arr[:, :, 0], False
    if channels == 3:
        return cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY), True
    if channels == 4:
        return cv2.cvtColor(arr, cv2.COLOR_RGBA2GRAY), True
    raise ValueError(f"unsupported channel count: {channels}")


def normalise(arr: np.ndarray, bit_depth: int | None = None) -> np.ndarray:
    """Scale pixel data to float32 in [0, 1].

    Integer inputs are divided by their nominal full range rather than being
    min-max stretched, so a genuinely under-exposed film stays under-exposed
    and the quality gate in :mod:`src.data.iqa` can still see it. Float inputs
    that already sit in [0, 1] are left alone; other float ranges are stretched.

    Args:
        arr: Pixel array of any numeric dtype.
        bit_depth: Nominal bit depth to divide by, when known from DICOM
            ``BitsStored``. Falls back to the dtype's own range.

    Returns:
        float32 array clipped to [0, 1].
    """
    out = arr.astype(np.float32)

    if np.issubdtype(arr.dtype, np.integer):
        if bit_depth and 0 < bit_depth <= 32:
            denom = float((1 << bit_depth) - 1)
            lo = 0.0
        else:
            info = np.iinfo(arr.dtype)
            lo, denom = float(info.min), float(info.max - info.min)
        out = (out - lo) / max(denom, 1.0)
    else:
        lo, hi = float(out.min()), float(out.max())
        if hi > 1.0 or lo < 0.0:
            out = (out - lo) / max(hi - lo, 1e-6)

    return np.clip(out, 0.0, 1.0)


def load_cxr(path: str | Path) -> LoadedCXR:
    """Read one CXR from DICOM or an ordinary image file.

    DICOM files have their photometric interpretation honoured: a
    ``MONOCHROME1`` image is inverted so that, as in every other image, a
    larger value means brighter. Without this the image is a negative.

    Args:
        path: File to read. ``.dcm``/``.dicom``, or any format OpenCV handles.

    Returns:
        A ``LoadedCXR`` with pixels in [0, 1] and provenance recorded.

    Raises:
        FileNotFoundError: If the path does not exist.
        ValueError: If the file cannot be decoded as an image.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(p)

    if _is_dicom(p):
        return _load_dicom(p)
    try:
        return _load_plain(p)
    except ValueError:
        # Extension lied and the magic number was absent: some older DICOMs
        # have no preamble at all. Let pydicom have the last word.
        return _load_dicom(p)


def _is_dicom(p: Path) -> bool:
    """Detect DICOM by content rather than by file name.

    Roughly 0.8 % of TB Portals images carry no extension, or an arbitrary one
    such as ``mni123-24,10,2016``, so dispatching on the suffix misroutes them.
    A conformant DICOM file carries the magic string ``DICM`` at byte offset
    128, after the preamble.

    Args:
        p: File to inspect.

    Returns:
        True if the file begins with a DICOM preamble.
    """
    try:
        with p.open("rb") as fh:
            return fh.read(132)[128:132] == b"DICM"
    except OSError:
        return False


def _load_dicom(p: Path) -> LoadedCXR:
    """Read a DICOM CXR, honouring photometric interpretation.

    Args:
        p: Path to the DICOM file.

    Returns:
        A populated ``LoadedCXR``.

    Raises:
        ValueError: If the file has no pixel data or is not DICOM.
    """
    import pydicom  # imported lazily so plain-image use needs no pydicom

    try:
        ds = pydicom.dcmread(str(p), force=True)
    except Exception as exc:  # pragma: no cover - pydicom raises many types
        raise ValueError(f"cannot read DICOM {p}: {exc}") from exc

    if not hasattr(ds, "PixelData"):
        raise ValueError(f"DICOM has no pixel data: {p}")

    raw = ds.pixel_array
    gray, was_colour = _to_gray(raw)

    photometric = str(getattr(ds, "PhotometricInterpretation", "") or "")
    modality = str(getattr(ds, "Modality", "") or "")
    bits = int(getattr(ds, "BitsStored", 0) or 0)

    pixels = normalise(gray, bit_depth=bits or None)

    # MONOCHROME1 stores "larger value = darker". Invert to the usual sense.
    # A colour capture has already been through RGB2GRAY, which outputs the
    # conventional sense, so inverting it again would be wrong.
    if photometric.upper() in _PHOTOMETRIC_INVERTED and not was_colour:
        pixels = 1.0 - pixels

    return LoadedCXR(
        pixels=pixels,
        modality=modality,
        photometric=photometric,
        was_colour=was_colour,
        bit_depth=bits or (16 if raw.dtype == np.uint16 else 8),
        source=p,
    )


def _load_plain(p: Path) -> LoadedCXR:
    """Read a PNG/JPEG/TIFF CXR from a public dataset.

    Args:
        p: Path to the image file.

    Returns:
        A populated ``LoadedCXR`` with empty DICOM provenance fields.

    Raises:
        ValueError: If OpenCV cannot decode the file.
    """
    # IMREAD_UNCHANGED preserves 16-bit depth, which IMREAD_GRAYSCALE discards.
    arr = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise ValueError(f"cannot decode image: {p}")

    # OpenCV yields BGR; _to_gray expects RGB. Reverse the channel order first
    # so the luma weights land on the right channels.
    if arr.ndim == 3 and arr.shape[2] in (3, 4):
        arr = arr[:, :, ::-1] if arr.shape[2] == 3 else arr[:, :, [2, 1, 0, 3]]

    gray, was_colour = _to_gray(arr)
    depth = 16 if arr.dtype == np.uint16 else 8

    return LoadedCXR(
        pixels=normalise(gray),
        modality="",
        photometric="",
        was_colour=was_colour,
        bit_depth=depth,
        source=p,
    )


def crop_thorax(pixels: np.ndarray, pad: float = 0.02) -> np.ndarray:
    """Crop to the radiographed body, discarding background and collimation.

    Field of view is one of the strongest cues distinguishing one collection
    from another: scanned film carries black borders and rotation, digital
    radiographs carry collimation bands, and different sites frame the chest
    differently. A classifier trained across sources will happily use any of
    that instead of pathology, so normalising the field of view removes the
    cue rather than hoping the model ignores it.

    The body is found by Otsu thresholding and taking the largest connected
    component, which is robust to burned-in text in a corner (small, separate
    component) and to a bright border (not connected to the body).

    This is deliberately not lung segmentation. It is a cheap normalisation
    that works without a trained segmenter, and it can be replaced with one
    later without touching the rest of the pipeline.

    Args:
        pixels: 2-D float32 image in [0, 1].
        pad: Fraction of the detected box to add as margin on each side.

    Returns:
        The cropped region, or the original image when no plausible body
        region is found - a bad crop is worse than none.

    Raises:
        ValueError: If the input is not a non-empty 2-D array.
    """
    if pixels.ndim != 2:
        raise ValueError(f"expected a 2-D array, got {pixels.ndim}-D")
    if pixels.size == 0:
        raise ValueError("empty image")

    h, w = pixels.shape
    if h < 32 or w < 32:
        return pixels

    small = cv2.resize(pixels, (256, 256), interpolation=cv2.INTER_AREA)
    as_u8 = np.clip(small * 255.0, 0, 255).astype(np.uint8)
    blurred = cv2.GaussianBlur(as_u8, (5, 5), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Close small gaps so text and markers merge into nearby structure rather
    # than surviving as separate components that distort the bounding box.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n_labels < 2:
        return pixels

    # Label 0 is background; pick the largest remaining component.
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest = int(np.argmax(areas)) + 1
    x, y, bw, bh = (
        stats[largest, cv2.CC_STAT_LEFT],
        stats[largest, cv2.CC_STAT_TOP],
        stats[largest, cv2.CC_STAT_WIDTH],
        stats[largest, cv2.CC_STAT_HEIGHT],
    )

    # Reject implausible crops: a chest film's body fills most of the frame.
    if bw * bh < 0.20 * 256 * 256 or bw < 64 or bh < 64:
        return pixels

    sx, sy = w / 256.0, h / 256.0
    x0 = max(0, int((x - pad * bw) * sx))
    y0 = max(0, int((y - pad * bh) * sy))
    x1 = min(w, int((x + bw + pad * bw) * sx))
    y1 = min(h, int((y + bh + pad * bh) * sy))

    if x1 - x0 < 32 or y1 - y0 < 32:
        return pixels

    return pixels[y0:y1, x0:x1]


def preprocess(
    pixels: np.ndarray,
    size: int = TARGET_SIZE,
    clahe: bool = True,
    crop: bool = False,
) -> np.ndarray:
    """Resize and contrast-equalise a loaded CXR for the encoder.

    CLAHE is applied per image. This is deliberate: it pulls the wildly
    different exposure characteristics of scanned film, camera captures and
    modern digital radiographs towards a common appearance, which is the main
    defence against the model learning acquisition site instead of pathology.

    Call this *after* :func:`src.data.iqa.assess`, not before - equalising
    first would mask the very exposure problems the gate exists to catch.

    Args:
        pixels: 2-D float32 array in [0, 1], as returned by :func:`load_cxr`.
        size: Output edge length in pixels; the result is ``size`` x ``size``.
        clahe: Whether to apply contrast-limited adaptive histogram
            equalisation.
        crop: Whether to normalise the field of view with :func:`crop_thorax`
            first. Default ``False``. Measured on this corpus (2026-12-20) it
            changed the cross-source aspect-ratio gap only from 0.073 to 0.059
            and left the background fraction no better, because these films are
            already tightly framed - the cross-source shortcut here lives in
            intensity and texture, not field of view. Enable it for a corpus
            with heavy borders or burned-in annotation.

    Returns:
        float32 array of shape ``(size, size)`` in [0, 1].

    Raises:
        ValueError: If the input is not a non-empty 2-D array.
    """
    if pixels.ndim != 2:
        raise ValueError(f"expected a 2-D array, got {pixels.ndim}-D")
    if pixels.size == 0:
        raise ValueError("empty image")

    if crop:
        pixels = crop_thorax(pixels)

    # INTER_AREA is the correct choice when downsampling, which is the usual
    # direction here; it averages rather than point-samples, so fine texture
    # is not aliased into false structure.
    h, w = pixels.shape
    interp = cv2.INTER_AREA if (h > size or w > size) else cv2.INTER_LINEAR
    out = cv2.resize(pixels, (size, size), interpolation=interp)

    if clahe:
        as_u8 = np.clip(out * 255.0, 0, 255).astype(np.uint8)
        equaliser = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        out = equaliser.apply(as_u8).astype(np.float32) / 255.0

    return np.clip(out, 0.0, 1.0).astype(np.float32)
