# 1 · Data Pipeline

**Covers:** environment setup, data acquisition, preprocessing, manifest construction.
**Status:** complete as of 2026-12-20.

---

## 1.1 Environment

| Item | Value |
|---|---|
| GPU | RTX 3050 Laptop, 6 GB, sm_86 |
| Driver CUDA | 13.5 |
| PyTorch | 2.14.1+cu130 (CUDA 13.0 channel) |
| Python | 3.11.9 |

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

**Two install traps, both already resolved in `requirements.txt`:**

* `grad-cam` pulls in `opencv-python-headless` on top of `opencv-python`. Both write
  to the same `cv2` directory, and uninstalling either breaks the other. Install
  **headless only**.
* JPEG-compressed DICOMs need `pylibjpeg` + `python-gdcm`. Without them 7 images in
  parts 1–2 alone failed to decode, and the failure is per-file and silent.

**Measured VRAM headroom** (AMP, batch 8–16): 3-D CT encoder 0.34–0.53 GB, full
multimodal training step 1.18 GB. The 6 GB limit was never the constraint it looked
like; batch 24 is comfortable.

---

## 1.2 Data sources

| Source | Cases | TB | Non-TB | Modalities | Notes |
|---|---:|---:|---:|---|---|
| TB Portals (CXR parts 1–6 of 20) | 4,593 | 4,593 | 0 | CXR, clinical, genomic, some CT | 12 countries |
| TB Portals (CT parts 1–6 of 40) | ~340 | — | — | CT | Belarus + Romania only |
| Shenzhen | 662 | 336 | 326 | CXR, sex/age | **same institution, both classes** |
| Montgomery | 138 | 58 | 80 | CXR, sex/age | **same institution, both classes** |
| TB Chest Radiography DB (`tbdb`) | 4,200 | 700 | 3,500 | CXR | **cross-source, see §1.6** |
| **Total** | **9,593** | **5,687** | **3,906** | | |

### Why only 6 of 20 CXR parts

Parts split by patient UUID, so any subset is a stratified sample. Measured coverage
of parts 1–6: Ukraine 31.3 %, Georgia 32.4 %, Kazakhstan 31.0 %, Belarus 32.4 %,
Kyrgyzstan 32.8 %, Romania 26.9 % — all ~31 %. Taking more would add positives you
would then discard for class balance.

### Why only 6 of 40 CT parts

The entire CT collection is **Belarus (920) and Romania (457)**. Ukraine has 2 CT
scans against 6,508 CXR patients; Georgia has 5. CT parts 1–6 are fully nested inside
CXR parts 1–6 (verified: all 251 overlapping patients present), so no download was
wasted.

---

## 1.3 Key dataset facts discovered

* **Every TB Portals patient is TB-positive.** There is no negative arm. This drove
  the entire two-head design — see [02-architecture.md](02-architecture.md).
* **Genomic data exists only for positives** (it is *M. tuberculosis* isolate
  sequencing). Feeding it to a TB-vs-not head leaks the label perfectly.
* **`normal` / `outlier` column is NOT a diagnosis and NOT image quality.**
  Tested against 1,866 real images: brightness AUC 0.504, contrast 0.395,
  sharpness 0.562, noise 0.433 — all chance. It is image-level, ~21.5 % prevalence,
  and correlates weakly with *clinical severity* (Died 27.8 % vs Cured 20.2 %).
  **Do not use this column.**
* **Modality mix: XC 3,045 / CR 2,538 / DX 57 / XA 16.** Over half are
  camera-photographed film.
* **195 of 5,700 images (3.4 %) are `MONOCHROME1`** — they must be inverted or they
  load as photographic negatives (correlation −1.0 with correctly-read images).
* **Images per patient: mean 1.21, median 1.** The manifest keeps the earliest film
  per patient; later films show treatment response, not presentation.

---

## 1.4 Commands

```powershell
# verify downloads before extracting anything (10 s per 7 GB)
python -m src.data.fetch_tbportals verify --archives data/raw/tbportals/datasets-zipped/cxr `
    --md5 data/raw/tbportals/cxr/MD5.csv --quick

# stream-convert: extract -> preprocess -> cache -> delete unpacked, one part at a time
python -m src.data.fetch_tbportals process --archives data/raw/tbportals/datasets-zipped/cxr `
    --kind cxr --out data/processed/cxr --interim data/interim/unpack_cxr --parts 1-6

python -m src.data.fetch_tbportals process --archives data/raw/tbportals/datasets-zipped/ct `
    --kind ct --out data/processed/ct --interim data/interim/unpack_ct --parts 1-6

# public datasets
python -m src.data.public_data --root data/interim/public_extract  --out data/processed/cxr --manifest data/processed/manifest_public.csv
python -m src.data.public_data --root data/interim/public2_extract --out data/processed/cxr --manifest data/processed/manifest_public2.csv --by-folder tbdb

# combined manifest
python -m src.data.manifest --public data/processed/manifest_public.csv data/processed/manifest_public2.csv `
    --out data/processed/manifest_all.csv
```

**Disk:** 10,700 CXR `.npy` at 224×224 float16 = 1.1 GB. CT at 64³ float16 ≈ 0.5 MB
per volume. Raw archives ~54 GB; the stream-convert loop never holds more than one
unpacked part (~3 GB CXR, ~10 GB CT).

---

## 1.5 Bugs found and fixed

Recorded because each produced *plausible* output rather than an error.

| Bug | Symptom had it shipped | Fix |
|---|---|---|
| Converter globbed `*.dcm` | 44 extensionless DICOMs silently dropped | Sniff `DICM` magic at byte 128 |
| `iter_parts` globbed `*_of_*.zip` | 40,227 **CT slices** converted as X-rays into the CXR cache (88 % contamination) | Kind-specific patterns, warn on skip |
| Public cache in a separate directory | All 5,000 public images resolved as "no X-ray"; negative class had no image data | Merged caches (source-prefixed names) |
| `get_dummies` per split | Train 35 clinical columns, val 34 — crash, or silently different meanings | `fit_clinical()` on train, applied to all splits |
| `str.len() == 0` on NaN | `str(NaN) == "nan"` is 3 chars → every row dropped as failed | Treat NaN and `""` alike |
| JPEG Lossless DICOM | 7 images failed to decode | `pylibjpeg` + `python-gdcm` |

---

## 1.6 ⚠ The critical data limitation

**In training, source predicts label almost perfectly.**

```
source       non-TB     TB
tbdb           3500    700     TB from NLM/Belarus, normals from RSNA
tbportals         0   4593
```

All training negatives come from one collection, and `tbdb`'s own two classes are
themselves from different hospitals. A model can score well by recognising the
*collection* instead of the disease — and will, because that is the easier problem.

**Measured evidence:** validation AUC 1.00 (tbdb-heavy) against held-out AUC 0.78.
That 0.22 gap is the shortcut failing to transfer.

### Mitigations applied

1. **Site-level 2-fold cross-validation.** One of Shenzhen / Montgomery goes into
   training (supplying the only data where source carries no label information);
   the other is held out entirely as an unseen site. Run both folds, report both.
2. **Identical preprocessing for every source** — same quality gate, same
   normalisation, same CLAHE — so no scaling artefact distinguishes them.
3. **Shared clinical features.** Sex and age are parsed from the public datasets'
   clinical notes so the public rows are not a block of zeros, which would identify
   the source just as effectively.
4. **Source probe** (`src/eval/audit.py`) trains a classifier on the fused
   embeddings to predict the source. Accuracy near chance is the good outcome;
   near 1.0 means the representation is a dataset detector.

5. **Within-source control** — added last, and the one that settles the
   question. Train and test inside Shenzhen alone, where provenance is constant
   and therefore useless. See below.

6. **Duplicate audit across the split boundary** (`src/eval/leakage.py`).
   `tbdb` sources its TB images from NLM, and Shenzhen and Montgomery *are* NLM
   collections, so a held-out test film could plausibly sit in training under a
   different name — which would make the held-out score meaningless in the
   opposite direction from the shortcut above. Audited at patient, file and
   pixel level: **zero duplicates** in all four splits, strongest cross-split
   correlation 0.886. §3.6b, which also explains why a hash-only version of
   this check gives a false alarm on half the test set.

### Measured and rejected

**Thorax cropping** (`crop_thorax`, default off). On this corpus it moved the
cross-source aspect-ratio gap only 0.073 → 0.059 and left background fraction no
better. These films are already tightly framed; the shortcut lives in intensity and
texture, not field of view. The function is kept for corpora with heavy borders or
burned-in annotation.

**Stronger photometric augmentation**, as a defence against the source probe.
Tripling the contrast variation moved probe accuracy from 0.769–0.809 to
0.775–0.799 — no change. Kept for its other benefits (§3.7), but it is not a fix
for this.

### How bad is it, actually

The source probe reaches 0.78–0.80 accuracy against 0.41–0.47 chance on the
cross-site folds, so the representation does carry provenance. That looked for a
while like it might invalidate the whole imaging result.

It does not. A model trained and tested **inside Shenzhen**, where source cannot
possibly predict the label, reaches **0.9172 ± 0.0105 test AUC** over three
seeds, with Grad-CAM attention
favouring the lung fields (ratio 0.656). The architecture learns pathology.

The correct reading is therefore: **cross-site numbers are depressed by domain
shift, not inflated by source leakage.** 0.92 within-source against 0.68–0.83
cross-site is the price of transfer — and that direction is the opposite of what
a pure dataset detector would produce, since a dataset detector scores *higher*
when the collections differ. Full numbers in §3.2 and §3.6.

---

## 1.7 Image-quality gate

`src/data/iqa.py` scores five axes and returns accept / flag / reject:

| Axis | Metric | Catches |
|---|---|---|
| brightness | mean intensity | under- and over-exposure |
| contrast | intensity standard deviation | washed-out film |
| sharpness | Laplacian variance / image variance | defocus, motion blur |
| noise | Immerkaer sigma estimate | grain, sensor noise |
| saturation | fraction of pixels ≥ 0.99 | blown highlights |

### Two corrections that mattered

**The gate scores a size-standardised image.** Sharpness is not
resolution-invariant: over 450 originals it spanned 0.017 to 27.6, because a
3000 × 3000 DX scan carries far more high-frequency detail per unit of image
variance than a camera photograph of a film — and over half of these CXRs *are*
camera captures (modality `XC`). A single threshold therefore meant different
things for different sources. Every image is now scaled so its long side is
`ASSESS_LONG_SIDE = 512` before any metric is computed. On pure noise, a
3000 px and a 300 px image now score 79.7 and 80.5; before, they were
incomparable.

**Saturation was added as a fifth axis.** Mean brightness is a poor
over-exposure detector: multiplying an image by 2.2 clips its highlights but
can leave the mean below any sensible bound, and only 83 % of such images were
caught. The fraction of pixels at or above 0.99 is detail that cannot be
recovered, and it separates cleanly — clean images sit at a median of 0.001,
while a 1.25× over-exposure already reaches 0.219.

### Thresholds are derived, not assumed

Measured on 450 originals from CXR part 01, at the assessment scale:

| Axis | p1 | p5 | median | p95 | p99 |
|---|---:|---:|---:|---:|---:|
| brightness | 0.037 | 0.327 | 0.630 | 0.799 | 0.887 |
| contrast | 0.010 | 0.095 | 0.179 | 0.272 | 0.316 |
| sharpness | 0.038 | 0.075 | 0.438 | 1.992 | 4.055 |
| noise | 0.000 | 0.001 | 0.003 | 0.008 | 0.012 |
| saturation | 0.000 | 0.000 | 0.001 | 0.089 | 0.372 |

Each bound was then chosen from an injection sweep over those images, trading
false positives against detection. Flag bounds sit near a 3–5 % false-positive
rate and reject bounds near 1–2 %, because a flag only attaches a caveat while
a reject discards a case.

The original sharpness bounds (0.0030 flag, 0.0008 reject) were set before any
data was available, for an assumed lung-cropped image. Against this corpus they
were **three orders of magnitude too low**: a Gaussian blur of σ = 2, which
visibly destroys lung markings, was caught **0 %** of the time.

### Validation: controlled degradation injection

The `outlier` column cannot serve as ground truth (§1.3). Instead,
`src/eval/iqa_validation.py` takes images the gate already accepts, injects one
defect at a known severity, and measures how often the gate catches it. Blur σ
is in pixels at the assessment scale, so the same severity means the same
visible defect for a camera photograph and a 3000 px scan.

Over 300 accepted originals (`caught` = flagged or rejected):

| Defect | mild | moderate | strong | severe |
|---|---:|---:|---:|---:|
| blur (σ) | 69.0 % (1) | 100 % (2) | 100 % (4) | 100 % (7) |
| under-exposure (×) | 16.7 % (0.70) | 64.3 % (0.50) | 99.7 % (0.35) | 100 % (0.25) |
| over-exposure (×) | 60.7 % (1.25) | 87.3 % (1.5) | 97.3 % (1.8) | 99.7 % (2.2) |
| low contrast (×) | 25.0 % (0.60) | 84.3 % (0.40) | 100 % (0.25) | 100 % (0.15) |
| noise (σ) | 100 % (0.02) | 100 % (0.03) | 100 % (0.05) | 100 % (0.15) |
| **clean (control)** | **0.0 %** | — | — | — |

Every axis reaches 100 % at strong severity with **no false positives** on
untouched images. The weakest points are deliberate: a 0.70× exposure change
and a 0.60× contrast reduction are near the edge of the corpus's own natural
variation, and tightening those bounds enough to catch them would flag real
images.

```bash
python -m src.eval.iqa_validation --cxr-dir <dir-of-dicoms> --n 300
```

Pass a directory of DICOMs, not the processed cache. The gate runs on the
acquisition as it arrived — both in the converter and in the portal — because
its purpose is to decide whether to re-acquire, and CLAHE can rescue a
low-contrast film while masking that the acquisition was poor.

### ⚠ The cached cohort predates these thresholds

`data/processed/cxr/quality.csv` and the manifest built from it carry verdicts
from the **earlier** thresholds: 5,103 accept, 365 flag, 188 reject. Because
the old sharpness bounds were far too lenient, some soft-focus images are in
the training cohort that the current gate would flag. The cache was not
rescored, for two reasons: the verdicts must come from the originals, which
means re-decoding the DICOMs; and changing which images pass would change the
cohort, invalidating the runs in `results/`.

To reproduce with the corrected gate, re-run the conversion in §1.4 and rebuild
the manifest. Do not rescore the cached `.npy` files — they are post-CLAHE and
224 × 224, so thresholds calibrated on originals do not apply to them.
