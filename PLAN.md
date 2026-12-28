# Heterogeneous Multimodal Federated Learning for Explainable, Resource-Aware TB Screening

**Plan date:** 2026-12-17 · **Completed:** 2026-12-25
**Hardware:** RTX 3050 Laptop 6 GB · Python 3.11.9 · PyTorch 2.14.1+cu130

> **Status: complete.** All four objectives are implemented, measured and
> documented. Start with [README.md](README.md) for the headline result, then
> [docs/03-experiments.md](docs/03-experiments.md) for every number.
>
> | Objective | State | Evidence |
> |---|---|---|
> | 1 · Multimodal FL framework (CXR + CT + clinical) | done | §2.6, §3.3 |
> | 2 · Missing-modality-aware fusion and aggregation | done | §2.4, §2.5, §3.3 |
> | 3 · Image-quality screening and robust preprocessing | done | §1.7 — validated by degradation injection |
> | 4 · Role-adaptive XAI (doctor vs patient) | done | §4.3, §4.4 |
> | Portal / demonstration interface | done | §4.4 — verified end to end on real DICOMs |
>
> **Headline:** 0.9172 ± 0.0105 test AUC within-source over three seeds
> (sens 0.901 / spec 0.806, WHO triage target met); 0.68–0.83 across unseen
> sites. Numbers in the body of this file are the day-by-day plan's figures and
> were not revised; docs/03 is authoritative.
>
> **Where the build diverged from this plan.** This file is the plan as written
> on 2026-12-17 and is kept unedited as a record of intent. Four things ended
> up different, and the docs rather than this file are authoritative:
>
> | Planned here | Built | Why |
> |---|---|---|
> | SHAP (`DeepExplainer`) for clinical attribution | gradient × (input − baseline), in `src/xai/explain.py:clinical_attribution` | SHAP was never imported. The gradient method is a first-order approximation of the same quantity and needs no background dataset; calling it SHAP would have been a misnomer, so it is not. |
> | Flower (`flwr`) for the federation | a hand-rolled sequential simulation in `src/fl/` and `src/train.py` | Clients are simulated in one process on one GPU, so the transport layer a framework provides buys nothing — and Flower's `Parameters` transport strips the `state_dict` keys that the modality-aware rule dispatches on. Full reasoning in **docs/02 §2.9**. `flwr` sat in `requirements.txt` for most of the build without a single import; it has been removed. |
> | `src/xai/{gradcam,shap_clinical,role_explain}.py`, `src/fl/{client,server}.py`, `src/eval/{metrics,resource,bias_audit}.py`, `heads.py`, `notebooks/` | `src/xai/explain.py`, `src/fl/aggregation.py`, `src/eval/{report,calibrate,audit,leakage,iqa_validation,ct_contribution}.py`, heads folded into `fusion.py` | The split above fragmented code that is read together. No notebooks were written. |
> | Clinical features feeding the TB head | TB head reads CXR + CT only (`TB_MODALITIES`) | Measured: clinical features alone predicted TB at AUC 1.0000, and the *missingness pattern alone* also at 1.0000, because TB Portals is the only all-positive source that records them. §1.6. |

> **Honestly reported as not working:** CT carries no detectable signal at this
> sample size (§3.4b); cross-site probability calibration fails (§3.5);
> federation costs the resistance head 0.13 AUC (§3.4); stronger augmentation
> did not reduce source identifiability (§3.7).

---

## 1. The core design decision

TB Portals contains **only TB-positive patients**. A "TB vs not-TB" head therefore needs
negatives from public datasets. TB Portals' genomic data is *M. tuberculosis* isolate
sequencing, which only exists for positives — feeding it to a TB/not-TB head leaks the
label perfectly.

**Solution: two heads on one shared fused representation.**

| Head | Task | Labels from | Modalities used |
|---|---|---|---|
| **A** (primary) | TB vs non-TB | public datasets + TB Portals | CXR, CT, clinical |
| **B** (secondary) | DS vs MDR/XDR | TB Portals only | CXR, CT, clinical, **genomic** |

Head B gives genomics a legitimate role, is clinically the more useful output, and —
because it runs on TB Portals alone — serves as the internal-validity control proving
the network is not merely a dataset-origin detector.

### Loss

```
L = L_A(TB)  +  λ · 1[genomic present] · L_B(resistance)
```

λ = 0.3. Head B is masked out for any sample lacking genomic data, which is exactly the
missing-modality mechanism the architecture already specifies.

---

## 2. Data acquisition

### 2.1 From TB Portals (Aspera) — download in this order

| Priority | File | Size | Why |
|---|---|---|---|
| 1 | `TB_Portals_CXR_March_2026_v2.zip` (metadata) | 8.3 MB | Patient/case tables, labels, join keys |
| 2 | `TB_Portals_Published_Genomics_Data_March_2026.zip` | 2.7 MB | Resistance genotypes for Head B |
| 3 | `TB Portals Data Sharing Dictionary 2026.pdf` | 1 MB | Field definitions |
| 4 | CXR images (from `TB_Portals_CXRs_March_2026_v2/`) | ~42 GB total | **Download all parts** |
| 5 | CT volumes — **parts 01–04 of 40 only** | ~22 GB | Enough for ~300–500 CT patients |

> **Do not download all 40 CT parts.** 40 × 5.5 GB ≈ 225 GB exceeds your 214 GB free
> space and would take days. Four parts is ample for a 3D CNN at 64³ resolution.

**Windows long-path fix — run once, as administrator, before extracting anything:**

```powershell
New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" `
  -Name "LongPathsEnabled" -Value 1 -PropertyType DWORD -Force
git config --system core.longpaths true   # if you version-control anything
```

**Streaming rule for CTs:** extract one part → convert DICOM series to `64³` float16
`.npy` → delete the extracted DICOMs and the zip → next part. A 64³ volume is ~0.5 MB,
so 500 patients ≈ 250 MB on disk. Never hold more than one unpacked part at a time.

### 2.2 Public datasets for negatives (all free, no DUA)

| Dataset | Content | Size | Role |
|---|---|---|---|
| **Shenzhen (NLM)** | 326 normal / 336 TB CXR | ~4 GB | FL client — **both classes, one site** |
| **Montgomery (NLM)** | 80 normal / 58 TB CXR | ~1 GB | FL client — both classes, one site |
| **TBX11K** | ~11k CXR: healthy / sick-non-TB / TB | ~12 GB | Largest client; has non-TB *sick* cases |
| **LIDC-IDRI** or **MosMedData CT-0** | non-TB chest CT | ~10 GB subset | CT negatives |

Sources: Shenzhen/Montgomery from `openi.nlm.nih.gov` (also mirrored on Kaggle),
TBX11K from its GitHub release, MosMedData from `mosmed.ai`.

**Why these:** Shenzhen, Montgomery and TBX11K each contain positives *and* negatives
acquired at the same institution on the same equipment. That removes the scanner-signature
shortcut for those clients — the single most important property in this whole data plan.

### 2.3 Clinical negatives

Use *presumptive-TB* cohorts (people investigated for TB who tested negative), **not**
healthy controls — otherwise the model just learns "has symptoms ⇒ TB". If no suitable
public table is found in the day-1 search, synthesise negatives by sampling each clinical
feature from the symptomatic-but-TB-negative conditional distributions reported in WHO
screening literature, and declare it as a stated limitation.

### 2.4 Virtual patient assembly

Real negatives almost never have CXR + CT + clinical on the same person. Build negative
records by pairing a negative CXR with a negative CT matched on age band and sex. This is
standard in the missing-modality fusion literature. **Document it as a simulation
assumption in the report** — it is a known and defensible limitation, but only if stated.

---

## 3. Federated client partition

**Revised 2026-12-17 after profiling the metadata.** TB Portals carries a `country`
field, so the federated clients are *real hospital networks*, not an artificial split.
This is a significant upgrade: the non-IID structure is naturally occurring and needs
no justification in the write-up.

### Measured cohort (18,125 CXR images, 14,955 patients, 14,969 cases)

| Country | Patients | Sensitive | MDR | Pre-XDR | XDR | Mono/Poly | Outlier img rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ukraine | 6,508 | 14% | 54% | 16% | 8% | 7% | 18.1% |
| Georgia | 3,647 | 66% | 18% | 1% | 2% | 13% | 32.3% |
| Kazakhstan | 1,836 | 22% | 57% | 6% | 7% | 9% | 24.9% |
| Belarus | 1,203 | 20% | 40% | 14% | 22% | 4% | 5.5% |
| Kyrgyzstan | 676 | 15% | 67% | 1% | 2% | 15% | 25.0% |
| Romania | 535 | 41% | 37% | 0% | 13% | 10% | 21.4% |
| Moldova | 157 | 23% | 57% | 3% | 9% | 8% | — |
| Azerbaijan | 157 | 0% | 52% | 0% | 47% | 1% | 61.4% |

Georgia is 66 % drug-sensitive; Ukraine is 14 %. Azerbaijan has **no** sensitive cases
and a 61 % image-outlier rate; Belarus has 5.5 %. **This is textbook non-IID data —
label skew and quality skew together — occurring naturally.** Plain FedAvg should
visibly struggle, which makes the modality-aware aggregation result meaningful.

### Client table

| Client | Source | CXR | CT | Clinical | Genomic | Classes |
|---|:--:|:--:|:--:|:--:|:--:|---|
| C1 | TB Portals **Ukraine** | ✅ | ✅ | ✅ | ✅ | TB only (MDR-heavy) |
| C2 | TB Portals **Georgia** | ✅ | ✅ | ✅ | ✅ | TB only (sensitive-heavy) |
| C3 | TB Portals **Kazakhstan** | ✅ | partial | ✅ | ✅ | TB only |
| C4 | TB Portals **Belarus + others** | ✅ | partial | ✅ | partial | TB only |
| C5 | Shenzhen | ✅ | ❌ | partial | ❌ | TB + normal |
| C6 | Montgomery | ✅ | ❌ | partial | ❌ | TB + normal |
| C7 | TBX11K | ✅ | ❌ | ❌ | ❌ | TB + sick + healthy |
| C8 | LIDC / MosMed | ❌ | ✅ | ❌ | ❌ | non-TB only |

C8 has no positives and C1–C4 have no negatives. That is the hard case, and the
realistic one — the strongest argument for FL in the report: no single site could
train this model alone.

### Key metadata findings

* **`normal` is NOT a diagnosis.** Values are `normal` (14,225) / `outlier` (3,900).
  Every patient is still TB-positive. Using it as a TB label would be a serious error.
  Its definition is not in the extractable text of the dictionary PDF — **confirm before
  relying on it**.
* **It is NOT image-quality ground truth either — tested and refuted 2026-12-19.**
  Measured on 1,866 real images from parts 01–02, every IQA metric is at chance for
  predicting the flag: brightness AUC 0.504, contrast 0.395, sharpness 0.562,
  noise 0.433. Outlier rate is ~19 % among accepted images and ~17 % among rejected
  ones — no relationship at all. An earlier version of this plan claimed this flag
  could validate the IQA gate; that was wrong.

  What is known about it: it is **image-level** (23 % of multi-image patients have
  images that disagree), prevalence ~21.5 %, and it correlates only weakly with
  *clinical severity* rather than with anything visual — Died 27.8 % vs Cured 20.2 %,
  Lost-to-follow-up case definition 33.6 % vs New 20.4 %, XDR 24.5 % vs Pre-XDR 18.3 %.
  That pattern is more consistent with "radiologically atypical appearance" than with
  "badly acquired image", but this is a hypothesis, not a finding.
  **Do not use this column for anything until its definition is confirmed.**

  Consequence for objective 3: the IQA gate must be validated the honest way —
  a held-out sample scored by hand, or injected synthetic degradations on clean
  images, reporting the detection rate per degradation type.
* **Modality mix: XC 9,764 / CR 8,117 / DX 203 / XA 41.** More than half are
  *camera-photographed film*, so the colour and photometric handling in
  `preprocess_cxr.py` applies to the majority of the data, not an edge case.
* **Genomics: 6,773 cases have both CXR and genomics** — that is the Head B cohort.
* **Clinical completeness (patient level):** age, sex, case_definition, education,
  employment, outcome, diagnosis_code all 100 %; bmi 77 %; comorbidity 56 %;
  children 59 %; daily contacts 67 %. Ample for the clinical encoder, and the natural
  missingness is itself useful.
* **Images per patient: mean 1.21, median 1** (12,824 of 14,955 have exactly one).
  Follow-up series are rare, so a per-patient download is close to a per-image download.
* **Max path length 235 chars** before the root prefix — long paths must be enabled.

---

## 4. Day-by-day schedule

### Day 1 — Environment ✅, downloads started, metadata understood

**Environment: done and verified 2026-12-17.** Versions pinned in `requirements.txt`.
torch 2.14.1+cu130, CUDA available, RTX 3050 sm_86 detected. Measured headroom with AMP:

| Component | Config | Peak VRAM |
|---|---|---|
| 3D CT encoder (train) | batch 8, 64³ | 0.34 GB |
| 3D CT encoder (train) | batch 16, 64³ | 0.53 GB |

Far more headroom than expected on 6 GB — batch 16 for CT is comfortable, and the
original fear about the 3D branch was unfounded. Grad-CAM was verified against the
real encoders. SHAP was *not*: see the divergence note at the top of this file.

> **grad-cam 1.5.7 API note:** `GradCAM.__call__` takes `targets` as a *required*
> positional argument. Pass `targets=None` for the top predicted class.

> **OpenCV:** install `opencv-python-headless` only. Having both it and
> `opencv-python` puts two packages over the same `cv2` directory and uninstalling
> either breaks the other. We need no GUI windows.

Remaining for day 1:
- Start the Aspera CXR download **in the background — it runs all day**.
- Meanwhile: read the data dictionary, load the CXR/CT/patient CSVs, work out the join
  keys (`condition_id`, `series_instance_content_url`), and chart the label distributions.
- Deliverable: `notebooks/01_explore_metadata.ipynb`, and a decision on exactly which
  clinical fields exist for enough patients to be usable.

### Day 2 — Public datasets + preprocessing pipeline
- Download Shenzhen, Montgomery, TBX11K (small, fast).
- Write `src/data/preprocess_cxr.py`: DICOM/PNG → 224×224 grayscale, handling the
  photometric-interpretation cases the ReadMe warns about (XC colour, CR greyscale,
  8-bit vs 16-bit dynamic range). Normalise per-image after lung-field cropping.
- Write `src/data/iqa.py`: the pre-prediction image-quality gate — brightness, contrast,
  Laplacian sharpness, noise estimate. Output: accept / flag / reject.
- Deliverable: every public CXR converted to a uniform `.npy` cache.

### Day 3 — TB Portals imaging + CT streaming
- Process the downloaded TB Portals CXRs through the same pipeline.
- Stream CT parts 01–04: extract → `SimpleITK` read series → lung-window (−1000, 400 HU)
  → resize to 64³ → float16 `.npy` → **delete the extracted part before the next one**.
- Build the master manifest: one row per virtual patient, with modality-presence flags.
- Deliverable: `data/processed/manifest.csv` and the `.npy` caches.

### Day 4 — Model code, centralised baseline
- `src/models/encoders.py`: ResNet18 CXR (ImageNet-pretrained, layer4 + projection
  trainable), 3D CNN CT (16→32→64 ch), clinical MLP. All → 128-d.
- `src/models/fusion.py`: modality-gating network over `[embeddings ‖ presence flags]` →
  softmax weights → weighted sum → classifier with dropout 0.3 kept on at inference for
  MC-Dropout uncertainty.
- Train centralised (all data pooled) as the upper-bound baseline. **This number is what
  the FL result gets compared against — it is not throwaway work.**
- Deliverable: baseline metrics, both heads.

### Day 5 — Federated learning
- `src/fl/`: simulated FL, clients as processes or sequential rounds (6 GB VRAM means
  sequential is safer).
- **Modality-aware aggregation:** average each encoder only across clients that actually
  hold that modality, weighted by sample count; average the fusion head across all.
  This is the mechanism in the architecture diagram and the main technical contribution —
  plain FedAvg would corrupt the CT encoder with updates from CXR-only clients.
- Run 30–50 rounds, 2 local epochs each.
- **Ablations (these are what make it a paper, not a demo):**
  1. FedAvg vs modality-aware aggregation
  2. gated fusion vs naive concatenation under missing modalities
  3. degradation curve as modality dropout goes 0 % → 50 % → 80 %
- Deliverable: FL vs centralised comparison, ablation table.

### Day 6 — Explainability + bias audit
- Grad-CAM on CXR, 3D Grad-CAM slice-wise on CT, gradient-based attribution on
  clinical features (planned as SHAP; see the divergence note).
- **Bias audit (do not skip):** confirm Grad-CAM lands on lung fields, not on image
  borders, burned-in text or scanner artefacts. Report per-source accuracy. If a source
  is far easier than the others, say so in the report.
- Role-adaptive output: a detailed clinician view (findings, per-modality contribution,
  uncertainty, resistance risk) and a plain-language patient view (risk level, next step).
- Deliverable: explanation figures, per-source metric table.

### Day 7 — Resource-aware evaluation + demo
- Measure what "resource-aware" actually means: per-client parameter count, bytes per
  communication round, wall-clock local training time, peak VRAM, inference latency.
- Show the model degrades gracefully when a client has only one cheap modality — that is
  the resource-aware claim, and it needs numbers.
- Simple Streamlit or Gradio demo: upload CXR (± CT ± clinical) → IQA gate → prediction →
  role-selected explanation.

### Day 8 — Buffer, writing, figures
- Keep this day free. Something on days 1–3 will take longer than planned; it always does.
- Final report, architecture figure, results tables.

---

## 5. Risks and the response to each

| Risk | Response |
|---|---|
| **Cross-source shortcut** — model learns scanner, not pathology | Within-source negatives (C1–C3); hold out one entire source for test; per-source metrics; Grad-CAM audit |
| Aspera download slower than expected | CXR + 4 CT parts only; start day 1; CXR-only path is a viable fallback |
| 6 GB VRAM too small | batch 8–16, AMP, 64³ CT, sequential clients, gradient accumulation |
| Virtual-patient pairing questioned | State it explicitly as a simulation assumption; report CXR-only results alongside |
| Clinical negatives unavailable | Degrade to CXR + CT only; clinical becomes an always-missing modality for negatives — which the masking mechanism already handles |
| Genomic data too sparse | Head B weight λ → 0; genomics becomes a reported limitation |

---

## 6. Directory layout

```
d:/final_yr_prj/
├── PLAN.md
├── data/
│   ├── raw/          # downloads, one subfolder per source, never edited
│   ├── interim/      # one CT part at a time, deleted after conversion
│   └── processed/    # .npy caches + manifest.csv
├── src/                 # PLANNED layout — the built layout differs, see below
│   ├── data/         # preprocess_cxr.py, preprocess_ct.py, iqa.py, manifest.py
│   ├── models/       # encoders.py, fusion.py, heads.py
│   ├── fl/           # client.py, server.py, aggregation.py
│   ├── xai/          # gradcam.py, shap_clinical.py, role_explain.py
│   └── eval/         # metrics.py, resource.py, bias_audit.py
├── notebooks/
├── results/          # figures, tables, checkpoints
└── app/              # demo
```

---

## 7. What to do first

1. Enable long paths (admin PowerShell, command in §2.1).
2. Start the Aspera CXR download — it is the long pole.
3. Install CUDA PyTorch while it downloads.
4. Download the three small TB Portals metadata/genomic zips and open the dictionary.
