# Methods — source material

Written as raw material for the methods section. Every figure is measured from
the code or the manifest, not recalled.

## 1. Data

Four collections, merged to one patient-level manifest of **9,593 patients**,
one row each. Full breakdown in `tables/T13_cohort_by_source.csv`.

| Source | Patients | TB− | TB+ |
|---|---:|---:|---:|
| TB Portals | 4,593 | 0 | 4,593 |
| tbdb | 4,200 | 3,500 | 700 |
| Shenzhen | 662 | 326 | 336 |
| Montgomery | 138 | 80 | 58 |

**Modality availability** (`T14`): CXR 9,593 (100%), CT 221 (2.3%), clinical
5,393 (56.2%), genomic 2,102 (21.9%).

**The constraint that shapes every claim.** All 221 CT patients and all 2,102
genomic patients belong to TB Portals, and every TB Portals patient is
TB-positive — a CT is ordered only once TB is suspected. Consequently the
held-out collections contain **zero** CT and **zero** genomic patients, and no
held-out TB prediction can read either modality. State this in the methods
rather than letting a reader discover it.

**Resistance label** (`T15`) is derived from `type_of_resistance`: Sensitive →
0 (n=1,377); MDR non-XDR, Pre-XDR and XDR → 1 (n=2,766). Mono-DR (336) and
Poly-DR (114) are **excluded**, not assigned. The head therefore discriminates
MDR-or-worse from fully sensitive, which is narrower than "drug resistance".

### Preprocessing

- **CXR**: DICOM photometric interpretation honoured (MONOCHROME1 inverted),
  CLAHE, resized to 224 × 224, scaled to [0, 1].
- **CT**: lung window [−1000, 400] HU, scaled to [0, 1], resampled to 64³.
- **Clinical**: 8 source fields → 36 encoded features.
- **Genomic**: 4 strain-phylogeny fields → 24 encoded features. Per-drug
  resistance columns are **excluded as leaky** — predicting rifampicin
  resistance from a field naming the rifampicin resistance mutation is not
  prediction.

### Quality gate

Five axes — brightness, contrast, sharpness, noise, clipped pixels — scored at
a 512-pixel long side, returning accept / flag / reject. A rejected image is
**not scored at all**. Validation in `T12`.

## 2. Architecture

**11,418,970 parameters.** Four encoders projecting to a shared
**128-dimensional** embedding.

| Component | Parameters | Detail |
|---|---:|---|
| CXR encoder | 11,236,032 | ResNet-18, ImageNet-pretrained, 1-channel input |
| CT encoder | 78,224 | 3-D convolutional |
| Clinical encoder | 10,944 | MLP, 36 → 128 |
| Genomic encoder | 10,176 | MLP, 24 → 128 |
| TB gate | 16,706 | over CXR and CT only |
| All gate | 33,348 | over all four |
| TB head | 16,770 | → (n, 2) logits |
| Resistance head | 16,770 | → (n, 2) logits |

The CXR encoder holds **98.4%** of the parameters. This is an X-ray model with
three small auxiliary branches, and describing it that way is more accurate
than implying four comparable streams.

### Missing-modality fusion

Each modality has a learned **missing token** substituted when absent. A gate
MLP takes the concatenated embeddings *plus the presence mask* and emits
per-modality weights, so it can condition on what is present rather than apply
one fixed weighting:

```
g = softmax_over_present( W₂ · ReLU( W₁ · [e_cxr ‖ e_ct ‖ e_clin ‖ e_gen ‖ mask] ) )
z = Σ_m g_m · e_m        with  g_m = 0 exactly when m is absent
```

### The structural guarantee

Two **separate** gates. `TB_MODALITIES = ('cxr', 'ct')`, so clinical and
genomic features are wired out of the TB head rather than discouraged from it.

This matters because two tabular modalities leak the TB label in this corpus:
genomics is *M. tuberculosis* isolate sequencing and so exists only for
positives, and clinical fields leak through their missingness — `education` is
recorded for 100% of TB Portals patients and 0% of everyone else, and the
missingness pattern alone predicted TB at AUC 1.0000.

Verified in `scripts/verify_guarantees.py`: scrambling either feature set 100
times moves the TB logits by **exactly 0.0**, while genomic scrambling moves
the resistance logits by 0.0097. Absent modalities receive exactly 0.0 weight
under every mask tested. This is a property of the wiring that training cannot
erode.

## 3. Federated setup

Clients are the manifest's `client` column — country of origin for TB Portals,
collection name for the public sets. Sites below the threshold pool into one
`other` client. Full composition in `T16`.

A **natural, strongly non-IID partition**: the largest client holds 4,200
patients and the smallest four. CT exists only for Belarus and Romania.
Resistance prevalence ranges from 0% to 66% sensitive across countries.

### Aggregation

Both rules are a weighted mean over client states, differing only in the
weight. For parameter *k* in modality group *g*:

**FedAvg** — weight by client sample count:

```
θ_k = Σᵢ nᵢ · θ_k⁽ⁱ⁾ / Σᵢ nᵢ
```

**Modality-aware** — weight by the client's count *for that modality*, zero
when the client holds none:

```
wᵢ(g) = nᵢ                        if g is None   (shared parameters)
        0                         if g ∉ modalitiesᵢ
        nᵢ_by_modality[g]         otherwise

θ_k = Σᵢ wᵢ(g) · θ_k⁽ⁱ⁾ / Σᵢ wᵢ(g)
```

When no client in a round holds modality *g*, that encoder is **carried
forward unchanged** from the global state rather than replaced by an average of
stale copies. Integer buffers (`num_batches_tracked`) are not averaged; the
highest-weighted contributor's value is kept.

Shared parameters — both gates, both heads, the missing tokens — map to group
`None` and are averaged across every client under both rules.

**The bound on the contribution, and it belongs in the methods.** Given
identical client updates the two rules are bit-identical on every parameter
except the CT and genomic encoders, because every client holds CXR and clinical
data. Measured by `scripts/aggregation_scope.py`: CXR (123 tensors), clinical
(7) and shared (16) differ by **0.000**; only CT (12) and genomic (7) differ.
Since no held-out test patient has CT or genomics, a held-out TB prediction
never reads a parameter the two rules treat differently.

### Schedule

| Regime | Schedule | Clients | Upload |
|---|---|---:|---:|
| Centralised | 12 epochs | — | — |
| Federated, primary | 15 rounds × 2 local epochs | 10 | 5.19 GB |
| Federated, frequency arm | 30 rounds × 1 local epoch | 10 | 10.37 GB |
| Within-source control | 25 epochs | — | — |

Batch size 24, minimum client size 60, seed 42 unless stated. Hardware: one
RTX 3050 laptop GPU, 6 GB. Per-run wall-clock in `T9`.

## 4. Evaluation protocol

**Site-level cross-validation.** Shenzhen and Montgomery are held out entirely,
one fold each. They are the only collections whose TB and non-TB images come
from the same institution on the same equipment, so an AUC there reflects
pathology rather than scanner signature.

**The within-source control** trains and tests inside Shenzhen alone, where
provenance carries no information about the label. This is the decisive
experiment for "does it detect TB", and it is reported as the headline.

**tbdb is reported separately and labelled inflated**: its TB images come from
NLM/Belarus and its normals from the RSNA pneumonia challenge, so part of any
score there is dataset discrimination.

**Operating points are chosen on validation** for 90% sensitivity, the WHO
triage target, and are per-run — 0.039 for the within-source model, 0.941 for a
cross-site one (`T6`). They are not 0.5 and not shared.

**Leakage audit.** `tbdb` sources its TB images from NLM, and Shenzhen and
Montgomery *are* NLM collections, so overlap was a live risk rather than a
formality. `src/eval/leakage.py` checks patient id, cached file path and pixel
content on every split. Candidates are found by perceptual hash and confirmed
by pixel correlation against a 0.95 bar — hashing alone falsely flagged half
the test set. Results in `T11`.

## 5. Explainability

| Method | Applied to | How |
|---|---|---|
| Grad-CAM | CXR | Hooks ResNet `layer4[-1]`; gradient-weighted activations, ReLU, resized to 224 × 224 |
| Grad-CAM, slice-reduced | CT | Hooks the last `Conv3d`, collapses volumetric saliency to per-slice scores, returns top-k slices |
| Gradient × (input − baseline) | Clinical, genomic | Signed per-feature contributions against an averaged reference |
| MC-Dropout | Both heads | 20 passes with dropout forced on; SD of the positive class |
| Gate weights | All modalities | Read directly from the forward pass |

**Two points of precision.** The tabular attribution is **not SHAP** — no
coalition sampling, no efficiency guarantee, one reference rather than a
distribution; the `shap` package is not a dependency. And it is computed
against the **resistance** head, because the TB head cannot read those features
at all; requesting it against the TB head raises rather than returning a row of
zeros.

The gate weights are **intrinsic, not post-hoc**: they are part of how the
model computes its answer, so reporting them is reporting what it did.
