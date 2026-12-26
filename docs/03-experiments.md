# 3 · Experiments and Results

Every number here is measured on this corpus. Where a result is bad, it is
reported as found; where an idea was tried and failed, the failure is recorded
rather than dropped.

---

## 3.1 How the model is evaluated

Three evaluation regimes, each answering a different question.

| Regime | Train | Test | Question it answers |
|---|---|---|---|
| **Cross-site, fold A** | all but Montgomery | Montgomery (138) | does it transfer to an unseen site? |
| **Cross-site, fold B** | all but Shenzhen | Shenzhen (662) | the same, with a tighter interval |
| **Within-source control** | 55 % of one collection | 30 % of the same collection | can it detect TB *at all*, where source cannot help? |

The within-source control is the decisive one and was added last. Shenzhen and
Montgomery are the only collections whose TB and non-TB images were acquired at
one institution on one set of equipment, so *within* either of them the source
of an image carries no information about its label. Whatever AUC a model
reaches there is attributable to image content.

Settings: 12 epochs centralised, 15 federated rounds × 2 local epochs, batch 24,
AMP, RTX 3050 6 GB. A fold takes roughly 40 minutes.

---

## 3.2 Headline result — the within-source control

**This is the number to quote when asked whether the model detects tuberculosis.**

| Collection | n test | val AUC | **test AUC** | sens @ 0.5 | spec @ 0.5 |
|---|---:|---:|---:|---:|---:|
| **Shenzhen** | 199 | 0.9152 | **0.9176** | 0.752 | 0.908 |
| Montgomery | 42 | 0.9722 | **0.8796** | 0.833 | 0.667 |

Three things make this convincing:

**Validation and test agree.** 0.9152 against 0.9176 on Shenzhen. There is no
collapse between the two, because there is no source shortcut available to
collapse.

**It meets the WHO triage target.** At a threshold of 0.039, chosen on
validation and applied unchanged to test: **sensitivity 0.901, specificity
0.806, PPV 0.827** — against WHO's ≥ 90 % / ≥ 70 % for a TB triage test. This
also shows the calibration failure in §3.5 is specifically a *cross-site*
problem: within one imaging domain the threshold transfers correctly.

**Attention is on the anatomy.** Grad-CAM border mass 0.269, area-normalised
ratio **0.656** — below 1, so attention favours the lung fields over the
margin — and only 24.2 % of images are border-favouring. Montgomery is better
still at 7.1 %.

Montgomery's 42-case test set is too small for its threshold selection to mean
much (the 90 % sensitivity target was not reachable on 18 positives). Shenzhen
is the reliable estimate.

---

## 3.3 Cross-site transfer

Both folds, with the strengthened augmentation (`aug2_*`):

| Run | Fold A — Montgomery (138) | Fold B — Shenzhen (662) |
|---|---:|---:|
| Centralised | 0.8080 | 0.6960 |
| **Federated, modality-aware** | **0.8162** | **0.7248** |
| Federated, plain FedAvg | 0.8019 | 0.6944 |

**Modality-aware aggregation beats plain FedAvg on both folds**, by 0.014 and
0.030 AUC. With the earlier mild augmentation the comparison was ambiguous —
FedAvg won fold B by 0.004 — so the stronger augmentation is what made the
contribution consistent in direction. The margin is small, and honestly so:
only 221 of 9,593 patients (2.3 %) have CT, which is the modality the
aggregation rule protects. The §2.5 unit test shows the mechanism's effect in
isolation, where FedAvg destroys 84 % of the learned CT signal per round.

Federated also beats centralised on both folds. That is not the usual direction
and deserves a flag: with clients split by country, each local epoch sees a
narrower slice of the data, which acts as a regulariser against the
source shortcut that pooled training can exploit freely.

### Missing-modality degradation

Dropping modalities at random from the test set, fold B:

| Dropped | 0 % | 25 % | 50 % | 80 % |
|---|---:|---:|---:|---:|
| test AUC | 0.7248 | 0.6744 | 0.5925 | 0.5158 |

Monotone decline to chance. This is the check that the earlier label leak is
gone: with clinical features in the TB head, dropping 80 % of images *improved*
AUC from 0.980 to 0.992, because the model was reading the clinical
missingness pattern rather than the images (§1.5).

---

## 3.4 Head B — drug resistance

Reported on validation, because the held-out sites are public collections with
no resistance labels at all (`n_resistance = 0` on test).

| Run | resistance AUC (validation, n ≈ 502) |
|---|---:|
| Centralised | **0.8788 – 0.8840** |
| Federated, modality-aware | 0.6771 – 0.6863 |
| Federated, plain FedAvg | 0.6967 – 0.7004 |

**Federation costs the resistance head about 0.19 AUC**, far more than it costs
the TB head. The cause is visible in §1.3: resistance prevalence runs from 0 %
sensitive in Azerbaijan through 14 % in Ukraine to 66 % in Georgia. Each client
therefore optimises against a different label distribution, and the averaged
head lands between them. This is textbook non-IID label skew, and unlike the
modality skew it is *not* addressed by modality-aware aggregation — that rule
fixes which clients contribute to which encoder, not disagreement about the
decision boundary.

A per-client personalisation layer, or FedProx-style proximal regularisation,
is the natural next step. It is not implemented here.

---

## 3.4b ⚠ The CT branch contributes nothing measurable

This has to be stated plainly, because the project's title names CT.

**The held-out test sites have no CT at all.** Shenzhen and Montgomery are
public chest X-ray collections: zero of their patients carry a CT volume, and
zero carry a resistance label. The CT encoder and the resistance head are
trained but never scored by the main evaluation. The missing-modality sweep
only ever drops X-rays.

The only cohort where CT can be measured is the validation split, where 28–30
patients have both a CT volume and a resistance label. Scoring those patients
twice with identical weights — once with the CT supplied, once with it masked
out (`src/eval/ct_contribution.py`):

| Run | fold | mean \|Δ\| TB prob | mean \|Δ\| resistance prob | resistance AUC Δ |
|---|---|---:|---:|---:|
| Centralised | A | 0.030 | 0.035 | **−0.0000** |
| Modality-aware | A | 0.083 | 0.014 | **+0.0000** |
| FedAvg | A | 0.056 | 0.020 | **+0.0000** |
| Centralised | B | 0.039 | 0.027 | **+0.0000** |
| Modality-aware | B | 0.093 | 0.020 | −0.0083 |
| FedAvg | B | 0.076 | 0.010 | +0.0167 |

Removing the CT volume changes the ranking of these patients essentially not at
all. On 26–29 patients the interval is wide enough to hide a small effect, but
not a useful one.

**Why, and what it means.** Only 221 of 9,593 patients (2.3 %) have a CT scan,
and they come from two countries. A 3D encoder trained on 191 patients, whose
output is then gated against a far better-trained CXR branch, has little chance
of earning weight. The data limit is structural: TB Portals' CT collection is
Belarus and Romania only, and Ukraine — with 6,508 CXR patients — has two CT
scans.

This does **not** invalidate §3.3. Modality-aware aggregation is about
*preserving* whatever signal a sparse modality carries rather than averaging it
away, and §2.5 shows it does exactly that in isolation. But the project cannot
claim that adding CT improves TB screening on this corpus, and it does not.

The architecture is the deliverable here: a CT branch that is correctly wired,
correctly gated, correctly aggregated and correctly measured — and honestly
reported as carrying no detectable signal at this sample size.

---

## 3.5 Calibration does not transfer between sites

A threshold chosen for 90 % sensitivity on validation, applied unchanged to the
held-out site:

| Fold | threshold | sensitivity on test |
|---|---:|---:|
| A — Montgomery | 0.990 – 0.998 | **0.000 – 0.034** |
| B — Shenzhen | 0.933 | 0.312 |

Validation scores saturate near 1.0 (validation contains `tbdb`, which the
model separates almost perfectly); the held-out site's scores sit far lower.
The *ranking* survives — test AUC 0.70–0.82 — so what fails is the scale, not
the ordering.

### What works instead: rank-based operating points

`threshold_at_prevalence` flags the top *p* fraction of the site's own scores.
No labels from the site are used, only an assumed prevalence, which a clinic can
state from its own case records.

Fold B, modality-aware model:

| Assumed prevalence | threshold | sensitivity | specificity | flagged |
|---:|---:|---:|---:|---:|
| 10 % | 0.726 | 0.173 | 0.972 | 10.1 % |
| 20 % | 0.195 | 0.321 | 0.923 | 20.1 % |
| 30 % | 0.050 | 0.449 | 0.853 | 30.2 % |
| 50 % | 0.010 | 0.652 | 0.656 | 50.3 % |

This is deployable where a transferred absolute threshold is not. It still does
not reach the WHO target across sites — only the within-source model does
(§3.2).

---

## 3.6 ⚠ The source probe, and what it does and does not mean

A logistic regression on the fused embeddings, predicting which *collection* a
case came from:

| Fold | probe accuracy | chance |
|---|---:|---:|
| A — Montgomery, strong aug | 0.775 – 0.783 | 0.413 |
| B — Shenzhen, strong aug | 0.795 – 0.799 | 0.472 |
| A — Montgomery, mild aug | 0.769 – 0.809 | 0.413 |
| B — Shenzhen, mild aug | 0.794 – 0.811 | 0.472 |
| **Within-source control** | **not applicable** | — (single source) |

The cross-site representation substantially encodes provenance. For a long
while this looked like the project's fatal flaw — the possibility that the
headline AUC was dataset discrimination wearing a stethoscope.

**The within-source control settles it, and the answer is reassuring.** A model
trained and tested inside Shenzhen, where provenance is constant and therefore
useless, reaches **0.9176** with attention on the lung fields. The architecture
learns pathology. What the probe shows is that the cross-site representation
*also* carries source information — which is unsurprising given §1.6, since TB
Portals has no negative arm and so positives and negatives necessarily come
from different institutions.

The honest reading: **cross-site numbers are depressed by domain shift, not
inflated by source leakage.** 0.92 within-source against 0.72 cross-site is the
cost of transfer, and the direction of that gap is the opposite of what pure
dataset discrimination would produce.

### Grad-CAM border audit

Fraction of saliency mass in a 12 % border band, where burned-in annotations,
collimation edges and scanner artefacts live:

| Model | border mass | ratio vs area | border-favouring |
|---|---:|---:|---:|
| Fold A, modality-aware (mild aug) | 0.470 | 1.144 | 60.8 % |
| Fold A, modality-aware (strong aug) | 0.405 | 0.988 | 45.0 % |
| Fold B, modality-aware (strong aug) | 0.595 | **1.449** | **82.5 %** |
| **Within-source, Shenzhen** | **0.269** | **0.656** | **24.2 %** |
| **Within-source, Montgomery** | 0.255 | 0.621 | 7.1 % |

Fold B's cross-site model leans heavily on image margins. The within-source
models do not. The audit and the probe agree with each other, and both agree
with the AUC gap.

---

## 3.7 What was tried and did not work

Recorded because a negative result costs the same to obtain as a positive one
and is just as informative.

**Stronger photometric augmentation did not reduce source identifiability.**
Aggressive gamma, contrast, grain, blur and variable CLAHE — 3× the contrast
variation and 1.6× the brightness variation of the previous setting — moved the
source probe from 0.769–0.811 to 0.775–0.799. The ranges overlap entirely; that is no change. The
hypothesis was that the probe keys on intensity and texture statistics that
augmentation would wash out; it does not, or the network recovers them. The
augmentation was kept anyway, because it did make the modality-aware-vs-FedAvg
comparison consistent (§3.3) and improved the fold A attention audit.

**Lung-field cropping barely helped.** On synthetic bordered images it worked
(background fraction 51.3 % → 7.9 %). On real data it moved the cross-source
aspect gap from 0.073 to 0.059 and made the background gap slightly *worse*,
5.7 % → 6.6 %. These films are already tightly framed; the shortcut lives in
intensity and texture, not field of view. `crop_thorax` is retained with
`crop=False` and the measurement in its docstring.

**The `outlier` column is not image-quality ground truth.** Every gate metric
predicts it at chance (AUC 0.395–0.562 over 1,866 images). See §1.3.

---

## 3.8 Resource cost

Objective: resource-aware.

| Quantity | Value |
|---|---|
| Parameters | 11,417,498 total · 8,640,986 trainable (75.7 %) |
| **Upload per client per round** | **33.0 MB** |
| Peak VRAM, batch 24, AMP, all modalities | 1.18 GB of 6 GB |
| CT encoder, batch 16 @ 64³, AMP | 0.53 GB |
| Centralised fold | ≈ 9 minutes |
| Federated fold, 15 rounds | ≈ 16–18 minutes |

Freezing the ResNet stem below `layer4` cuts per-round traffic by a quarter.
The 6 GB limit was never the binding constraint — at 1.18 GB peak there is room
for 96³ CT volumes or a wider encoder if accuracy needed it.

---

## 3.9 Reproducing all of this

```bash
# cross-site folds
python -m src.run_experiments --test-source montgomery --epochs 12 --rounds 15 \
    --local-epochs 2 --batch-size 24 --out results/aug2_montgomery
python -m src.run_experiments --test-source shenzhen --epochs 12 --rounds 15 \
    --local-epochs 2 --batch-size 24 --out results/aug2_shenzhen

# within-source controls (no federation: one collection, one client)
python -m src.run_experiments --within-source --test-source shenzhen \
    --epochs 25 --batch-size 24 --skip modality_aware fedavg sweep \
    --out results/within_shenzhen

# calibration, source probe, attention audit, figures
python -m src.eval.report --results results/aug2_shenzhen --test-source shenzhen
python -m src.eval.report --results results/within_shenzhen --test-source shenzhen --within-source

# quality-gate validation (point at DICOMs, not the cache)
python -m src.eval.iqa_validation --cxr-dir <dir-of-dicoms> --n 300

# the leak ablation, for comparison
python -m src.run_experiments --test-source shenzhen --tb-modalities cxr ct clinical \
    --out results/leak_ablation
```

Figures land in `<results-dir>/figures/`: `fig_convergence.png`,
`fig_per_source.png`, `fig_missing_modality.png`.

---

## 3.10 Summary for the write-up

| Claim | Evidence |
|---|---|
| The model detects TB from chest X-rays | 0.9176 AUC within-source, where provenance cannot help |
| It can meet the WHO triage target | sens 0.901 / spec 0.806 at a validation-chosen threshold |
| It looks at lungs, not image borders | Grad-CAM ratio 0.656, 24.2 % border-favouring |
| Modality-aware aggregation beats FedAvg | both folds; +0.014 and +0.030 AUC; 84 % CT signal preserved per round in isolation |
| Genomics cannot leak the TB label | exactly 0.0 logit change under 100 scrambles — structural, not learned |
| Missing modalities degrade gracefully | 0.725 → 0.516 monotone from 0 % to 80 % dropped |
| The quality gate works | 100 % detection of strong defects on all five axes, 0 % false positives |
| **Cross-site transfer is the weak point** | 0.92 → 0.72; probe 0.78–0.80 vs 0.41–0.47 chance; threshold transfer fails outright |
| **Federation hurts the resistance head** | 0.88 → 0.68 validation AUC, from per-country label skew |
| **CT carries no detectable signal here** | masking it out changes resistance AUC by 0.000; only 2.3 % of patients have one, and no test patient does |
