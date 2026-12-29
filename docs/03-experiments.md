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

### Repeated over three seeds

A single run is an anecdote, so the Shenzhen control was repeated with three
split-and-init seeds (`--seed 42 | 1337 | 7`):

| Seed | test AUC | sens @ 0.5 | spec @ 0.5 | best val AUC |
|---|---:|---:|---:|---:|
| 42 | 0.9279 | 0.871 | 0.857 | 0.9152 |
| 1337 | 0.9070 | 0.772 | 0.908 | 0.8844 |
| 7 | 0.9166 | 0.802 | 0.867 | 0.9012 |
| **mean ± sd** | **0.9172 ± 0.0105** | | | |

Range 0.9070–0.9279 on 199 test cases. **The headline is therefore
0.9172 ± 0.0105, not 0.9176** — the single-run figure sits inside the spread
and was not misleading, but it was never as precise as four decimal places
suggest.

Note that seed 42 reports 0.9279 here against 0.9176 in the table above,
despite being nominally the same run. Both figures are real. The genomic fix
(docs/02 §2.2b) changed the genomic encoder's input width from 1 to 5 on this
split, which changes how many random numbers the initialiser draws, which
changes every weight downstream of it. A seed fixes a run only against
identical code.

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

Both folds, before and after the genomic-branch fix (docs/02 §2.2b). Both are
shown because the fix changed the numbers and replacing them quietly would hide
what the comparison actually reveals.

| Run | Fold A — Montgomery (138) | | Fold B — Shenzhen (662) | |
|---|---:|---:|---:|---:|
| | *before* | *after* | *before* | *after* |
| Centralised | 0.8078 | 0.8078 | 0.6960 | **0.7700** |
| Federated, modality-aware | 0.8162 | 0.8166 | **0.7248** | 0.7060 |
| Federated, plain FedAvg | 0.8019 | **0.8306** | 0.6944 | 0.6831 |

Held-out test TB AUC. "Before" is `results/aug2_*`, "after" is `results/gen_*`.

### ⚠ The modality-aware margin does not survive this comparison

Before the fix, modality-aware aggregation beat plain FedAvg on both folds, by
0.014 and 0.030 AUC, and §3.10 claimed that as a result. It does not survive
re-measurement. Five runs, every one of them a complete 15-round federation of
both rules on an identical split:

| Run | centralised | modality-aware | FedAvg | margin |
|---|---:|---:|---:|---:|
| `aug2_shenzhen` | 0.6960 | 0.7248 | 0.6944 | **+0.0304** |
| `gen_shenzhen` | 0.7700 | 0.7060 | 0.6831 | **+0.0229** |
| `genseed1337_shenzhen` | 0.7256 | 0.7487 | 0.7930 | **−0.0443** |
| `le1_shenzhen` | 0.7700 | 0.7649 | 0.7166 | **+0.0483** |
| `aug2_montgomery` | 0.8078 | 0.8162 | 0.8019 | **+0.0143** |
| `gen_montgomery` | 0.8078 | 0.8166 | 0.8306 | **−0.0140** |
| `le1_montgomery` | 0.8078 | 0.8172 | 0.8241 | **−0.0069** |

**Four positive, three negative, mean +0.0072, median +0.0143, sd 0.0312.**
The average margin is indistinguishable from zero against a spread three times
its size, and the second-largest single margin in the set is a *negative* one.

Now the run-to-run spread on fold B, across three runs of the same
configuration:

| Method | min | max | range |
|---|---:|---:|---:|
| centralised | 0.6960 | 0.7700 | **0.0740** |
| modality-aware | 0.7060 | 0.7649 | 0.0589 |
| FedAvg | 0.6831 | 0.7930 | **0.1099** |

**The spread within one method is twice to four times the gap between
methods.** FedAvg alone moves across a 0.11 AUC range depending on nothing but
the seed. A rule whose effect is ±0.03 cannot be resolved against that. The
honest statement is that **held-out TB AUC cannot separate the two aggregation
rules on this corpus**, in either direction — and with the mean margin at
+0.0072 against a standard deviation of 0.0312, there is no hidden effect that
more seeds would uncover.

One thing the margins do show, and it is the defensible version of the claim:
modality-aware aggregation is the **more stable** of the two rules. Across the
four fold-B runs its range is 0.0589 against FedAvg's 0.1099, and across all
seven configurations its standard deviation is 0.0474 against FedAvg's 0.0662.
It does not predict better. It predicts more consistently, which is what a rule
that stops one client's untrained encoder from dominating a round ought to do.

### Why it cannot, by construction

This is not bad luck, and it is worth stating precisely because it bounds what
any amount of extra compute could show. `scripts/aggregation_scope.py` runs one
aggregation round over the real client composition with identical client
updates and compares the two rules parameter by parameter:

| Parameter group | tensors | max \|FedAvg − modality-aware\| |
|---|---:|---:|
| `encoders.cxr` | 123 | **0.000** — identical |
| `encoders.clinical` | 7 | **0.000** — identical |
| shared: gates, both heads, missing tokens | 16 | **0.000** — identical |
| `encoders.ct` | 12 | 0.440 — differs |
| `encoders.genomic` | 7 | 0.320 — differs |

Every client in this corpus holds CXR and clinical data, so for those encoders
the modality-aware rule averages over the same clients with the same weights
that FedAvg uses — the two are not merely close, they are bit-identical. They
diverge only on CT and genomic, the two modalities some clients lack.

Now look at what a held-out prediction reads. The TB head takes CXR and CT
(§2.2), and **Shenzhen and Montgomery contain no CT at all** — 0 of 662 and 0
of 138. So the forward pass on a test case runs through the CXR encoder, the
learned missing-CT token, the TB gate and the TB head: four things the two
rules aggregate *identically*. Not one parameter on the held-out prediction
path is one the rules treat differently.

Any difference in held-out TB AUC is therefore second-order — the CT and
genomic encoders differ, and their gradients reached the shared trunk over 15
rounds of training. That is a real mechanism, but it is a faint one, and
expecting it to produce a stable 0.03 AUC ranking was the mistake. The measured
mean margin of +0.0072 over seven runs, against a standard deviation of
0.0312, is what that mechanism is worth here:
not nothing in principle, nothing that this evaluation can see.

**What the contribution rests on instead.** The aggregation rule's effect is
measured where it acts, on the CT encoder itself, and there it is exact rather
than statistical: `scripts/demo_aggregation.py` shows Belarus training the CT
encoder to 9.0 while Ukraine's untrained copy sits at 0.0, after which plain
FedAvg yields **1.404** — 84 % of the learned signal destroyed — against
**9.000** under modality-aware averaging. That is arithmetic, reproducible to
the digit, and it does not depend on a held-out score. §2.5.

The corpus simply cannot convert that into a screening result, because the
modality the rule protects is absent from every test patient. A fair evaluation
of the rule needs a held-out set that contains CT. This one does not have one,
and no amount of retraining changes that.

### Aggregation frequency matters more than the aggregation rule

The rule that combines client updates could not be separated from FedAvg
(above). How *often* the updates are combined can be, and the effect is larger
than anything the rule produced.

Both configurations spend **identical compute**: 15 rounds of 2 local epochs
against 30 rounds of 1 local epoch is 30 local epochs either way. The only
difference is how often clients synchronise.

| Fold | Rule | 15 × 2 | 30 × 1 | change |
|---|---|---:|---:|---:|
| Shenzhen | modality-aware | 0.7060 | **0.7649** | **+0.0589** |
| Shenzhen | FedAvg | 0.6831 | **0.7166** | **+0.0335** |
| Montgomery | modality-aware | 0.8166 | 0.8172 | +0.0006 |
| Montgomery | FedAvg | 0.8306 | 0.8241 | −0.0065 |

**Mean +0.0217, three of four positive.** More importantly, the gain is
concentrated exactly where the model was weakest: fold B, the harder transfer,
moves by +0.034 to +0.059, while fold A, already at 0.82, does not move at all.

The mechanism is client drift. With two local epochs between synchronisations,
each client travels further from the shared model before being averaged back,
and on fold B the clients are more heterogeneous — it holds the sites with the
sparse modalities. Halving the local work per round halves the drift. This is
the standard FedAvg result of McMahan et al., reproduced here on a multimodal,
genuinely heterogeneous corpus, and it is the only intervention in this project
that produced a cross-site improvement larger than its own noise floor.

It also narrows the gap to centralised training: on fold B, modality-aware
federation goes from 0.064 AUC *behind* the centralised baseline to 0.005
behind it, which is parity in all but name.

**One caveat, and it matters for a resource-aware claim.** Compute is matched;
**communication is not.** Thirty rounds upload 10.37 GB per rule against 5.19 GB
for fifteen — twice the bytes on the wire, because every round costs a full
model exchange regardless of how little local work preceded it. For a project
whose title says *resource-aware*, that is the trade being made: roughly +0.022
AUC for double the bandwidth. Whether it is worth paying depends on the link,
not on the accuracy alone. Both figures are recorded as `total_upload_bytes` in
each run's `summary.json`.

Reproduce with `--rounds 30 --local-epochs 1`; the runs are `results/le1_*`.

### Federated versus centralised

The earlier claim that federated *beats* centralised does not hold, and has
been withdrawn. What the full set of runs supports is the claim that actually
matters for this method, and it supports it well.

Each rule against its own centralised baseline, across the five post-fix
configurations:

| Comparison | margins | mean | median | wins |
|---|---|---:|---:|---:|
| modality-aware − centralised | −0.064, +0.023, −0.005, +0.009, +0.010 | −0.0056 | **+0.0088** | 3/5 |
| FedAvg − centralised | −0.087, +0.067, −0.053, +0.023, +0.016 | −0.0067 | **+0.0164** | 3/5 |

Both means sit within half a standard deviation of zero, both medians are
positive, and both win three folds of five. The single worst cell, −0.087, is
fold B at 15 × 2 local epochs, which the frequency result above largely
repairs.

**The defensible statement, and it is a strong one: federated training matches
centralised training on this corpus to within run-to-run noise.** No
patient-level data ever leaves its client, 5.19 GB of parameters move instead
of the images, and held-out TB AUC is statistically indistinguishable from
pooling everything in one place. For a method whose entire premise is that
pooling is *not permitted* — which is the actual situation for the five
national TB registries in this data — matching the pooled baseline is the
result being sought. Beating it was never the claim worth making, and the data
does not support it anyway.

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

**Every number previously in this section was produced with a dead genomic
branch** — the encoder was fed a constant `0.0` for every patient (docs/02
§2.2b). Both are reported:

| Run | Fold A — Montgomery | | Fold B — Shenzhen | |
|---|---:|---:|---:|---:|
| | *before* | *after* | *before* | *after* |
| Centralised | 0.8840 | **0.9225** | 0.8788 | **0.9028** |
| Federated, modality-aware | 0.6863 | **0.7765** | 0.6771 | **0.7769** |
| Federated, plain FedAvg | 0.7004 | **0.7788** | 0.6967 | **0.7742** |

Best validation resistance AUC, n ≈ 502.

**Live genomics helps, and helps the federated runs most.** The gain is
+0.077 to +0.090 AUC federated against +0.024 to +0.039 centralised, and it is
consistent across both folds and both aggregation rules — six of six runs
improved, which is a far steadier signal than anything in §3.3. The asymmetry
is explicable: pooled training already sees every site's imaging and clinical
data, while a federated client sees only its own, and strain lineage is one of
the few features that means the same thing at every site.

The gate weights moved with it. On the fold-B modality-aware model, the
resistance gate's weight on genomics went from 0.235 to **0.420** while
clinical fell from 0.091 to 0.121 — but see §4.1b, because the dead branch was
*already* receiving 0.235 while carrying no information at all. The gate weight
is not what makes this result; the AUC is.

**Federation still costs the resistance head**, now about 0.13 AUC (0.92 → 0.78
on fold A, 0.90 → 0.78 on fold B) rather than the 0.19 reported before. The
cause is unchanged and visible in §1.3: resistance prevalence runs from 0 %
sensitive in Azerbaijan through 14 % in Ukraine to 66 % in Georgia. Each client
optimises against a different label distribution and the averaged head lands
between them. This is textbook non-IID label skew, and unlike modality skew it
is *not* addressed by modality-aware aggregation — that rule fixes which clients
contribute to which encoder, not disagreement about the decision boundary.
Consistent with that, the two rules are indistinguishable here too (0.7765 vs
0.7788; 0.7769 vs 0.7742).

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

**Re-measured after the genomic fix**, in case a working genomic branch changed
what the resistance head wanted from CT. It did not: on `results/gen_shenzhen`,
masking CT out moves resistance AUC by **+0.0000** for both federated runs and
+0.0167 for centralised, against mean |ΔTB probability| of 0.041–0.061. Same
conclusion, independently obtained.

This does **not** invalidate §3.3 — but read the two together. Modality-aware
aggregation is about *preserving* whatever signal a sparse modality carries
rather than averaging it away, and §2.5 shows it does exactly that in isolation.
Section 3.3 then shows why that preservation cannot surface in a held-out TB
score here: the rule only touches the CT and genomic encoders, and no held-out
patient has either. The two findings are the same fact seen from both ends —
the CT branch is correctly built and this corpus cannot exercise it. The project
cannot claim that adding CT improves TB screening on this corpus, and it does
not.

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
The *ranking* survives — test AUC 0.68–0.83 — so what fails is the scale, not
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
useless, reaches **0.9172 ± 0.0105** over three seeds, with attention on the
lung fields. The architecture
learns pathology. What the probe shows is that the cross-site representation
*also* carries source information — which is unsurprising given §1.6, since TB
Portals has no negative arm and so positives and negatives necessarily come
from different institutions.

The honest reading: **cross-site numbers are depressed by domain shift, not
inflated by source leakage.** 0.92 within-source against 0.68–0.83 cross-site is the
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

## 3.6b Patient and image leakage audit

A held-out site is only honest if nothing from it also sits in training. Three
checks, run by `src.eval.leakage`, which exits 1 if any of them fails.

**1 · Patient identity.** No `patient_id` in more than one split. This is the
check that matters for TB Portals, where one patient owns several films taken
over months of treatment — two views of the same chest either side of the split
would turn part of the test score into a memory test.

**2 · File identity.** No cached `.npy` path in more than one split, and no two
manifest rows pointing at one file.

**3 · Image content.** The real risk on this corpus: the `tbdb` Kaggle
collection sources its TB images from NLM, and Shenzhen and Montgomery *are*
NLM collections, so a held-out test image could plausibly sit in training under
a different name. Every cached CXR gets a 64-bit difference hash; test images
whose nearest training hash is within 8 bits become candidates, and each
candidate is then confirmed at pixel level by correlating both arrays
(64 × 64, z-scored). Only correlation ≥ 0.95 counts as a duplicate.

| Split | n test | patient overlap | file overlap | hash candidates | confirmed duplicates | strongest correlation |
|---|---:|---:|---:|---:|---:|---:|
| Cross-site, test = Shenzhen | 662 | 0 | 0 | 104,872 | **0** | 0.8891 |
| Cross-site, test = Montgomery | 138 | 0 | 0 | 21,856 | **0** | 0.8861 |
| Within-source, Shenzhen | 199 | 0 | 0 | 6,768 | **0** | 0.9192 |
| Within-source, Montgomery | 42 | 0 | 0 | 291 | **0** | 0.9134 |

**Every split passes.** Nothing is shared at patient, file or pixel level.

**The second stage is not optional, and this is the interesting part.** The
hash alone is a candidate generator, nothing more. Measured over 400 random
images from this corpus, the difference-hash distance between two *unrelated*
chest films has median 21 bits — but a 1st percentile of 8, and 0.19 % of
random pairs land within 5 bits. Every chest film shares the same coarse
layout: dark lung fields either side of a bright mediastinum. Taking the
nearest of 9,455 training hashes, almost every test image therefore has *some*
neighbour inside a small radius by chance alone.

A hash-only audit at a 5-bit radius duly reported **70 of 138** Montgomery test
images as near-duplicates and one as an exact match. Pixel confirmation puts
the strongest correlation anywhere in that fold at **0.886** — the "exact
match" was a hash collision between two different patients, and none of the 70
is a duplicate of anything. Had this been taken at face value it would have
invalidated the entire test protocol on a false alarm.

The confirmed margin is comfortable but not enormous: unrelated neighbours
reach 0.886–0.889 across collections and 0.91–0.92 *within* a single
collection, where one institution and one machine make every film look alike.
The 0.95 bar sits above both, and a true re-encoded duplicate would land above
0.99.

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

**Ensembling several runs does not help, and the reason matters more than the
result.** On fold B a single method's test AUC swings 0.110 on seed alone, so
averaging three runs' probabilities looked like the cheapest available gain.
Measured (`scripts/ensemble.py`, modality-aware checkpoints from
`gen_shenzhen`, `genseed1337_shenzhen` and `aug2_shenzhen`):

| | test AUC |
|---|---:|
| mean of the three individual runs | 0.7265 |
| best single run | 0.7487 |
| **ensemble of all three** | **0.7261** |

No gain over the average run (−0.0004) and 0.023 *worse* than the best one.

Why: an ensemble cancels **independent** error, and there is none to cancel
here. The three runs' predicted probabilities correlate at r = 0.84–0.90, and
their *errors* correlate at **r = 0.965–0.980**. They get the same patients
wrong. Different seeds do not produce different models failing on different
images; they produce the same solution, scoring the same hard cases in a
slightly different order.

**That is the useful finding.** The cross-site failure is *systematic, not
stochastic*. The 0.110 seed-to-seed swing is a reshuffling of the same mistakes,
not independent noise, which means no amount of variance reduction — more seeds,
ensembling, longer training — can recover the lost 0.15 AUC. Only something
that changes *what the model looks at* can: masking the lung fields, domain
adaptation, or more collections with within-source negatives. It is a negative
result that rules out a whole family of cheap fixes, which is worth more than
the 0.02 the ensemble might have bought.

**A trap this surfaced.** Ensembling the three *within-source* seeds would have
been invalid, and not obviously so. `build_within_source_splits` re-draws the
split from one collection, so each seed gets a different test set: seeds 42 and
1337 share only 54 of 199 test patients, and **112 of seed 42's test patients
sit inside seed 7's training set**. Averaging those models would be training-set
leakage presented as an ensemble. Cross-site runs are safe because
`build_splits` holds out an entire collection, so all seeds share one test set
(662 of 662 identical) and no run ever saw it. `scripts/ensemble.py` only
accepts the cross-site split for this reason.

**Perceptual hashing alone cannot audit a chest X-ray corpus for duplicates.**
At a 5-bit radius it flagged half the Montgomery test set as leaked; the true
count is zero. Chest films are too self-similar for a 64-bit hash to separate
"same film" from "same anatomy". The fix was to keep the hash as a recall-first
candidate generator and settle every candidate at pixel level. §3.6b.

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
    --local-epochs 2 --batch-size 24 --out results/gen_montgomery
python -m src.run_experiments --test-source shenzhen --epochs 12 --rounds 15 \
    --local-epochs 2 --batch-size 24 --out results/gen_shenzhen

# within-source controls (no federation: one collection, one client)
python -m src.run_experiments --within-source --test-source shenzhen \
    --epochs 25 --batch-size 24 --skip modality_aware fedavg sweep \
    --out results/within_shenzhen

# split leakage audit (exits 1 on any overlap)
python -m src.eval.leakage --test-source shenzhen --out results/leakage/cross_shenzhen.json
python -m src.eval.leakage --within-source --test-source shenzhen \
    --out results/leakage/within_shenzhen.json

# calibration, source probe, attention audit, figures
python -m src.eval.report --results results/gen_shenzhen --test-source shenzhen
python -m src.eval.report --results results/within_shenzhen --test-source shenzhen --within-source

# quality-gate validation (point at DICOMs, not the cache)
python -m src.eval.iqa_validation --cxr-dir <dir-of-dicoms> --n 300

# three seeds on the headline, for the mean +/- sd in 3.2
for s in 42 1337 7; do
  python -m src.run_experiments --within-source --test-source shenzhen --seed $s \
      --epochs 25 --batch-size 24 --skip modality_aware fedavg sweep \
      --out results/seed${s}_shenzhen
done

# what the two aggregation rules can and cannot change (no data needed)
python scripts/aggregation_scope.py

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
| The model detects TB from chest X-rays | **0.9172 ± 0.0105** AUC within-source over three seeds, where provenance cannot help |
| It can meet the WHO triage target | sens 0.901 / spec 0.806 at a validation-chosen threshold |
| It looks at lungs, not image borders | Grad-CAM ratio 0.656, 24.2 % border-favouring |
| Modality-aware aggregation preserves a sparse modality's encoder | 9.000 against FedAvg's 1.404 — 84 % of the learned CT signal destroyed per round — exact, in isolation (§2.5) |
| **It does not measurably improve held-out TB AUC** | seven runs, margins −0.044 to +0.048, **mean +0.0072, sd 0.0312**, 4 positive / 3 negative; one method's own seed-to-seed range is 0.110; and the two rules are bit-identical on every parameter a held-out prediction reads (§3.3) |
| It is the more *stable* of the two rules | fold-B range 0.0589 against FedAvg's 0.1099; sd across all seven configurations 0.0474 against 0.0662 (§3.3) |
| **Federated training matches centralised training** | each rule's median margin over its own baseline is positive (+0.0088, +0.0164), both means within half an sd of zero, 3 of 5 folds won by each — no patient data leaves its client (§3.3) |
| **Synchronising more often is what actually helps** | 30 rounds × 1 local epoch against 15 × 2 at identical compute: **mean +0.0217**, 3 of 4 positive, and +0.034 to +0.059 on the weaker fold — the only intervention here exceeding its own noise floor (§3.3) |
| Neither genomics nor clinical data can leak the TB label | exactly 0.0 logit change under 100 scrambles of either — structural, not learned |
| No patient or image crosses the split boundary | 0 overlap at patient, file and pixel level on all four splits; strongest cross-split correlation 0.886 vs a 0.95 bar |
| Missing modalities degrade gracefully | 0.725 → 0.516 monotone from 0 % to 80 % dropped |
| The quality gate works | 100 % detection of strong defects on all five axes, 0 % false positives |
| **Cross-site transfer is the weak point** | 0.92 → 0.68–0.83; probe 0.77–0.79 vs 0.41–0.47 chance; threshold transfer fails outright |
| **Federation hurts the resistance head** | 0.92 → 0.78 validation AUC, from per-country label skew |
| Live genomic features help the resistance head | +0.077 to +0.090 AUC federated, +0.024 to +0.039 centralised; six of six runs improved (§3.4) |
| **CT carries no detectable signal here** | masking it out changes resistance AUC by 0.000; only 2.3 % of patients have one, and no test patient does |
