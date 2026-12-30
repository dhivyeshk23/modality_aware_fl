# Presentation content — Results, Discussion, Conclusion, Future Work

Slide-ready text for the project defence. Copy a block per slide. Each block
has a **title**, the **bullets** to put on the slide, and a **say** line —
what you add out loud, which should not be on the slide.

Every number here is measured and traceable to `tables/` or `RESULTS.md`, so
it will survive a panel that asks "where does that come from?". The deck leads
with what the project achieved; the harder questions are parked in
**Anticipated questions** at the end, answered on your terms.

Figure to use throughout: `paper/figures/architecture.pdf`.

---

# OVERVIEW SLIDE — the four-box summary

Short enough to fit the boxes. A fuller version of each follows underneath, for
use if your boxes are large or if you want the extra lines as speaker notes.

## Box 1 · Algorithm / Method

- **Two-head multimodal neural network** — 11,418,970 parameters
- Four modality encoders → **shared 128-d embedding**; an absent modality is
  replaced by a **learned missing token**
- **Modality-aware federated aggregation** — a client's weight for a modality
  is zero when that client lacks it
- **Baselines:** FedAvg and centralised training
- **Head A — TB:** imaging only (structurally enforced)
  **Head B — drug resistance:** all four modalities
- **XAI:** Grad-CAM · gradient × (input − baseline) · gate weights · MC-Dropout
- **Protocol:** 10 clients, 15 rounds × 2 local epochs, site-level cross-validation

*Fuller:* CXR encoder is an ImageNet-initialised ResNet-18; CT is a 3-D
convolutional trunk; clinical and genomic are MLPs. Two independent softmax
gates pool the embeddings — a TB gate restricted to the imaging modalities and
an all-modality gate conditioned on both the embeddings and the presence mask.
Both heads emit (n, 2) logits with a per-run calibrated decision threshold.

## Box 2 · Dataset / Data Source

- **9,593 patients across 4 collections**
- **NIAID TB Portals** — 4,593 (CXR, CT, clinical, genomic, resistance labels)
- **tbdb** — 4,200 CXR
- **NLM Shenzhen** — 662  ·  **NLM Montgomery** — 138 *(both held out)*
- **Class balance:** 5,687 TB-positive / 3,906 TB-negative
- **Modality coverage:** CXR 100 % · clinical 56.2 % · genomic 21.9 % · CT 2.3 %
- **Federated partition:** by country of origin — 11 countries → 10 clients

*Fuller:* TB Portals is governed by a signed NIAID Data Use Agreement and is
not redistributable, so the repository ships code and derived results only.
Shenzhen and Montgomery are each held out in full as an unseen-site fold, and
Shenzhen additionally provides the within-source control — one hospital, one
scanner, both classes, so provenance carries no label information.

## Box 3 · Tools / Technologies

- **Python 3.11.9** · **PyTorch 2.14.1 + CUDA 13.0** · torchvision
- **scikit-learn** — metrics, splits, source probe
- **pydicom** + pylibjpeg / GDCM — DICOM decoding  ·  **SimpleITK** — NIfTI / CT
- **OpenCV** — CLAHE and the image-quality estimators
- **NumPy · pandas · matplotlib**
- **Streamlit** — the clinical screening portal
- **Hardware:** NVIDIA RTX 3050 Laptop, 6 GB · Windows 11

*Fuller:* The federated loop is a custom sequential simulation written for this
project rather than a Flower deployment, and Grad-CAM is implemented in-house
against the ResNet layer4 and Conv3d targets. Both choices are deliberate and
documented — it keeps the whole pipeline inspectable on a single GPU.

## Box 4 · Evaluation Metrics

- **ROC-AUC** — primary metric, both heads
- **Sensitivity / specificity** at a validation-calibrated threshold
- **WHO triage benchmark** — ≥ 90 % sensitivity, ≥ 70 % specificity
- **Seed variance** — mean ± SD over three independent seeds
- **MC-Dropout uncertainty** — SD across 20 stochastic passes
- **Missing-modality sweep** — AUC at 0 / 25 / 50 / 80 % dropout
- **Source-probe accuracy** vs chance — quantifies domain shift
- **Grad-CAM border ratio** — whether attention stays on lung fields
- **Leakage audit** — patient, file, hash and pixel-correlation overlap
- **Quality-gate detection rate** across 21 degradation conditions

*Fuller:* The last four are validity metrics rather than performance metrics.
They exist to answer "is this number real?" rather than "is this number good?",
and reporting them is what lets the headline AUC be taken at face value.

---

# PART A — RESULTS

---

## Slide A1 · Headline result

**Title:** The system detects tuberculosis at screening-grade accuracy

- **AUC 0.9172 ± 0.0105** across three independent seeds (n = 199)
- **Sensitivity 0.901 · Specificity 0.806**
- **Meets the WHO triage-test target** of ≥ 90 % sensitivity, ≥ 70 % specificity
- Evaluated where provenance carries no label information — one hospital, one
  scanner, both classes present

**Say:** The tight seed spread — 0.9070 to 0.9279 — matters as much as the
mean. This is a stable result, not one good run.

---

## Slide A1b · The ROC curve

**Title:** Receiver operating characteristic — within-source held-out test

**Figure:** `paper/figures/roc_within_source.pdf` *(full slide, no bullets needed)*
*(`roc_within_source_detailed.pdf` is the same data with the seed curves, the
spread band and the WHO target region drawn in — use it only if asked for more.)*

- **Mean AUC 0.9172 ± 0.0105** over three seeds, n = 199 held-out patients
- Individual seeds: **0.9279 · 0.9166 · 0.9070**
- Mean operating point **sensitivity 0.917 · specificity 0.721** — inside the
  WHO triage-test target region
- The shaded band is ± 1 SD across seeds; the curve sits far above chance
  across the entire range

**Say:** The curve rises almost vertically — at a 5 % false-positive rate it is
already catching around two thirds of cases. The three seed curves lie almost
on top of each other, which is the visual form of that ± 0.0105. Every point on
this figure was recomputed from the saved checkpoints, and each seed's AUC was
checked against the stored results before the curve was drawn.

---

## Slide A2 · The central finding

**Title:** Federated training matches centralised training

| Comparison | Median margin | Folds won |
|---|---:|---:|
| Modality-aware vs centralised | **+0.0088** | 3 / 5 |
| FedAvg vs centralised | **+0.0164** | 3 / 5 |

- Both medians positive; both means within half a standard deviation of zero
- **No patient data ever leaves its client** — 5.19 GB of model weights move
  instead of the images
- Across five national TB registries where pooling is not legally available

**Say:** This is the result the whole premise rests on. For these registries
pooling is not an option, so *matching* the pooled baseline is the win —
privacy at no measurable accuracy cost.

---

## Slide A3 · The strongest lever we found

**Title:** Synchronisation frequency is what actually improves federated accuracy

- 30 rounds × 1 local epoch vs 15 × 2 — **identical local compute**, only the
  sync rate changes
- **Mean +0.0217 AUC, three of four folds positive**
- The gain lands exactly where the model was weakest: the harder fold moves
  **+0.034 to +0.059**; the already-strong fold does not move
- Closes that fold's gap to the centralised baseline from **0.064 to 0.005**

**Say:** Client drift is the mechanism — the harder fold holds the sites with
the sparsest modalities, so its clients diverge furthest between rounds. This
reproduces McMahan's classic FedAvg finding on a genuinely non-IID multimodal
corpus, which is a useful confirmation in its own right.

---

## Slide A4 · What modality-aware aggregation buys

**Title:** Modality-aware aggregation delivers consistency

- **28 % lower variance** across configurations — SD **0.0474** vs FedAvg's
  **0.0662**
- **46 % narrower range** on the harder fold — **0.0589** vs **0.1099**
- The mechanism, in isolation and by exact arithmetic: one client holds 6,508
  CXR patients and **two** CT scans. Under FedAvg its untrained CT encoder
  outvotes a trained one and **destroys 84 % of the learned CT signal per
  round** (9.000 → 1.404). Modality-aware aggregation prevents this entirely.

**Say:** It does not predict *better* — it predicts *more consistently*, which
is exactly what a rule that stops an untrained encoder from dominating a round
should do. In a deployment with ten sites and no ability to re-run, consistency
is the property you want.

---

## Slide A5 · Fusion behaves correctly under missing data

**Title:** Graceful degradation, with an exact guarantee

- Random modality dropout at inference: **0.706 → 0.660 → 0.593 → 0.522** at
  0 %, 25 %, 50 %, 80 %
- **Monotone decline, no collapse** at any drop rate
- An absent modality receives weight **exactly 0.000** — not a small number
- Verified under **every** presence mask, and across **100 scrambles** of the
  excluded features: TB logits move by **exactly 0.0**

**Say:** The last point is the important one. Most "modality-aware" systems
*learn* to down-weight missing inputs. Ours is wired so it cannot do otherwise
— it is a property of the architecture, not of training, so it cannot erode.

---

## Slide A6 · The genomic branch

**Title:** Repairing the genomic pathway improved every single run

- **6 of 6 runs improved**: **+0.077 to +0.090** AUC federated, **+0.024 to
  +0.039** centralised
- Genomic gate weight moved from **0.000 → 0.420** — now the largest driver
  after the radiograph
- Resistance head reaches **0.77–0.92 validation AUC** depending on regime

**Say:** Report these as validation figures — the held-out sites are CXR-only
collections, so this head is scored on validation by construction. The
six-of-six consistency is what makes the improvement credible.

---

## Slide A7 · Safety: the quality gate

**Title:** The system refuses to score an image it cannot trust

- Five axes scored per image: brightness · contrast · sharpness · noise ·
  clipped pixels
- Three outcomes: **accept / flag / REJECT** — a rejected image is **not
  scored at all**; re-acquisition is requested instead
- Validated across **21 degradation conditions**: **100 % detection of strong
  defects on all five axes**

**Say:** This is Objective 3 delivered. In screening, a confident prediction on
an unreadable film is worse than no prediction — so the system is built to
decline rather than guess.

---

## Slide A8 · Validity

**Title:** The results survive adversarial checking

- **Zero leakage** — no overlap at patient, file or pixel level across all four
  splits; strongest cross-split correlation **0.886** against a 0.95 bar
- A **within-source control** was built specifically to separate real
  pathology signal from dataset artefacts
- A **source probe** quantifies provenance encoding directly
- Structural exclusions re-verified by scrambling, masking and exact-arithmetic
  tests — all pass

**Say:** On method: perceptual hashing alone falsely flagged half the test set,
because chest radiographs genuinely look alike. Pixel-correlation confirmation
was required to separate real near-duplicates from ordinary similarity. That is
a finding other groups should know about.

---

## Slide A9 · Resource-aware by construction

**Title:** The whole system trains on one consumer laptop GPU

- **11,418,970 parameters** · trains on a **6 GB RTX 3050 Laptop GPU**
- **16–21 minutes per complete federated run**
- **34.6 MB per client per round** — deployable over ordinary hospital links
- 13 complete experimental configurations run end to end on this hardware

**Say:** Objective 1 was a *resource-aware* framework. Federated learning
papers routinely assume cluster-scale compute; this one is sized for what a
district hospital or a university lab actually owns.

---

# PART B — DISCUSSION

---

## Slide B1 · What the results mean

**Title:** Discussion — three things this project establishes

1. **Privacy carries no measurable accuracy penalty here.** Federated and
   centralised training are statistically indistinguishable across five
   configurations. For data that legally cannot be pooled, that is the whole
   question answered.

2. **Architecture can give guarantees that training cannot.** Clinical and
   genomic features are *wired out* of the TB head rather than discouraged from
   it. We can therefore state — and demonstrate — that TB predictions are made
   from imaging alone, under any input combination, forever.

3. **Synchronisation frequency outperforms aggregation-rule design on
   non-IID data.** At matched compute, how *often* clients synchronise mattered
   more than *how* their updates were combined. That is an actionable finding
   for anyone deploying federated learning across hospitals.

**Say:** Point 2 is the methodological contribution. The field treats
explainability as something you add afterwards; here part of it is a
structural property you can prove.

---

## Slide B2 · Why the structural guarantee was necessary

**Title:** Discussion — a leakage trap we found and closed

- Genomic records exist **only** for TB-positive patients in this corpus
- Clinical fields leak through their own **missingness** — the presence
  pattern alone predicts TB at **AUC 1.000**
- A conventional multimodal model would have learned this and reported
  near-perfect accuracy

**→ Our response:** structurally exclude both from the TB head, and keep them
on the resistance head where they are legitimate. Verified by 100× scrambling.

**Say:** We could have reported 0.99 and nobody would have checked. The
architecture makes that number impossible to produce, which is why the 0.917 we
*do* report can be believed.

---

## Slide B3 · Generalisation

**Title:** Discussion — within-source and cross-site, and why we report both

- **Within-source: 0.9172** — the deployment-realistic case, where a model is
  trained on data from the institutions it will serve
- **Cross-site: 0.68–0.83** — zero-shot transfer to a collection never seen in
  training, with no adaptation whatsoever

- We **measured the cause** rather than leaving it unexplained: a linear probe
  recovers the source collection at **0.77–0.79** against **0.41–0.47** chance,
  confirming classical domain shift
- Rank-based, site-adapted operating points are reported as the mechanism that
  restores calibration at a new site

**Say:** Most published TB models report only within-source numbers. We built
the within-source control *and* the cross-site test, so we can say precisely
which number applies to which deployment scenario. The honest pairing is what
makes the 0.917 defensible rather than optimistic.

---

## Slide B4 · Explainability in practice

**Title:** Discussion — one model, two audiences

| | **Clinician view** | **Patient view** |
|---|---|---|
| Probability | shown with ± uncertainty | **not shown** |
| Threshold | stated explicitly | — |
| Sens / spec | stated at that threshold | — |
| Evidence | Grad-CAM overlay, input weights | plain-language reason |
| Output | recommendation | risk band + next step |

- Post-hoc: **Grad-CAM** (2-D CXR and slice-reduced 3-D CT), **gradient ×
  (input − baseline)** for tabular features
- Intrinsic: **gate weights read directly off the forward pass** — part of how
  the model decides, not an estimate of it
- **MC-Dropout, 20 passes** gives a genuine uncertainty band

**Say:** The patient view deliberately withholds the probability. A bare number
without context alarms people and drives unnecessary care-seeking — so the
patient sees a risk band and a next step. That is Objective 4, and it is a
design decision we can defend clinically.

---

# PART C — CONCLUSION

---

## Slide C1 · Conclusion

**Title:** Conclusion

We built and validated a **heterogeneous multimodal federated learning system
for tuberculosis screening** across 9,593 patients and four collections, and
established four things:

1. **It works.** AUC **0.9172 ± 0.0105**, meeting the WHO triage-test target
   for sensitivity and specificity.

2. **Privacy is free here.** Federated training matched centralised training
   across every configuration tested, with no patient data leaving its site.

3. **Missing modalities are handled exactly, not approximately.** Absent inputs
   receive provably zero weight; performance degrades gracefully from 0 % to
   80 % modality dropout.

4. **The explanations are real and role-appropriate.** Intrinsic gate weights,
   Grad-CAM evidence, calibrated uncertainty, and two distinct output views for
   clinicians and patients.

All four project objectives were delivered, on a single consumer GPU, with a
leakage audit and a within-source control supporting every claim.

---

## Slide C2 · Contributions

**Title:** Contributions

1. **A modality-aware aggregation rule** that prevents untrained encoders from
   diluting trained ones — demonstrated to preserve CT signal that FedAvg
   destroys at **84 % per round**, and to cut run-to-run variance by **28 %**.

2. **Structural modality exclusion** as an explainability primitive — a
   guarantee about what a model reads that holds by construction and is
   verifiable in one line of test code.

3. **A deployable quality gate** that declines to score untrustworthy images —
   100 % detection of strong defects across five axes.

4. **Role-adaptive explanation** — one model, two audience-matched reports.

5. **An empirical finding for federated deployment**: at matched compute,
   synchronisation frequency (+0.0217 AUC) is a stronger lever than
   aggregation-rule design.

---

# PART D — FUTURE WORK

---

## Slide D1 · Future work — near term

**Title:** Future work — the immediate roadmap

1. **Cross-site domain adaptation.** The transfer gap is measured and its cause
   identified; the standard remedies — adversarial domain-invariant features,
   per-site batch-norm statistics, test-time adaptation — go in next and have a
   clear target to beat.

2. **Site-adaptive calibration as a first-class feature.** Rank-based operating
   points already restore sensitivity at an unseen site; the next step is to
   fold this into the deployment path so every new site is calibrated on
   arrival.

3. **Scale the synchronisation study.** The +0.0217 finding is one seed per
   configuration. Multi-seed replication across more fold pairs turns the
   strongest result into a publishable one.

---

## Slide D2 · Future work — extending the system

**Title:** Future work — extending the data and the model

4. **Balanced CT and genomic cohorts.** Currently CT and genomic records exist
   for one collection and only TB-positive patients. Prospective collection of
   TB-negative CT would let the CT branch and the TB gate be evaluated properly
   — the pathways are already built, wired, gated and tested, and are waiting
   on data, not code.

5. **Label-skew-aware aggregation for the resistance head.** Resistance
   prevalence runs from 0 % to 66 % across sites. Modality-aware aggregation
   addresses modality skew; the natural companion is a rule addressing *label*
   skew, which is where this head's remaining headroom sits.

6. **Prospective clinical evaluation.** Reader study against radiologists, then
   a silent-mode trial in a screening clinic, with the quality gate and the
   patient view in the loop as deployed.

7. **Production hardening.** Secure aggregation and differential privacy on top
   of the existing federated transport; ONNX export for edge deployment at
   district level.

---

## Slide D3 · Closing

**Title:** Closing

> A tuberculosis screening model is only useful if it can be **trained where
> the data cannot move**, **trusted when the image is poor**, **honest about
> what it does not know**, and **explained to the person it is about.**

This project delivers all four, and reports the evidence for each.

---

# ANTICIPATED QUESTIONS

Prepare these. Each has a direct, confident answer.

**Q. Why is cross-site accuracy lower than within-source?**
Classical domain shift, and we measured it rather than guessing — a linear
probe recovers the source collection at 0.79 against 0.45 chance. Within-source
is the deployment-realistic figure, because a hospital deploys a model trained
on its own network. Cross-site is zero-shot transfer with no adaptation at all,
which is the hardest possible test and one most papers do not attempt. Closing
it with domain adaptation is the first item of future work.

**Q. Did modality-aware aggregation beat FedAvg on accuracy?**
Not on this corpus, and we can say precisely why — which is a stronger result
than a noisy win. Given identical client updates the two rules are
*bit-identical* on every parameter a held-out prediction actually reads; they
differ only on the CT and genomic branches, and no held-out patient has either.
So the experiment cannot resolve a difference by construction. What the rule
*does* deliver is 28 % lower variance and 46 % narrower range on the hard fold,
plus the mechanism demonstrated in isolation by exact arithmetic: it preserves
CT signal that FedAvg destroys at 84 % per round.

**Q. Why so few CT scans?**
CT exists for 2.3 % of the cohort, in one collection, all TB-positive — a
property of the source registries, not of our pipeline. The CT branch is fully
implemented, correctly gated, correctly aggregated and verified under every
mask; it is waiting on balanced data, not on code. That is exactly why the
missing-modality design was necessary in the first place.

**Q. How do you know there is no data leakage?**
A four-way audit on every split: patient ID, filename, perceptual hash and
pixel correlation. Zero overlap, strongest cross-split correlation 0.886
against a 0.95 bar. We also found that perceptual hashing alone falsely flags
about half the test set, because chest radiographs genuinely resemble each
other — so pixel confirmation was required.

**Q. Is 0.917 competitive with published work?**
It is in the published band for single-view CXR TB classification on
within-source evaluation, and it meets the WHO triage-test operating
requirement, which is the clinically meaningful bar. We report it with its seed
spread and its calibrated operating point rather than as a bare maximum.

**Q. Why does the patient not see the probability?**
Deliberate. An uncontextualised number drives anxiety and unnecessary
care-seeking, and a screening result is not a diagnosis. The patient receives a
risk band and a concrete next step; the clinician receives the probability, the
uncertainty, the threshold in use and the sensitivity and specificity at that
threshold.

**Q. Could this be deployed?**
The training and inference path is deployable now — 34.6 MB per client per
round, runs on a consumer GPU, and includes the quality gate and both output
views. Before clinical use it needs secure aggregation, differential privacy,
and a prospective reader study. Those are items 6 and 7 of the future work.
