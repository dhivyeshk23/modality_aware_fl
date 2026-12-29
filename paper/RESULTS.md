# Results — source material

Each finding with the table that carries it. Numbers are in `tables/`; this
file says what they mean and how strongly they can be stated.

---

## R1 · The model detects tuberculosis — `T2`

Trained and tested inside Shenzhen, where every image comes from one hospital
on one scanner so provenance carries no information about the label:

**AUC 0.9172 ± 0.0105** over three seeds (0.9070–0.9279), n = 199.

At a validation-chosen threshold of 0.039: **sensitivity 0.901, specificity
0.806** — meeting the WHO triage-test target of ≥ 90% sensitivity and ≥ 70%
specificity.

This is the headline, and it is the only configuration in which the WHO target
is met. Lead with it.

## R2 · Federated training matches centralised training — `T1`, `T3`

The result that matters for a method whose premise is that pooling is not
permitted. Each rule against its own centralised baseline across five
configurations:

| Comparison | Mean | Median | Folds won |
|---|---:|---:|---:|
| modality-aware − centralised | −0.0056 | **+0.0088** | 3 / 5 |
| FedAvg − centralised | −0.0067 | **+0.0164** | 3 / 5 |

Both means sit within half a standard deviation of zero and both medians are
positive. No patient-level data leaves its client; 5.19 GB of parameters move
instead of the images.

**Phrase it as parity, not superiority.** "Federated training matches
centralised training to within run-to-run noise" is supported. "Federated beats
centralised" is not, and an earlier draft of this project claimed it before the
full run set was in.

For the five national TB registries in this corpus pooling is not legally
available, so matching the pooled baseline *is* the result being sought.

## R3 · Synchronising more often is the strongest intervention — `T5`

At matched local compute — 30 rounds × 1 local epoch against 15 × 2, thirty
local epochs either way — only the synchronisation frequency changes:

**Mean +0.0217, three of four positive.**

The gain concentrates exactly where the model was weakest: fold B moves +0.034
to +0.059 while fold A, already at 0.82, does not move. Client drift is the
mechanism — fold B holds the sites with the sparse modalities, so its clients
diverge furthest between synchronisations. This reproduces the standard FedAvg
result of McMahan et al. on a multimodal, genuinely non-IID corpus.

It is **the only intervention here that exceeded its own noise floor**, and it
takes fold B from 0.064 behind the centralised baseline to 0.005 behind it.

**State the cost.** Compute is matched; communication is not. The 30-round arm
uploads **10.37 GB against 5.19 GB** — double the bandwidth for ~+0.022 AUC.
Under a resource-aware framing that trade has to be in the paper, not omitted.

**Caveat:** one seed per configuration. Do not over-read it.

## R4 · The modality-aware rule does not improve held-out TB AUC — `T3`, `T4`

Seven runs give margins from −0.044 to +0.048, **mean +0.0072, sd 0.0312**,
four positive and three negative. One method's own seed-to-seed range on a
single fold is 0.110. The effect cannot be resolved against that.

**On the seven-versus-five question**, because it will come up: `T3` tabulates
the five post-genomic-fix configurations and reports mean +0.0012. The
seven-run figure adds the two `aug2_*` runs. That is legitimate *for the TB
margin specifically* — the genomic bug could not affect the TB head, which is
structurally blocked from genomic features — even though those runs' resistance
figures are invalid. Both sets give a mean inside one standard deviation of
zero, so the conclusion is unchanged. State which set you used.

**Report this as a mechanistically explained null, which is a result.** The
explanation is in the code, not the statistics: given identical client updates
the two rules are **bit-identical** on the CXR encoder, the clinical encoder
and every shared parameter, differing only on CT and genomic — and no held-out
patient has either. A held-out TB prediction never reads a parameter the two
rules treat differently (`scripts/aggregation_scope.py`).

What the margins *do* support is **stability**: fold-B range 0.0589 against
FedAvg's 0.1099, and SD across all configurations 0.0474 against 0.0662
(`T4`). It does not predict better; it predicts more consistently, which is
what a rule preventing one client's untrained encoder from dominating a round
should do.

The mechanism itself is real and demonstrable in isolation: Ukraine holds 6,508
CXR patients and **two** CT scans, so under FedAvg its untrained CT encoder
outvotes Belarus's trained one and destroys 84% of the learned CT signal per
round (9.000 → 1.404, exact arithmetic, `scripts/demo_aggregation.py`). The
honest framing is that the mechanism works and this corpus cannot show it
paying off downstream.

## R5 · Cross-site transfer is the limitation — `T1`, `T6`, `T10`

Across unseen collections the same architecture reaches **0.68–0.83** AUC
against 0.92 within-source. Three distinct symptoms, all measured:

- **Calibration does not transfer.** A threshold chosen for 90% sensitivity on
  validation gives near-zero sensitivity on an unseen site. `gen_montgomery/
  federated_fedavg` reaches **1.7% sensitivity** at its calibrated threshold.
  Rank-based site-adapted operating points are reported as the alternative
  that does work.
- **Representations encode provenance.** A linear probe recovers the source
  collection at 0.77–0.79 accuracy against 0.41–0.47 chance.
- **Attention drifts to the margins.** Grad-CAM border ratio **1.287 with
  71.7% border-favouring** on `gen_shenzhen`, against 0.656 and 24.2% on the
  within-source control.

Report all three. The within-source control is what shows this is domain shift
rather than the model being a dataset detector — but it bounds how far any
cross-site number can be trusted.

## R6 · Missing modalities degrade gracefully — `T7`

Dropping modalities at random at inference, fold B: 0.7060 → 0.6597 → 0.5928
→ 0.5224 at 0%, 25%, 50% and 80% drop rates. Monotone, with no collapse. The
masking guarantee holds exactly throughout — an absent modality receives 0.0
weight, not a small one.

## R7 · The resistance head, and what the genomic fix bought — `T8`

Validation AUC 0.77–0.92 depending on regime. **Report these as validation
figures.** The cross-site test collections hold no genomic patients, so this
head cannot be scored held-out.

Repairing the dead genomic branch improved **six of six** runs: +0.077 to
+0.090 AUC federated, +0.024 to +0.039 centralised. The genomic gate weight
moved from 0.000 to 0.420, becoming the largest single driver after CXR.

**Federation costs this head about 0.13 AUC** (0.92 → 0.78), down from 0.19
before the fix. The cause is per-country label skew — resistance prevalence
runs 0% to 66% sensitive — and modality-aware aggregation does not help,
because it addresses modality skew, not label skew. Say so.

## R8 · The CT branch carries no detectable signal — `T14`

Only 2.3% of patients have a CT, no held-out test patient has one, and masking
CT out changes resistance AUC by **0.000** on both federated runs. The branch
is correctly wired, gated, aggregated and measured, and contributes nothing at
this sample size.

A related measured negative: the TB gate is **degenerate when both imaging
modalities are present**, returning 0.4998 / 0.5002 with negligible variation,
because the gate rarely saw a both-present case in training. The masking
remains exact. Do not present the TB gate as evidence of learned modality
weighting.

## R9 · Validity checks — `T11`, `T12`

**No leakage.** Zero overlap at patient, file and pixel level on all four
splits; strongest cross-split correlation 0.886 against a 0.95 bar. Worth a
sentence on method: perceptual hashing alone falsely flagged half the test set,
and pixel-correlation confirmation was required to tell near-duplicates from
the ordinary similarity of chest radiographs.

**Quality gate validated.** Detection rate by degradation and severity across
21 conditions; 100% detection of strong defects on all five axes.

---

## Suggested narrative arc

1. The architecture and its structural guarantee (methods).
2. **R1** — it detects TB, 0.9172, WHO target met.
3. **R2** — federation costs nothing measurable against pooling.
4. **R3** — synchronisation frequency is what actually helps.
5. **R4** — the titular rule is a null, explained mechanistically, and buys
   stability rather than accuracy.
6. **R5** — cross-site transfer is the limitation, with three measured symptoms.
7. **R6–R8** — fusion behaviour, resistance head, CT.
8. **R9** — validity.

The honest version is the stronger paper. A reader who finds the leakage audit,
the withdrawn claims and the explained null will believe R1 and R2; one who
finds only favourable numbers will not.
