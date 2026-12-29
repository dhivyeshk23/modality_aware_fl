# Claims and their evidence

Read before writing. Left column is a sentence the paper may make; right
column is what backs it. Anything not on this list has not been measured.

## Supported

| Claim | Evidence |
|---|---|
| Detects TB from chest radiographs at AUC 0.9172 ± 0.0105 | `T2`, three seeds, n = 199, within-source where provenance cannot help |
| Meets the WHO triage-test target | sens 0.901 / spec 0.806 at a validation-chosen threshold (`T2`, `T6`) — **within-source only** |
| Federated training matches centralised to within run-to-run noise | `T3`: medians +0.0088 and +0.0164, both means inside half an sd of zero, 3/5 folds each |
| Synchronising more often improves cross-site AUC | `T5`: mean +0.0217, 3/4 positive, +0.034 to +0.059 on the weaker fold |
| Modality-aware aggregation is the more stable rule | `T4`: fold-B range 0.0589 vs 0.1099; SD 0.0474 vs 0.0662 |
| Modality-aware aggregation preserves a sparse modality's encoder | 9.000 against FedAvg's 1.404 — 84% of learned CT signal destroyed per round, exact, in isolation (`scripts/demo_aggregation.py`) |
| Neither genomics nor clinical data can leak the TB label | exactly 0.0 logit change under 100 scrambles of either — structural, not learned |
| Absent modalities receive exactly zero weight | verified under every mask tested (`scripts/verify_guarantees.py`) |
| No patient or image crosses the split boundary | `T11`: 0 overlap at three levels on four splits; max correlation 0.886 vs a 0.95 bar |
| Missing modalities degrade gracefully | `T7`: 0.706 → 0.522 monotone from 0% to 80% dropped |
| The quality gate detects acquisition defects | `T12`: 100% detection of strong defects on five axes |
| Live genomic features improve the resistance head | +0.077 to +0.090 federated, +0.024 to +0.039 centralised; six of six runs (`T8`) |
| The data partition is genuinely non-IID | `T16`: largest client 4,200 patients, smallest 4; CT in two countries only |

## Not supported — do not write these

| Tempting claim | Why it fails |
|---|---|
| "Modality-aware aggregation improves TB AUC over FedAvg" | `T3`: mean +0.0072, sd 0.0312, 4/7 — not separable from zero. The two rules are bit-identical on every parameter a held-out prediction reads |
| "Federated learning outperforms centralised training" | `T3`: both means are negative; only the medians are positive. Parity is the claim |
| "Resistance test AUC is 0.92" | `T8` is **validation** AUC. No cross-site test patient has genomics |
| "The system uses SHAP" | It uses gradient × (input − baseline). `shap` is not a dependency and the code says so explicitly |
| "CT improves TB detection" | Masking CT changes resistance AUC by 0.000; no held-out test patient has a CT at all |
| "The gate learns to weight imaging modalities" | With both present it returns 0.4998/0.5002 and barely varies — only 2.3% of training patients had a CT |
| "Grad-CAM confirms the model attends to lung pathology" | True within-source (ratio 0.656); **false cross-site** (1.287, 71.7% border-favouring). Do not quote the favourable one alone |
| "Suitable for clinical screening" | Cross-site models reach 1.7% sensitivity at their calibrated threshold. Research system, not a medical device |
| "Validated explainability" | Only Grad-CAM attention and the quality gate are quantified. Role-adaptive output, tabular attribution and CT slice selection have no supporting number |
| "The frequency result is robust" | One seed per configuration |
| "30×1 is more efficient" | It doubles communication: 10.37 GB against 5.19 GB |

## Claims withdrawn during the work

Worth a line in the paper, because they show the evaluation was adversarial
rather than confirmatory:

1. **"Modality-aware aggregation beats FedAvg by 0.014–0.030 AUC."** Held on
   two runs; did not survive seven. Withdrawn, and replaced with the
   mechanistic explanation of why it cannot show here.
2. **"Federated beats centralised."** Held before the genomic fix; the fix
   changed the centralised baseline and the margin reversed. Withdrawn.
3. **"SHAP explains the clinical features."** The method was never SHAP.
   Renamed and documented.

## Limitations to state explicitly

1. Cross-site AUC 0.68–0.83 against 0.92 within-source — domain shift.
2. Probability calibration does not transfer between sites.
3. Representations encode the source collection at 0.77–0.79 vs ~0.45 chance.
4. CT is present for 2.3% of patients and absent from every test set.
5. Genomics exists only for TB-positive patients, so the TB head is wired to
   exclude it; this is a property of the corpus, not a design preference.
6. The resistance head is evaluated on validation data only.
7. One seed for the frequency experiment; `le1_*` and `gen_*` share centralised
   baselines, so the five configurations are not five independent folds.
8. Role-adaptive explanation is unvalidated — no user study, no clinician
   rating.
9. All results come from a single set of training runs on one machine and have
   not been independently reproduced (see `../EVIDENCE.md` §7).
