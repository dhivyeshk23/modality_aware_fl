# Heterogeneous Multimodal Federated Learning for Explainable and Resource-Aware Tuberculosis Screening

CXR + CT + clinical + genomic data, trained across simulated hospital clients
with a modality-aware aggregation rule, explained per role, and served through
a screening portal.

---

## Read these in order

| Document | What it covers |
|---|---|
| [PLAN.md](PLAN.md) | The 8-day plan and the design decisions behind it |
| [docs/01-data-pipeline.md](docs/01-data-pipeline.md) | Sources, download sizing, conversion, the quality gate, and the critical data limitation |
| [docs/02-architecture.md](docs/02-architecture.md) | Two-head design, gated fusion, modality-aware aggregation |
| [docs/03-experiments.md](docs/03-experiments.md) | Results, calibration, and the bias audit |
| [docs/04-explainability-and-portal.md](docs/04-explainability-and-portal.md) | Grad-CAM, clinical attribution, role-adaptive output, the portal |
| [DEMO.md](DEMO.md) | how to verify everything works, and how to present it |
| [EVIDENCE.md](EVIDENCE.md) | **for reviewers** — which runs are authoritative, where every number lives, cohort statistics, and what has *not* been reproduced |

If you read only one thing, read **§1.6** (source confounding) and **§3**
(what the bias audit found). They are what qualify every number in this
project.

---

## Quick start

> **Cloning this repository?** The imaging data is not redistributable (NIAID
> Data Use Agreement) and the 612 MB of checkpoints is not in git. Steps 1–2
> need the data; step 3 onward regenerates every result, and the seeds are
> fixed so the numbers land exactly as documented. `scripts/verify_guarantees.py`
> and `scripts/demo_aggregation.py` run on a bare clone with no data at all.

```bash
pip install -r requirements.txt

# 1. verify and convert the archives (one part at a time, ~3 GB scratch peak)
python -m src.data.fetch_tbportals verify  --archives data/raw/tbportals/datasets-zipped/cxr
python -m src.data.fetch_tbportals process --archives data/raw/tbportals/datasets-zipped/cxr \
    --kind cxr --out data/processed/cxr --interim data/interim/unpack --parts 1-6

# 2. build the patient-level manifest
python -m src.data.manifest

# 3. run both folds of site-level cross-validation
python -m src.run_experiments --test-source montgomery --out results/fold_montgomery
python -m src.run_experiments --test-source shenzhen   --out results/fold_shenzhen

# 4. the decisive control: train and test inside one hospital
python -m src.run_experiments --within-source --test-source shenzhen \
    --epochs 25 --batch-size 24 --skip modality_aware fedavg sweep \
    --out results/within_shenzhen

# 5. audit the splits for patient and image leakage (exits 1 on any overlap)
python -m src.eval.leakage --test-source shenzhen   --out results/leakage/cross_shenzhen.json
python -m src.eval.leakage --within-source --test-source shenzhen \
    --out results/leakage/within_shenzhen.json

# 6. calibration, bias audit, attention audit and figures
python -m src.eval.report --results results/within_shenzhen --test-source shenzhen --within-source
python -m src.eval.ct_contribution --results results/gen_shenzhen --test-source shenzhen
python -m src.eval.iqa_validation --cxr-dir <dir-of-dicoms> --n 300

# 7. verify before presenting (see DEMO.md)
python scripts/verify_guarantees.py      # structural claims, must all PASS
python scripts/demo_predict.py           # 7/8 at threshold 0.50; 6/8 at the 0.039 screening point
python scripts/demo_aggregation.py       # why FedAvg fails, in isolation
python scripts/aggregation_scope.py      # and the bound on what that can affect

# 8. serve
streamlit run app/portal.py --server.address localhost
```

---

## What is actually novel here

**Modality-aware aggregation.** Plain FedAvg averages every client's copy of
every encoder, weighted by patient count. In this data Ukraine has 6,508 CXR
patients and **two** CT scans, so Ukraine's untrained CT encoder outvotes
Belarus's trained one and destroys 84 % of the learned CT signal per round
(9.000 → 1.404, exact arithmetic). Aggregating each modality only across the
clients that hold it fixes this. §2.5.

> **What this does *not* show.** The rule's effect on held-out TB AUC is inside
> run-to-run noise. Seven full runs give margins from −0.044 to +0.048 with a
> **mean of +0.0072 against a standard deviation of 0.0312** — four wins, three
> losses — while FedAvg's own seed-to-seed range on one fold is 0.110. That is
> not a disappointing result so much as a structural one: given identical
> client updates the two rules are **bit-identical** on the CXR encoder, the
> clinical encoder and every shared parameter, differing only on CT and genomic
> — and no held-out patient has either. A held-out TB prediction never reads a
> parameter the two rules treat differently. Verified by
> `scripts/aggregation_scope.py`; see §3.3, which is the section to read before
> quoting any federated number.
>
> What it *does* show is **stability**: across the four fold-B runs the
> modality-aware rule spans 0.0589 AUC against FedAvg's 0.1099, and across all
> seven configurations its standard deviation is 0.0474 against 0.0662. It does
> not predict better; it predicts more consistently, which is what a rule that
> stops one client's untrained encoder from dominating a round should do.

**The heterogeneity is real, not simulated.** CT exists only for Belarus and
Romania. Resistance prevalence runs from 0 % sensitive in Azerbaijan to 66 % in
Georgia. The missing-modality mechanism solves a problem the data has.

**A structural guarantee, not a trained one.** Two tabular modalities leak the
TB label here, because TB Portals has no negative arm. Genomics is
*M. tuberculosis* isolate sequencing, so it exists only for positives. Clinical
fields leak through their *missingness* — `education` is recorded for 100 % of
TB Portals patients and 0 % of everyone else, and the missingness pattern alone
predicted TB at AUC 1.0000. The TB head is wired so neither can reach it:
scrambling either set of features moves the TB logits by exactly 0.0, which is
a property of the wiring that training cannot erode. §2.2.

---

## Headline result

A model trained and tested **inside one collection** — Shenzhen, where every
image comes from one hospital on one scanner, so provenance carries no
information about the label — reaches:

| | |
|---|---|
| Test AUC | **0.9172 ± 0.0105** over three seeds (0.9070 – 0.9279, n = 199) |
| Operating point | **sensitivity 0.901 · specificity 0.806**, threshold chosen on validation |
| WHO triage target (≥ 90 % / ≥ 70 %) | **met** |
| Grad-CAM attention | ratio 0.656 — favours lung fields over image margins |

This is the number that answers "does it detect tuberculosis". It does.

Across *unseen* sites the same architecture reaches 0.68–0.83 AUC. The gap is
the cost of domain transfer, and it is the honest limitation of the work.

### Federated training matches centralised training

The result that matters for a method whose premise is that pooling is not
permitted. Each aggregation rule measured against its own centralised baseline
over five post-fix configurations:

| Comparison | mean | median | folds won |
|---|---:|---:|---:|
| modality-aware − centralised | −0.0056 | **+0.0088** | 3 / 5 |
| FedAvg − centralised | −0.0067 | **+0.0164** | 3 / 5 |

Both means sit within half a standard deviation of zero and both medians are
positive. **No patient-level data leaves its client**, 5.19 GB of parameters
move instead of the images, and held-out TB AUC is statistically
indistinguishable from pooling every hospital's data in one place. For the five
national TB registries in this corpus, pooling is not legally available — so
matching the pooled baseline *is* the result being sought. §3.3.

### Synchronising more often is what actually helps

At **identical compute** — 30 rounds of 1 local epoch against 15 rounds of 2,
thirty local epochs either way — only the synchronisation frequency changes:

| Fold | Rule | 15 × 2 | 30 × 1 | change |
|---|---|---:|---:|---:|
| Shenzhen | modality-aware | 0.7060 | **0.7649** | **+0.0589** |
| Shenzhen | FedAvg | 0.6831 | **0.7166** | **+0.0335** |
| Montgomery | modality-aware | 0.8166 | 0.8172 | +0.0006 |
| Montgomery | FedAvg | 0.8306 | 0.8241 | −0.0065 |

Compute is matched; **communication is not** — thirty rounds upload 10.37 GB
per rule against 5.19 GB for fifteen, because every round costs a full model
exchange. The trade is roughly +0.022 AUC for double the bandwidth, which for a
*resource-aware* claim has to be stated rather than buried.

**Mean +0.0217, three of four positive**, and the gain lands precisely where
the model was weakest — the harder fold moves by +0.034 to +0.059 while the
easier one does not move at all. Client drift is the mechanism: fold B holds
the sites with the sparse modalities, so its clients diverge furthest between
synchronisations. This is the one intervention in the project that produced a
cross-site improvement larger than its own noise floor. §3.3.

---

## What to be sceptical of

The ranking carries real signal everywhere. Two things do not transfer, and are
reported as found rather than smoothed over:

- **Probability scale does not transfer between sites.** A threshold chosen for
  90 % sensitivity on validation gives ~0 % sensitivity on an unseen site.
  §3.5 reports a rank-based alternative that does work.
- **The cross-site representation encodes which dataset a case came from**, at
  0.78–0.80 accuracy against 0.41–0.47 chance. The within-source control above
  shows this is domain shift rather than the model being a dataset detector —
  but it bounds how far the cross-site numbers can be trusted.

The converse worry — that held-out images also sit in training — was audited
rather than assumed, and it was a live risk: `tbdb` sources its TB images from
NLM, and Shenzhen and Montgomery *are* NLM collections. `src/eval/leakage.py`
checks patient id, cached file path and pixel content across every split.
**Zero duplicates at all three levels**, strongest cross-split correlation
0.886 against a 0.95 bar. §3.6b — which also records why the first version of
that audit, perceptual hashing alone, falsely flagged half the test set.

Both follow from §1.6: TB Portals has no negative arm, so positives and
negatives necessarily come from different institutions.

Two more, both stated plainly because they qualify the project's title:

- **The CT branch carries no detectable signal on this corpus.** Only 2.3 % of
  patients have a CT volume, no held-out test patient has one, and masking CT
  out changes resistance AUC by 0.000. The branch is correctly wired, gated,
  aggregated and measured — and honestly reported as contributing nothing at
  this sample size. §3.4b.
- **Federation costs the drug-resistance head about 0.13 AUC** (0.92 → 0.78),
  because resistance prevalence runs from 0 % to 66 % sensitive across
  countries. Modality-aware aggregation does not help there — it fixes modality
  skew, not label skew. §3.4. (It was 0.19 before the genomic branch was
  repaired; live strain-lineage features lifted every federated resistance run
  by 0.077–0.090 AUC, six of six.)
