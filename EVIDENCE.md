# Evidence Sheet

**Purpose.** This answers six verification questions put by an external
reviewer working from the distributed ZIP. It is a record of what is measured,
where each number lives on disk, and — equally — what has *not* been
independently reproduced.

**Status of every number below: recorded, not independently reproduced.**
See §7, which states that limitation precisely and is the section to read
before citing anything here.

Generated against commit `eabfd7c` and the run directories as they stand in
`results/`.

---

## 1 · Which runs are authoritative

Thirteen run directories exist. They are not equivalent, and only the first
group should be cited.

### Authoritative — cite these

| Directory | Fold | Config | Role |
|---|---|---|---|
| `within_shenzhen` | Shenzhen, within-source | 25 epochs centralised | **Headline TB result** |
| `seed42_shenzhen`, `seed7_shenzhen`, `seed1337_shenzhen` | as above | 25 epochs, seeds 42/7/1337 | The ±sd on the headline |
| `gen_shenzhen`, `gen_montgomery` | cross-site | 15 rounds × 2 local epochs, seed 42 | **Primary cross-site result** |
| `genseed1337_shenzhen` | cross-site | 15 × 2, seed 1337 | Seed replicate |
| `le1_shenzhen`, `le1_montgomery` | cross-site | 30 rounds × 1 local epoch | **Aggregation-frequency experiment** |

### Historical — superseded, do not cite as current

| Directory | Why it is superseded |
|---|---|
| `fold_shenzhen`, `fold_montgomery` | First cross-site pass, before the augmentation revision |
| `aug2_shenzhen`, `aug2_montgomery` | Trained while the **genomic branch was dead** (a bug fed the encoder a zero-filled matrix). Retained only to document the before/after of that fix in docs/03 §3.3 |
| `within_montgomery` | Within-source control on 138 patients; too small to carry a claim, reported for completeness |

The `aug2_*` distinction matters: any genomic or resistance number taken from
those directories describes a model whose genomic encoder received no
information.

### How the configuration was recovered

The runners do not serialise their CLI flags. Configuration was recovered from
the training histories, which is direct evidence rather than recollection:
`len(summary["<variant>"]["history"])` gives the round or epoch count, and
`total_upload_bytes` distinguishes the frequency arms (5.19 GB for 15 rounds,
10.37 GB for 30). Verify with:

```bash
python - <<'PY'
import json; from pathlib import Path
for sp in sorted(Path('results').glob('*/summary.json')):
    d = json.loads(sp.read_text())
    for k, v in d.items():
        if isinstance(v, dict) and 'history' in v:
            print(sp.parent.name, k, len(v['history']), v.get('total_upload_bytes'))
PY
```

**Gap to note.** Seed replication is uneven: the within-source headline has
three seeds, the cross-site folds have one seed each except Shenzhen at 15 × 2,
which has two. The frequency experiment has **no seed replicate at all**. §3.3
of docs/03 treats its margin accordingly.

---

## 2 · Metric reconciliation

Every AUC quoted in the documentation resolves to
`results/<run>/report.json → runs.<variant>.test_auc`. The full table, read
straight from those files:

| Run | centralised | modality-aware | FedAvg |
|---|---:|---:|---:|
| `gen_shenzhen` | 0.7700 | 0.7060 | 0.6831 |
| `genseed1337_shenzhen` | 0.7256 | 0.7487 | 0.7930 |
| `le1_shenzhen` | 0.7700 | 0.7649 | 0.7166 |
| `gen_montgomery` | 0.8078 | 0.8166 | 0.8306 |
| `le1_montgomery` | 0.8078 | 0.8172 | 0.8241 |
| `aug2_shenzhen` *(historical)* | 0.6960 | 0.7248 | 0.6944 |
| `aug2_montgomery` *(historical)* | 0.8078 | 0.8162 | 0.8019 |

Regenerate and diff against the prose with:

```bash
python scripts/compare_runs.py          # reads every summary.json into one table
```

### Points a reviewer should check carefully

**`le1_*` and `gen_*` share a centralised baseline.** Both report 0.7700 and
0.8078 because aggregation frequency does not affect centralised training; the
same centralised run is referenced by both. They are **not** independent
baselines, and treating the five configurations as five independent folds would
overstate the evidence. Pairwise comparisons in docs/03 are made within a fold.

**The headline AUC and the operating-point AUC differ in origin.** The 0.9172
± 0.0105 headline is the mean of three seeds' `test_auc`. The sensitivity
0.901 / specificity 0.806 figures come from `runs.centralised.calibrated` in
`within_shenzhen/report.json`, at threshold 0.0393 — a threshold chosen on
validation, not on test.

**Thresholds are per-run and far from 0.5.** `within_shenzhen` triages at
0.039; `gen_montgomery/federated_fedavg` at 0.941. Any sensitivity or
specificity quoted without its threshold is unanchored. Both are in
`report.json` under `threshold` and `calibrated`.

**Resistance-head figures are validation AUC, not test AUC.** The cross-site
test collections contain no genomic patients at all, so the resistance head
cannot be scored on them. Those numbers come from `summary.json →
<variant>.best_val_auc`. They are **not** held-out results in the sense the TB
numbers are.

---

## 3 · Dataset statistics

From `data/processed/manifest_all.csv`, **9,593 patients**, one row each.

### Source distribution

| Source | Patients | TB-negative | TB-positive |
|---|---:|---:|---:|
| tbportals | 4,593 | 0 | 4,593 |
| tbdb | 4,200 | 3,500 | 700 |
| shenzhen | 662 | 326 | 336 |
| montgomery | 138 | 80 | 58 |
| **Total** | **9,593** | **3,906** | **5,687** |

### Modality availability

| Modality | Patients | Share | Encoded width |
|---|---:|---:|---:|
| CXR | 9,593 | 100 % | — (224 × 224 image) |
| CT | 221 | 2.3 % | — (64³ volume) |
| Clinical | 5,393 | 56.2 % | 36 features |
| Genomic | 2,102 | 21.9 % | 24 features |

**All 221 CT patients and all 2,102 genomic patients are from tbportals, and
all are TB-positive.** This is the single most consequential fact about the
cohort and it constrains what can be claimed:

- No TB-negative patient anywhere in the data has a CT or a sequencing result.
- The cross-site test collections (Shenzhen, Montgomery) contain **zero** CT and
  **zero** genomic patients, so neither modality can affect a held-out TB AUC.
- Only **137** patients hold all four modalities; 130 of those carry a
  resistance label.

### Resistance labels

`label_resistance` is derived from `type_of_resistance`, verified by
cross-tabulation:

| `type_of_resistance` | n | `label_resistance` |
|---|---:|---|
| Sensitive | 1,377 | 0 |
| MDR non XDR | 2,006 | 1 |
| Pre-XDR | 438 | 1 |
| XDR | 322 | 1 |
| Mono DR | 336 | **NaN — excluded** |
| Poly DR | 114 | **NaN — excluded** |
| *(absent)* | 5,000 | NaN |

**2,766 resistant / 1,377 sensitive / 5,450 unlabelled.** Mono-DR and Poly-DR
are deliberately excluded rather than folded into either class, so the head is
a binary MDR-or-worse against fully-sensitive discriminator, not a
general-resistance one.

Reproduce every figure in this section with:

```bash
python -c "import pandas as pd; m=pd.read_csv('data/processed/manifest_all.csv'); \
print(len(m)); print(m.source.value_counts()); print(pd.crosstab(m.source,m.label_tb))"
```

---

## 4 · Methodology

Read from `src/models/`, not from prose. **11,418,970 trainable parameters.**

### Encoders

| Encoder | Parameters | Architecture | Input |
|---|---:|---|---|
| CXR | 11,236,032 | ResNet-18, ImageNet-pretrained, adapted to 1 channel | 1 × 224 × 224 |
| CT | 78,224 | 3-D convolutional | 1 × 64 × 64 × 64 |
| Clinical | 10,944 | MLP | 36 |
| Genomic | 10,176 | MLP | 24 |

All four project to a shared **128-dimensional** embedding. The CXR encoder
holds 98 % of the parameters, which is worth stating plainly: this is an
X-ray model with three small auxiliary branches, not four comparable ones.

### Fusion and heads

| Component | Parameters | Reads |
|---|---:|---|
| `tb_gate` | 16,706 | `('cxr', 'ct')` only |
| `all_gate` | 33,348 | all four modalities |
| `tb_head` | 16,770 | TB-gated embedding → **(n, 2)** logits |
| `resistance_head` | 16,770 | all-gated embedding → **(n, 2)** logits |

**Both heads emit 2-class logits.** A probability requires
`softmax(logits, dim=1)[:, 1]`. Applying `sigmoid` to these yields a number
that is not a probability and, read at index 0, inverts the class.

**Two separate gates is the structural guarantee.** `TB_MODALITIES =
('cxr','ct')`, so clinical and genomic features are wired out of the TB head
rather than merely discouraged from it. Verified in
`scripts/verify_guarantees.py`: scrambling either feature set 100 times moves
the TB logits by **exactly 0.0**, while genomic scrambling moves the resistance
logits by 0.0097. Absent modalities receive exactly 0.0 gate weight under every
mask tested.

### Training schedule

| Regime | Schedule | Clients | Upload |
|---|---|---:|---:|
| Centralised | 12 epochs | — | — |
| Federated (primary) | 15 rounds × 2 local epochs | 10 | 5.19 GB |
| Federated (frequency arm) | 30 rounds × 1 local epoch | 10 | 10.37 GB |
| Within-source control | 25 epochs | — | — |

Batch size 24, `min_client` 60, seed 42 unless stated.

**Clients are the `client` column of the manifest** — country of origin for TB
Portals, and the collection name for the public sets. Sites below the threshold
are pooled into a single `other` client (`make_clients` in
`src/data/dataset.py`). Full population, before pooling:

| Client | Patients | | Client | Patients |
|---|---:|---|---|---:|
| tbdb | 4,200 | | Romania | 141 |
| Ukraine | 2,033 | | montgomery | 138 |
| Georgia | 1,181 | | Moldova | 51 |
| shenzhen | 662 | | Azerbaijan | 39 |
| Kazakhstan | 569 | | Nigeria | 27 |
| Belarus | 322 | | South Africa | 24 |
| Kyrgyzstan | 198 | | Senegal, India | 4 each |

This is a **natural, strongly non-IID partition**, not a synthetic split: the
largest client holds 4,200 patients and the smallest four. CT exists only for
Belarus and Romania. Whichever collection is held out as the test site is
absent from the client set for that fold, which is why fold membership differs
between `gen_shenzhen` and `gen_montgomery`.

### Aggregation

Both rules are a weighted mean over client states; they differ only in the
weight. For parameter *k* belonging to modality group *g*:

**FedAvg** weights every parameter by client sample count *n<sub>i</sub>*:

```
θ_k = Σ_i n_i · θ_k^(i) / Σ_i n_i
```

**Modality-aware** weights by the client's count *for that modality*, which is
zero when the client holds none of it:

```
w_i(g) = n_i                     if g is None        (shared parameters)
         0                       if g ∉ modalities_i
         n_i_by_modality[g]      otherwise

θ_k = Σ_i w_i(g) · θ_k^(i) / Σ_i w_i(g)
```

When no client in a round holds modality *g*, that encoder is **carried forward
unchanged** from the global state rather than replaced by an average of stale
copies (`global_state` fallback in `modality_aware_average`). Integer buffers
such as `num_batches_tracked` are not averaged; the highest-weighted
contributor's value is kept (`_weighted_mean`).

Group membership is decided by `parameter_group(name)` in
`src/fl/aggregation.py`. Shared parameters — both gates, both heads, the
missing-modality tokens — map to `None` and are averaged across every client
under both rules.

**The consequence, and it bounds the entire contribution.** Given identical
client updates the two rules are bit-identical on every parameter except the CT
and genomic encoders, because every client holds CXR and clinical data.
`scripts/aggregation_scope.py` measures this: CXR (123 tensors), clinical (7)
and shared (16) all differ by **0.000**; CT (12) and genomic (7) differ. Since
no held-out test patient has CT or genomics, **a held-out TB prediction never
reads a parameter the two rules treat differently.** This is why the measured
margin is indistinguishable from zero, and it is an argument from the code
rather than from the statistics.

---

## 5 · Explainability: measured versus demonstrated

This distinction is not currently drawn sharply enough in the main
documentation, and the reviewer is right to ask.

### Quantitatively evaluated

| Claim | Metric | Where |
|---|---|---|
| Grad-CAM attends to lungs, not borders | border-mass ratio, fraction border-favouring, n = 120 | `report.json → attention_audit` |
| Representations encode site | linear probe accuracy vs chance, n = 1,500 | `report.json → runs.*.source_probe` |
| Quality gate detects defects | flag/reject rate per degradation × severity, 21 rows | `results/iqa_validation.csv` |
| No split leakage | patient / file / pixel overlap, all four splits | `results/leakage/*.json` |
| CT contributes nothing measurable | ΔAUC under CT masking | `src/eval/ct_contribution.py` |
| Missing modalities degrade gracefully | AUC vs drop rate | `figures/fig_missing_modality.png` |

The Grad-CAM audit is **not uniformly favourable** and should not be quoted
selectively. `within_shenzhen` gives ratio 0.656 with 24.2 % border-favouring —
good. `gen_shenzhen/centralised` gives **ratio 1.287 with 71.7 %
border-favouring**, i.e. the cross-site model attends to image margins more
than to lung fields. Both are in the respective `report.json` files.

### Demonstrated only, not quantified

These are **not** evaluated and no number supports them:

- **Role-adaptive explanation.** The doctor/patient split is a presentation
  layer. There is no user study, no clinician rating, no readability metric.
- **Clinical feature attribution.** Gradient × (input − baseline), shown in the
  portal as `resistance_drivers`. Not validated against any ground truth of
  feature importance, and **not SHAP** despite early drafts saying so.
- **CT salient-slice selection.** Slice indices are displayed; no radiologist
  has confirmed they correspond to pathology.
- **The screening report's clinical wording.** Reviewed by nobody clinically
  qualified.

### A measured negative worth stating

The TB gate is **degenerate when both imaging modalities are present**:
weights sit at 0.4998 / 0.5002 and barely vary across inputs, because only
2.3 % of training patients had a CT and the gate rarely saw a both-present
case. Masking remains exact — CT absent yields `[1.0, 0.0]`. The portal prints
a caption saying so. Do not present the TB gate as evidence of learned
modality weighting.

---

## 6 · Reproducibility

### What is required, and its size

| Artefact | Size | In the ZIP? |
|---|---:|---|
| `data/raw` (source archives) | 63.22 GB | **No** — NIAID Data Use Agreement |
| `data/processed/cxr` | 1.08 GB | **No** |
| `data/processed/ct` | 304 MB | **No** |
| `data/processed/manifest_all.csv` | 2 MB | **No** |
| Checkpoints (32 × ~46 MB) | 1.46 GB | **No** — `.gitignore` excludes `*.pt` |
| `results/**/*.json`, `figures/*.png` | — | **Yes** |
| Source, docs, `demo_images/` | — | **Yes** |
| `demo_cases/` | 18 MB | **No** — contains real TB Portals imaging |

### What runs with no data at all

```bash
python scripts/verify_guarantees.py     # structural guarantees — all PASS
python scripts/demo_aggregation.py      # the aggregation mechanism in isolation
python scripts/aggregation_scope.py     # which parameter groups the rules can affect
```

These three are the reviewer's best lever: they are the project's structural
claims, they need neither data nor checkpoints, and they either pass or fail
deterministically.

### What needs the data

Everything else. `src/run_experiments.py` rebuilds a fold from the manifest and
the processed image cache; `src/eval/report.py` needs the checkpoints.
Reproducing the full result set is roughly 10 GPU-hours on the 6 GB RTX 3050
this was developed on, summing `seconds` across `summary.json`.

### Determinism

Splits and torch are seeded (`--seed`, default 42). One caveat found during
development: the genomic fix changed the encoder's input width from 1 to 24,
which shifted the RNG stream, so `within_shenzhen` seed 42 reports 0.9279
post-fix against 0.9176 pre-fix on an otherwise identical configuration. Seeded
does not mean comparable across architecture changes.

MC-Dropout figures in the portal and demo cases are **not** seeded: the
reported probability is a mean over 20 stochastic passes and moves by roughly
±0.03 between runs.

---

## 7 · Limitation of this review

Stated at the reviewer's request, and it should be carried into any write-up.

**The ZIP contains documentation, code, saved results and demonstration images.
It does not contain the training datasets or the trained checkpoints.**

Accordingly:

- Every number in this sheet and in the documentation is **recorded**, read
  back from JSON files produced by earlier runs on the author's machine.
- **None has been independently reproduced** from raw data by a second party.
- The implementation and the saved outputs have been inspected; the models have
  **not** been retrained and the numerical results have **not** been
  regenerated.
- The three structural scripts in §6 are the exception: they execute on a bare
  clone and verify claims about the code's behaviour directly, independently of
  any recorded number.

A paper drawing on this material should say that results were obtained from a
single set of training runs and verified by inspection of the recorded outputs,
and should not describe them as independently replicated.

### Known gaps, listed so they are not discovered later

1. The frequency experiment has one seed per configuration.
2. `le1_*` and `gen_*` share centralised baselines; the five configurations are
   not five independent folds.
3. Resistance-head numbers are validation AUC, as no cross-site test patient
   has genomics.
4. The cross-site Grad-CAM audit is unfavourable (ratio 1.287).
5. Cross-site models fail the WHO triage target; `gen_montgomery/federated_fedavg`
   reaches 1.7 % sensitivity at its calibrated threshold.
6. Role-adaptive explanation and clinical attribution are unvalidated.
7. The 30 × 1 arm doubles communication (10.37 GB against 5.19 GB), so its
   ~+0.022 AUC is not free under a resource-aware framing.
