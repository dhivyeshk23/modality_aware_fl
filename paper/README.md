# Paper source material

Everything needed to write the paper, in one place. Read this first; it says
what each file is for and, equally important, which claims the evidence will
not support.

## What is here

| Path | What it is |
|---|---|
| `METHODS.md` | Methods section source — architecture, data, training, aggregation equations |
| `RESULTS.md` | Results section source — every finding with its table reference |
| `CLAIMS.md` | **Read before writing.** Each claim, its evidence, and the claims to avoid |
| `PRESENTATION.md` | Slide-ready Results / Discussion / Conclusion / Future Work, plus Q&A prep |
| `tables/` | 17 tables as `.csv` and as pasteable Markdown |
| `figures/architecture.*` | **System architecture diagram** — landscape, PNG / SVG / PDF |
| `figures/roc_within_source.*` | **Headline ROC curve** — plain, for the slide and the paper |
| `figures/roc_within_source_detailed.*` | Same data, annotated: seed curves, ± 1 SD band, WHO target region |
| `figures/roc_within_source.json` | The per-patient scores both curves are drawn from |
| `figures/` | Convergence, per-source and missing-modality plots |
| `generate_tables.py` | Regenerates every table from the stored run outputs |
| `make_architecture.py` | Regenerates the architecture diagram |
| `make_roc.py` | Re-scores the checkpoints and redraws the ROC curve |

See also [`../EVIDENCE.md`](../EVIDENCE.md), which records which runs are
authoritative and what has not been independently reproduced.

## No number here was typed by hand

Every figure in `tables/` is read from a `report.json` or `summary.json` under
`results/`, or from the patient manifest. To regenerate after any new run:

```bash
python paper/generate_tables.py
```

It needs only `pandas`. Tables 13–16 need the patient manifest, which is not
redistributable; their CSVs are committed, so the numbers remain available
without the data. The other thirteen regenerate from the committed JSON on a
bare clone.

If a number in the draft disagrees with `tables/`, the table is right.

## The three things most likely to go wrong

**1. Citing a superseded run.** `aug2_*` and `fold_*` were trained before a bug
in the genomic branch was fixed — the encoder was being fed a zero-filled
matrix. Any **genomic or resistance** figure from those directories describes a
model that received no genomic information.

Their **TB AUC is still valid**, because the TB head is structurally blocked
from genomic features and so could not have been affected. This is why the
seven-run margin in `RESULTS.md` R4 may include them while `T17` warns against
citing them. The distinction is which head you are quoting.

**2. Reporting the resistance head as a test result.** Those are *validation*
AUCs (`T8`). The cross-site test collections contain no genomic patients, so
that head cannot be scored held-out. Saying "test AUC 0.92" for resistance
would be wrong.

**3. Quoting a sensitivity without its threshold.** The runs do not share an
operating point: 0.039 for the within-source model, 0.941 for a cross-site one
(`T6`). A sensitivity figure means nothing detached from the threshold that
produced it.

## Suggested table order for the paper

Methods: T13, T14, T15, T16 (cohort and partition) → T9 (cost).
Results: T2 (headline) → T1 (cross-site) → T3 (margins) → T4 (stability) →
T5 (frequency) → T6 (calibration) → T7 (missing modality) → T8 (resistance).
Validity: T10 (attention and source probe) → T11 (leakage) → T12 (quality gate).

## The architecture diagram

`figures/architecture.png` is a landscape figure covering the whole system in
five stages: data sources, preprocessing and the quality gate, the federated
layer, the model, and explanation and output. Use the **PDF or SVG** in the
paper so it stays sharp at any column width; the PNG (6600 × 3720 at 300 dpi)
is there for slides.

Every number on it is measured — parameter counts from the model, cohort
counts from the manifest, the schedule and the outcomes from `results/`. To
redraw it after a change:

```bash
python paper/make_architecture.py
```

It needs only `matplotlib`. The caption it is drawn to support:

> Figure 1. System architecture. Four modality encoders project into a shared
> 128-dimensional space in which an absent modality is replaced by a learned
> missing token. Two separate gates then pool those embeddings: the TB gate
> reads the imaging modalities only, while the all-modality gate reads all
> four and is conditioned on the presence mask as well as the embeddings.
> Clinical and genomic features are structurally excluded from the TB head,
> because genomics is recorded only for TB-positive patients and the clinical
> fields leak through their own missingness.

## The ROC curve

`figures/roc_within_source.png` is the headline figure: the within-source
held-out test ROC, mean of three seeds, with the chance diagonal, the AUC in
the legend and the operating point marked. `roc_within_source_detailed.png` is
the same data with the individual seed curves, a ± 1 SD band and the WHO
triage-test target region drawn in — more than a results slide needs, but
useful if a reviewer asks about seed spread.

No per-patient score was stored with the runs, so the curve cannot be drawn
from `results/` alone. `make_roc.py` reloads each checkpoint, rebuilds that
run's split from its recorded seed, and re-scores the held-out patients. **Each
recomputed AUC is checked against the `test.tb_auc` already in that run's
`summary.json`, and a mismatch beyond 1e-6 aborts instead of plotting** — the
figure cannot silently disagree with the tables.

```bash
python paper/make_roc.py            # re-score from the checkpoints (needs the data)
python paper/make_roc.py --replot   # redraw from the cached scores
```

The scores themselves are cached in `figures/roc_within_source.json`, so the
curve can be redrawn, or a different one plotted, without the dataset. Draft
caption:

> Figure 2. Receiver operating characteristic for tuberculosis detection on the
> within-source held-out test set (n = 199), across three independent seeds.
> The bold curve is the mean and the shaded band ± 1 SD. Mean AUC 0.9172 ±
> 0.0105. Circles mark each seed's operating point at a threshold chosen on its
> own validation split for 90 % sensitivity and applied unchanged to test; the
> star marks their mean, at 0.917 sensitivity and 0.721 specificity.
