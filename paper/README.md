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
| `tables/` | 17 tables as `.csv` and as pasteable Markdown |
| `figures/` | Convergence, per-source and missing-modality plots |
| `generate_tables.py` | Regenerates every table from the stored run outputs |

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
