# 2 · Model Architecture and Federated Design

**Covers:** the two-head design, encoders, gated fusion, modality-aware aggregation.
**Status:** implemented and unit-tested as of 2026-12-20.

---

## 2.1 Why two heads

Every TB Portals patient is TB-positive, and the genomic data is *M. tuberculosis*
isolate sequencing — which by definition only exists for a patient who has TB. A
single TB-vs-not head fed genomics would score perfectly for the wrong reason.

| Head | Task | Labels from | Modalities |
|---|---|---|---|
| **A** | TB vs non-TB | public datasets + TB Portals | CXR, CT, clinical |
| **B** | Drug-sensitive vs MDR/XDR | TB Portals only | CXR, CT, clinical, **genomic** |

```
L = L_tb  +  λ · L_resistance      (λ = 0.3, resistance term masked per sample)
```

Head B is where genomics legitimately belongs, is clinically the more actionable
output, and — running on TB Portals alone — has no cross-source confound, so it
doubles as an internal-validity control.

**Head B label mapping.** `Sensitive → 0`; `MDR non XDR`, `Pre-XDR`, `XDR → 1`;
`Mono DR` and `Poly DR → NaN` (excluded). They are neither cleanly sensitive nor
multi-drug resistant, and forcing them either way blurs the boundary. Counts:
1,377 sensitive, 2,766 resistant, 450 excluded.

---

## 2.2 The genomic leak is structural, not learned

The TB head is wired to a gate over CXR/CT/clinical only. Genomics *cannot* reach
it. Verified in eval mode:

| Test | Δ TB logits |
|---|---:|
| Genomic features scrambled ×100 | **0.0** |
| Genomic masked out | **0.0** |
| Genomic passed as `None` | **0.0** |
| *Sanity:* genomic → resistance head | 0.045 ✓ |
| *Sanity:* clinical → TB head | 0.032 ✓ |

Exactly zero, not "small". This is a property of the wiring, so training cannot
erode it.

---

## 2.3 Encoders (`src/models/encoders.py`)

All project to a shared **128-d** space.

| Modality | Encoder | Notes |
|---|---|---|
| CXR | ResNet-18, ImageNet | Stem adapted to 1 channel by **summing** RGB weights, preserving pretrained filters. Only `layer4` + projection trainable. |
| CT | 3-D CNN, 16→32→64 | **GroupNorm, not BatchNorm** — per-client batches are small, and batch statistics would otherwise vary with client size. |
| Clinical | MLP, 36 → 64 → 128 | LayerNorm, dropout 0.3 |
| Genomic | MLP → 128 | Head B only |

**Learned missing tokens.** Each encoder holds a trainable embedding emitted when
its modality is absent. Zero-filling instead would place every missing case at one
fixed point in embedding space, letting the classifier treat "absent" as a value.

**Freezing the ResNet stem** cuts federated round traffic from ~44 MB to **33 MB
per client per round** — a measurable efficiency result, not an assertion.

---

## 2.4 Gated fusion (`src/models/fusion.py`)

The gate sees both the embeddings *and* the presence flags, so it can learn "when
CT is absent, lean harder on CXR" rather than applying one fixed weighting.

Absent modalities are masked to a finite `-1e4` before the softmax (not `-inf`,
which produces NaN under float16 for an all-absent row), so they receive **exactly
zero** weight.

Verified:

```
mask=[1 1 1 1]  gate=[0.286 0.271 0.243 0.201]   absent weight = 0.0
mask=[1 0 1 1]  gate=[0.399 0.000 0.340 0.262]   absent weight = 0.0
mask=[1 0 1 0]  gate=[0.560 0.000 0.440 0.000]   absent weight = 0.0
mask=[0 0 1 0]  gate=[0.000 0.000 1.000 0.000]   absent weight = 0.0
```

A row with nothing present returns zeros rather than NaN — which will happen in a
real batch.

The gate weights are also a **first-class explanation**: per patient, how much each
modality contributed, at no extra cost.

**MC-Dropout** is kept active at inference (20 passes) for the uncertainty score.

---

## 2.5 Modality-aware aggregation — the core contribution

Plain FedAvg averages every parameter across every client, weighted by sample
count. That is wrong here. Ukraine has **no CT scans**, so its CT encoder never
receives a gradient and stays at initialisation — yet FedAvg averages those
untouched weights in, weighted by Ukraine's 6,508 patients.

**Demonstrated numerically.** Belarus trains the CT encoder to 9.0; Ukraine's sits
at its initial 0.0:

| Aggregation | Resulting CT encoder |
|---|---:|
| Plain FedAvg | **1.404** |
| Modality-aware | **9.000** |

FedAvg destroys **84 % of the learned CT signal in one round**. Over 15–30 rounds
the CT encoder never escapes initialisation, and you would wrongly conclude CT adds
nothing.

Both methods agree exactly on CXR (2.3120) and the shared head (1.3120), so the
difference is isolated to the unevenly-distributed modality — a clean ablation.

### Two subtleties handled

* **No client holds a modality this round** → the encoder is carried forward from
  the global model, not replaced by an arbitrary client's stale copy (5.0 → 5.0,
  versus 0.0 without the fallback).
* **Integer buffers** (`num_batches_tracked`) take the highest-weighted client's
  value; a fractional mean would truncate toward zero and corrupt normalisation.

`contribution_report()` prints who trains what — for your data, CT is
`{ukraine: 0.0, belarus: 1.0}`.

---

## 2.6 Federated clients

Clients are **real countries**, not an artificial partition. The heterogeneity is
genuine and severe:

| Client | n | TB | non-TB | Modalities |
|---|---:|---:|---:|---|
| Ukraine | 2,520 | 1,772 | 748 | CXR, clinical, genomic |
| tbdb | 1,912 | 623 | 1,289 | CXR |
| Georgia | 1,568 | 1,068 | 500 | CXR, clinical, genomic |
| Kazakhstan | 728 | 494 | 234 | CXR, clinical, genomic |
| **Belarus** | 407 | 276 | 131 | CXR, **CT**, clinical, genomic |
| Kyrgyzstan | 244 | 165 | 79 | CXR, clinical, genomic |
| **Romania** | 161 | 124 | 37 | CXR, **CT**, clinical, genomic |
| other | 132 | 88 | 44 | CXR, **CT**, clinical, genomic |
| Moldova | 65 | 47 | 18 | CXR, clinical, genomic |

Label skew is real: Georgia is 66 % drug-sensitive, Ukraine 14 %, Azerbaijan 0 %.
Quality skew too: Belarus 5.5 % outlier images, Azerbaijan 61 %.

**Only 3 of 9 clients have CT at all.** That is exactly the problem the
modality-aware aggregator exists to solve, and it occurs naturally.

---

## 2.7 ⚠ Simulation assumption: redistributed negatives

TB Portals publishes **only** confirmed TB cases, so each country client initially
held positives alone. A single-class client trains the model to answer "TB"
unconditionally — measured, federated performance collapsed to `sens=1.000,
spec=0.000`, chance-level AUC.

A real TB clinic of course also sees patients who turn out not to have TB; those
cases simply were not published. `distribute_negatives()` reassigns a proportional
share of the public negatives to each client, keeping a third with the original
source so it remains a real client.

**This must be stated as a simulation assumption in the report.** It models the
*label distribution* a participating hospital would hold, not its imaging
characteristics. The held-out test site is untouched by it, which is why that
remains the headline metric.

Alternative run available: `--positive-only-clients` keeps the extreme label skew
as an ablation.

---

## 2.8 Two gates, not one

`ModalityGate` is instantiated twice, and the distinction matters for
explanation rather than for accuracy:

| Gate | Over | Feeds |
|---|---|---|
| `tb_gate` | `tb_modalities` — CXR, CT | the TB head |
| `all_gate` | all four modalities | the resistance head |

The forward pass returns both, as `tb_gate_weights` and `gate_weights`. Until
this was split, the explanation layer quoted the all-modality gate as the
reason for a TB prediction, reporting clinical contributions of 30–40 % for a
head that provably cannot see clinical features. See §4.1.
