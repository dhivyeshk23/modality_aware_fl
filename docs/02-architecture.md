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

## 2.2 Both leaks are closed structurally, not by training

Two tabular modalities leak the TB label on this corpus, for the same underlying
reason — TB Portals has no negative arm, so anything only TB Portals records is
a perfect positive marker.

* **Genomics** is *M. tuberculosis* isolate sequencing. It exists only where
  there is an isolate to sequence, i.e. only for positives.
* **Clinical** fields leak through their *missingness*, which is the subtler
  failure. `education` is recorded for 100 % of TB Portals patients and 0 %
  of everyone else. Measured before the fix: clinical features alone predicted
  TB at AUC **1.0000**, and the missingness pattern *alone* also at **1.0000**.

The fix for both is wiring rather than regularisation. `TB_MODALITIES` is
`("cxr", "ct")`, and the TB head reads a gate over those two only; clinical and
genomic reach the resistance head alone. Verified in eval mode by
`scripts/verify_guarantees.py`:

| Test | Δ TB logits |
|---|---:|
| Genomic features scrambled ×100 | **0.0** |
| **Clinical features scrambled ×100** | **0.0** |
| Genomic masked out | **0.0** |
| Genomic passed as `None` | **0.0** |
| *Sanity:* genomic → resistance head | 0.0097 ✓ |

Exactly zero, not "small". This is a property of the wiring, so training cannot
erode it.

> **Consequence, stated where it cannot be missed.** The TB screening result is
> an *imaging* result. Clinical variables that a real triage tool would use —
> age, BMI, contact history, comorbidity — contribute nothing to it here, not
> because they are uninformative about tuberculosis but because this corpus
> cannot distinguish their information from their provenance. A dataset with a
> clinically-matched negative arm would be able to use them; this one cannot.

---

## 2.2b What the genomic branch actually reads — and the bug that made it read nothing

Keeping genomics away from the TB head is only half the problem. Inside the
resistance head, most of the genomics CSV's 40 columns are the *answer* to head
B rather than evidence for it.

**Excluded as leaky (20 columns).** `drug_resistance_type` and
`type_of_resistance` are the label. `num_drug_resistant_variants` is a direct
count of it (median 0 for Sensitive against 8 for XDR). The 17 per-drug columns
(`rifampicin`, `isoniazid`, `bedaquiline`, …) name the conferring mutation
itself, e.g. `rpoB_p.Ser450Leu` — predicting rifampicin resistance from a
column that names the rifampicin resistance mutation is not prediction. All 20
are listed in `manifest.GENOMIC_LEAKY`.

**Kept (4 columns → 24 encoded features).** Strain phylogeny only:
`main_lineage`, `sub_lineage` and `spoligotype_lineage` one-hot encoded at a
minimum level count of 20, plus `num_other_variants` as a scalar. Lineage
genuinely correlates with resistance propensity — lineage 2 / Beijing, 4,945
of 9,333 isolates here, is the classic example — without encoding the outcome.

**The bug.** `run_experiments._loader` built every `TBDataset` without passing
a genomic matrix. `TBDataset` then fell back to its default,
`np.zeros((len(frame), 1))`, so the genomic encoder was fed a constant `0.0`
for every patient in every run. It trained, it contributed a gate weight, and
it carried no information whatsoever. The structural guarantee in §2.2 held —
genomics could not reach the TB head — which is exactly why nothing caught it:
every test asked whether genomics influenced the TB head too much, and none
asked whether it influenced the resistance head at all.

Found by checking the variance of the matrix actually handed to the dataset.
After the fix, the cross-site Shenzhen training matrix is `(7859, 24)` with 23
of 24 columns showing non-zero variance among sequenced patients and an overall
standard deviation of **0.5354**, against exactly **0.0** before.

The checkpoints carry the fingerprint. Loading the fold-B modality-aware model
from before and after and reading the input width of the genomic encoder's
first layer:

| | genomic encoder input width | resistance-gate weight on genomics |
|---|---:|---:|
| Before | **1** | 0.235 |
| After | **24** | 0.420 |

Gate weights averaged over 32 random inputs with CXR + clinical + genomic
present. Both numbers moved in the expected direction, and the first is
diagnostic on its own: a width of 1 is the `np.zeros((n, 1))` fallback, visible
in the saved weights of every run made before the fix.

One honest consequence: the *within-source* Shenzhen control has zero sequenced
patients, so its genomic encoding is five all-`__unknown` columns and the branch
is legitimately dead there. That is a property of the data, not of the wiring,
and it is left visible rather than papered over.

Every head B number in §3.4 was produced before this fix and is re-measured
there, with both the before and after reported.

---

## 2.3 Encoders (`src/models/encoders.py`)

All project to a shared **128-d** space.

| Modality | Encoder | Notes |
|---|---|---|
| CXR | ResNet-18, ImageNet | Stem adapted to 1 channel by **summing** RGB weights, preserving pretrained filters. Only `layer4` + projection trainable. |
| CT | 3-D CNN, 16→32→64 | **GroupNorm, not BatchNorm** — per-client batches are small, and batch statistics would otherwise vary with client size. |
| Clinical | MLP, 36 → 64 → 128 | LayerNorm, dropout 0.3 |
| Genomic | MLP, 24 → 64 → 128 | Head B only. 24 features: one-hot lineage / sub-lineage / spoligotype plus `num_other_variants`. Per-drug resistance columns are excluded as leaky — see §2.2b. |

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

---

## 2.9 Design decision: why the federated loop is hand-rolled rather than Flower

Stated as a research decision, because it is one, and because "they did not use
a framework" is a fair thing for a reviewer to ask about.

### The decision

The federated loop is a custom sequential simulation in `src/train.py` and
`src/fl/aggregation.py` — 713 lines in total — rather than an implementation
against Flower (`flwr`), which was the plan of record on day 1. `flwr==1.46.0`
is installed in this environment and was listed as a dependency for most of the
build without ever being imported. It has been removed from
`requirements.txt`; listing a framework that is not used misrepresents the
architecture.

### Reason 1 — none of what a framework provides is exercised here

Flower's value is the orchestration layer: gRPC transport between processes and
machines, client sampling, straggler and failure handling, asynchronous rounds,
and deployment. This study simulates 10 clients **sequentially in one process on
one 6 GB GPU**, reusing a single model instance and swapping weights per client
(`run_federated` calls `make_model()` twice for the whole run, not once per
client). Every one of those features would sit idle. Flower's simulation engine
additionally requires Ray, which would be constrained to a single concurrent
actor to fit in 6 GB — rebuilding the sequential loop with a distributed
scheduler layered over it.

### Reason 2 — Flower's parameter transport erases the information the method depends on

This is the substantive reason rather than a convenience one.

The contribution of this work is *which clients are allowed to vote on which
parameters*. `modality_aware_average` decides that by reading parameter
**names**: `parameter_group("encoders.ct.conv1.weight")` returns `"ct"`, and a
client without CT then gets weight 0 on that tensor. The mapping from parameter
to modality is carried by the `state_dict` keys themselves.

Flower transports model weights as `Parameters` — an ordered
`List[np.ndarray]` with the names stripped. A faithful port has to re-attach
them server-side by zipping the received list against
`model.state_dict().keys()`. That turns a property the code can check directly
into a positional invariant that holds only as long as every client builds the
module in the same order, and fails silently when it does not. For a method
whose entire mechanism is name-based routing, building on a transport that
discards names is the wrong foundation.

The same problem appears on the metadata path. Each client must tell the server
which modalities it holds; `FitRes.metrics` accepts only scalars
(`bool | bytes | float | int | str`), so a `frozenset[str]` has to be flattened
into a delimited string and re-parsed. The rule's key input becomes
stringly-typed.

### Reason 3 — the claims this project makes are claims about the aggregation rule

The results rest on two exact, non-statistical statements, both of which are
easier to make and to check against a plain function than through a
serialisation path:

* `scripts/demo_aggregation.py` — plain FedAvg returns **1.404** where
  modality-aware averaging returns **9.000**, destroying 84 % of a learned CT
  encoder in one round. Reproducible to the digit.
* `scripts/aggregation_scope.py` — given identical client updates, the two
  rules are **bit-identical** on the CXR encoder, the clinical encoder and every
  shared parameter, and differ only on CT and genomic. This is what bounds the
  rule's reachable effect on any held-out score (§3.3), and it is checked by
  comparing tensors from the two functions directly.

### What is given up, and the honest cost

* No real distributed deployment, and no claim to one.
* No access to Flower's differential-privacy or secure-aggregation mods. Neither
  is implemented here and neither is claimed (see DEMO.md, Part 3).
* Less directly comparable to published FL work at the plumbing level, though
  the aggregation rule itself is stated precisely enough to reimplement.
* A reviewer has to trust 713 lines of our code instead of a maintained library.
  Mitigated by the two verification scripts above and by `verify_guarantees.py`.

### When Flower would be the right choice

If the clients were genuinely separate processes or machines; if the research
question were about systems behaviour — stragglers, client sampling at scale,
asynchronous rounds; if differential privacy or secure aggregation were in
scope; or if the goal were a deployable service rather than a controlled
comparison of two aggregation rules. None of those describe this study.

A port is not difficult — a `Strategy` subclass overriding `aggregate_fit` plus
a `NumPyClient` wrapper, on the order of 200 lines — but it would change what
the code makes easy to verify without changing a single reported number.
