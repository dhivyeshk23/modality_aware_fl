# Testing and Demonstrating This Project

Two things live here: how to **verify** the project works (for you, before you
present), and how to **demonstrate** it (for an audience).

---

## Part 1 · Verify it works

Run these in order. Each prints a result you can check against the expected
value, so a broken install shows up immediately rather than during the demo.

### 1.1 Environment

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Expect `2.14.1+cu130 True NVIDIA GeForce RTX 3050 ...`. If `False`, the CUDA
build was replaced — reinstall from `requirements.txt`.

### 1.2 The two structural guarantees

```bash
python scripts/verify_guarantees.py
```

Expect **exactly 0.0** for both the genomic and clinical scramble tests, and a
non-zero number for genomics reaching the resistance head. These are the
claims that cannot be allowed to drift, so this is the test to run after any
change to `src/models/fusion.py`.

### 1.2b No patient or image crosses the split boundary

```bash
python -m src.eval.leakage --test-source shenzhen
python -m src.eval.leakage --within-source --test-source shenzhen
```

Needs the processed cache. Expect `PASSED: True` and **0 confirmed
duplicates**; the exit status is 1 on any overlap, so it can gate a run.

Note what the output deliberately separates. It reports tens of thousands of
*hash candidates* and zero *confirmed duplicates* — chest films are so
self-similar that a 64-bit perceptual hash matches unrelated patients by
chance, and only the pixel-level correlation settles it. If anyone asks why
the candidate count is huge, that is the answer, and §3.6b has the measurement
behind it.

### 1.3 The quality gate

```bash
python -m src.eval.iqa_validation --cxr-dir demo_images --n 8
```

Expect 0 % on the clean control and 100 % detection at strong severity on every
axis. Pass a directory of DICOMs or PNGs — **not** `data/processed/cxr`, which
holds post-CLAHE 224 × 224 arrays the thresholds were not calibrated for.

### 1.4 The model, on cases it has never seen

> **From a fresh clone this needs a trained model first.** Checkpoints are 612 MB
> in total and are not in the repository; run §1.5 once to produce
> `results/within_shenzhen/centralised.pt`, which takes about 7 minutes. The
> eight demo images *are* in the repository, so nothing else is needed.

```bash
python scripts/demo_predict.py
```

Scores the eight held-out images in `demo_images/` and prints each one against
its true label. Expect **7 of 8** correct at the 0.50 threshold.

The probabilities move slightly between runs — 0.551 one time, 0.564 the next.
That is MC-Dropout doing its job: twenty forward passes with dropout left on,
so the estimate is stochastic by design. Only the borderline case shifts
enough to notice. If a confident case ever moves by more than a few
thousandths, something is wrong.

### 1.5 Reproduce a full result

```bash
python -m src.run_experiments --within-source --test-source shenzhen \
    --epochs 25 --batch-size 24 --skip modality_aware fedavg sweep \
    --out results/check_shenzhen
```

About 7 minutes. Expect test AUC in the range **0.907–0.928** (mean 0.9172 ±
0.0105 over seeds 42 / 1337 / 7 — §3.2). A seed fixes a run only against
identical code, so this
reproduces exactly. A different number means something in the data pipeline
changed.

---

## Part 2 · The demo

### The portal is one page, and it adapts

There is no mode to choose. Upload a chest X-ray; optionally add a CT scan;
enter clinical details and, if the patient has one, a sequencing result. The
page uses whatever is supplied and says so — the "Modalities supplied" line
shows ✅ or — for each of the four.

**The model is selected automatically.** Which checkpoint can serve a patient is
not a free choice: the most accurate model is a within-source run (AUC 0.918),
but its collection has no sequenced patients, so its genomic branch is dead and
it cannot serve a patient who has genomic data. Supply a sequencing result and
the portal switches to the best checkpoint carrying the full 24-feature genomic
schema, and says why in the "Model" expander. Leave it off and it uses the
0.918 model. The alternative — feeding zeros to a schema that does not match —
is exactly the bug in docs/02 §2.2b, so the portal refuses rather than guesses.

### Inputs, and where to get them

| Input | How | Notes |
|---|---|---|
| Chest X-ray | upload | DICOM, PNG or JPEG. `demo_images/` holds 8 held-out Shenzhen films |
| CT scan | upload, optional | `.npy` from the cache, NIfTI/MetaImage, or a `.zip` of DICOM slices. `demo_cases/` holds real volumes |
| Clinical | sidebar | The eight fields the model was trained on, nothing invented |
| Genomic | sidebar | Tick "Sequencing result available", then pick lineage / sub-lineage / spoligotype from dropdowns of the **real fitted categories**, plus a variant count |

**`demo_cases/` is the reference set for a full four-modality run.** Four real
TB Portals patients — two MDR/XDR, two drug-sensitive — each exported as a CXR
PNG and a CT volume, with `REFERENCE.csv` listing their clinical and genomic
values and ground truth. Pick one from the sidebar's **"Pre-fill from a
reference case"** box: it fills every clinical and genomic field with that
patient's real values and tells you which two files to upload. Both heads then
produce a number against a known answer.

> These four are TB Portals patients, which is in *training* for the cross-site
> runs, and the portal labels them `[validation]` or `[train]`. They prove the
> architecture runs end to end on all four modalities — they are **not**
> generalisation evidence. That is the 0.917 within-source figure and
> `demo_images/`. `demo_cases/` is git-ignored: the imaging is under the NIAID
> Data Use Agreement and is not redistributable.



```bash
streamlit run app/portal.py --server.address localhost
```

`--server.address localhost` keeps it off the local network. Drop it if you
need to open the portal from another machine, e.g. a projector laptop.

### What to show, in order

**1. Pick the model, and say why it matters.** The sidebar lists every trained
checkpoint ranked by the AUC it scored on data it never saw. Start on
`within_shenzhen/centralised · within-source · AUC 0.918`.

> "These are all the models I trained. The number is accuracy on cases the
> model never saw. This top one was trained and tested inside a single
> hospital — which matters, because there the collection the image came from
> tells you nothing about whether the patient has TB. So 0.92 is the disease,
> not a shortcut."

**2. Upload `demo_images/TB_CHNCXR_0639.png`.** A confirmed TB case from the
held-out test set.

Point out, in this order:
- **The quality gate ran first.** Five metrics, verdict `accept`. A rejected
  image gets **no prediction at all** — the portal asks for re-acquisition.
- **p(TB) = 0.998, uncertainty ±0.001.** The uncertainty is MC-Dropout: twenty
  forward passes with dropout left on, and the spread between them.
- **Grad-CAM overlay.** Heat on the lung fields. Measured over the whole test
  set, 76 % of images put their attention inside the lungs rather than at the
  margin.
- **Flip the role toggle.** The doctor view gives probability, uncertainty,
  modality weights, resistance risk and caveats. The patient view gives a plain
  sentence and a next step, and **deliberately no probability** — because the
  probability scale does not transfer between hospitals, so it is the one
  number a patient should not be handed.

**3. Upload `demo_images/NORMAL_CHNCXR_0129.png`.** p(TB) = 0.007. Clean
negative.

**4. Upload `demo_images/NORMAL_CHNCXR_0045.png` — the interesting one.**
p(TB) = 0.564, uncertainty **±0.095**, the highest of any normal in the set.
The model gets this one wrong.

> "This is a false positive, and I'm showing it on purpose. Two things. First,
> the uncertainty is ten times higher than on the confident cases — the model
> signals that it is unsure. Second, for a screening test a false positive
> costs a confirmatory sputum test, while a false negative costs an untreated
> TB case. That asymmetry is why the operating point is set where it is:
> sensitivity 0.901, specificity 0.806, which meets the WHO triage target."

**5. Switch the model to a cross-site checkpoint** and re-upload the same TB
image. The portal shows a warning explaining that the within-source model has
never seen another institution's equipment.

> "Here is the honest limitation. Within one hospital, 0.92. Across an entirely
> unseen hospital, 0.68 to 0.83 depending on which one. That gap is domain
> shift, and it is the hard problem in medical imaging — not something I can
> paper over."

### Optional, if you have the time and the audience is technical

**Show the federated contribution.**

```bash
python scripts/demo_aggregation.py
python scripts/aggregation_scope.py
```

The first prints the isolated comparison: one client trains the CT encoder,
another has no CT at all, and plain FedAvg destroys 84 % of the learned signal
in one round (9.000 → 1.404) while modality-aware aggregation preserves all of
it.

The second is the one that pre-empts the obvious follow-up — "then why doesn't
that show up in your AUC?". It aggregates one round over the real client
composition and compares the two rules parameter by parameter: bit-identical on
the CXR encoder, the clinical encoder and all 16 shared tensors, differing only
on CT and genomic. Since no held-out patient has either, the rule cannot reach
the held-out prediction path at all. Showing this *before* someone asks is much
stronger than conceding it afterwards.

**Show the figures.** `results/gen_shenzhen/figures/` — convergence,
per-source AUC, and the missing-modality degradation curve.

---

## Part 3 · Questions you should expect

**"Is this just detecting which dataset the image came from?"**
It was the right question to ask, and the within-source control is the answer:
0.9172 ± 0.0105 AUC over three seeds, where provenance is constant and
therefore useless, with attention
on the lung fields. §3.6.

**"Why is CT in the title if it contributes nothing?"**
Say it straight. Only 2.3 % of patients have a CT volume, from two countries,
and no held-out test patient has one. Masking CT out changes resistance AUC by
0.000. The branch is correctly wired, gated, aggregated and *measured* — and
the measurement says it carries no signal at this sample size. §3.4b. The
contribution is the aggregation rule that stops a sparse modality being
averaged away; whether this particular corpus has enough CT to exploit is a
separate, answered question.

**"Why does federated beat centralised? That's backwards."**
It doesn't — not reliably. It did on both folds in the earlier runs, but after
the genomic branch was repaired and both folds were retrained, centralised wins
fold B outright (0.770 against 0.706) and fold A is unchanged. The same cell
moves 0.074 between two runs of the same configuration, so the original claim
was reading noise. Say that. The defensible claim is that federated training is
*not much worse* than pooling, which is the relevant one for a method whose
premise is that pooling is not permitted. §3.3.

**"Does modality-aware aggregation actually beat FedAvg?"**
Expect this one, and do not overclaim. On held-out TB AUC: no — five runs give
margins from −0.044 to +0.030, **mean +0.0018**, three wins and two losses,
while one method's own seed-to-seed range on a single fold is 0.110. The
reason is structural, not statistical, and it is the strongest thing you can say
here: given identical client updates the two rules are **bit-identical** on the
CXR encoder, the clinical encoder and every shared parameter, and differ only on
the CT and genomic encoders. The held-out collections contain no CT and no
genomics, and the TB head reads CXR + CT — so a held-out TB prediction never
reads a parameter the two rules aggregate differently. Run
`python scripts/aggregation_scope.py` to show it.

Where the rule *does* act, it is exact: `scripts/demo_aggregation.py` shows
FedAvg returning 1.404 where modality-aware returns 9.000, destroying 84 % of a
learned CT encoder in a single round. Evaluating the rule properly needs a
held-out set that contains CT. This corpus has none.

**"How do you know the held-out images aren't also in the training set?"**
Because it was checked rather than assumed, and the check nearly fired. `tbdb`
takes its TB images from NLM, and Shenzhen and Montgomery are NLM collections,
so the concern is real. `src/eval/leakage.py` audits patient id, cached file
path and pixel content across every split: zero overlap at all three levels,
strongest cross-split correlation 0.886 against a 0.95 bar. The first version
of that audit — perceptual hash only — reported 70 of 138 Montgomery test
images as duplicates. All 70 were false. §3.6b.

**"What about patient privacy?"**
No raw data leaves a client. Each round uploads 33 MB of gradients — 8.6 M
trainable parameters. Differential privacy and secure aggregation are not
implemented and should not be claimed.

**"Could this be deployed?"**
No, and for a specific reason: the probability scale does not transfer between
sites, so an operating point chosen at one hospital gives near-zero sensitivity
at another. §3.5 reports a rank-based alternative that does transfer, but it
needs the site's prevalence and still falls short of the WHO target across
sites.

---

## Files the demo needs

| Path | What |
|---|---|
| `demo_images/*.png` | 8 held-out Shenzhen cases, 4 TB and 4 normal |
| `demo_images/LABELS.csv` | true labels, p(TB), and the call at each threshold |
| `results/within_shenzhen/centralised.pt` | the 0.918 model |
| `results/gen_shenzhen/` | cross-site model, report and figures (current) |
| `results/aug2_shenzhen/` | the same fold before the genomic fix, kept for the before/after in §3.3 |

Every image in `demo_images/` is from the **held-out test split** of the
within-source run — the model was never trained on any of them.
