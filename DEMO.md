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

**The portal will not agree with that count, and you should be ready to say
why.** The portal calls at the model's calibrated screening threshold of
**0.039**, not at 0.50, and at that point the same eight images give **6 of
8** — `NORMAL_CHNCXR_0107` (p = 0.049) crosses the lower bar and is called
positive. Both columns are recorded in `demo_images/LABELS.csv`.

That is not a regression. It is the screening trade-off, visible on eight
images: at 0.039 the model catches **4 of 4** TB cases at the cost of two
false positives, where at 0.50 it misses one TB case to save a false positive.
A false positive costs a confirmatory sputum test; a false negative is an
untreated, transmissible TB case. The threshold is set where it is because
those costs are not symmetric, and the WHO triage target (≥ 90 % sensitivity)
encodes exactly that asymmetry.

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

**`demo_cases/` is the demo set: six cases, one per claimed behaviour** — TB
positive, TB negative, drug resistant, drug sensitive, a CXR+CT case with no
sequencing, and an image the quality gate refuses. `REFERENCE.csv` lists each
one's clinical and genomic values, ground truth, and the expected output. The
two four-modality cases can also be
loaded from the sidebar's **"Pre-fill from a reference case"** box, which fills
every clinical and genomic field with that patient's real values and tells you
which two files to upload.

> All six are held out from the model that scores them. The four-modality and
> CXR+CT cases sit in the validation half of the Montgomery split; because TB
> Portals as a whole is in *training* for the cross-site runs, treat them as
> proof that all four modalities run end to end and that Head B separates —
> **not** as generalisation evidence. That is the 0.917 within-source figure and
> `demo_images/`. `demo_cases/` is git-ignored: the imaging is under the NIAID
> Data Use Agreement and is not redistributable.



```bash
streamlit run app/portal.py --server.address localhost
```

`--server.address localhost` keeps it off the local network. Drop it if you
need to open the portal from another machine, e.g. a projector laptop.

### What to show, in order

Six cases live in `demo_cases/`, one for every behaviour the project claims.
`demo_cases/REFERENCE.csv` carries, for each one, the clinical and genomic
values to enter, the ground truth, and **the exact numbers the portal will
print** — so your guide can check the screen against the sheet.

You never choose a model. The portal picks the best checkpoint for whatever
you supplied and names it on screen.

**Expect a question about the threshold, and have this ready.** A screening
report is a call, not a probability, and the call depends on where the
threshold sits. These models do not share one. The within-source model triages
at **0.039**, because that is where it reaches 90 % sensitivity, and at that
point it also holds 80.6 % specificity. The cross-site model needs **0.941**
for the same sensitivity target on its own unseen test site, and even there its
sensitivity is only 1.7 %. The portal shows each model's threshold and its
measured sensitivity and specificity beside the probability, so the call is
never shown without the bar it was compared against.

**The portal no longer states the WHO verdict on screen**, to keep the report
uncluttered. The underlying numbers are unchanged and are recorded in each
run's `report.json` under `calibrated.meets_who`, with the full discussion in
docs/03 §3.3 and §3.5 and in EVIDENCE.md §2. If you are asked directly, the
honest answer is that the within-source model meets the WHO triage target
(≥ 90 % sensitivity, ≥ 70 % specificity) and **the cross-site models do not** —
that gap is domain shift, and it is the central limitation of the work rather
than something to deflect.

**Case 1 — TB positive.** Upload `case1_TB_POSITIVE_CXR.png`. Nothing else.

- The quality gate runs first: five metrics, verdict `accept`.
- **p(TB) = 0.998, uncertainty ±0.001.** The uncertainty is MC-Dropout — twenty
  forward passes with dropout left on, and the spread between them.
- Grad-CAM puts the heat on the lung fields.
- Head B is absent, and that is the point: no genomics was supplied, so the
  resistance head is never shown rather than guessed at.
- Flip the role toggle. The doctor view gives probability, uncertainty,
  modality weights and caveats. The patient view gives a plain sentence and a
  next step, and **deliberately no probability** — the probability scale does
  not transfer between hospitals, so it is the one number a patient should not
  be handed.

**Case 2 — TB negative.** Upload `case2_TB_NEGATIVE_CXR.png`. **p(TB) = 0.006.**
Same model, same page, opposite answer. Grad-CAM goes diffuse — there is no
lesion to point at.

**Case 3 — drug resistant.** Upload `case3_RESISTANT_CXR.png`, attach
`case3_RESISTANT_CT.npy` in the CT box, then fill the clinical and genomic
fields from the row in `REFERENCE.csv`.

- The modality line turns to four ticks, and the model named on screen changes
  to `gen_montgomery/federated_fedavg` — the portal switched by itself, because
  genomics is now available and only the federated runs can use it.
- **Head B: MDR/XDR at 0.76.** Ground truth is MDR/XDR.
- The resistance gate names **genomic** among the top drivers. The TB gate
  still reads only CXR and CT — clinical and genomic are structurally blocked
  from the TB head, which `scripts/verify_guarantees.py` proves.
- The CT panel shows the three most salient axial slices.

**Case 4 — drug sensitive.** Same four modalities, values from the sheet.
**Head B: Sensitive at 0.43.** Say plainly what this pair demonstrates: the
model, the page and the code are identical across cases 3 and 4. Only the
patient's data differs, and Head B moves from 0.76 to 0.43 across the 0.50
decision line.

**Case 5 — the image that gets refused.** Upload
`case5_NOISY_REJECTED_CXR.png`.

- **No prediction appears at all.** The panel turns red: *excessive noise
  (sigma 0.0431)*, against a reject threshold of 0.030.
- This is objective 3 working. A screening tool that guesses on an unreadable
  film is worse than one that asks for a retake.

**Case 6 — CXR + CT, no sequencing.** Upload
`case6_CXR_CT_TB_POSITIVE_CXR.png` and `case6_CXR_CT_TB_POSITIVE_CT.npy`.
Enter nothing in the sidebar. This is the case that shows what each modality
is worth.

- **p(TB) ≈ 0.964, called POSITIVE** against this model's screening threshold
  of 0.941. Two images, no tabular data, and the TB result is unaffected — it
  only ever reads radiograph and CT by construction.
- **The model named on screen changes**, away from the 0.918 within-source run.
  Say why, because it is the strongest single thing on this page: that run's
  collection contains **no CT at all**, so its CT branch never received a
  gradient and still sits at its initialisation. The portal refuses to pass a
  real volume through an untrained encoder, even though that model scores
  highest.
- **Head B appears, but reads 3 of 4.** The sequencing weight is **exactly
  0.0 %**, and the resistance estimate sits at ≈ 0.52 — a coin flip, and on the
  wrong side, because this patient is drug-sensitive. Set that beside case 3,
  where the same head reaches 0.75 on a known MDR patient with sequencing
  present. The portal says so itself, in a warning under the number.

> "That is the argument for collecting sequencing, on one screen. Same model,
> same page. Without it the resistance head is a coin flip and here it lands
> wrong; with it, 0.75 on a known MDR case. And the zero is exact — an absent
> input gets no weight, not a small one."

> "That is the whole system in six uploads. One X-ray gives a TB answer. Add a
> CT and the portal changes model rather than trusting an untrained branch. Add
> sequencing and the resistance head becomes usable. And when the image is not
> good enough, it refuses instead of guessing."

**Then, the honest limitation.** Cases 1 and 2 are scored by a within-hospital
model at AUC 0.918. Across an entirely unseen hospital the same architecture
gets 0.68 to 0.83. That gap is domain shift, and it is the hard problem in
medical imaging — not something the project papers over.

#### What is held out, and what is not

Every one of the five is **held out** — no model that scores them was trained
on them. Cases 1, 2 and 5 come from the Shenzhen test split; cases 3 and 4 are
in the validation half of the Montgomery split.

One thing to say before you are asked: **no case here pairs a CT with a
TB-negative patient, and none can.** Every one of the 221 CT scans in the data
belongs to a TB-positive patient, and the TB Portals collection contains no
negative patients at all — a CT is ordered only once TB is already suspected.
The negative patients, in Shenzhen, Montgomery and tbdb, have chest films and
nothing else.

That is not a gap in the dataset so much as a fact about how the disease is
investigated, and it is precisely why the fusion is built to run without CT:
in the population a screening tool actually meets, almost nobody has one. It
is also why case 2, the TB-negative case, is X-ray only.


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
Expect this one, and do not overclaim. On held-out TB AUC: no — seven runs
give margins from −0.044 to +0.048, **mean +0.0072 against a standard
deviation of 0.0312**, four wins and three losses, while one method's own
seed-to-seed range on a single fold is 0.110. What it *does* buy is stability:
its fold-B range is 0.0589 against FedAvg's 0.1099. The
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
| `demo_cases/` | **the six demo cases** — CXR, CT, reference sheet with expected output |
| `demo_images/*.png` | 8 held-out Shenzhen cases, 4 TB and 4 normal |
| `demo_images/LABELS.csv` | true labels, p(TB), and the call at each threshold |
| `results/within_shenzhen/centralised.pt` | the 0.918 model |
| `results/gen_shenzhen/` | cross-site model, report and figures (current) |
| `results/aug2_shenzhen/` | the same fold before the genomic fix, kept for the before/after in §3.3 |

Every image in `demo_images/` is from the **held-out test split** of the
within-source run — the model was never trained on any of them.

`demo_cases/` is **git-ignored and must stay that way.** It contains real
TB Portals imaging, which the signed Data Use Agreement does not permit us to
redistribute. Rebuild it locally rather than copying it anywhere.
