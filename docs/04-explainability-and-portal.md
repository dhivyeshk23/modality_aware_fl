# 4 · Explainability and the Screening Portal

What a clinician and a patient each see, how it is computed, and the one
attribution bug that had to be fixed before any of it was honest.

---

## 4.1 The attribution bug

`FusionOutput` originally returned a single `gate_weights` tensor: the softmax
over **all four** modalities. That gate feeds the resistance head. The
explanation layer quoted it as the reason for the **TB** prediction, which
produced output like this:

```
TB probability 1.000
contributions: cxr 0.591  ct 0.000  clinical 0.409  genomic 0.000
```

The clinical figure is false. The TB head reads only `("cxr", "ct")` — §2.2 —
and scrambling the clinical features 100 times moves the TB logits by **exactly
0.0**. The portal was telling a doctor that clinical data drove 41 % of a
decision clinical data provably cannot influence.

This is worse than a missing explanation. A doctor who trusts the number would
reason about the wrong evidence, and a doctor who checks it would conclude the
whole explanation layer is unreliable.

**Fix.** The forward pass now returns both gates:

| Field | Over | Used to explain |
|---|---|---|
| `tb_gate_weights` | the TB head's modalities | the TB probability |
| `gate_weights` | all four modalities | the resistance probability |

`Evidence.gate` holds the first; `Evidence.resistance_gate` the second. On a
CXR-only upload the TB explanation now reads `{cxr: 1.0, ct: 0.0}`, while the
resistance view still shows a non-zero clinical share, which for *that* head is
correct.

### The same bug had a second instance

Splitting the gates fixed the number. It did not fix where the number was
*shown*. `explain_for_doctor` returned the per-feature attributions under the
neutral key `clinical_drivers`, and the portal rendered them between the
Grad-CAM overlay and the resistance block — directly beneath a panel headed
"TB probability", with nothing to say which head they belonged to. The values
were correct for the resistance head and misleading in context, which is the
§4.1 failure in a different place.

Two changes, because a comment alone would not have carried:

* `explain_for_doctor` returns them as **`resistance_drivers`**. The key names
  the head, so a caller cannot attach them to the wrong one by accident.
* The portal renders them *inside* the drug-resistance block, captioned "These
  attributions explain the drug-resistance estimate above, not the TB
  probability."

And `clinical_attribution` now raises `ValueError` when asked for
`head="tb"` while the TB head cannot read clinical features, rather than
returning a vector of zeros. A silent zero vector is how a dead explanation
looks exactly like a true "no clinical evidence" finding.

---

## 4.1b ⚠ A gate weight is not evidence that a branch carries information

This is the sharpest lesson in the project, and it was learned by accident.

For the whole of the build before the audit, the genomic branch was fed a
constant `0.0` for every patient — a wiring bug in the data loader, documented
in docs/02 §2.2b. It carried, provably, zero information.

The resistance gate gave it **0.235** of the weight anyway.

Nothing in the explanation layer could have revealed that, because a gate
weight measures how much of the fused representation is routed through a
branch, not how much that branch contributes to being right. A branch emitting
a constant still emits a *useful* constant: the fusion layer learns to treat it
as a bias term and keeps routing through it. Softmax over the present
modalities guarantees the weights sum to 1, so a dead branch's share has to go
somewhere, and it does not go to zero on its own.

After the fix the same model gives genomics **0.420** and clinical 0.121,
and the resistance AUC moves with it (§3.4). So the weight *did* respond to
real information — it just did not distinguish real information from none.

**A second, concrete instance: the TB gate is degenerate.** With both CXR and CT
present, the trained fold-B model returns the TB gate as 0.4998 / 0.5002 and it
does not move — across eight randomly drawn inputs the variation is in the fourth
decimal place. The gate learned nothing about when to prefer one imaging
modality over the other, and the reason is in the data rather than the model:
only 221 of 9,593 patients (2.3 %) hold a CT volume, so during training the TB
gate almost never saw a both-present case and had no contrast to learn from.

What remains exact is the part that matters for missing-modality handling. With
CT absent the gate returns precisely `[1.0, 0.0]` — the structural guarantee
(§2.4) holds to the digit. So the mechanism is correct and the *learned*
weighting is vacuous, and those are two different claims that must not be
conflated. The portal says so inline whenever the gate comes back near-uniform,
rather than leaving a presenter to be asked why it reads 50/50.

**What this means for the portal.** Modality contributions are reported as what
they are: the model's routing, not an evidence audit. The claim that a branch
carries signal is made only where it has been tested by ablation — masking the
modality out and measuring the change in AUC, as §3.4b does for CT and §3.4
does for genomics. Those two kinds of statement are kept separate throughout,
and any future branch should be ablated before anyone believes its gate weight.

---

## 4.2 What is computed

| Component | Method | Where |
|---|---|---|
| Image saliency | Grad-CAM over the CXR encoder's `layer4` | `cxr_gradcam` |
| CT saliency | Grad-CAM per axial slice, top-k by mean activation | `ct_gradcam_slices` |
| Clinical attribution | gradient × (input − baseline) | `clinical_attribution` |
| Modality contribution | the TB gate's softmax weights — routing, *not* an evidence audit (§4.1b) | `Evidence.gate` |
| Uncertainty | MC-Dropout, 20 passes, std of the TB probability | `predict_with_uncertainty` |

Grad-CAM is hand-rolled rather than taken from `pytorch-grad-cam`, because the
network takes four optional inputs and returns a dataclass, which that
library's wrapper does not accommodate.

MC-Dropout keeps dropout active at inference. Spread above
`UNCERTAIN_THRESHOLD = 0.15` marks the prediction as uncertain, and that
caveat is surfaced in both views.

---

## 4.3 Role-adaptive output

One `Evidence` object, two renderings — objective 4.

**Doctor** (`explain_for_doctor`) returns `probability`, `uncertainty`,
`modality_contributions`, `resistance_drivers`, `ct_salient_slices`,
`resistance`, `image_quality`, `caveats`, `headline`.

**Patient** (`explain_for_patient`) returns `summary`, `what_this_means`,
`what_we_looked_at`, `next_step`, `important` — and **no probability**. A
calibrated number is not useful to a patient and invites misreading; the
screening result is expressed as a band with a concrete next action:

> Your screening result shows signs that are often associated with
> tuberculosis.
> Please see a doctor as soon as you can. They will arrange a confirmatory
> test. Tuberculosis is treatable.

This is not cosmetic. §3 shows the model's probability scale does not transfer
across sites, so quoting a probability to a patient would be quoting the one
output we know to be unreliable.

---

## 4.4 The portal (`app/portal.py`)

```bash
streamlit run app/portal.py
```

Flow: upload → load (DICOM or PNG/JPEG) → quality gate → **withhold or
predict** → explain → render per role.

A rejected image produces **no prediction at all**. The portal says so and asks
for re-acquisition, rather than scoring an image it has already judged
unusable.

### Three bugs found when it was first exercised

The portal had never been run against a real checkpoint. All three would have
been invisible from reading the code.

**1. It could not load any checkpoint.** `load_model` built
`ClinicalEncoder(24)` and `GenomicEncoder(6)`; the trained widths are **36** and
**1**. Every load raised a shape mismatch, the exception was caught, and the
portal served **randomly initialised weights** while displaying a success
message. Dimensions are now read from the checkpoint's own `state_dict`.

**2. It looked in the wrong place.** Checkpoints were sought at
`results/*.pt`, but every run writes to a per-fold subdirectory. `find_checkpoints`
now searches those, newest first, preferring the federated model and skipping
`_smoke` output.

**3. The clinical vector was invented.** The sidebar built a 24-slot array with
hand-assigned positions bearing no relation to the fitted schema — a different
layout from the one the model was trained on, so the values were noise. The
sidebar now collects exactly the eight fields the schema defines and encodes
them through `encode_clinical` with the saved `ClinicalEncoding`.

That third fix required persisting the encoding. `save_encoding` /
`load_encoding` write `clinical_encoding.json` beside each checkpoint: the
schema is part of the model, and a checkpoint trained against 36 columns cannot
be served by a process that derives its own.

### Verified end to end

Exercised headlessly on real TB Portals DICOMs:

```
model: Loaded aug2_montgomery/centralised.pt | tb_modalities: ('cxr', 'ct')
img_0003.dcm  CR/MONOCHROME2  gate=accept
   TB 0.744 +/- 0.099
   TB gate        : {'cxr': 1.0, 'ct': 0.0}
   resistance gate: {'cxr': 0.779, 'ct': 0.0, 'clinical': 0.221, 'genomic': 0.0}
   patient summary: Your screening result shows some signs that could indicate tuberculosis.
   overlay: (224, 224, 3)
```

All 165 tensors load byte-identical to the checkpoint.

> **Note on exposure.** `streamlit run` binds to all interfaces, so the app is
> reachable from the local network. Add `--server.address localhost` to keep it
> on the machine.

---

## 4.5 XAI as the bias audit

The explanation layer doubles as evidence about *what* the model learned.
`attention_in_lungs` measures how much Grad-CAM mass falls in a 12 % border
band, where burned-in annotations, collimation edges and scanner artefacts
live. It is not lung segmentation and is not meant to be — it is a cheap red
flag, aggregated over a sample because per image it is noisy.

The measured result is in §3. It is not reassuring, and it is reported as
found.
