"""Missing-modality-aware fusion and the two prediction heads.

The gating network sees both the per-modality embeddings and their presence
flags, and emits a softmax weight per modality. Absent modalities are masked
to ``-inf`` before the softmax, so they receive exactly zero weight and their
learned missing-token never contaminates the fused vector — the token exists
to keep the gate's *input* well-defined, not to be summed into the output.

Two heads share the fused representation:

``tb``
    TB vs non-TB, from CXR, CT and clinical only. Genomics is excluded by
    construction: a sequenced *M. tuberculosis* isolate exists only for a
    TB-positive patient, so including it would leak the label perfectly.

``resistance``
    Drug-sensitive vs MDR/XDR, from all four modalities including genomics.
    Masked out of the loss for any sample without a resistance label.

Dropout is left active at inference time for MC-Dropout uncertainty, which is
what the output layer reports as a confidence score.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["MODALITIES", "TB_MODALITIES", "FusionOutput", "ModalityGate", "MultimodalTBNet"]

#: Every modality the network knows about, in fixed order.
MODALITIES: tuple[str, ...] = ("cxr", "ct", "clinical", "genomic")

#: Modalities permitted to inform the TB head.
#:
#: Genomics is excluded because a sequenced isolate exists only for a
#: TB-positive patient.
#:
#: **Clinical is excluded too, and that was not the original design.** Measured
#: on this corpus (2026-12-20), clinical features alone predict TB at
#: **AUC 1.000** — and the *missingness pattern alone*, eight columns of
#: "was this field recorded", also reaches **AUC 1.000**. The cause is that
#: field availability tracks the source: ``education`` is recorded for 100 % of
#: TB Portals cases (all TB-positive) and 0 % of every other collection. A
#: model given those flags reads the dataset of origin, not the patient.
#:
#: Imaging is the only modality whose availability does not encode the label,
#: so the TB head sees imaging alone. Clinical and genomic data still inform
#: Head B, which runs on TB Portals only and therefore has no such confound.
#:
#: Pass ``tb_modalities=("cxr", "ct", "clinical")`` to reproduce the leaky
#: configuration as an ablation; it is a useful thing to report.
TB_MODALITIES: tuple[str, ...] = ("cxr", "ct")

_NEG_INF = -1e4  # finite sentinel: -inf would make a fully-absent row NaN under float16


@dataclass
class FusionOutput:
    """Everything a forward pass produces.

    Attributes:
        tb_logits: ``(n, 2)`` logits for TB vs non-TB.
        resistance_logits: ``(n, 2)`` logits for sensitive vs resistant.
        gate_weights: ``(n, 4)`` softmax weight per modality, in ``MODALITIES``
            order. This is the gate over *all* modalities, which feeds the
            resistance head.
        tb_gate_weights: ``(n, len(tb_modalities))`` softmax weight per
            modality the TB head may use, in ``tb_modalities`` order. This is
            the one to quote when explaining a TB prediction: the all-modality
            gate assigns weight to clinical and genomic features that the TB
            head provably cannot see, so reporting it as the explanation for a
            TB call tells the clinician something untrue.
        fused: ``(n, dim)`` fused patient representation.
    """

    tb_logits: torch.Tensor
    resistance_logits: torch.Tensor
    gate_weights: torch.Tensor
    tb_gate_weights: torch.Tensor
    fused: torch.Tensor


class ModalityGate(nn.Module):
    """Learns how much to trust each modality, per patient.

    Conditioning on the presence flags as well as the embeddings lets the gate
    learn patterns such as "when CT is absent, lean harder on CXR" rather than
    applying one fixed weighting to every patient.
    """

    def __init__(self, dim: int, n_modalities: int, hidden: int = 64) -> None:
        """Build the gate.

        Args:
            dim: Embedding width of each modality.
            n_modalities: Number of modalities being gated.
            hidden: Hidden layer width.
        """
        super().__init__()
        self.n_modalities = n_modalities
        self.net = nn.Sequential(
            nn.Linear(dim * n_modalities + n_modalities, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, n_modalities),
        )

    def forward(self, embeddings: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Compute per-modality weights.

        Args:
            embeddings: ``(n, n_modalities, dim)`` stacked embeddings.
            mask: ``(n, n_modalities)`` with 1 for present, 0 for absent.

        Returns:
            ``(n, n_modalities)`` weights that sum to 1 over present
            modalities, and are exactly 0 for absent ones. A row with no
            modalities at all returns all zeros rather than NaN.
        """
        n = embeddings.shape[0]
        flat = torch.cat([embeddings.reshape(n, -1), mask], dim=1)
        logits = self.net(flat)

        present = mask > 0
        logits = logits.masked_fill(~present, _NEG_INF)
        weights = F.softmax(logits, dim=1)

        # A row with nothing present would softmax to a uniform 1/k; zero it.
        any_present = present.any(dim=1, keepdim=True)
        return torch.where(any_present, weights, torch.zeros_like(weights))


class MultimodalTBNet(nn.Module):
    """Encoders, gated fusion and the two heads.

    Attributes:
        dim: Shared embedding width.
        modalities: Modality names in index order.
    """

    def __init__(
        self,
        cxr_encoder: nn.Module,
        ct_encoder: nn.Module,
        clinical_encoder: nn.Module,
        genomic_encoder: nn.Module | None = None,
        dim: int = 128,
        n_classes: int = 2,
        dropout: float = 0.3,
        tb_modalities: tuple[str, ...] = TB_MODALITIES,
    ) -> None:
        """Assemble the network.

        Args:
            cxr_encoder: Produces ``(n, dim)`` from X-rays.
            ct_encoder: Produces ``(n, dim)`` from CT volumes.
            clinical_encoder: Produces ``(n, dim)`` from clinical features.
            genomic_encoder: Produces ``(n, dim)`` from genomic features. When
                ``None``, the resistance head runs without genomics.
            dim: Shared embedding width.
            n_classes: Output classes per head.
            dropout: Dropout in the classifier heads; kept on at inference for
                MC-Dropout.
            tb_modalities: Modalities the TB head may use. Defaults to imaging
                only; see ``TB_MODALITIES`` for why clinical is excluded.

        Raises:
            ValueError: If ``tb_modalities`` names an unknown modality or is
                empty.
        """
        if not tb_modalities:
            raise ValueError("tb_modalities must name at least one modality")
        unknown = set(tb_modalities) - set(MODALITIES)
        if unknown:
            raise ValueError(f"unknown modalities for the TB head: {sorted(unknown)}")
        super().__init__()
        self.dim = dim
        self.modalities = MODALITIES
        self.encoders = nn.ModuleDict(
            {
                "cxr": cxr_encoder,
                "ct": ct_encoder,
                "clinical": clinical_encoder,
            }
        )
        if genomic_encoder is not None:
            self.encoders["genomic"] = genomic_encoder

        self.tb_modalities = tuple(tb_modalities)
        self.tb_index = [MODALITIES.index(m) for m in self.tb_modalities]
        self.tb_gate = ModalityGate(dim, len(self.tb_modalities))
        self.all_gate = ModalityGate(dim, len(MODALITIES))

        def head() -> nn.Module:
            return nn.Sequential(
                nn.Linear(dim, dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(dim, n_classes),
            )

        self.tb_head = head()
        self.resistance_head = head()

    def encode(
        self,
        cxr: torch.Tensor | None,
        ct: torch.Tensor | None,
        clinical: torch.Tensor | None,
        genomic: torch.Tensor | None,
        n: int,
    ) -> torch.Tensor:
        """Run every encoder, substituting missing tokens where needed.

        Args:
            cxr: ``(n, 1, 224, 224)`` or ``None``.
            ct: ``(n, 1, D, H, W)`` or ``None``.
            clinical: ``(n, f)`` or ``None``.
            genomic: ``(n, g)`` or ``None``.
            n: Batch size.

        Returns:
            ``(n, 4, dim)`` stacked embeddings in ``MODALITIES`` order.
        """
        inputs = {"cxr": cxr, "ct": ct, "clinical": clinical, "genomic": genomic}
        parts = []
        for name in MODALITIES:
            enc = self.encoders[name] if name in self.encoders else None
            if enc is None:
                parts.append(torch.zeros(n, self.dim, device=self._device()))
            else:
                parts.append(enc(inputs[name], n=n))
        return torch.stack(parts, dim=1)

    def _device(self) -> torch.device:
        """Return the device the parameters live on."""
        return next(self.parameters()).device

    def forward(
        self,
        cxr: torch.Tensor | None = None,
        ct: torch.Tensor | None = None,
        clinical: torch.Tensor | None = None,
        genomic: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        n: int | None = None,
    ) -> FusionOutput:
        """Fuse available modalities and predict both targets.

        Args:
            cxr: X-ray batch or ``None``.
            ct: CT batch or ``None``.
            clinical: Clinical features or ``None``.
            genomic: Genomic features or ``None``.
            mask: ``(n, 4)`` presence flags in ``MODALITIES`` order. When
                ``None``, a modality counts as present if its tensor was given.
            n: Batch size; inferred from whichever input is not ``None``.

        Returns:
            A populated ``FusionOutput``.

        Raises:
            ValueError: If the batch size cannot be determined, or ``mask`` has
                the wrong shape.
        """
        given = [t for t in (cxr, ct, clinical, genomic) if t is not None]
        if n is None:
            if not given and mask is None:
                raise ValueError("cannot infer batch size: pass n, or at least one input")
            n = given[0].shape[0] if given else mask.shape[0]

        device = self._device()
        if mask is None:
            flags = [1.0 if t is not None else 0.0 for t in (cxr, ct, clinical, genomic)]
            mask = torch.tensor(flags, device=device).expand(n, 4).contiguous()
        if mask.shape != (n, len(MODALITIES)):
            raise ValueError(f"mask must be ({n}, {len(MODALITIES)}), got {tuple(mask.shape)}")
        mask = mask.to(device=device, dtype=torch.float32)

        embeddings = self.encode(cxr, ct, clinical, genomic, n)

        # TB head: CXR, CT, clinical only. Genomics would leak the label.
        tb_emb = embeddings[:, self.tb_index, :]
        tb_mask = mask[:, self.tb_index]
        tb_w = self.tb_gate(tb_emb, tb_mask)
        tb_fused = (tb_emb * tb_w.unsqueeze(-1)).sum(dim=1)

        all_w = self.all_gate(embeddings, mask)
        all_fused = (embeddings * all_w.unsqueeze(-1)).sum(dim=1)

        return FusionOutput(
            tb_logits=self.tb_head(tb_fused),
            resistance_logits=self.resistance_head(all_fused),
            gate_weights=all_w,
            tb_gate_weights=tb_w,
            fused=tb_fused,
        )

    @torch.no_grad()
    def predict_with_uncertainty(self, passes: int = 20, **inputs: torch.Tensor | None) -> dict[str, torch.Tensor]:
        """Estimate predictive uncertainty by MC-Dropout.

        Dropout is forced on for the duration, so repeated passes sample
        different sub-networks. The spread across passes is the uncertainty
        score shown alongside the prediction.

        Args:
            passes: Number of stochastic forward passes.
            **inputs: Same keyword arguments as :meth:`forward`.

        Returns:
            Dict with ``tb_prob`` and ``resistance_prob`` (mean probability
            over passes, shape ``(n, 2)``), ``tb_uncertainty`` and
            ``resistance_uncertainty`` (standard deviation of the positive
            class, shape ``(n,)``), and ``gate_weights``.

        Raises:
            ValueError: If ``passes`` is not positive.
        """
        if passes <= 0:
            raise ValueError(f"passes must be positive, got {passes}")

        was_training = self.training
        self.eval()
        for m in self.modules():
            if isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
                m.train()

        tb, res, gates, tb_gates = [], [], [], []
        for _ in range(passes):
            out = self.forward(**inputs)
            tb.append(F.softmax(out.tb_logits, dim=1))
            res.append(F.softmax(out.resistance_logits, dim=1))
            gates.append(out.gate_weights)
            tb_gates.append(out.tb_gate_weights)

        self.train(was_training)
        tb_s, res_s = torch.stack(tb), torch.stack(res)
        return {
            "tb_prob": tb_s.mean(0),
            "resistance_prob": res_s.mean(0),
            "tb_uncertainty": tb_s[:, :, 1].std(0),
            "resistance_uncertainty": res_s[:, :, 1].std(0),
            "gate_weights": torch.stack(gates).mean(0),
            "tb_gate_weights": torch.stack(tb_gates).mean(0),
        }
