"""Per-modality encoders, each projecting to a shared embedding space.

Every encoder emits a vector of the same width (``EMBED_DIM``) so the fusion
head can weight and sum them regardless of which modalities a given patient
has. An encoder also knows how to produce a *learned* substitute embedding for
a patient who lacks that modality entirely, which matters because a federated
client may hold no CT scans at all — zero-filling would push those patients to
a fixed point in embedding space and let the classifier treat "absent" as a
feature value rather than as absence.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18

__all__ = ["EMBED_DIM", "CXREncoder", "CTEncoder", "ClinicalEncoder", "GenomicEncoder"]

#: Width of the shared embedding space all encoders project into.
EMBED_DIM: int = 128


class _MissingToken(nn.Module):
    """Holds a learned embedding used when a modality is absent.

    Attributes:
        token: Parameter of shape ``(1, dim)``, broadcast across the batch.
    """

    def __init__(self, dim: int) -> None:
        """Initialise the token near zero but trainable.

        Args:
            dim: Embedding width.
        """
        super().__init__()
        self.token = nn.Parameter(torch.zeros(1, dim))
        nn.init.normal_(self.token, std=0.02)

    def expand(self, n: int) -> torch.Tensor:
        """Broadcast the token to a batch.

        Args:
            n: Batch size.

        Returns:
            Tensor of shape ``(n, dim)``.
        """
        return self.token.expand(n, -1)


class CXREncoder(nn.Module):
    """ResNet-18 trunk adapted to single-channel 224x224 chest X-rays.

    The ImageNet stem expects three channels; rather than replacing it and
    discarding the pretrained filters, the RGB weights are summed across the
    channel axis. That preserves the learned edge and texture responses and
    starts from a far better place than random initialisation, which matters
    when each federated client holds only a few hundred images.

    By default only ``layer4`` and the projection are trainable. Early layers
    hold generic filters that small per-client datasets would mostly corrupt,
    and freezing them also cuts the bytes exchanged each federated round.

    Attributes:
        out_dim: Width of the emitted embedding.
    """

    def __init__(
        self,
        out_dim: int = EMBED_DIM,
        pretrained: bool = True,
        trainable_from: str = "layer4",
        dropout: float = 0.3,
    ) -> None:
        """Build the encoder.

        Args:
            out_dim: Embedding width.
            pretrained: Load ImageNet weights.
            trainable_from: Name of the first ResNet block left trainable.
                Pass ``""`` to train everything.
            dropout: Dropout before the projection. Kept active at inference
                for MC-Dropout uncertainty.
        """
        super().__init__()
        self.out_dim = out_dim

        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)

        stem = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        if pretrained:
            with torch.no_grad():
                stem.weight.copy_(net.conv1.weight.sum(dim=1, keepdim=True))
        net.conv1 = stem
        net.fc = nn.Identity()
        self.trunk = net

        if trainable_from:
            blocks = ["conv1", "bn1", "layer1", "layer2", "layer3", "layer4"]
            if trainable_from not in blocks:
                raise ValueError(f"trainable_from must be one of {blocks}, got {trainable_from!r}")
            freeze = blocks[: blocks.index(trainable_from)]
            for name in freeze:
                for p in getattr(self.trunk, name).parameters():
                    p.requires_grad_(False)

        self.project = nn.Sequential(nn.Dropout(dropout), nn.Linear(512, out_dim))
        self.missing = _MissingToken(out_dim)

    def forward(self, x: torch.Tensor | None, n: int | None = None) -> torch.Tensor:
        """Embed a batch of X-rays, or emit the missing token.

        Args:
            x: Tensor of shape ``(n, 1, 224, 224)``, or ``None`` when the batch
                has no CXR at all.
            n: Batch size, required only when ``x`` is ``None``.

        Returns:
            Tensor of shape ``(n, out_dim)``.

        Raises:
            ValueError: If ``x`` is ``None`` and ``n`` was not given.
        """
        if x is None:
            if n is None:
                raise ValueError("n is required when x is None")
            return self.missing.expand(n)
        return self.project(self.trunk(x))


class CTEncoder(nn.Module):
    """Small 3-D CNN over lung-windowed ``64**3`` volumes.

    Deliberately shallow. The CT cohort is ~1,900 patients across the whole of
    TB Portals and far fewer per federated client, so a deep 3-D network would
    overfit long before it generalised. Group normalisation replaces batch norm
    because per-client batches are small and batch statistics would otherwise
    vary with client size — a subtle way for federated clients to disagree.

    Attributes:
        out_dim: Width of the emitted embedding.
    """

    def __init__(self, out_dim: int = EMBED_DIM, widths: tuple[int, ...] = (16, 32, 64), dropout: float = 0.3) -> None:
        """Build the encoder.

        Args:
            out_dim: Embedding width.
            widths: Channel count per stage; each stage halves the volume.
            dropout: Dropout before the projection.
        """
        super().__init__()
        self.out_dim = out_dim

        layers: list[nn.Module] = []
        in_ch = 1
        for w in widths:
            layers += [
                nn.Conv3d(in_ch, w, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(num_groups=min(8, w), num_channels=w),
                nn.ReLU(inplace=True),
                nn.MaxPool3d(2),
            ]
            in_ch = w
        layers.append(nn.AdaptiveAvgPool3d(1))
        self.trunk = nn.Sequential(*layers)
        self.project = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(in_ch, out_dim))
        self.missing = _MissingToken(out_dim)

    def forward(self, x: torch.Tensor | None, n: int | None = None) -> torch.Tensor:
        """Embed a batch of CT volumes, or emit the missing token.

        Args:
            x: Tensor of shape ``(n, 1, D, H, W)``, or ``None``.
            n: Batch size, required only when ``x`` is ``None``.

        Returns:
            Tensor of shape ``(n, out_dim)``.

        Raises:
            ValueError: If ``x`` is ``None`` and ``n`` was not given.
        """
        if x is None:
            if n is None:
                raise ValueError("n is required when x is None")
            return self.missing.expand(n)
        return self.project(self.trunk(x))


class ClinicalEncoder(nn.Module):
    """MLP over the encoded clinical feature vector.

    Attributes:
        out_dim: Width of the emitted embedding.
    """

    def __init__(self, in_dim: int, out_dim: int = EMBED_DIM, hidden: int = 64, dropout: float = 0.3) -> None:
        """Build the encoder.

        Args:
            in_dim: Width of the clinical feature matrix.
            out_dim: Embedding width.
            hidden: Hidden layer width.
            dropout: Dropout rate, applied twice.

        Raises:
            ValueError: If ``in_dim`` is not positive.
        """
        super().__init__()
        if in_dim <= 0:
            raise ValueError(f"in_dim must be positive, got {in_dim}")
        self.out_dim = out_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, out_dim),
            nn.Dropout(dropout),
        )
        self.missing = _MissingToken(out_dim)

    def forward(self, x: torch.Tensor | None, n: int | None = None) -> torch.Tensor:
        """Embed clinical features, or emit the missing token.

        Args:
            x: Tensor of shape ``(n, in_dim)``, or ``None``.
            n: Batch size, required only when ``x`` is ``None``.

        Returns:
            Tensor of shape ``(n, out_dim)``.

        Raises:
            ValueError: If ``x`` is ``None`` and ``n`` was not given.
        """
        if x is None:
            if n is None:
                raise ValueError("n is required when x is None")
            return self.missing.expand(n)
        return self.net(x)


class GenomicEncoder(nn.Module):
    """MLP over genomic resistance features, used only by Head B.

    Genomic data exists only for TB-positive patients, so this encoder must
    never reach the TB-vs-not head: presence of a sequenced isolate would
    otherwise perfectly predict the label. The separation is enforced by the
    fusion module, not here.

    Attributes:
        out_dim: Width of the emitted embedding.
    """

    def __init__(self, in_dim: int, out_dim: int = EMBED_DIM, hidden: int = 64, dropout: float = 0.3) -> None:
        """Build the encoder.

        Args:
            in_dim: Width of the genomic feature vector.
            out_dim: Embedding width.
            hidden: Hidden layer width.
            dropout: Dropout rate.

        Raises:
            ValueError: If ``in_dim`` is not positive.
        """
        super().__init__()
        if in_dim <= 0:
            raise ValueError(f"in_dim must be positive, got {in_dim}")
        self.out_dim = out_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, out_dim),
        )
        self.missing = _MissingToken(out_dim)

    def forward(self, x: torch.Tensor | None, n: int | None = None) -> torch.Tensor:
        """Embed genomic features, or emit the missing token.

        Args:
            x: Tensor of shape ``(n, in_dim)``, or ``None``.
            n: Batch size, required only when ``x`` is ``None``.

        Returns:
            Tensor of shape ``(n, out_dim)``.

        Raises:
            ValueError: If ``x`` is ``None`` and ``n`` was not given.
        """
        if x is None:
            if n is None:
                raise ValueError("n is required when x is None")
            return self.missing.expand(n)
        return self.net(x)
