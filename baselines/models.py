"""DANN, Deep CORAL and a multi-source adversarial baseline on the shared encoder.

Classification and alignment both use L2-normalized encoder features."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from imacd.backbone import ConvEncoder1D

METHODS = ("dann", "coral", "msdal")


class _GradReverse(torch.autograd.Function):
    """Identity forward, negated-and-scaled gradient backward (Ganin et al.)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, lambd: float):
        ctx.lambd = float(lambd)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.lambd * grad_output, None


def grad_reverse(x: torch.Tensor, lambd: float = 1.0) -> torch.Tensor:
    return _GradReverse.apply(x, lambd)


class DomainDiscriminator(nn.Module):
    def __init__(self, embed_dim: int, hidden: int = 256, n_out: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, hidden), nn.ReLU(inplace=True), nn.Dropout(0.5),
            nn.Linear(hidden, hidden), nn.ReLU(inplace=True), nn.Dropout(0.5),
            nn.Linear(hidden, n_out),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _EncoderClassifier(nn.Module):
    """Encoder and linear head on the normalized embedding."""

    def __init__(self, num_classes: int, embed_dim: int, channels: int = 64, encoder_norm: str = "batch"):
        super().__init__()
        self.encoder = ConvEncoder1D(embed_dim, channels, encoder_norm)
        self.classifier = nn.Linear(embed_dim, num_classes)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.encoder(x), dim=-1)

    def classify(self, feat: torch.Tensor) -> torch.Tensor:
        return self.classifier(feat)

    def forward(self, x: torch.Tensor):
        feat = self.features(x)
        return {"feat": feat, "logits": self.classify(feat)}


class DeepCORAL(_EncoderClassifier):
    """Classifier trained with pairwise covariance alignment across source speeds."""


class DANN(_EncoderClassifier):
    """Gradient reversal through a K-way discriminator over the source speeds."""

    def __init__(self, num_classes, embed_dim, channels=64, disc_hidden=256, n_domains=2,
                 encoder_norm="batch"):
        super().__init__(num_classes, embed_dim, channels, encoder_norm)
        self.discriminator = DomainDiscriminator(embed_dim, hidden=disc_hidden, n_out=n_domains)

    def domain_logits(self, feat: torch.Tensor, lambd: float) -> torch.Tensor:
        return self.discriminator(grad_reverse(feat, lambd))


class MSDAL(_EncoderClassifier):
    """One classifier and binary discriminator per source speed.

    Prediction averages class probabilities; training also penalizes classifier disagreement."""

    def __init__(self, num_classes, embed_dim, channels=64, disc_hidden=256, n_domains=4,
                 encoder_norm="batch"):
        super().__init__(num_classes, embed_dim, channels, encoder_norm)
        self.n_domains = n_domains
        del self.classifier
        self.classifiers = nn.ModuleList(nn.Linear(embed_dim, num_classes) for _ in range(n_domains))
        self.discriminators = nn.ModuleList(
            DomainDiscriminator(embed_dim, hidden=disc_hidden, n_out=1) for _ in range(n_domains))

    def classify_with(self, feat: torch.Tensor, k: int) -> torch.Tensor:
        return self.classifiers[k](feat)

    def all_logits(self, feat: torch.Tensor) -> torch.Tensor:
        return torch.stack([head(feat) for head in self.classifiers], dim=0)

    def classify(self, feat: torch.Tensor) -> torch.Tensor:
        return torch.log(self.all_logits(feat).softmax(dim=-1).mean(dim=0) + 1e-12)

    def domain_logits(self, feat: torch.Tensor, k: int, lambd: float) -> torch.Tensor:
        return self.discriminators[k](grad_reverse(feat, lambd))


def build_model(method, num_classes, embed_dim, channels=64, disc_hidden=256, n_domains=1,
                encoder_norm="batch") -> nn.Module:
    if method == "coral":
        return DeepCORAL(num_classes, embed_dim, channels, encoder_norm)
    if method == "dann":
        return DANN(num_classes, embed_dim, channels, disc_hidden, n_domains, encoder_norm)
    if method == "msdal":
        return MSDAL(num_classes, embed_dim, channels, disc_hidden, n_domains, encoder_norm)
    raise ValueError(f"unknown method={method!r}; choose from {METHODS}")
