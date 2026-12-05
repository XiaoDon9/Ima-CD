"""Alignment losses for the source-speed baselines."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def ramp_lambda(progress: float, gamma: float = 10.0) -> float:
    """DANN's 2/(1+exp(-gamma*p)) - 1 warm-up over training progress p in [0,1]."""
    p = min(max(progress, 0.0), 1.0)
    return 2.0 / (1.0 + math.exp(-gamma * p)) - 1.0


def _covariance(x: torch.Tensor) -> torch.Tensor:
    n = x.size(0)
    xm = x - x.mean(dim=0, keepdim=True)
    return xm.t() @ xm / max(n - 1, 1)


def coral_loss(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """||C_s - C_t||_F^2 / (4 d^2), the Deep CORAL penalty (Sun & Saenko 2016)."""
    if source.size(0) < 2 or target.size(0) < 2:
        return source.new_zeros(())
    d = source.size(1)
    diff = _covariance(source) - _covariance(target)
    return (diff * diff).sum() / (4.0 * d * d)


def pairwise_coral_loss(feat: torch.Tensor, domain_index: torch.Tensor) -> torch.Tensor:
    """Mean CORAL over every pair of source speeds inside one batch."""
    doms = torch.unique(domain_index)
    if doms.numel() < 2:
        return feat.new_zeros(())
    parts = [feat[domain_index == d] for d in doms]
    terms = [coral_loss(parts[i], parts[j]) for i in range(len(parts)) for j in range(i + 1, len(parts))]
    return torch.stack(terms).mean()


def binary_domain_loss(logits: torch.Tensor, is_target: bool) -> torch.Tensor:
    """BCE against an all-own (0) or all-other (1) label vector."""
    return F.binary_cross_entropy_with_logits(logits, torch.full_like(logits, 1.0 if is_target else 0.0))


def classifier_discrepancy(logits_stack: torch.Tensor) -> torch.Tensor:
    """Mean L1 distance between every pair of classifiers' softmax outputs."""
    k = logits_stack.size(0)
    if k < 2:
        return logits_stack.new_zeros(())
    probs = logits_stack.softmax(dim=-1)
    return torch.stack([(probs[i] - probs[j]).abs().mean() for i in range(k) for j in range(i + 1, k)]).mean()
