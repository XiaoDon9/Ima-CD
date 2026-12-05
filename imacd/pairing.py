"""Healthy-reference/query pairing shared by the WT and power-split pipelines.

Every item is a (healthy references, query, label) triple. The K references are
drawn with replacement from the reserved healthy pool of the query's own
operating condition; label 0 is the healthy class in both datasets.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset

HEALTHY_LABEL = 0
REFERENCE_SPLIT_SEED = 20261018
REFERENCE_FRACTION = 0.2


def reference_partition(count: int, domain: int) -> tuple[np.ndarray, np.ndarray]:
    """Fixed healthy reference/query partition, independent of the training seed."""
    if count < 2:
        raise ValueError("At least two healthy windows per domain are required")
    rng = np.random.default_rng(np.random.SeedSequence([REFERENCE_SPLIT_SEED, int(domain)]))
    reference = np.sort(rng.choice(count, max(1, int(count * REFERENCE_FRACTION)), replace=False))
    query = np.setdiff1d(np.arange(count), reference)
    return reference, query


@dataclass
class SplitData:
    healthy_pool: np.ndarray
    class_segments: dict[int, np.ndarray]
    # Per-window domain ids parallel to healthy_pool / class_segments.
    healthy_domain: np.ndarray
    class_domain: dict[int, np.ndarray]


def separate_references(split: SplitData) -> SplitData:
    """Move the reserved healthy windows of every domain into the reference pool."""
    healthy = split.class_segments[HEALTHY_LABEL]
    domains = split.class_domain[HEALTHY_LABEL]
    reference_ids, query_ids = [], []
    for domain in np.unique(domains):
        ids = np.flatnonzero(domains == domain)
        reference, query = reference_partition(len(ids), int(domain))
        reference_ids.extend(ids[reference])
        query_ids.extend(ids[query])
    split.healthy_pool = healthy[reference_ids].copy()
    split.healthy_domain = domains[reference_ids].copy()
    split.class_segments[HEALTHY_LABEL] = healthy[query_ids].copy()
    split.class_domain[HEALTHY_LABEL] = domains[query_ids].copy()
    return split


def _zscore(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / (x.std() + 1e-6)


def normalize_pair(q: np.ndarray, picks: list[np.ndarray], normalization: str):
    """'healthy': center each window, divide all by the pooled raw-reference SD; 'window': z-score."""
    if normalization == "healthy":
        ref_std = np.concatenate(picks, axis=-1).std() + 1e-6
        return (q - q.mean()) / ref_std, [(p - p.mean()) / ref_std for p in picks]
    if normalization == "window":
        return _zscore(q), [_zscore(p) for p in picks]
    raise ValueError(f"Unknown normalization: {normalization}")


def _group_indices_by_domain(domain_ids: np.ndarray) -> dict[int, np.ndarray]:
    groups: dict[int, list[int]] = {}
    for i, d in enumerate(domain_ids):
        groups.setdefault(int(d), []).append(i)
    return {k: np.asarray(v, dtype=np.int64) for k, v in groups.items()}


def _check_domain_coverage(class_domain, healthy_by_domain) -> None:
    missing = {y: sorted(set(int(d) for d in np.unique(doms)) - set(healthy_by_domain))
               for y, doms in class_domain.items()}
    missing = {y: gap for y, gap in missing.items() if gap}
    if missing:
        raise RuntimeError(f"Same-domain pairing failed: no healthy segments for domains {missing}")


class PairDataset(Dataset):
    """Class-balanced training episodes with fresh reference draws."""

    def __init__(self, split_data: SplitData, n_samples: int, normalization: str = "healthy",
                 seed: int = 42, n_refs: int = 3) -> None:
        self.healthy = split_data.healthy_pool
        self.class_segments = split_data.class_segments
        self.class_domain = split_data.class_domain
        self.n_classes = len(self.class_segments)
        self.normalization = normalization
        self.n_samples = n_samples
        self.n_refs = n_refs
        self.rng = np.random.default_rng(seed)
        empty = [k for k, v in self.class_segments.items() if len(v) == 0]
        if empty:
            raise RuntimeError(f"Empty class segments for classes: {empty}")
        self.healthy_by_domain = _group_indices_by_domain(split_data.healthy_domain)
        _check_domain_coverage(self.class_domain, self.healthy_by_domain)

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int):
        y = idx % self.n_classes
        q_pool = self.class_segments[y]
        j = self.rng.integers(0, len(q_pool))
        q = q_pool[j].copy()
        candidates = self.healthy_by_domain[int(self.class_domain[y][j])]
        picks = [self.healthy[candidates[self.rng.integers(0, len(candidates))]].copy()
                 for _ in range(self.n_refs)]
        q, picks = normalize_pair(q, picks, self.normalization)
        return (torch.from_numpy(np.stack(picks, axis=0)).float(),
                torch.from_numpy(q).float().unsqueeze(0), torch.tensor(y, dtype=torch.long))


class QueryDataset(Dataset):
    """Every query once; references fixed per (seed, query index)."""

    def __init__(self, split_data: SplitData, normalization: str = "healthy",
                 seed: int = 42, n_refs: int = 3) -> None:
        xs, ys, doms = [], [], []
        for y, segs in split_data.class_segments.items():
            xs.extend(segs)
            ys.extend([y] * len(segs))
            doms.extend(int(d) for d in split_data.class_domain[y])
        if not xs:
            raise RuntimeError("No query segments found.")
        self.x = np.stack(xs, axis=0)
        self.y = np.asarray(ys, dtype=np.int64)
        self.dom = np.asarray(doms, dtype=np.int64)
        self.healthy = split_data.healthy_pool
        self.normalization = normalization
        self.n_refs = n_refs
        self.seed = seed
        self.healthy_by_domain = _group_indices_by_domain(split_data.healthy_domain)
        _check_domain_coverage(split_data.class_domain, self.healthy_by_domain)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx: int):
        q = self.x[idx].copy()
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, idx]))
        candidates = self.healthy_by_domain[int(self.dom[idx])]
        picks = [self.healthy[i].copy() for i in rng.choice(candidates, self.n_refs, replace=True)]
        q, picks = normalize_pair(q, picks, self.normalization)
        return (torch.from_numpy(np.stack(picks, axis=0)).float(),
                torch.from_numpy(q).float().unsqueeze(0), torch.tensor(int(self.y[idx]), dtype=torch.long))
