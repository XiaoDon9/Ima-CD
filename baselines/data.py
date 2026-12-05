"""Single-window WT loaders with window z-scoring and speed-balanced source batches."""
from __future__ import annotations

from dataclasses import dataclass
import os

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from imacd import config as CW
from imacd.data import find_mat, read_segments
from imacd.pairing import HEALTHY_LABEL, reference_partition


@dataclass
class FlatData:
    """Windows, labels and contiguous source-domain indices."""
    x: np.ndarray
    y: np.ndarray
    domain_id: np.ndarray
    domain_index: np.ndarray
    domain_ids_sorted: list[int]

    @property
    def n_domains(self) -> int:
        return len(self.domain_ids_sorted)

    def __len__(self) -> int:
        return len(self.y)


def flatten(windows, labels, domain_ids) -> FlatData:
    ids_sorted = sorted(int(d) for d in np.unique(domain_ids))
    lookup = {d: i for i, d in enumerate(ids_sorted)}
    domain_index = np.asarray([lookup[int(d)] for d in domain_ids], dtype=np.int64)
    return FlatData(windows, labels, domain_ids, domain_index, ids_sorted)


_FLAT_CACHE: dict[tuple, FlatData] = {}


def load_flat(data_root, installation, speeds, max_segments_per_file=160) -> FlatData:
    """All query windows of the given speeds; reserved healthy reference windows are excluded."""
    key = (os.path.abspath(data_root), installation, tuple(speeds), max_segments_per_file)
    if key not in _FLAT_CACHE:
        xs, ys, doms = [], [], []
        for label, cls_name in enumerate(CW.CLASSES):
            for speed in speeds:
                segments = read_segments(find_mat(data_root, cls_name, installation, speed),
                                         max_segments_per_file)
                domain = CW.domain_id(installation, speed)
                if label == HEALTHY_LABEL:
                    segments = segments[reference_partition(len(segments), domain)[1]]
                xs.append(segments)
                ys.append(np.full(len(segments), label, dtype=np.int64))
                doms.append(np.full(len(segments), domain, dtype=np.int64))
        _FLAT_CACHE[key] = flatten(np.concatenate(xs), np.concatenate(ys), np.concatenate(doms))
    return _FLAT_CACHE[key]


class SegmentDataset(Dataset):
    """(window, label, domain index) triples; `scale` gives one divisor per window or None for z-scoring."""

    def __init__(self, data: FlatData, scale=None) -> None:
        self.data = data
        self.scale = scale

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int):
        seg = self.data.x[idx].copy()
        if self.scale is None:
            seg = (seg - seg.mean()) / (seg.std() + 1e-6)
        else:
            seg = (seg - seg.mean()) / float(self.scale[idx])
        return (torch.from_numpy(seg).float().unsqueeze(0),
                torch.tensor(int(self.data.y[idx]), dtype=torch.long),
                torch.tensor(int(self.data.domain_index[idx]), dtype=torch.long))


class DomainBalancedBatchSampler(Sampler[list[int]]):
    """Each batch contains an equal number of windows from every source domain."""

    def __init__(self, domain_index: np.ndarray, batch_size: int, seed: int = 0) -> None:
        self.groups = [np.flatnonzero(domain_index == d) for d in range(int(domain_index.max()) + 1)]
        self.groups = [g for g in self.groups if len(g)]
        if batch_size < len(self.groups) or batch_size % len(self.groups):
            raise ValueError("batch_size must be divisible by the number of source domains")
        self.per_domain = batch_size // len(self.groups)
        self.n_batches = min(len(g) for g in self.groups) // self.per_domain
        if not self.n_batches:
            raise ValueError("Not enough samples for one domain-balanced batch")
        self.seed = seed
        self.epoch = 0

    def __len__(self) -> int:
        return self.n_batches

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        perms = [rng.permutation(g) for g in self.groups]
        for b in range(self.n_batches):
            batch: list[int] = []
            for p in perms:
                batch.extend(int(i) for i in p[b * self.per_domain:(b + 1) * self.per_domain])
            yield batch


def source_loader(data: FlatData, batch_size: int, seed: int, scale=None) -> DataLoader:
    sampler = DomainBalancedBatchSampler(data.domain_index, batch_size, seed=seed)
    return DataLoader(SegmentDataset(data, scale), batch_sampler=sampler)


def plain_loader(data: FlatData, batch_size: int, scale=None) -> DataLoader:
    return DataLoader(SegmentDataset(data, scale), batch_size=batch_size, shuffle=False)
