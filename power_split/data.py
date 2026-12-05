"""Power-split recordings: <data_root>[/npz]/<class>__<rpm>r_200Nm__S4_Z.npz with signal key 'vib'."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader

from baselines.data import flatten
from imacd.pairing import (HEALTHY_LABEL, PairDataset, QueryDataset, SplitData, reference_partition,
                           separate_references)
from . import config as PC


def recording_path(data_root, cls_name, speed) -> Path:
    root = Path(data_root)
    directory = root / "npz" if (root / "npz").is_dir() else root
    path = directory / f"{cls_name}__{speed}r_{PC.LOAD_NM}Nm__{PC.CHANNEL}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"No power-split recording for {cls_name} at {speed} rpm: {path}")
    return path


@lru_cache(maxsize=32)
def read_segments(path: str, max_segments_per_file: int) -> np.ndarray:
    with np.load(path) as recording:
        signal = np.asarray(recording["vib"], dtype=np.float32)[: max_segments_per_file * PC.SEG_LEN]
    n = (len(signal) // PC.SEG_LEN) * PC.SEG_LEN
    return signal[:n].reshape(-1, PC.SEG_LEN)


def windows(data_root, cls_name, speed, max_segments_per_file=160):
    return read_segments(str(recording_path(data_root, cls_name, speed)), max_segments_per_file)


def load_split(data_root, speeds, max_segments_per_file=160) -> SplitData:
    class_segments, class_domain = {}, {}
    for label, cls_name in enumerate(PC.CLASSES):
        parts = [windows(data_root, cls_name, speed, max_segments_per_file) for speed in speeds]
        class_segments[label] = np.concatenate(parts, axis=0)
        class_domain[label] = np.concatenate([np.full(len(p), PC.domain_id(s), dtype=np.int64)
                                              for p, s in zip(parts, speeds)])
    return separate_references(SplitData(class_segments[0], class_segments, class_domain[0], class_domain))


def build_train_val_loaders(data_root, train_speeds, val_speeds=PC.VAL_SPEEDS, *, batch_size=64,
                            max_segments_per_file=160, seed=42):
    train_data = load_split(data_root, train_speeds, max_segments_per_file)
    val_data = load_split(data_root, val_speeds, max_segments_per_file)
    episodes = max(1000, max(len(v) for v in train_data.class_segments.values()) * PC.NUM_CLASSES)
    return (DataLoader(PairDataset(train_data, n_samples=episodes, seed=seed),
                       batch_size=batch_size, shuffle=True, drop_last=True),
            DataLoader(QueryDataset(val_data, seed=seed + 1), batch_size=batch_size, shuffle=False))


def build_test_loader(data_root, test_speeds=PC.TEST_SPEEDS, *, batch_size=64, max_segments_per_file=160, seed=42):
    return DataLoader(QueryDataset(load_split(data_root, test_speeds, max_segments_per_file), seed=seed),
                      batch_size=batch_size, shuffle=False)


def load_flat(data_root, speeds, max_segments_per_file=160):
    """Query windows of the given speeds and, per window, the SD of its speed's reserved healthy pool."""
    pool_std = {}
    for speed in speeds:
        healthy = windows(data_root, PC.CLASSES[0], speed, max_segments_per_file)
        reference_ids, _ = reference_partition(len(healthy), PC.domain_id(speed))
        pool_std[speed] = float(healthy[reference_ids].std() + 1e-6)
    xs, ys, doms, scales = [], [], [], []
    for label, cls_name in enumerate(PC.CLASSES):
        for speed in speeds:
            segments = windows(data_root, cls_name, speed, max_segments_per_file)
            if label == HEALTHY_LABEL:
                segments = segments[reference_partition(len(segments), PC.domain_id(speed))[1]]
            xs.append(segments)
            ys.append(np.full(len(segments), label, dtype=np.int64))
            doms.append(np.full(len(segments), PC.domain_id(speed), dtype=np.int64))
            scales.append(np.full(len(segments), pool_std[speed], dtype=np.float32))
    return flatten(np.concatenate(xs), np.concatenate(ys), np.concatenate(doms)), np.concatenate(scales)
