"""WT planetary-gearbox data: MAT reading, windowing and paired loaders.

Layout: <data_root>/<class>/<installation>/*_<speed>.MAT; vibration is the second
column of `Data`. Each recording contributes its first 160 nonoverlapping
4096-sample windows.
"""
from __future__ import annotations

from functools import lru_cache
import glob
import os
import warnings

import numpy as np
import scipy.io as sio
from torch.utils.data import DataLoader

from . import config as CW
from .pairing import PairDataset, QueryDataset, SplitData, separate_references

VIB_COL = 1


def find_mat(data_root: str, cls_name: str, installation: int, speed: int) -> str:
    directory = os.path.join(data_root, cls_name, str(installation))
    for pattern in (f"*_{speed}.MAT", f"*_{speed}.mat"):
        files = sorted(glob.glob(os.path.join(directory, pattern)))
        if files:
            return files[0]
    raise FileNotFoundError(
        f"No MAT file for class={cls_name!r} installation={installation} speed={speed} under {directory}")


@lru_cache(maxsize=96)
def read_segments(path: str, max_segments_per_file: int) -> np.ndarray:
    # Some files repeat metadata variables, which only triggers a harmless scipy warning.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = np.asarray(sio.loadmat(path, squeeze_me=True, variable_names=["Data"])["Data"])
    signal = raw[:, VIB_COL].astype(np.float32)[: max_segments_per_file * CW.SEG_LEN]
    n = (len(signal) // CW.SEG_LEN) * CW.SEG_LEN
    return signal[:n].reshape(-1, CW.SEG_LEN).copy()


def load_split(data_root: str, installation: int, speeds, max_segments_per_file: int) -> SplitData:
    """All windows of the given speeds, with the reserved healthy reference pool separated."""
    class_segments, class_domain = {}, {}
    for label, cls_name in enumerate(CW.CLASSES):
        parts, domains = [], []
        for speed in speeds:
            segments = read_segments(find_mat(data_root, cls_name, installation, speed),
                                     max_segments_per_file)
            parts.append(segments)
            domains.append(np.full(len(segments), CW.domain_id(installation, speed), dtype=np.int64))
        class_segments[label] = np.concatenate(parts, axis=0)
        class_domain[label] = np.concatenate(domains, axis=0)
    return separate_references(SplitData(class_segments[0], class_segments,
                                         class_domain[0], class_domain))


def build_train_val_loaders(data_root, installation, train_speeds, val_speeds=CW.VAL_SPEEDS, *,
                            normalization="healthy", batch_size=64, max_segments_per_file=160,
                            seed=42, num_classes=CW.NUM_CLASSES):
    train_data = load_split(data_root, installation, train_speeds, max_segments_per_file)
    val_data = load_split(data_root, installation, val_speeds, max_segments_per_file)
    episodes = max(1000, max(len(v) for v in train_data.class_segments.values()) * num_classes)
    train_set = PairDataset(train_data, n_samples=episodes, normalization=normalization, seed=seed)
    val_set = QueryDataset(val_data, normalization=normalization, seed=seed + 1)
    return (DataLoader(train_set, batch_size=batch_size, shuffle=True, drop_last=True),
            DataLoader(val_set, batch_size=batch_size, shuffle=False))


def build_test_loader(data_root, installation, test_speeds=CW.TEST_SPEEDS, *, normalization="healthy",
                      batch_size=64, max_segments_per_file=160, seed=42):
    test_data = load_split(data_root, installation, test_speeds, max_segments_per_file)
    return DataLoader(QueryDataset(test_data, normalization=normalization, seed=seed),
                      batch_size=batch_size, shuffle=False)
