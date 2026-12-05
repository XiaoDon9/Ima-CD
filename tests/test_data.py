import tempfile
from pathlib import Path
import unittest

import numpy as np
import scipy.io as sio
import torch

from imacd.data import read_segments
from imacd.pairing import (PairDataset, QueryDataset, SplitData, normalize_pair,
                           reference_partition, separate_references)
from baselines.data import DomainBalancedBatchSampler
from experiments.noise import EvaluationData, noise_at_zero_db, noise_targets


class DataTests(unittest.TestCase):
    def test_normalizations(self):
        query = np.arange(32, dtype=np.float32) * 4
        refs = [np.arange(32, dtype=np.float32) + i for i in range(3)]
        scaled_q, scaled_refs = normalize_pair(query, refs, "healthy")
        scale = np.concatenate(refs).std() + 1e-6
        np.testing.assert_allclose(scaled_q, (query - query.mean()) / scale)
        np.testing.assert_allclose(scaled_refs[0], (refs[0] - refs[0].mean()) / scale)
        self.assertAlmostEqual(float(normalize_pair(query, refs, "window")[0].std()), 1, places=5)

    def test_disjoint_reference_pool_and_random_replacement(self):
        values = np.stack([np.full(32, i, dtype=np.float32) for i in range(20)])
        domains = np.repeat([1, 2], 10)
        split = separate_references(SplitData(values, {0: values, 1: values + 100}, domains,
                                              {0: domains, 1: domains}))
        self.assertEqual(len(split.healthy_pool), 4)
        self.assertEqual(len(split.class_segments[0]), 16)
        self.assertFalse(set(split.healthy_pool[:, 0]) & set(split.class_segments[0][:, 0]))
        for dataset in (PairDataset(split, 10, normalization="window"), QueryDataset(split, normalization="window")):
            self.assertEqual(dataset[0][0].shape, (3, 32))
        raw = QueryDataset(split, seed=42)
        first = raw[3][0].clone()
        raw[5]
        torch.testing.assert_close(first, raw[3][0])
        np.testing.assert_array_equal(reference_partition(160, 1045)[1], reference_partition(160, 1045)[1])
        broken = SplitData(values[:1], {0: values}, np.array([1]), {0: domains})
        with self.assertRaisesRegex(RuntimeError, "no healthy segments"):
            PairDataset(broken, 10)

    def test_mat_column_and_segment_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "signal.MAT"
            raw = np.column_stack([np.zeros(3 * 4096), np.arange(3 * 4096)])
            sio.savemat(path, {"Data": raw})
            segments = read_segments(str(path), 2)
            self.assertEqual(segments.shape, (2, 4096))
            np.testing.assert_array_equal(segments.ravel(), raw[:8192, 1].astype(np.float32))

    def test_balanced_domain_batches(self):
        domains = np.repeat(np.arange(3), 30)
        for indices in DomainBalancedBatchSampler(domains, batch_size=63, seed=42):
            np.testing.assert_array_equal(np.bincount(domains[indices]), [21, 21, 21])
        with self.assertRaises(ValueError):
            DomainBalancedBatchSampler(domains, batch_size=64)

    def test_noise_realization_and_targets(self):
        wave = np.random.default_rng(0).normal(size=4096).astype(np.float32)
        noise = noise_at_zero_db(wave, 2026, 1045, 0, 7)
        np.testing.assert_array_equal(noise, noise_at_zero_db(wave, 2026, 1045, 0, 7))
        self.assertAlmostEqual(float(np.mean(noise ** 2) / np.mean(wave.astype(np.float64) ** 2)), 1, places=5)
        data = EvaluationData(np.stack([wave, wave]), np.array([0, 1]), np.array([1045, 1045]), np.array([0, 1]),
                              np.stack([wave] * 4), np.full(4, 1045), np.arange(4))
        at_10 = data.noisy(False, 10, 2026) - data.queries
        at_0 = data.noisy(False, 0, 2026) - data.queries
        np.testing.assert_allclose(at_10, at_0 / np.sqrt(10), rtol=1e-4, atol=1e-6)
        self.assertFalse(np.allclose(at_0[0], at_0[1]))
        self.assertEqual(noise_targets("joint", "cnn", "window"), (True, False))
        self.assertEqual(noise_targets("joint", "concat", "window"), (True, True))
        self.assertEqual(noise_targets("joint", "dann", "pool_healthy"), (True, True))
        self.assertEqual(noise_targets("reference", "imacd", "paired_healthy"), (False, True))
