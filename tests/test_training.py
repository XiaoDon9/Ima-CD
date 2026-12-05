import io
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest

import numpy as np
import scipy.io as sio
import torch

from imacd import Experiment, config, evaluate, train
from imacd.training import load_model
import baselines
from baselines.evaluation import load_model as load_alignment
import power_split
from power_split import baselines as power_baselines
from experiments.noise import evaluate as evaluate_frozen, load_evaluation_data

torch.set_num_threads(2)
SMALL = dict(epochs=1, embed_dim=8, backbone_channels=8, max_segments_per_file=5, mine_hidden=8, device="cpu")


def make_wt(root):
    rng = np.random.default_rng(7)
    for cls in config.CLASSES:
        directory = root / cls / "1"
        directory.mkdir(parents=True)
        for speed in (20, 25, 30, 35, 40, 45, 50, 55):
            signal = rng.normal(size=5 * 4096).astype(np.float32)
            sio.savemat(directory / f"t_1_{speed}.MAT", {"Data": np.column_stack([np.zeros_like(signal), signal])})


def make_power(root):
    rng = np.random.default_rng(8)
    (root / "npz").mkdir(parents=True)
    for cls in power_split.config.CLASSES:
        for speed in (1000, 3000, 6000, 8000):
            np.savez(root / "npz" / f"{cls}__{speed}r_200Nm__S4_Z.npz",
                     vib=rng.normal(size=5 * 4096).astype(np.float32))


def small_alignment(cfg):
    cfg.epochs, cfg.max_segments_per_file, cfg.embed_dim, cfg.backbone_channels, cfg.disc_hidden = 1, 5, 8, 8, 8
    return cfg


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        make_wt(cls.root / "wt")
        make_power(cls.root / "power")

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_wt_paired_roundtrips_match_frozen_evaluation(self):
        data = load_evaluation_data("wt1", self.root / "wt")
        for model_type, mapping, variant in (("imacd", "linear", "full"), ("imacd", "linear", "no_both"),
                                             ("imacd", "fixed", "no_alignment"), ("imacd", "mlp", "full"),
                                             ("query", "linear", "full"), ("siamese", "linear", "full")):
            with self.subTest(model_type=model_type, mapping=mapping, variant=variant):
                norm = "healthy" if model_type == "imacd" else "window"
                cfg = Experiment(data_root=str(self.root / "wt"), model_type=model_type, mapping=mapping,
                                 variant=variant, input_normalization=norm, **SMALL)
                with redirect_stdout(io.StringIO()):
                    result = train(cfg, self.root / "paired")
                checkpoint = self.root / "paired" / cfg.name / "best.pt"
                self.assertEqual(evaluate(checkpoint), result["test"])
                self.assertEqual(result["test"]["n"], 4 * 3 + 4 * 5 * 3)
                name = "imacd_mlp" if mapping == "mlp" else "imacd" if model_type == "imacd" else (
                    "cnn" if model_type == "query" else model_type)
                frozen = evaluate_frozen(load_model(checkpoint)[0], data, "wt1", name, cfg.seed, "cpu")
                self.assertEqual(frozen["predictions"], result["test"]["predictions"])
                with self.assertRaises(FileExistsError):
                    train(cfg, self.root / "paired")

    def test_wt_alignment_speed_subsets(self):
        for method, speeds in (("dann", (20, 25, 30, 35)), ("coral", (20, 25, 30)), ("msdal", (35,))):
            with self.subTest(method=method, speeds=speeds):
                cfg = small_alignment(baselines.default_config(method, data_root=self.root / "wt", device="cpu",
                                                               train_speeds=speeds))
                if len(speeds) == 1:
                    cfg.batch_size = 16
                with redirect_stdout(io.StringIO()):
                    checkpoint = baselines.train(cfg, self.root / "alignment")
                metrics = baselines.evaluate(checkpoint)
                self.assertEqual(metrics["n"], 72)
                self.assertEqual(torch.load(checkpoint)["n_domains"], len(speeds))
                frozen = evaluate_frozen(load_alignment(checkpoint)[0], load_evaluation_data("wt1", self.root / "wt"),
                                         "wt1", method, cfg.seed, "cpu")
                self.assertEqual(frozen["predictions"], metrics["predictions"])

    def test_power_split_roundtrips(self):
        data = load_evaluation_data("power", self.root / "power")
        for mapping, model_type in (("mlp", "imacd"), ("linear", "concat")):
            cfg = power_split.PowerExperiment(data_root=str(self.root / "power"), mapping=mapping,
                                              model_type=model_type, **SMALL)
            with redirect_stdout(io.StringIO()):
                result = power_split.train(cfg, self.root / "power_runs")
            checkpoint = self.root / "power_runs" / cfg.name / "best.pt"
            self.assertEqual(power_split.evaluate(checkpoint), result["test"])
            frozen = evaluate_frozen(power_split.training.load_model(checkpoint)[0], data, "power",
                                     "imacd_mlp" if mapping == "mlp" else model_type, cfg.seed, "cpu")
            self.assertEqual(frozen["predictions"], result["test"]["predictions"])
        cfg = small_alignment(power_baselines.default_config("dann", data_root=self.root / "power", device="cpu"))
        cfg.batch_size = 16
        with redirect_stdout(io.StringIO()):
            checkpoint = power_baselines.train(cfg, self.root / "power_runs")
        metrics = power_baselines.evaluate(checkpoint)
        frozen = evaluate_frozen(power_baselines.load_model(checkpoint)[0], data, "power", "dann", cfg.seed, "cpu")
        self.assertEqual(frozen["predictions"], metrics["predictions"])

    def test_reject_missing_data(self):
        cfg = Experiment(data_root=str(self.root / "missing"), **SMALL)
        with self.assertRaises(FileNotFoundError):
            train(cfg, self.root / "missing-output")
        self.assertFalse((self.root / "missing-output").exists())
