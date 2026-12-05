"""WT dataset constants and the Ima-CD experiment configuration."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

DATA_ROOT = os.environ.get("WT_DATA_ROOT", str(Path("data").resolve()))
CLASSES = ["healthy", "broken", "missing_tooth", "root_crack", "wear"]
NUM_CLASSES = len(CLASSES)
SEG_LEN = 4096
TRAIN_SPEEDS = (20, 25, 30, 35)
VAL_SPEEDS = (40,)
TEST_SPEEDS = (45, 50, 55)
SEEDS = tuple(range(42, 52))
VARIANTS = ("full", "no_mi", "no_diversity", "no_both", "no_alignment")
MAPPINGS = ("linear", "mlp", "fixed", "all_class")


def domain_id(installation, speed):
    return installation * 1000 + speed


@dataclass
class Experiment:
    data_root: str = DATA_ROOT
    variant: str = "full"
    mapping: str = "linear"
    model_type: str = "imacd"
    installation: int = 1
    train_speeds: tuple = TRAIN_SPEEDS
    seed: int = 42
    input_normalization: str = "healthy"
    embed_dim: int = 256
    backbone_channels: int = 64
    epochs: int = 10
    batch_size: int = 64
    max_segments_per_file: int = 160
    lr: float = 3e-4
    min_lr: float = 1e-5
    weight_decay: float = 1e-4
    grad_clip: float = 5.0
    temperature: float = 0.2
    mine_hidden: int = 256
    device: str = "cuda"

    def __post_init__(self):
        self.data_root = str(self.data_root)
        self.train_speeds = tuple(sorted(int(s) for s in self.train_speeds))
        if self.variant not in VARIANTS:
            raise ValueError(f"Unknown variant: {self.variant}")
        if self.mapping not in MAPPINGS:
            raise ValueError(f"Unknown mapping: {self.mapping}")
        if self.model_type not in ("imacd", "query", "concat", "siamese"):
            raise ValueError("Unknown model_type")
        if self.model_type != "imacd" and (self.variant != "full" or self.mapping != "linear"):
            raise ValueError("Mapping and objective variants apply only to Ima-CD")
        if self.installation not in (1, 2):
            raise ValueError("installation must be 1 or 2")
        if (not self.train_speeds or len(set(self.train_speeds)) != len(self.train_speeds)
                or not set(self.train_speeds) <= set(TRAIN_SPEEDS)):
            raise ValueError(f"train_speeds must be a nonempty subset of {TRAIN_SPEEDS}")
        if self.input_normalization not in ("healthy", "window"):
            raise ValueError("input_normalization must be healthy or window")
        if min(self.epochs, self.batch_size, self.max_segments_per_file,
               self.embed_dim, self.backbone_channels, self.mine_hidden) <= 0:
            raise ValueError("Model dimensions and training budgets must be positive")
        if not (0 < self.min_lr <= self.lr and self.temperature > 0
                and self.weight_decay >= 0 and self.grad_clip > 0):
            raise ValueError("Invalid optimizer or temperature setting")

    @property
    def alignment_weight(self):
        return 0.5 if self.model_type == "imacd" and self.variant != "no_alignment" else 0.0

    @property
    def mi_weight(self):
        return 0.02 if self.model_type == "imacd" and self.variant not in ("no_mi", "no_both") else 0.0

    @property
    def diversity_weight(self):
        return 5.0 if self.model_type == "imacd" and self.variant not in ("no_diversity", "no_both") else 0.0

    @property
    def name(self):
        speeds = "" if self.train_speeds == TRAIN_SPEEDS else "_s" + "-".join(map(str, self.train_speeds))
        if self.model_type != "imacd":
            return f"{self.model_type}_i{self.installation}{speeds}_seed{self.seed}"
        return f"{self.mapping}_{self.variant}_i{self.installation}{speeds}_seed{self.seed}"
