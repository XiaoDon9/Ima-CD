"""Power-split gearbox constants and the experiment configuration."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

from imacd.config import MAPPINGS, VARIANTS

DATA_ROOT = os.environ.get("POWER_SPLIT_DATA_ROOT", str(Path("data_power_split").resolve()))
CLASSES = ["normal", "crack", "pitting", "wear"]
NUM_CLASSES = len(CLASSES)
SEG_LEN = 4096
LOAD_NM = 200
CHANNEL = "S4_Z"
TRAIN_SPEEDS = (1000, 3000)
VAL_SPEEDS = (6000,)
TEST_SPEEDS = (8000,)


def domain_id(speed):
    return LOAD_NM * 10000 + speed


@dataclass
class PowerExperiment:
    data_root: str = DATA_ROOT
    variant: str = "full"
    mapping: str = "linear"
    model_type: str = "imacd"
    train_speeds: tuple = TRAIN_SPEEDS
    seed: int = 42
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
        if self.variant not in VARIANTS or self.mapping not in MAPPINGS:
            raise ValueError("Unknown variant or mapping")
        if self.model_type not in ("imacd", "query", "concat", "siamese"):
            raise ValueError("Unknown model_type")
        if self.model_type != "imacd" and (self.variant != "full" or self.mapping != "linear"):
            raise ValueError("Mapping and objective variants apply only to Ima-CD")
        if (not self.train_speeds or len(set(self.train_speeds)) != len(self.train_speeds)
                or not set(self.train_speeds) <= set(TRAIN_SPEEDS)):
            raise ValueError(f"train_speeds must be a nonempty subset of {TRAIN_SPEEDS}")
        if min(self.epochs, self.batch_size, self.max_segments_per_file, self.embed_dim,
               self.backbone_channels, self.mine_hidden) <= 0 or self.backbone_channels % 8:
            raise ValueError("Positive budgets and GroupNorm-compatible channels are required")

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
            return f"{self.model_type}{speeds}_seed{self.seed}"
        return f"{self.mapping}_{self.variant}{speeds}_seed{self.seed}"
