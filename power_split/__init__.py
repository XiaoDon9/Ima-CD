"""Three-branch power-split gearbox: Ima-CD, paired controls and alignment baselines."""

from .config import PowerExperiment
from .training import evaluate, train

__all__ = ["PowerExperiment", "train", "evaluate"]
