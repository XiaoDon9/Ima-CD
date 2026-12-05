"""Source-speed alignment baselines: DANN, Deep CORAL and MSDAL."""

from .training import default_config, train
from .evaluation import evaluate

__all__ = ["default_config", "train", "evaluate"]
