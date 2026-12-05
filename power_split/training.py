"""Training and evaluation of power-split Ima-CD and the paired controls (CNN, R-Concat, Siamese)."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from baselines.paired import PairedClassifier
from imacd.losses import MINE, objective
from imacd.training import fit_paired, predict
from imacd.utils import load_checkpoint, set_seed
from .config import NUM_CLASSES, TEST_SPEEDS, VAL_SPEEDS, PowerExperiment
from .data import build_test_loader, build_train_val_loaders
from .model import PowerImaCD


def build_model(cfg):
    if cfg.model_type != "imacd":
        return PairedClassifier(cfg.model_type, NUM_CLASSES, cfg.embed_dim, cfg.backbone_channels, "group")
    return PowerImaCD(NUM_CLASSES, cfg.embed_dim, cfg.backbone_channels, cfg.mapping,
                      alignment=bool(cfg.alignment_weight))


def train(cfg: PowerExperiment, output_dir):
    """All paired models use healthy-reference scaling, Adam 3e-4 with cosine decay, latest best epoch."""
    cfg = PowerExperiment(**asdict(cfg))
    device = torch.device(cfg.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; select device='cpu' explicitly")
    path = Path(output_dir) / cfg.name
    if path.exists():
        raise FileExistsError(f"Run directory already exists: {path}")
    set_seed(cfg.seed)
    train_loader, val_loader = build_train_val_loaders(
        cfg.data_root, cfg.train_speeds, VAL_SPEEDS, batch_size=cfg.batch_size,
        max_segments_per_file=cfg.max_segments_per_file, seed=cfg.seed)
    model = build_model(cfg).to(device)
    critic = (MINE(cfg.embed_dim, cfg.mine_hidden).to(device)
              if cfg.model_type == "imacd" and cfg.variant != "no_both" else None)

    def loss_fn(output, labels):
        if cfg.model_type != "imacd":
            return F.cross_entropy(output["logits"], labels)
        return objective(output, labels, model.diversity_parameters(), critic,
                         temperature=cfg.temperature, alignment_weight=cfg.alignment_weight,
                         mi_weight=cfg.mi_weight, diversity_weight=cfg.diversity_weight)[0]

    path.mkdir(parents=True)
    history, best, best_epoch = fit_paired(model, critic, train_loader, val_loader, cfg, path,
                                           device, loss_fn, NUM_CLASSES)
    result = dict(cfg=asdict(cfg), best_epoch=best_epoch, best_val_accuracy=best, history=history,
                  test=evaluate(path / "best.pt", device=cfg.device))
    (path / "metrics.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


def load_model(checkpoint, device="cpu"):
    state = load_checkpoint(checkpoint, device)
    cfg = PowerExperiment(**state["cfg"])
    model = build_model(cfg).to(device)
    model.load_state_dict(state["model_state_dict"], strict=True)
    return model.eval(), cfg


def evaluate(checkpoint, *, data_root=None, device="cpu"):
    """Score the 8000 rpm test queries with the checkpoint's own settings."""
    model, cfg = load_model(checkpoint, device)
    loader = build_test_loader(data_root or cfg.data_root, TEST_SPEEDS, batch_size=cfg.batch_size,
                               max_segments_per_file=cfg.max_segments_per_file, seed=cfg.seed)
    return predict(model, loader, torch.device(device), NUM_CLASSES)
