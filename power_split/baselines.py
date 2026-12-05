"""Power-split DANN, CORAL and MSDAL: speed-wise healthy-pool scaling, Adam 3e-4 with cosine decay."""
from __future__ import annotations

import os
import types

import torch

from baselines.data import plain_loader, source_loader
from baselines.evaluation import predict
from baselines.models import METHODS, build_model
from baselines.training import fit_alignment
from imacd.utils import load_checkpoint, set_seed
from . import config as PC
from .data import load_flat


def default_config(method="dann", *, data_root=None, seed=42, device="cuda", train_speeds=PC.TRAIN_SPEEDS):
    if method not in METHODS:
        raise ValueError("Unknown baseline method")
    train_speeds = tuple(sorted(int(s) for s in train_speeds))
    if not train_speeds or not set(train_speeds) <= set(PC.TRAIN_SPEEDS):
        raise ValueError(f"train_speeds must be a nonempty subset of {PC.TRAIN_SPEEDS}")
    return types.SimpleNamespace(
        method=method, data_root=str(data_root or PC.DATA_ROOT), train_speeds=train_speeds,
        max_segments_per_file=160, epochs=10, batch_size=(64 // len(train_speeds)) * len(train_speeds),
        embed_dim=256, backbone_channels=64, disc_hidden=256, lr=3e-4, min_lr=1e-5,
        weight_decay=1e-4, grad_clip=5.0, ramp_gamma=10.0, lambda_dann=1.0, lambda_coral=1e5,
        lambda_msdal_adv=1.0, lambda_msdal_disc=1.0, device=device, seed=seed)


def _model(cfg, n_domains):
    return build_model(cfg.method, PC.NUM_CLASSES, cfg.embed_dim, cfg.backbone_channels, cfg.disc_hidden,
                       n_domains, encoder_norm="group")


def run_name(cfg) -> str:
    speeds = "" if tuple(cfg.train_speeds) == PC.TRAIN_SPEEDS else "_s" + "-".join(map(str, cfg.train_speeds))
    return f"{cfg.method}{speeds}_seed{cfg.seed}"


def train(cfg, output_dir) -> str:
    cfg = types.SimpleNamespace(**vars(cfg))
    device = torch.device(cfg.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; select device='cpu' explicitly")
    run_dir = os.path.join(output_dir, run_name(cfg))
    if os.path.exists(run_dir):
        raise FileExistsError(f"Run directory already exists: {run_dir}")
    set_seed(cfg.seed)
    source, source_scale = load_flat(cfg.data_root, cfg.train_speeds, cfg.max_segments_per_file)
    train_loader = source_loader(source, cfg.batch_size, cfg.seed, source_scale)
    val_data, val_scale = load_flat(cfg.data_root, PC.VAL_SPEEDS, cfg.max_segments_per_file)
    val_loader = plain_loader(val_data, cfg.batch_size, val_scale)
    model = _model(cfg, source.n_domains).to(device)
    os.makedirs(run_dir)
    ckpt_path = os.path.join(run_dir, "best.pt")
    fit_alignment(model, train_loader, val_loader, cfg, ckpt_path, device, source.n_domains,
                  scheduler="cosine", latest_on_tie=True)
    return ckpt_path


def load_model(checkpoint, device="cpu"):
    state = load_checkpoint(checkpoint, device)
    cfg = types.SimpleNamespace(**state["cfg"])
    model = _model(cfg, state["n_domains"]).to(device)
    model.load_state_dict(state["model_state_dict"], strict=True)
    return model.eval(), cfg


def evaluate(checkpoint, *, data_root=None, device="cpu"):
    model, cfg = load_model(checkpoint, device)
    data, scale = load_flat(data_root or cfg.data_root, PC.TEST_SPEEDS, cfg.max_segments_per_file)
    return predict(model, plain_loader(data, cfg.batch_size, scale), device, PC.NUM_CLASSES)
