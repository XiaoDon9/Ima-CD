"""Baseline inference reconstructed from the checkpoint's own settings."""
import types

import torch

from imacd import config as CW
from imacd.training import metrics
from imacd.utils import load_checkpoint
from .data import load_flat, plain_loader
from .models import build_model


@torch.no_grad()
def predict(model, loader, device, num_classes):
    model.eval()
    truth, predicted = [], []
    for x, labels, _ in loader:
        truth.extend(labels.tolist())
        predicted.extend(model(x.to(device))["logits"].argmax(1).cpu().tolist())
    data = loader.dataset.data
    return metrics(truth, predicted, num_classes, data.domain_id)


def load_model(checkpoint, device="cpu"):
    state = load_checkpoint(checkpoint, device)
    cfg = types.SimpleNamespace(**state["cfg"])
    model = build_model(cfg.method, CW.NUM_CLASSES, cfg.embed_dim, cfg.backbone_channels,
                        cfg.disc_hidden, state["n_domains"]).to(device)
    model.load_state_dict(state["model_state_dict"], strict=True)
    return model.eval(), cfg


def evaluate(checkpoint, *, data_root=None, device="cpu"):
    model, cfg = load_model(checkpoint, device)
    data = load_flat(data_root or cfg.data_root, cfg.installation, CW.TEST_SPEEDS, cfg.max_segments_per_file)
    return predict(model, plain_loader(data, cfg.batch_size), device, CW.NUM_CLASSES)
