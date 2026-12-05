"""Training and evaluation of Ima-CD and the paired WT controls (CNN, R-Concat, Siamese)."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .config import Experiment, NUM_CLASSES, TEST_SPEEDS, VAL_SPEEDS
from .data import build_test_loader, build_train_val_loaders
from .losses import MINE, objective
from .model import ImaCD
from .utils import confusion_matrix, load_checkpoint, macro_f1, save_checkpoint, set_seed


def build_model(cfg):
    if cfg.model_type != "imacd":
        from baselines.paired import PairedClassifier
        return PairedClassifier(cfg.model_type, NUM_CLASSES, cfg.embed_dim, cfg.backbone_channels)
    return ImaCD(NUM_CLASSES, cfg.embed_dim, cfg.backbone_channels, cfg.mapping,
                 retain_fixed_reference=bool(cfg.alignment_weight))


def metrics(truth, predicted, num_classes, domains=None):
    truth, predicted = np.asarray(truth), np.asarray(predicted)
    if not len(truth):
        raise ValueError("Cannot evaluate an empty loader")
    cm = confusion_matrix(truth, predicted, num_classes)
    result = dict(accuracy=float((truth == predicted).mean()), macro_f1=macro_f1(cm),
                  confusion=cm.tolist(), n=len(truth),
                  labels=truth.tolist(), predictions=predicted.tolist())
    if domains is not None:
        result["domains"] = np.asarray(domains).tolist()
    return result


@torch.no_grad()
def predict(model, loader, device, num_classes=NUM_CLASSES):
    model.eval()
    truth, predicted = [], []
    for normal, query, labels in loader:
        scores = model(normal.to(device), query.to(device))["logits"]
        truth.extend(labels.tolist())
        predicted.extend(scores.argmax(1).cpu().tolist())
    return metrics(truth, predicted, num_classes, getattr(loader.dataset, "dom", None))


def fit_paired(model, critic, train_loader, val_loader, cfg, path, device, loss_fn, num_classes):
    """Shared epoch loop; the best validation epoch (latest on ties) is saved to best.pt."""
    parameters = list(model.parameters()) + (list(critic.parameters()) if critic is not None else [])
    optimizer = torch.optim.Adam(parameters, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=cfg.min_lr)
    history, best, best_epoch = [], -1.0, None
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        if critic is not None:
            critic.train()
        lr, total = optimizer.param_groups[0]["lr"], 0.0
        for normal, query, labels in train_loader:
            loss = loss_fn(model(normal.to(device), query.to(device)), labels.to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, cfg.grad_clip)
            optimizer.step()
            total += float(loss.detach())
        scheduler.step()
        val = predict(model, val_loader, device, num_classes)
        history.append(dict(epoch=epoch, lr=lr, loss=total / len(train_loader),
                            val_accuracy=val["accuracy"], batches=len(train_loader)))
        print(f"[{path.name}] epoch {epoch}/{cfg.epochs} loss={history[-1]['loss']:.4f} "
              f"val_acc={val['accuracy']:.4f}", flush=True)
        if val["accuracy"] >= best:
            best, best_epoch = val["accuracy"], epoch
            save_checkpoint(dict(model_state_dict=model.state_dict(), cfg=asdict(cfg),
                                 epoch=epoch, val_acc=best), path / "best.pt")
    return history, best, best_epoch


def train(cfg: Experiment, output_dir):
    """Train one configuration and test the selected checkpoint; existing runs are never overwritten."""
    cfg = Experiment(**asdict(cfg))
    device = torch.device(cfg.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; select device='cpu' explicitly")
    path = Path(output_dir) / cfg.name
    if path.exists():
        raise FileExistsError(f"Run directory already exists: {path}")
    set_seed(cfg.seed)
    train_loader, val_loader = build_train_val_loaders(
        cfg.data_root, cfg.installation, cfg.train_speeds, VAL_SPEEDS,
        normalization=cfg.input_normalization, batch_size=cfg.batch_size,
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
    cfg = Experiment(**state["cfg"])
    model = build_model(cfg).to(device)
    model.load_state_dict(state["model_state_dict"], strict=True)
    return model.eval(), cfg


def evaluate(checkpoint, *, data_root=None, device="cpu"):
    """Rebuild the model from its checkpoint and score the 45/50/55 Hz test queries."""
    model, cfg = load_model(checkpoint, device)
    loader = build_test_loader(data_root or cfg.data_root, cfg.installation, TEST_SPEEDS,
                               normalization=cfg.input_normalization, batch_size=cfg.batch_size,
                               max_segments_per_file=cfg.max_segments_per_file, seed=cfg.seed)
    return predict(model, loader, torch.device(device))
