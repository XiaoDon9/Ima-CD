"""Training of the source-speed alignment baselines on WT (target data never used)."""
from __future__ import annotations

import os
import types

import torch
import torch.nn.functional as F

from imacd import config as CW
from imacd.utils import save_checkpoint, set_seed
from .data import load_flat, plain_loader, source_loader
from .losses import binary_domain_loss, classifier_discrepancy, pairwise_coral_loss, ramp_lambda
from .models import METHODS, build_model


@torch.no_grad()
def validate(model, loader, device) -> float:
    model.eval()
    correct = total = 0
    for x, y, _ in loader:
        pred = model(x.to(device))["logits"].argmax(dim=1)
        correct += int((pred == y.to(device)).sum().item())
        total += int(y.numel())
    return correct / max(total, 1)


def alignment_loss(model, cfg, feat, y, d, lambd, n_domains):
    """Classification plus the method's alignment term; one source speed gives classification only."""
    if n_domains == 1:
        return F.cross_entropy(model.classify(feat), y)
    if cfg.method == "dann":
        return F.cross_entropy(model.classify(feat), y) + cfg.lambda_dann * F.cross_entropy(
            model.domain_logits(feat, lambd), d)
    if cfg.method == "coral":
        return F.cross_entropy(model.classify(feat), y) + cfg.lambda_coral * lambd * pairwise_coral_loss(feat, d)
    per_source = []
    for k in range(model.n_domains):
        mask = d == k
        if not bool(mask.any()):
            continue
        own = feat[mask]
        cls_k = F.cross_entropy(model.classify_with(own, k), y[mask])
        other = feat[~mask]
        if other.size(0) > 0:
            adv_k = 0.5 * (binary_domain_loss(model.domain_logits(own, k, lambd), False)
                           + binary_domain_loss(model.domain_logits(other, k, lambd), True))
        else:
            adv_k = feat.new_zeros(())
        per_source.append(cls_k + cfg.lambda_msdal_adv * adv_k)
    aggregate = torch.stack(per_source).mean()
    return aggregate + cfg.lambda_msdal_disc * lambd * classifier_discrepancy(model.all_logits(feat))


def fit_alignment(model, train_loader, val_loader, cfg, ckpt_path, device, n_domains, *,
                  scheduler=None, latest_on_tie=False):
    """Epoch loop shared with the power-split baselines; saves the selected epoch to ckpt_path."""
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    lr_scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=cfg.min_lr)
                    if scheduler == "cosine" else None)
    total_steps = max(cfg.epochs * len(train_loader), 1)
    best_val, step = -1.0, 0
    for epoch in range(cfg.epochs):
        model.train()
        for x, y, d in train_loader:
            x, y, d = x.to(device), y.to(device), d.to(device)
            lambd = ramp_lambda(step / total_steps, cfg.ramp_gamma)
            loss = alignment_loss(model, cfg, model.features(x), y, d, lambd, n_domains)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            step += 1
        if lr_scheduler is not None:
            lr_scheduler.step()
        val_acc = validate(model, val_loader, device)
        print(f"[{os.path.basename(os.path.dirname(ckpt_path))}] epoch {epoch + 1}/{cfg.epochs} "
              f"loss={float(loss):.4f} val_acc={val_acc:.4f}", flush=True)
        if val_acc > best_val or (latest_on_tie and val_acc == best_val):
            best_val = val_acc
            save_checkpoint(dict(model_state_dict=model.state_dict(), cfg=vars(cfg), epoch=epoch + 1,
                                 val_acc=best_val, n_domains=n_domains), ckpt_path)
    return best_val


def run_name(cfg) -> str:
    speeds = "" if tuple(cfg.train_speeds) == CW.TRAIN_SPEEDS else "_s" + "-".join(map(str, cfg.train_speeds))
    return f"{cfg.method}_i{cfg.installation}{speeds}_seed{cfg.seed}"


def train(cfg: types.SimpleNamespace, output_dir) -> str:
    """Train one WT baseline: Adam at a constant learning rate, earliest best validation epoch."""
    cfg = types.SimpleNamespace(**vars(cfg))
    if cfg.method not in METHODS:
        raise ValueError("Unknown baseline method")
    device = torch.device(cfg.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; select device='cpu' explicitly")
    run_dir = os.path.join(output_dir, run_name(cfg))
    if os.path.exists(run_dir):
        raise FileExistsError(f"Run directory already exists: {run_dir}")
    set_seed(cfg.seed)
    source = load_flat(cfg.data_root, cfg.installation, cfg.train_speeds, cfg.max_segments_per_file)
    train_loader = source_loader(source, cfg.batch_size, cfg.seed)
    val_loader = plain_loader(load_flat(cfg.data_root, cfg.installation, CW.VAL_SPEEDS,
                                        cfg.max_segments_per_file), cfg.batch_size)
    model = build_model(cfg.method, CW.NUM_CLASSES, cfg.embed_dim, cfg.backbone_channels,
                        cfg.disc_hidden, source.n_domains).to(device)
    os.makedirs(run_dir)
    ckpt_path = os.path.join(run_dir, "best.pt")
    fit_alignment(model, train_loader, val_loader, cfg, ckpt_path, device, source.n_domains)
    return ckpt_path


def default_config(method="dann", *, installation=1, data_root=None, seed=42, device="cuda",
                   train_speeds=CW.TRAIN_SPEEDS):
    """WT baseline settings; with three source speeds the batch holds 21 windows per speed."""
    if method not in METHODS:
        raise ValueError("Unknown baseline method")
    if installation not in (1, 2):
        raise ValueError("installation must be 1 or 2")
    train_speeds = tuple(sorted(int(s) for s in train_speeds))
    if not train_speeds or not set(train_speeds) <= set(CW.TRAIN_SPEEDS):
        raise ValueError(f"train_speeds must be a nonempty subset of {CW.TRAIN_SPEEDS}")
    return types.SimpleNamespace(
        method=method, installation=installation, data_root=str(data_root or CW.DATA_ROOT),
        train_speeds=train_speeds, max_segments_per_file=160, epochs=10,
        batch_size=(64 // len(train_speeds)) * len(train_speeds),
        embed_dim=256, backbone_channels=64, disc_hidden=256, lr=0.001, min_lr=1e-5,
        weight_decay=1e-4, grad_clip=5.0, ramp_gamma=10.0, lambda_dann=1.0, lambda_coral=1e5,
        lambda_msdal_adv=1.0, lambda_msdal_disc=1.0, device=device, seed=seed)
