"""Parameter counts and analytical inference cost (Table 2).

One MAC is one multiply-accumulate of a Conv1d, Linear or fault-map matrix product for
an uncached episode of three reference windows and one query; normalization,
activation, pooling, averaging and cosine scores are excluded.
"""
from __future__ import annotations

import torch
from torch import nn

from imacd.model import ImaCD
from power_split.model import PowerImaCD


def parameters(module):
    return sum(p.numel() for p in module.parameters())


def forward_macs(module, *inputs):
    total = 0

    def count(layer, args, output):
        nonlocal total
        if isinstance(layer, nn.Conv1d):
            total += output.numel() * layer.in_channels // layer.groups * layer.kernel_size[0]
        elif isinstance(layer, nn.Linear):
            total += output.numel() * layer.in_features

    handles = [layer.register_forward_hook(count) for layer in module.modules()
               if isinstance(layer, (nn.Conv1d, nn.Linear))]
    try:
        with torch.no_grad():
            module(*inputs)
    finally:
        for handle in handles:
            handle.remove()
    return total


def main():
    critic = parameters(nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(),
                                      nn.Linear(256, 1)))
    reference, query = torch.zeros(1, 3, 4096), torch.zeros(1, 1, 4096)
    print("Task         Maps    Enc.  Map params  Deploy params  Train params  MACs (M)  Encoder params  Encoder MACs (M)")
    for task, classes, build, copies in (("WT", 5, lambda m: ImaCD(5, mapping=m), 2),
                                         ("Power-split", 4, lambda m: PowerImaCD(4, mapping=m), 1)):
        for mapping in ("linear", "mlp"):
            model = build(mapping).eval()
            maps = parameters(model.fault_maps if hasattr(model, "fault_maps") else
                              model.mapping_nets) if mapping == "mlp" else (classes - 1) * 256 ** 2
            macs = forward_macs(model, reference, query)
            if mapping == "linear":  # einsum maps are not nn.Linear modules
                macs += (classes - 1) * 256 ** 2
            deployed = parameters(model)
            print(f"{task:12} {mapping:7} {copies:4}  {maps:10,}  {deployed:13,}  {deployed + critic:12,}  "
                  f"{macs / 1e6:8.3f}  {parameters(model.query_encoder):14,}  "
                  f"{forward_macs(model.query_encoder, query) / 1e6:16.3f}")


if __name__ == "__main__":
    main()
