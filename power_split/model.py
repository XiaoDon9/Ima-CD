"""Power-split Ima-CD: one shared GroupNorm encoder for references and queries.

Differences from the WT model are kept as recorded for this dataset: MLP hidden
layers use orthogonal gain sqrt(2), and parameters are created in the order of
the original implementation (encoder, maps, then the constant input v).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from imacd.backbone import ConvEncoder1D
from imacd.config import MAPPINGS
from imacd.model import mean_normal_embedding


class PowerImaCD(nn.Module):
    def __init__(self, num_classes=4, embed_dim=256, channels=64, mapping="linear", alignment=True):
        super().__init__()
        if mapping not in MAPPINGS:
            raise ValueError(f"Unknown mapping: {mapping}")
        self.mapping = mapping
        # Without alignment the constant v also replaces the measured healthy anchor.
        self.constant_anchor = mapping == "fixed" and not alignment
        self.normal_encoder = ConvEncoder1D(embed_dim, channels, "group")
        self.query_encoder = self.normal_encoder
        if mapping == "mlp":
            self.mapping_nets = nn.ModuleList()
            for _ in range(num_classes - 1):
                net = nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.ReLU(), nn.Linear(embed_dim, embed_dim))
                nn.init.orthogonal_(net[0].weight, gain=2 ** 0.5)
                nn.init.zeros_(net[0].bias)
                nn.init.orthogonal_(net[2].weight)
                nn.init.zeros_(net[2].bias)
                self.mapping_nets.append(net)
        else:
            n_maps = num_classes if mapping == "all_class" else num_classes - 1
            weights = torch.empty(n_maps, embed_dim, embed_dim)
            for c in range(n_maps):
                nn.init.orthogonal_(weights[c])
            self.label_weights = nn.Parameter(weights)
        if mapping == "fixed":
            self.fixed_seed = nn.Parameter(torch.randn(embed_dim) * 0.02)

    def diversity_parameters(self):
        if self.mapping == "mlp":
            return torch.stack([torch.cat([p.reshape(-1) for p in net.parameters()])
                                for net in self.mapping_nets])
        return self.label_weights

    def forward(self, normal, query):
        z_n = (F.normalize(self.fixed_seed, dim=-1).expand(query.size(0), -1) if self.constant_anchor
               else F.normalize(mean_normal_embedding(self.normal_encoder, normal), dim=-1))
        z_q = F.normalize(self.query_encoder(query), dim=-1)
        candidate_input = (F.normalize(self.fixed_seed, dim=-1).expand(z_n.size(0), -1)
                           if self.mapping == "fixed" and not self.constant_anchor else z_n)
        faults = (torch.stack([net(candidate_input) for net in self.mapping_nets], dim=1)
                  if self.mapping == "mlp" else
                  torch.einsum("bd,cde->bce", candidate_input, self.label_weights))
        anchors = faults if self.mapping == "all_class" else torch.cat([candidate_input.unsqueeze(1), faults], dim=1)
        logits = F.cosine_similarity(anchors, z_q.unsqueeze(1).expand(-1, anchors.size(1), -1), dim=-1)
        return dict(z_n=z_n, z_q=z_q, anchors=anchors, logits=logits)
