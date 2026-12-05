"""Query-only and healthy-reference fusion controls for the paired protocol."""
import torch
import torch.nn.functional as F
from torch import nn

from imacd.backbone import ConvEncoder1D
from imacd.model import mean_normal_embedding


class PairedClassifier(nn.Module):
    """CNN ('query'), R-Concat ('concat') or Siamese ('siamese') on one shared encoder."""

    def __init__(self, method, num_classes=5, embed_dim=256, channels=64, encoder_norm="batch"):
        super().__init__()
        if method not in ("query", "concat", "siamese"):
            raise ValueError(f"Unknown paired baseline: {method}")
        self.method = method
        self.encoder = ConvEncoder1D(embed_dim, channels, encoder_norm)
        if method == "query":
            self.classifier = nn.Linear(embed_dim, num_classes)
        else:
            width = embed_dim * 2 if method == "concat" else embed_dim
            self.classifier = nn.Sequential(nn.Linear(width, embed_dim), nn.ReLU(inplace=True),
                                            nn.Linear(embed_dim, num_classes))

    def forward(self, normal, query):
        if self.method == "query":
            z_q = F.normalize(self.encoder(query), dim=-1)
            return {"z_q": z_q, "logits": self.classifier(z_q)}
        # References are encoded first, which fixes the BatchNorm running-statistics order.
        reference = F.normalize(mean_normal_embedding(self.encoder, normal), dim=-1)
        z_q = F.normalize(self.encoder(query), dim=-1)
        features = (torch.cat([reference, z_q], dim=-1) if self.method == "concat"
                    else (reference - z_q).abs())
        return {"z_q": z_q, "logits": self.classifier(features)}
