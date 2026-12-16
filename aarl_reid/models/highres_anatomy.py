from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F


class HighResolutionAnatomyStem(nn.Module):
    """Fuse layer-2 spatial detail with layer-4 semantic context at 32x16."""
    def __init__(self, low_channels=512, context_channels=2048, out_channels=512):
        super().__init__()
        self.lateral = nn.Conv2d(low_channels, out_channels, kernel_size=1, bias=False)
        self.context = nn.Conv2d(context_channels, out_channels, kernel_size=1, bias=False)
        self.norm = nn.BatchNorm2d(out_channels)
        self.act = nn.GELU()

    def forward(self, layer2: torch.Tensor, layer4: torch.Tensor) -> torch.Tensor:
        ctx = F.interpolate(self.context(layer4), size=layer2.shape[-2:], mode='bilinear', align_corners=False)
        return self.act(self.norm(self.lateral(layer2) + ctx))
