from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F


class ReliabilityAwareAggregation(nn.Module):
    def __init__(self, dim: int = 512, eps: float = 1e-6, reliability_logit_init: float = -2.0):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.score = nn.Linear(dim, 1, bias=False)
        nn.init.zeros_(self.score.weight)
        self.reliability_logit = nn.Parameter(torch.tensor(float(reliability_logit_init)))
        self.eps = eps

    @property
    def beta(self):
        return F.softplus(self.reliability_logit)

    def forward(self, tokens: torch.Tensor, confidence: torch.Tensor, validity: torch.Tensor):
        scores = self.score(self.norm(tokens)).squeeze(-1)
        scores = scores + self.beta * torch.log(confidence.float().clamp_min(self.eps))
        valid = validity.bool()
        masked = scores.masked_fill(~valid, -1e4)
        weights = torch.softmax(masked.float(), dim=-1).to(tokens.dtype)
        any_valid = valid.any(dim=-1, keepdim=True)
        weights = weights * valid.to(weights.dtype)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(self.eps)
        weights = torch.where(any_valid, weights, torch.zeros_like(weights))
        desc = torch.sum(weights.unsqueeze(-1) * tokens, dim=1)
        desc = torch.where(any_valid, desc, torch.zeros_like(desc))
        return desc, weights
