from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F


class GlobalConditionedTokenRefiner(nn.Module):
    """Refine local anatomical tokens using detached global identity context.

    Context can only *modulate* local channels; it is never added as an
    appearance vector. Hence a missing/zero local token cannot be replaced by a
    copied global descriptor. The global feature is detached before projection
    so anatomy losses cannot perturb the BOTREF global backbone through this
    context path.
    """
    def __init__(self, local_dim: int = 512, global_dim: int = 2048, eps: float = 1e-6):
        super().__init__()
        self.context_proj = nn.Linear(global_dim, local_dim, bias=False)
        self.context_norm = nn.LayerNorm(local_dim)
        self.local_norm = nn.LayerNorm(local_dim)
        self.interaction = nn.Linear(local_dim, local_dim, bias=True)
        self.reliability_scale = nn.Parameter(torch.zeros(local_dim))
        self.eps = float(eps)
        # Identity initialization: A1-R3 starts exactly from the A1-R2 local
        # representation and learns context modulation gradually.
        nn.init.zeros_(self.interaction.weight)
        nn.init.zeros_(self.interaction.bias)

    def forward(self, local_tokens: torch.Tensor, global_feature: torch.Tensor,
                confidence: torch.Tensor, validity: torch.Tensor):
        context = self.context_norm(self.context_proj(global_feature.detach()))
        local_n = self.local_norm(local_tokens)
        interaction = local_n * context.unsqueeze(1)
        log_conf = torch.log(confidence.float().clamp_min(self.eps)).to(local_tokens.dtype)
        raw = self.interaction(interaction)
        raw = raw + log_conf.unsqueeze(-1) * self.reliability_scale.view(1, 1, -1)
        modulation = torch.tanh(raw)
        refined = local_tokens * (1.0 + modulation)
        refined = refined * validity.unsqueeze(-1).to(refined.dtype)
        modulation = modulation * validity.unsqueeze(-1).to(modulation.dtype)
        return refined, context, modulation


class GlobalConditionedAggregation(nn.Module):
    """Aggregate parts using content, parser reliability, and global compatibility."""
    def __init__(self, dim: int = 512, eps: float = 1e-6,
                 reliability_logit_init: float = -2.0,
                 compatibility_logit_init: float = -2.0):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.score = nn.Linear(dim, 1, bias=False)
        nn.init.zeros_(self.score.weight)
        self.reliability_logit = nn.Parameter(torch.tensor(float(reliability_logit_init)))
        self.compatibility_logit = nn.Parameter(torch.tensor(float(compatibility_logit_init)))
        self.eps = float(eps)

    @property
    def beta(self):
        return F.softplus(self.reliability_logit)

    @property
    def gamma(self):
        return F.softplus(self.compatibility_logit)

    def forward(self, tokens: torch.Tensor, context: torch.Tensor,
                confidence: torch.Tensor, validity: torch.Tensor):
        token_n = self.norm(tokens)
        compat = F.cosine_similarity(token_n.float(), context[:, None, :].float(), dim=-1)
        scores = self.score(token_n).squeeze(-1).float()
        scores = scores + self.gamma.float() * compat
        scores = scores + self.beta.float() * torch.log(confidence.float().clamp_min(self.eps))
        valid = validity.bool()
        masked = scores.masked_fill(~valid, -1e4)
        weights = torch.softmax(masked, dim=-1).to(tokens.dtype)
        any_valid = valid.any(dim=-1, keepdim=True)
        weights = weights * valid.to(weights.dtype)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(self.eps)
        weights = torch.where(any_valid, weights, torch.zeros_like(weights))
        desc = torch.sum(weights.unsqueeze(-1) * tokens, dim=1)
        desc = torch.where(any_valid, desc, torch.zeros_like(desc))
        return desc, weights, compat.to(tokens.dtype)
