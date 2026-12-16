from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F


class GlobalAnchoredResidualFusion(nn.Module):
    """Fuse anatomy as a small complementary residual on top of global identity.

    The global descriptor is the anchor. Anatomy is projected to the global
    dimensionality, orthogonalized against the normalized global descriptor, and
    then injected with a small reliability-conditioned scalar gate. The training
    branch detaches the global anchor so fused losses cannot perturb the global
    backbone through this path.
    """
    def __init__(self, part_dim: int = 512, global_dim: int = 2048,
                 alpha_max: float = 0.5, init_logit: float = -4.0, eps: float = 1e-6,
                 detach_anatomy_for_train: bool = False, orthogonalize: bool = True):
        super().__init__()
        self.residual_proj = nn.Linear(part_dim, global_dim, bias=False)
        self.gate = nn.Linear(2, 1, bias=True)
        self.alpha_max = float(alpha_max)
        self.eps = float(eps)
        self.detach_anatomy_for_train = bool(detach_anatomy_for_train)
        self.orthogonalize = bool(orthogonalize)
        nn.init.normal_(self.residual_proj.weight, std=0.001)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, float(init_logit))

    def forward(self, global_feature: torch.Tensor, anatomy_feature: torch.Tensor,
                validity: torch.Tensor, confidence: torch.Tensor):
        ghat = F.normalize(global_feature, dim=1, eps=self.eps)
        residual = self.residual_proj(anatomy_feature)
        anatomy_train = anatomy_feature.detach() if self.detach_anatomy_for_train else anatomy_feature
        residual_train = self.residual_proj(anatomy_train)
        g_anchor = ghat.detach()
        if self.orthogonalize:
            dot = (residual * g_anchor).sum(dim=1, keepdim=True)
            residual_orth = residual - dot * g_anchor
            dot_train = (residual_train * g_anchor).sum(dim=1, keepdim=True)
            residual_orth_train = residual_train - dot_train * g_anchor
        else:
            # Matched scientific control: do not remove the global-parallel
            # component; leave all parameters, losses and gates unchanged.
            residual_orth = residual
            residual_orth_train = residual_train
        any_valid = validity.bool().any(dim=1, keepdim=True)
        residual_orth = torch.where(any_valid, residual_orth, torch.zeros_like(residual_orth))
        residual_orth_train = torch.where(any_valid, residual_orth_train, torch.zeros_like(residual_orth_train))
        residual_unit = F.normalize(residual_orth, dim=1, eps=self.eps)
        residual_unit_train = F.normalize(residual_orth_train, dim=1, eps=self.eps)

        valid_f = validity.float()
        count = valid_f.sum(dim=1, keepdim=True)
        coverage = count / max(validity.shape[1], 1)
        conf_sum = (confidence.float() * valid_f).sum(dim=1, keepdim=True)
        conf_mean = torch.where(count > 0, conf_sum / count.clamp_min(self.eps), torch.zeros_like(conf_sum))
        gate_in = torch.cat([coverage, conf_mean], dim=1).to(global_feature.dtype)
        fixed = getattr(self, "fixed_alpha", None)
        if fixed is None:
            alpha = self.alpha_max * torch.sigmoid(self.gate(gate_in))
        else:
            if not 0.0 <= fixed <= self.alpha_max:
                raise ValueError("Fixed alpha outside configured bounds")
            alpha = torch.full_like(gate_in[:, :1], fixed)
        alpha = alpha * any_valid.to(alpha.dtype)

        fused_pre = ghat + alpha * residual_unit
        fused = F.normalize(fused_pre, dim=1, eps=self.eps)
        fused_pre_train = ghat.detach() + alpha * residual_unit_train
        fused_train = F.normalize(fused_pre_train, dim=1, eps=self.eps)
        return {
            'global_norm': ghat,
            'residual_raw': residual,
            'residual_orth': residual_orth,
            'residual_unit': residual_unit,
            'residual_orth_train': residual_orth_train,
            'residual_unit_train': residual_unit_train,
            'alpha': alpha,
            'fused_pre': fused_pre,
            'fused': fused,
            'fused_pre_train': fused_pre_train,
            'fused_train': fused_train,
        }
