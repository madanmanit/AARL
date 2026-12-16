from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn import functional as F


class PartwiseComplementaryResidual(nn.Module):
    """Six-part orthogonal residual bank anchored to a frozen global descriptor.

    Every contextual anatomical token is projected independently to global
    dimensionality and orthogonalized against the normalized global anchor.
    Valid parts are weighted by parser confidence, detached relative novelty,
    and learned semantic usefulness. Invalid parts receive exactly zero weight.
    """
    def __init__(self, part_dim: int = 512, global_dim: int = 2048, num_parts: int = 6,
                 alpha_max: float = 0.5, init_logit: float = -2.2,
                 confidence_floor: float = 0.05, novelty_power: float = 1.0,
                 eps: float = 1e-6):
        super().__init__()
        self.num_parts=int(num_parts)
        self.alpha_max=float(alpha_max)
        self.confidence_floor=float(confidence_floor)
        self.novelty_power=float(novelty_power)
        self.eps=float(eps)
        self.projectors=nn.ModuleList([nn.Linear(part_dim,global_dim,bias=False) for _ in range(self.num_parts)])
        for p in self.projectors:
            nn.init.normal_(p.weight,std=.001)
        self.semantic_logits=nn.Parameter(torch.zeros(self.num_parts))
        self.gate=nn.Linear(3,1,bias=True)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias,float(init_logit))

    def forward(self, global_feature: torch.Tensor, tokens: torch.Tensor,
                validity: torch.Tensor, confidence: torch.Tensor):
        if tokens.ndim != 3 or tokens.shape[1] != self.num_parts:
            raise ValueError(f'Expected tokens [B,{self.num_parts},D], got {tuple(tokens.shape)}')
        if validity.shape[:2] != tokens.shape[:2] or confidence.shape[:2] != tokens.shape[:2]:
            raise ValueError('validity/confidence must match token batch and part dimensions')

        ghat=F.normalize(global_feature,dim=1,eps=self.eps)
        g_anchor=ghat.detach()
        projected=torch.stack([self.projectors[r](tokens[:,r]) for r in range(self.num_parts)],dim=1)
        dot=(projected*g_anchor[:,None,:]).sum(-1,keepdim=True)
        orth=projected-dot*g_anchor[:,None,:]
        raw_norm=orth.float().norm(dim=-1)
        valid=validity.bool()
        valid_f=valid.to(raw_norm.dtype)
        any_valid=valid.any(1,keepdim=True)
        count=valid_f.sum(1,keepdim=True)

        # Relative novelty is used only as a detached routing signal so a
        # projector cannot increase its routing weight by scaling its norm.
        mean_norm=(raw_norm*valid_f).sum(1,keepdim=True)/count.clamp_min(1.0)
        novelty=torch.where(valid,raw_norm/(mean_norm+self.eps),torch.zeros_like(raw_norm))
        novelty_det=novelty.detach().clamp_min(self.eps)
        conf=confidence.float().clamp_min(self.confidence_floor)
        scores=(conf.log()+self.novelty_power*novelty_det.log()+self.semantic_logits.float().unsqueeze(0))
        masked=scores.masked_fill(~valid,-1e4)
        weights=torch.softmax(masked,dim=1)*valid_f
        denom=weights.sum(1,keepdim=True)
        weights=torch.where(denom>0,weights/denom.clamp_min(self.eps),torch.zeros_like(weights))
        weights=weights.to(tokens.dtype)

        unit=F.normalize(orth,dim=-1,eps=self.eps)
        residual=(weights.unsqueeze(-1)*unit).sum(1)
        residual_unit=F.normalize(residual,dim=1,eps=self.eps)
        residual_unit=torch.where(any_valid,residual_unit,torch.zeros_like(residual_unit))

        conf_sum=(confidence.float()*valid_f).sum(1,keepdim=True)
        conf_mean=torch.where(count>0,conf_sum/count.clamp_min(1.0),torch.zeros_like(conf_sum))
        novelty_peak=torch.where(any_valid,novelty_det.masked_fill(~valid,0.0).max(1,keepdim=True).values,torch.zeros_like(count))
        coverage=count/max(self.num_parts,1)
        gate_in=torch.cat([coverage,conf_mean,novelty_peak],dim=1).to(global_feature.dtype)
        alpha=self.alpha_max*torch.sigmoid(self.gate(gate_in))
        alpha=alpha*any_valid.to(alpha.dtype)

        fused_pre=ghat+alpha*residual_unit
        fused=F.normalize(fused_pre,dim=1,eps=self.eps)
        return {
            'global_norm':ghat,
            'part_residual_raw':projected,
            'part_residual_orth':orth,
            'part_residual_unit':unit,
            'part_novelty':novelty.to(tokens.dtype),
            'part_weights':weights,
            'semantic_usefulness':torch.softmax(self.semantic_logits.float(),dim=0).to(tokens.dtype),
            'residual':residual,
            'residual_unit':residual_unit,
            'alpha':alpha,
            'fused_pre':fused_pre,
            'fused':fused,
        }
