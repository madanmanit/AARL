from __future__ import annotations
import torch
from torch.nn import functional as F


def batch_hard_margins(features: torch.Tensor, labels: torch.Tensor):
    """Return per-anchor d_negative - d_positive margins and validity mask."""
    x=features.float()
    dist=torch.cdist(x,x,p=2)
    labels=labels.view(-1)
    same=labels[:,None].eq(labels[None,:])
    eye=torch.eye(len(labels),device=labels.device,dtype=torch.bool)
    pos=same & ~eye
    neg=~same
    valid=pos.any(1) & neg.any(1)
    dpos=dist.masked_fill(~pos,float('-inf')).max(1).values
    dneg=dist.masked_fill(~neg,float('inf')).min(1).values
    margin=dneg-dpos
    return margin,valid,dpos,dneg


def complementarity_margin_losses(global_desc: torch.Tensor, fused_desc: torch.Tensor,
                                    labels: torch.Tensor, hard_margin: float = .3,
                                    gain_delta: float = .05,
                                    preserve_tolerance: float = .02):
    mg,vg,_,_=batch_hard_margins(global_desc.detach(),labels)
    mf,vf,_,_=batch_hard_margins(fused_desc,labels)
    valid=vg & vf & torch.isfinite(mg) & torch.isfinite(mf)
    hard=valid & (mg < float(hard_margin))
    confident=valid & ~hard
    zero=fused_desc.sum()*0.0
    gain=F.relu(float(gain_delta)-(mf-mg.detach()))[hard].mean() if hard.any() else zero
    preserve=F.relu((mg.detach()-float(preserve_tolerance))-mf)[confident].mean() if confident.any() else zero
    return {
        'gain':gain,
        'preserve':preserve,
        'global_margin_mean':float(mg[valid].mean().detach()) if valid.any() else 0.0,
        'fused_margin_mean':float(mf[valid].mean().detach()) if valid.any() else 0.0,
        'hard_count':int(hard.sum().detach()),
        'confident_count':int(confident.sum().detach()),
        'valid_count':int(valid.sum().detach()),
    }


def part_dominance_penalty(weights: torch.Tensor, validity: torch.Tensor, cap: float = .45):
    valid_samples=validity.bool().any(1)
    if not valid_samples.any():
        return weights.sum()*0.0
    mean_w=weights[valid_samples].float().mean(0)
    return F.relu(mean_w.max()-float(cap)).square()
