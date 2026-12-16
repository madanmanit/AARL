from __future__ import annotations
import torch
from torch.nn import functional as F


def soft_batch_hard_triplet(features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    x=features.float()
    dist=torch.cdist(x,x,p=2)
    labels=labels.view(-1)
    same=labels[:,None].eq(labels[None,:])
    eye=torch.eye(len(labels),device=labels.device,dtype=torch.bool)
    pos=same & ~eye
    neg=~same
    valid=pos.any(dim=1) & neg.any(dim=1)
    if not valid.any():
        return features.sum()*0.0
    dpos=dist.masked_fill(~pos, float('-inf')).max(dim=1).values
    dneg=dist.masked_fill(~neg, float('inf')).min(dim=1).values
    return F.softplus(dpos[valid]-dneg[valid]).mean()


def margin_batch_hard_triplet(features: torch.Tensor, labels: torch.Tensor, margin: float = 0.3) -> torch.Tensor:
    x=features.float()
    dist=torch.cdist(x,x,p=2)
    labels=labels.view(-1)
    same=labels[:,None].eq(labels[None,:])
    eye=torch.eye(len(labels),device=labels.device,dtype=torch.bool)
    pos=same & ~eye
    neg=~same
    valid=pos.any(dim=1) & neg.any(dim=1)
    if not valid.any():
        return features.sum()*0.0
    dpos=dist.masked_fill(~pos, float('-inf')).max(dim=1).values
    dneg=dist.masked_fill(~neg, float('inf')).min(dim=1).values
    return F.relu(dpos[valid]-dneg[valid]+float(margin)).mean()


def batch_hard_triplet(features: torch.Tensor, labels: torch.Tensor, cfg=None) -> torch.Tensor:
    cfg=cfg or {}
    typ=str(cfg.get('type','soft_batch_hard')).lower()
    if typ in {'soft_batch_hard','soft','soft_margin'}:
        return soft_batch_hard_triplet(features,labels)
    if typ in {'margin_batch_hard','margin','hard_margin'}:
        return margin_batch_hard_triplet(features,labels,float(cfg.get('margin',0.3)))
    raise ValueError(f'Unknown triplet type: {typ}')
