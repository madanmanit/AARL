from __future__ import annotations
import torch
from torch.nn import functional as F


def _safe_normalize(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    norm=x.norm(dim=dim,keepdim=True)
    return torch.where(norm>0,x/norm.clamp_min(1e-12),torch.zeros_like(x))


def build_part_diagnostic_descriptors(global_feat: torch.Tensor,
                                      tokens: torch.Tensor,
                                      validity: torch.Tensor,
                                      confidence: torch.Tensor,
                                      global_part_scale: float = 0.25):
    """Build fixed-vector diagnostics from six anatomical tokens.

    Each valid token is independently L2-normalized. Invalid tokens are zeroed.
    The confidence-weighted variant uses sqrt(rho), so pairwise dot-product
    contributions are weighted by the geometric mean of query/gallery reliability.
    """
    if tokens.ndim!=3 or tokens.shape[1]!=6:
        raise ValueError('tokens must have shape [B,6,D]')
    if validity.shape!=tokens.shape[:2] or confidence.shape!=tokens.shape[:2]:
        raise ValueError('validity/confidence must have shape [B,6]')
    mask=validity.unsqueeze(-1).to(tokens.dtype)
    t=_safe_normalize(tokens,dim=-1)*mask
    part_concat=_safe_normalize(t.flatten(1),dim=1)
    rel=torch.sqrt(confidence.clamp_min(0)).unsqueeze(-1).to(tokens.dtype)*mask
    tc=t*rel
    part_conf_concat=_safe_normalize(tc.flatten(1),dim=1)
    g=_safe_normalize(global_feat,dim=1)
    fused=_safe_normalize(torch.cat([g,float(global_part_scale)*part_conf_concat],dim=1),dim=1)
    out={
        'part_concat':part_concat,
        'part_conf_concat':part_conf_concat,
        'global_part_conf_025':fused,
    }
    for r in range(6):
        out[f'part_{r}']=t[:,r]
    return out
