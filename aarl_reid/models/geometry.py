from __future__ import annotations
import torch


def compute_region_geometry(masks: torch.Tensor, eps: float = 1e-6):
    """Return normalized area [B,R] and centroid [B,R,2] (x,y) for hard masks."""
    if masks.ndim != 4:
        raise ValueError("masks must be [B,R,H,W]")
    b, r, h, w = masks.shape
    m = masks.float()
    count = m.sum(dim=(-1, -2))
    area = count / float(h * w)
    xs = torch.linspace(0.0, 1.0, w, device=m.device, dtype=m.dtype).view(1,1,1,w)
    ys = torch.linspace(0.0, 1.0, h, device=m.device, dtype=m.dtype).view(1,1,h,1)
    cx = (m * xs).sum(dim=(-1,-2)) / count.clamp_min(eps)
    cy = (m * ys).sum(dim=(-1,-2)) / count.clamp_min(eps)
    centroid = torch.stack([cx,cy], dim=-1)
    centroid = torch.where((count > 0).unsqueeze(-1), centroid, torch.zeros_like(centroid))
    return area, centroid


def pairwise_geometry(area: torch.Tensor, centroid: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if area.ndim != 2 or centroid.ndim != 3:
        raise ValueError("area [B,R], centroid [B,R,2] expected")
    signed = centroid.unsqueeze(2) - centroid.unsqueeze(1)
    absolute = signed.abs()
    log_ratio = torch.log((area.unsqueeze(2) + eps) / (area.unsqueeze(1) + eps)).unsqueeze(-1)
    return torch.cat([signed, absolute, log_ratio], dim=-1)
