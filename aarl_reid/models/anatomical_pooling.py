from __future__ import annotations
import torch
from torch.nn import functional as F


def weighted_region_pool(features: torch.Tensor, weights: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Confidence-weighted area-normalized pooling.

    features: [B,C,H,W]
    weights:  [B,R,H,W]
    returns:  [B,R,C]
    """
    if features.ndim != 4 or weights.ndim != 4:
        raise ValueError("features and weights must be 4D")
    if features.shape[0] != weights.shape[0] or features.shape[-2:] != weights.shape[-2:]:
        raise ValueError("features/weights batch and spatial shapes must match")
    numerator = torch.einsum("brhw,bchw->brc", weights, features)
    denom = weights.sum(dim=(-1, -2), keepdim=False).unsqueeze(-1)
    out = numerator / denom.clamp_min(eps)
    return torch.where(denom > eps, out, torch.zeros_like(out))


def prepare_anatomical_masks(label_map: torch.Tensor, confidence_map: torch.Tensor, spatial,
                              min_feature_cells: int = 1, confidence_weighted: bool = True,
                              eps: float = 1e-6, resize_mode: str = "legacy"):
    """Create six hard/soft masks and reliability exactly in the handover order.

    Reliability is measured on the geometrically transformed parser-resolution maps;
    hard supports are then resized with nearest-neighbor and confidence-weighted masks
    with bilinear interpolation to the backbone feature resolution.
    """
    hard_full = torch.stack([(label_map == r).float() for r in range(1, 7)], dim=1)
    soft_full = hard_full * confidence_map[:, None].float() if confidence_weighted else hard_full
    original_count = hard_full.sum(dim=(-1, -2))
    rho = soft_full.sum(dim=(-1, -2)) / original_count.clamp_min(eps)
    rho = torch.where(original_count > 0, rho, torch.zeros_like(rho)).clamp(0, 1)
    if resize_mode == 'legacy':
        hard = F.interpolate(hard_full, size=spatial, mode='nearest')
        soft = F.interpolate(soft_full, size=spatial, mode='bilinear', align_corners=False)
        validity = hard.sum(dim=(-1, -2)) >= int(min_feature_cells)
    elif resize_mode == 'area':
        # Fractional feature-cell coverage; exact mass conservation for integer
        # reductions (the 256x128 -> 32x16 P6 setting). No invented labels.
        hard = F.interpolate(hard_full, size=spatial, mode='area')
        soft = F.interpolate(soft_full, size=spatial, mode='area')
        validity = (hard.sum(dim=(-1, -2)) >= int(min_feature_cells)) & (soft.sum(dim=(-1, -2)) > eps)
    else:
        raise ValueError(f'Unsupported anatomy mask resize: {resize_mode}')
    rho = torch.where(validity, rho, torch.zeros_like(rho))
    return hard, soft, validity, rho
