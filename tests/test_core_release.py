from pathlib import Path
import json
import pytest
import torch
from torch import nn
from aarl_reid.models.residual_fusion import GlobalAnchoredResidualFusion
from run import model_for

ROOT=Path(__file__).resolve().parents[1]

def test_fixed_alpha_and_geometry():
    torch.manual_seed(7)
    h=GlobalAnchoredResidualFusion(512,2048).eval();h.fixed_alpha=.15
    g=torch.randn(3,2048);a=torch.randn(3,512);v=torch.ones(3,6,dtype=torch.bool);v[-1]=False;c=torch.ones(3,6)
    out=h(g,a,v,c)
    assert torch.allclose(out['alpha'].flatten(),torch.tensor([.15,.15,0.]))
    assert ((out['global_norm']*out['residual_unit']).sum(1).abs()<1e-5).all()
    assert torch.allclose(out['fused'][-1],out['global_norm'][-1],atol=1e-6)
    assert (torch.sum(out['fused']*out['global_norm'],1)>=1/(1+.15**2)**.5-1e-6).all()

class FakeEncoder(nn.Module):
    def __init__(self):
        super().__init__();self.blocks=nn.ModuleList(nn.Linear(2,2) for _ in range(12))
    def get_intermediate_layers(self,x,n,reshape,norm):
        assert n==[5,11] and reshape and norm
        y=torch.ones(len(x),768,x.shape[-2]//16,x.shape[-1]//16,device=x.device)
        return [y,y]

def test_full_forward_requires_maps_and_returns_descriptor():
    cfg=json.loads((ROOT/'configs/frozen_market_arms.json').read_text())['fixed_orth']
    m=model_for(cfg,4,FakeEncoder()).eval()
    assert not any(p.requires_grad for b in m.backbone.encoder.blocks[:4] for p in b.parameters())
    assert all(p.requires_grad for b in m.backbone.encoder.blocks[4:] for p in b.parameters())
    x=torch.zeros(2,3,256,128)
    with torch.no_grad():
        with pytest.raises(ValueError,match='label_map and confidence_map'):m(x)
        l=torch.ones(2,256,128,dtype=torch.long);c=torch.ones_like(l,dtype=torch.float32);l[1]=0;c[1]=0
        out=m(x,l,c)
    assert out['fused_residual'].shape==(2,2048)
    assert torch.allclose(out['fused_residual'][1],out['global'][1],atol=1e-6)
