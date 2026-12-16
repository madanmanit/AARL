from __future__ import annotations
import torch


def head_diversity_loss(attn: torch.Tensor, validity: torch.Tensor, eps: float=1e-6):
    vals=[]
    b,h,r,_=attn.shape
    for i in range(b):
        v=validity[i].bool()
        pairmask=(v[:,None] & v[None,:]).reshape(-1)
        if int(pairmask.sum()) < 2:
            continue
        a=attn[i].reshape(h,-1)[:,pairmask].float()
        a=a-a.mean(dim=1,keepdim=True)
        norms=a.norm(dim=1,keepdim=True)
        eligible=(norms.squeeze(1)>eps)
        if int(eligible.sum()) < 2:
            continue
        a=a[eligible]/norms[eligible].clamp_min(eps)
        corr=a@a.t()
        upper=torch.triu(torch.ones_like(corr,dtype=torch.bool),diagonal=1)
        vals.append((corr[upper]**2).mean())
    if not vals:
        return attn.sum()*0.0
    return torch.stack(vals).mean()
