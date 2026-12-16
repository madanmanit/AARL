from __future__ import annotations
import torch
from torch.nn import functional as F


def js_agreement(logits_g, logits_p, tau=2.0):
    lg=(logits_g.float()/tau)
    lp=(logits_p.float()/tau)
    pg=F.softmax(lg,dim=-1); pp=F.softmax(lp,dim=-1)
    m=(pg+pp)*0.5
    logm=torch.log(m.clamp_min(1e-8))
    klg=F.kl_div(logm,pg,reduction='none').sum(-1)
    klp=F.kl_div(logm,pp,reduction='none').sum(-1)
    return (tau*tau)*0.5*(klg+klp).mean()
