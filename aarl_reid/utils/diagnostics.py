from __future__ import annotations
import math
import torch

def batch_diagnostics(model,out):
    d={}
    if out.get('confidence') is not None:
        c=out['confidence'].detach().float(); v=out['validity'].detach().float(); w=out['part_weights'].detach().float()
        for i,n in enumerate(['head','torso','upper_arms','lower_arms','upper_legs','lower_legs']):
            d[f'parser_conf_{n}']=float(c[:,i].mean()); d[f'valid_frac_{n}']=float(v[:,i].mean()); d[f'agg_weight_{n}']=float(w[:,i].mean())
        d['all_invalid_frac']=float(out['all_invalid'].float().mean())
    a=out.get('attention')
    if a is not None:
        af=a.detach().float().clamp_min(1e-8); ent=-(af*af.log()).sum(-1)
        for h in range(af.shape[1]): d[f'attn_entropy_h{h}']=float(ent[:,h].mean())
    rel=getattr(model,'relation',None)
    if rel is not None:
        for h,b in enumerate(rel.beta.detach().float()): d[f'attn_beta_h{h}']=float(b)
        d['semantic_pair_bias_absmean']=float(rel.semantic_pair_bias.detach().abs().mean())
        d['geometry_head_absmean']=float(rel.geometry_head.weight.detach().abs().mean())
    agg=getattr(model,'aggregate',None)
    if agg is not None: d['aggregation_beta']=float(agg.beta.detach())
    cagg=getattr(model,'context_aggregate',None)
    if cagg is not None:
        d['context_aggregation_beta']=float(cagg.beta.detach())
        d['context_aggregation_gamma']=float(cagg.gamma.detach())
    fa=out.get('fusion_alpha')
    if fa is not None:
        d['fusion_alpha_mean']=float(fa.detach().float().mean())
        d['fusion_alpha_max']=float(fa.detach().float().max())
    r6a=out.get('r6_alpha')
    if r6a is not None:
        d['r6_alpha_mean']=float(r6a.detach().float().mean())
        d['r6_alpha_max']=float(r6a.detach().float().max())
    r6w=out.get('r6_part_weights')
    if r6w is not None:
        wf=r6w.detach().float()
        for i,n in enumerate(['head','torso','upper_arms','lower_arms','upper_legs','lower_legs']):
            d[f'r6_weight_{n}']=float(wf[:,i].mean())
    mod=out.get('context_modulation')
    if mod is not None:
        valid=out['validity'].detach().bool().unsqueeze(-1)
        vals=mod.detach().float().abs()[valid.expand_as(mod)]
        d['context_modulation_absmean']=float(vals.mean()) if vals.numel() else 0.0
    return d
