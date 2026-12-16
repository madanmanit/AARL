from __future__ import annotations
import torch
from .id_loss import id_loss
from .batch_hard import batch_hard_triplet
from .agreement import js_agreement
from .head_diversity import head_diversity_loss
from aarl_reid.stages import stage_overrides


def _zero(out): return out['logits_g'].sum()*0.0

def residual_alignment_penalty(out):
    # Operate on the unprojected training residual in the P31 nonorthogonal arm.
    # Match the fused-loss detach policy; do not backpropagate through the anchor.
    r=out['residual_for_regularization'].float()
    g=out['global'].detach().float()
    valid=out['validity'].any(dim=1)&(r.norm(dim=1)>1e-6)
    cosine=torch.nn.functional.cosine_similarity(r,g,dim=1,eps=1e-6)
    return (cosine.square()*valid).sum()/valid.sum().clamp_min(1)


def compute_total_loss(out,labels,cfg,stage='A5'):
    sw=stage_overrides(stage)
    ls=float(cfg.get('label_smoothing',.1))
    triplet_cfg=cfg.get('triplet',{}) if isinstance(cfg.get('triplet',{}),dict) else {}
    losses={'id_g':id_loss(out['logits_g'],labels,ls),'tri_g':batch_hard_triplet(out['fg'],labels,triplet_cfg)}
    z=_zero(out); losses.update(id_p=z,tri_p=z,tok=z,gp=z,div=z,id_f=z,tri_f=z)
    total=losses['id_g']+losses['tri_g']
    if sw['use_anatomical_branch']:
        sample_valid = ~out.get('all_invalid', torch.zeros_like(labels,dtype=torch.bool)).bool()
        if sample_valid.any():
            losses['id_p']=id_loss(out['logits_p'][sample_valid],labels[sample_valid],ls)
            losses['tri_p']=batch_hard_triplet(out['fp'][sample_valid],labels[sample_valid],triplet_cfg)
            total=total+float(cfg.get('lambda_part',1.0))*(losses['id_p']+losses['tri_p'])
        if sw['use_token_identity_loss'] and out.get('token_logits') is not None:
            valid=out['validity'].bool(); vals=[]; denom=valid.sum().clamp_min(1)
            for r,logits in enumerate(out['token_logits']):
                m=valid[:,r]
                if m.any(): vals.append(id_loss(logits[m],labels[m],ls)*m.sum())
            losses['tok']=sum(vals,z)/denom if vals else z
            total=total+float(cfg.get('lambda_token',.5))*losses['tok']
        if sw['use_global_part_agreement'] and sample_valid.any():
            losses['gp']=js_agreement(out['logits_g'][sample_valid],out['logits_p'][sample_valid],float(cfg.get('agreement_temperature',2.0)))
            total=total+float(cfg.get('lambda_gp',.1))*losses['gp']
        if sw['use_head_diversity'] and out.get('attention') is not None:
            losses['div']=head_diversity_loss(out['attention'],out['validity'])
            total=total+float(cfg.get('lambda_div',.01))*losses['div']
        key=str(stage).upper().replace('-', '').replace('_','')
        if key in ('A1R4','A1R41','A1R42','A1R42L','A1R43') and out.get('logits_fused') is not None and out.get('ff') is not None:
            losses['id_f']=id_loss(out['logits_fused'],labels,ls)
            losses['tri_f']=batch_hard_triplet(out['ff'],labels,triplet_cfg)
            total=total+float(cfg.get('lambda_fused',1.0))*(losses['id_f']+losses['tri_f'])
    if 'lambda_p31_orthogonality' in cfg:
        weight=float(cfg['lambda_p31_orthogonality'])
        if weight!=1.0:raise ValueError('P31 uses one predefined regularization weight')
        losses['orth_penalty']=residual_alignment_penalty(out)
        total=total+weight*losses['orth_penalty']
    losses['total']=total
    return losses
