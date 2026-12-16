from __future__ import annotations
from collections import defaultdict
import numpy as np
import torch
from aarl_reid.utils.metrics import evaluate_reid
from aarl_reid.engine.part_diagnostics import build_part_diagnostic_descriptors


def descriptors_for_stage(stage):
    key=str(stage).upper().replace('-', '').replace('_', '')
    if key in ('A0','BOTREF'):
        return ('global',) if key=='A0' else ('global','fused')
    if key in ('A1R1','A1R2','A1R3','A2R3','A3R3'):
        return ('global','anatomy','fused','fused_gated')
    if key in ('A1R4','A1R41','A1R42','A1R42L','A1R43'):
        return ('global','anatomy','fused_residual','fused_gated')
    if key == 'A1R6':
        return ('global','anatomy','fused_residual','fused_partwise_residual','fused_gated')
    return ('global','anatomy','fused')

@torch.no_grad()
def extract_features(model,loader,device,descriptors=('global','anatomy','fused'),perturb_fn=None):
    model.eval(); feats=defaultdict(list); pids=[]; cams=[]; paths=[]; names=[]; attn=[]; weights=[]; confs=[]; valids=[]
    for batch_idx,b in enumerate(loader):
        x=b['image'].to(device,non_blocking=True); lab=b['label_map'].to(device,non_blocking=True); conf=b['confidence_map'].to(device,non_blocking=True)
        if perturb_fn is not None: lab,conf=perturb_fn(lab,conf,b.get('name'),batch_idx)
        out=model(x,lab,conf)
        diagnostic_keys={'part_concat','part_conf_concat','global_part_conf_025',*(f'part_{r}' for r in range(6))}
        diag={}
        if any(k in diagnostic_keys for k in descriptors):
            if out.get('tokens') is None or out.get('validity') is None or out.get('confidence') is None:
                raise ValueError('Part diagnostics require anatomical tokens, validity and confidence')
            diag=build_part_diagnostic_descriptors(
                out['global'],out['tokens'],out['validity'],out['confidence'],global_part_scale=0.25)
        for k in descriptors:
            v=diag.get(k,out.get(k))
            if v is not None: feats[k].append(v.detach().cpu().float().numpy())
        if out.get('attention') is not None: attn.append(out['attention'].detach().cpu().float().numpy())
        if out.get('part_weights') is not None: weights.append(out['part_weights'].detach().cpu().float().numpy())
        if out.get('confidence') is not None: confs.append(out['confidence'].detach().cpu().float().numpy())
        if out.get('validity') is not None: valids.append(out['validity'].detach().cpu().numpy())
        pids.extend(np.asarray(b['pid']).tolist()); cams.extend(np.asarray(b['camid']).tolist()); paths.extend(list(b['path'])); names.extend(list(b['name']))
    return {'features':{k:np.concatenate(v,0) for k,v in feats.items()},'pids':np.asarray(pids),'camids':np.asarray(cams),'paths':paths,'names':names,
            'attention':np.concatenate(attn,0) if attn else None,'weights':np.concatenate(weights,0) if weights else None,'confidence':np.concatenate(confs,0) if confs else None,'validity':np.concatenate(valids,0) if valids else None}

def evaluate_model(model,query_loader,gallery_loader,device,descriptors=('global','anatomy','fused'),max_rank=50,perturb_fn=None):
    q=extract_features(model,query_loader,device,descriptors,perturb_fn); g=extract_features(model,gallery_loader,device,descriptors,perturb_fn)
    metrics={}
    for k in descriptors:
        if k in q['features'] and k in g['features']:
            metrics[k]=evaluate_reid(q['features'][k],g['features'][k],q['pids'],g['pids'],q['camids'],g['camids'],max_rank=max_rank)
    return metrics,q,g
