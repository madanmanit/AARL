from __future__ import annotations
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from .discovery import discover_dataset
from .parsing_cache import ParsingCache, discover_parsing_cache
from .datasets.generic import ReIDDataset
from .transforms import PairedTrainTransform, PairedEvalTransform
from .sampler import RandomIdentitySampler
from aarl_reid.stages import stage_overrides
from aarl_reid.utils.reproducibility import worker_init_fn

def build_data(cfg, stage='A5'):
    dc=cfg['dataset']; pc=cfg.get('parser',{}); tc=cfg.get('train',{}); mc=cfg.get('model',{}); ac=cfg.get('augmentation',{})
    splits=discover_dataset(dc['root'],dc['name'],dc.get('protocol','auto'))
    sw=stage_overrides(stage); need_parser=sw['use_anatomical_branch']
    cache=None
    if need_parser:
        cache_root=discover_parsing_cache(splits.root,pc.get('cache_root'))
        cache=ParsingCache(cache_root,confidence_root=pc.get('confidence_root'),source_schema=pc.get('source_schema','seven_part'),allow_unit_confidence=bool(pc.get('allow_unit_confidence',False)),require_split_local_logits=bool(pc.get('require_split_local_logits',False)))
    h=int(mc.get('input_height',256)); w=int(mc.get('input_width',128))
    trtf=PairedTrainTransform(h,w,int(ac.get('pad',10)),float(ac.get('horizontal_flip_p',.5)),float(ac.get('rotation_deg',10)),float(ac.get('random_erasing_p',0.0)),tuple(ac.get('random_erasing_scale',[0.02,0.4])),tuple(ac.get('random_erasing_ratio',[0.3,3.3])))
    evtf=PairedEvalTransform(h,w)
    train_ds=ReIDDataset(splits.train,cache,trtf,require_parsing=need_parser)
    q_ds=ReIDDataset(splits.query,cache,evtf,require_parsing=need_parser)
    g_ds=ReIDDataset(splits.gallery,cache,evtf,require_parsing=need_parser)
    p=int(tc.get('identities_per_batch',16)); k=int(tc.get('instances_per_identity',4)); bs=p*k
    sampler=RandomIdentitySampler(splits.train,p,k,int(tc.get('seed',42)))
    nw=int(tc.get('num_workers',4)); pin=bool(tc.get('pin_memory',True)) and torch.cuda.is_available()
    common=dict(num_workers=nw,pin_memory=pin,worker_init_fn=worker_init_fn,persistent_workers=(nw>0))
    train_loader=DataLoader(train_ds,batch_size=bs,sampler=sampler,drop_last=True,**common)
    ebs=int(cfg.get('eval',{}).get('batch_size',128))
    query_loader=DataLoader(q_ds,batch_size=ebs,shuffle=False,drop_last=False,**common)
    gallery_loader=DataLoader(g_ds,batch_size=ebs,shuffle=False,drop_last=False,**common)
    return {'splits':splits,'cache':cache,'train':train_loader,'query':query_loader,'gallery':gallery_loader}

def build_eval_data(cfg, stage='A5'):
    dc=cfg['dataset']; pc=cfg.get('parser',{}); mc=cfg.get('model',{}); ec=cfg.get('eval',{}); tc=cfg.get('train',{})
    splits=discover_dataset(dc['root'],dc['name'],dc.get('protocol','auto'))
    need_parser=stage_overrides(stage)['use_anatomical_branch']; cache=None
    if need_parser:
        cache_root=discover_parsing_cache(splits.root,pc.get('cache_root'))
        cache=ParsingCache(cache_root,confidence_root=pc.get('confidence_root'),source_schema=pc.get('source_schema','seven_part'),allow_unit_confidence=bool(pc.get('allow_unit_confidence',False)),require_split_local_logits=bool(pc.get('require_split_local_logits',False)))
    tf=PairedEvalTransform(int(mc.get('input_height',256)),int(mc.get('input_width',128)))
    q=ReIDDataset(splits.query,cache,tf,require_parsing=need_parser); g=ReIDDataset(splits.gallery,cache,tf,require_parsing=need_parser)
    nw=int(ec.get('num_workers',tc.get('num_workers',4))); pin=bool(ec.get('pin_memory',True)) and torch.cuda.is_available(); bs=int(ec.get('batch_size',128))
    common=dict(num_workers=nw,pin_memory=pin,worker_init_fn=worker_init_fn,persistent_workers=(nw>0))
    return {'splits':splits,'cache':cache,'query':DataLoader(q,batch_size=bs,shuffle=False,**common),'gallery':DataLoader(g,batch_size=bs,shuffle=False,**common)}
