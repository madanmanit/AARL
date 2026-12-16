#!/usr/bin/env python3
"""Public entry point for the frozen AARL-ReID recipe.
External pretrained source and weights must be supplied locally; no data downloads.
Only load locally trusted AARL checkpoints. Never load arbitrary pickled checkpoints.
"""
from __future__ import annotations
import argparse, copy, json, hashlib, os
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from aarl_reid.models.build import build_model
from aarl_reid.models.asoc_dinov3_backbone import FrozenDinoAARL
from aarl_reid.data.discovery import discover_dataset
from aarl_reid.data.datasets.generic import ReIDDataset
from aarl_reid.data.transforms import PairedTrainTransform, PairedEvalTransform
from aarl_reid.data.sampler import RandomIdentitySampler
from aarl_reid.engine.trainer import train
from aarl_reid.engine.evaluator import evaluate_model
from aarl_reid.utils.reproducibility import seed_everything
from tools import asoc_p39_protocol as protocol
from tools import run_asoc_p34_schp_profile as schp
from tools.compact_cache import CompactCache

ROOT=Path(__file__).resolve().parent
ARMS=('global_only','fixed_nonorth','fixed_orth')

def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(tmp,path)

def model_for(cfg,nc,encoder):
    """Exact P13/P15/P17 constructor sequence; fixed scale is not stored in state_dict."""
    tmp=copy.deepcopy(cfg);tmp['model']['resnet_variant']='r50_v1'
    m=build_model(tmp,nc,'A1R4',pretrained_override=False)
    m.backbone=FrozenDinoAARL(encoder)
    if cfg['revision_p13']['arm']=='global_only':
        m.use_anatomical_branch=False;m.anatomy_high_resolution=False
    m.backbone.enable_tail(8)
    fixed=cfg['revision_p15']['fixed_alpha']
    if fixed is not None:
        m.residual_fusion.fixed_alpha=float(fixed)
        m.residual_fusion.gate.requires_grad_(False)
    return m

def protocol_for(args):
    root=args.dataset_root.resolve()
    if args.dataset in protocol.TARGETS:
        return protocol.build_protocol(root,args.dataset,args.manifest)
    split=discover_dataset(root,args.dataset,'manifest:'+str(args.manifest.resolve()) if args.manifest else 'auto')
    rows={k:[{'path':s.path.resolve().relative_to(root).as_posix(),'pid':s.pid,'camid':s.camid,'sha256':protocol.sha(s.path)} for s in getattr(split,k)] for k in ('train','query','gallery')}
    # Official Market/Duke camera policy from AARL evaluator; other protocols must be specified explicitly.
    return split,{'dataset':args.dataset,'rows':rows,'counts':{k:len(v) for k,v in rows.items()},'num_train_ids':split.num_train_ids}

def prepare_cache(args,splits,report,seq,device):
    if not args.schp_root or not args.schp_weights:
        raise ValueError('Anatomy requires --schp-root and --schp-weights; supply the reviewed local parser.')
    root=args.schp_root.resolve();weights=args.schp_weights.resolve()
    # Use the reviewed parser's code and digest when reproducing the manuscript.
    inventory=schp.source_record(root,args.output)
    digest=schp.sha(weights)
    try:
        schp.require_inspected_source(inventory,digest);parser_match=True
    except RuntimeError:
        if not args.allow_external_source_variant:raise
        if digest!=schp.REVIEWED_WEIGHT:raise RuntimeError('Parser weights differ from frozen recipe')
        parser_match=False
        print('WARNING: external parser source variant; not an exact manuscript reproduction.')
    sig=protocol.digest({'source':{k:v['git_blob_lf'] for k,v in inventory.items() if v.get('present')},'weights':digest,'mode':'portable','device':str(device),'torch':str(torch.__version__),'cache':'original-resolution-label-confidence-v1'})
    cache=CompactCache(splits.root,report,args.output/'parser_cache',sig)
    parser,tf=schp.load_parser(root,weights,'portable');parser.to(device).eval();hashes=cache.prepare(seq,parser,tf,device);parser.cpu();del parser
    write(args.output/'parser_manifest.json',{'source':inventory,'weights_sha256':digest,'cache_sha256':hashes,'reviewed_source_match':parser_match})
    if device.type=='cuda':torch.cuda.empty_cache()
    return cache

def loaders(cfg,splits,cache,training):
    a=cfg['augmentation'];t=cfg['train'];require=cache is not None
    def ev(seq):return DataLoader(ReIDDataset(seq,cache,PairedEvalTransform(256,128),require_parsing=require),batch_size=32,shuffle=False,num_workers=0)
    tl=None
    if training:
        tf=PairedTrainTransform(256,128,int(a['pad']),float(a['horizontal_flip_p']),float(a['rotation_deg']),float(a['random_erasing_p']),tuple(a['random_erasing_scale']),tuple(a['random_erasing_ratio']))
        P,K=int(t['identities_per_batch']),int(t['instances_per_identity'])
        tl=DataLoader(ReIDDataset(splits.train,cache,tf,require_parsing=require),batch_size=P*K,sampler=RandomIdentitySampler(splits.train,P,K,int(t['seed'])),num_workers=0,drop_last=True)
    return tl,ev(splits.query),ev(splits.gallery)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['train','evaluate']);p.add_argument('--dataset',required=True,choices=['market1501','dukemtmc','msmt17','occludedduke','cuhk03','cuhk01','viper',*protocol.TARGETS]);p.add_argument('--dataset-root',type=Path,required=True);p.add_argument('--manifest',type=Path)
    p.add_argument('--dino-repo',type=Path,required=True);p.add_argument('--dino-weights',type=Path,required=True);p.add_argument('--schp-root',type=Path);p.add_argument('--schp-weights',type=Path)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--arm',choices=ARMS,default='fixed_orth');p.add_argument('--seed',type=int,default=2027);p.add_argument('--checkpoint',type=Path);p.add_argument('--device',choices=['auto','cuda','cpu'],default='auto');p.add_argument('--dry-run',action='store_true');p.add_argument('--allow-external-source-variant',action='store_true',help='Explicitly permit a different external source snapshot with identical pretrained weight hashes; record mismatch, not exact reproduction.')
    a=p.parse_args();a.output=a.output.resolve();a.output.mkdir(parents=True,exist_ok=True)
    splits,report=protocol_for(a);sig=protocol.digest(report);write(a.output/'protocol.json',report)
    if a.dry_run:print(json.dumps({'dataset':a.dataset,'counts':report['counts'],'protocol_sha256':sig},indent=2));return
    if a.mode=='train' and not splits.train:raise ValueError('No training split: use evaluate with a source checkpoint.')
    device=torch.device('cuda' if a.device=='auto' and torch.cuda.is_available() else 'cpu' if a.device=='auto' else a.device)
    if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA is unavailable')
    if a.mode=='train' and device.type!='cuda':raise RuntimeError('Training recipe expects CUDA; evaluate supports CPU.')
    reference=json.loads((ROOT/'configs/frozen_market_arms.json').read_text());cfg=copy.deepcopy(reference[a.arm]);nc=splits.num_train_ids
    if a.mode=='evaluate':
        if not a.checkpoint:raise ValueError('--checkpoint is required for evaluation')
        payload=torch.load(a.checkpoint,map_location='cpu',weights_only=True);cfg=payload['config'];nc=payload['num_classes'];arm=cfg['revision_p15']['arm']
        if arm not in ARMS or payload['epoch']!=60 or cfg['revision_p13']['tail_blocks']!=8 or (arm!='global_only' and cfg['revision_p15']['fixed_alpha']!=.15):raise ValueError('Expected a frozen-recipe final checkpoint')
    else:
        arm=a.arm;cfg['dataset'].update(name=a.dataset,root=str(splits.root),protocol='public_explicit');cfg['train']['seed']=a.seed
        for k,v in cfg.items():
            if k.startswith('revision_') and isinstance(v,dict) and 'protocol_sha256' in v:v['protocol_sha256']=sig
    # The public initialization is pinned by the full hash from P18.
    ref=reference['fixed_orth']['revision_p13']['pretraining'];w=protocol.sha(a.dino_weights)
    if w!=ref['weights_sha256']:raise RuntimeError('DINOv3 weights differ from the frozen recipe')
    files=[a.dino_repo/'hubconf.py']+sorted((a.dino_repo/'dinov3').rglob('*.py'));h=hashlib.sha256()
    for f in files:h.update(f.relative_to(a.dino_repo).as_posix().encode());h.update(protocol.sha(f).encode())
    source_match=h.hexdigest()==ref['source_python_sha256']
    if not source_match:
        if not a.allow_external_source_variant:raise RuntimeError('DINOv3 source differs from the archived recipe')
        print('WARNING: external DINOv3 source variant; not an exact manuscript reproduction.')
    write(a.output/'encoder_assets.json',{'weights_sha256':w,'source_python_sha256':h.hexdigest(),'reviewed_source_match':source_match})
    seq=splits.train if a.mode=='train' else splits.query+splits.gallery
    cache=None if arm=='global_only' else prepare_cache(a,splits,report,seq,device)
    seed_everything(cfg['train']['seed'],True)
    encoder=torch.hub.load(str(a.dino_repo.resolve()),'dinov3_vitb16',source='local',pretrained=False)
    encoder.load_state_dict(torch.load(a.dino_weights,map_location='cpu',weights_only=True),strict=True)
    seed_everything(cfg['train']['seed'],True);m=model_for(cfg,nc,encoder)
    if a.mode=='train':
        spec={'config':cfg,'protocol_sha256':sig,'dino_sha256':w,'torch':str(torch.__version__),'arm':arm,'seed':cfg['train']['seed']}
        lock=a.output/'run_spec.json'
        if lock.exists() and json.loads(lock.read_text())!=spec:raise RuntimeError('Run specification changed: use a new output directory')
        write(lock,spec)
        if (a.output/'final.pt').exists():print('Final checkpoint already exists; no training repeated.');return
        tl,_,_=loaders(cfg,splits,cache,True);train(m,tl,device,cfg,cfg['revision_p13']['stage'],a.output,nc,resume=(a.output/'last.pt').exists())
    else:
        m.load_state_dict(payload['model'],strict=True);del payload;m.to(device).eval();_,ql,gl=loaders(cfg,splits,cache,False)
        descriptors=('global',) if arm=='global_only' else ('global','fused_residual')
        metrics,_,_=evaluate_model(m,ql,gl,device,descriptors);write(a.output/'metrics.json',{'metrics':metrics,'checkpoint_sha256':protocol.sha(a.checkpoint),'protocol_sha256':sig,'no_reranking':True,'arm':arm});print(json.dumps(metrics,indent=2))
if __name__=='__main__':main()
