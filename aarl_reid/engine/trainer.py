from __future__ import annotations
from pathlib import Path
import csv, json, math, os, platform, subprocess, time, random, tempfile
import numpy as np
import torch
from aarl_reid.losses.total import compute_total_loss
from aarl_reid.utils.diagnostics import batch_diagnostics
from aarl_reid.utils.io import ensure_dir,write_json

def _lr_for_epoch(epoch,cfg):
    base=float(cfg.get('lr',3.5e-4)); start=float(cfg.get('warmup_start_lr',3.5e-5)); warm=int(cfg.get('warmup_epochs',10)); milestones=cfg.get('milestones',[40,70]); gamma=float(cfg.get('gamma',.1))
    if warm>0 and epoch<=warm: return start+(base-start)*(epoch/max(warm,1))
    return base*(gamma**sum(epoch>=int(m) for m in milestones))

def _git_commit():
    try:return subprocess.check_output(['git','rev-parse','HEAD'],text=True,stderr=subprocess.DEVNULL).strip()
    except Exception:return 'unavailable'

def capture_environment(device):
    return {'python':platform.python_version(),'torch':torch.__version__,'cuda_runtime':torch.version.cuda,'device':str(device),'gpu_name':torch.cuda.get_device_name(device) if device.type=='cuda' else 'CPU','git_commit':_git_commit()}

def _atomic_checkpoint_save(payload,path):
    # Same filesystem: the prior checkpoint remains intact until a complete
    # replacement is written and flushed. A hard reset may leave a .pt temp.
    path=Path(path)
    fd,name=tempfile.mkstemp(prefix=path.name+'.pending-',suffix='.pt',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:
            torch.save(payload,f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(name,path)
    finally:
        Path(name).unlink(missing_ok=True)


def save_checkpoint(path,model,optimizer,epoch,cfg,stage,num_classes,extra=None):
    payload={'model':model.state_dict(),'epoch':epoch,'config':cfg,'stage':stage,'num_classes':num_classes}
    if optimizer is not None: payload['optimizer']=optimizer.state_dict()
    if extra: payload.update(extra)
    if "revision_p16" in cfg or "revision_p17" in cfg: _atomic_checkpoint_save(payload,path)
    else: torch.save(payload,path)

def _optimizer_for_training(model,tc):
    scale=tc.get('encoder_lr_scale')
    lr=float(tc.get('lr',3.5e-4));wd=float(tc.get('weight_decay',1e-4))
    if scale is None:
        return torch.optim.Adam(model.parameters(),lr=lr,weight_decay=wd)
    scale=float(scale)
    if not 0<scale<=1:raise ValueError('encoder_lr_scale must be in (0,1]')
    encoder=[p for p in model.backbone.encoder.parameters() if p.requires_grad]
    ids={id(p) for p in encoder}
    head=[p for p in model.parameters() if p.requires_grad and id(p) not in ids]
    if not encoder or not head:raise RuntimeError('Missing trainable encoder or head parameters')
    return torch.optim.Adam([{'params':head,'lr_scale':1.0},{'params':encoder,'lr_scale':scale}],lr=lr,weight_decay=wd)


def _set_epoch_lr(opt,lr):
    for pg in opt.param_groups:pg['lr']=lr*pg.get('lr_scale',1.0)


def train(model,train_loader,device,cfg,stage,run_dir,num_classes,resume=False):
    run=ensure_dir(run_dir); tc=cfg['train']; lc=cfg.get('loss',{})
    opt=_optimizer_for_training(model,tc)
    amp=bool(tc.get('amp',True)) and device.type=='cuda'
    amp_dtype=torch.bfloat16 if amp and torch.cuda.is_bf16_supported() else torch.float16
    if hasattr(torch, 'amp') and hasattr(torch.amp, 'GradScaler'):
        try:
            scaler=torch.amp.GradScaler('cuda',enabled=amp and amp_dtype==torch.float16)
        except TypeError:
            scaler=torch.cuda.amp.GradScaler(enabled=amp and amp_dtype==torch.float16)
    else:
        scaler=torch.cuda.amp.GradScaler(enabled=amp and amp_dtype==torch.float16)
    epochs=int(tc.get('epochs',100)); rows=[]; model.to(device)
    env=capture_environment(device); write_json(run/'environment.json',env)
    if device.type=='cuda': torch.cuda.reset_peak_memory_stats(device)
    start_epoch=1
    if resume and (run/'last.pt').is_file():
        prior=torch.load(run/'last.pt',map_location='cpu',weights_only=False)
        if prior.get('stage') != stage or prior.get('config',{}).get('model',{}).get('fusion',{}).get('orthogonalize',True) != cfg.get('model',{}).get('fusion',{}).get('orthogonalize',True):
            raise RuntimeError('Refusing resume: training stage or fusion mechanism differs')
        model.load_state_dict(prior['model'],strict=True)
        opt.load_state_dict(prior['optimizer'])
        if prior.get('scaler') is not None: scaler.load_state_dict(prior['scaler'])
        rows=prior.get('history',[])
        start_epoch=int(prior['epoch'])+1
        if start_epoch>1 and len(rows)!=start_epoch-1:
            raise RuntimeError('Refusing resume: incomplete epoch history')
        print(f'RESUME {stage} from epoch {start_epoch}/{epochs}',flush=True)
    for epoch in range(start_epoch,epochs+1):
        if tc.get('epoch_seed_reset',False):
            # Paired seed policy: reproducible data augmentation/order across
            # the two arms and across interrupted/restarted epoch boundaries.
            epoch_seed=int(tc.get('seed',42))+1009*epoch
            random.seed(epoch_seed); np.random.seed(epoch_seed % (2**32)); torch.manual_seed(epoch_seed)
            if device.type=='cuda': torch.cuda.manual_seed_all(epoch_seed)
        if hasattr(train_loader.sampler,'set_epoch'): train_loader.sampler.set_epoch(epoch)
        lr=_lr_for_epoch(epoch,tc)
        _set_epoch_lr(opt,lr)
        model.train(); sums={}; count=0; nonfinite=0; t0=time.time()
        for b in train_loader:
            x=b['image'].to(device,non_blocking=True); lab=b['label_map'].to(device,non_blocking=True); conf=b['confidence_map'].to(device,non_blocking=True); y=b['pid'].to(device,non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,dtype=amp_dtype,enabled=amp):
                out=model(x,lab,conf); losses=compute_total_loss(out,y,lc,stage)
            if not torch.isfinite(losses['total']): nonfinite+=1; raise FloatingPointError(f'Non-finite total loss at epoch {epoch}')
            if scaler.is_enabled(): scaler.scale(losses['total']).backward(); scaler.unscale_(opt)
            else: losses['total'].backward()
            gn=float(torch.nn.utils.clip_grad_norm_(model.parameters(),float('inf')))
            if scaler.is_enabled(): scaler.step(opt); scaler.update()
            else: opt.step()
            vals={k:float(v.detach()) for k,v in losses.items()}; vals.update(batch_diagnostics(model,out)); vals['grad_norm']=gn
            for k,v in vals.items(): sums[k]=sums.get(k,0.0)+float(v)
            count+=1
        row={'epoch':epoch,'lr':lr,'seconds':time.time()-t0,'nonfinite_count':nonfinite}
        if tc.get('encoder_lr_scale') is not None:row['encoder_lr']=opt.param_groups[1]['lr']
        for k,v in sums.items(): row[k]=v/max(count,1)
        if device.type=='cuda': row['gpu_peak_memory_bytes']=int(torch.cuda.max_memory_allocated(device))
        rows.append(row)
        print(f"Epoch {epoch:03d}/{epochs} lr={lr:.3e} total={row.get('total',float('nan')):.4f} id_g={row.get('id_g',0):.4f} tri_g={row.get('tri_g',0):.4f}",flush=True)
        save_checkpoint(run/'last.pt',model,opt,epoch,cfg,stage,num_classes,extra={'scaler':scaler.state_dict(),'history':rows})
    save_checkpoint(run/'final.pt',model,None,epochs,cfg,stage,num_classes)
    (run/'last.pt').unlink(missing_ok=True)
    fields=sorted({k for r in rows for k in r})
    with open(run/'losses.csv','w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    write_json(run/'train_summary.json',{'epochs':epochs,'stage':stage,'num_classes':num_classes,'final':rows[-1] if rows else {}})
    return rows
