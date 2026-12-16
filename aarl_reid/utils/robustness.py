from __future__ import annotations
import hashlib
import torch

def _stable_seed(seed,name,extra=0):
    s=f'{seed}|{name}|{extra}'.encode(); return int.from_bytes(hashlib.sha256(s).digest()[:8],'little')%(2**31-1)

def shift_maps(label,conf,dy,dx):
    b,h,w=label.shape
    out_l=torch.zeros_like(label); out_c=torch.zeros_like(conf)
    ys0=max(0,-dy); ys1=min(h,h-dy); yd0=max(0,dy); yd1=yd0+(ys1-ys0)
    xs0=max(0,-dx); xs1=min(w,w-dx); xd0=max(0,dx); xd1=xd0+(xs1-xs0)
    if ys1>ys0 and xs1>xs0:
        out_l[:,yd0:yd1,xd0:xd1]=label[:,ys0:ys1,xs0:xs1]
        out_c[:,yd0:yd1,xd0:xd1]=conf[:,ys0:ys1,xs0:xs1]
    return out_l,out_c

def make_parser_perturbation(condition='clean',seed=42,shift_pixels=5):
    key=condition.lower()
    if key=='clean': return lambda l,c,names=None,batch_idx=0:(l,c)
    if key in {'part_drop_15','partdrop15','drop15'}: p=.15
    elif key in {'part_drop_30','partdrop30','drop30'}: p=.30
    else: p=None
    if p is not None:
        def fn(label,conf,names=None,batch_idx=0):
            out_l=label.clone(); out_c=conf.clone(); names=list(names or [f'{batch_idx}_{i}' for i in range(label.shape[0])])
            for i,name in enumerate(names):
                g=torch.Generator(device='cpu'); g.manual_seed(_stable_seed(seed,name,batch_idx))
                drop=torch.rand(6,generator=g)<p
                for r in range(1,7):
                    if bool(drop[r-1]):
                        m=out_l[i]==r; out_l[i][m]=0; out_c[i][m]=0
            return out_l,out_c
        return fn
    if key in {'shift','mask_shift','boundary_shift'}:
        def fn(label,conf,names=None,batch_idx=0):
            # Deterministic batch-level shift chosen from {-s,+s} on each axis.
            g=torch.Generator(device='cpu'); g.manual_seed(_stable_seed(seed,'|'.join(names or []),batch_idx))
            dy=shift_pixels if int(torch.randint(0,2,(1,),generator=g)) else -shift_pixels
            dx=shift_pixels if int(torch.randint(0,2,(1,),generator=g)) else -shift_pixels
            return shift_maps(label,conf,dy,dx)
        return fn
    raise KeyError(f'Unknown parser robustness condition: {condition}')
