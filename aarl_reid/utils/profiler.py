from __future__ import annotations
import time
import torch

def parameter_profile(model):
    total=sum(p.numel() for p in model.parameters())
    train_only_names=('g_cls','p_cls','tok_cls','tok_bn')
    training=sum(p.numel() for n,p in model.named_parameters() if any(x in n for x in train_only_names))
    return {'total_parameters':int(total),'training_only_parameters':int(training),'retrieval_parameters':int(total-training)}

def profile_forward(model,device,input_size=(1,3,256,128),part_dim=512,warmup=5,iters=20):
    model=model.to(device).eval(); b,_,h,w=input_size
    x=torch.randn(input_size,device=device); lab=torch.zeros((b,h,w),dtype=torch.long,device=device); conf=torch.ones((b,h,w),device=device)
    for r in range(1,7): lab[:,(r-1)*h//6:min(r*h//6,h),:]=r
    with torch.no_grad():
        for _ in range(warmup): model(x,lab,conf)
        if device.type=='cuda': torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(device)
        t=time.perf_counter()
        for _ in range(iters): model(x,lab,conf)
        if device.type=='cuda': torch.cuda.synchronize()
        ms=(time.perf_counter()-t)*1000/iters
    out={'latency_ms_batch1':ms,'peak_memory_bytes':int(torch.cuda.max_memory_allocated(device)) if device.type=='cuda' else None}
    try:
        from thop import profile
        macs,params=profile(model,inputs=(x,lab,conf),verbose=False)
        out.update({'macs':float(macs),'flops_assuming_2_per_mac':float(2*macs),'thop_parameters':float(params)})
    except Exception as e:
        out.update({'macs':None,'flops_assuming_2_per_mac':None,'profile_note':f'thop unavailable/incompatible: {e}'})
    return out
