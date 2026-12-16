from __future__ import annotations
from pathlib import Path
import csv, numpy as np
from .io import ensure_dir,write_json
PARTS=['Head','Torso','Upper Arms','Lower Arms','Upper Legs','Lower Legs']

def masked_attention_mean(attn,valid):
    a=np.asarray(attn,dtype=np.float64); v=np.asarray(valid,dtype=bool)
    pair=v[:,None,:,None] & v[:,None,None,:]
    num=(a*pair).sum(0); den=pair.sum(0)
    return np.divide(num,den,out=np.zeros_like(num),where=den>0)

def save_evaluation_artifacts(run_dir,metrics,q,g):
    run=ensure_dir(run_dir); edir=ensure_dir(run/'eval'); write_json(run/'metrics.json',metrics)
    for k,v in metrics.items(): write_json(edir/f'{k}.json',v)
    with open(run/'metrics.csv','w',newline='',encoding='utf-8') as f:
        fields=['descriptor','rank1','rank5','rank10','mAP','num_valid_queries']; w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
        for k,v in metrics.items(): w.writerow({'descriptor':k,**{x:v.get(x) for x in fields[1:]}})
    conf=[x for x in [q.get('confidence'),g.get('confidence')] if x is not None]; val=[x for x in [q.get('validity'),g.get('validity')] if x is not None]
    if conf:
        c=np.concatenate(conf); vv=np.concatenate(val)
        valid_means=[]
        for i in range(6): valid_means.append(float(c[vv[:,i],i].mean()) if vv[:,i].any() else None)
        write_json(run/'parser_statistics.json',{'mean_confidence_per_part_all_samples':dict(zip(PARTS,c.mean(0).tolist())),'mean_confidence_per_part_valid_only':dict(zip(PARTS,valid_means)),'mean_confidence':float(c.mean()),'all_invalid_fraction':float((~vv.any(1)).mean())})
        with open(run/'part_validity_statistics.csv','w',newline='',encoding='utf-8') as f:
            w=csv.writer(f); w.writerow(['part','valid_fraction','mean_confidence_all','mean_confidence_valid_only'])
            for i,p in enumerate(PARTS): w.writerow([p,float(vv[:,i].mean()),float(c[:,i].mean()),valid_means[i]])
    weights=[x for x in [q.get('weights'),g.get('weights')] if x is not None]
    if weights:
        ww=np.concatenate(weights)
        with open(run/'aggregation_statistics.csv','w',newline='',encoding='utf-8') as f:
            w=csv.writer(f); w.writerow(['part','mean_weight','std_weight'])
            for i,p in enumerate(PARTS): w.writerow([p,float(ww[:,i].mean()),float(ww[:,i].std())])
    att=[x for x in [q.get('attention'),g.get('attention')] if x is not None]
    if att and val:
        a=np.concatenate(att); vv=np.concatenate(val); ad=ensure_dir(run/'attention_statistics'); mean=masked_attention_mean(a,vv); np.save(ad/'mean_attention.npy',mean); np.savetxt(ad/'mean_attention.csv',mean.mean(0),delimiter=',',header=','.join(PARTS),comments='')
        with open(ad/'per_head_summary.csv','w',newline='',encoding='utf-8') as f:
            w=csv.writer(f); w.writerow(['head','mean_entropy_valid_queries','mean_max_probability_valid_queries'])
            eps=1e-8
            for h in range(a.shape[1]):
                ents=[]; mx=[]
                for i in range(a.shape[0]):
                    ids=np.flatnonzero(vv[i])
                    for r in ids:
                        row=a[i,h,r,ids]; s=row.sum()
                        if s>0:
                            row=row/s; ents.append(float(-(row*np.log(np.clip(row,eps,1))).sum())); mx.append(float(row.max()))
                w.writerow([h,float(np.mean(ents)) if ents else None,float(np.mean(mx)) if mx else None])

def save_feature_dump(path,extracted,descriptor='fused'):
    np.savez_compressed(path,features=extracted['features'][descriptor],pids=extracted['pids'],camids=extracted['camids'],paths=np.asarray(extracted['paths'],dtype=object),names=np.asarray(extracted['names'],dtype=object))
