from __future__ import annotations
import numpy as np


def evaluate_distmat(distmat,q_pids,g_pids,q_camids,g_camids,max_rank=50):
    dmat=np.asarray(distmat,dtype=np.float32)
    q_pids=np.asarray(q_pids); g_pids=np.asarray(g_pids); q_camids=np.asarray(q_camids); g_camids=np.asarray(g_camids)
    if dmat.shape != (len(q_pids),len(g_pids)):
        raise ValueError(f"distmat shape {dmat.shape} does not match query/gallery sizes {(len(q_pids),len(g_pids))}")
    cmcs=[]; aps=[]
    for i in range(len(q_pids)):
        order=np.argsort(dmat[i])
        remove=(g_pids[order]==q_pids[i]) & (g_camids[order]==q_camids[i])
        match=(g_pids[order][~remove]==q_pids[i]).astype(np.int32)
        if match.sum()==0: continue
        c=np.cumsum(match); c[c>1]=1
        cmc=np.zeros(max_rank,dtype=np.float64); n=min(max_rank,len(c)); cmc[:n]=c[:n]
        if n<max_rank: cmc[n:]=c[n-1]
        cmcs.append(cmc)
        idx=np.flatnonzero(match); aps.append(float((np.arange(1,len(idx)+1)/(idx+1)).mean()))
    if not cmcs: raise RuntimeError('No valid query identities with gallery matches')
    cmc=np.mean(cmcs,axis=0)
    return {'rank1':float(cmc[0]),'rank5':float(cmc[min(4,max_rank-1)]),'rank10':float(cmc[min(9,max_rank-1)]),'mAP':float(np.mean(aps)),'num_valid_queries':len(cmcs)}


def evaluate_reid(qf,gf,q_pids,g_pids,q_camids,g_camids,max_rank=50):
    # Preserve the original streaming query evaluation so ordinary ReID evaluation
    # does not allocate a full query x gallery distance matrix.
    q=np.asarray(qf,dtype=np.float32); g=np.asarray(gf,dtype=np.float32)
    q_pids=np.asarray(q_pids); g_pids=np.asarray(g_pids); q_camids=np.asarray(q_camids); g_camids=np.asarray(g_camids)
    cmcs=[]; aps=[]; g2=(g*g).sum(1)
    for i in range(len(q)):
        d=np.maximum((q[i]*q[i]).sum()+g2-2*(g@q[i]),0.0)
        order=np.argsort(d)
        remove=(g_pids[order]==q_pids[i]) & (g_camids[order]==q_camids[i])
        match=(g_pids[order][~remove]==q_pids[i]).astype(np.int32)
        if match.sum()==0: continue
        c=np.cumsum(match); c[c>1]=1
        cmc=np.zeros(max_rank,dtype=np.float64); n=min(max_rank,len(c)); cmc[:n]=c[:n]
        if n<max_rank: cmc[n:]=c[n-1]
        cmcs.append(cmc)
        idx=np.flatnonzero(match); aps.append(float((np.arange(1,len(idx)+1)/(idx+1)).mean()))
    if not cmcs: raise RuntimeError('No valid query identities with gallery matches')
    cmc=np.mean(cmcs,axis=0)
    return {'rank1':float(cmc[0]),'rank5':float(cmc[min(4,max_rank-1)]),'rank10':float(cmc[min(9,max_rank-1)]),'mAP':float(np.mean(aps)),'num_valid_queries':len(cmcs)}
