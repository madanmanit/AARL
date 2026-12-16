from __future__ import annotations
from collections import defaultdict
import random
import math
from torch.utils.data import Sampler

class RandomIdentitySampler(Sampler[int]):
    def __init__(self,data,num_pids_per_batch=16,num_instances=4,seed=42):
        self.data=data; self.num_pids=num_pids_per_batch; self.num_instances=num_instances; self.seed=seed; self.epoch=0
        self.index=defaultdict(list)
        for i,s in enumerate(data): self.index[int(s.pid)].append(i)
        self.pids=sorted(self.index)
        if len(self.pids)<self.num_pids: raise ValueError(f'Need at least {self.num_pids} identities; found {len(self.pids)}')
        self.length=(len(data)//(self.num_pids*self.num_instances))*(self.num_pids*self.num_instances)
        if self.length==0: self.length=self.num_pids*self.num_instances
    def set_epoch(self,epoch): self.epoch=int(epoch)
    def __len__(self): return self.length
    def __iter__(self):
        rng=random.Random(self.seed+self.epoch)
        pid_chunks={}
        for pid,idxs in self.index.items():
            work=list(idxs)
            if len(work)<self.num_instances: work += rng.choices(work,k=self.num_instances-len(work))
            rng.shuffle(work)
            chunks=[work[i:i+self.num_instances] for i in range(0,len(work),self.num_instances) if len(work[i:i+self.num_instances])==self.num_instances]
            if not chunks: chunks=[rng.choices(idxs,k=self.num_instances)]
            pid_chunks[pid]=chunks
        available=[p for p in self.pids if pid_chunks[p]]; final=[]
        while len(available)>=self.num_pids and len(final)<self.length:
            chosen=rng.sample(available,self.num_pids)
            for p in chosen:
                final.extend(pid_chunks[p].pop())
                if not pid_chunks[p]: available.remove(p)
        # Fill to target length with valid P-K batches if uneven identity counts ended early.
        while len(final)<self.length:
            chosen=rng.sample(self.pids,self.num_pids)
            for p in chosen: final.extend(rng.choices(self.index[p],k=self.num_instances))
        return iter(final[:self.length])
