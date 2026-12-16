from __future__ import annotations
import os, random
import numpy as np
import torch

def seed_everything(seed=42, deterministic=False):
    seed=int(seed); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False
    else:
        torch.backends.cudnn.benchmark=True
    return seed

def worker_init_fn(worker_id):
    s=torch.initial_seed()%2**32; np.random.seed(s); random.seed(s)
