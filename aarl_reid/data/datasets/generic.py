from __future__ import annotations
from PIL import Image
from torch.utils.data import Dataset

class ReIDDataset(Dataset):
    def __init__(self,samples,parser_cache=None,transform=None,require_parsing=True):
        self.samples=list(samples); self.parser_cache=parser_cache; self.transform=transform; self.require_parsing=require_parsing
    def __len__(self): return len(self.samples)
    def __getitem__(self,i):
        s=self.samples[i]
        img=Image.open(s.path).convert('RGB')
        if self.parser_cache is not None:
            label,conf=self.parser_cache.load(s.path)
        elif self.require_parsing:
            raise RuntimeError('Parsing cache is required for anatomical stages')
        else:
            import numpy as np
            w,h=img.size; label=np.zeros((h,w),np.uint8); conf=np.zeros((h,w),np.float32)
        if self.transform: img,label,conf=self.transform(img,label,conf)
        return {'image':img,'label_map':label,'confidence_map':conf,'pid':int(s.pid),'camid':int(s.camid),'path':str(s.path),'name':s.name}
