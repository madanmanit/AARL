"""P39 compact parsing cache (original class)."""
from pathlib import Path
import numpy as np
import torch
import shutil,os
from tools import asoc_p39_protocol as protocol
from tools import run_asoc_p34_schp_profile as schp

class CompactCache:
    def __init__(self,root,report,dest,parser_sig):
        self.root=root;self.dest=dest;dest.mkdir(parents=True,exist_ok=True);self.paths={};self.expected={}
        for s,rows in report['rows'].items():
            for r in rows:
                p=(root/r['path']).resolve();key=protocol.digest([parser_sig,r['sha256']]);self.paths[p]=dest/key[:2]/(key+'.npz');self.expected[p]=r['sha256']
    def _find(self,p):return self.paths[Path(p).resolve()]
    def load(self,p):
        with np.load(self._find(p),allow_pickle=False) as z:
            l,c=z['label_map'],z['confidence_map']
        if l.shape!=c.shape or l.ndim!=2 or l.dtype!=np.uint8 or c.dtype!=np.float32 or not np.isfinite(c).all() or l.max()>6 or c.min()<0 or c.max()>1:raise ValueError('Invalid compact cache: '+str(p))
        return l,c
    @torch.inference_mode()
    def prepare(self,seq,model,tf,device):
        for i,s in enumerate(seq,1):
            p=self._find(s.path)
            if p.is_file():
                try:self.load(s.path);continue
                except (OSError,ValueError,KeyError):pass
            if protocol.sha(s.path)!=self.expected[s.path.resolve()]:raise RuntimeError('Image changed during parsing')
            if shutil.disk_usage(self.dest).free<1024**3:raise RuntimeError('Less than 1 GiB free; no automatic deletion')
            z=schp.predict(model,tf,s.path,device);l,c=schp.decode(z)
            p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp')
            with tmp.open('wb') as f:np.savez_compressed(f,label_map=l,confidence_map=c)
            os.replace(tmp,p);self.load(s.path)
            if i%250==0:print(f'[P39] parser {i}/{len(seq)}',flush=True)
        return {str(s.path.relative_to(self.root)):protocol.sha(self._find(s.path)) for s in seq}
