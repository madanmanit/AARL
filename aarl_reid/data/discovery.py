from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import json,re

IMG_EXT={'.jpg','.jpeg','.png','.bmp','.ppm'}
@dataclass(frozen=True)
class ReIDSample:
    path: Path; pid: int; camid: int; name: str
@dataclass
class DatasetSplits:
    train:list[ReIDSample]; query:list[ReIDSample]; gallery:list[ReIDSample]; num_train_ids:int; name:str; root:Path

_C_PATTERN=re.compile(r'([\-\d]+)_c(\d+)',re.I)
_GENERIC_PATTERN=re.compile(r'([\-\d]+)[_\-](\d+)',re.I)

def _parse_name(p:Path):
    s=p.stem
    m=_C_PATTERN.search(s)
    if m: return int(m.group(1)), max(0,int(m.group(2))-1)
    m=_GENERIC_PATTERN.search(s)
    if m: return int(m.group(1)), max(0,int(m.group(2)))
    raise ValueError(f'Cannot parse pid/camera from filename: {p.name}')

def _relabel(records):
    ids={pid:i for i,pid in enumerate(sorted({x[1] for x in records}))}
    return [ReIDSample(p,ids[pid],cam,p.name) for p,pid,cam in records]

def _scan(d:Path,relabel=False):
    files=sorted(p for p in d.rglob('*') if p.is_file() and p.suffix.lower() in IMG_EXT); parsed=[]
    for p in files:
        try: pid,cam=_parse_name(p)
        except ValueError:
            try: pid=int(p.parent.name); cam=0
            except Exception: continue
        if pid==-1: continue
        parsed.append((p,pid,cam))
    return _relabel(parsed) if relabel else [ReIDSample(p,pid,cam,p.name) for p,pid,cam in parsed]

def _find_dir(root,names):
    for n in names:
        p=root/n
        if p.is_dir(): return p
    lowered={p.name.lower():p for p in root.iterdir() if p.is_dir()} if root.is_dir() else {}
    for n in names:
        if '/' not in n and n.lower() in lowered: return lowered[n.lower()]
    return None

def _list_split(base:Path,list_path:Path,relabel=False):
    rec=[]
    for line in list_path.read_text(encoding='utf-8').splitlines():
        line=line.strip()
        if not line: continue
        parts=line.split(); rel=parts[0].replace('\\','/'); p=(base/rel)
        if not p.exists():
            p=(list_path.parent/rel)
        if not p.exists(): raise FileNotFoundError(f'{p} from {list_path}')
        pid=int(parts[1]) if len(parts)>1 else _parse_name(p)[0]
        try: _,cam=_parse_name(p)
        except ValueError: cam=0
        if pid!=-1: rec.append((p,pid,cam))
    return _relabel(rec) if relabel else [ReIDSample(p,pid,cam,p.name) for p,pid,cam in rec]

def _manifest_splits(root:Path,manifest:Path,name):
    obj=json.loads(manifest.read_text(encoding='utf-8'))
    def load(which,relabel):
        rec=[]
        for x in obj[which]:
            p=Path(x['path']); p=p if p.is_absolute() else root/p
            rec.append((p,int(x['pid']),int(x.get('camid',0))))
        return _relabel(rec) if relabel else [ReIDSample(p,pid,cam,p.name) for p,pid,cam in rec]
    tr,q,g=load('train',True),load('query',False),load('gallery',False)
    return DatasetSplits(tr,q,g,len({s.pid for s in tr}),name,root)

def discover_dataset(root,name,protocol='auto'):
    root=Path(root)
    if not root.exists(): raise FileNotFoundError(root)
    if str(protocol).lower().startswith('manifest:'):
        return _manifest_splits(root,Path(str(protocol).split(':',1)[1]),name)
    key=name.lower().replace('-','').replace('_','')
    # MSMT17 official preprocessed list protocol.
    if key.startswith('msmt'):
        for base in (root,root/'MSMT17_V1',root/'MSMT17_V2'):
            lt,lq,lg=base/'list_train.txt',base/'list_query.txt',base/'list_gallery.txt'
            if lt.is_file() and lq.is_file() and lg.is_file():
                tr=_list_split(base,lt,True); q=_list_split(base,lq,False); g=_list_split(base,lg,False)
                if tr and q and g: return DatasetSplits(tr,q,g,len({s.pid for s in tr}),name,root)
    train=_find_dir(root,['bounding_box_train','train','training','boundingbox_train'])
    query=_find_dir(root,['query','probe'])
    gallery=_find_dir(root,['bounding_box_test','gallery','boundingbox_test'])
    if not (train and query and gallery):
        raise RuntimeError(f'Could not discover train/query/gallery under {root}. Found train={train}, query={query}, gallery={gallery}. For CUHK03/CUHK01/VIPeR, prepare the manuscript-matched protocol as explicit train/query/gallery folders or use protocol=manifest:<json>.')
    tr=_scan(train,True); q=_scan(query,False); g=_scan(gallery,False)
    if not tr or not q or not g: raise RuntimeError(f'Empty split under {root}: train={len(tr)}, query={len(q)}, gallery={len(g)}')
    return DatasetSplits(tr,q,g,len({s.pid for s in tr}),name,root)
