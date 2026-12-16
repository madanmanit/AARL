from __future__ import annotations
from pathlib import Path
import hashlib, json, os, shutil, zipfile, time


def ensure_dir(path): Path(path).mkdir(parents=True,exist_ok=True); return Path(path)
def write_json(path,obj):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(obj,indent=2,default=str),encoding='utf-8')
def sha256_file(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def pack_analysis(run_dir,zip_path):
    run=Path(run_dir); out=Path(zip_path); out.parent.mkdir(parents=True,exist_ok=True)
    files=[p for p in run.rglob('*') if p.is_file() and p.resolve()!=out.resolve() and p.suffix not in {'.pth','.pt','.ckpt'}]
    manifest=[]
    for p in files:
        rel=p.relative_to(run).as_posix(); manifest.append({'source':str(p),'bundle_path':rel,'bytes':p.stat().st_size,'sha256':sha256_file(p)})
    tmp=run/'.analysis_manifest.json'; tmp.write_text(json.dumps({'created_unix':time.time(),'run_dir':str(run),'files':manifest},indent=2),encoding='utf-8')
    try:
        with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            z.write(tmp,'analysis_bundle/manifest.json')
            for p in files: z.write(p,'analysis_bundle/'+p.relative_to(run).as_posix())
    finally:
        tmp.unlink(missing_ok=True)
    return out
