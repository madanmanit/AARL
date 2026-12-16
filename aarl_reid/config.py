from __future__ import annotations
from copy import deepcopy
from pathlib import Path
import yaml


def _parse_value(v: str):
    return yaml.safe_load(v)

def _set_dot(d,key,val):
    cur=d; parts=key.split('.')
    for p in parts[:-1]:
        if p not in cur or not isinstance(cur[p],dict): cur[p]={}
        cur=cur[p]
    cur[parts[-1]]=val

def load_config(path, overrides=None):
    path=Path(path)
    cfg=yaml.safe_load(path.read_text(encoding='utf-8')) or {}
    cfg=deepcopy(cfg)
    for item in overrides or []:
        if '=' not in item: raise ValueError(f'Override must be key=value: {item}')
        k,v=item.split('=',1); _set_dot(cfg,k,_parse_value(v))
    cfg['_config_path']=str(path.resolve())
    return cfg

def save_config(cfg,path):
    c={k:v for k,v in cfg.items() if not k.startswith('_')}
    Path(path).write_text(yaml.safe_dump(c,sort_keys=False),encoding='utf-8')
