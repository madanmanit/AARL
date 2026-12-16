from __future__ import annotations
from pathlib import Path
import warnings
import numpy as np


class ParsingCache:
    """Read precomputed SCHP/person-part cache entries.

    Canonical cache entries are either .npz(label_map, confidence_map), a dict-like
    .npy with those keys, a 2-channel array [2,H,W]/[H,W,2], or a 7-class
    probability/logit tensor. Plain 2-D labels are accepted only when
    allow_unit_confidence=True because the canonical AARL method expects confidence.
    """
    def __init__(self, root, confidence_root=None, source_schema='seven_part', allow_unit_confidence=False, require_split_local_logits=False):
        self.root=Path(root)
        self.confidence_root=Path(confidence_root) if confidence_root else None
        self.source_schema=source_schema
        self.allow_unit_confidence=allow_unit_confidence
        self.require_split_local_logits=bool(require_split_local_logits)
        if not self.root.exists(): raise FileNotFoundError(self.root)
        self._index=self._build_index(self.root)
        self._conf_index=self._build_index(self.confidence_root) if self.confidence_root else {}

    @staticmethod
    def _build_index(root):
        if root is None: return {}
        out={}
        for ext in ('*.npz','*.npy'):
            for p in Path(root).rglob(ext):
                out[p.stem.lower()]=p
        return out

    @staticmethod
    def _has_arrays(root):
        root=Path(root)
        return root.is_dir() and (any(root.rglob('*.npy')) or any(root.rglob('*.npz')))

    @staticmethod
    def _casefold_child(root, name):
        root=Path(root)
        if not root.is_dir():
            return None
        target=name.casefold()
        for p in root.iterdir():
            if p.is_dir() and p.name.casefold()==target:
                return p
        return None

    def _split_local_candidate(self, image_name):
        """Resolve <split>Logits/<image_stem>.npy relative to dataset root.

        The established SCHP layout keeps images in e.g. ``query/`` and the
        corresponding arrays in the sibling ``queryLogits/`` directory.  When
        the image path is available, prefer that deterministic mapping before
        falling back to a global stem index.  This also prevents collisions if
        two splits contain the same image stem.
        """
        image_path=Path(image_name)
        if image_path.parent == Path('.'):
            return None
        try:
            rel=image_path.resolve().relative_to(self.root.resolve())
        except (ValueError, OSError):
            try:
                rel=image_path.relative_to(self.root)
            except ValueError:
                # A relative dataset image such as ../dataset/query/x.jpg still
                # carries the split name in its parent; use that as a fallback.
                rel=None
        split_name=(rel.parts[0] if rel is not None and len(rel.parts)>1 else image_path.parent.name)
        if not split_name:
            return None
        logits_dir=self._casefold_child(self.root, f'{split_name}Logits')
        if logits_dir is None:
            return None

        # Preserve any path below the split directory for datasets that nest
        # images, while replacing only the final extension with .npy/.npz.
        tail=Path(*rel.parts[1:]) if rel is not None and len(rel.parts)>1 else Path(image_path.name)
        base=logits_dir/tail
        direct=[base.with_suffix('.npy'), base.with_suffix('.npz'), Path(str(base)+'.npy'), Path(str(base)+'.npz')]
        for p in direct:
            if p.is_file():
                return p
        # Most ReID caches are flat inside <split>Logits even if image paths
        # are nested.  Check the direct stem there before using the global index.
        for ext in ('.npy','.npz'):
            p=logits_dir/f'{image_path.stem}{ext}'
            if p.is_file():
                return p
        return None

    def _find(self,image_name,index=None):
        if index is None:
            direct=self._split_local_candidate(image_name)
            if direct is not None:
                return direct
            if self.require_split_local_logits:
                image_path=Path(image_name)
                split_name=image_path.parent.name
                expected=self.root/f'{split_name}Logits'
                raise FileNotFoundError(
                    f'Strict split-local parser cache is enabled: no cache entry for {image_path.name} '
                    f'under {expected}. Refusing fallback to same-stem caches outside <split>Logits.'
                )
        idx=self._index if index is None else index
        stem=Path(image_name).stem.lower()
        candidates=[stem, stem.replace('.jpg',''), stem.replace('.png','')]
        for c in candidates:
            if c in idx: return idx[c]
        # common cache convention keeps original extension in stem, e.g. image.jpg.npy
        for k,p in idx.items():
            if k==stem or k.startswith(stem+'.') or Path(k).stem==stem:
                return p
        raise FileNotFoundError(f'No parsing cache entry for {image_name} under {self.root}')


    @classmethod
    def _decode_object_dict(cls, d, path):
        """Decode direct or nested dict payloads used by SCHP cache exporters.

        Some legacy split caches wrap the actual label/confidence arrays inside
        ``parsing`` (or a similar container) instead of storing them at the top
        level.  Decode only recognized semantic keys and fail loudly for unknown
        schemas rather than coercing a dict into an ndarray.
        """
        label=None; conf=None

        # Canonical numeric segmentation fields must take precedence over
        # auxiliary metadata.  Several Occluded-Duke cache exporters store a
        # human-readable class-name mapping under ``labels`` while the actual
        # segmentation is in top-level ``label``.  Descending into that
        # metadata dict would incorrectly treat keys 0..N as a nested cache.
        for k in ('label_map','label','mask','segmentation'):
            if k in d and d[k] is not None:
                v=d[k]
                if isinstance(v,dict):
                    label,conf=cls._decode_object_dict(v,path)
                else:
                    label=np.asarray(v)
                break

        # ``labels`` is a legacy numeric-array alias, but it is also commonly
        # used for class-name metadata.  Accept only an array-like payload; a
        # dict here is metadata unless no stronger recognized nested schema is
        # present elsewhere.
        if label is None and 'labels' in d and d['labels'] is not None:
            v=d['labels']
            if not isinstance(v,dict):
                label=np.asarray(v)
        for k in ('confidence_map','confidence','conf','probability'):
            if k in d and d[k] is not None:
                v=d[k]
                if not isinstance(v,dict):
                    conf=np.asarray(v)
                break

        # ``parsing`` is used both as a direct label-array key and as a nested
        # container by historical cache generators.
        if label is None and 'parsing' in d and d['parsing'] is not None:
            v=d['parsing']
            if isinstance(v,dict):
                label,inner_conf=cls._decode_object_dict(v,path)
                if conf is None: conf=inner_conf
            else:
                label=np.asarray(v)

        if label is None:
            for k in ('prediction','result','data','output'):
                v=d.get(k)
                if isinstance(v,dict):
                    try:
                        label,inner_conf=cls._decode_object_dict(v,path)
                    except ValueError:
                        continue
                    if conf is None: conf=inner_conf
                    if label is not None: break

        if label is None:
            keys=', '.join(sorted(map(str,d.keys())))
            raise ValueError(f'Unsupported object-dict parsing cache schema in {path}; keys=[{keys}]')
        if isinstance(label,dict):
            keys=', '.join(sorted(map(str,label.keys())))
            raise ValueError(f'Nested parsing label remained a dict in {path}; keys=[{keys}]')
        return np.asarray(label), (None if conf is None else np.asarray(conf))

    def load(self,image_name):
        p=self._find(image_name)
        obj=np.load(p,allow_pickle=True)
        label=None; conf=None
        if isinstance(obj,np.lib.npyio.NpzFile):
            keys=set(obj.files)
            for k in ('label_map','labels','label','parsing'):
                if k in keys: label=np.asarray(obj[k]); break
            for k in ('confidence_map','confidence','conf','probability'):
                if k in keys: conf=np.asarray(obj[k]); break
            if label is None and len(obj.files)==1: obj=np.asarray(obj[obj.files[0]])
        if label is None and isinstance(obj,np.ndarray) and obj.dtype==object and obj.shape==():
            d=obj.item()
            if isinstance(d,dict):
                label,conf=self._decode_object_dict(d,p)
        if label is None and isinstance(obj,np.ndarray):
            arr=np.asarray(obj)
            if arr.ndim==2:
                label=arr
            elif arr.ndim==3 and arr.shape[0]==2:
                label,conf=arr[0],arr[1]
            elif arr.ndim==3 and arr.shape[-1]==2:
                label,conf=arr[...,0],arr[...,1]
            elif arr.ndim==3 and (arr.shape[0]==7 or arr.shape[-1]==7):
                probs=np.moveaxis(arr,0,-1) if arr.shape[0]==7 else arr
                if probs.min()<0 or probs.max()>1.0001 or not np.allclose(probs.sum(-1).mean(),1.0,atol=.05):
                    z=probs-probs.max(-1,keepdims=True); e=np.exp(z); probs=e/e.sum(-1,keepdims=True)
                label=probs.argmax(-1); conf=probs.max(-1)
            else:
                raise ValueError(f'Unsupported cache array shape {arr.shape} in {p}')
        if conf is None and self.confidence_root:
            cp=self._find(image_name,self._conf_index); conf=np.asarray(np.load(cp,allow_pickle=False))
        if conf is None:
            if not self.allow_unit_confidence:
                raise ValueError(f'{p} contains labels but no confidence map. Set parser.allow_unit_confidence=true only for a deliberate non-canonical fallback.')
            warnings.warn('Using unit parsing confidence; this is not the canonical confidence-aware AARL setup.',RuntimeWarning)
            conf=np.ones_like(label,dtype=np.float32)
        label=np.asarray(label).squeeze().astype(np.int64)
        conf=np.asarray(conf).squeeze().astype(np.float32)
        if label.shape!=conf.shape: raise ValueError(f'label/conf shape mismatch {label.shape} vs {conf.shape} in {p}')
        if self.source_schema!='seven_part':
            raise ValueError(f'Unsupported source_schema={self.source_schema}; canonical AARL requires pre-mapped seven_part cache.')
        if label.min()<0 or label.max()>6: raise ValueError(f'Parser labels must be 0..6; got [{label.min()},{label.max()}] in {p}')
        if not np.isfinite(conf).all() or conf.min()<0 or conf.max()>1.0001: raise ValueError(f'confidence must be finite in [0,1] in {p}')
        return label.astype(np.uint8), np.clip(conf,0,1).astype(np.float32)


def discover_parsing_cache(dataset_root, explicit_root=None):
    if explicit_root:
        p=Path(explicit_root)
        if not p.exists(): raise FileNotFoundError(p)
        return p
    root=Path(dataset_root)

    # Established SPAA/AARL SCHP convention: parser arrays live beside each
    # image split in directories formed by appending "Logits", e.g.
    # bounding_box_trainLogits, queryLogits, bounding_box_testLogits.  Return
    # the dataset root so ParsingCache can deterministically select the sibling
    # cache from the image path.
    if root.is_dir():
        split_logits=[]
        children={p.name.casefold():p for p in root.iterdir() if p.is_dir()}
        for p in children.values():
            if not p.name.casefold().endswith('logits'):
                continue
            split_name=p.name[:-6]
            image_split=children.get(split_name.casefold())
            if image_split is not None and ParsingCache._has_arrays(p):
                split_logits.append(p)
        if split_logits:
            return root

    names=('schp_npy','SCHP_npy','schp','SCHP','parsing_npy','parsing_cache','npy')
    candidates=[]
    for base in (root, root.parent, root.parent.parent if root.parent!=root else root):
        for n in names:
            p=base/n
            if p.is_dir() and any(p.rglob('*.npy')) or (p.is_dir() and any(p.rglob('*.npz'))):
                candidates.append(p)
        for p in base.glob(f'*{root.name}*'):
            if p.is_dir() and ('schp' in p.name.lower() or 'npy' in p.name.lower()) and (any(p.rglob('*.npy')) or any(p.rglob('*.npz'))):
                candidates.append(p)
    uniq=[]
    for p in candidates:
        if p not in uniq: uniq.append(p)
    if len(uniq)==1: return uniq[0]
    if len(uniq)>1:
        raise RuntimeError('Multiple parser-cache candidates found; set parser.cache_root explicitly:\n'+'\n'.join(map(str,uniq)))
    raise FileNotFoundError(f'No SCHP .npy/.npz cache auto-discovered near {root}; set parser.cache_root in YAML or --parser-cache-root.')
