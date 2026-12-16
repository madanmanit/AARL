"""Strict target protocol construction; no label inference from retrieval results."""
from __future__ import annotations
import hashlib, json, re
from collections import Counter, defaultdict
from pathlib import Path
from aarl_reid.data.discovery import DatasetSplits, ReIDSample, IMG_EXT as BASE_IMG_EXT

# Occluded-REID is distributed as TIFF; PIL and OpenCV both support it.
IMG_EXT = BASE_IMG_EXT | {'.tif', '.tiff'}

TARGETS = {'occludedreid':(200,1000,1000,5), 'partialreid':(60,300,300,5),
           'partialilids':(119,119,119,1), 'pduke':(634,2163,9053,None)}
PDUKE_TRAIN_COUNTS=(12925,12927)
PDUKE_TRAIN_IDS=665
ALIASES={'occludedreid':{'occludedreid'}, 'partialreid':{'partialreid','partialreiddataset','partialreiddata'},
         'partialilids':{'partialilids','partialilidsreid','partialilidsdataset'},
         'pduke':{'pduke','pdukemtmc','pdukemtmcreid'}}
# Explicit user-confirmed directories take priority over any historical copies.
CONFIRMED_ROOTS={'occludedreid':'Occluded_REID','partialreid':'partial_dataset/Partial_REID',
                 'partialilids':'partial_dataset/PartialiLIDS','pduke':'P-DukeMTMC-reid'}
Q={'query','probe','occludedbody','occluded','partialbody','partial','partialimages','occludedimages','occludedperson','partialperson','partialimg','occludedimg','occludedbodyimages','partialbodyimages','occludedpersons','partialpersons','queryimages','probeimages','occludedimage','partialimage','partialbodyimage'}
G={'gallery','boundingboxtest','wholebody','whole','fullbody','full','holistic','wholeimages','fullimages','wholeperson','fullperson','wholeimg','fullimg','wholebodyimages','fullbodyimages','holisticimages','galleryimages','wholebodyimage','fullbodyimage','wholeimage','fullimage'}
T={'train','training','boundingboxtrain'}

def norm(s): return re.sub(r'[^a-z0-9]','',s.lower())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def digest(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def images(d):
    return sorted(p for p in d.rglob('*') if p.is_file() and p.suffix.lower() in IMG_EXT and not any('logits' in norm(x) or 'mask' in norm(x) or 'parsing' in norm(x) for x in p.relative_to(d).parts[:-1]))
def resolve_root(base,name):
    # Prefer the exact user-confirmed dataset directories, not historical copies.
    if not base.is_dir():raise FileNotFoundError(base)
    if norm(base.name) in ALIASES[name]:return base.resolve()
    preferred=base/CONFIRMED_ROOTS[name]
    if preferred.is_dir():return preferred.resolve()
    # The user confirmed these paths; do not silently substitute another copy.
    raise RuntimeError(f'{name}: confirmed dataset directory missing: {preferred}')

def child(base,aliases):
    ds=[p for p in base.iterdir() if p.is_dir() and norm(p.name) in aliases]
    if len(ds)>1:raise RuntimeError(f'Ambiguous split under {base}: {ds}')
    return ds[0] if ds else None

def locate(root,name):
    candidates=[]
    # Look through named wrappers only; never pick arbitrary numeric ID folders.
    bases=[root];level=[root]
    for _ in range(3):
        level=[p for b in level for p in b.iterdir() if p.is_dir() and norm(p.name) in ALIASES[name]|{'test','testing','dataset','images','data'}]
        bases.extend(level)
    for b in bases:
        q,g=child(b,Q),child(b,G)
        if q and g:candidates.append((b,q,g))
        test=child(b,{'test','testing'})
        if test:
            q,g=child(test,Q),child(test,G)
            if q and g:candidates.append((b,q,g))
    # same actual split may be found through parent and test; prefer parent containing train.
    uniq={}
    for b,q,g in candidates:
        k=(q.resolve(),g.resolve());t=child(b,T)
        if k not in uniq or t:uniq[k]=(t,q,g)
    if len(uniq)!=1:raise RuntimeError(f'{name}: ambiguous or missing query/gallery layout: {list(uniq)}')
    t,q,g=next(iter(uniq.values()))
    if name=='pduke' and t is None:raise RuntimeError('P-Duke official train directory missing')
    return {'train':t if name=='pduke' else None,'query':q,'gallery':g}

def parse_pid(p,folder,name):
    rel=p.relative_to(folder)
    # For small datasets, identity directories are authoritative if numeric.
    for x in rel.parts[:-1]:
        if re.fullmatch(r'\d+',x):return int(x)
    m=re.match(r'^(?:person[_-]?|pid[_-]?|p)?(\d+)(?=$|[_\-.cC])',p.stem,re.I)
    if not m:raise ValueError(f'Unrecognized identity filename: {rel}')
    return int(m.group(1))
def scan(folder,name,split):
    rows=[]
    if folder is None:return rows
    for p in images(folder):
        if not p.resolve().is_relative_to(folder.resolve()):raise ValueError('Image escapes split')
        if re.match(r'^-1[_-]',p.stem):continue
        pid=parse_pid(p,folder,name)
        # Released partial/whole benchmark protocol retains all same-ID positives.
        # Split-side IDs are synthetic evaluation labels, not physical camera IDs.
        cam=1 if split=='gallery' else 0
        rows.append((p.resolve(),pid,cam))
    return rows


def audit_partial_lists(root,raw):
    """Check path-bearing release lists against folder membership, without guessing labels.

    Unknown list formats remain explicitly unverified. A recognizable conflicting
    list is a hard block; never silently replace the released candidate set.
    """
    result={}
    for split,filename in [('query','Probe.txt'),('gallery','Gallery.txt')]:
        f=root/filename
        if not f.is_file():
            result[split]={'status':'MISSING','file':filename};continue
        b=f.read_bytes(); text=b.decode('utf-8-sig',errors='replace'); lines=[x.strip() for x in text.splitlines() if x.strip() and not x.lstrip().startswith('#')]
        paths=[p for p,_,_ in raw[split]]; rel={p.relative_to(root).as_posix().casefold():p for p in paths}; by_name=defaultdict(list)
        for p in paths:by_name[p.name.casefold()].append(p)
        matched=[];unparsed=[];unmatched=[]
        for line in lines:
            tokens=re.findall(r'[^\s,;"\']+\.(?:jpe?g|png|bmp|ppm|tiff?)\b',line,re.I)
            if not tokens:unparsed.append(line);continue
            for token in tokens:
                t=token.replace('\\','/').casefold().lstrip('./'); candidates=[p for k,p in rel.items() if t==k or t.endswith('/'+k)]
                if not candidates:candidates=by_name.get(t.rsplit('/',1)[-1],[])
                if len(candidates)==1:matched.append(candidates[0])
                else:unmatched.append(token)
        info={'file':filename,'sha256':hashlib.sha256(b).hexdigest(),'nonempty_lines':len(lines),'matched_entries':len(matched),'unparsed_lines':len(unparsed),'unmatched_examples':unmatched[:10],'unparsed_examples':unparsed[:10]}
        if not matched and not unmatched:info['status']='UNRECOGNIZED_FORMAT'
        elif unmatched or set(matched)!=set(paths) or len(matched)!=len(set(matched)):
            info['status']='CONFLICT';raise RuntimeError('Partial-REID release list conflicts with folder membership: '+json.dumps(info))
        else:info['status']='VERIFIED_MEMBERSHIP' if not unparsed else 'MEMBERSHIP_MATCH_WITH_UNPARSED_LINES'
        result[split]=info
    return result

def build_protocol(root,name,manifest=None):
    root=root.resolve()
    if manifest:
        obj=json.loads(Path(manifest).read_text(encoding='utf-8'))
        if obj.get('dataset')!=name:raise ValueError('Manifest dataset mismatch')
        raw={s:[] for s in ('train','query','gallery')}
        for s in raw:
            for r in obj.get(s,[]):
                p=(root/r['path']).resolve()
                if not p.is_relative_to(root) or not p.is_file() or p.suffix.lower() not in IMG_EXT:raise ValueError(f'Invalid manifest image {p}')
                pid=int(r['pid']);cam=1 if s=='gallery' else 0
                if pid<0:raise ValueError('Invalid manifest PID/camera')
                raw[s].append((p,pid,cam))
        layout='explicit user-verified manifest'
    else:
        dirs=locate(root,name);raw={s:scan(d,name,s) for s,d in dirs.items()};layout={s:str(d.relative_to(root)) if d else None for s,d in dirs.items()}
    ids,nq,ng,per=TARGETS[name];tr,q,g=(raw[s] for s in ('train','query','gallery'));tc,qc,gc=(Counter(x[1] for x in seq) for seq in (tr,q,g))
    if (len(q),len(g),len(qc),len(gc))!=(nq,ng,ids,ids) or set(qc)!=set(gc):raise RuntimeError(f'{name}: unexpected counts/IDs query={len(q)}/{len(qc)}, gallery={len(g)}/{len(gc)}; expected {nq}/{ids}, {ng}/{ids}')
    if per and (set(qc.values())!={per} or set(gc.values())!={per}):raise RuntimeError('Unexpected images per identity')
    if name=='pduke':
        if len(tr) not in PDUKE_TRAIN_COUNTS or len(tc)!=PDUKE_TRAIN_IDS:raise RuntimeError(f'Unexpected P-Duke train split: {len(tr)}/{len(tc)}')
        # Released train/test folders may use split-local numbering. Raw numeric
        # overlap does not establish physical identity overlap. Keep the official
        # split, record the overlap and check all cross-split byte duplicates.
        # An explicit manifest is not presumed to have independent namespaces.
        if set(tc)&set(qc) and (manifest or not isinstance(layout,dict) or not layout.get('train') or norm(Path(layout['train']).name)!='train' or norm(Path(layout['query']).parent.name)!='test' or norm(Path(layout['gallery']).parent.name)!='test'):
            raise RuntimeError('Overlapping P-Duke labels outside the expected released train/test layout; supply verified disjoint identity mapping')
    elif tr:raise RuntimeError('Test-only protocol must have no target training')
    gallery_cams=defaultdict(set)
    for _,pid,cam in g:gallery_cams[pid].add(cam)
    if any(not(gallery_cams[pid]-{cam}) for _,pid,cam in q):raise RuntimeError('Query without eligible positive')
    rows={};seen_paths=set();by_hash=defaultdict(list)
    for s,seq in raw.items():
        rows[s]=[]
        for p,pid,cam in seq:
            if p in seen_paths:raise RuntimeError(f'Repeated resolved image path {p}')
            seen_paths.add(p);h=sha(p);row={'path':p.relative_to(root).as_posix(),'pid':pid,'camid':cam,'sha256':h};rows[s].append(row);by_hash[h].append((s,row))
    dup=[];unsafe=[]
    for h,group in by_hash.items():
        if len(group)<2:continue
        ss={s for s,_ in group};pp={r['pid'] for _,r in group};cc={r['camid'] for _,r in group}
        if len(pp)>1 or ('train' in ss and len(ss)>1) or ({'query','gallery'}<=ss):
            unsafe.append({'sha256':h,'members':[[s,r] for s,r in group]});continue
        dup.append({'sha256':h,'members':[[s,r] for s,r in group]})
    if unsafe:raise RuntimeError('Unsafe byte duplicate groups: '+json.dumps(unsafe,sort_keys=True))
    report={'dataset':name,'layout':layout,'counts':{s:len(v) for s,v in raw.items()},'ids':{s:len({x[1] for x in v}) for s,v in raw.items()},'eligible_queries':nq,'camera_policy':'disjoint query/gallery protocol-side IDs; all same-ID gallery positives retained; not physical camera labels','duplicates':dup,'rows':rows}
    if name=='partialreid':report['release_list_audit']=audit_partial_lists(root,raw)
    if name=='pduke':
        report['train_test_identity_policy']={'raw_numeric_overlap_count':len(set(tc)&set(qc)), 'raw_numeric_overlap':sorted(set(tc)&set(qc)), 'basis':'Released train/test folders and published split counts; split-local label namespaces assumed for official layout; physical identity disjointness is not independently verified from source identity mappings.', 'cross_split_byte_duplicates':0}
    relabel={pid:i for i,pid in enumerate(sorted(tc))}
    seq={s:[ReIDSample(p,relabel[pid] if s=='train' else pid,cam,p.name) for p,pid,cam in v] for s,v in raw.items()}
    return DatasetSplits(seq['train'],seq['query'],seq['gallery'],len(tc),name,root),report
