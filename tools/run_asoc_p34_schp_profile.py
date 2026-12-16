#!/usr/bin/env python
"""P34 parser closure: profile official Pascal SCHP and compare existing caches.
No training, no cache writes, no dependency installation or model downloads.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, math, os, platform, statistics, subprocess, sys, time, traceback, types, zipfile
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
OUT=ROOT/'runs/AARL_ASOC_REVISION/P34_SCHP_PROFILE'
WEIGHT='exp-schp-201908270938-pascal-person-part.pth'
BLOBS={'README.md':'5a42a79d839f4e1de50201e38650bbfd40e2958b','simple_extractor.py':'ae7e4249caf9ca8c730e6f1fd4161c5c0d916aec','networks/AugmentCE2P.py':'b5d2c7f88e51dbde32c551ba933647a137395147','datasets/simple_extractor_dataset.py':'3a00204779cba946d035e20a3bea9521f0577686','utils/transforms.py':'1442a728938ca19fcb4ac21ae6588266df45631c','modules/bn.py':'a794698867e89140a030d550d832e6fa12561c8b'}
SIZE=np.array([512,512]); MEAN=torch.tensor([.406,.456,.485])[:,None,None];STD=torch.tensor([.225,.224,.229])[:,None,None]

def write(out,name,obj):
    p=out/name;temp=p.with_suffix('.tmp');temp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8');os.replace(temp,p)

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def blob(p):
    # Git blob hashes from the inspected public source. Normalize CRLF only for comparison.
    b=p.read_bytes().replace(b'\r\n',b'\n');return hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()

REQUIRED_SOURCE = ('networks/AugmentCE2P.py','datasets/simple_extractor_dataset.py','utils/transforms.py','modules/bn.py')
# Explicit code-only snapshot: no images, output caches, weights, or user spreadsheets.
EXTRA_SOURCE = ('networks/__init__.py','modules/__init__.py','modules/functions.py',
                'modules/src/inplace_abn.cpp','modules/src/inplace_abn_cpu.cpp',
                'modules/src/inplace_abn_cuda.cu','modules/src/inplace_abn_cuda_half.cu',
                'modules/src/inplace_abn.h','modules/src/inplace_abn_cuda.cuh',
                'modules/src/utils.h','modules/src/utils.cuh',
                'environment.yaml','requirements.txt')

# Reviewed local snapshot from P34R1; exact normalized source fingerprints.
REVIEWED_LOCAL = {'datasets/simple_extractor_dataset.py': '95249f91372a11d14ad808a558b4b012573d7cb5', 'modules/__init__.py': '8a098dee5911f3613d320d23db37bc401cf57fa4', 'modules/bn.py': 'a794698867e89140a030d550d832e6fa12561c8b', 'modules/functions.py': '06218ccf5dbcae36d01def36d30da93751f408c0', 'modules/src/inplace_abn.cpp': '0a6b1128cc20cbfc476134154e23e5869a92b856', 'modules/src/inplace_abn.h': '17afd1196449ecb6376f28961e54b55e1537492f', 'modules/src/inplace_abn_cpu.cpp': 'ffc6d38c52ea31661b8dd438dc3fe1958f50b61e', 'modules/src/inplace_abn_cuda.cu': 'b157b06d47173d1645c6a40c89f564b737e84d43', 'modules/src/inplace_abn_cuda_half.cu': 'bb63e73f9d90179e5bd5dae5579c4844da9c25e2', 'networks/AugmentCE2P.py': 'c38c71e25aca1ec99cd3733806b536e156044a7e', 'networks/__init__.py': '0fce5b997eb2567e2dfc894d4e75ea4a6e3f0e72', 'simple_extractor.py': '272680358dbf3f11919e00dba5e9dabc742a9a9f', 'utils/transforms.py': '1442a728938ca19fcb4ac21ae6588266df45631c'}
REVIEWED_WEIGHT = '3b03d343c39fb0696f75d45c44c67b2fc23f5d0bf0925a82c0465e415799fa85'
REVIEWED_AUDIT_SHA256 = '976ccf6276ca8cdaa1e0fa776d2488b540e512ae25ddf88daa26dc9447fefa45'

def source_record(repo,out):
    result={}
    snapshot=out/'schp_source_snapshot.zip'
    with zipfile.ZipFile(snapshot,'w',zipfile.ZIP_DEFLATED) as z:
        for path in sorted(set(BLOBS)|set(EXTRA_SOURCE)):
            p=repo/path;expected=BLOBS.get(path)
            if not p.is_file():
                result[path]={'present':False,'inspected_blob':expected,'matches':False if expected else None}
                continue
            # Snapshot and hash the same bytes, without importing local source.
            b=p.read_bytes();lf=b.replace(b'\r\n',b'\n')
            actual=hashlib.sha1(b'blob '+str(len(lf)).encode()+b'\0'+lf).hexdigest()
            z.writestr(path,b)
            result[path]={'present':True,'size_bytes':len(b),'sha256':hashlib.sha256(b).hexdigest(),
                          'git_blob_lf':actual,'inspected_blob':expected,'matches':actual==expected if expected else None}
    return result

def require_inspected_source(result, weight_sha=None):
    # Do not accept arbitrary changed files or mixed upstream/local variants.
    mismatches=[path for path,expected in REVIEWED_LOCAL.items()
                if result.get(path,{}).get('git_blob_lf')!=expected]
    if mismatches:
        raise RuntimeError('Local SCHP source requires review: '+', '.join(mismatches)+'. See source.json and schp_source_snapshot.zip; profiling has not started.')
    if weight_sha!=REVIEWED_WEIGHT:
        raise RuntimeError('Local SCHP checkpoint differs from reviewed P34R1 fingerprint; profiling has not started.')
    return 'reviewed_local_p34r1'

def choose_paths(a):
    roots=[ROOT.parent/'Self-Correction-Human-Parsing',ROOT/'Self-Correction-Human-Parsing',ROOT.parent/'models'/'Self-Correction-Human-Parsing']
    repos=[a.schp_root.resolve()] if a.schp_root else [x for x in roots if (x/'networks/AugmentCE2P.py').is_file()]
    if len(repos)!=1:raise RuntimeError('Specify -SCHPRoot: found '+str(repos))
    repo=repos[0]
    if a.weights:weights=a.weights.resolve()
    else:
        candidates=set()
        for base in (repo,ROOT.parent/'models',ROOT/'checkpoints'):
            if base.is_dir():candidates.update(p.resolve() for p in base.rglob(WEIGHT) if p.is_file())
        if len(candidates)!=1:raise RuntimeError('Specify -ParserWeights: found '+str(sorted(map(str,candidates))))
        weights=candidates.pop()
    if not weights.is_file():raise FileNotFoundError(weights)
    return repo,weights

class EvalABN(nn.Module):
    """Inference-only equivalent formula, not original fused kernel/runtime."""
    def __init__(self,num_features,eps=1e-5,momentum=.1,affine=True,activation='leaky_relu',slope=.01):
        super().__init__();self.eps=eps;self.activation=activation;self.slope=slope
        self.register_buffer('running_mean',torch.zeros(num_features));self.register_buffer('running_var',torch.ones(num_features))
        self.register_parameter('weight',nn.Parameter(torch.ones(num_features)) if affine else None)
        self.register_parameter('bias',nn.Parameter(torch.zeros(num_features)) if affine else None)
    def forward(self,x):
        if self.training:raise RuntimeError('EvalABN is inference only')
        w=self.weight.abs()+self.eps if self.weight is not None else None
        x=F.batch_norm(x,self.running_mean,self.running_var,w,self.bias,False,0.,self.eps)
        if self.activation=='leaky_relu':return F.leaky_relu(x,self.slope,inplace=True)
        if self.activation=='elu':return F.elu(x,inplace=True)
        if self.activation=='relu':return F.relu(x,inplace=True)
        if self.activation=='none':return x
        raise ValueError(self.activation)

def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def load_parser(repo,weights,mode):
    old=sys.modules.get('modules');sys.path.insert(0,str(repo))
    try:
        if mode=='portable':
            shim=types.ModuleType('modules');shim.InPlaceABNSync=EvalABN;sys.modules['modules']=shim
        elif old is not None:raise RuntimeError('Unexpected existing modules import; native import would be ambiguous')
        arch=load_module('_asoc_schp_arch',repo/'networks/AugmentCE2P.py')
        model=arch.resnet101(num_classes=7,pretrained=None).eval()
    finally:
        sys.path.pop(0)
        if old is not None:sys.modules['modules']=old
        else:sys.modules.pop('modules',None)
    payload=torch.load(weights,map_location='cpu',weights_only=True)
    state=payload['state_dict'];state={k[7:] if k.startswith('module.') else k:v for k,v in state.items()}
    model.load_state_dict(state,strict=True);model.requires_grad_(False)
    return model,load_module('_asoc_schp_transforms',repo/'utils/transforms.py')

def preprocess(path,tf):
    import cv2
    img=cv2.imread(str(path),cv2.IMREAD_COLOR)
    if img is None:raise RuntimeError('Unreadable image '+str(path))
    h,w=img.shape[:2];center=np.array([(w-1)*.5,(h-1)*.5],np.float32);side=max(w-1,h-1);scale=np.array([side,side],np.float32)
    mat=tf.get_affine_transform(center,scale,0,SIZE)
    x=cv2.warpAffine(img,mat,(512,512),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(0,0,0))
    x=torch.from_numpy(x.transpose(2,0,1).copy()).float().div_(255);return (x-MEAN)/STD,(center,scale,w,h)

def predict(model,tf,path,device):
    x,meta=preprocess(path,tf);out=model(x.unsqueeze(0).to(device))[0][-1]
    y=F.interpolate(out,size=(512,512),mode='bilinear',align_corners=True)[0].permute(1,2,0).contiguous().cpu().numpy()
    z=tf.transform_logits(y,*meta,input_size=SIZE)
    if z.shape!=(meta[3],meta[2],7) or not np.isfinite(z).all():raise RuntimeError('Unexpected logits')
    return z

def decode(z):
    # Mirror AARL ParsingCache seven-channel numeric-array decoding.
    if z.min()<0 or z.max()>1.0001 or not np.allclose(z.sum(-1).mean(),1.,atol=.05):
        e=np.exp(z-z.max(-1,keepdims=True));z=e/e.sum(-1,keepdims=True)
    return z.argmax(-1).astype(np.uint8),np.clip(z.max(-1),0,1).astype(np.float32)

def compare(logits,lab,conf):
    l,c=decode(logits)
    if l.shape!=lab.shape or c.shape!=conf.shape:return {'same_shape':False,'online_shape':list(l.shape),'cached_shape':list(lab.shape)}
    return {'same_shape':True,'label_agreement':float((l==lab).mean()),'foreground_agreement':float(((l>0)==(lab>0)).mean()),'confidence_mae':float(np.abs(c-conf).mean()),'online_background_fraction':float((l==0).mean()),'cached_background_fraction':float((lab==0).mean())}

def macs(model,x):
    counts={};hooks=[]
    def hook(name):
        def cb(m,inp,out):counts[name]=counts.get(name,0)+out.numel()*(m.in_channels//m.groups)*math.prod(m.kernel_size)
        return cb
    try:
        for n,m in model.named_modules():
            if isinstance(m,nn.Conv2d):hooks.append(m.register_forward_hook(hook(n)))
        model(x)
    finally:
        for h in hooks:h.remove()
    return {'conv_macs':sum(counts.values()),'by_module':counts,'scope':'convolutions only, count each invocation; excludes all other ops'}

def sync(d):
    if d.type=='cuda':torch.cuda.synchronize(d)

def measure(fn,d,warm,n):
    for _ in range(warm):fn()
    sync(d)
    base=None
    if d.type=='cuda':base=torch.cuda.memory_allocated(d);torch.cuda.reset_peak_memory_stats(d)
    t=[]
    for i in range(n):
        sync(d);start=time.perf_counter();fn();sync(d);t.append((time.perf_counter()-start)*1000)
    peak=torch.cuda.max_memory_allocated(d) if base is not None else None
    return {'n':n,'mean_ms':statistics.mean(t),'median_ms':statistics.median(t),'p95_ms':sorted(t)[math.ceil(.95*n)-1],'peak_allocated_bytes':peak,'resident_allocated_bytes':base,'incremental_peak_bytes':peak-base if peak is not None else None}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--schp-root',type=Path);p.add_argument('--weights',type=Path);p.add_argument('--output',type=Path,default=OUT);p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto');p.add_argument('--mode',choices=['portable','native'],default='portable');p.add_argument('--samples',type=int,default=16);p.add_argument('--dino-repo',type=Path,default=ROOT.parent/'dinov3');p.add_argument('--dino-weights',type=Path);p.add_argument('--parser-only',action='store_true');p.add_argument('--audit-only',action='store_true',help='Collect local source and checkpoint fingerprints, without importing parser or running inference');a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True);os.chdir(ROOT)
    # No stale data in the bundle after failed reruns.
    files=['status.json','source.json','environment.json','parser_profile.json','online_profile.json']
    write(out,'status.json',{'status':'RUNNING'})
    emitted=['status.json']
    def emit(name,obj):write(out,name,obj);emitted.append(name)
    try:
        if not 1<=a.samples<=32:raise ValueError('--samples must be between 1 and 32')
        repo,weights=choose_paths(a);src=source_record(repo,out);emitted.append('schp_source_snapshot.zip');weight_sha=sha(weights)
        emit('source.json',{'repo':str(repo),'files':src,'weights':str(weights),'weights_sha256':weight_sha,'reviewed_audit_sha256':REVIEWED_AUDIT_SHA256,'reviewed_local_source_matches':{path:src.get(path,{}).get('git_blob_lf')==expected for path,expected in REVIEWED_LOCAL.items()},'reviewed_local_checkpoint_matches':weight_sha==REVIEWED_WEIGHT,'weight_name_matches_release':weights.name==WEIGHT,'historical_generation_verified':False,'mode':a.mode,'note':'User identifies SCHP Pascal; local checkpoint hash recorded, not compared to publisher hash; sampled agreement is not full historical proof.'})
        if a.audit_only:
            write(out,'status.json',{'status':'AUDIT_ONLY','profiling_performed':False,'required_source_mismatches':[path for path in REQUIRED_SOURCE if not src[path]['matches']]})
            return
        variant=require_inspected_source(src,weight_sha)
        print("[P34R2] Reviewed local source and checkpoint verified",flush=True)
        # Device selection probes actual execution; explicit CUDA never silently falls back.
        d=torch.device('cpu');reason=None
        if a.device!='cpu':
            try:
                if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
                torch.ones(8,device='cuda').sum().item();torch.cuda.synchronize();d=torch.device('cuda')
            except Exception as exc:
                if a.device=='cuda':raise
                reason=str(exc)
        if a.mode=='native' and d.type!='cuda':raise RuntimeError('Native legacy mode requires CUDA; use portable for CPU')
        emit('environment.json',{'torch':str(torch.__version__),'cuda':torch.version.cuda,'device':str(d),'gpu':torch.cuda.get_device_name(d) if d.type=='cuda' else None,'python':platform.python_version(),'platform':platform.platform(),'cpu_threads':torch.get_num_threads(),'tf32_matmul':torch.backends.cuda.matmul.allow_tf32,'tf32_cudnn':torch.backends.cudnn.allow_tf32,'fallback_reason':reason,'mode':a.mode,'source_variant':variant})
        model,tf=load_parser(repo,weights,a.mode);model.to(d).eval()
        print('[P34R2] Parser loaded; profiling on '+str(d),flush=True)
        with torch.inference_mode():
            x=torch.zeros(1,3,512,512,device=d);m=macs(model,x);params=sum(v.numel() for v in model.parameters());
            if params!=66717246 or m['conv_macs']!=87296770048:raise RuntimeError(f'Unexpected architecture counts: {params}, {m["conv_macs"]}')
            warm,n=(10,50) if d.type=='cuda' else (1,3)
            result={'parameters':params,'parameter_bytes':sum(v.numel()*v.element_size() for v in model.parameters()),'buffers_bytes':sum(v.numel()*v.element_size() for v in model.buffers()),'operations':m,'resident_forward_batch1':measure(lambda:model(x),d,warm,n),'mode':a.mode,'input':[1,3,512,512]}
            emit('parser_profile.json',result);del x
            if not a.parser_only:
                # Import the existing verified P32 loader and reference machinery only after SCHP construction.
                from tools import run_asoc_p32_profile as p32
                from aarl_reid.data.discovery import discover_dataset
                from aarl_reid.data.parsing_cache import ParsingCache,discover_parsing_cache
                from aarl_reid.data.transforms import PairedEvalTransform
                from PIL import Image
                p26,p27,p29=p32.p26,p32.p27,p32.p29
                weights_dino=(a.dino_weights or ROOT.parent/'models/dinov3'/p26.WEIGHT_NAME).resolve();repo_dino=a.dino_repo.resolve();assets=p26.asset_proof(repo_dino,weights_dino)
                encoder=torch.hub.load(str(repo_dino),'dinov3_vitb16',source='local',pretrained=False)
                encoder.load_state_dict(torch.load(weights_dino,map_location='cpu',weights_only=True),strict=True);encoder.requires_grad_(False).eval()
                if p26.fingerprint(encoder)!=p26.REF_ENCODER:raise RuntimeError('Public encoder mismatch')
                online={}
                for name in p27.REFS:
                    print('[P34R2] Online pipeline and cache comparison: '+name,flush=True)
                    spec,ref,_=p27.verify_reference(name,assets);cfg=spec['configs']['fixed_orth'];ds=cfg['dataset'];pc=cfg['parser'];splits=discover_dataset(ds['root'],ds['name'],ds.get('protocol','auto'))
                    proto=p32.p18.official_protocol(splits) if name=='market1501' else p32.p19.official_protocol(splits,out/'occludedduke_overlap_audit.json')
                    if proto!=spec['protocol']:raise RuntimeError('Dataset protocol changed')
                    cache=ParsingCache(discover_parsing_cache(splits.root,pc.get('cache_root')),confidence_root=pc.get('confidence_root'),source_schema=pc.get('source_schema','seven_part'),allow_unit_confidence=False,require_split_local_logits=pc.get('require_split_local_logits',False))
                    # Subset of P32's deterministic sample indices (same query order).
                    ids=[i*31//max(1,a.samples-1) for i in range(a.samples)]
                    samples=[splits.query[i*(len(splits.query)-1)//31] for i in ids]
                    final=p27.REFS[name][0]/'arms/fixed_orth/final.pt';digest=ref['fixed_orth']['checkpoint_sha256']
                    if sha(final)!=digest:raise RuntimeError('Checkpoint changed')
                    reid=p26.build(cfg,splits.num_train_ids,encoder);payload=torch.load(final,map_location='cpu',weights_only=True);p26.check_payload(payload,cfg,splits.num_train_ids);reid.load_state_dict(payload['model'],strict=True);del payload;reid.eval().to(d)
                    def route(s):
                        z=predict(model,tf,s.path,d);lab,conf=decode(z)
                        with Image.open(s.path) as im:args=PairedEvalTransform(256,128)(im.convert('RGB'),lab,conf)
                        y=p32.descriptor(reid,tuple(t.unsqueeze(0).to(d) for t in args),True).cpu()
                        if y.shape!=(1,2048) or not torch.isfinite(y).all():raise RuntimeError('Invalid descriptor')
                        return y
                    for s in samples[:2]:route(s)
                    records=[];t_parse=[];t_full=[];sync(d)
                    if d.type=='cuda':torch.cuda.reset_peak_memory_stats(d)
                    for s in samples:
                        sync(d);start=time.perf_counter();z=predict(model,tf,s.path,d);sync(d);t_parse.append((time.perf_counter()-start)*1000)
                        lab,conf=cache.load(s.path);r=compare(z,lab,conf);r['image']=str(s.path);records.append(r);del z
                    # Measure the complete serial route with both networks resident, no cache read/write.
                    if d.type=='cuda':torch.cuda.reset_peak_memory_stats(d)
                    for s in samples:
                        sync(d);start=time.perf_counter();route(s);sync(d);t_full.append((time.perf_counter()-start)*1000)
                    online[name]={'checkpoint_sha256':digest,'cache_comparison':records,'parser_file_to_logits':p32.distribution(t_parse),'online_file_to_cpu_descriptor':p32.distribution(t_full),'both_models_peak_allocated_bytes':torch.cuda.max_memory_allocated(d) if d.type=='cuda' else None,'scope':'warm sampled query inputs, serial parser + in-memory maps + ReID; no file cache, detector, or gallery search; portable/native mode as recorded'}
                    emit('online_profile.json',online);del reid;encoder.cpu()
                    if d.type=='cuda':torch.cuda.empty_cache()
        write(out,'status.json',{'status':'PASS','source_variant':variant,'mode':a.mode,'parser_only':a.parser_only,'historical_generation_verified':False})
    except Exception:
        write(out,'status.json',{'status':'FAIL','traceback':traceback.format_exc()});raise
    finally:
        with zipfile.ZipFile(out/'analysis_bundle.zip','w',zipfile.ZIP_DEFLATED) as z:
            for f in sorted(set(emitted)):
                if (out/f).is_file():z.write(out/f,f)
        print('ANALYSIS_BUNDLE='+str(out/'analysis_bundle.zip'),flush=True)

if __name__=='__main__':main()
