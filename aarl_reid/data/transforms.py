from __future__ import annotations
import math, random
import numpy as np
import torch
from PIL import Image
from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode

_MEAN=[0.485,0.456,0.406]; _STD=[0.229,0.224,0.225]

class PairedEvalTransform:
    def __init__(self,height=256,width=128): self.size=(height,width)
    def __call__(self,img,label,conf):
        img=TF.resize(img,self.size,InterpolationMode.BILINEAR,antialias=True)
        li=Image.fromarray(np.asarray(label,dtype=np.uint8)); ci=Image.fromarray(np.asarray(conf,dtype=np.float32),mode='F')
        li=TF.resize(li,self.size,InterpolationMode.NEAREST); ci=TF.resize(ci,self.size,InterpolationMode.BILINEAR,antialias=True)
        rgb=TF.normalize(TF.to_tensor(img),_MEAN,_STD)
        l=torch.from_numpy(np.array(li,dtype=np.int64,copy=True)); c=torch.from_numpy(np.array(ci,dtype=np.float32,copy=True)).clamp_(0,1)
        return rgb,l,c

class PairedTrainTransform:
    def __init__(self,height=256,width=128,pad=10,flip_p=.5,rotation_deg=10,random_erasing_p=0.0,random_erasing_scale=(0.02,0.4),random_erasing_ratio=(0.3,3.3)):
        self.size=(height,width); self.pad=pad; self.flip_p=flip_p; self.rotation_deg=rotation_deg
        self.random_erasing_p=float(random_erasing_p); self.random_erasing_scale=tuple(random_erasing_scale); self.random_erasing_ratio=tuple(random_erasing_ratio)
    def _sample_erasing_rect(self,h,w):
        area=h*w
        for _ in range(10):
            target=random.uniform(*self.random_erasing_scale)*area
            aspect=math.exp(random.uniform(math.log(self.random_erasing_ratio[0]),math.log(self.random_erasing_ratio[1])))
            eh=int(round(math.sqrt(target*aspect))); ew=int(round(math.sqrt(target/aspect)))
            if 0<eh<h and 0<ew<w:
                top=random.randint(0,h-eh); left=random.randint(0,w-ew)
                return top,left,eh,ew
        return None
    def __call__(self,img,label,conf):
        li=Image.fromarray(np.asarray(label,dtype=np.uint8)); ci=Image.fromarray(np.asarray(conf,dtype=np.float32),mode='F')
        img=TF.resize(img,self.size,InterpolationMode.BILINEAR,antialias=True); li=TF.resize(li,self.size,InterpolationMode.NEAREST); ci=TF.resize(ci,self.size,InterpolationMode.BILINEAR,antialias=True)
        if self.pad:
            img=TF.pad(img,self.pad,fill=0); li=TF.pad(li,self.pad,fill=0); ci=TF.pad(ci,self.pad,fill=0)
            h,w=self.size; top=random.randint(0,2*self.pad); left=random.randint(0,2*self.pad)
            img=TF.crop(img,top,left,h,w); li=TF.crop(li,top,left,h,w); ci=TF.crop(ci,top,left,h,w)
        if random.random()<self.flip_p:
            img=TF.hflip(img); li=TF.hflip(li); ci=TF.hflip(ci)
        if self.rotation_deg and self.rotation_deg>0:
            angle=random.uniform(-self.rotation_deg,self.rotation_deg)
            img=TF.rotate(img,angle,InterpolationMode.BILINEAR,fill=0); li=TF.rotate(li,angle,InterpolationMode.NEAREST,fill=0); ci=TF.rotate(ci,angle,InterpolationMode.BILINEAR,fill=0)
        rgb=TF.normalize(TF.to_tensor(img),_MEAN,_STD)
        l=torch.from_numpy(np.array(li,dtype=np.int64,copy=True)); c=torch.from_numpy(np.array(ci,dtype=np.float32,copy=True)).clamp_(0,1)
        if self.random_erasing_p>0 and random.random()<self.random_erasing_p:
            rect=self._sample_erasing_rect(*self.size)
            if rect is not None:
                top,left,eh,ew=rect
                rgb[:,top:top+eh,left:left+ew]=0
                l[top:top+eh,left:left+ew]=0
                c[top:top+eh,left:left+ew]=0
        return rgb,l,c
