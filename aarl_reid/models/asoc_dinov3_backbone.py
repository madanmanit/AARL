"""P13 adapter; uses only public DINOv3 encoder, never a CIBC model."""
import torch
from torch import nn

class FrozenDinoAARL(nn.Module):
    out_channels=2048
    layer2_channels=512
    def __init__(self,encoder):
        super().__init__()
        self.encoder=encoder.requires_grad_(False).eval()
        self.detail=nn.Sequential(nn.Conv2d(768,512,1,bias=False),nn.BatchNorm2d(512),nn.ReLU())
        self.context=nn.Sequential(nn.Conv2d(768,2048,1,bias=False),nn.BatchNorm2d(2048),nn.ReLU())
    def enable_tail(self,count=4):
        # Eval mode controls stochastic behavior, not autograd. Keep the prefix,
        # embedding and shared final norm frozen; only last four blocks adapt.
        if len(self.encoder.blocks)!=12 or count not in (4,8):
            raise ValueError('AARL requires ViT-B/16 with 12 blocks and a four- or eight-block tail')
        self.encoder.requires_grad_(False)
        for block in self.encoder.blocks[-count:]:block.requires_grad_(True)
        self.tail_trainable=True
        return self
    def train(self,mode=True):
        super().train(mode);self.encoder.eval();return self
    def forward(self,x,return_pyramid=False):
        h,w=x.shape[-2:]
        if h%16 or w%16:raise ValueError('DINOv3 requires multiples of 16')
        # Intermediate and final transformer blocks share the same native grid.
        with torch.set_grad_enabled(torch.is_grad_enabled() and getattr(self,"tail_trainable",False)),torch.autocast(device_type=x.device.type,enabled=False):
            maps=self.encoder.get_intermediate_layers(x.float(),n=[5,11],reshape=True,norm=True)
        if len(maps)!=2 or any(tuple(a.shape)!=(len(x),768,h//16,w//16) for a in maps):
            raise RuntimeError('Unexpected DINOv3 intermediate geometry')
        context=self.context(maps[1].float())
        if return_pyramid:return context,{'layer2':self.detail(maps[0].float()),'layer3':maps[0]}
        return context
