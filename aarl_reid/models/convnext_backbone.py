"""ConvNeXt-Tiny with explicit adapters to the original AARL CNN interfaces."""
from torch import nn
from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights

WEIGHTS = ConvNeXt_Tiny_Weights.IMAGENET1K_V1

class ConvNeXtTinyAARL(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.features = convnext_tiny(weights=WEIGHTS if pretrained else None).features
        # Preserve native ConvNeXt stride; expose stride-8 detail and stride-32 context.
        self.detail = nn.Sequential(nn.Conv2d(192,512,1,bias=False), nn.BatchNorm2d(512), nn.ReLU(inplace=True))
        # Native ConvNeXt activations are signed. The adapter makes fixed GeM well-defined.
        self.context = nn.Sequential(nn.Conv2d(768,2048,1,bias=False), nn.BatchNorm2d(2048), nn.ReLU(inplace=True))
        self.out_channels = 2048
        self.layer2_channels = 512

    def forward(self,x,return_pyramid=False):
        for idx, stage in enumerate(self.features):
            x=stage(x)
            if idx==3 and return_pyramid:
                detail=self.detail(x)
            if idx==5 and return_pyramid:
                intermediate=x
        context=self.context(x)
        if return_pyramid:
            return context, {'layer2':detail,'layer3':intermediate}
        return context
