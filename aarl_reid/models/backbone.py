from __future__ import annotations
from torch import nn
from torchvision.models import resnet50, ResNet50_Weights, resnet101, ResNet101_Weights


RESNET_VARIANTS = {
    "r50_v1": (resnet50, ResNet50_Weights.IMAGENET1K_V1),
    "r50_v2": (resnet50, ResNet50_Weights.IMAGENET1K_V2),
    "r101_v2": (resnet101, ResNet101_Weights.IMAGENET1K_V2),
}


class ResNet50Backbone(nn.Module):
    def __init__(self, pretrained=True, last_stride=1, variant="r50_v1"):
        super().__init__()
        if variant == "convnext_tiny_v1":
            from .convnext_backbone import ConvNeXtTinyAARL
            self.modern = ConvNeXtTinyAARL(pretrained=pretrained)
            self.out_channels = self.modern.out_channels
            self.layer2_channels = self.modern.layer2_channels
            return
        if variant == "r50_ibn_a":
            from .ibn_backbone import resnet50_ibn_a
            m = resnet50_ibn_a(pretrained=pretrained)
        else:
            if variant not in RESNET_VARIANTS:
                raise ValueError(f"Unsupported ResNet variant: {variant}")
            factory, weight_enum = RESNET_VARIANTS[variant]
            m = factory(weights=weight_enum if pretrained else None)
        if last_stride == 1:
            m.layer4[0].conv2.stride = (1, 1)
            m.layer4[0].downsample[0].stride = (1, 1)
        self.conv1 = m.conv1
        self.bn1 = m.bn1
        self.relu = m.relu
        self.maxpool = m.maxpool
        self.layer1 = m.layer1
        self.layer2 = m.layer2
        self.layer3 = m.layer3
        self.layer4 = m.layer4
        self.out_channels = 2048
        self.layer2_channels = 512

    def forward(self, x, return_pyramid=False):
        if hasattr(self, "modern"):
            return self.modern(x, return_pyramid=return_pyramid)
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x1 = self.layer1(x)
        x2 = self.layer2(x1)     # 512 x 32 x 16 for 256 x 128 input
        x3 = self.layer3(x2)     # 1024 x 16 x 8
        x4 = self.layer4(x3)     # 2048 x 16 x 8 when last_stride=1
        if return_pyramid:
            return x4, {'layer2': x2, 'layer3': x3}
        return x4
