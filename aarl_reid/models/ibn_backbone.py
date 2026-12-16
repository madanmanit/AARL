"""ResNet-50 IBN-a layout compatible with official IBN-Net ImageNet weights.
Reference: Pan et al., ECCV 2018, https://github.com/XingangPan/IBN-Net.
Use torchvision's matching bottleneck layout; no external executable hub code.
"""
from pathlib import Path
import hashlib
import torch
from torch import nn
from torchvision.models import resnet50

URL = 'https://github.com/XingangPan/IBN-Net/releases/download/v1.0/resnet50_ibn_a-d9d0bb7b.pth'
NAME = URL.rsplit('/', 1)[-1]
PREFIX = 'd9d0bb7b'

class SplitNorm(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.half = channels // 2
        self.IN = nn.InstanceNorm2d(self.half, affine=True)
        self.BN = nn.BatchNorm2d(channels - self.half)

    def forward(self, x):
        a, b = x.split((self.half, x.shape[1] - self.half), dim=1)
        return torch.cat((self.IN(a.contiguous()), self.BN(b.contiguous())), dim=1)


def weight_proof(download=False):
    path = Path(torch.hub.get_dir()) / 'checkpoints' / NAME
    if download and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(URL, str(path), hash_prefix=PREFIX, progress=True)
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    digest = h.hexdigest()
    if not digest.startswith(PREFIX):
        raise RuntimeError('IBN pretrained file hash prefix mismatch: '+str(path))
    return {'enum':'IBN-Net ResNet50-IBN-a ImageNet', 'url':URL,'sha256':digest,'path':str(path)}


def resnet50_ibn_a(pretrained=False):
    model = resnet50(weights=None)
    for layer in (model.layer1, model.layer2, model.layer3):
        for block in layer:
            block.bn1 = SplitNorm(block.bn1.num_features)
    if pretrained:
        proof = weight_proof(download=True)
        payload = torch.load(proof['path'], map_location='cpu', weights_only=True)
        model.load_state_dict(payload, strict=True)
    return model
