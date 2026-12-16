from torch import nn
class BNNeck(nn.Module):
    def __init__(self,dim):
        super().__init__(); self.bn=nn.BatchNorm1d(dim); self.bn.bias.requires_grad_(False)
    def forward(self,x): return self.bn(x)
