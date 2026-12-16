from torch import nn
class SEBlock(nn.Module):
    def __init__(self,channels=2048,reduction=16):
        super().__init__(); h=max(channels//reduction,1)
        self.pool=nn.AdaptiveAvgPool2d(1); self.fc=nn.Sequential(nn.Linear(channels,h,bias=False),nn.ReLU(inplace=True),nn.Linear(h,channels,bias=False),nn.Sigmoid())
    def forward(self,x):
        b,c,_,_=x.shape; w=self.fc(self.pool(x).view(b,c)).view(b,c,1,1); return x*w
