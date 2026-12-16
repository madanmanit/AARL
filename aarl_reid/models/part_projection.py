from torch import nn
class PartProjector(nn.Module):
    def __init__(self,in_dim=2048,out_dim=512,num_parts=6):
        super().__init__(); self.parts=nn.ModuleList([nn.Sequential(nn.Linear(in_dim,out_dim),nn.LayerNorm(out_dim),nn.GELU()) for _ in range(num_parts)])
    def forward(self,u):
        return __import__('torch').stack([p(u[:,i]) for i,p in enumerate(self.parts)],dim=1)
