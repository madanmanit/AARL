from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F


class SemanticGeometricRelationalAttention(nn.Module):
    def __init__(self, dim=512, num_heads=8, geometry_dim=5, geometry_hidden_dim=32,
                 ffn_hidden_dim=2048, dropout=0.1, reliability_logit_init=-2.0,
                 use_semantic_pair_bias=True, use_geometry_bias=True,
                 use_reliability_bias=True, use_validity_mask=True):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("dim must be divisible by num_heads")
        self.dim=dim; self.num_heads=num_heads; self.head_dim=dim//num_heads
        self.use_semantic_pair_bias=use_semantic_pair_bias
        self.use_geometry_bias=use_geometry_bias
        self.use_reliability_bias=use_reliability_bias
        self.use_validity_mask=use_validity_mask
        self.eps=1e-6
        self.norm1=nn.LayerNorm(dim)
        self.qkv=nn.Linear(dim, dim*3, bias=True)
        self.out=nn.Linear(dim,dim,bias=True)
        self.attn_drop=nn.Dropout(dropout)
        self.out_drop=nn.Dropout(dropout)
        self.norm2=nn.LayerNorm(dim)
        self.ffn=nn.Sequential(nn.Linear(dim,ffn_hidden_dim),nn.GELU(),nn.Dropout(dropout),nn.Linear(ffn_hidden_dim,dim),nn.Dropout(dropout))
        self.semantic_pair_bias=nn.Parameter(torch.zeros(num_heads,6,6))
        self.geometry_mlp=nn.Sequential(nn.Linear(geometry_dim,geometry_hidden_dim),nn.GELU(),nn.Linear(geometry_hidden_dim,geometry_hidden_dim))
        self.geometry_head=nn.Linear(geometry_hidden_dim,num_heads,bias=False)
        nn.init.zeros_(self.geometry_head.weight)
        self.reliability_logit=nn.Parameter(torch.full((num_heads,), float(reliability_logit_init)))

    @property
    def beta(self): return F.softplus(self.reliability_logit)

    def forward(self, tokens, geometry, confidence, validity):
        b,r,d=tokens.shape
        if r != 6:
            raise ValueError(f"AARL expects 6 tokens, got {r}")
        valid=validity.bool()
        x=self.norm1(tokens)
        qkv=self.qkv(x).reshape(b,r,3,self.num_heads,self.head_dim).permute(2,0,3,1,4)
        q,k,v=qkv[0],qkv[1],qkv[2]
        logits=(q @ k.transpose(-2,-1)) * (self.head_dim ** -0.5)
        if self.use_semantic_pair_bias:
            logits=logits+self.semantic_pair_bias.unsqueeze(0)
        if self.use_geometry_bias:
            gb=self.geometry_head(self.geometry_mlp(geometry.float())).permute(0,3,1,2)
            logits=logits+gb.to(logits.dtype)
        if self.use_reliability_bias:
            rb=self.beta.view(1,self.num_heads,1,1) * torch.log(confidence.float().clamp_min(self.eps)).view(b,1,1,r)
            logits=logits+rb.to(logits.dtype)
        if self.use_validity_mask:
            logits=logits.masked_fill(~valid.view(b,1,1,r), -1e4)
        attn=torch.softmax(logits.float(), dim=-1).to(tokens.dtype)
        if self.use_validity_mask:
            attn=attn*valid.view(b,1,1,r).to(attn.dtype)
            denom=attn.sum(dim=-1,keepdim=True)
            attn=torch.where(denom>0,attn/denom.clamp_min(self.eps),torch.zeros_like(attn))
        attn_probs=attn
        attn_used=self.attn_drop(attn_probs)
        h=(attn_used @ v).transpose(1,2).reshape(b,r,d)
        if self.use_validity_mask:
            h=h*valid.unsqueeze(-1).to(h.dtype)
        y=tokens+self.out_drop(self.out(h))
        y=y+self.ffn(self.norm2(y))
        if self.use_validity_mask:
            y=y*valid.unsqueeze(-1).to(y.dtype)
        return y,attn_probs
