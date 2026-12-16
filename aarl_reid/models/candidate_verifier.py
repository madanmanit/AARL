from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F


class CandidateConditionedAnatomicalVerifier(nn.Module):
    """Symmetric pair-conditioned verifier over six contextual anatomical tokens.

    The verifier never replaces first-stage global retrieval. It predicts a bounded
    correction for a query-gallery candidate pair. If the pair has no mutually valid
    anatomical part, the correction is exactly zero and the global score is preserved.
    """
    def __init__(self, dim: int = 512, hidden_dim: int = 128, delta_max: float = 0.25,
                 reliability_logit_init: float = -2.0, gate_bias_init: float = -2.0,
                 eps: float = 1e-6):
        super().__init__()
        self.dim=int(dim); self.hidden_dim=int(hidden_dim); self.delta_max=float(delta_max); self.eps=float(eps)
        # Symmetric pair features: |q-g|, q*g, cosine, min/max confidence, geometric mean reliability.
        in_dim=2*self.dim+4
        self.part_encoder=nn.Sequential(
            nn.Linear(in_dim,self.hidden_dim), nn.LayerNorm(self.hidden_dim), nn.GELU(),
            nn.Linear(self.hidden_dim,self.hidden_dim), nn.GELU(),
        )
        self.part_score=nn.Linear(self.hidden_dim,1)
        self.part_weight=nn.Linear(self.hidden_dim,1)
        self.reliability_logit=nn.Parameter(torch.tensor(float(reliability_logit_init)))
        self.pair_gate=nn.Linear(4,1)
        # Exact global-only initialization: anatomical score begins at zero.
        nn.init.zeros_(self.part_score.weight); nn.init.zeros_(self.part_score.bias)
        nn.init.zeros_(self.part_weight.weight); nn.init.zeros_(self.part_weight.bias)
        nn.init.zeros_(self.pair_gate.weight); nn.init.constant_(self.pair_gate.bias,float(gate_bias_init))

    @property
    def reliability_beta(self):
        return F.softplus(self.reliability_logit)

    def forward(self,q_tokens,g_tokens,q_valid,g_valid,q_conf,g_conf,global_score):
        q=F.normalize(q_tokens.float(),dim=-1,eps=self.eps)
        g=F.normalize(g_tokens.float(),dim=-1,eps=self.eps)
        qcf=q_conf.float().clamp_min(0); gcf=g_conf.float().clamp_min(0)
        mutual=q_valid.bool() & g_valid.bool()
        rel=torch.sqrt(qcf*gcf).clamp_min(self.eps)
        cos=(q*g).sum(-1,keepdim=True)
        f=torch.cat([
            (q-g).abs(), q*g, cos,
            torch.minimum(qcf,gcf).unsqueeze(-1),
            torch.maximum(qcf,gcf).unsqueeze(-1),
            rel.unsqueeze(-1),
        ],dim=-1)
        h=self.part_encoder(f)
        scores=self.part_score(h).squeeze(-1)
        weight_logits=self.part_weight(h).squeeze(-1) + self.reliability_beta.float()*torch.log(rel)
        masked=weight_logits.masked_fill(~mutual,-1e4)
        weights=torch.softmax(masked,dim=-1)
        weights=weights*mutual.float()
        denom=weights.sum(-1,keepdim=True)
        any_valid=mutual.any(-1,keepdim=True)
        weights=torch.where(any_valid,weights/denom.clamp_min(self.eps),torch.zeros_like(weights))
        verification_logit=(weights*scores).sum(-1)
        coverage=mutual.float().mean(-1)
        rel_mean=torch.where(mutual.any(-1),(rel*mutual.float()).sum(-1)/mutual.float().sum(-1).clamp_min(1.0),torch.zeros_like(coverage))
        gs=global_score.float().reshape(-1)
        gate_in=torch.stack([verification_logit,coverage,rel_mean,gs],dim=-1)
        gate=torch.sigmoid(self.pair_gate(gate_in)).reshape(-1)
        gate=torch.where(any_valid.reshape(-1),gate,torch.zeros_like(gate))
        delta=self.delta_max*gate*torch.tanh(verification_logit)
        delta=torch.where(any_valid.reshape(-1),delta,torch.zeros_like(delta))
        final=gs+delta
        return {
            'final_score':final,'global_score':gs,'delta':delta,'pair_gate':gate,
            'verification_logit':verification_logit,'part_scores':scores,'part_weights':weights,
            'mutual_valid':mutual,'coverage':coverage,'mean_reliability':rel_mean,
        }


class CandidateSetInterventionController(nn.Module):
    """Conservative query-level controller for candidate-set intervention strength.

    The controller observes only set-level statistics from the frozen global ranking
    and the pair verifier. It emits a bounded lambda shared by all candidates in a
    query's Top-K set. Near-zero initialization makes the initial R5.1 ranking equal
    to global retrieval up to numerical precision.
    """
    def __init__(self, lambda_max: float = 0.5, hidden_dim: int = 32, init_bias: float = -4.0):
        super().__init__()
        self.lambda_max=float(lambda_max)
        self.net=nn.Sequential(nn.Linear(5,int(hidden_dim)),nn.GELU(),nn.Linear(int(hidden_dim),1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias,float(init_bias))

    def forward(self, global_scores: torch.Tensor, coverage: torch.Tensor,
                pair_gate: torch.Tensor, verification_logit: torch.Tensor):
        if global_scores.ndim != 2:
            raise ValueError('global_scores must have shape [B,K]')
        if global_scores.shape[1] < 2:
            margin=torch.zeros(global_scores.shape[0],device=global_scores.device,dtype=global_scores.dtype)
        else:
            margin=(global_scores[:,0]-global_scores[:,1]).float()
        spread=global_scores.float().std(dim=1,unbiased=False)
        cov_mean=coverage.float().mean(dim=1)
        gate_mean=pair_gate.float().mean(dim=1)
        disagree=verification_logit.float().std(dim=1,unbiased=False)
        stats=torch.stack([margin,spread,cov_mean,gate_mean,disagree],dim=1)
        lam=self.lambda_max*torch.sigmoid(self.net(stats))
        return lam,stats
