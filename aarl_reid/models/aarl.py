from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
from .backbone import ResNet50Backbone
from .se import SEBlock
from .bnneck import BNNeck
from .anatomical_pooling import weighted_region_pool, prepare_anatomical_masks
from .part_projection import PartProjector
from .geometry import compute_region_geometry,pairwise_geometry
from .relational_attention import SemanticGeometricRelationalAttention
from .aggregation import ReliabilityAwareAggregation
from .highres_anatomy import HighResolutionAnatomyStem
from .context_anatomy import GlobalConditionedTokenRefiner, GlobalConditionedAggregation
from .residual_fusion import GlobalAnchoredResidualFusion
from .candidate_verifier import CandidateConditionedAnatomicalVerifier, CandidateSetInterventionController
from .partwise_residual import PartwiseComplementaryResidual


def pool_global_features(feature, mode='gap'):
    """Parameter-free GAP or fixed-p GeM (p=3), computed safely in FP32."""
    if mode == 'gap':
        return feature.mean((-1, -2))
    if mode == 'gem3':
        return feature.float().clamp_min(1e-6).pow(3).mean((-1, -2)).pow(1.0 / 3.0)
    raise ValueError(f'Unsupported global pooling mode: {mode}')


class AARLReID(nn.Module):
    def __init__(self,num_classes,pretrained=True,part_dim=512,num_heads=8,head_dim=64,ffn_hidden_dim=2048,
                 use_anatomical_branch=True,use_confidence_weighted_pooling=True,use_part_embeddings=True,
                 use_relational_attention=True,use_semantic_pair_bias=True,use_geometry_bias=True,use_reliability_bias=True,
                 use_validity_mask=True,use_adaptive_aggregation=True,use_token_identity_loss=True,
                 min_feature_cells=1,dropout=.1,use_se=True,anatomy_high_resolution=False,
                 anatomy_highres_dim=512,diagnostic_part_scale=0.25,token_supervision_stop_gradient=False,
                 global_context_refinement=False,global_context_aggregation=False,
                 global_anchored_residual_fusion=False,residual_alpha_max=0.5,residual_init_logit=-4.0,
                 residual_fusion_orthogonalize=True,
                 detach_anatomy_for_train=False,use_candidate_verifier=False,verifier_hidden_dim=128,verifier_delta_max=0.25,
                 use_candidate_controller=False,controller_hidden_dim=32,controller_lambda_max=0.5,controller_init_bias=-4.0,
                 use_partwise_residual=False,partwise_alpha_max=0.5,partwise_init_logit=-2.2,
                 partwise_confidence_floor=0.05,partwise_novelty_power=1.0,global_pooling="gap",resnet_variant="r50_v1",anatomy_mask_resize="legacy"):
        super().__init__()
        if global_pooling not in ('gap', 'gem3'):
            raise ValueError(f'Unsupported global pooling mode: {global_pooling}')
        if anatomy_mask_resize not in ("legacy", "area"):
            raise ValueError(f"Unsupported anatomy mask resize: {anatomy_mask_resize}")
        self.anatomy_mask_resize=anatomy_mask_resize
        self.global_pooling=global_pooling
        self.num_classes=num_classes; self.part_dim=part_dim
        self.fused_dim=2048+(part_dim if use_anatomical_branch else 0)
        self.use_anatomical_branch=use_anatomical_branch
        self.use_confidence_weighted_pooling=use_confidence_weighted_pooling
        self.use_part_embeddings=use_part_embeddings
        self.use_relational_attention=use_relational_attention
        self.use_adaptive_aggregation=use_adaptive_aggregation
        self.use_token_identity_loss=use_token_identity_loss
        self.min_feature_cells=min_feature_cells
        self.anatomy_high_resolution=bool(anatomy_high_resolution and use_anatomical_branch)
        self.diagnostic_part_scale=float(diagnostic_part_scale)
        self.token_supervision_stop_gradient=bool(token_supervision_stop_gradient)
        self.global_context_refinement=bool(global_context_refinement and use_anatomical_branch)
        self.global_context_aggregation=bool(global_context_aggregation and self.global_context_refinement)
        self.global_anchored_residual_fusion=bool(global_anchored_residual_fusion and use_anatomical_branch)
        self.detach_anatomy_for_train=bool(detach_anatomy_for_train and self.global_anchored_residual_fusion)
        self.use_candidate_verifier=bool(use_candidate_verifier and use_anatomical_branch)
        self.use_candidate_controller=bool(use_candidate_controller and self.use_candidate_verifier)
        self.use_partwise_residual=bool(use_partwise_residual and use_anatomical_branch)

        self.backbone=ResNet50Backbone(pretrained=pretrained,last_stride=1,variant=resnet_variant)
        self.se=SEBlock(2048) if use_se else nn.Identity()
        self.g_bn=BNNeck(2048); self.g_cls=nn.Linear(2048,num_classes,bias=False)
        nn.init.normal_(self.g_cls.weight,std=.001)

        if use_anatomical_branch:
            if self.anatomy_high_resolution:
                if anatomy_highres_dim != part_dim:
                    raise ValueError('A1-R1 currently requires anatomy_highres_dim == part_dim')
                self.anatomy_stem=HighResolutionAnatomyStem(512,2048,anatomy_highres_dim)
                projection_in=anatomy_highres_dim
            else:
                self.anatomy_stem=None
                projection_in=2048
            self.project=PartProjector(projection_in,part_dim,6)
            self.context_refiner=GlobalConditionedTokenRefiner(part_dim,2048) if self.global_context_refinement else None
            self.context_aggregate=GlobalConditionedAggregation(part_dim) if self.global_context_aggregation else None
            self.part_embeddings=nn.Parameter(torch.zeros(6,part_dim)); nn.init.trunc_normal_(self.part_embeddings,std=.02)
            if use_relational_attention:
                if head_dim*num_heads != part_dim: raise ValueError('head_dim*num_heads must equal part_dim')
                self.relation=SemanticGeometricRelationalAttention(part_dim,num_heads,5,32,ffn_hidden_dim,dropout,
                    use_semantic_pair_bias=use_semantic_pair_bias,use_geometry_bias=use_geometry_bias,
                    use_reliability_bias=use_reliability_bias,use_validity_mask=use_validity_mask)
            self.aggregate=ReliabilityAwareAggregation(part_dim) if use_adaptive_aggregation else None
            self.p_bn=BNNeck(part_dim); self.p_cls=nn.Linear(part_dim,num_classes,bias=False); nn.init.normal_(self.p_cls.weight,std=.001)
            if self.global_anchored_residual_fusion:
                self.residual_fusion=GlobalAnchoredResidualFusion(part_dim,2048,alpha_max=residual_alpha_max,init_logit=residual_init_logit,detach_anatomy_for_train=self.detach_anatomy_for_train,
                    orthogonalize=residual_fusion_orthogonalize)
                self.f_bn=BNNeck(2048); self.f_cls=nn.Linear(2048,num_classes,bias=False); nn.init.normal_(self.f_cls.weight,std=.001)
                self.fused_dim=2048
            self.tok_bn=nn.ModuleList([BNNeck(part_dim) for _ in range(6)])
            self.tok_cls=nn.ModuleList([nn.Linear(part_dim,num_classes,bias=False) for _ in range(6)])
            for c in self.tok_cls: nn.init.normal_(c.weight,std=.001)
            if self.use_candidate_verifier:
                self.candidate_verifier=CandidateConditionedAnatomicalVerifier(part_dim,int(verifier_hidden_dim),float(verifier_delta_max))
                if self.use_candidate_controller:
                    self.candidate_controller=CandidateSetInterventionController(float(controller_lambda_max),int(controller_hidden_dim),float(controller_init_bias))
            if self.use_partwise_residual:
                self.partwise_residual=PartwiseComplementaryResidual(
                    part_dim=part_dim,global_dim=2048,num_parts=6,alpha_max=float(partwise_alpha_max),
                    init_logit=float(partwise_init_logit),confidence_floor=float(partwise_confidence_floor),
                    novelty_power=float(partwise_novelty_power))
                self.r6_f_bn=BNNeck(2048); self.r6_f_cls=nn.Linear(2048,num_classes,bias=False); nn.init.normal_(self.r6_f_cls.weight,std=.001)
                self.fused_dim=2048

    def _masks(self,label_map,confidence_map,spatial):
        return prepare_anatomical_masks(label_map, confidence_map, spatial,
                                        min_feature_cells=self.min_feature_cells,
                                        confidence_weighted=self.use_confidence_weighted_pooling, resize_mode=self.anatomy_mask_resize)

    def forward(self,rgb,label_map=None,confidence_map=None):
        if self.anatomy_high_resolution:
            s,pyramid=self.backbone(rgb,return_pyramid=True)
        else:
            s=self.backbone(rgb); pyramid=None
        fg=pool_global_features(self.se(s),self.global_pooling); g=self.g_bn(fg); logits_g=self.g_cls(g)
        out={'fg':fg,'g_bn':g,'logits_g':logits_g}
        if not self.use_anatomical_branch:
            ghat=F.normalize(g,dim=1)
            out.update({'global':ghat,'anatomy':None,'fused':ghat,'fused_gated':ghat,
                        'attention':None,'part_weights':None,
                        'all_invalid':torch.zeros(rgb.shape[0],dtype=torch.bool,device=rgb.device)})
            return out
        if label_map is None or confidence_map is None:
            raise ValueError('Anatomical branch requires label_map and confidence_map')

        anatomy_map = self.anatomy_stem(pyramid['layer2'],s) if self.anatomy_high_resolution else s
        hard,soft,valid,rho=self._masks(label_map,confidence_map,anatomy_map.shape[-2:])
        u=weighted_region_pool(anatomy_map,soft); z_local=self.project(u)
        context=None; context_modulation=None
        if self.context_refiner is not None:
            z_local,context,context_modulation=self.context_refiner(z_local,fg,rho,valid)
        z=z_local
        if self.use_part_embeddings: z=z+self.part_embeddings.unsqueeze(0)
        area,cent=compute_region_geometry(hard); geo=pairwise_geometry(area,cent)
        if self.use_relational_attention:
            zp,attn=self.relation(z,geo,rho,valid)
        else:
            zp=z*valid.unsqueeze(-1).to(z.dtype); attn=None
        context_compatibility=None
        if self.context_aggregate is not None:
            fp,w,context_compatibility=self.context_aggregate(zp,context,rho,valid)
        elif self.use_adaptive_aggregation:
            fp,w=self.aggregate(zp,rho,valid)
        else:
            wf=valid.float(); denom=wf.sum(1,keepdim=True)
            w=torch.where(denom>0,wf/denom.clamp_min(1e-6),torch.zeros_like(wf))
            fp=(w.unsqueeze(-1)*zp).sum(1)
        p=self.p_bn(fp); logits_p=self.p_cls(p)
        all_invalid=~valid.any(1); p_safe=torch.where(all_invalid[:,None],torch.zeros_like(p),p)
        tok_logits=None
        if self.training and self.use_token_identity_loss:
            # A1-R2 can supervise each anatomical token without allowing the
            # auxiliary token loss to back-propagate into the shared backbone.
            # The shared part projectors still receive this local ID signal.
            if self.token_supervision_stop_gradient:
                u_tok=weighted_region_pool(anatomy_map.detach(),soft)
                z_tok=self.project(u_tok)
                if self.context_refiner is not None:
                    z_tok,_,_=self.context_refiner(z_tok,fg,rho,valid)
                if self.use_part_embeddings: z_tok=z_tok+self.part_embeddings.unsqueeze(0)
                token_source=z_tok*valid.unsqueeze(-1).to(z_tok.dtype)
            else:
                token_source=zp
            tok_logits=[]
            for r in range(6):
                mask=valid[:,r]
                logits_full=token_source.new_zeros((token_source.shape[0], self.num_classes))
                if mask.any():
                    xr=token_source[mask,r]
                    bn=self.tok_bn[r].bn
                    if xr.shape[0] == 1 and bn.training:
                        xr=F.batch_norm(xr,bn.running_mean,bn.running_var,bn.weight,bn.bias,False,bn.momentum,bn.eps)
                    else:
                        xr=bn(xr)
                    logits_full[mask]=self.tok_cls[r](xr).to(dtype=logits_full.dtype)
                tok_logits.append(logits_full)
        ghat=F.normalize(g,dim=1); phat=F.normalize(p_safe,dim=1)
        fused=F.normalize(torch.cat([ghat,phat],dim=1),dim=1)
        fused_gated=F.normalize(torch.cat([ghat,self.diagnostic_part_scale*phat],dim=1),dim=1)
        fused_residual=None; fused_residual_train=None; logits_fused=None; ff=None; fusion_alpha=None; residual_orth=None; residual_for_regularization=None
        if self.global_anchored_residual_fusion:
            rf=self.residual_fusion(g,p_safe,valid,rho)
            fused_residual=rf['fused']; fused_residual_train=rf['fused_train']; fusion_alpha=rf['alpha']; residual_orth=rf['residual_orth']
            residual_for_regularization=rf['residual_orth_train']
            ff=rf['fused_pre_train']
            f_bn=self.f_bn(ff); logits_fused=self.f_cls(f_bn)
        fused_partwise_residual=None; r6_ff=None; logits_r6=None; r6_alpha=None; r6_part_weights=None; r6_novelty=None; r6_semantic_usefulness=None
        if self.use_partwise_residual:
            r6=self.partwise_residual(g,zp,valid,rho)
            fused_partwise_residual=r6['fused']; r6_ff=r6['fused_pre']; r6_alpha=r6['alpha']
            r6_part_weights=r6['part_weights']; r6_novelty=r6['part_novelty']; r6_semantic_usefulness=r6['semantic_usefulness']
            r6_bn=self.r6_f_bn(r6_ff); logits_r6=self.r6_f_cls(r6_bn)
        out.update({'hard_masks':hard,'validity':valid,'confidence':rho,'geometry':geo,'tokens':zp,
                    'fp':fp,'p_bn':p,'logits_p':logits_p,'token_logits':tok_logits,
                    'global':ghat,'anatomy':phat,'fused':fused,'fused_gated':fused_gated,
                    'fused_residual':fused_residual,'fused_residual_train':fused_residual_train,'ff':ff,'logits_fused':logits_fused,'fusion_alpha':fusion_alpha,'residual_orth':residual_orth,
                    'residual_for_regularization':residual_for_regularization,
                    'fused_partwise_residual':fused_partwise_residual,'r6_ff':r6_ff,'logits_r6':logits_r6,'r6_alpha':r6_alpha,
                    'r6_part_weights':r6_part_weights,'r6_novelty':r6_novelty,'r6_semantic_usefulness':r6_semantic_usefulness,
                    'attention':attn,'part_weights':w,'all_invalid':all_invalid,
                    'anatomy_feature_map':anatomy_map,'global_context':context,
                    'context_modulation':context_modulation,'context_compatibility':context_compatibility})
        return out
