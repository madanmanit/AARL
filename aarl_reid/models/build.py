from __future__ import annotations
from .aarl import AARLReID
from aarl_reid.stages import stage_overrides


def build_model(cfg,num_classes,stage='A5',pretrained_override=None):
    mc=cfg.get('model',{}); sw=stage_overrides(stage)
    pre=bool(mc.get('imagenet_pretrained',mc.get('pretrained',True))) if pretrained_override is None else bool(pretrained_override)
    gc=mc.get('global',{}); ac=mc.get('anatomy',{}); fc=mc.get('fusion',{}); vc=mc.get('candidate_verifier',{})
    stage_key=stage.upper().replace('-','').replace('_','')
    highres=bool(ac.get('high_resolution',False)) and stage_key in ('A1R1','A1R2','A1R3','A1R4','A1R41','A1R42','A1R42L','A1R43','A1R6','A1R5','A1R51','A1R51S','A1R51C','A2R3','A3R3')
    return AARLReID(
        num_classes=num_classes,pretrained=pre,use_se=bool(gc.get('se',True)),
        global_pooling=str(gc.get('pooling','gap')),
        resnet_variant=str(mc.get('resnet_variant','r50_v1')),
        anatomy_mask_resize=str(ac.get('mask_resize','legacy')),
        part_dim=int(mc.get('part_dim',512)),num_heads=int(mc.get('num_heads',8)),
        head_dim=int(mc.get('head_dim',64)),ffn_hidden_dim=int(mc.get('ffn_hidden_dim',2048)),
        dropout=float(mc.get('dropout',.1)),min_feature_cells=int(mc.get('min_feature_cells',1)),
        anatomy_high_resolution=highres,anatomy_highres_dim=int(ac.get('highres_dim',mc.get('part_dim',512))),
        diagnostic_part_scale=float(fc.get('diagnostic_part_scale',0.25)),
        token_supervision_stop_gradient=bool(ac.get('token_supervision_stop_gradient',False)),
        global_context_refinement=bool(ac.get('global_context_refinement',False)) and stage_key in ('A1R3','A1R4','A1R41','A1R42','A1R42L','A1R43','A1R6','A1R5','A1R51','A1R51S','A1R51C','A2R3','A3R3'),
        global_context_aggregation=bool(ac.get('global_context_aggregation',False)) and stage_key in ('A1R3','A1R4','A1R41','A1R42','A1R42L','A1R43','A1R6','A1R5','A1R51','A1R51S','A1R51C','A2R3','A3R3'),
        global_anchored_residual_fusion=bool(fc.get('global_anchored_residual', False)) and stage_key in ('A1R4','A1R41','A1R42','A1R42L','A1R43','A1R6','A1R5','A1R51','A1R51S','A1R51C'),
        residual_alpha_max=float(fc.get('alpha_max',0.5)),
        residual_init_logit=float(fc.get('init_logit',-4.0)),
        residual_fusion_orthogonalize=bool(fc.get('orthogonalize',True)),
        detach_anatomy_for_train=bool(fc.get('detach_anatomy_for_train', False)) and stage_key in ('A1R41','A1R42','A1R42L'),
        use_candidate_verifier=bool(vc.get('enabled',False)) and stage_key in ('A1R5','A1R51','A1R51S','A1R51C'),
        verifier_hidden_dim=int(vc.get('hidden_dim',128)),verifier_delta_max=float(vc.get('delta_max',0.25)),
        use_candidate_controller=bool(vc.get('controller_enabled',False)) and stage_key in ('A1R51','A1R51S','A1R51C'),
        controller_hidden_dim=int(vc.get('controller_hidden_dim',32)),
        controller_lambda_max=float(vc.get('controller_lambda_max',0.5)),
        controller_init_bias=float(vc.get('controller_init_bias',-4.0)),
        use_partwise_residual=bool(fc.get('partwise_complementary_residual',False)) and stage_key == 'A1R6',
        partwise_alpha_max=float(fc.get('partwise_alpha_max',0.5)),
        partwise_init_logit=float(fc.get('partwise_init_logit',-2.2)),
        partwise_confidence_floor=float(fc.get('partwise_confidence_floor',0.05)),
        partwise_novelty_power=float(fc.get('partwise_novelty_power',1.0)),
        **{k:sw[k] for k in ['use_anatomical_branch','use_confidence_weighted_pooling','use_part_embeddings',
                              'use_relational_attention','use_semantic_pair_bias','use_geometry_bias',
                              'use_reliability_bias','use_validity_mask','use_adaptive_aggregation',
                              'use_token_identity_loss']})
