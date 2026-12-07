from .kmops import KMOPS
from .resnet import Resnet
from .encoder import HybridEncoder
from .decoder import DeformableTransformer
from .matcher import HungarianMatcher
from .loss import SetCriterion


def build_backbone(cfg):
    backbone = cfg.model.backbone
    pretrained = cfg.get('backbone_pretrained', True)
    if backbone in ["resnet50"]:
        backbone = Resnet("resnet50", True, True, False, pretrained=pretrained)
    elif backbone in ["resnet101"]:
        backbone = Resnet("resnet101", True, True, False, pretrained=pretrained)
    else:
        raise ValueError(f"Backbone {backbone} not supported")

    return backbone


def build_encoder(cfg):
    return HybridEncoder(
        in_channels=cfg.model.in_channels,
        feat_strides=cfg.model.feat_strides,
        use_encoder_idx=cfg.model.use_encoder_idx,
        num_encoder_layers=cfg.model.enc_layers,
        hidden_dim=cfg.model.hidden_dim,
        nhead=cfg.model.nheads,
        dropout=cfg.model.dropout,
        dim_feedforward=cfg.model.dim_feedforward
    )


def build_decoder(cfg):
    use_aniso = cfg.get("use_aniso_diff_reg", False) or cfg.get("aniso_diff_reg", {}).get("enabled", False)
    return DeformableTransformer(
        num_classes=len(cfg.dataset.names),
        hidden_dim=cfg.model.hidden_dim,
        num_queries=cfg.model.num_queries,
        num_keypoints=cfg.num_k,
        feat_channels=[cfg.model.hidden_dim] * len(cfg.model.feat_strides),
        feat_strides=cfg.model.feat_strides,
        num_levels=len(cfg.model.feat_strides),
        num_decoder_points=cfg.model.num_decoder_points,
        nhead=cfg.model.nheads,
        num_decoder_layers=cfg.model.dec_layers,
        dim_feedforward=cfg.model.dim_feedforward,
        dropout=cfg.model.dropout,
        aux_loss=cfg.aux_loss,
        uncertainty_enabled=cfg.get("uncertainty", {}).get("enabled", False) or use_aniso,
        use_aniso_diff_reg=use_aniso,
    )


def build_model(cfg):
    fitting = cfg.get('cuboid_fitting', {})
    adaptive = cfg.get('adaptive_cuboid', {})
    uncertainty = cfg.get('uncertainty', {})
    use_aniso = cfg.get("use_aniso_diff_reg", False) or cfg.get("aniso_diff_reg", {}).get("enabled", False)
    aniso_cfg = cfg.get("aniso_diff_reg", {})

    solver = fitting.get('solver', 'aniso_diff_reg' if use_aniso else 'legacy')
    if solver not in ('legacy', 'stereo_huber', 'spiw', 'aniso_diff_reg'):
        raise ValueError(f'Unknown cuboid fitting solver: {solver}')
    if solver == 'spiw':
        if cfg.num_k != 20 or not uncertainty.get('enabled', False) or not uncertainty.get('use_for_fitting', False):\
            raise ValueError('SPIW requires twenty candidates and learned uncertainty fitting')
        if adaptive.get('enabled', False):\
            raise ValueError('SPIW uses all valid candidates; disable adaptive selection')
        spiw = cfg.get('spiw', {})
        if spiw.get('require_calibration', True) and not spiw.get('calibration_file'):\
            raise ValueError('Provide spiw.calibration_file or explicitly request uncalibrated SPIW')
    if adaptive.get('enabled', False):
        if cfg.num_k not in (20, 32):\
            raise ValueError('Adaptive cuboid selection requires num_k=20 or 32')
        if solver != 'stereo_huber' or not uncertainty.get('enabled', False) \
                or not uncertainty.get('use_for_fitting', False):\
            raise ValueError('Adaptive cuboid requires stereo_huber and enabled uncertainty fitting')
        budget = adaptive.get('max_points', 12)
        if isinstance(budget, bool) or int(budget) != budget or not 4 <= budget <= cfg.num_k:\
            raise ValueError('Adaptive point budget must be an integer from 4 to num_k')
        ratio = adaptive.get('min_information_ratio', 1e-4)
        if not 0 < ratio < 1:\
            raise ValueError('Adaptive information ratio must lie between zero and one')
    model = KMOPS(
        backbone=build_backbone(cfg),
        encoder=build_encoder(cfg),
        decoder=build_decoder(cfg)
    )
    model.cuboid_fitting = fitting
    model.adaptive_cuboid = adaptive
    model.use_uncertainty_for_fitting = uncertainty.get('use_for_fitting', False)
    model.spiw_settings = dict(cfg.get('spiw', {}))
    model.use_aniso_diff_reg = use_aniso
    model.aniso_diff_reg = aniso_cfg
    if use_aniso:
        from utils.aniso_diff_reg import AnisoDiffRegSolver
        model.aniso_solver = AnisoDiffRegSolver(
            num_iterations=aniso_cfg.get('gn_iterations', 2),
            lm_damping=aniso_cfg.get('lm_damping', 1e-3),
            svd_jitter=aniso_cfg.get('svd_jitter', 1e-5),
            cov_epsilon=aniso_cfg.get('cov_epsilon', 1e-4),
            min_disparity=aniso_cfg.get('min_disparity', 1.0)
        )
    return model


def build_criterion(cfg):
    use_aniso = cfg.get("use_aniso_diff_reg", False) or cfg.get("aniso_diff_reg", {}).get("enabled", False)
    aniso_cfg = cfg.get("aniso_diff_reg", {})

    weight_dict = {
        "loss_ce": cfg.ce_loss_coef,
        "loss_oks": cfg.oks_loss_coef,
        "loss_kpts": cfg.kpts_loss_coef,
        "loss_conf": cfg.conf_loss_coef
    }
    if use_aniso:
        weight_dict["loss_nll"] = aniso_cfg.get("lambda_nll", 0.1)
        weight_dict["loss_pose"] = aniso_cfg.get("lambda_pose", 1.0)
        weight_dict["loss_iso"] = aniso_cfg.get("lambda_iso", 1.0)
    elif cfg.get("uncertainty", {}).get("enabled", False):
        weight_dict["loss_nll"] = cfg.uncertainty.get("loss_coef", 0.1)

    return SetCriterion(
        num_classes=len(cfg.dataset.names),
        num_keypoints=cfg.num_k,
        num_queries=cfg.model.num_queries,
        weight_dict=weight_dict,
        cuboid_axis_loss=cfg.get("cuboid_axis_loss"),
        keypoint_loss_reference_count=cfg.get('keypoint_loss_reference_count'),
        use_aniso_diff_reg=use_aniso,
        aniso_diff_reg=aniso_cfg,
        matcher=HungarianMatcher(
            coef_class=cfg.o2o_coef_class,
            coef_kpts=cfg.o2o_coef_kpts,
            coef_oks=cfg.o2o_coef_oks,
            coef_conf=cfg.o2o_coef_conf,
            num_keypoints=cfg.num_k,
            keypoint_loss_reference_count=cfg.get('keypoint_loss_reference_count')
        )
    )
