import os
import torch
import tqdm
import argparse
import json
import hashlib
from pathlib import Path
from omegaconf import OmegaConf
from contextlib import redirect_stdout

from kmops import build_model
from dataset import build_dataset
from evaluators import build_validator
from utils.vis import visualize_with_gt

torch.set_float32_matmul_precision("high")


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def inference(KMOPS, samples, targets, device):
    with torch.no_grad():
        out = KMOPS(samples.to(device))
    out = KMOPS.postprocess(out, targets["ori_shape"])

    results = []  # will hold per-sample dicts
    for i in range(len(targets['kpts_3d'])):
        scores = out['score'][i]
        labels = out['label'][i]
        k2d_l = out['kpts_l'][i]
        k2d_r = out['kpts_r'][i]
        conf = out['conf'][i]
        sigma = out.get('sigma', [None] * len(out['score']))[i]

        PL = targets['proj_matrix_l'][i].to(torch.float32)
        PR = targets['proj_matrix_r'][i].to(torch.float32)
        baseline = targets['baseline'][i].to(torch.float32)

        # get predicted pose
        paths = targets['img_path'][i]
        frame_id = str(paths[0] if isinstance(paths, (list, tuple)) else paths)
        preds = KMOPS.fit_predictions(PL, PR, baseline, k2d_l, k2d_r, conf, sigma, frame_id=frame_id)

        gt_k3d = targets['kpts_3d'][i]
        gts = KMOPS.posefitting(gt_k3d)

        results.append({
            'pred_kpts_l': k2d_l,
            'pred_kpts_r': k2d_r,
            'pred_conf': conf,
            'pred_scores': scores,
            'pred_RTs': preds['poses'],
            'pred_scales': preds['scales'],
            "pred_class_ids": labels.long(),
            'pred_box3ds': preds['box3ds'],
            'pred_ax3ds': preds['ax3ds'],  # for visualization
            'gt_RTs': gts['poses'],
            "gt_scales": gts['scales'],
            "gt_class_ids": targets['labels'][i],
            'gt_box3ds': gts['box3ds'],
            'gt_ax3ds': gts['ax3ds']  # for visualization
        })

    return results


def run(args):
    ckpt_path = os.path.join(args.wandb_folder, "weight", "last.ckpt")
    cfg_path = os.path.join(args.wandb_folder, "config.yaml")
    output_dir = args.output_dir or args.wandb_folder
    os.makedirs(output_dir, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    vis_dir = os.path.join(output_dir, "vis")
    os.makedirs(vis_dir, exist_ok=True)

    cfg = OmegaConf.load(cfg_path)
    spiw_calibration = getattr(args, 'spiw_calibration', None)
    spiw_uncalibrated = getattr(args, 'spiw_uncalibrated', False)
    if spiw_calibration or spiw_uncalibrated:
        cfg.cuboid_fitting = dict(solver='spiw', huber_delta=3., max_nfev=40)
        cfg.adaptive_cuboid = dict(enabled=False)
        cfg.uncertainty.use_for_fitting = True
        cfg.spiw = dict(require_calibration=not spiw_uncalibrated,
                        calibration_file=spiw_calibration, covariance_type='full', robust_loss='huber')
    print(cfg)
    val_paths = cfg.dataset.val_pkl
    if isinstance(val_paths, str):
        val_paths = [val_paths]
    val_hashes = [_sha256_file(path) for path in val_paths]
    evaluator_hash = _sha256_file(
        Path(__file__).resolve().parent / 'evaluators/pose6d_validator.py')

    # setup
    KMOPS = build_model(cfg)
    loader = build_dataset(cfg, 'val')
    validator = build_validator(cfg, task="pose6d")

    # weights & output dir
    ckpt = torch.load(ckpt_path, map_location='cpu',
                      weights_only=False)['state_dict']
    KMOPS.load_state_dict(
        {k.replace('model.', ''): v for k, v in ckpt.items()}, strict=True)
    KMOPS = KMOPS.eval().to(device)
    excluded_frame_ids = set()
    if cfg.get('cuboid_fitting', {}).get('solver') == 'spiw':
        from utils.spiw_cache import frame_key
        KMOPS.configure_spiw_checkpoint(ckpt_path)
        excluded_frame_ids.update(KMOPS.spiw_calibration_frame_ids)
        development_receipt = getattr(args, 'exclude_development_receipt', '')
        if development_receipt:
            excluded_frame_ids.update(json.loads(Path(development_receipt).read_text())['frame_ids'])
        if excluded_frame_ids:
            def identity(record):
                paths = record['img_path']
                return frame_key(record.get('image_id', paths[0] if isinstance(paths, (list, tuple)) else paths))
            indices = [i for i, record in enumerate(loader.dataset.pkl) if identity(record) not in excluded_frame_ids]
            if not indices:
                raise ValueError('No held-out validation frames remain after calibration exclusions')
            loader = build_dataset(cfg, 'val', indices)
    configured_fit = cfg.get('uncertainty', {}).get('use_for_fitting', False)
    KMOPS.use_uncertainty_for_fitting = (
        configured_fit if args.fit_mode == 'config'
        else args.fit_mode == 'weighted')
    if args.adaptive_selection != 'config':
        KMOPS.adaptive_cuboid = dict(KMOPS.adaptive_cuboid,
                                    enabled=args.adaptive_selection == 'on')
    if KMOPS.adaptive_cuboid.get('enabled', False) and not KMOPS.use_uncertainty_for_fitting:
        raise ValueError('Use --adaptive_selection off when evaluating without sigma')
    if KMOPS.use_uncertainty_for_fitting and not KMOPS.decoder.uncertainty_enabled:
        raise ValueError('Weighted fitting requires uncertainty.enabled=true')

    n_images = 0

    for bi, (bs, bt) in tqdm.tqdm(enumerate(loader), total=len(loader)):
        outputs = inference(KMOPS, bs, bt, device)
        n_images += len(outputs)

        # Convert all tensors in outputs to numpy
        for output in outputs:
            for key, value in output.items():
                if isinstance(value, torch.Tensor):
                    output[key] = value.cpu().numpy()
                elif isinstance(value, list):
                    output[key] = [v.cpu().numpy()
                                   if isinstance(v, torch.Tensor)
                                   else v for v in value]
        for res in outputs:
            validator.add_result(res)

        if bi % 100 == 0 and not args.no_vis:
            batch_img_l, batch_img_r, _ = bs.decompose()
            # visualize each sample in the batch separately
            for idx, res in enumerate(outputs):
                visualize_with_gt(
                    batch_img_l[idx],
                    batch_img_r[idx],
                    res['pred_box3ds'],
                    res['pred_scores'],
                    res['pred_class_ids'],
                    res['pred_ax3ds'],
                    res['gt_box3ds'],
                    res['gt_class_ids'],
                    res['gt_ax3ds'],
                    cfg.dataset.names,
                    bt['proj_matrix_l'][idx].cpu().to(torch.float32),
                    bt['proj_matrix_r'][idx].cpu().to(torch.float32),
                    os.path.join(vis_dir, f"batch_{bi}_{idx}.png"),
                    normalize_image=True
                )

    result_log_path = os.path.join(output_dir, 'eval_result.log')
    validator.compute_metrics()
    with open(result_log_path, 'w') as log_file:
        with redirect_stdout(log_file):
            metrics = validator.get_result()
    with open(os.path.join(output_dir, 'eval_metrics.json'), 'w') as f:
        json.dump({
            'metrics': metrics,
            'n_images': n_images,
            'val_pkl': OmegaConf.to_container(cfg.dataset.val_pkl)
            if not isinstance(cfg.dataset.val_pkl, str) else cfg.dataset.val_pkl,
            'val_sha256': val_hashes,
            'evaluator_sha256': evaluator_hash,
            'fit_mode': 'weighted' if KMOPS.use_uncertainty_for_fitting
            else 'original',
            'cuboid_fitting': OmegaConf.to_container(cfg.get('cuboid_fitting', OmegaConf.create({}))),
            'adaptive_cuboid': dict(KMOPS.adaptive_cuboid),
            'spiw': OmegaConf.to_container(cfg.get('spiw', OmegaConf.create({}))),
            'excluded_calibration_development_frame_ids': sorted(excluded_frame_ids),
        }, f, indent=2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--wandb_folder",
        type=str,
        required=True,
        help="path to wandb run folder"
    )
    parser.add_argument('--fit_mode', choices=['config', 'weighted', 'unweighted'],
                        default='config')
    parser.add_argument('--output_dir', default=None,
                        help='separate metrics/visualizations for each ablation')
    parser.add_argument('--no_vis', action='store_true',
                        help='Skip visualization PNGs. Needed for a full 12300-frame test.')
    parser.add_argument('--adaptive_selection', choices=['config', 'on', 'off'], default='config',
                        help='Compare selected candidates with all candidates on the same checkpoint')
    spiw_options = parser.add_mutually_exclusive_group()
    spiw_options.add_argument('--spiw_calibration', default=None,
                              help='Opt-in experimental all20 SPIW with a checkpoint-bound calibration JSON')
    spiw_options.add_argument('--spiw_uncalibrated', action='store_true',
                              help='Explicit raw-sigma SPIW control; does not change the default solver')
    parser.add_argument('--exclude_development_receipt', default='',
                        help='Exclude all exploratory pilot frame IDs when reporting final SPIW holdout metrics')
    args = parser.parse_args()
    run(args)
