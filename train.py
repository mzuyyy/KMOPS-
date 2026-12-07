import os
import gc
import math
import time
import torch
import hydra
from omegaconf import DictConfig, OmegaConf
from lightning.pytorch import LightningModule, Trainer, seed_everything
from lightning.pytorch.callbacks import Callback, LearningRateMonitor
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.plugins.precision import MixedPrecision

from kmops import build_model, build_criterion
from dataset import build_dataset
from evaluators import build_validator
from utils.util import kpts_to_boxes, float32_tree
from utils.vis import save_attention_loc, visualize_with_gt
from utils.checkpoint import load_pretrained_model
from utils.training_progress import TrainingProgress, VerifyResume, SessionTimer, LatestEpochCheckpoint

# Faster, but less precise
torch.set_float32_matmul_precision("high")
# sets seeds for numpy, torch and python.random.
seed_everything(42, workers=True)


def trainer_precision_options(precision, device='cuda'):
    if precision == '16-mixed':
        # Lightning forbids an explicit precision together with a precision
        # plugin. The plugin owns both autocast and the initial loss scale.
        return {'plugins': [MixedPrecision('16-mixed', device,
                            scaler=torch.amp.GradScaler(device, init_scale=128))]}
    return {'precision': precision}


class EpochTimeBudget(Callback):
    """Stop between full epochs when another epoch would exceed a session.

    Keep the hard Trainer timer as a backstop. Ending at epoch boundaries makes
    checkpoint continuation and equal-budget ablations straightforward.
    """
    def __init__(self, hours):
        self.seconds = float(hours) * 3600
        self.session_budget = None
        if os.environ.get('KMOPS_SESSION_DEADLINE_MONOTONIC'):
            from utils.epoch_session_budget import EpochSessionBudget
            self.session_budget = EpochSessionBudget(
                os.environ['KMOPS_SESSION_DEADLINE_MONOTONIC'],
                os.environ['KMOPS_EPOCH_FORECAST_SECONDS'])

    def on_train_start(self, trainer, pl_module):
        self.started = time.monotonic()

    def on_train_epoch_start(self, trainer, pl_module):
        self.epoch_started = time.monotonic()

    def on_train_epoch_end(self, trainer, pl_module):
        now = time.monotonic()
        duration = now - self.epoch_started
        if self.session_budget:
            # This hook runs after validation: forecast the entire epoch,
            # retain the slowest observation, and leave time to publish output.
            self.session_budget.observe(duration)
            stop = not self.session_budget.can_start(now)
        else:
            stop = now - self.started + 1.2 * duration >= self.seconds
        if stop:
            trainer.should_stop = True
            print('Session budget: saving after a full epoch for continuation.', flush=True)


class DETRModule(LightningModule):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.batch_size = cfg.get("batch_size")
        self.lr = cfg.get("learning_rate")
        self.backbone_lr = cfg.get("backbone_learning_rate")
        self.weight_decay = cfg.get("weight_decay")
        if cfg.get("scheduler") is not None:
            s = cfg.get("scheduler")
            self.lr_step = s["milestones"]
            self.lr_factor = s["gamma"]

        self.model = build_model(cfg)
        self.criterion = build_criterion(cfg)
        # for 2D keypoint evaluation
        # use it to check if the 2D keypoint estimation on each view is good
        # To get accurate 6D pose estimation, the keypoint estimation has to
        # be accurate.
        self.validator_l = build_validator(cfg, "pose")
        self.validator_r = build_validator(cfg, "pose")
        # for 3D box and pose evaluation (used in the paper)
        self.validator_pose = build_validator(cfg, "pose6d")
        self.validator_l.init_metrics()
        self.validator_r.init_metrics()

    def configure_optimizers(self):
        def is_backbone(n): return 'backbone' in n
        def is_uncertainty(n): return 'uncertainty_head' in n

        params = list(self.model.named_parameters())
        groups = [
            {'params': [p for n, p in params
                        if not is_backbone(n) and not is_uncertainty(n)]},
            {'params': [p for n, p in params if is_backbone(n)],
             'lr': self.backbone_lr},
        ]
        if self.cfg.get('uncertainty', {}).get('enabled', False):
            groups.append({
                'params': [p for n, p in params if is_uncertainty(n)],
                'lr': self.cfg.uncertainty.get('learning_rate', self.lr)
            })
        optimizer = torch.optim.AdamW(
            groups, lr=self.lr, weight_decay=self.weight_decay)

        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer, self.lr_step, self.lr_factor)

        return {'optimizer': optimizer, 'lr_scheduler': scheduler}

    def forward(self, batch, batch_idx):
        samples, targets = batch

        if hasattr(self.criterion, 'set_epoch'):
            self.criterion.set_epoch(self.current_epoch)

        outputs = self.model(samples)
        # Keep assignment logs and uncertainty exponentials in FP32 under AMP.
        outputs = float32_tree(outputs)
        with torch.autocast(device_type=self.device.type, enabled=False):
            loss_dict = self.criterion(outputs, targets)

        loss_value = loss_dict["total_loss"].detach()

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            print(loss_dict)
            raise Exception("Loss is not finite")

        return loss_dict, outputs

    def training_step(self, batch, batch_idx):
        loss_dict, outputs = self.forward(batch, batch_idx)

        log = {}
        for key, value in loss_dict.items():
            log[f"train/{key}"] = value.detach()

        if getattr(self.criterion, 'use_aniso_diff_reg', False):
            from utils.aniso_diff_reg import get_warmup_beta
            log["train/warmup_beta"] = torch.tensor(get_warmup_beta(self.current_epoch), device=self.device)

        self.log_dict(
            log,
            logger=True,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            batch_size=self.batch_size)

        if batch_idx == 0:
            _, targets = batch
            outputs = self.model.postprocess(outputs, targets["ori_shape"])
            figure = save_attention_loc(
                batch[0].image_l, batch[0].image_r, outputs,
                num_display=min(4, self.batch_size), num_objs=5
            )
            # grab the W&B Run
            self.logger.log_image(
                key="plot/train_attention_map",
                images=[figure],
                caption=[f"epoch_{self.current_epoch}_batch_{batch_idx}"]
            )
            # Free post-processed outputs
            del figure

        # Free raw model outputs (computation graph) after use
        del outputs

        return {"loss": loss_dict["total_loss"]}

    def validation_step(self, batch, batch_idx):
        loss_dict, outputs = self.forward(batch, batch_idx)

        log = {}
        for key, value in loss_dict.items():
            log[f"val/{key}"] = value.detach()

        self.log_dict(
            log,
            logger=True,
            on_step=False,
            on_epoch=True,
            batch_size=self.batch_size)

        _, targets = batch
        outputs = self.model.postprocess(
            outputs, targets["ori_shape"], targets)
        # Note: raw model outputs are now replaced by postprocessed
        # (detached/cpu) outputs, freeing the computation graph.

        results = []
        preds_l, preds_r, pred_kpts_l, pred_kpts_r = [], [], [], []
        targs_l, targs_r, tart_kpts_l, tart_kpts_r = [], [], [], []
        for i in range(len(targets['kpts_3d'])):
            scores = outputs['score'][i]
            labels = outputs['label'][i]
            kpts_l = outputs['kpts_l'][i]
            kpts_r = outputs['kpts_r'][i]
            gt_kpts_l = outputs['gt_kpts_l'][i]
            gt_kpts_r = outputs['gt_kpts_r'][i]
            gt_labels = outputs['gt_label'][i]
            conf = outputs['conf'][i]
            sigma = outputs.get('sigma', [None] * len(outputs['score']))[i]

            PL = targets['proj_matrix_l'][i].to(torch.float32).cpu()
            PR = targets['proj_matrix_r'][i].to(torch.float32).cpu()
            baseline = targets['baseline'][i].to(torch.float32).cpu()

            # get predicted pose
            preds = self.model.fit_predictions(PL, PR, baseline, kpts_l, kpts_r, conf, sigma)

            gt_k3d = targets['kpts_3d'][i].cpu()
            gts = self.model.posefitting(gt_k3d)

            # 6D pose evaluation
            results.append({
                "gt_class_ids": gt_labels.numpy(),
                "gt_scales": gts['scales'],
                "gt_RTs": gts['poses'],
                'gt_box3ds': gts['box3ds'],
                'gt_ax3ds': gts['ax3ds'],  # for visualization
                "pred_class_ids": labels.numpy(),
                "pred_scales": preds['scales'],
                "pred_RTs": preds['poses'],
                "pred_scores": scores.numpy(),
                'pred_box3ds': preds['box3ds'],
                'pred_ax3ds': preds['ax3ds'],  # for visualization
            })

            # 2D box and keypoint evaluation
            box_l = kpts_to_boxes(kpts_l)
            box_r = kpts_to_boxes(kpts_r)
            gt_box_l = kpts_to_boxes(gt_kpts_l)
            gt_box_r = kpts_to_boxes(gt_kpts_r)

            gt_kpts_vis = targets["kpts"][i][..., 2:].cpu()
            gt_kpts_l = torch.cat([gt_kpts_l, gt_kpts_vis], dim=-1)
            gt_kpts_r = torch.cat([gt_kpts_r, gt_kpts_vis], dim=-1)

            preds_l.append(torch.cat(
                [box_l, scores[:, None], labels[:, None].float()], dim=-1))
            preds_r.append(torch.cat(
                [box_r, scores[:, None], labels[:, None].float()], dim=-1))
            targs_l.append(torch.cat(
                [gt_box_l, gt_labels[:, None].float()], dim=-1))
            targs_r.append(torch.cat(
                [gt_box_r, gt_labels[:, None].float()], dim=-1))

            pred_kpts_l.append(kpts_l)
            pred_kpts_r.append(kpts_r)
            tart_kpts_l.append(gt_kpts_l)
            tart_kpts_r.append(gt_kpts_r)

        for res in results:
            self.validator_pose.add_result(res)
        self.validator_l.update_metrics(
            preds_l, targs_l, pred_kpts_l, tart_kpts_l)
        self.validator_r.update_metrics(
            preds_r, targs_r, pred_kpts_r, tart_kpts_r)

        if batch_idx == 0:
            figure = save_attention_loc(
                batch[0].image_l, batch[0].image_r, outputs,
                num_display=min(4, self.batch_size), num_objs=5
            )
            self.logger.log_image(
                key="plot/val_attention_map",
                images=[figure],
                caption=[f"epoch_{self.current_epoch}_batch_{batch_idx}"]
            )
            # Free the attention figure immediately
            del figure

            images, captions = [], []
            for idx, res in enumerate(results):
                img_l, img_r, _ = batch[0].decompose()
                try:
                    image = visualize_with_gt(
                        img_l[idx], img_r[idx],
                        res['pred_box3ds'],
                        res['pred_scores'],
                        res['pred_class_ids'],
                        res['pred_ax3ds'],
                        res['gt_box3ds'],
                        res['gt_class_ids'],
                        res['gt_ax3ds'],
                        self.cfg.dataset.names,
                        batch[1]['proj_matrix_l'][idx].cpu().to(torch.float32),
                        batch[1]['proj_matrix_r'][idx].cpu().to(torch.float32),
                        normalize_image=True
                    )
                    images.append(image[..., ::-1])  # convert BGR to RGB
                    captions.append(f"epoch_{self.current_epoch}_idx_{idx}")
                except Exception as e:
                    print(f"Visualization failed for idx {idx}: {e}")
                    continue
                if idx >= 3:
                    break

            self.logger.log_image(
                key="plot/val_prediction",
                images=images,
                caption=captions
            )
            # Free visualization images
            del images, captions

        # Free local references to accumulated data
        del results, preds_l, preds_r, pred_kpts_l, pred_kpts_r
        del targs_l, targs_r, tart_kpts_l, tart_kpts_r
        del outputs

    def on_validation_epoch_end(self):
        self.validator_pose.compute_metrics()
        res = self.validator_pose.get_result()
        self.log_dict(
            {f"metric_pose/{k}": v for k, v in res.items()},
            on_epoch=True
        )
        self.validator_pose.init_metrics()

        res_l = self.validator_l.get_result()
        self.log_dict(
            {f"metric_left/{k}": v for k, v in res_l.items()},
            on_epoch=True
        )
        self.validator_l.init_metrics()

        res_r = self.validator_r.get_result()
        self.log_dict(
            {f"metric_right/{k}": v for k, v in res_r.items()},
            on_epoch=True
        )
        self.validator_r.init_metrics()

        # Force garbage collection after full validation epoch
        gc.collect()


@hydra.main(config_path="conf", config_name="", version_base="1.3")
def run(cfg: DictConfig):
    if cfg.get('cuboid_fitting', {}).get('solver') == 'spiw':
        raise ValueError('SPIW is inference-only until the Phase-3 experiment gate passes; '
                         'train with the original configuration and evaluate SPIW separately')
    # instead of print(cfg)
    print(OmegaConf.to_yaml(cfg, resolve=True, sort_keys=False))

    logger = WandbLogger(
        name=cfg.run_name,
        project=cfg.project_name,
        offline=cfg.wandb_online is False,
        save_dir="./"
    )
    logger.log_hyperparams(cfg)
    run_root = os.path.dirname(logger.experiment.dir)

    # save the entire config to the log directory
    OmegaConf.save(cfg, os.path.join(run_root, "config.yaml"))

    train_loader = build_dataset(cfg, "train")
    val_loader = build_dataset(cfg, "val")

    lr_monitor = LearningRateMonitor(logging_interval='epoch')
    ckpt_cb = LatestEpochCheckpoint(
        dirpath=os.path.join(run_root, "weight"),
        filename="best",
        monitor='metric_pose/10°2cm',
        mode='max',
        save_top_k=1,
        save_last=True)
    callbacks = [lr_monitor, ckpt_cb]

    trainer_options = cfg.get('trainer', {})
    if trainer_options.get('max_time') is not None:
        callbacks.append(SessionTimer(duration=trainer_options.max_time))
    if trainer_options.get('resume_expected_step') is not None:
        callbacks.append(VerifyResume(trainer_options.resume_expected_step,
                                      trainer_options.resume_expected_epoch,
                                      run_root))
    progress_interval = trainer_options.get('progress_interval_seconds', 0)
    if progress_interval > 0:
        callbacks.append(TrainingProgress(run_root, progress_interval))
    epoch_budget = trainer_options.get('epoch_budget_hours')
    if epoch_budget is not None:
        callbacks.insert(1, EpochTimeBudget(epoch_budget))
    precision = trainer_options.get('precision', 32)
    trainer = Trainer(accelerator='gpu',
                      devices=[cfg.gpu],
                      **trainer_precision_options(precision),
                      benchmark=trainer_options.get('cudnn_benchmark', False),
                      max_epochs=cfg.num_epochs,
                      max_time=None,  # SessionTimer resets the budget on resume.
                      gradient_clip_val=0.1,
                      deterministic=False,
                      num_sanity_val_steps=trainer_options.get('num_sanity_val_steps', 1),
                      logger=logger,
                      enable_progress_bar=trainer_options.get('enable_progress_bar', True),
                      limit_train_batches=trainer_options.get('limit_train_batches', 1.0),
                      limit_val_batches=trainer_options.get('limit_val_batches', 0.1),
                      accumulate_grad_batches=int(trainer_options.get('accumulate_grad_batches', 1)),
                      callbacks=callbacks)

    module = DETRModule(cfg)
    pretrained_path = cfg.get('pretrained_model', '')
    if pretrained_path:
        if cfg.ckpt_path:
            raise ValueError('Use either pretrained_model or ckpt_path')
        load_pretrained_model(
            module.model, pretrained_path,
            allow_class_head_mismatch=cfg.get('pretrained_allow_class_head_mismatch', False),
            uncertainty_enabled=cfg.get('uncertainty', {}).get('enabled', False),
            expand_cuboid_keypoints=cfg.get('pretrained_expand_cuboid_keypoints', False))

    # Check that the checkpoint path exists before passing to Trainer
    if len(cfg.ckpt_path) > 0:
        if not os.path.exists(cfg.ckpt_path):
            raise FileNotFoundError(
                f"Checkpoint path '{cfg.ckpt_path}' does not exist")
        ckpt = cfg.ckpt_path
    else:
        ckpt = None

    trainer.fit(module, train_loader, val_loader, ckpt_path=ckpt)


if __name__ == "__main__":
    run()
