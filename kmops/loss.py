import math
from utils.aniso_diff_reg import (
    AnisoDiffRegSolver,
    anisotropic_nll_loss,
    differentiable_pose_loss,
    isometric_pairwise_distance_loss,
    get_warmup_beta,
)
import torch
from torch import nn
import torch.nn.functional as F


def sigmoid_focal_loss(inputs, targets, alpha=0.25, gamma=2):
    """
    Args:
        inputs: A float tensor of arbitrary shape.
                The predictions for each example.
        targets: A float tensor with the same shape as inputs. Stores the
                 binary classification label for each element in inputs
                 (0 for the negative class and 1 for the positive class).
        alpha: (optional) Weighting factor in range (0,1) to balance
                positive vs negative examples. Default = -1 (no weighting).
        gamma: Exponent of the modulating factor (1 - p_t) to
               balance easy vs hard examples.
    Returns:
        Loss tensor
    """
    prob = inputs.sigmoid()
    ce_loss = F.binary_cross_entropy_with_logits(
        inputs, targets, reduction="none")
    p_t = prob * targets + (1 - prob) * (1 - targets)
    loss = ce_loss * ((1 - p_t) ** gamma)

    if alpha >= 0:
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        loss = alpha_t * loss

    return loss


def oks_and_kpts_loss(src_kpts, tgt_kpts, area, sigmas):
    d = (src_kpts[..., 0] - tgt_kpts[..., 0]) ** 2 + \
        (src_kpts[..., 1] - tgt_kpts[..., 1]) ** 2
    d = d / (area[:, None] * 4 * sigmas[None, :] ** 2 + 1e-9)
    kpts_mask = tgt_kpts[:, :, 2]
    d = torch.exp(-d) * kpts_mask
    d = d.sum(dim=-1) / (kpts_mask.sum(dim=-1) + 1e-9)
    loss_oks = 1 - d

    loss_kpts = F.l1_loss(
        src_kpts, tgt_kpts[..., :2], reduction='none')
    loss_kpts = loss_kpts * tgt_kpts[:, :, 2:]
    loss_kpts = loss_kpts.sum(dim=[-1, -2])
    return loss_oks, loss_kpts


class SetCriterion(nn.Module):
    """ This class computes the loss for DETR.
    The process happens in two steps:
        1) we compute hungarian assignment between ground truth boxes and the
           outputs of the model
        2) we supervise each pair of matched ground-truth / prediction
           (supervise class and box)
    """
    def __init__(self, num_classes, num_keypoints, num_queries, weight_dict,
                 matcher, matcher_o2m=None, keypoint_loss_reference_count=None,
                 cuboid_axis_loss=None,
                 use_aniso_diff_reg=False,
                 aniso_diff_reg=None):
        """ Create the criterion.
        Parameters:
            num_classes: number of object categories, omitting the special
                         no-object category
            matcher: module able to compute a matching between targets and
                     proposals
            weight_dict: dict containing as key the names of the losses and as
                         values their relative weight.
            eos_coef: relative classification weight applied to the no-object
                      category
        """
        super().__init__()
        self.num_classes = num_classes
        self.num_keypoints = num_keypoints
        self.keypoint_scale = 1. if keypoint_loss_reference_count is None \
            else float(keypoint_loss_reference_count) / num_keypoints
        if not math.isfinite(self.keypoint_scale) or self.keypoint_scale <= 0:
            raise ValueError('Keypoint loss reference count must be positive and finite')
        self.num_queries = num_queries
        self.weight_dict = weight_dict
        self.matcher = matcher
        self.matcher_o2m = matcher_o2m
        if cuboid_axis_loss:
            from .loss_axis_geometry import validate_config
            self.cuboid_axis_loss = validate_config(cuboid_axis_loss)
        else:
            self.cuboid_axis_loss = None
        self.use_aniso_diff_reg = use_aniso_diff_reg
        self.aniso_diff_reg = aniso_diff_reg or {}
        self.current_epoch = 0
        self.apply_aniso_to_aux = self.aniso_diff_reg.get('apply_to_aux', False)

        if self.use_aniso_diff_reg:
            self.aniso_solver = AnisoDiffRegSolver(
                num_iterations=self.aniso_diff_reg.get('gn_iterations', 2),
                lm_damping=self.aniso_diff_reg.get('lm_damping', 1e-3),
                svd_jitter=self.aniso_diff_reg.get('svd_jitter', 1e-5),
                cov_epsilon=self.aniso_diff_reg.get('cov_epsilon', 1e-4),
                min_disparity=self.aniso_diff_reg.get('min_disparity', 1.0)
            )
        else:
            self.aniso_solver = None

        if num_keypoints == 17:
            sigmas = torch.tensor([
                .26, .25, .25, .35, .35, .79, .79, .72, .72, .62, .62, 1.07,
                1.07, .87, .87, .89, .89
            ], dtype=torch.float32) / 10.0
        else:
            sigmas = torch.ones(num_keypoints, dtype=torch.float32) / 10.0

        self.register_buffer('sigmas', sigmas, persistent=False)

    def set_epoch(self, epoch: int):
        self.current_epoch = epoch

    def compute_loss(self, outputs, targets, indices, is_primary=True):
        """
        Compute the loss for class labels (NLL), the lthe L1 regression loss,
        and the GIoU loss for bboxes

        Targets dicts must contain the key "labels" containing a tensor of dim
        [number_of_target_boxes]
        Targets dicts must contain the key "boxes" containing a tensor of dim
        [nb_target_boxes, 4]
        The target boxes are expected in format (center_x, center_y, w, h),
        normalized by the image size.
        """
        # retrieve the matching between the outputs of the last layer and the
        batch_idx, src_idx, _ = self._get_permutation_idx(indices)

        # Compute the classification loss
        src_logits = outputs['pred_logits']
        tgt_labels = targets["labels"]

        # generate target for no_object classes (idx = num_classes)
        target_classes = torch.full(
            src_logits.shape[:2], self.num_classes,
            dtype=torch.int64, device=src_logits.device)

        # retrieve the target class according to the matching indices
        target_classes_o = torch.cat(
            [t[i] for t, (_, i) in zip(tgt_labels, indices)])

        target_classes[batch_idx, src_idx] = target_classes_o.long()

        # generate one hot encoding for target classes
        # This is faster than:
        # target_classes_onehot = F.one_hot(
        #    target_classes, num_classes=self.num_classes + 1).float()
        target_classes_onehot = torch.zeros(
            *target_classes.shape, self.num_classes + 1,
            device=target_classes.device
        )
        target_classes_onehot.scatter_(
            dim=-1,
            index=target_classes.unsqueeze(-1),
            value=1
        )

        target_classes_onehot = target_classes_onehot[:, :, :-1]
        loss_ce = sigmoid_focal_loss(
            src_logits, target_classes_onehot, alpha=0.25)

        # get the area of the projection of the keypoints
        tgt_area = targets["area"]
        target_area_o = torch.cat(
            [t[i] for t, (_, i) in zip(tgt_area, indices)])

        num_boxes = target_classes_o.size(0)
        if num_boxes == 0:
            empty_losses = {
                'loss_ce': loss_ce.sum(),
                'loss_oks': torch.tensor(0.0, device=src_logits.device),
                'loss_kpts': torch.tensor(0.0, device=src_logits.device),
                'loss_conf': torch.tensor(0.0, device=src_logits.device)
            }
            if self.use_aniso_diff_reg:
                empty_losses['loss_nll'] = torch.tensor(0.0, device=src_logits.device)
                empty_losses['loss_pose'] = torch.tensor(0.0, device=src_logits.device)
                empty_losses['loss_iso'] = torch.tensor(0.0, device=src_logits.device)
            elif 'pred_log_sigma' in outputs:
                empty_losses['loss_nll'] = outputs['pred_log_sigma'].sum() * 0
            return empty_losses

        # Compute the keypoint oks loss
        src_kpts = outputs["pred_kpts"]
        src_disp = outputs["pred_disp"]
        tgt_kpts = targets["kpts"]
        tgt_disp = targets["disp"]

        # retrieve the target keypoints according to the matching indices
        target_kpts_o = torch.cat(
            [t[i] for t, (_, i) in zip(tgt_kpts, indices)])
        target_disp_o = torch.cat(
            [t[i] for t, (_, i) in zip(tgt_disp, indices)])

        src_kpts = src_kpts[batch_idx, src_idx]
        src_disp = src_disp[batch_idx, src_idx]

        loss_oks, loss_kpts = oks_and_kpts_loss(
            src_kpts, target_kpts_o, target_area_o, self.sigmas)

        target_kpts_vis_o = target_kpts_o[..., 2:]
        loss_disp = F.l1_loss(src_disp, target_disp_o, reduction='none')
        loss_disp = loss_disp * target_kpts_vis_o
        loss_disp = loss_disp.sum(dim=[-1, -2])

        loss_kpts = loss_kpts + loss_disp * 2
        loss_kpts = loss_kpts * self.keypoint_scale

        # visibility loss
        src_conf = outputs['pred_conf'][batch_idx, src_idx]
        loss_conf = sigmoid_focal_loss(src_conf, target_kpts_vis_o, alpha=0.25)
        loss_conf = loss_conf * self.keypoint_scale

        losses = {'loss_ce': loss_ce.sum() / num_boxes,
                'loss_oks': loss_oks.sum() / num_boxes,
                'loss_kpts': loss_kpts.sum() / num_boxes,
                'loss_conf': loss_conf.sum() / num_boxes}
        if self.use_aniso_diff_reg and (is_primary or self.apply_aniso_to_aux) and 'pred_log_sigma' in outputs:
            device = src_kpts.device
            # 1. Unnormalize keypoints to pixel space using targets['ori_shape']
            ori_shapes = torch.stack([
                torch.as_tensor(targets['ori_shape'][int(b)], device=device, dtype=torch.float32)
                for b in batch_idx
            ])  # (M, 2) [H, W]
            H = ori_shapes[:, 0:1].unsqueeze(-1)  # (M, 1, 1)
            W = ori_shapes[:, 1:2].unsqueeze(-1)  # (M, 1, 1)
            u = src_kpts[..., 0:1] * W
            v = src_kpts[..., 1:2] * H
            d = src_disp[..., 0:1] * W
            pred_uvd = torch.cat([u, v, d], dim=-1)  # (M, K, 3)

            # 2. Predicted log-variances
            pred_log_var = outputs['pred_log_sigma'][batch_idx, src_idx]  # (M, K, 3)

            # 3. Camera parameters
            PL = torch.stack([
                torch.as_tensor(targets['proj_matrix_l'][int(b)], device=device, dtype=torch.float32)
                for b in batch_idx
            ])  # (M, 3, 4) or (M, 3, 3)
            base = torch.stack([
                torch.as_tensor(targets['baseline'][int(b)], device=device, dtype=torch.float32)
                for b in batch_idx
            ]).view(-1)  # (M,)
            fx = PL[:, 0, 0]
            fy = PL[:, 1, 1]
            cx = PL[:, 0, 2]
            cy = PL[:, 1, 2]

            # 4. Ground-truth values
            target_kpts_vis = target_kpts_vis_o.squeeze(-1)  # (M, K)
            target_R = torch.cat([v[tgt] for v, (_, tgt) in zip(targets['R'], indices)]).to(device=device, dtype=torch.float32)
            target_t = torch.cat([v[tgt] for v, (_, tgt) in zip(targets['t'], indices)]).to(device=device, dtype=torch.float32)
            target_k3d = torch.cat([v[tgt] for v, (_, tgt) in zip(targets['kpts_3d'], indices)]).to(device=device, dtype=torch.float32)

            target_c3d = None
            if 'kpts_canonical' in targets:
                target_c3d = torch.cat([v[tgt] for v, (_, tgt) in zip(targets['kpts_canonical'], indices)]).to(device=device, dtype=torch.float32)

            # 5. Differentiable solver pass with autocast disabled
            with torch.amp.autocast('cuda', enabled=False):
                solver_out = self.aniso_solver(
                    pred_uvd=pred_uvd.float(),
                    pred_log_var=pred_log_var.float(),
                    fx=fx.float(),
                    fy=fy.float(),
                    cx=cx.float(),
                    cy=cy.float(),
                    baseline=base.float(),
                    canonical_kpts=target_c3d.float() if target_c3d is not None else None,
                    mask=target_kpts_vis.float(),
                    # Collect stores the stereo midpoint, not left-camera u.
                    is_left_coords=False,
                )
                p3d = solver_out["p3d"]
                c3d = solver_out["c3d"]
                W_prec = solver_out["W"]
                Sigma_3D = solver_out["Sigma_3D"]
                R_star = solver_out["R"]
                t_star = solver_out["t"]

                l_nll = anisotropic_nll_loss(
                    p3d=p3d,
                    p3d_gt=target_k3d.float(),
                    W=W_prec,
                    Sigma_3D=Sigma_3D,
                    mask=target_kpts_vis,
                )
                l_pose = differentiable_pose_loss(
                    R_pred=R_star,
                    t_pred=t_star,
                    c_pred=c3d,
                    R_gt=target_R.float(),
                    t_gt=target_t.float(),
                    c_gt=target_c3d.float() if target_c3d is not None else None,
                    mask=target_kpts_vis,
                )
                l_iso = isometric_pairwise_distance_loss(
                    p3d=p3d,
                    c3d=c3d,
                    mask=target_kpts_vis,
                )

            beta = get_warmup_beta(self.current_epoch)
            losses['loss_nll'] = l_nll * beta
            losses['loss_pose'] = l_pose * beta
            losses['loss_iso'] = l_iso * beta
        elif self.use_aniso_diff_reg:
            losses['loss_nll'] = torch.tensor(0.0, device=src_logits.device)
            losses['loss_pose'] = torch.tensor(0.0, device=src_logits.device)
            losses['loss_iso'] = torch.tensor(0.0, device=src_logits.device)
        elif 'pred_log_sigma' in outputs:
            # Independent Gaussian errors for normalized midpoint (u,v)
            # and normalized horizontal disparity. Invisible corners do not
            # supervise location or uncertainty.
            log_sigma = outputs['pred_log_sigma'][
                batch_idx, src_idx].clamp(-7.0, 0.0)
            residual = torch.cat([
                src_kpts - target_kpts_o[..., :2],
                src_disp - target_disp_o], dim=-1)
            nll = 0.5 * residual.square() * torch.exp(-2 * log_sigma)
            nll = nll + log_sigma - math.log(0.05)
            nll = nll * target_kpts_vis_o
            visible_coordinates = target_kpts_vis_o.sum(dim=(-1, -2)) * 3
            losses['loss_nll'] = (
                nll.sum(dim=(-1, -2)) /
                visible_coordinates.clamp_min(1)).mean()
        return losses

    def _get_permutation_idx(self, indices):
        # permute predictions following indices
        batch_idx, src_idx, tgt_idx = [], [], []
        for i, (src, tgt) in enumerate(indices):
            batch_idx.append(torch.full_like(src, i))
            src_idx.append(src)
            tgt_idx.append(tgt)

        return torch.cat(batch_idx), torch.cat(src_idx), torch.cat(tgt_idx)

    def indices_merge(self, num_queries, o2o_indices, o2m_indices):
        bs = len(o2o_indices)
        device = o2o_indices[0][0].device
        temp_indices = torch.zeros(
            bs, num_queries, dtype=torch.int64, device=device) - 1
        new_one2many_indices = []

        for i in range(bs):
            one2many_fg_inds = o2m_indices[i][0]
            one2many_gt_inds = o2m_indices[i][1]
            one2one_fg_inds = o2o_indices[i][0]
            one2one_gt_inds = o2o_indices[i][1]
            temp_indices[i][one2one_fg_inds] = one2one_gt_inds
            temp_indices[i][one2many_fg_inds] = one2many_gt_inds
            fg_inds = torch.nonzero(temp_indices[i] >= 0).squeeze(1)
            new_one2many_indices.append(
                (fg_inds, temp_indices[i][fg_inds]))

        return new_one2many_indices

    def forward(self, outputs, targets):
        """ This performs the loss computation.
        Parameters:
            outputs: dict of tensors:
              "pred_logits" [batch_size, num_queries, num_classes]:
                Tensor with the classification logits
              "pred_boxes" [batch_size, num_queries, 4]:
                Tensor with the predicted box coordinates
            targets: This is a dict that contains a list of targets:
              "labels" [num_target_boxes]:
                Tensor that contains the class labels (where num_target_boxes
                is the number of ground-truth objects in the target)
              "boxes" [num_target_boxes, 4]:
                Tensor that contains the target box coordinates
        """
        losses_all = {}
        total_loss = 0
        o2o_indices_list = []

        outputs_without_aux = {k: v for k, v in outputs.items()
                               if 'enc' not in k
                               and 'aux' not in k
                               and 'o2m' not in k}
        # Retrieve the matching between the outputs of the last layer and the
        # targets
        indices = self.matcher(outputs_without_aux, targets)
        o2o_indices_list.append(indices)
        # Compute losses
        losses = self.compute_loss(outputs_without_aux, targets, indices, is_primary=True)
        if self.cuboid_axis_loss is not None:
            from .loss_axis_geometry import matched_axis_loss
            axis, coverage = matched_axis_loss(
                outputs_without_aux, targets, indices, self.cuboid_axis_loss)
            # Separate coefficient: never renormalize existing weights.
            losses['loss_cuboid_axis_3d'] = axis
            total_loss = total_loss + self.cuboid_axis_loss['coefficient'] * axis
            for name, count in coverage.items():
                losses_all['axis_' + name] = count.detach()

        loss = 0
        for k in losses.keys():
            if k in self.weight_dict:
                loss += losses[k] * self.weight_dict[k]
            losses_all.update({f'{k}': losses[k].detach()})
        losses_all.update({'loss': loss.detach()})
        total_loss += loss

        if 'aux_outputs' in outputs:
            for i, aux_outputs in enumerate(outputs['aux_outputs']):
                indices = self.matcher(aux_outputs, targets)
                o2o_indices_list.append(indices)
                losses = self.compute_loss(aux_outputs, targets, indices, is_primary=False)

                aux_loss = 0
                for k in losses.keys():
                    if k in self.weight_dict:
                        aux_loss += losses[k] * self.weight_dict[k]
                    losses_all.update({f'aux_{k}_{i}': losses[k].detach()})
                losses_all.update({f'aux_loss_{i}': aux_loss.detach()})
                total_loss += aux_loss

        if 'o2m_outputs' in outputs:
            for i, o2m_outputs in enumerate(outputs['o2m_outputs']):
                indices = self.matcher_o2m(o2m_outputs, targets)
                o2o_indices = o2o_indices_list[i]
                indices = self.indices_merge(
                    self.num_queries, o2o_indices, indices)
                losses = self.compute_loss(o2m_outputs, targets, indices, is_primary=False)

                o2m_loss = 0
                for k in losses.keys():
                    if k in self.weight_dict:
                        o2m_loss += losses[k] * self.weight_dict[k]
                    losses_all.update({f'o2m_{k}_{i}': losses[k].detach()})
                losses_all.update({f'o2m_loss_{i}': o2m_loss.detach()})
                total_loss += o2m_loss

        if 'enc_outputs' in outputs:
            enc_outputs = outputs['enc_outputs']
            indices = self.matcher(enc_outputs, targets)
            losses = self.compute_loss(enc_outputs, targets, indices, is_primary=False)

            enc_loss = 0
            for k in losses.keys():
                if k in self.weight_dict:
                    enc_loss += losses[k] * self.weight_dict[k]
                losses_all.update({f'enc_{k}': losses[k].detach()})
            losses_all.update({'enc_loss': enc_loss.detach()})
            total_loss += enc_loss

        if 'dn_aux_outputs' in outputs:
            assert 'dn_meta' in outputs, ''
            indices = self.get_cdn_matched_indices(outputs['dn_meta'], targets)

            for i, dn_outputs in enumerate(outputs['dn_aux_outputs']):
                losses = self.compute_loss(dn_outputs, targets, indices)

                dn_loss = 0
                for k in losses.keys():
                    if k in self.weight_dict:
                        dn_loss += losses[k] * self.weight_dict[k]
                    losses_all.update({f'dn_{k}_{i}': losses[k].detach()})
                losses_all.update({f'dn_loss_{i}': dn_loss.detach()})
                total_loss += dn_loss

        losses_all.update({'total_loss': total_loss})

        return losses_all

    @staticmethod
    def get_cdn_matched_indices(dn_meta, targets):
        dn_positive_idx = dn_meta["dn_positive_idx"]
        dn_num_group = dn_meta["dn_num_group"]
        num_gts = [len(t) for t in targets['labels']]
        device = targets['labels'][0].device

        dn_match_indices = []
        for i, num_gt in enumerate(num_gts):
            if num_gt > 0:
                gt_idx = torch.arange(num_gt, dtype=torch.int64, device=device)
                gt_idx = gt_idx.tile(dn_num_group)
                assert len(dn_positive_idx[i]) == len(gt_idx)
                dn_match_indices.append((dn_positive_idx[i], gt_idx))
            else:
                dn_match_indices.append(
                    (torch.zeros(0, dtype=torch.int64, device=device),
                     torch.zeros(0, dtype=torch.int64, device=device)))

        return dn_match_indices
