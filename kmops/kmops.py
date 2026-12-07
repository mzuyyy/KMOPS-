import torch
from torch import nn
import torch.nn.functional as F
from einops import rearrange

from utils.util import (
    NestedTensor, kpts_disp_to_left_right, reproject_2d_to_3d_batch,
    gen_reproj_matrix_batch
)
from utils.box import Box


class KMOPS(nn.Module):
    def __init__(self, backbone, encoder, decoder):
        super().__init__()
        self.add_module("backbone", backbone)
        self.add_module("encoder", encoder)
        self.add_module("decoder", decoder)

    def forward(self, samples: NestedTensor):
        """
        The forward expects a NestedTensor, which consists of:
        - samples.tensor: batched stereo images,
                          each of shape [batch_size x 3 x H x W]
        - samples.mask: a binary mask of shape [batch_size x H x W],
                        containing 1 on padded pixels

        It returns a dict with the following elements:
          "pred_logits" [batch_size x num_queries x num_classes + 1]:
            the classification logits for all queries.
         "pred_kpts" [batch_size x num_queries x 8 x 2]:
            The normalized average keypoint coordinates for all queries,
            These values are normalized in [0, 1], relative to the size of
            each individual image. The actual left and right keypoints located
            at left and right side of the image can be obtained by
            `kpts_disp_to_left_right(pred_kpts, pred_disp)`.
          "pred_disp" [batch_size x num_queries x 1]:
            The normalized disparity for all queries, which is also normalized
            in [0, 1], relative to the size of each individual image.
          "pred_conf" [batch_size x num_queries x 1]:
            The visibility score for each keypoint.
        """
        src_l, src_r, mask = samples.decompose()
        features = self.backbone(torch.cat([src_l, src_r], dim=0))

        src_list, mask_list = [], []
        for layer, src in features.items():
            if layer == '0':
                continue
            m = mask.clone()
            m = F.interpolate(m[None].float(), size=src.shape[-2:])
            m = m[0].to(torch.bool)

            src_list.append(src)
            mask_list.append(m)

        src_list = self.encoder(src_list, mask_list)
        out = self.decoder(src_list, mask_list)

        return out

    @torch.no_grad()
    def postprocess(self, outputs, image_size, targets=None):
        """Post-process the model outputs to get predictions.

        Parameters:
            outputs: raw outputs of the model
                "pred_logits" [batch_size, num_queries, num_classes]
                "pred_kpts" [batch_size, num_queries, num_keypoints, 2]
                "pred_disp" [batch_size, num_queries, 1]
                "pred_conf" [batch_size, num_queries, 1]
            image_size: the original size of the images, used to convert
                the normalized coordinates to absolute pixel coordinates.
            targets: (optional) ground truth targets, used for training.
        """
        def to_cpu(tensor):
            return tensor.detach().cpu()

        out_logits = to_cpu(outputs['pred_logits'])
        out_kpts = to_cpu(outputs['pred_kpts'])
        out_disp = to_cpu(outputs['pred_disp'])
        out_conf = to_cpu(outputs['pred_conf'].sigmoid())
        out_sigma = None
        if 'pred_log_sigma' in outputs:
            out_sigma = to_cpu(outputs['pred_log_sigma'].exp())
        sampling_loc_l = to_cpu(outputs['log_infos'][0])
        sampling_loc_r = to_cpu(outputs['log_infos'][2])
        atten_weight_l = to_cpu(outputs['log_infos'][1])
        atten_weight_r = to_cpu(outputs['log_infos'][3])

        # Release references to raw GPU outputs early to allow GC
        del outputs

        kpts_l, kpts_r = kpts_disp_to_left_right(out_kpts, out_disp)

        assert len(image_size) == len(out_logits), \
            "image_size should have the same length as outputs"
        assert len(image_size[0]) == 2, \
            "image_size should be a tuple (height, width)"
        image_size = torch.as_tensor(image_size, device=out_logits.device)
        image_size = image_size[:, [1, 0]]  # convert to (width, height)

        results = {
            "score": [],
            "label": [],
            "kpts_l": [],
            "kpts_r": [],
            "conf": [],
            "loc_l": [],
            "loc_r": [],
            "weight_l": [],
            "weight_r": [],
        }
        if out_sigma is not None:
            results['sigma'] = []

        # convert relative [0, 1] to absolute coordinates
        kpts_l *= rearrange(image_size, 'b n -> b 1 1 n')
        kpts_r *= rearrange(image_size, 'b n -> b 1 1 n')
        if out_sigma is not None:
            sigma_scale = image_size[:, [0, 1, 0]]
            out_sigma *= rearrange(sigma_scale, 'b n -> b 1 1 n')
        sampling_loc_l *= rearrange(image_size, 'b n -> b 1 1 n')
        sampling_loc_r *= rearrange(image_size, 'b n -> b 1 1 n')

        for batch_idx in range(out_logits.size(0)):
            prob = out_logits[batch_idx].sigmoid()
            scores, labels = prob.max(-1, keepdim=True)

            _, indices = torch.topk(
                scores.flatten(), 10, largest=True, sorted=True)

            # sort the top for visualization
            results['score'].append(scores[indices, 0])
            results['label'].append(labels[indices, 0])
            results['kpts_l'].append(kpts_l[batch_idx, indices])
            results['kpts_r'].append(kpts_r[batch_idx, indices])
            results['conf'].append(out_conf[batch_idx, indices])
            if out_sigma is not None:
                results['sigma'].append(out_sigma[batch_idx, indices])
            results['loc_l'].append(sampling_loc_l[batch_idx, indices])
            results['loc_r'].append(sampling_loc_r[batch_idx, indices])
            results['weight_l'].append(atten_weight_l[batch_idx, indices])
            results['weight_r'].append(atten_weight_r[batch_idx, indices])

        if targets is not None:
            results["gt_kpts_l"] = []
            results["gt_kpts_r"] = []
            results["gt_label"] = []

            for batch_idx in range(len(targets['labels'])):
                kpts = to_cpu(targets['kpts'][batch_idx])
                disp = to_cpu(targets['disp'][batch_idx])
                label = to_cpu(targets['labels'][batch_idx])

                kpts_l, kpts_r = kpts_disp_to_left_right(kpts, disp)
                kpts_l *= rearrange(image_size[batch_idx], 'n -> 1 1 n')
                kpts_r *= rearrange(image_size[batch_idx], 'n -> 1 1 n')

                results['gt_kpts_l'].append(kpts_l)
                results['gt_kpts_r'].append(kpts_r)
                results['gt_label'].append(label)

        return results

    @staticmethod
    @torch.no_grad()
    def reprojection(PL, PR, baseline, k2d_l, k2d_r):
        """
        Reproject 2D keypoints to 3D using the projection matrices and
        stereo baseline.

        Args:
            PL: Left camera projection matrix, shape [3, 4]
            PR: Right camera projection matrix, shape [3, 4]
            baseline: Baseline distance between the two cameras, shape [1]
            k2d_l: Left keypoints in 2D, shape [N, num_keypoints, 2]
            k2d_r: Right keypoints in 2D, shape [N, num_keypoints, 2]

        Returns:
            k3d: Reprojected 3D keypoints, shape [N, num_keypoints, 3]
        """
        Q = gen_reproj_matrix_batch(PL, PR, baseline)
        k3d = reproject_2d_to_3d_batch(k2d_l, k2d_r, Q)
        return k3d

    @staticmethod
    @torch.no_grad()
    def posefitting(k3d, conf=None, weights=None, legacy_weight_fallback=False):
        """
        Fit the pose of the 3D keypoints to get the sizes and poses.

        Args:
            k3d: 3D keypoints, shape [N, num_keypoints, 3]
            conf (optional): Confidence scores for the keypoints,
                             shape [N, num_keypoints, 1]
        Returns:
            A dictionary containing:
                "poses": list of N 4x4 homogeneous pose matrices,
                         shape [N, 4, 4]
                "scales": list of N box sizes [length, width, height],
                          shape [N, 3]
                "box3ds": list of N sets of 8 corner coordinates,
                          shape [N, 8, 3]
                "ax3ds": list of N axis endpoints in 3D, shape [N, 4, 3]
        """
        boxes = []
        for k, pt in enumerate(k3d):
            if not torch.isfinite(pt).all() or torch.any(pt[:, 2] <= 0):
                if conf is None:
                    raise ValueError('Ground-truth keypoints must be finite and in front of the camera')
                # Keep invalid detections as zero-volume false positives. Zero
                # disparity can otherwise send inf into SVD during validation.
                box = Box(torch.zeros(3), torch.eye(3), torch.zeros(3))
            else:
                try:
                    box = Box.from_keypoints(
                        pt,
                        None if conf is None else conf[k],
                        uncertainty_weight=None if weights is None else weights[k],
                        legacy_weight_fallback=legacy_weight_fallback)
                except ValueError:
                    if conf is None:
                        raise
                    # Unobservable predictions remain finite false positives.
                    box = Box(torch.zeros(3), torch.eye(3), torch.zeros(3))
            boxes.append(box)
        return KMOPS._format_boxes(boxes)

    @staticmethod
    def _format_boxes(boxes):
        axis_template = torch.tensor([
            [0, 0, 0], [.1, 0, 0], [0, .1, 0], [0, 0, .1]
        ], dtype=torch.float64)
        poses, scales, box3ds, ax3ds = [], [], [], []
        for box in boxes:
            R, t = box.get_pose()
            # Build 4x4 homogeneous matrix
            T = torch.eye(4, dtype=R.dtype, device=R.device)
            T[:3, :3] = R
            T[:3, 3] = t
            poses.append(T.tolist())
            scales.append(box.get_size().tolist())

            box3d = box.get_keypoints(num_k=8).to(torch.float32)
            box3ds.append(box3d.tolist())

            # Transform axis template using the computed pose
            ax3d = (R @ axis_template.T).T + t
            ax3d = ax3d.to(torch.float32)
            ax3ds.append(ax3d.tolist())

            # Release intermediate tensors
            del box, R, t, T, box3d, ax3d

        return {
            "poses": poses,
            "scales": scales,
            "box3ds": box3ds,
            "ax3ds": ax3ds,
        }

    @torch.no_grad()
    def fit_predictions(self, PL, PR, baseline, left, right, conf, sigma=None, frame_id=None):
        """Use the same configured fitting path in training and evaluation."""
        points = self.reprojection(PL, PR, baseline, left, right)
        fitting = getattr(self, 'cuboid_fitting', {})
        adaptive = getattr(self, 'adaptive_cuboid', {})
        use_sigma = getattr(self, 'use_uncertainty_for_fitting', False)
        if fitting.get('solver') == 'aniso_diff_reg' or getattr(self, 'use_aniso_diff_reg', False):
            if not hasattr(self, 'aniso_solver') or self.aniso_solver is None:
                from utils.aniso_diff_reg import AnisoDiffRegSolver
                self.aniso_solver = AnisoDiffRegSolver()
            if len(points) == 0:
                return self._format_boxes([])
            u = left[..., 0]  # Left camera image frame
            v = left[..., 1]
            d = left[..., 0] - right[..., 0]
            pred_uvd = torch.stack([u, v, d], dim=-1)
            var_uvd = sigma.square() if sigma is not None else None
            PL_t = torch.as_tensor(PL, device=points.device, dtype=torch.float32)
            base_t = torch.as_tensor(baseline, device=points.device, dtype=torch.float32)
            fx = PL_t[0, 0].expand(len(points))
            fy = PL_t[1, 1].expand(len(points))
            cx = PL_t[0, 2].expand(len(points))
            cy = PL_t[1, 2].expand(len(points))
            base_exp = base_t.view(-1).expand(len(points))
            with torch.amp.autocast('cuda', enabled=False):
                sol_out = self.aniso_solver(
                    pred_uvd=pred_uvd.float(),
                    fx=fx.float(),
                    fy=fy.float(),
                    cx=cx.float(),
                    cy=cy.float(),
                    baseline=base_exp.float(),
                    mask=None,
                    var_uvd=var_uvd,
                    debias_sigma_u=True,
                    is_left_coords=True,
                )
            boxes, diagnostics = [], []
            for i in range(len(points)):
                b = Box(sol_out['size'][i].detach().cpu(),
                        sol_out['R'][i].detach().cpu(),
                        sol_out['t'][i].detach().cpu())
                boxes.append(b)
                diagnostics.append({'R': sol_out['R'][i].detach().cpu(), 't': sol_out['t'][i].detach().cpu()})
            result = self._format_boxes(boxes)
            result['fit_diagnostics'] = diagnostics
            return result

        if use_sigma and sigma is None:
            raise ValueError('Configured uncertainty fitting requires predicted sigma')
        if fitting.get('solver') == 'spiw':
            from utils.spiw_fitting import fit_spiw_cuboid
            from utils.spiw_cache import frame_key
            if points.shape[1] != 20 or not use_sigma or adaptive.get('enabled', False):
                raise ValueError('SPIW requires all twenty candidates with sigma and no adaptive selector')
            settings = getattr(self, 'spiw_settings', {})
            calibration = getattr(self, 'spiw_calibration', None)
            if settings.get('require_calibration', True):
                if not getattr(self, 'spiw_checkpoint_verified', False) or calibration is None:
                    raise ValueError('Verify the loaded SPIW checkpoint with configure_spiw_checkpoint first')
                if frame_id is None:
                    raise ValueError('Calibrated SPIW needs frame identity to enforce the holdout')
                if frame_key(frame_id) in self.spiw_calibration_frame_ids:
                    raise ValueError('Calibration frame cannot be evaluated as held-out data')
            def array(value): return value.detach().cpu().numpy()
            boxes, diagnostics = [], []
            for index, point in enumerate(points):
                fit = fit_spiw_cuboid(array(left[index]), array(right[index]), array(PL), array(PR),
                    array(baseline), array(conf[index]), array(sigma[index]), calibration=calibration,
                    covariance_type=settings.get('covariance_type', 'full'),
                    robust_loss=settings.get('robust_loss', 'huber'),
                    huber_delta=fitting.get('huber_delta', 3.), max_nfev=fitting.get('max_nfev', 40),
                    initial_points=array(point))
                boxes.append(Box(fit.size, fit.rotation, fit.translation))
                diagnostics.append(fit.diagnostics())
            result = self._format_boxes(boxes)
            result['fit_diagnostics'] = diagnostics
            return result
        if fitting.get('solver', 'legacy') == 'legacy':
            weights = self.uncertainty_weights(PL, baseline, points, sigma) if use_sigma else None
            return self.posefitting(points, conf, weights)
        from utils.stereo_fitting import fit_stereo_cuboid
        enabled = adaptive.get('enabled', False)
        if enabled and points.shape[1] not in (20, 32):
            raise ValueError('Adaptive cuboid selection requires 20/32-point predictions')
        if enabled and not use_sigma:
            raise ValueError('Adaptive cuboid selection requires uncertainty fitting')
        precision = self.uncertainty_weights(PL, baseline, points, sigma) if enabled else None
        boxes, diagnostics = [], []
        def to_numpy(tensor):
            return tensor.detach().cpu().numpy()

        for index, point in enumerate(points):
            fit = fit_stereo_cuboid(
                to_numpy(point), to_numpy(left[index]), to_numpy(right[index]),
                to_numpy(PL), to_numpy(PR), to_numpy(conf[index]),
                huber_pixels=fitting.get('huber_delta', 3.),
                max_nfev=fitting.get('max_nfev', 40),
                sigma=to_numpy(sigma[index]) if use_sigma else None,
                sigma_floor_pixels=fitting.get('sigma_floor_pixels', .5),
                max_points=adaptive.get('max_points', 12) if enabled else None,
                selection_precision=to_numpy(precision[index]) if enabled else None,
                min_information_ratio=adaptive.get('min_information_ratio', 1e-4))
            boxes.append(Box(fit.size, fit.rotation, fit.translation))
            diagnostics.append(fit.diagnostics())
        result = self._format_boxes(boxes)
        result['fit_diagnostics'] = diagnostics
        return result

    def configure_spiw_checkpoint(self, checkpoint_path):
        """Bind an opt-in calibration to the actual checkpoint before inference."""
        import hashlib
        from utils.uncertainty_calibration import load_calibration
        settings = getattr(self, 'spiw_settings', {})
        calibration_file = settings.get('calibration_file')
        self.spiw_calibration = None
        self.spiw_calibration_frame_ids = set()
        if calibration_file:
            with open(checkpoint_path, 'rb') as stream:
                checkpoint_sha = hashlib.file_digest(stream, 'sha256').hexdigest()
            model, data = load_calibration(calibration_file, checkpoint_sha)
            self.spiw_calibration = model
            self.spiw_calibration_frame_ids = set(data['calibration_frame_ids'])
        elif settings.get('require_calibration', True):
            raise ValueError('SPIW calibration artifact is required')
        self.spiw_checkpoint_verified = True

    @staticmethod
    @torch.no_grad()
    def uncertainty_variance_3d(PL, baseline, k3d, sigma):
        """Approximate summed 3D variance from pixel standard deviations.

        sigma contains midpoint-u, midpoint-v, disparity standard deviations
        in pixels. The diagonal Jacobian approximation propagates disparity
        error into depth and then into X/Y.
        """
        fx = PL[0, 0].abs().clamp_min(1e-6)
        fy = PL[1, 1].abs().clamp_min(1e-6)
        b = baseline.reshape(-1)[0].abs().clamp_min(1e-6)
        x, y, z = k3d.unbind(-1)
        sigma_u, sigma_v, sigma_d = sigma.unbind(-1)
        var_z = (z.square() / (fx * b)).square() * sigma_d.square()
        var_u_left = sigma_u.square() + 0.25 * sigma_d.square()
        var_x = (z / fx).square() * var_u_left
        var_x = var_x + (x / z.clamp_min(1e-6)).square() * var_z
        var_y = (z / fy).square() * sigma_v.square()
        var_y = var_y + (y / z.clamp_min(1e-6)).square() * var_z
        return (var_x + var_y + var_z).clamp_min(1e-10)

    @staticmethod
    @torch.no_grad()
    def uncertainty_weights(PL, baseline, k3d, sigma):
        """Bounded relative precision for fitting each object's corners.

        Bounds prevent an uncalibrated head from removing every corner.
        """
        variance = KMOPS.uncertainty_variance_3d(
            PL, baseline, k3d, sigma)
        precision = variance.reciprocal()
        precision = torch.nan_to_num(precision, nan=0.0, posinf=0.0)
        reference = precision.median(dim=-1, keepdim=True).values.clamp_min(1e-10)
        return (precision / reference).clamp(0.05, 20.0)
