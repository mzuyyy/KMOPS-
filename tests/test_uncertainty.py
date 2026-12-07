import math
import unittest

import torch

from kmops.decoder import DeformableTransformer
from kmops.kmops import KMOPS
from kmops.loss import SetCriterion
from utils.box import Box, get_canonical_box


class UncertaintyTests(unittest.TestCase):
    def test_shared_heads_have_identical_initialization_for_ablation(self):
        kwargs = dict(num_classes=21, hidden_dim=32, num_queries=5, num_keypoints=8,
                      feat_channels=[8, 16, 32], feat_strides=[8, 16, 32],
                      num_levels=3, num_decoder_points=2, nhead=4,
                      num_decoder_layers=2, dim_feedforward=64)
        torch.manual_seed(42)
        baseline = DeformableTransformer(**kwargs).state_dict()
        torch.manual_seed(42)
        improved = DeformableTransformer(**kwargs, uncertainty_enabled=True).state_dict()
        for name, value in baseline.items():
            torch.testing.assert_close(value, improved[name], rtol=0, atol=0,
                                       msg=f'Shared initialization changed: {name}')

    def test_decoder_exposes_sigma_at_every_supervised_stage(self):
        model = DeformableTransformer(
            num_classes=2, hidden_dim=32, num_queries=5, num_keypoints=8,
            feat_channels=[8, 16, 32], feat_strides=[8, 16, 32],
            num_levels=3, num_decoder_points=2, nhead=4,
            num_decoder_layers=2, dim_feedforward=64,
            aux_loss=True, uncertainty_enabled=True)
        features = [torch.randn(2, channels, size, size)
                    for channels, size in [(8, 8), (16, 4), (32, 2)]]
        masks = [torch.zeros(1, size, size, dtype=torch.bool)
                 for size in [8, 4, 2]]
        output = model(features, masks)
        self.assertEqual(output['pred_log_sigma'].shape, (1, 5, 8, 3))
        self.assertEqual(output['enc_outputs']['pred_log_sigma'].shape,
                         (1, 5, 8, 3))
        self.assertEqual(output['aux_outputs'][0]['pred_log_sigma'].shape,
                         (1, 5, 8, 3))

    def test_nll_masks_invisible_corners_and_has_gradient(self):
        criterion = SetCriterion(1, 8, 1, {'loss_nll': 1}, matcher=None)
        log_sigma = torch.full((1, 1, 8, 3), math.log(0.05),
                               requires_grad=True)
        outputs = {
            'pred_logits': torch.zeros(1, 1, 1),
            'pred_kpts': torch.full((1, 1, 8, 2), 0.55),
            'pred_disp': torch.full((1, 1, 8, 1), 0.05),
            'pred_conf': torch.zeros(1, 1, 8, 1),
            'pred_log_sigma': log_sigma,
        }
        keypoints = torch.cat([torch.full((1, 8, 2), 0.5),
                               torch.ones(1, 8, 1)], dim=-1)
        keypoints[0, 7, 2] = 0
        targets = {
            'labels': [torch.tensor([0])],
            'area': [torch.tensor([0.1])],
            'kpts': [keypoints],
            'disp': [torch.full((1, 8, 1), 0.05)],
        }
        indices = [(torch.tensor([0]), torch.tensor([0]))]
        first = criterion.compute_loss(outputs, targets, indices)['loss_nll']
        first.backward()
        self.assertGreater(log_sigma.grad.abs().sum().item(), 0)
        self.assertEqual(log_sigma.grad[0, 0, 7].abs().sum().item(), 0)
        keypoints[0, 7, :2] = 0.0
        second = criterion.compute_loss(outputs, targets, indices)['loss_nll']
        self.assertTrue(torch.allclose(first, second))

    def test_uncertainty_weight_reduces_outlier_influence(self):
        corners = get_canonical_box(torch.tensor([0.3, 0.1, 0.05]))
        angle = 0.4
        rotation = torch.tensor([
            [math.cos(angle), -math.sin(angle), 0],
            [math.sin(angle), math.cos(angle), 0],
            [0, 0, 1]], dtype=torch.float32)
        points = (rotation @ corners.T).T + torch.tensor([0.1, -0.1, 1.0])
        noisy = points.clone()
        noisy[0] += torch.tensor([0.15, -0.08, 0.04])
        plain = Box.from_keypoints(noisy, torch.ones(8))
        weighted = Box.from_keypoints(
            noisy, torch.ones(8),
            uncertainty_weight=torch.tensor([0.05] + [1.0] * 7))

        def rotation_error(box):
            relative = box.R @ rotation.T.to(box.R.dtype)
            cosine = ((torch.trace(relative) - 1) / 2).clamp(-1, 1)
            return torch.acos(cosine)

        self.assertLess(rotation_error(weighted), rotation_error(plain) / 3)

        projection = torch.tensor([
            [600., 0, 320., 0], [0, 600., 320., 0], [0, 0, 1., 0]])
        sigma = torch.ones(1, 8, 3)
        sigma[0, 0, 2] = 20
        weights = KMOPS.uncertainty_weights(
            projection, torch.tensor([0.05]), points[None], sigma)
        self.assertLess(weights[0, 0], weights[0, 1])

    def test_postprocess_converts_sigma_to_pixel_units(self):
        model = KMOPS(None, None, None)
        output = {
            'pred_logits': torch.zeros(1, 10, 2),
            'pred_kpts': torch.full((1, 10, 8, 2), 0.5),
            'pred_disp': torch.full((1, 10, 8, 1), 0.1),
            'pred_conf': torch.zeros(1, 10, 8, 1),
            'pred_log_sigma': torch.full(
                (1, 10, 8, 3), math.log(0.01)),
            'log_infos': [torch.zeros(1, 10, 1, 2),
                          torch.zeros(1, 10, 1, 1),
                          torch.zeros(1, 10, 1, 2),
                          torch.zeros(1, 10, 1, 1)],
        }
        result = model.postprocess(output, [(480, 640)])
        torch.testing.assert_close(
            result['sigma'][0][0, 0], torch.tensor([6.4, 4.8, 6.4]))


if __name__ == '__main__':
    unittest.main()
