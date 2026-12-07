import unittest

import torch
import numpy as np

from kmops.kmops import KMOPS
from kmops.decoder import DeformableTransformer
from kmops.loss import SetCriterion
from kmops.matcher import HungarianMatcher
from utils.util import get_min_vol_ellipse
from utils.vis import visualize_with_gt


class FATRuntimeTests(unittest.TestCase):
    def test_degenerate_projected_boxes_have_finite_nonnegative_area(self):
        points = torch.stack((torch.zeros(8, 2),
                              torch.stack((torch.arange(8.), torch.zeros(8)), dim=-1)))
        centres, radii, rotations = get_min_vol_ellipse(points)
        self.assertTrue(all(torch.isfinite(value).all() for value in (centres, radii, rotations)))
        self.assertTrue((radii >= 0).all())

    def test_ellipse_is_translation_invariant_for_small_boxes(self):
        points = torch.tensor([[-1., -1], [1., -1], [1., 1], [-1., 1]]) * 1e-4
        _, radii, _ = get_min_vol_ellipse(points)
        _, shifted, _ = get_min_vol_ellipse(points + .5)
        torch.testing.assert_close(radii, shifted, rtol=5e-4, atol=1e-8)

    def test_zero_disparity_detection_becomes_zero_volume_false_positive(self):
        result = KMOPS.posefitting(torch.full((1, 8, 3), float('inf')), torch.ones(1, 8, 1))
        self.assertEqual(result['scales'], [[0., 0., 0.]])
        self.assertTrue(torch.isfinite(torch.tensor(result['poses'])).all())

    def test_invalid_ground_truth_remains_an_error(self):
        with self.assertRaisesRegex(ValueError, 'Ground-truth'):
            KMOPS.posefitting(torch.full((1, 8, 3), float('nan')))

    def test_visualization_accepts_empty_frames_and_twenty_one_classes(self):
        projection = torch.tensor([[60., 0, 32., 0], [0, 60., 32., 0], [0, 0, 1., 0]])
        points = torch.tensor([[[x, y, z] for x in (-.1, .1) for y in (-.1, .1)
                                for z in (.9, 1.1)]])
        axes = torch.tensor([[[0., 0, 1], [.1, 0, 1], [0, .1, 1], [0, 0, 1.1]]])
        image = np.zeros((64, 64, 3), dtype=np.uint8)
        for empty in (False, True):
            result = visualize_with_gt(image.copy(), image.copy(), points, torch.ones(1),
                                       torch.tensor([20]), axes,
                                       [] if empty else points,
                                       [] if empty else [20], [] if empty else axes,
                                       {20: 'fat_class_20'}, projection, projection)
            self.assertEqual(result.shape, (128, 128, 3))

    def test_entire_empty_batch_has_finite_loss_and_backward_in_both_variants(self):
        for uncertainty in (False, True):
            decoder = DeformableTransformer(num_classes=21, hidden_dim=32, num_queries=10,
                num_keypoints=8, feat_channels=[8, 16, 32], feat_strides=[8, 16, 32],
                num_levels=3, num_decoder_points=2, nhead=4, num_decoder_layers=2,
                dim_feedforward=64, uncertainty_enabled=uncertainty)
            features = [torch.randn(4, channels, size, size)
                        for channels, size in [(8, 8), (16, 4), (32, 2)]]
            masks = [torch.zeros(2, size, size, dtype=torch.bool) for size in (8, 4, 2)]
            output = decoder(features, masks)
            matcher = HungarianMatcher(2, 8, 4, 1, 8)
            criterion = SetCriterion(21, 8, 10,
                {'loss_ce': 1, 'loss_kpts': 8, 'loss_oks': 4, 'loss_conf': 1, 'loss_nll': .1}, matcher)
            targets = dict(labels=[torch.empty(0, dtype=torch.long) for _ in range(2)],
                           area=[torch.empty(0) for _ in range(2)],
                           kpts=[torch.empty(0, 8, 3) for _ in range(2)],
                           disp=[torch.empty(0, 8, 1) for _ in range(2)])
            loss = criterion(output, targets)['total_loss']
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in decoder.parameters() if p.grad is not None))


if __name__ == '__main__':
    unittest.main()
