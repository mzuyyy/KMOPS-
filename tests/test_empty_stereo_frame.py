import unittest

import torch
from PIL import Image

from dataset.transforms import Collect


class EmptyStereoFrameTests(unittest.TestCase):
    def test_empty_frame_remains_available_for_false_positive_evaluation(self):
        matrix = torch.tensor([[768., 0, 480., 0], [0, 768., 270., 0],
                               [0, 0, 1., 0]], dtype=torch.float64)
        images = {side: Image.new('RGB', (960, 540)) for side in ('left', 'right')}
        target = dict(boxes=[], labels=torch.empty(0, dtype=torch.int64),
                      proj_matrix_l=matrix, proj_matrix_r=matrix)
        _, result = Collect([0, 0, 0], [1, 1, 1], 8)(images, target)
        self.assertEqual(result['kpts_3d'].shape, (0, 8, 3))
        self.assertEqual(result['kpts'].shape, (0, 8, 3))
        self.assertEqual(result['disp'].shape, (0, 8, 1))


if __name__ == '__main__':
    unittest.main()
