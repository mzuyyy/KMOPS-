import unittest

import numpy as np

from evaluators.pose6d_validator import compute_3d_iou_batch, match_iou


def _translated_pose(x=0.0, y=0.0, z=0.0):
    pose = np.eye(4, dtype=np.float32)
    pose[:3, 3] = [x, y, z]
    return pose


class Compute3dIouBatchTest(unittest.TestCase):
    def _compute_iou(self, prediction_poses, ground_truth_poses):
        prediction_poses = np.asarray(prediction_poses, dtype=np.float32)
        ground_truth_poses = np.asarray(ground_truth_poses, dtype=np.float32)
        prediction_sizes = np.ones((len(prediction_poses), 3), dtype=np.float32)
        ground_truth_sizes = np.ones(
            (len(ground_truth_poses), 3), dtype=np.float32)

        return compute_3d_iou_batch(
            prediction_poses,
            ground_truth_poses,
            prediction_sizes,
            ground_truth_sizes,
            np.zeros(len(prediction_poses), dtype=np.int32),
            np.zeros(len(ground_truth_poses), dtype=np.int32),
            ['asymmetric_box'],
        )

    def test_identical_boxes_have_unit_iou(self):
        ious = self._compute_iou(
            [_translated_pose()], [_translated_pose()])

        np.testing.assert_allclose(ious, [[1.0]], rtol=0.0, atol=1e-7)

    def test_partially_overlapping_boxes_use_xyz_bounds(self):
        ious = self._compute_iou(
            [_translated_pose()], [_translated_pose(x=0.4)])

        # Unit cubes offset by 0.4 along x intersect in a 0.6 x 1 x 1
        # volume, so IoU = 0.6 / (1 + 1 - 0.6) = 3 / 7.
        np.testing.assert_allclose(ious, [[3.0 / 7.0]], rtol=0.0, atol=1e-7)

    def test_disjoint_boxes_have_zero_iou(self):
        ious = self._compute_iou(
            [_translated_pose()], [_translated_pose(x=2.0)])

        np.testing.assert_allclose(ious, [[0.0]], rtol=0.0, atol=1e-7)

    def test_returns_all_pairwise_ious_for_batches(self):
        ious = self._compute_iou(
            [_translated_pose(), _translated_pose(x=2.0)],
            [_translated_pose(), _translated_pose(x=0.4)],
        )

        expected = np.array([
            [1.0, 3.0 / 7.0],
            [0.0, 0.0],
        ])
        np.testing.assert_allclose(ious, expected, rtol=0.0, atol=1e-7)

    def test_iou_matching_rejects_disjoint_prediction(self):
        ground_truth_poses = np.stack([_translated_pose()])
        prediction_poses = np.stack([
            _translated_pose(x=2.0),
            _translated_pose(x=0.4),
        ])
        ground_truth_ids = np.array([0], dtype=np.int32)
        prediction_ids = np.array([0, 0], dtype=np.int32)
        ground_truth_sizes = np.ones((1, 3), dtype=np.float32)
        prediction_sizes = np.ones((2, 3), dtype=np.float32)

        ground_truth_matches, prediction_matches, order = match_iou(
            ground_truth_ids,
            ground_truth_poses,
            ground_truth_sizes,
            prediction_ids,
            prediction_poses,
            prediction_sizes,
            np.array([0.9, 0.8], dtype=np.float32),
            [0.25],
            0.1,
            ['asymmetric_box'],
        )

        np.testing.assert_array_equal(order, [0, 1])
        np.testing.assert_array_equal(prediction_matches, [[-1, 0]])
        np.testing.assert_array_equal(ground_truth_matches, [[1]])


if __name__ == '__main__':
    unittest.main()
