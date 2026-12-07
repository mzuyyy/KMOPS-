import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from tools.convert_fat import (BASELINE, CLASS_NAMES, FAT_TO_KMOPS,
                               POSE_PERMUTATION, SIGNS, camera_matrices,
                               convert, convert_object, pair_stereo_objects, project, split_for_scene,
                               validate_image_audit)


class FATConversionTests(unittest.TestCase):
    def fixture(self):
        settings = {'camera_settings': [dict(name=side,
            intrinsic_settings=dict(fx=768., fy=768., cx=480., cy=270., s=0),
            captured_image_size=dict(width=960, height=540)) for side in ('left', 'right')]}
        pl, pr = camera_matrices(settings)
        angle = .4
        rotation = np.array([[np.cos(angle), -np.sin(angle), 0],
                             [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
        size = np.array([.1, .14, .08])
        centre = np.array([.03, -.05, 1.3])
        points = (SIGNS * size / 2) @ rotation.T + centre
        inverse_order = np.argsort(FAT_TO_KMOPS)
        transform = np.eye(4)
        transform[:3, :3] = rotation @ POSE_PERMUTATION.T
        transform[:3, 3] = centre * 100
        left = {'class': CLASS_NAMES[0], 'cuboid': (points[inverse_order] * 100).tolist(),
                'cuboid_centroid': (centre * 100).tolist(),
                'pose_transform_permuted': transform.T.tolist(),
                'projected_cuboid': project(points, pl)[inverse_order].tolist()}
        right = {'cuboid': ((points - [BASELINE, 0, 0])[inverse_order] * 100).tolist(),
                 'projected_cuboid': project(points, pr)[inverse_order].tolist()}
        return left, right, {CLASS_NAMES[0]: size * 100}, pl, pr, rotation, centre

    def test_metres_corner_order_pose_and_stereo_projection(self):
        left, right, dims, pl, pr, rotation, centre = self.fixture()
        obj, residual, projection = convert_object(left, dims, pl, pr, right)
        np.testing.assert_allclose(obj['rotation'], rotation, atol=1e-10)
        np.testing.assert_allclose(obj['translation'], centre)
        np.testing.assert_allclose(obj['size'], [.1, .14, .08])
        self.assertLess(residual, 1e-10)
        self.assertLess(projection, 1e-8)
        self.assertAlmostEqual(pr[0, 3], -768 * .06)

    def test_inconsistent_right_annotations_are_rejected(self):
        left, right, dims, pl, pr, _, _ = self.fixture()
        right = copy.deepcopy(right)
        right['projected_cuboid'][0][0] += 5
        with self.assertRaisesRegex(ValueError, 'Stereo projection mismatch'):
            convert_object(left, dims, pl, pr, right)

    def test_location_split_does_not_mix_scene_locations(self):
        for environment in ('kitchen', 'kitedemo', 'temple'):
            self.assertEqual([split_for_scene(f'{environment}_{i}') for i in range(5)],
                             ['train', 'train', 'train', 'val', 'test'])
        with self.assertRaises(ValueError):
            split_for_scene('kitchen_5')

    def test_repeated_classes_pair_instances_after_right_order_changes(self):
        left = [{'class': CLASS_NAMES[0], 'cuboid_centroid': [0, 0, 100]},
                {'class': CLASS_NAMES[0], 'cuboid_centroid': [20, 10, 150]}]
        right = [{'class': CLASS_NAMES[0], 'cuboid_centroid': [14, 10, 150]},
                 {'class': CLASS_NAMES[0], 'cuboid_centroid': [-6, 0, 100]}]
        pairs = pair_stereo_objects(left, right)
        self.assertIs(pairs[0], right[1])
        self.assertIs(pairs[1], right[0])

    def test_unmatched_stereo_instances_are_left_unpaired(self):
        left = [{'class': CLASS_NAMES[0], 'cuboid_centroid': [0, 0, 100]},
                {'class': CLASS_NAMES[1], 'cuboid_centroid': [20, 10, 150]}]
        right = [{'class': CLASS_NAMES[0], 'cuboid_centroid': [-6, 0, 100]}]
        pairs = pair_stereo_objects(left, right)
        self.assertIs(pairs[0], right[0])
        self.assertIsNone(pairs[1])

    def test_disjoint_subsets_of_same_class_do_not_force_a_false_pair(self):
        left = [{'class': CLASS_NAMES[0], 'cuboid_centroid': [0, 0, 100]},
                {'class': CLASS_NAMES[0], 'cuboid_centroid': [20, 10, 150]}]
        right = [{'class': CLASS_NAMES[0], 'cuboid_centroid': [34, 0, 100]},
                 {'class': CLASS_NAMES[0], 'cuboid_centroid': [14, 10, 150]}]
        pairs = pair_stereo_objects(left, right)
        self.assertIsNone(pairs[0])
        self.assertIs(pairs[1], right[1])

    def write_fixture(self, root):
        folder = root / 'mixed/kitchen_0'
        folder.mkdir(parents=True)
        left, right, dims, _, _, _, centre = self.fixture()
        left['visibility'] = right['visibility'] = 1
        right['class'] = left['class']
        right['cuboid_centroid'] = ((centre - [BASELINE, 0, 0]) * 100).tolist()
        settings = {'camera_settings': [dict(name=side,
            intrinsic_settings=dict(fx=768., fy=768., cx=480., cy=270., s=0),
            captured_image_size=dict(width=960, height=540)) for side in ('left', 'right')]}
        (folder / '_camera_settings.json').write_text(json.dumps(settings))
        (folder / '_object_settings.json').write_text(json.dumps({'exported_objects':
            [{'class': name, 'cuboid_dimensions': size.tolist()} for name, size in dims.items()]}))
        for side, obj in [('left', left), ('right', right)]:
            (folder / f'000000.{side}.json').write_text(json.dumps({'objects': [obj]}))
            Image.new('RGB', (960, 540)).save(folder / f'000000.{side}.jpg')
        return folder

    def test_camera_plane_crossing_object_is_counted_and_frame_retained(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = self.write_fixture(root)
            path = folder / '000000.left.json'
            data = json.loads(path.read_text())
            data['objects'][0]['cuboid'][0][2] = -1
            path.write_text(json.dumps(data))
            manifest = convert(root, root / 'labels', expected_frames=1, verify_images=True)
            self.assertEqual(manifest['skipped_nonpositive_depth_objects'], 1)
            self.assertEqual(manifest['splits']['train']['empty_frames'], 1)

    def test_out_of_frame_object_uses_same_minimum_corners_as_collect(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = self.write_fixture(root)
            for side in ('left', 'right'):
                path = folder / f'000000.{side}.json'
                data = json.loads(path.read_text())
                obj = data['objects'][0]
                obj['cuboid_centroid'][0] += 1000
                for point in obj['cuboid']:
                    point[0] += 1000
                path.write_text(json.dumps(data))
            manifest = convert(root, root / 'labels', expected_frames=1)
            self.assertEqual(manifest['skipped_out_of_frame_objects'], 1)
            self.assertEqual(manifest['splits']['train']['empty_frames'], 1)

    def test_audit_reports_multiple_bad_frames_and_does_not_publish_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = self.write_fixture(root)
            (folder / '000001.left.json').write_text('{broken')
            (folder / '000002.left.json').write_text('{}')
            for stem in ('000001', '000002'):
                for side in ('left', 'right'):
                    Image.new('RGB', (960, 540)).save(folder / f'{stem}.{side}.jpg')
            output = root / 'labels'
            with self.assertRaisesRegex(ValueError, '2 invalid frames'):
                convert(root, output, expected_frames=3, verify_images=True)
            report = json.loads((output / 'fat_validation_report.json').read_text())
            self.assertEqual(sum(report['errors'].values()), 2)
            self.assertEqual(len(report['errors']), 2)
            self.assertEqual(report['valid_frames'], 1)
            self.assertFalse((output / 'fat_manifest.json').exists())

    def test_rgb_audit_reuse_rejects_missing_files_or_incomplete_scans(self):
        audit = dict(decoded_rgb=True, source_frames=2, valid_frames=1,
                     errors={'ValueError: Stereo projection mismatch': 1})
        validate_image_audit(audit, 2)
        for change in (dict(valid_frames=0), dict(decoded_rgb=False),
                       dict(errors={'FileNotFoundError: missing': 1})):
            with self.assertRaisesRegex(ValueError, 'complete RGB decoding'):
                validate_image_audit(dict(audit, **change), 2)


if __name__ == '__main__':
    unittest.main()
