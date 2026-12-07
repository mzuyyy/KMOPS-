#!/usr/bin/env python3
"""Convert official FAT annotations to KMOPS, without copying RGB/depth files.

Source format: NVIDIA's Falling Things readme_0.txt. Positions/dimensions are
centimetres, the baseline is 6 cm, and pose_transform_permuted is transposed
and permuted. Recover a proper rotation from all eight annotated cuboid corners
and check it against the documented pose, both projections, and stereo shift.

Split by scene location: locations 0/1/2 train, 3 validation, 4 test, for BOTH
single and mixed scenes. This is a custom split, not an official FAT benchmark.
"""
import argparse
import collections
import hashlib
import json
import pickle
from pathlib import Path
import time

import numpy as np
from scipy.optimize import linear_sum_assignment
from PIL import Image

CLASS_NAMES = (
    '002_master_chef_can_16k', '003_cracker_box_16k', '004_sugar_box_16k',
    '005_tomato_soup_can_16k', '006_mustard_bottle_16k', '007_tuna_fish_can_16k',
    '008_pudding_box_16k', '009_gelatin_box_16k', '010_potted_meat_can_16k',
    '011_banana_16k', '019_pitcher_base_16k', '021_bleach_cleanser_16k',
    '024_bowl_16k', '025_mug_16k', '035_power_drill_16k', '036_wood_block_16k',
    '037_scissors_16k', '040_large_marker_16k', '051_large_clamp_16k',
    '052_extra_large_clamp_16k', '061_foam_brick_16k',
)
LABELS = {name: index for index, name in enumerate(CLASS_NAMES)}
BASELINE = 0.06
FAT_TO_KMOPS = np.array([3, 2, 1, 0, 7, 6, 5, 4])
SIGNS = np.array([[1, 1, 1], [-1, 1, 1], [-1, -1, 1], [1, -1, 1],
                  [1, 1, -1], [-1, 1, -1], [-1, -1, -1], [1, -1, -1]])
POSE_PERMUTATION = np.array([[0., 0., 1.], [1., 0., 0.], [0., -1., 0.]])


def split_for_scene(scene):
    location = int(scene.rsplit('_', 1)[1])
    if location not in range(5):
        raise ValueError(f'Unexpected FAT scene location: {scene}')
    return 'val' if location == 3 else 'test' if location == 4 else 'train'


def camera_matrices(settings):
    cameras = {c['name']: c for c in settings['camera_settings']}
    matrices = []
    for side in ('left', 'right'):
        p = cameras[side]['intrinsic_settings']
        matrices.append(np.array([[p['fx'], p.get('s', 0), p['cx']],
                                  [0, p['fy'], p['cy']], [0, 0, 1.]]))
    if not np.allclose(matrices[0], matrices[1], atol=1e-6):
        raise ValueError('KMOPS expects rectified FAT cameras with equal intrinsics')
    if cameras['left']['captured_image_size'] != cameras['right']['captured_image_size']:
        raise ValueError('Stereo image dimensions differ')
    left = np.column_stack((matrices[0], np.zeros(3)))
    right = left.copy()
    right[0, 3] = -left[0, 0] * BASELINE
    return left, right


def project(points, matrix):
    hom = np.column_stack((points, np.ones(len(points)))) @ matrix.T
    return hom[:, :2] / hom[:, 2:]


def pair_stereo_objects(left_objects, right_objects):
    """Pair repeated classes using rectified 3D centres, not array order."""
    left_groups, right_groups = collections.defaultdict(list), collections.defaultdict(list)
    for index, obj in enumerate(left_objects):
        left_groups[obj['class'].lower()].append(index)
    for index, obj in enumerate(right_objects):
        right_groups[obj['class'].lower()].append(index)
    # FAT may annotate an object in only one camera when it is fully occluded
    # in the other. Such instances cannot provide stereo supervision; keep
    # only matched pairs and count the unmatched objects as skipped.
    pairs = [None] * len(left_objects)
    for name, left_ids in left_groups.items():
        right_ids = right_groups.get(name, [])
        if not right_ids:
            continue
        expected = np.array([left_objects[i]['cuboid_centroid'] for i in left_ids]) / 100.
        expected -= np.array([BASELINE, 0, 0])
        actual = np.array([right_objects[i]['cuboid_centroid'] for i in right_ids]) / 100.
        if expected.shape != (len(left_ids), 3) or actual.shape != (len(right_ids), 3):
            raise ValueError(f'Invalid stereo centroid shape: {name}')
        if not np.isfinite(expected).all() or not np.isfinite(actual).all():
            raise ValueError(f'Nonfinite stereo centroids: {name}')
        cost = np.linalg.norm(expected[:, None] - actual[None], axis=-1)
        # Dummy columns let every left instance remain unmatched. A large
        # penalty prioritises the number of valid pairs before their distance;
        # disjoint visible subsets must never be forced into a false pair.
        tolerance = 1e-4
        penalty = (len(left_ids) + 1) * tolerance
        gated = np.where(cost <= tolerance, cost, penalty * 2)
        assignment = np.column_stack((gated, np.full((len(left_ids), len(left_ids)), penalty)))
        rows, cols = linear_sum_assignment(assignment)
        for row, col in zip(rows, cols):
            if col < len(right_ids) and cost[row, col] <= tolerance:
                pairs[left_ids[row]] = right_objects[right_ids[col]]
    return pairs


def convert_object(obj, dimensions, left_matrix, right_matrix, right_obj):
    name = obj['class'].lower()  # FAT uses both _16k and _16K for mustard.
    size = np.asarray(dimensions[name], dtype=np.float64) / 100.
    points = np.asarray(obj['cuboid'], dtype=np.float64)[FAT_TO_KMOPS] / 100.
    centre = np.asarray(obj['cuboid_centroid'], dtype=np.float64) / 100.
    if (points.shape != (8, 3) or size.shape != (3,) or centre.shape != (3,)
            or not all(np.isfinite(a).all() for a in (points, size, centre))):
        raise ValueError(f'Invalid cuboid: {name}')
    if np.any(size <= 0) or np.any(points[:, 2] <= 0):
        raise ValueError(f'Invalid size or depth: {name}')
    canonical = SIGNS * size / 2.
    u, _, vh = np.linalg.svd(canonical.T @ (points - centre))
    rotation = vh.T @ u.T
    if np.linalg.det(rotation) < 0:
        raise ValueError(f'Cuboid corner order produces a reflection: {name}')
    reconstructed = canonical @ rotation.T + centre
    residual = float(np.max(np.linalg.norm(reconstructed - points, axis=1)))
    if residual > 1e-4:
        raise ValueError(f'Cuboid/dimensions mismatch: {name}, {residual:.6f} m')
    declared = np.asarray(obj['pose_transform_permuted'], dtype=np.float64).T
    if declared.shape != (4, 4) or not np.isfinite(declared).all():
        raise ValueError(f'Invalid declared pose: {name}')
    if not np.allclose(rotation, declared[:3, :3] @ POSE_PERMUTATION, atol=1e-3):
        raise ValueError(f'Cuboid/pose convention mismatch: {name}')
    if not np.allclose(centre, declared[:3, 3] / 100., atol=1e-4):
        raise ValueError(f'Cuboid/pose centroid mismatch: {name}')
    expected_left = np.asarray(obj['projected_cuboid'])[FAT_TO_KMOPS]
    expected_right = np.asarray(right_obj['projected_cuboid'])[FAT_TO_KMOPS]
    if (expected_left.shape != (8, 2) or expected_right.shape != (8, 2)
            or not np.isfinite(expected_left).all() or not np.isfinite(expected_right).all()):
        raise ValueError(f'Invalid projected cuboid: {name}')
    # Annotation coordinates are rounded; permit 0.1 pixel projection error.
    # Check the annotation against its own 3D corners. Rounded 3D coordinates
    # can produce a larger pixel difference after cuboid reconstruction near
    # the camera; the independent cuboid residual above checks that geometry.
    reprojection_error = max(float(np.abs(project(points, left_matrix) - expected_left).max()),
                             float(np.abs(project(points, right_matrix) - expected_right).max()))
    if reprojection_error > .1:
        raise ValueError(f'Stereo projection mismatch: {name}, {reprojection_error:.3f} px')
    right_points = np.asarray(right_obj['cuboid'])[FAT_TO_KMOPS] / 100.
    expected_shift = points - np.array([BASELINE, 0, 0])
    if not np.allclose(right_points, expected_shift, atol=1e-4):
        raise ValueError(f'Stereo baseline/rectification mismatch: {name}')
    record = dict(obj_name=name, label=LABELS[name], rotation=rotation.tolist(),
                  translation=centre.tolist(), size=size.tolist())
    return record, residual, reprojection_error


def validate_image_audit(audit, frames):
    """Reuse RGB decoding only when every prior frame reached that check.

    Projection errors occur after RGB decoding in convert_frame. No other
    failed-frame category is allowed, because it may precede image decoding.
    """
    allowed_errors = {'ValueError: Stereo projection mismatch'}
    errors = audit.get('errors', {})
    if (not audit.get('decoded_rgb') or audit.get('source_frames') != frames
            or audit.get('valid_frames', -1) + sum(errors.values()) != frames
            or set(errors) - allowed_errors):
        raise ValueError('Previous report does not prove complete RGB decoding')


def convert(root, output_dir, expected_frames=61500, verify_images=False, image_audit=None):
    root = Path(root).resolve()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    # A failed audit must not leave apparently usable labels from an older run.
    for name in ('fat_manifest.json', 'fat_train.pkl', 'fat_val.pkl', 'fat_test.pkl'):
        (output / name).unlink(missing_ok=True)
    annotations = sorted(root.glob('mixed/*/*.left.json'))
    annotations += sorted(root.glob('single/*/*/*.left.json'))
    if expected_frames and len(annotations) != expected_frames:
        raise ValueError(f'Expected {expected_frames} FAT frames, found {len(annotations)} at {root}')
    if image_audit is not None:
        validate_image_audit(image_audit, len(annotations))
    decode_images = verify_images and image_audit is None
    splits = {name: [] for name in ('train', 'val', 'test')}
    scenes = {name: set() for name in splits}
    counts = {name: collections.Counter() for name in splits}
    cache = {}
    skipped_occluded = skipped_unpaired = skipped_depth = skipped_out_of_frame = 0
    max_residual = max_projection = 0.
    errors = collections.Counter()
    examples = collections.defaultdict(list)
    started = time.monotonic()
    print(f'Auditing {len(annotations)} FAT pairs; decode RGB={decode_images}; '
          f'reuse verified RGB audit={image_audit is not None}', flush=True)
    for index, path in enumerate(annotations):
        try:
            # Continue across frames so a single cloud run reports all error
            # categories instead of discovering them one submission at a time.
            result = convert_frame(path, root, cache, decode_images)
        except (ValueError, KeyError, OSError, TypeError, IndexError, np.linalg.LinAlgError) as error:
            kind = f'{type(error).__name__}: {str(error).split(":")[0]}'
            errors[kind] += 1
            if len(examples[kind]) < 10:
                examples[kind].append(dict(frame=str(path.relative_to(root)), detail=str(error)))
        else:
            record, split, occluded, unpaired, depth, out_of_frame, residual, projection = result
            splits[split].append(record)
            scenes[split].add(path.parent.name)
            skipped_occluded += occluded
            skipped_unpaired += unpaired
            skipped_depth += depth
            skipped_out_of_frame += out_of_frame
            counts[split].update(o['obj_name'] for o in record['obj_list'])
            max_residual = max(max_residual, residual)
            max_projection = max(max_projection, projection)
        if (index + 1) % 2000 == 0 or index + 1 == len(annotations):
            print(f'Audited {index + 1}/{len(annotations)} pairs; invalid={sum(errors.values())}; '
                  f'elapsed={time.monotonic() - started:.0f}s', flush=True)
    audit = dict(status='failed' if errors else 'passed', source_frames=len(annotations),
                 valid_frames=sum(map(len, splits.values())), decoded_rgb=verify_images or image_audit is not None,
                 rgb_audit_reused=image_audit is not None,
                 previous_rgb_audit=image_audit,
                 errors=dict(errors), examples=dict(examples),
                 skipped_unpaired_stereo_objects=skipped_unpaired,
                 skipped_nonpositive_depth_objects=skipped_depth,
                 skipped_out_of_frame_objects=skipped_out_of_frame,
                 elapsed_seconds=time.monotonic() - started)
    (output / 'fat_validation_report.json').write_text(json.dumps(audit, indent=2) + '\n')
    if errors:
        raise ValueError(f'FAT audit found {sum(errors.values())} invalid frames across {len(errors)} '
                         f'error categories. See {output / "fat_validation_report.json"}')
    for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test')):
        if scenes[a] & scenes[b]:
            raise ValueError('Scene location leakage')
    manifest = dict(source='duymaingoc/kmops-fat-complete-20260929',
                    converter_sha256=globals().get('CONVERTER_SOURCE_SHA256') or hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    source_frames=len(annotations), units='metres', baseline_metres=BASELINE,
                    class_names=list(CLASS_NAMES), symmetry_protocol='All FAT classes use annotated orientation (asymmetric).',
                    split_protocol='Custom scene-location split: 0/1/2 train, 3 val, 4 test; shared across single/mixed.',
                    skipped_fully_occluded_objects=skipped_occluded,
                    skipped_unpaired_stereo_objects=skipped_unpaired,
                    skipped_nonpositive_depth_objects=skipped_depth,
                    skipped_out_of_frame_objects=skipped_out_of_frame,
                    max_cuboid_residual_metres=max_residual, max_reprojection_error_pixels=max_projection,
                    splits={})
    for split, records in splits.items():
        path = output / f'fat_{split}.pkl'
        with path.open('wb') as stream:
            pickle.dump(records, stream, protocol=pickle.HIGHEST_PROTOCOL)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest['splits'][split] = dict(frames=len(records), objects=sum(counts[split].values()),
                                         empty_frames=sum(not r['obj_list'] for r in records),
                                         objects_per_class=dict(counts[split]),
                                         scenes=sorted(scenes[split]), sha256=digest)
        print(f'{split}: {len(records)} pairs, {sum(counts[split].values())} objects', flush=True)
    (output / 'fat_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


def convert_frame(path, root, cache, verify_images=False):
    folder = path.parent
    if folder not in cache:
        cameras = json.loads((folder / '_camera_settings.json').read_text())
        objects = json.loads((folder / '_object_settings.json').read_text())
        dims = {obj['class'].lower(): obj['cuboid_dimensions'] for obj in objects['exported_objects']}
        image_size = next(c['captured_image_size'] for c in cameras['camera_settings'] if c['name'] == 'left')
        cache[folder] = (*camera_matrices(cameras), dims, (image_size['width'], image_size['height']))
    left_matrix, right_matrix, dims, image_size = cache[folder]
    stem = path.name.removesuffix('.left.json')
    image_paths = [folder / f'{stem}.{side}.jpg' for side in ('left', 'right')]
    if not all(image.is_file() for image in image_paths):
        raise FileNotFoundError(image_paths)
    left = json.loads(path.read_text())
    right = json.loads((folder / f'{stem}.right.json').read_text())
    right_objects = pair_stereo_objects(left['objects'], right['objects'])
    if verify_images:
        for image_path in image_paths:
            with Image.open(image_path) as image:
                if image.mode != 'RGB':
                    raise ValueError(f'Expected RGB image: {image_path}')
                if image.size != image_size:
                    raise ValueError(f'RGB/camera image dimensions differ: {image_path}')
                image.load()
    split = split_for_scene(folder.name)
    obj_list = []
    skipped_occluded = skipped_unpaired = skipped_depth = skipped_out_of_frame = 0
    max_residual = max_projection = 0.
    for obj, right_obj in zip(left['objects'], right_objects):
        if right_obj is None:
            skipped_unpaired += 1
            continue
        if min(obj['visibility'], right_obj['visibility']) <= 0:
            skipped_occluded += 1
            continue
        points = np.asarray(obj['cuboid'], dtype=np.float64)
        if points.shape == (8, 3) and np.isfinite(points).all() and np.any(points[:, 2] <= 0):
            # A visible mesh may have a bounding cuboid crossing the camera
            # plane. KMOPS's positive disparity targets cannot represent it.
            skipped_depth += 1
            continue
        if points.shape == (8, 3) and np.isfinite(points).all():
            projected_left = project(points / 100., left_matrix)
            projected_right = project(points / 100., right_matrix)
            visible = (((projected_left >= 0) & (projected_left <= image_size)).all(axis=-1)
                       & ((projected_right >= 0) & (projected_right <= image_size)).all(axis=-1))
            if visible.sum() < 4:
                # Same visibility rule as Collect: these instances cannot be
                # supervised even at the uncropped native image resolution.
                skipped_out_of_frame += 1
                continue
        record, residual, projection = convert_object(obj, dims, left_matrix, right_matrix, right_obj)
        obj_list.append(record)
        max_residual = max(max_residual, residual)
        max_projection = max(max_projection, projection)
    image_id = str(path.relative_to(root)).removesuffix('.left.json')
    record = dict(image_id=image_id, img_path=[str(p) for p in image_paths],
                             obj_list=obj_list, proj_matrix_l=left_matrix.tolist(),
                             proj_matrix_r=right_matrix.tolist(), baseline=BASELINE)
    return record, split, skipped_occluded, skipped_unpaired, skipped_depth, skipped_out_of_frame, max_residual, max_projection


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True)
    parser.add_argument('--output_dir', default='data')
    parser.add_argument('--expected_frames', type=int, default=61500)
    parser.add_argument('--verify-images', action='store_true', help='Decode every RGB image during the full audit')
    parser.add_argument('--verified-image-audit', help='Prior full audit of the same immutable FAT data')
    args = parser.parse_args()
    prior_audit = json.loads(Path(args.verified_image_audit).read_text()) if args.verified_image_audit else None
    convert(args.root, args.output_dir, args.expected_frames, args.verify_images, prior_audit)
