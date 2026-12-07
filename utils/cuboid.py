"""Canonical cuboid candidates and observation selection, independent of labels."""
import numpy as np


SIGNS = np.array([[1, 1, 1], [-1, 1, 1], [-1, -1, 1], [1, -1, 1],
                  [1, 1, -1], [-1, 1, -1], [-1, -1, -1], [1, -1, -1]], float)
# Must match Box.interp, including the order of the last two vertical edges.
INTERPOLATION_EDGES = ((0, 1), (3, 2), (4, 5), (7, 6),
                       (0, 3), (1, 2), (4, 7), (5, 6),
                       (0, 4), (1, 5), (3, 7), (2, 6))


def corner_interpolation(num_keypoints):
    """Map eight corner features to the existing 7/8/20/32 representations."""
    if num_keypoints == 7:
        faces = (tuple(range(8)), (0, 3, 4, 7), (1, 2, 5, 6),
                 (0, 1, 4, 5), (2, 3, 6, 7), (0, 1, 2, 3), (4, 5, 6, 7))
        return np.stack([np.eye(8)[list(face)].mean(axis=0) for face in faces])
    if num_keypoints not in (8, 20, 32):
        raise ValueError('Cuboid candidates must contain 7, 8, 20 or 32 points')
    rows = list(np.eye(8))
    coefficients = {8: (), 20: (.5,), 32: (.332, .667)}[num_keypoints]
    for parent, child in INTERPOLATION_EDGES:
        for coefficient in coefficients:
            rows.append((1 - coefficient) * np.eye(8)[parent]
                        + coefficient * np.eye(8)[child])
    return np.stack(rows)


def cuboid_coordinates(num_keypoints):
    """Dimensionless coordinates; multiply by size / 2 before rotation."""
    return corner_interpolation(num_keypoints) @ SIGNS


def select_cuboid_keypoints(active, precision, max_points=12,
                           min_information_ratio=1e-4):
    """Greedily maximize weighted affine information with a coverage safeguard.

    Uses predicted precision and known candidate coordinates only. Full affine
    rank is a conservative requirement for identifying all three size axes.
    If a budgeted subset becomes poorly conditioned, use all active candidates.
    Invisible/invalid candidates are never brought back by the safeguard.
    """
    active = np.asarray(active, dtype=bool).reshape(-1)
    precision = np.asarray(precision, dtype=float).reshape(-1)
    if precision.shape != active.shape:
        raise ValueError('Candidate precision must match the visibility mask')
    if isinstance(max_points, bool) or int(max_points) != max_points or max_points < 4:
        raise ValueError('Adaptive selection needs an integer budget of at least four points')
    if not np.isfinite(min_information_ratio) or not 0 < min_information_ratio < 1:
        raise ValueError('Information ratio must lie between zero and one')
    coordinates = cuboid_coordinates(len(active))
    if not np.isfinite(precision[active]).all() or (precision[active] <= 0).any():
        raise ValueError('Active candidate precision must be positive and finite')
    if not active.any():
        return active.copy(), 'unobservable'
    relative = precision / np.median(precision[active])
    relative = np.clip(relative, .05, 20.)
    design = np.c_[coordinates, np.ones(len(active))]
    weighted = design * np.sqrt(relative[:, None])

    def observable(mask):
        if mask.sum() < 4:
            return False
        singular = np.linalg.svd(weighted[mask], compute_uv=False)
        return singular[-1] / singular[0] >= min_information_ratio

    if not observable(active):
        return np.zeros_like(active), 'unobservable'
    if active.sum() <= max_points:
        return active.copy(), 'all_candidates'
    selected = np.zeros_like(active)
    information = np.eye(4) * 1e-6
    for _ in range(int(max_points)):
        available = np.flatnonzero(active & ~selected)
        inverse = np.linalg.inv(information)
        # Matrix determinant lemma gives the information gain of each point.
        gain = np.einsum('ij,jk,ik->i', weighted[available], inverse, weighted[available])
        best = available[np.argmax(gain)]
        selected[best] = True
        information += np.outer(weighted[best], weighted[best])
    if not observable(selected):
        return active.copy(), 'fallback_all_candidates'
    return selected, 'selected'
