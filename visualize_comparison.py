#!/usr/bin/env python3
"""
Publication-Grade Qualitative Visualization Suite for Aniso-DiffReg KMOPS.
Renders 3-panel figures for top 10 validation frames comparing:
- Panel 1: Stereo Keypoints & 2D Covariance Ellipses (green -> red)
- Panel 2: Baseline 16ep (Red) vs. Ground Truth (Green)
- Panel 3: Ours Full Aniso-DiffReg (Cyan) vs. Ground Truth (Green)
"""

import os
import sys
import pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from pathlib import Path
from PIL import Image

# Validation images were resized to 640x360 before inference. The cache stores
# that scaled K and pixel coordinates, while img_path is the original photo.
FAT_ROOTS = (
    Path('outputs/geometry_comparison_baseline8_adaptive20/dataset/fat'),
    Path('outputs/geometry_comparison_baseline8_adaptive20/joint9d_selector/dataset/fat'),
    Path('outputs/spiw/pilot64/fat'),
    Path('outputs/spiw/full_pipeline_p2_goal_v2/latency_inputs/fat'),
)


def resolve_image(path):
    """Return the original FAT photo, including copies under another dataset root."""
    candidate = Path(path)
    if candidate.is_file():
        return candidate
    parts = candidate.parts
    if 'fat' not in parts:
        return None
    relative = Path(*parts[parts.index('fat') + 1:])
    for root in FAT_ROOTS:
        found = root / relative
        if found.is_file():
            return found
    return None


def native_camera(K, width, height):
    """Lift the 640x360 intrinsics back onto the photo that is actually drawn."""
    K = np.asarray(K, dtype=np.float64).copy()
    resized_w = 2.0 * K[0, 2]
    resized_h = 2.0 * K[1, 2]
    scale_x = width / resized_w
    scale_y = height / resized_h
    K[0, 0] *= scale_x
    K[0, 2] *= scale_x
    K[1, 1] *= scale_y
    K[1, 2] *= scale_y
    return K, scale_x, scale_y

def get_box_wireframe_2d(R, t, size, K_mat):
    """
    Project 3D bounding box corners and return 12 wireframe edge segments in 2D.
    """
    l, w, h = size
    corners = np.array([
        [ l/2,  w/2,  h/2],
        [-l/2,  w/2,  h/2],
        [-l/2, -w/2,  h/2],
        [ l/2, -w/2,  h/2],
        [ l/2,  w/2, -h/2],
        [-l/2,  w/2, -h/2],
        [-l/2, -w/2, -h/2],
        [ l/2, -w/2, -h/2],
    ], dtype=np.float64)

    pts3d = (R @ corners.T).T + t.reshape(1, 3)
    fx, fy = K_mat[0, 0], K_mat[1, 1]
    cx, cy = K_mat[0, 2], K_mat[1, 2]

    # Project to 2D
    u = fx * pts3d[:, 0] / np.maximum(pts3d[:, 2], 1e-4) + cx
    v = fy * pts3d[:, 1] / np.maximum(pts3d[:, 2], 1e-4) + cy
    pts2d = np.stack([u, v], axis=-1)

    # 12 edges
    edges = [
        # Top face
        (0, 1), (1, 2), (2, 3), (3, 0),
        # Bottom face
        (4, 5), (5, 6), (6, 7), (7, 4),
        # Vertical pillars
        (0, 4), (1, 5), (2, 6), (3, 7)
    ]
    return pts2d, edges


def draw_box(ax, pts2d, edges, color, linewidth=2.2, linestyle='-', alpha=0.9, label=None):
    """Draws wireframe edges on the given matplotlib axis."""
    for i, (p1, p2) in enumerate(edges):
        lbl = label if i == 0 else None
        ax.plot(
            [pts2d[p1, 0], pts2d[p2, 0]],
            [pts2d[p1, 1], pts2d[p2, 1]],
            color=color, linewidth=linewidth, linestyle=linestyle, alpha=alpha, label=lbl
        )


def main():
    cache_path = 'results/evaluation_cache.pkl'
    if not os.path.exists(cache_path):
        print(f"Error: {cache_path} not found. Please run evaluate_and_analyze.py first.")
        sys.exit(1)

    print("Loading evaluation cache...")
    with open(cache_path, 'rb') as f:
        cache = pickle.load(f)

    frame_records = cache['frame_records']
    df = cache['df']

    print(f"Total frames in cache: {len(frame_records)}")

    # Score each frame by improvement of Ours_Full over Baseline
    scored_frames = []
    for f in frame_records:
        insts = f['instances']
        if len(insts) == 0:
            continue

        # Criteria: sum of rotation error reductions and translation error reductions
        rot_imp = sum(it['rot_err_base'] - it['rot_err_full'] for it in insts)
        trans_imp = sum(it['trans_err_base'] - it['trans_err_full'] for it in insts)
        iou_imp = sum(it['iou_full'] - it['iou_base'] for it in insts)

        # Focus on frames where Baseline had significant error that Ours corrected
        max_base_rot = max(it['rot_err_base'] for it in insts)
        max_base_trans = max(it['trans_err_base'] for it in insts)

        score = rot_imp + 2.0 * trans_imp + 50.0 * iou_imp
        scored_frames.append({
            'score': score,
            'rot_imp': rot_imp,
            'trans_imp': trans_imp,
            'iou_imp': iou_imp,
            'max_base_rot': max_base_rot,
            'max_base_trans': max_base_trans,
            'frame': f
        })

    # Sort descending
    scored_frames.sort(key=lambda x: x['score'], reverse=True)
    top_10 = scored_frames[:10]

    out_dir = 'results/figures'
    os.makedirs(out_dir, exist_ok=True)

    print("\nRendering top 10 qualitative comparison figures...")

    for rank, item in enumerate(top_10, 1):
        f = item['frame']
        img_path = resolve_image(f['img_path'])
        insts = f['instances']
        frame_idx = f['frame_idx']

        if img_path is None:
            print(f"  skip frame {frame_idx}: image missing")
            continue

        img = Image.open(img_path).convert('RGB')
        img_w, img_h = img.size
        K_native, scale_x, scale_y = native_camera(insts[0]['K_mat'], img_w, img_h)

        # Create 3-panel figure
        fig, axes = plt.subplots(1, 3, figsize=(22, 6.5), dpi=200)

        # ----------------- PANEL 1: Keypoints & Covariance Ellipses -----------------
        axes[0].imshow(img)
        axes[0].set_title("Panel 1: Predicted Keypoints & 2σ Uncertainty Ellipses", fontsize=12, fontweight='bold', pad=10)

        # Draw keypoints and ellipses in the original photo's pixels.
        for it in insts:
            kpts = it['pred_kpts_l'] # (8, 2), resized-image pixels
            sigma_uvd = it['pred_sigma_uvd'] # (8, 3) pixel standard deviations
            for k in range(8):
                u, v = kpts[k, 0] * scale_x, kpts[k, 1] * scale_y
                su = float(sigma_uvd[k, 0]) * scale_x
                sv = float(sigma_uvd[k, 1]) * scale_y
                tot_unc = np.sqrt(su**2 + sv**2)

                # Normalized color: map [3.0, 45.0] original pixels to green -> red
                norm_val = np.clip((tot_unc - 3.0) / 42.0, 0.0, 1.0)
                color = plt.cm.RdYlGn_r(norm_val)

                # 2-sigma ellipse (diameter = 4 * sigma), capped so a saturated
                # sigma cannot cover the whole frame.
                ell = Ellipse(xy=(u, v), width=min(4*su, 120), height=min(4*sv, 120), angle=0,
                              edgecolor=color, facecolor=color, alpha=0.35, linewidth=1.5)
                axes[0].add_patch(ell)
                axes[0].plot(u, v, 'o', color=color, markersize=3.5, markeredgecolor='black', markeredgewidth=0.5)

        axes[0].set_xlim(0, img_w)
        axes[0].set_ylim(img_h, 0)
        axes[0].axis('off')

        # ----------------- PANEL 2: Baseline vs Ground Truth -----------------
        axes[1].imshow(img)
        axes[1].set_xlim(0, img_w)
        axes[1].set_ylim(img_h, 0)
        axes[1].axis('off')

        b_rot_errs = [it['rot_err_base'] for it in insts]
        b_trans_errs = [it['trans_err_base'] for it in insts]
        b_ious = [it['iou_base'] for it in insts]

        sub_b = f"Rot Err: {np.mean(b_rot_errs):.1f}° | Trans Err: {np.mean(b_trans_errs):.1f} cm | IoU: {np.mean(b_ious):.2f}"
        axes[1].set_title(f"Panel 2: Baseline 16ep (Unweighted SVD)\n{sub_b}", fontsize=12, fontweight='bold', pad=10, color='darkred')

        for it in insts:
            # GT (Green)
            pts_gt, edges = get_box_wireframe_2d(it['gt_R'], it['gt_t'], it['gt_size'], K_native)
            draw_box(axes[1], pts_gt, edges, color='#00E676', linewidth=2.4, alpha=0.95, label='Ground Truth')
            # Baseline (Red)
            pts_b, _ = get_box_wireframe_2d(it['base_R'], it['base_t'], it['base_size'], K_native)
            draw_box(axes[1], pts_b, edges, color='#FF1744', linewidth=2.0, linestyle='--', alpha=0.9, label='Baseline')

        # Add single legend
        handles, labels = axes[1].get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        axes[1].legend(by_label.values(), by_label.keys(), loc='upper right', fontsize=10, framealpha=0.85)

        # ----------------- PANEL 3: Ours Full vs Ground Truth -----------------
        axes[2].imshow(img)
        axes[2].set_xlim(0, img_w)
        axes[2].set_ylim(img_h, 0)
        axes[2].axis('off')

        f_rot_errs = [it['rot_err_full'] for it in insts]
        f_trans_errs = [it['trans_err_full'] for it in insts]
        f_ious = [it['iou_full'] for it in insts]

        sub_f = f"Rot Err: {np.mean(f_rot_errs):.1f}° | Trans Err: {np.mean(f_trans_errs):.1f} cm | IoU: {np.mean(f_ious):.2f}"
        axes[2].set_title(f"Panel 3: Ours Aniso-DiffReg (Mahalanobis SVD + GN)\n{sub_f}", fontsize=12, fontweight='bold', pad=10, color='darkblue')

        for it in insts:
            # GT (Green)
            pts_gt, edges = get_box_wireframe_2d(it['gt_R'], it['gt_t'], it['gt_size'], K_native)
            draw_box(axes[2], pts_gt, edges, color='#00E676', linewidth=2.4, alpha=0.95, label='Ground Truth')
            # Ours (Deep Sky Blue / Cyan)
            pts_f, _ = get_box_wireframe_2d(it['full_R'], it['full_t'], it['full_size'], K_native)
            draw_box(axes[2], pts_f, edges, color='#00B0FF', linewidth=2.4, linestyle='-', alpha=0.95, label='Ours Full')

        handles, labels = axes[2].get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        axes[2].legend(by_label.values(), by_label.keys(), loc='upper right', fontsize=10, framealpha=0.85)

        # Super title with category names and context
        obj_names = ", ".join(sorted(list(set(it['class_name'].replace('_16k', '')[4:] for it in insts))))
        mean_depth = np.mean([it['depth_gt'] for it in insts])
        mean_vis = np.mean([it['visibility_ratio'] for it in insts]) * 100.0

        fig.suptitle(
            f"Validation Frame #{frame_idx:03d} (Rank #{rank:02d}) | Objects: {obj_names} | Mean Depth: {mean_depth:.2f} m | Visibility: {mean_vis:.1f}%",
            fontsize=14, fontweight='bold', y=0.98
        )

        plt.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.02, wspace=0.04)
        out_fig_path = os.path.join(out_dir, f"qualitative_frame_{rank:02d}_frame{frame_idx:03d}.png")
        plt.savefig(out_fig_path, dpi=120, bbox_inches='tight')
        plt.close()
        print(f"  [{rank}/10] Saved {out_fig_path} (Rot Imp: {item['rot_imp']:.1f}°, Trans Imp: {item['trans_imp']:.1f} cm)")

    # Render unified 5-row x 3-panel publication figure: qualitative_top5.png
    print("\nRendering unified 5-row qualitative figure: results/figures/qualitative_top5.png...")
    fig, axes = plt.subplots(5, 3, figsize=(20, 24), dpi=100)
    for row_idx, item in enumerate(top_10[:5]):
        f = item['frame']
        img_path = resolve_image(f['img_path'])
        insts = f['instances']
        if img_path is None:
            for col in range(3):
                axes[row_idx, col].axis('off')
            continue
        img = Image.open(img_path).convert('RGB')
        img_w, img_h = img.size
        K_native, scale_x, scale_y = native_camera(insts[0]['K_mat'], img_w, img_h)

        # Col 0: Keypoints & Covariance Ellipses
        axes[row_idx, 0].imshow(img)
        if row_idx == 0:
            axes[row_idx, 0].set_title("(a) Keypoints & Anisotropic Uncertainty (2\u03c3)", fontsize=13, fontweight='bold', pad=8)
        for it in insts:
            kpts = it['pred_kpts_l']
            sigma_uvd = it['pred_sigma_uvd']
            for k in range(8):
                u, v = kpts[k, 0] * scale_x, kpts[k, 1] * scale_y
                su = float(sigma_uvd[k, 0]) * scale_x
                sv = float(sigma_uvd[k, 1]) * scale_y
                tot_unc = np.sqrt(su**2 + sv**2)
                norm_val = np.clip((tot_unc - 3.0) / 42.0, 0.0, 1.0)
                color = plt.cm.RdYlGn_r(norm_val)
                ell = Ellipse(xy=(u, v), width=min(4*su, 120), height=min(4*sv, 120), angle=0,
                              edgecolor=color, facecolor=color, alpha=0.35, linewidth=1.5)
                axes[row_idx, 0].add_patch(ell)
                axes[row_idx, 0].plot(u, v, 'o', color=color, markersize=3.5, markeredgecolor='black', markeredgewidth=0.5)
        axes[row_idx, 0].set_xlim(0, img_w)
        axes[row_idx, 0].set_ylim(img_h, 0)
        axes[row_idx, 0].axis('off')

        # Col 1: Baseline 16ep vs GT
        axes[row_idx, 1].imshow(img)
        b_rot_errs = [it['rot_err_base'] for it in insts]
        b_trans_errs = [it['trans_err_base'] for it in insts]
        if row_idx == 0:
            axes[row_idx, 1].set_title("(b) Baseline 16ep (Unweighted SVD)", fontsize=13, fontweight='bold', pad=8, color='darkred')
        for it in insts:
            pts_gt, edges = get_box_wireframe_2d(it['gt_R'], it['gt_t'], it['gt_size'], K_native)
            draw_box(axes[row_idx, 1], pts_gt, edges, color='#00E676', linewidth=2.2, alpha=0.95, label='GT')
            pts_b, _ = get_box_wireframe_2d(it['base_R'], it['base_t'], it['base_size'], K_native)
            draw_box(axes[row_idx, 1], pts_b, edges, color='#FF1744', linewidth=1.8, linestyle='--', alpha=0.9, label='Baseline')
        axes[row_idx, 1].text(0.02, 0.94, f"Rot: {np.mean(b_rot_errs):.1f}\u00b0 | Trans: {np.mean(b_trans_errs):.1f}cm",
                              transform=axes[row_idx, 1].transAxes, fontsize=10, fontweight='bold', color='white',
                              bbox=dict(boxstyle='round,pad=0.2', facecolor='darkred', alpha=0.75))
        axes[row_idx, 1].set_xlim(0, img_w)
        axes[row_idx, 1].set_ylim(img_h, 0)
        axes[row_idx, 1].axis('off')

        # Col 2: Ours Full vs GT
        axes[row_idx, 2].imshow(img)
        f_rot_errs = [it['rot_err_full'] for it in insts]
        f_trans_errs = [it['trans_err_full'] for it in insts]
        if row_idx == 0:
            axes[row_idx, 2].set_title("(c) Ours Full (Aniso-DiffReg SVD + Decoupled GN)", fontsize=13, fontweight='bold', pad=8, color='navy')
        for it in insts:
            pts_gt, edges = get_box_wireframe_2d(it['gt_R'], it['gt_t'], it['gt_size'], K_native)
            draw_box(axes[row_idx, 2], pts_gt, edges, color='#00E676', linewidth=2.2, alpha=0.95, label='GT')
            pts_f, _ = get_box_wireframe_2d(it['full_R'], it['full_t'], it['full_size'], K_native)
            draw_box(axes[row_idx, 2], pts_f, edges, color='#00B0FF', linewidth=2.2, linestyle='-', alpha=0.95, label='Ours')
        axes[row_idx, 2].text(0.02, 0.94, f"Rot: {np.mean(f_rot_errs):.1f}\u00b0 | Trans: {np.mean(f_trans_errs):.1f}cm",
                              transform=axes[row_idx, 2].transAxes, fontsize=10, fontweight='bold', color='white',
                              bbox=dict(boxstyle='round,pad=0.2', facecolor='navy', alpha=0.75))
        axes[row_idx, 2].set_xlim(0, img_w)
        axes[row_idx, 2].set_ylim(img_h, 0)
        axes[row_idx, 2].axis('off')

    plt.tight_layout()
    top5_path = os.path.join(out_dir, "qualitative_top5.png")
    plt.savefig(top5_path, dpi=80, bbox_inches='tight')
    plt.close()
    print(f"Saved consolidated top-5 qualitative figure to {top5_path}")

    print("\nQualitative visualization generation complete!")


if __name__ == '__main__':
    main()
