#!/usr/bin/env python3
"""
Render publication-grade qualitative comparison figures for Chapter 5 of the thesis:
- Combined 3-scenario grid: figures/fig5_3_three_cases.png
- Individual scenario rows: figures/fig5_3a_near_clear.png,
  figures/fig5_3b_heavy_mixed.png, figures/fig5_3c_far_ellipsoid.png
"""

import pickle
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import numpy as np
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parent.parent
CACHE_PATH = REPO_ROOT / 'results' / 'evaluation_cache.pkl'
OUT_DIR = REPO_ROOT / 'figures'

FAT_ROOTS = (
    REPO_ROOT / 'outputs/geometry_comparison_baseline8_adaptive20/dataset/fat',
    REPO_ROOT / 'outputs/geometry_comparison_baseline8_adaptive20/joint9d_selector/dataset/fat',
    REPO_ROOT / 'outputs/spiw/pilot64/fat',
    REPO_ROOT / 'outputs/spiw/full_pipeline_p2_goal_v2/latency_inputs/fat',
    REPO_ROOT / 'outputs/spiw/n1_n2_diagnostics/n1/images',
)

BOX_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)


def resolve_image(path: str) -> Path:
    """Resolve an image path from the evaluation cache onto local FAT copies."""
    candidate = Path(path)
    if candidate.is_file():
        return candidate
    parts = candidate.parts
    if 'fat' in parts:
        rel = Path(*parts[parts.index('fat') + 1:])
        for root in FAT_ROOTS:
            found = root / rel
            if found.is_file():
                return found
    raise FileNotFoundError(f"Could not resolve image path: {path}")


def native_camera(K, width: int, height: int) -> np.ndarray:
    """Scale stored 640x360 intrinsics back to the native photo resolution."""
    K = np.asarray(K, dtype=np.float64).copy()
    sx = width / (2.0 * K[0, 2])
    sy = height / (2.0 * K[1, 2])
    K[0, 0] *= sx
    K[0, 2] *= sx
    K[1, 1] *= sy
    K[1, 2] *= sy
    return K


def project_box(R, t, size, K: np.ndarray) -> np.ndarray:
    """Project 8 corners of a 3D bounding box into pixel coordinates."""
    l, w, h = size
    corners = np.array([
        [ l/2,  w/2,  h/2], [-l/2,  w/2,  h/2], [-l/2, -w/2,  h/2], [ l/2, -w/2,  h/2],
        [ l/2,  w/2, -h/2], [-l/2,  w/2, -h/2], [-l/2, -w/2, -h/2], [ l/2, -w/2, -h/2],
    ], dtype=np.float64)
    pts3d = (np.asarray(R, dtype=np.float64) @ corners.T).T + np.asarray(t, dtype=np.float64).reshape(1, 3)
    u = K[0, 0] * pts3d[:, 0] / np.maximum(pts3d[:, 2], 1e-4) + K[0, 2]
    v = K[1, 1] * pts3d[:, 1] / np.maximum(pts3d[:, 2], 1e-4) + K[1, 2]
    return np.stack([u, v], axis=-1)


def draw_wireframe(ax, pts2d: np.ndarray, color: str, lw: float = 2.0,
                   ls: str = '-', alpha: float = 0.95, zorder: int = 3) -> None:
    """Draw 3D bounding box wireframe edges on a 2D image axis."""
    for a, b in BOX_EDGES:
        ax.plot(
            [pts2d[a, 0], pts2d[b, 0]],
            [pts2d[a, 1], pts2d[b, 1]],
            color=color, linewidth=lw, linestyle=ls, alpha=alpha,
            solid_capstyle='round', zorder=zorder,
        )


def compute_cov3d(u: float, v: float, d: float, sig_uvd,
                  fx: float, fy: float, cx: float, cy: float,
                  baseline: float = 0.06) -> np.ndarray:
    """Propagate (u, v, d) standard deviations to 3D camera-frame covariance (m^2)."""
    d = max(float(d), 1.0)
    inv_d = 1.0 / d
    inv_d2 = inv_d * inv_d
    J = np.array([
        [baseline * inv_d, 0.0, -(u - cx) * baseline * inv_d2],
        [0.0, (fx / fy) * baseline * inv_d, -(v - cy) * (fx / fy) * baseline * inv_d2],
        [0.0, 0.0, -fx * baseline * inv_d2],
    ], dtype=np.float64)
    return J @ np.diag(np.asarray(sig_uvd, dtype=np.float64) ** 2) @ J.T + 1e-4 * np.eye(3)


def ellipsoid_mesh(cov_m: np.ndarray, scale_xy: float = 100.0, scale_z: float = 1.0,
                   nu: int = 40, nv: int = 24):
    """Return surface coordinates (X, Y, Z) and sorted 1-sigma radii (meters)."""
    eigvals, eigvecs = np.linalg.eigh(cov_m)
    eigvals = np.maximum(eigvals, 0.0)
    radii = np.sqrt(eigvals)
    u_ang = np.linspace(0.0, 2.0 * np.pi, nu)
    v_ang = np.linspace(0.0, np.pi, nv)
    xs = np.outer(np.cos(u_ang), np.sin(v_ang))
    ys = np.outer(np.sin(u_ang), np.sin(v_ang))
    zs = np.outer(np.ones_like(u_ang), np.cos(v_ang))
    sphere = np.stack([xs, ys, zs], axis=-1)
    pts = sphere @ np.diag(radii) @ eigvecs.T
    return pts[..., 0] * scale_xy, pts[..., 1] * scale_xy, pts[..., 2] * scale_z, radii


def fmt_vn(val: float, decimals: int = 1) -> str:
    """Format a number using Vietnamese decimal commas."""
    return f"{val:.{decimals}f}".replace('.', ',')


def fmt_tick(val: float) -> str:
    """Format axis ticks concisely without trailing .0."""
    if abs(val) < 1e-9:
        return "0"
    if abs(val - round(val)) < 1e-6:
        return str(int(round(val)))
    return f"{val:.1f}".replace('.', ',')


def nice_lim_xy(val: float) -> float:
    for step in (5, 10, 15, 20, 25, 30, 40, 50, 75, 100, 150, 200, 250, 300, 400):
        if step >= val:
            return float(step)
    return float(np.ceil(val / 50.0) * 50.0)


def nice_lim_z(val: float) -> float:
    for step in (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0):
        if step >= val:
            return float(step)
    return float(np.ceil(val / 5.0) * 5.0)


def render_scenario_row(fig, spec, sc, by_idx, collect_row_axes=False):
    """Render one complete scenario row (header + 4 panels + metric footers)."""
    inner = gridspec.GridSpecFromSubplotSpec(
        3, 4, subplot_spec=spec,
        height_ratios=[0.13, 1.0, 0.21],
        width_ratios=[1.0, 1.0, 1.0, 0.96],
        hspace=0.07, wspace=0.028,
    )

    ax_hdr = fig.add_subplot(inner[0, :])
    ax_hdr.axis('off')
    ax_hdr.text(0.0, 0.42, sc['title'], ha='left', va='center',
                fontsize=11.4, fontweight='bold', color='#0F172A')
    ax_hdr.text(1.0, 0.42, sc['meta'], ha='right', va='center',
                fontsize=9.5, color='#475569')
    ax_hdr.axhline(0.05, color='#E2E8F0', lw=1.0, xmin=0.0, xmax=1.0)

    record = by_idx[sc['idx']]
    insts = record['instances']
    img = Image.open(resolve_image(record['img_path'])).convert('RGB')
    w, h = img.size
    K = native_camera(insts[0]['K_mat'], w, h)
    x0, x1, y0, y1 = sc['crop']

    row_axes = []
    for c_idx, mode in enumerate(('gt', 'base', 'full')):
        ax = fig.add_subplot(inner[1, c_idx])
        if collect_row_axes:
            row_axes.append(ax)
        ax.imshow(img)
        for it in insts:
            pts_gt = project_box(it['gt_R'], it['gt_t'], it['gt_size'], K)
            if mode == 'gt':
                draw_wireframe(ax, pts_gt, '#00E676', lw=2.3, ls='-', alpha=0.95)
            elif mode == 'base':
                draw_wireframe(ax, pts_gt, '#00E676', lw=1.2, ls='-', alpha=0.68, zorder=2)
                pts_b = project_box(it['base_R'], it['base_t'], it['base_size'], K)
                draw_wireframe(ax, pts_b, '#FF1744', lw=2.1, ls='--', alpha=0.95, zorder=4)
            else:
                draw_wireframe(ax, pts_gt, '#00E676', lw=1.2, ls='-', alpha=0.68, zorder=2)
                pts_f = project_box(it['full_R'], it['full_t'], it['full_size'], K)
                draw_wireframe(ax, pts_f, '#00B0FF', lw=2.2, ls='-', alpha=0.97, zorder=4)

        ax.set_xlim(x0, x1)
        ax.set_ylim(y1, y0)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor('#CBD5E1')
            sp.set_linewidth(0.9)

        ax_ft = fig.add_subplot(inner[2, c_idx])
        ax_ft.axis('off')
        if mode == 'gt':
            ax_ft.text(0.5, 0.50, f"Location 3 · Khung #{sc['idx']}\nẢnh gốc 960×540",
                       ha='center', va='center', fontsize=8.6, color='#64748B', linespacing=1.32)
        elif mode == 'base':
            rb = float(np.mean([it['rot_err_base'] for it in insts]))
            tb = float(np.mean([it['trans_err_base'] for it in insts]))
            ib = float(np.mean([it['iou_base'] for it in insts]))
            if sc['show_iou']:
                txt = f"Sai số góc: {fmt_vn(rb)}°  ·  Tịnh tiến: {fmt_vn(tb)} cm\nIoU 3D trung bình: {fmt_vn(ib, 2)}"
            else:
                txt = f"Sai số góc: {fmt_vn(rb)}°\nSai số tịnh tiến: {fmt_vn(tb)} cm"
            ax_ft.text(0.5, 0.50, txt, ha='center', va='center', fontsize=8.8,
                       fontweight='bold', color='#B91C1C', linespacing=1.32,
                       bbox=dict(boxstyle='round,pad=0.30', facecolor='#FEF2F2', edgecolor='#FECACA', lw=0.85))
        else:
            rf = float(np.mean([it['rot_err_full'] for it in insts]))
            tf = float(np.mean([it['trans_err_full'] for it in insts]))
            if_ = float(np.mean([it['iou_full'] for it in insts]))
            if sc['show_iou']:
                txt = f"Sai số góc: {fmt_vn(rf)}°  ·  Tịnh tiến: {fmt_vn(tf)} cm\nIoU 3D trung bình: {fmt_vn(if_, 2)}"
            else:
                txt = f"Sai số góc: {fmt_vn(rf)}°\nSai số tịnh tiến: {fmt_vn(tf)} cm"
            ax_ft.text(0.5, 0.50, txt, ha='center', va='center', fontsize=8.8,
                       fontweight='bold', color='#0369A1', linespacing=1.32,
                       bbox=dict(boxstyle='round,pad=0.30', facecolor='#F0F9FF', edgecolor='#BAE6FD', lw=0.85))

    # Column 4: 3D Uncertainty Ellipsoid
    ax3d = fig.add_subplot(inner[1, 3], projection='3d')
    if collect_row_axes:
        row_axes.append(ax3d)
    ax3d.set_facecolor('white')
    for axis in (ax3d.xaxis, ax3d.yaxis, ax3d.zaxis):
        axis.pane.fill = True
        axis.pane.set_facecolor((0.975, 0.985, 1.0, 1.0))
        axis.pane.set_edgecolor('#CBD5E1')
        axis._axinfo['grid']['color'] = (0.86, 0.90, 0.95, 0.85)
        axis._axinfo['grid']['linewidth'] = 0.5

    K_raw = np.asarray(insts[0]['K_mat'], dtype=np.float64)
    fx, fy, cx, cy = K_raw[0, 0], K_raw[1, 1], K_raw[0, 2], K_raw[1, 2]
    it_t = insts[sc['obj_idx']]
    Z_obj = float(it_t['full_t'][2])
    d_obj = fx * 0.06 / max(Z_obj, 0.1)
    kpts_raw = np.asarray(it_t['pred_kpts_l'], dtype=np.float64)
    sig_raw = np.asarray(it_t['pred_sigma_uvd'], dtype=np.float64)

    if sc['ell_mode'] == 'single':
        k = sc['kpt_idx']
        S = compute_cov3d(kpts_raw[k, 0], kpts_raw[k, 1], d_obj, sig_raw[k], fx, fy, cx, cy)
        X, Y, Z, radii = ellipsoid_mesh(S, scale_xy=100.0, scale_z=1.0)
        ax3d.plot_surface(X, Y, Z, color='#0284C7', alpha=0.36, linewidth=0, antialiased=True, shade=True, rstride=2, cstride=2)
        ax3d.plot_wireframe(X, Y, Z, color='#0369A1', alpha=0.44, linewidth=0.45, rstride=6, cstride=5)
        max_xy = float(max(np.max(np.abs(X)), np.max(np.abs(Y))))
        max_z = float(np.max(np.abs(Z)))
        sxy_cm = float(np.mean(radii[:2]) * 100.0)
        sz_m = float(radii[2])
        ratio = float(radii[2] / max(np.mean(radii[:2]), 1e-6))
        ell_txt = sc['ell_note_fmt'].format(sxy=fmt_vn(sxy_cm, 1), sz=fmt_vn(sz_m, 2), rat=f"{ratio:.0f}")
    else:
        kv, ko = sc['kpt_vis'], sc['kpt_occ']
        Sv = compute_cov3d(kpts_raw[kv, 0], kpts_raw[kv, 1], d_obj, sig_raw[kv], fx, fy, cx, cy)
        So = compute_cov3d(kpts_raw[ko, 0], kpts_raw[ko, 1], d_obj, sig_raw[ko], fx, fy, cx, cy)
        Xo, Yo, Zo, ro = ellipsoid_mesh(So, scale_xy=100.0, scale_z=1.0)
        Xv, Yv, Zv, rv = ellipsoid_mesh(Sv, scale_xy=100.0, scale_z=1.0)
        ax3d.plot_surface(Xo, Yo, Zo, color='#EA580C', alpha=0.22, linewidth=0, antialiased=True, shade=True, rstride=2, cstride=2)
        ax3d.plot_wireframe(Xo, Yo, Zo, color='#C2410C', alpha=0.32, linewidth=0.45, rstride=6, cstride=5)
        ax3d.plot_surface(Xv, Yv, Zv, color='#0D9488', alpha=0.80, linewidth=0, antialiased=True, shade=True, rstride=2, cstride=2)
        ax3d.scatter([0.0], [0.0], [0.0], s=36, color='#0F766E', edgecolors='white', linewidth=0.8, zorder=10, depthshade=False)
        max_xy = float(max(np.max(np.abs(Xo)), np.max(np.abs(Yo)), np.max(np.abs(Xv)), np.max(np.abs(Yv))))
        max_z = float(max(np.max(np.abs(Zo)), np.max(np.abs(Zv))))
        ell_txt = sc['ell_note_fmt'].format(
            sxy_v=fmt_vn(float(np.mean(rv[:2]) * 100.0), 1),
            sxy_o=fmt_vn(float(np.mean(ro[:2]) * 100.0), 1),
            sz_o=fmt_vn(float(ro[2]), 1),
        )
        ax3d.legend(
            handles=[
                Line2D([0], [0], marker='o', color='w', markerfacecolor='#0F766E', markersize=6.5, label='Rõ (k7)'),
                Line2D([0], [0], marker='o', color='w', markerfacecolor='#EA580C', alpha=0.65, markersize=6.5, label='Khuất (k2)'),
            ],
            loc='upper left', bbox_to_anchor=(-0.08, 1.03),
            fontsize=7.3, frameon=True, facecolor='white', edgecolor='#CBD5E1', borderpad=0.25, handletextpad=0.3
        )

    lxy = nice_lim_xy(max_xy * 1.15)
    lz = nice_lim_z(max_z * 1.15)
    t_xy = round(lxy * 0.65, 1)
    if t_xy >= 10:
        t_xy = float(round(t_xy / 5.0) * 5.0)
    ax3d.set_xlim(-lxy, lxy)
    ax3d.set_ylim(-lxy, lxy)
    ax3d.set_zlim(-lz, lz)
    ax3d.set_xticks([-t_xy, 0.0, t_xy])
    ax3d.set_yticks([-t_xy, 0.0, t_xy])
    ax3d.set_zticks([-lz, 0.0, lz])
    ax3d.set_xticklabels([fmt_tick(-t_xy), '0', fmt_tick(t_xy)])
    ax3d.set_yticklabels([fmt_tick(-t_xy), '0', fmt_tick(t_xy)])
    ax3d.set_zticklabels([fmt_tick(-lz), '0', fmt_tick(lz)])

    ax3d.plot([0, 0], [0, 0], [-lz * 0.90, lz * 0.90], color='#475569', lw=0.9, ls=':', zorder=1)
    ax3d.set_xlabel('ΔX (cm)', fontsize=7.2, labelpad=-3, color='#334155')
    ax3d.set_ylabel('ΔY (cm)', fontsize=7.2, labelpad=-3, color='#334155')
    ax3d.set_zlabel('ΔZ (m)', fontsize=7.2, labelpad=-2, color='#334155')
    ax3d.tick_params(labelsize=6.6, pad=-3, colors='#475569')
    ax3d.view_init(elev=19, azim=-46)
    ax3d.set_box_aspect((1.0, 1.0, 1.08), zoom=0.88)

    ax_ft4 = fig.add_subplot(inner[2, 3])
    ax_ft4.axis('off')
    ax_ft4.text(0.5, 0.50, ell_txt, ha='center', va='center', fontsize=8.1,
                fontweight='bold', color='#1E293B', linespacing=1.32,
                bbox=dict(boxstyle='round,pad=0.28', facecolor='#F8FAFC', edgecolor='#CBD5E1', lw=0.85))
    return row_axes


def build_legend_handles():
    return [
        Line2D([0], [0], color='#00C853', lw=2.5, label='Ground Truth (GT)'),
        Line2D([0], [0], color='#EF4444', lw=2.3, ls='--', label='Baseline (SVD không trọng số)'),
        Line2D([0], [0], color='#0284C7', lw=2.5, label='Aniso-DiffReg (Đề xuất)'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#0284C7', alpha=0.68,
               markersize=8.5, label=r'Ellipsoid $1\sigma$ bất định 3D ($\Sigma_{3\mathrm{D}}$)'),
    ]


def main() -> None:
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'axes.edgecolor': '#CBD5E1',
        'axes.linewidth': 0.9,
    })

    with open(CACHE_PATH, 'rb') as f:
        cache = pickle.load(f)
    by_idx = {r['frame_idx']: r for r in cache['frame_records']}

    scenarios = [
        dict(
            out_name='fig5_3a_near_clear.png',
            idx=282,
            title="(a) Cảnh gần, ít che khuất",
            meta="kitchen_3 · Z = 0,74 m · Hiển thị: 88% · 1 vật thể (025 mug)",
            crop=(220, 860, 175, 535),
            show_iou=False,
            ell_mode='single',
            obj_idx=0, kpt_idx=2,
            ell_note_fmt=r"Cốc (k2): $\sigma_{{xy}}$ = {sxy} cm · $\sigma_Z$ = {sz} m" + "\n" + r"Tỷ lệ dị hướng $\sigma_Z/\sigma_{{xy}} \approx$ {rat}×",
        ),
        dict(
            out_name='fig5_3b_heavy_mixed.png',
            idx=111,
            title="(b) Cụm đa vật thể che khuất nặng (mixed)",
            meta=r"kitedemo_3 · $Z_{\mathrm{TB}}$ = 1,04 m · Hiển thị TB: 38% · 6 vật thể",
            crop=(100, 900, 90, 540),
            show_iou=True,
            ell_mode='compare',
            obj_idx=0, kpt_vis=7, kpt_occ=2,
            ell_note_fmt=r"Máy khoan: rõ k7 ($\sigma_{{xy}}$={sxy_v} cm)" + "\n" + r"vs khuất k2 ($\sigma_{{xy}}$={sxy_o} cm · $\sigma_Z$={sz_o} m)",
        ),
        dict(
            out_name='fig5_3c_far_ellipsoid.png',
            idx=159,
            title="(c) Vật thể ở cự ly xa kèm phân bố bất định 3D (mixed)",
            meta=r"temple_3 · $Z_{\mathrm{TB}}$ = 1,69 m (1,65–1,74 m) · Hiển thị TB: 67% · 3 vật thể",
            crop=(245, 805, 142, 457),
            show_iou=True,
            ell_mode='single',
            obj_idx=2, kpt_idx=1,
            ell_note_fmt=r"Hộp đường (k1): $\sigma_{{xy}}$ = {sxy} cm · $\sigma_Z$ = {sz} m" + "\n" + r"Tỷ lệ dị hướng $\sigma_Z/\sigma_{{xy}} \approx$ {rat}×",
        ),
    ]

    col_titles = [
        "Ground Truth",
        "Baseline (SVD không trọng số)",
        "Aniso-DiffReg (Đề xuất)",
        r"Phân bố bất định 3D ($\Sigma_{3\mathrm{D}}$)",
    ]
    col_colors = ['#15803D', '#B91C1C', '#0369A1', '#1E293B']

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1) Combined 3-scenario figure
    fig = plt.figure(figsize=(16.5, 10.3), dpi=240, facecolor='white')
    outer = gridspec.GridSpec(
        4, 1, figure=fig,
        height_ratios=[0.17, 1.0, 1.0, 1.0],
        hspace=0.15,
        left=0.016, right=0.984, top=0.972, bottom=0.018,
    )
    ax_top = fig.add_subplot(outer[0])
    ax_top.axis('off')
    ax_top.legend(
        handles=build_legend_handles(), loc='upper center', bbox_to_anchor=(0.5, 1.08),
        ncol=4, frameon=True, facecolor='#F8FAFC', edgecolor='#CBD5E1',
        fontsize=10.2, handlelength=2.3, columnspacing=1.8, borderpad=0.48,
    )

    row0_axes = []
    for r_idx, sc in enumerate(scenarios):
        axes = render_scenario_row(fig, outer[r_idx + 1], sc, by_idx, collect_row_axes=(r_idx == 0))
        if r_idx == 0:
            row0_axes = axes

    fig.canvas.draw()
    for ax, ct, cc in zip(row0_axes, col_titles, col_colors):
        bbox = ax.get_position()
        xc = 0.5 * (bbox.x0 + bbox.x1)
        fig.text(xc, 0.908, ct, ha='center', va='bottom', fontsize=11.0, fontweight='bold', color=cc)

    combined_out = OUT_DIR / 'fig5_3_three_cases.png'
    fig.savefig(combined_out, dpi=240, facecolor='white')
    plt.close(fig)
    print(f"Saved {combined_out}")

    # 2) Individual scenario figures with matching style
    for sc in scenarios:
        fig_s = plt.figure(figsize=(16.5, 3.85), dpi=240, facecolor='white')
        outer_s = gridspec.GridSpec(
            2, 1, figure=fig_s,
            height_ratios=[0.19, 1.0],
            hspace=0.14,
            left=0.016, right=0.984, top=0.955, bottom=0.035,
        )
        ax_s_top = fig_s.add_subplot(outer_s[0])
        ax_s_top.axis('off')
        ax_s_top.legend(
            handles=build_legend_handles(), loc='upper center', bbox_to_anchor=(0.5, 1.08),
            ncol=4, frameon=True, facecolor='#F8FAFC', edgecolor='#CBD5E1',
            fontsize=10.0, handlelength=2.2, columnspacing=1.7, borderpad=0.42,
        )
        axes_s = render_scenario_row(fig_s, outer_s[1], sc, by_idx, collect_row_axes=True)
        fig_s.canvas.draw()
        for ax, ct, cc in zip(axes_s, col_titles, col_colors):
            bbox = ax.get_position()
            xc = 0.5 * (bbox.x0 + bbox.x1)
            fig_s.text(xc, 0.805, ct, ha='center', va='bottom', fontsize=10.8, fontweight='bold', color=cc)

        ind_out = OUT_DIR / sc['out_name']
        fig_s.savefig(ind_out, dpi=240, facecolor='white')
        plt.close(fig_s)
        print(f"Saved {ind_out}")


if __name__ == '__main__':
    main()
