"""
Anisotropic Uncertainty-Propagated Differentiable Registration (Aniso-DiffReg).

Method 1 for 6D Object Pose Estimation from Stereo Keypoints.
Includes:
- Analytical stereo Jacobian & covariance propagation (2D disparity -> 3D camera frame)
- Two-Stage Differentiable Anisotropic Registration Solver:
    - Stage A: Differentiable Weighted SVD Initialization
    - Stage B: Unrolled Differentiable Anisotropic Gauss-Newton on se(3)
- 3D Anisotropic NLL Calibration Loss
- End-to-End Differentiable Pose Supervision Loss
- Cross-Space Isometric Pairwise Distance Loss
- Warm-up ramp schedule beta(e)
"""

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def skew_symmetric(v: torch.Tensor) -> torch.Tensor:
    """
    Compute the skew-symmetric matrix [v]_x for 3D vectors.
    Args:
        v: (..., 3) tensor
    Returns:
        (..., 3, 3) skew-symmetric matrix
    """
    vx = v[..., 0]
    vy = v[..., 1]
    vz = v[..., 2]
    zeros = torch.zeros_like(vx)
    row0 = torch.stack([zeros, -vz, vy], dim=-1)
    row1 = torch.stack([vz, zeros, -vx], dim=-1)
    row2 = torch.stack([-vy, vx, zeros], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def so3_exp_map(omega: torch.Tensor) -> torch.Tensor:
    """
    Rodrigues exponential map for Lie algebra so(3) -> SO(3).
    omega: (..., 3)
    Returns:
        (..., 3, 3) rotation matrix.
    Safe against zero-division and NaN gradients using Taylor expansion.
    """
    theta_sq = torch.sum(omega ** 2, dim=-1, keepdim=True)  # (..., 1)
    theta = torch.sqrt(torch.clamp(theta_sq, min=1e-12))    # (..., 1)

    small_angle = theta_sq < 1e-6

    sin_div_theta = torch.where(
        small_angle,
        1.0 - theta_sq / 6.0 + (theta_sq ** 2) / 120.0,
        torch.sin(theta) / theta
    )
    one_minus_cos_div_theta_sq = torch.where(
        small_angle,
        0.5 - theta_sq / 24.0 + (theta_sq ** 2) / 720.0,
        (1.0 - torch.cos(theta)) / (theta_sq + 1e-12)
    )

    K = skew_symmetric(omega)
    K2 = torch.matmul(K, K)
    I = torch.eye(3, dtype=omega.dtype, device=omega.device).expand_as(K)

    R = I + sin_div_theta.unsqueeze(-1) * K + one_minus_cos_div_theta_sq.unsqueeze(-1) * K2
    return R


def stereo_triangulate_and_propagate_covariance(
    pred_uvd: torch.Tensor,
    pred_log_var: Optional[torch.Tensor] = None,
    fx: torch.Tensor = None,
    fy: torch.Tensor = None,
    cx: torch.Tensor = None,
    cy: torch.Tensor = None,
    baseline: torch.Tensor = None,
    d_min: float = 1.0,
    eps_cov: float = 1e-4,
    var_uvd: Optional[torch.Tensor] = None,
    debias_sigma_u: bool = False,
    is_left_coords: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Analytical Stereo Triangulation and Covariance Propagation (2D -> 3D).

    Args:
        pred_uvd: (..., K, 3) keypoint coordinates [u, v, d] in pixel space.
        pred_log_var: optional (..., K, 3) predicted log-variances [log_sigma_u^2, log_sigma_v^2, log_sigma_d^2].
        fx, fy, cx, cy: camera intrinsics (broadcastable to (..., 1)).
        baseline: stereo baseline B in meters (broadcastable to (..., 1)).
        d_min: minimum disparity clamp (default 1.0 px).
        eps_cov: covariance regularization epsilon (default 1e-4).
        var_uvd: optional (..., K, 3) explicit 2D/disparity variances [var_u, var_v, var_d].
        debias_sigma_u: whether to replace saturated sigma_u^2 with sigma_v^2 (isotropic image plane).
        is_left_coords: whether pred_uvd[..., 0] is already in Left Camera image frame. If False, u_L = u_mean + 0.5 * d.

    Returns:
        p3d: (..., K, 3) triangulated 3D points in camera frame.
        Sigma_3D: (..., K, 3, 3) 3D propagated covariance matrix.
        W: (..., K, 3, 3) 3D precision (inverse covariance) matrix.
    """
    # Enforce FP32
    pred_uvd = pred_uvd.float()
    fx = fx.float()
    fy = fy.float()
    cx = cx.float()
    cy = cy.float()
    baseline = baseline.float()

    u = pred_uvd[..., 0]  # (..., K)
    v = pred_uvd[..., 1]
    d = pred_uvd[..., 2]

    # If coordinates are given as stereo midpoint (u_mean), lift to Left Camera Frame: u_L = u_mean + 0.5 * d
    if not is_left_coords:
        u = u + 0.5 * d

    # Ensure baseline and intrinsics align with (..., K)
    while fx.ndim < u.ndim:
        fx = fx.unsqueeze(-1)
        fy = fy.unsqueeze(-1)
        cx = cx.unsqueeze(-1)
        cy = cy.unsqueeze(-1)
        baseline = baseline.unsqueeze(-1)

    # Disparity clamping
    d_tilde = torch.clamp(d, min=d_min)

    # Triangulation in Left Camera Frame
    Z = (fx * baseline) / d_tilde
    X = ((u - cx) * baseline) / d_tilde
    Y = ((v - cy) * fx * baseline) / (fy * d_tilde)
    p3d = torch.stack([X, Y, Z], dim=-1)  # (..., K, 3)

    # Analytical Jacobian J_Phi: 3x3 matrix per keypoint
    # J_Phi = 1 / d_tilde * [[B, 0, -(u - cx)B / d_tilde],
    #                       [0, (fx / fy)B, -(v - cy)fx B / (fy d_tilde)],
    #                       [0, 0, -fx B / d_tilde]]
    inv_d = 1.0 / d_tilde
    inv_d2 = inv_d * inv_d

    j00 = baseline * inv_d
    j01 = torch.zeros_like(j00)
    j02 = -(u - cx) * baseline * inv_d2

    j10 = torch.zeros_like(j00)
    j11 = (fx / fy) * baseline * inv_d
    j12 = -(v - cy) * (fx / fy) * baseline * inv_d2

    j20 = torch.zeros_like(j00)
    j21 = torch.zeros_like(j00)
    j22 = -fx * baseline * inv_d2

    row0 = torch.stack([j00, j01, j02], dim=-1)  # (..., K, 3)
    row1 = torch.stack([j10, j11, j12], dim=-1)
    row2 = torch.stack([j20, j21, j22], dim=-1)
    J = torch.stack([row0, row1, row2], dim=-2)   # (..., K, 3, 3)

    # Construct Sigma_uvd
    if var_uvd is not None:
        var_uvd = var_uvd.float()
        if debias_sigma_u:
            var_uvd = var_uvd.clone()
            var_uvd[..., 0] = var_uvd[..., 1]
        Sigma_uvd = torch.diag_embed(var_uvd)
    else:
        if pred_log_var is None:
            pred_log_var = torch.zeros_like(pred_uvd)
        clamped_log_var = torch.clamp(pred_log_var.float(), min=-6.0, max=4.0)
        if debias_sigma_u:
            clamped_log_var = clamped_log_var.clone()
            clamped_log_var[..., 0] = clamped_log_var[..., 1]
        var_uvd = torch.exp(clamped_log_var)  # (..., K, 3)
        Sigma_uvd = torch.diag_embed(var_uvd)  # (..., K, 3, 3)

    # Covariance propagation: Sigma_3D = J @ Sigma_uvd @ J^T + eps * I
    J_Sigma = torch.matmul(J, Sigma_uvd)
    Sigma_3D = torch.matmul(J_Sigma, J.transpose(-1, -2))

    # Add diagonal epsilon
    I3 = torch.eye(3, dtype=Sigma_3D.dtype, device=Sigma_3D.device).expand_as(Sigma_3D)
    Sigma_3D = Sigma_3D + eps_cov * I3

    # Precision matrix W = Sigma_3D^{-1}
    W = torch.linalg.inv(Sigma_3D)

    return p3d, Sigma_3D, W


def compute_canonical_keypoints_differentiable(
    p3d: torch.Tensor,
    num_k: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Differentiably compute canonical 3D keypoints and metric sizes [l, w, h] from 3D points.

    Args:
        p3d: (..., K, 3) 3D keypoints in camera space.
        num_k: number of keypoints (default 8).

    Returns:
        c3d: (..., K, 3) canonical keypoints centered at origin.
        size: (..., 3) metric box sizes [l, w, h].
    """
    p3d = p3d.float()

    def _pair_dist(idx1: int, idx2: int) -> torch.Tensor:
        diff = p3d[..., idx1, :] - p3d[..., idx2, :]
        return torch.sqrt(torch.sum(diff ** 2, dim=-1) + 1e-8)

    # Standard corner edge pairs in KMOPS / 3D bounding box
    l_edges = [_pair_dist(0, 1), _pair_dist(3, 2), _pair_dist(4, 5), _pair_dist(7, 6)]
    w_edges = [_pair_dist(0, 3), _pair_dist(1, 2), _pair_dist(4, 7), _pair_dist(5, 6)]
    h_edges = [_pair_dist(0, 4), _pair_dist(1, 5), _pair_dist(2, 6), _pair_dist(3, 7)]

    length = torch.mean(torch.stack(l_edges, dim=-1), dim=-1)  # (...)
    width = torch.mean(torch.stack(w_edges, dim=-1), dim=-1)
    height = torch.mean(torch.stack(h_edges, dim=-1), dim=-1)

    size = torch.stack([length, width, height], dim=-1)  # (..., 3)

    # Canonical 8 corner signs: x in [l/2, -l/2], y in [w/2, -w/2], z in [h/2, -h/2]
    signs_8 = torch.tensor([
        [0.5, 0.5, 0.5],
        [-0.5, 0.5, 0.5],
        [-0.5, -0.5, 0.5],
        [0.5, -0.5, 0.5],
        [0.5, 0.5, -0.5],
        [-0.5, 0.5, -0.5],
        [-0.5, -0.5, -0.5],
        [0.5, -0.5, -0.5],
    ], dtype=p3d.dtype, device=p3d.device)  # (8, 3)

    if num_k == 8:
        # Broadcast signs across batch dimensions
        c3d = signs_8.unsqueeze(0).expand(*size.shape[:-1], 8, 3) * size.unsqueeze(-2)
        return c3d, size
    elif num_k == 20:
        c8 = signs_8.unsqueeze(0).expand(*size.shape[:-1], 8, 3) * size.unsqueeze(-2)
        edge_pairs = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ]
        midpoints = [0.5 * (c8[..., i, :] + c8[..., j, :]) for i, j in edge_pairs]
        c20 = torch.cat([c8, torch.stack(midpoints, dim=-2)], dim=-2)
        return c20, size
    else:
        c3d = signs_8[:num_k].unsqueeze(0).expand(*size.shape[:-1], num_k, 3) * size.unsqueeze(-2)
        return c3d, size


def differentiable_weighted_svd(
    p3d: torch.Tensor,
    c3d: torch.Tensor,
    Sigma_3D: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    jitter: float = 1e-5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Stage A: Differentiable Weighted SVD Initialization.

    Args:
        p3d: (..., K, 3) triangulated 3D points.
        c3d: (..., K, 3) canonical 3D keypoints.
        Sigma_3D: (..., K, 3, 3) 3D covariance matrices.
        mask: optional (..., K) visibility mask.
        jitter: diagonal jitter for SVD stability (default 1e-5).

    Returns:
        R0: (..., 3, 3) initial rotation matrix in SO(3).
        t0: (..., 3) initial translation vector.
    """
    # Precision weights from trace of covariance
    trace_sigma = (
        Sigma_3D[..., 0, 0] + Sigma_3D[..., 1, 1] + Sigma_3D[..., 2, 2]
    )  # (..., K)
    w = 1.0 / (trace_sigma + 1e-8)  # (..., K)

    if mask is not None:
        if mask.ndim < w.ndim:
            mask = mask.unsqueeze(-1)
        w = w * mask.float()

    w_sum = torch.sum(w, dim=-1, keepdim=True) + 1e-8
    w_tilde = w / w_sum  # (..., K)

    # Weighted centroids
    p_bar = torch.sum(p3d * w_tilde.unsqueeze(-1), dim=-2)  # (..., 3)
    c_bar = torch.sum(c3d * w_tilde.unsqueeze(-1), dim=-2)  # (..., 3)

    p_prime = p3d - p_bar.unsqueeze(-2)  # (..., K, 3)
    c_prime = c3d - c_bar.unsqueeze(-2)  # (..., K, 3)

    # Weighted cross-covariance H = sum_k w_tilde_k * c'_k (p'_k)^T
    c_prime_w = c_prime * w_tilde.unsqueeze(-1)  # (..., K, 3)
    H = torch.matmul(c_prime_w.transpose(-1, -2), p_prime)  # (..., 3, 3)

    # Regularize with distinct diagonal jitter to prevent degenerate singular values in SVD
    jitter_vec = torch.tensor([1.0, 1.1, 1.2], dtype=H.dtype, device=H.device) * jitter
    H_reg = H + torch.diag_embed(jitter_vec)

    # PyTorch SVD: H_reg = U @ diag(S) @ Vh, so V = Vh.mH
    U, S, Vh = torch.linalg.svd(H_reg)
    V = Vh.transpose(-1, -2)

    # Reflection check
    VU = torch.matmul(V, U.transpose(-1, -2))
    det_VU = torch.linalg.det(VU)  # (...)

    D = torch.eye(3, dtype=H.dtype, device=H.device).repeat(*H.shape[:-2], 1, 1)
    D[..., 2, 2] = torch.where(det_VU < 0.0, -1.0, 1.0)

    R0 = torch.matmul(torch.matmul(V, D), U.transpose(-1, -2))
    t0 = p_bar - torch.matmul(R0, c_bar.unsqueeze(-1)).squeeze(-1)

    return R0, t0


def unrolled_gauss_newton_se3(
    R0: torch.Tensor,
    t0: torch.Tensor,
    c3d: torch.Tensor,
    p3d: torch.Tensor,
    W: torch.Tensor,
    num_iterations: int = 2,
    lm_damping: float = 0.05,
    mask: Optional[torch.Tensor] = None,
    Sigma_3D: Optional[torch.Tensor] = None,
    fx: Optional[torch.Tensor] = None,
    fy: Optional[torch.Tensor] = None,
    cx: Optional[torch.Tensor] = None,
    cy: Optional[torch.Tensor] = None,
    pred_uv: Optional[torch.Tensor] = None,
    alpha_t: float = 0.25,
    lambda_t: float = 0.01,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Stage B: Object-Centric Decoupled Anisotropic Gauss-Newton on so(3)
    with Ray-Regularized Mahalanobis Translation.

    1. Object Centering:
       - Eliminates camera-origin lever-arm coupling (||delta_omega x t||).
    2. Pure so(3) Rotational Optimization (3x3 system):
       - Stabilized precision matrix W_tilde_k = W_k / (mean tr(W) + eps).
       - Damped Hessian H_rot in R^{3x3} with Levenberg-Marquardt damping.
       - Solves delta_omega, clamps ||delta_omega|| <= 0.15 rad.
       - Accepts step only if centered Mahalanobis rotational cost decreases.
    3. Closed-Form Anisotropic Translation Update:
       - t_iso = p_bar - R* c_bar
       - t_aniso = (sum W_tilde_k + lambda_t I3)^{-1} sum W_tilde_k (p3d - R* c3d - t_iso)
       - t* = t_iso + alpha_t * t_aniso (alpha_t = 0.25)
    4. Gating Check:
       - Reverts to (R0, t0) if 2D reprojection error degrades.
    """
    I3 = torch.eye(3, dtype=c3d.dtype, device=c3d.device)

    # 1. Centering weights from Sigma_3D or trace(W^{-1})
    if Sigma_3D is not None:
        tr_sig = Sigma_3D[..., 0, 0] + Sigma_3D[..., 1, 1] + Sigma_3D[..., 2, 2]
    else:
        tr_w = W[..., 0, 0] + W[..., 1, 1] + W[..., 2, 2]
        tr_sig = 3.0 / (tr_w + 1e-8)

    w = 1.0 / (tr_sig + 1e-8)
    if mask is not None:
        w = w * mask.float()
    w_sum = torch.sum(w, dim=-1, keepdim=True) + 1e-8
    w_tilde = w / w_sum  # (..., K)

    # Weighted centroids
    p_bar = torch.sum(p3d * w_tilde.unsqueeze(-1), dim=-2)  # (..., 3)
    c_bar = torch.sum(c3d * w_tilde.unsqueeze(-1), dim=-2)  # (..., 3)

    c_tilde = c3d - c_bar.unsqueeze(-2)  # (..., K, 3)
    p_tilde = p3d - p_bar.unsqueeze(-2)  # (..., K, 3)

    # 2. Stabilized anisotropic precision matrix W_tilde
    tr_W = W[..., 0, 0] + W[..., 1, 1] + W[..., 2, 2]  # (..., K)
    if mask is not None:
        tr_W = tr_W * mask.float()
        K_eff = torch.sum(mask.float(), dim=-1, keepdim=True).clamp(min=1.0)
        tr_mean = (torch.sum(tr_W, dim=-1, keepdim=True) / K_eff).unsqueeze(-1)
    else:
        tr_mean = torch.mean(tr_W, dim=-1, keepdim=True).unsqueeze(-1)  # (..., 1, 1)

    W_tilde = W / (tr_mean.unsqueeze(-1) + 1e-7)  # (..., K, 3, 3)
    if mask is not None:
        W_tilde = W_tilde * mask.unsqueeze(-1).unsqueeze(-1).float()

    def eval_rot_cost(R_in: torch.Tensor) -> torch.Tensor:
        u_c = torch.matmul(c_tilde, R_in.transpose(-1, -2))
        r_c = u_c - p_tilde
        cost_k = torch.matmul(
            torch.matmul(r_c.unsqueeze(-2), W_tilde),
            r_c.unsqueeze(-1)
        ).squeeze(-1).squeeze(-1)
        return torch.sum(cost_k, dim=-1)

    R = R0
    for _ in range(num_iterations):
        u = torch.matmul(c_tilde, R.transpose(-1, -2))  # (..., K, 3)
        r = u - p_tilde  # (..., K, 3)

        # Rotational Jacobian: J_rot,k = - [u_k]_x in R^{3 x 3}
        J_rot = -skew_symmetric(u)  # (..., K, 3, 3)

        # Assemble damped Hessian & Gradient
        JW = torch.matmul(J_rot.transpose(-1, -2), W_tilde)  # (..., K, 3, 3)
        H_k = torch.matmul(JW, J_rot)  # (..., K, 3, 3)
        H_rot = torch.sum(H_k, dim=-3)  # (..., 3, 3)
        H_rot = H_rot + lm_damping * I3.expand_as(H_rot)

        g_k = torch.matmul(JW, r.unsqueeze(-1)).squeeze(-1)  # (..., K, 3)
        g_rot = -torch.sum(g_k, dim=-2)  # (..., 3)

        delta_omega = torch.linalg.solve(H_rot, g_rot.unsqueeze(-1)).squeeze(-1)  # (..., 3)

        # Clamp ||delta_omega||_2 <= 0.15 rad
        norm_w = torch.norm(delta_omega, p=2, dim=-1, keepdim=True) + 1e-8
        scale = torch.clamp(0.15 / norm_w, max=1.0)
        delta_omega = delta_omega * scale

        # Rodrigues update
        delta_R = so3_exp_map(delta_omega)
        R_cand = torch.matmul(delta_R, R)

        # Step acceptance
        cost_curr = eval_rot_cost(R)
        cost_cand = eval_rot_cost(R_cand)
        accept = cost_cand < cost_curr
        accept_R = accept.view(*accept.shape, 1, 1).expand_as(R)
        R = torch.where(accept_R, R_cand, R)

    R_star = R

    # 3. Closed-Form Anisotropic Translation Update
    t_iso_star = p_bar - torch.matmul(R_star, c_bar.unsqueeze(-1)).squeeze(-1)  # (..., 3)
    q_full = torch.matmul(c3d, R_star.transpose(-1, -2)) + t_iso_star.unsqueeze(-2)  # (..., K, 3)
    r_full = p3d - q_full  # (..., K, 3)

    W_sum = torch.sum(W_tilde, dim=-3) + lambda_t * I3.expand(*c3d.shape[:-2], 3, 3)  # (..., 3, 3)
    rhs_k = torch.matmul(W_tilde, r_full.unsqueeze(-1)).squeeze(-1)  # (..., K, 3)
    rhs = torch.sum(rhs_k, dim=-2)  # (..., 3)

    t_aniso_star = torch.linalg.solve(W_sum, rhs.unsqueeze(-1)).squeeze(-1)  # (..., 3)
    t_star = t_iso_star + alpha_t * t_aniso_star

    # 4. Gating Check
    if pred_uv is not None and fx is not None and fy is not None and cx is not None and cy is not None:
        def compute_reproj_err(R_in, t_in):
            q_cam = torch.matmul(c3d, R_in.transpose(-1, -2)) + t_in.unsqueeze(-2)
            z = q_cam[..., 2].clamp(min=1e-3)
            fx_e = fx.view(*fx.shape, 1) if fx.dim() < q_cam.dim() - 1 else fx
            fy_e = fy.view(*fy.shape, 1) if fy.dim() < q_cam.dim() - 1 else fy
            cx_e = cx.view(*cx.shape, 1) if cx.dim() < q_cam.dim() - 1 else cx
            cy_e = cy.view(*cy.shape, 1) if cy.dim() < q_cam.dim() - 1 else cy
            u_p = fx_e * q_cam[..., 0] / z + cx_e
            v_p = fy_e * q_cam[..., 1] / z + cy_e
            err_sq = (u_p - pred_uv[..., 0]) ** 2 + (v_p - pred_uv[..., 1]) ** 2
            if mask is not None:
                err_sq = err_sq * mask.float()
                K_cnt = torch.sum(mask.float(), dim=-1).clamp(min=1.0)
                return torch.sum(torch.sqrt(err_sq + 1e-6), dim=-1) / K_cnt
            return torch.mean(torch.sqrt(err_sq + 1e-6), dim=-1)

        err_star = compute_reproj_err(R_star, t_star)
        err_0 = compute_reproj_err(R0, t0)
        accept_final = err_star <= err_0
    else:
        def compute_mahal_cost(R_in, t_in):
            q_pts = torch.matmul(c3d, R_in.transpose(-1, -2)) + t_in.unsqueeze(-2)
            r_pts = q_pts - p3d
            e_m = torch.matmul(torch.matmul(r_pts.unsqueeze(-2), W), r_pts.unsqueeze(-1)).squeeze(-1).squeeze(-1)
            if mask is not None:
                e_m = e_m * mask.float()
            return torch.sum(e_m, dim=-1)

        cost_star = compute_mahal_cost(R_star, t_star)
        cost_0 = compute_mahal_cost(R0, t0)
        accept_final = cost_star <= cost_0

    accept_R_fin = accept_final.view(*accept_final.shape, 1, 1).expand_as(R_star)
    accept_t_fin = accept_final.view(*accept_final.shape, 1).expand_as(t_star)

    R_star = torch.where(accept_R_fin, R_star, R0)
    t_star = torch.where(accept_t_fin, t_star, t0)

    return R_star, t_star


def anisotropic_nll_loss(
    p3d: torch.Tensor,
    p3d_gt: torch.Tensor,
    W: torch.Tensor,
    Sigma_3D: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    3D Anisotropic Negative Log-Likelihood (NLL) Calibration Loss.
    L_NLL = 1/K sum_k 0.5 * [ (p_k - p_gt,k)^T W_k (p_k - p_gt,k) + log det(Sigma_3D,k) ]
    """
    diff = (p3d - p3d_gt).unsqueeze(-1)  # (..., K, 3, 1)
    mahalanobis = torch.matmul(
        torch.matmul(diff.transpose(-1, -2), W), diff
    ).squeeze(-1).squeeze(-1)  # (..., K)

    logdet = torch.linalg.slogdet(Sigma_3D)[1]  # (..., K)

    loss_per_kpt = 0.5 * (mahalanobis + logdet)  # (..., K)

    if mask is not None:
        mask_f = mask.float()
        loss = torch.sum(loss_per_kpt * mask_f) / (torch.sum(mask_f) + 1e-6)
    else:
        loss = torch.mean(loss_per_kpt)

    return torch.nan_to_num(loss, nan=0.0, posinf=100.0, neginf=-100.0)


def differentiable_pose_loss(
    R_pred: torch.Tensor,
    t_pred: torch.Tensor,
    c_pred: torch.Tensor,
    R_gt: torch.Tensor,
    t_gt: torch.Tensor,
    c_gt: Optional[torch.Tensor] = None,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    End-to-End Differentiable Pose Supervision Loss:
    L_pose = 1/K sum_k || (R_pred c_pred_k + t_pred) - (R_gt c_gt_k + t_gt) ||_1
    """
    if c_gt is None:
        c_gt = c_pred

    pred_transformed = (
        torch.matmul(c_pred, R_pred.transpose(-1, -2)) + t_pred.unsqueeze(-2)
    )  # (..., K, 3)
    gt_transformed = (
        torch.matmul(c_gt, R_gt.transpose(-1, -2)) + t_gt.unsqueeze(-2)
    )  # (..., K, 3)

    l1_diff = torch.abs(pred_transformed - gt_transformed)  # (..., K, 3)

    if mask is not None:
        mask_f = mask.unsqueeze(-1).float()
        loss = torch.sum(l1_diff * mask_f) / (torch.sum(mask_f) * 3.0 + 1e-6)
    else:
        loss = torch.mean(l1_diff)

    return torch.nan_to_num(loss, nan=0.0, posinf=100.0, neginf=0.0)


def isometric_pairwise_distance_loss(
    p3d: torch.Tensor,
    c3d: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Cross-Space Isometric Pairwise Distance Consistency Loss:
    L_iso = 2 / (K(K-1)) sum_{i < j} | ||p_i - p_j||_2 - ||c_i - c_j||_2 |
    """
    K = p3d.shape[-2]
    # Epsilon-safe pairwise distance to prevent 0/0 NaN gradients when points are close/identical
    diff_p = p3d.unsqueeze(-2) - p3d.unsqueeze(-3)  # (..., K, K, 3)
    D_p = torch.sqrt(torch.sum(diff_p ** 2, dim=-1) + 1e-8)  # (..., K, K)

    diff_c = c3d.unsqueeze(-2) - c3d.unsqueeze(-3)  # (..., K, K, 3)
    D_c = torch.sqrt(torch.sum(diff_c ** 2, dim=-1) + 1e-8)  # (..., K, K)

    triu_idx = torch.triu_indices(K, K, offset=1, device=p3d.device)
    diff = torch.abs(
        D_p[..., triu_idx[0], triu_idx[1]] - D_c[..., triu_idx[0], triu_idx[1]]
    )  # (..., num_pairs)

    if mask is not None:
        mask_pairs = (
            mask[..., triu_idx[0]].float() * mask[..., triu_idx[1]].float()
        )
        loss = torch.sum(diff * mask_pairs) / (torch.sum(mask_pairs) + 1e-6)
    else:
        loss = torch.mean(diff)

    return torch.nan_to_num(loss, nan=0.0, posinf=100.0, neginf=0.0)


def get_warmup_beta(epoch: int, total_epochs: int = 16) -> float:
    """
    Warm-up ramp factor beta(e) over epochs:
    - Epochs 1-2 (epoch 0, 1): beta = 0.1
    - Epochs 3-5 (epoch 2, 3, 4): linearly ramp from 0.1 to 1.0
    - Epochs 6-16 (epoch 5 to 15): beta = 1.0
    """
    if epoch < 2:
        return 0.1
    elif epoch < 5:
        # linear ramp: epoch 2 -> 0.4, epoch 3 -> 0.7, epoch 4 -> 1.0
        return 0.1 + (1.0 - 0.1) * ((epoch - 1) / 3.0)
    else:
        return 1.0


class AnisoDiffRegSolver(nn.Module):
    """
    Two-Stage Anisotropic Registration Solver Module with explicit FP32 enforcement.
    """

    def __init__(
        self,
        num_iterations: int = 2,
        lm_damping: float = 1e-3,
        svd_jitter: float = 1e-5,
        cov_epsilon: float = 1e-4,
        min_disparity: float = 1.0,
    ):
        super().__init__()
        self.num_iterations = num_iterations
        self.lm_damping = lm_damping
        self.svd_jitter = svd_jitter
        self.cov_epsilon = cov_epsilon
        self.min_disparity = min_disparity

    def forward(
        self,
        pred_uvd: torch.Tensor,
        pred_log_var: Optional[torch.Tensor] = None,
        fx: torch.Tensor = None,
        fy: torch.Tensor = None,
        cx: torch.Tensor = None,
        cy: torch.Tensor = None,
        baseline: torch.Tensor = None,
        canonical_kpts: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        var_uvd: Optional[torch.Tensor] = None,
        debias_sigma_u: bool = False,
        is_left_coords: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """
        Execute triangulation, covariance propagation, Stage A, and Stage B.
        Runs strictly in FP32 with autocast disabled.
        """
        with torch.amp.autocast('cuda', enabled=False):
            p3d, Sigma_3D, W = stereo_triangulate_and_propagate_covariance(
                pred_uvd=pred_uvd.float(),
                pred_log_var=pred_log_var.float() if pred_log_var is not None else None,
                fx=fx.float(),
                fy=fy.float(),
                cx=cx.float(),
                cy=cy.float(),
                baseline=baseline.float(),
                d_min=self.min_disparity,
                eps_cov=self.cov_epsilon,
                var_uvd=var_uvd,
                debias_sigma_u=debias_sigma_u,
                is_left_coords=is_left_coords,
            )

            num_k = p3d.shape[-2]
            if canonical_kpts is None:
                c3d, pred_size = compute_canonical_keypoints_differentiable(
                    p3d, num_k=num_k
                )
            else:
                c3d = canonical_kpts.float()
                _, pred_size = compute_canonical_keypoints_differentiable(
                    p3d, num_k=num_k
                )

            # Stage A: Weighted SVD
            R0, t0 = differentiable_weighted_svd(
                p3d=p3d,
                c3d=c3d,
                Sigma_3D=Sigma_3D,
                mask=mask,
                jitter=self.svd_jitter,
            )

            # Stage B: Unrolled Gauss-Newton. Reprojection is in the left
            # camera. Midpoint u uses the same +0.5 d lift as triangulation.
            if is_left_coords:
                u_L_px = pred_uvd[..., 0]
            else:
                u_L_px = pred_uvd[..., 0] + 0.5 * pred_uvd[..., 2]
            pred_uv_left = torch.stack([u_L_px, pred_uvd[..., 1]], dim=-1)

            R_star, t_star = unrolled_gauss_newton_se3(
                R0=R0,
                t0=t0,
                c3d=c3d,
                p3d=p3d,
                W=W,
                num_iterations=self.num_iterations,
                lm_damping=self.lm_damping,
                mask=mask,
                Sigma_3D=Sigma_3D,
                fx=fx,
                fy=fy,
                cx=cx,
                cy=cy,
                pred_uv=pred_uv_left,
            )

        return {
            "R": R_star,
            "t": t_star,
            "R0": R0,
            "t0": t0,
            "size": pred_size,
            "p3d": p3d,
            "c3d": c3d,
            "Sigma_3D": Sigma_3D,
            "W": W,
        }
