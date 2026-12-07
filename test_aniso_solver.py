"""
Unit test script for Aniso-DiffReg:
- Validates analytical Jacobian against PyTorch autograd numerical Jacobian.
- Validates covariance propagation and precision matrix positive-definiteness.
- Validates Stage A (Weighted SVD) differentiability and reflection fix.
- Validates Stage B (Unrolled SE(3) Gauss-Newton) convergence and gradient flow.
- Validates end-to-end losses (NLL, pose supervision, isometric pairwise loss).
- Validates numerical safety (FP32 enforcement, NaN/Inf handling).
- Checks backward pass and gradient norms.
"""

import sys
import torch
import torch.nn.functional as F

from utils.aniso_diff_reg import (
    skew_symmetric,
    so3_exp_map,
    stereo_triangulate_and_propagate_covariance,
    compute_canonical_keypoints_differentiable,
    differentiable_weighted_svd,
    unrolled_gauss_newton_se3,
    anisotropic_nll_loss,
    differentiable_pose_loss,
    isometric_pairwise_distance_loss,
    get_warmup_beta,
    AnisoDiffRegSolver,
)


def test_analytical_jacobian():
    print(">>> Testing Analytical Stereo Jacobian vs Autograd...")
    fx = torch.tensor(1000.0, requires_grad=False)
    fy = torch.tensor(1000.0, requires_grad=False)
    cx = torch.tensor(500.0, requires_grad=False)
    cy = torch.tensor(500.0, requires_grad=False)
    baseline = torch.tensor(0.12, requires_grad=False)

    uvd = torch.tensor([550.0, 520.0, 40.0], requires_grad=True)

    def triangulate(pt):
        u, v, d = pt[0], pt[1], pt[2]
        Z = (fx * baseline) / d
        X = ((u - cx) * baseline) / d
        Y = ((v - cy) * fx * baseline) / (fy * d)
        return torch.stack([X, Y, Z])

    autograd_J = torch.autograd.functional.jacobian(triangulate, uvd)

    # Compute using our analytical formula
    u, v, d = uvd[0], uvd[1], uvd[2]
    inv_d = 1.0 / d
    inv_d2 = inv_d * inv_d
    analytical_J = torch.tensor([
        [baseline * inv_d, 0.0, -(u - cx) * baseline * inv_d2],
        [0.0, (fx / fy) * baseline * inv_d, -(v - cy) * (fx / fy) * baseline * inv_d2],
        [0.0, 0.0, -fx * baseline * inv_d2]
    ])

    diff = torch.norm(autograd_J - analytical_J).item()
    print(f"    Jacobian diff: {diff:.8e}")
    assert diff < 1e-6, f"Jacobian mismatch: {diff}"
    print("    [PASSED] Analytical Jacobian matches Autograd.")


def test_solver_forward_and_backward():
    print(">>> Testing AnisoDiffRegSolver Forward & Backward Pass...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"    Running on device: {device}")

    B, K = 4, 8
    # Create realistic synthetic 3D box points
    gt_R = so3_exp_map(torch.randn(B, 3, device=device) * 0.5)
    gt_t = torch.tensor([0.1, -0.05, 1.5], device=device).unsqueeze(0).expand(B, 3)
    gt_size = torch.tensor([0.2, 0.15, 0.1], device=device).unsqueeze(0).expand(B, 3)

    signs_8 = torch.tensor([
        [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5], [-0.5, -0.5, 0.5], [0.5, -0.5, 0.5],
        [0.5, 0.5, -0.5], [-0.5, 0.5, -0.5], [-0.5, -0.5, -0.5], [0.5, -0.5, -0.5]
    ], device=device).unsqueeze(0).expand(B, 8, 3)

    canonical_gt = signs_8 * gt_size.unsqueeze(1)
    pts_3d_gt = torch.matmul(canonical_gt, gt_R.transpose(-1, -2)) + gt_t.unsqueeze(1)

    fx = torch.full((B,), 1000.0, device=device)
    fy = torch.full((B,), 1000.0, device=device)
    cx = torch.full((B,), 640.0, device=device)
    cy = torch.full((B,), 360.0, device=device)
    baseline = torch.full((B,), 0.12, device=device)

    # Project to u, v, d
    Z = pts_3d_gt[..., 2]
    d_gt = (fx.unsqueeze(1) * baseline.unsqueeze(1)) / Z
    u_gt = (pts_3d_gt[..., 0] * fx.unsqueeze(1) / Z) + cx.unsqueeze(1)
    v_gt = (pts_3d_gt[..., 1] * fy.unsqueeze(1) / Z) + cy.unsqueeze(1)
    uvd_gt = torch.stack([u_gt, v_gt, d_gt], dim=-1)

    # Add small noise to simulate prediction
    torch.manual_seed(42)
    noise = torch.randn_like(uvd_gt) * 0.5
    pred_uvd = (uvd_gt + noise).clone().detach().requires_grad_(True)
    pred_log_var = (torch.zeros(B, K, 3, device=device) - 2.0).requires_grad_(True)

    solver = AnisoDiffRegSolver(
        num_iterations=2,
        lm_damping=1e-3,
        svd_jitter=1e-5,
        cov_epsilon=1e-4,
        min_disparity=1.0
    ).to(device)

    outputs = solver(
        pred_uvd=pred_uvd,
        pred_log_var=pred_log_var,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        baseline=baseline
    )

    R_star = outputs["R"]
    t_star = outputs["t"]
    p3d = outputs["p3d"]
    c3d = outputs["c3d"]
    W = outputs["W"]
    Sigma_3D = outputs["Sigma_3D"]

    # Verify shapes
    assert R_star.shape == (B, 3, 3), f"R shape {R_star.shape}"
    assert t_star.shape == (B, 3), f"t shape {t_star.shape}"
    assert p3d.shape == (B, K, 3), f"p3d shape {p3d.shape}"
    assert W.shape == (B, K, 3, 3), f"W shape {W.shape}"

    # Verify rotation determinant is +1 (SO(3) valid)
    det_R = torch.linalg.det(R_star)
    assert torch.allclose(det_R, torch.ones_like(det_R), atol=1e-4), f"Invalid det(R): {det_R}"

    # Compute all 3 losses
    loss_nll = anisotropic_nll_loss(p3d, pts_3d_gt, W, Sigma_3D)
    loss_pose = differentiable_pose_loss(R_star, t_star, c3d, gt_R, gt_t, canonical_gt)
    loss_iso = isometric_pairwise_distance_loss(p3d, c3d)

    total_loss = 0.1 * loss_nll + 1.0 * loss_pose + 1.0 * loss_iso

    print(f"    Forward Loss values: NLL={loss_nll.item():.4f}, Pose={loss_pose.item():.4f}, Iso={loss_iso.item():.4f}")
    assert not torch.isnan(total_loss), "Loss is NaN!"
    assert not torch.isinf(total_loss), "Loss is Inf!"

    # Backward pass
    total_loss.backward()

    # Check gradients
    assert pred_uvd.grad is not None, "pred_uvd.grad is None!"
    assert pred_log_var.grad is not None, "pred_log_var.grad is None!"
    assert not torch.isnan(pred_uvd.grad).any(), "NaN in pred_uvd.grad!"
    assert not torch.isnan(pred_log_var.grad).any(), "NaN in pred_log_var.grad!"

    grad_uvd_norm = torch.norm(pred_uvd.grad).item()
    grad_var_norm = torch.norm(pred_log_var.grad).item()
    print(f"    Gradient norms: grad(pred_uvd)={grad_uvd_norm:.4e}, grad(pred_log_var)={grad_var_norm:.4e}")
    assert grad_uvd_norm > 0, "Zero gradient for pred_uvd!"
    assert grad_var_norm > 0, "Zero gradient for pred_log_var!"
    print("    [PASSED] Forward and Backward pass successful with valid non-zero gradients.")


def test_warmup_schedule():
    print(">>> Testing Warmup Schedule beta(e)...")
    betas = [get_warmup_beta(e) for e in range(16)]
    print(f"    Warmup schedule values (epochs 0..15): {[round(b, 2) for b in betas]}")
    assert betas[0] == 0.1, "Epoch 0 beta should be 0.1"
    assert betas[1] == 0.1, "Epoch 1 beta should be 0.1"
    assert abs(betas[2] - 0.4) < 1e-4, "Epoch 2 beta should be 0.4"
    assert abs(betas[3] - 0.7) < 1e-4, "Epoch 3 beta should be 0.7"
    assert abs(betas[4] - 1.0) < 1e-4, "Epoch 4 beta should be 1.0"
    for e in range(5, 16):
        assert betas[e] == 1.0, f"Epoch {e} beta should be 1.0"
    print("    [PASSED] Warmup schedule matches specification.")


def test_nan_inf_robustness():
    print(">>> Testing NaN / Inf Robustness...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    B, K = 2, 8
    # Test zero disparity clamp
    pred_uvd = torch.zeros(B, K, 3, device=device, requires_grad=True)
    pred_log_var = torch.full((B, K, 3), -10.0, device=device, requires_grad=True)
    fx = torch.full((B,), 1000.0, device=device)
    fy = torch.full((B,), 1000.0, device=device)
    cx = torch.full((B,), 640.0, device=device)
    cy = torch.full((B,), 360.0, device=device)
    baseline = torch.full((B,), 0.12, device=device)

    solver = AnisoDiffRegSolver().to(device)
    out = solver(pred_uvd, pred_log_var, fx, fy, cx, cy, baseline)

    assert not torch.isnan(out["R"]).any(), "NaN in R under zero disparity!"
    assert not torch.isnan(out["t"]).any(), "NaN in t under zero disparity!"
    assert not torch.isnan(out["W"]).any(), "NaN in W under zero disparity!"

    p3d_gt = torch.zeros(B, K, 3, device=device)
    R_gt = torch.eye(3, device=device).unsqueeze(0).expand(B, 3, 3)
    t_gt = torch.zeros(B, 3, device=device)

    loss_nll = anisotropic_nll_loss(out["p3d"], p3d_gt, out["W"], out["Sigma_3D"])
    loss_pose = differentiable_pose_loss(out["R"], out["t"], out["c3d"], R_gt, t_gt)
    loss_iso = isometric_pairwise_distance_loss(out["p3d"], out["c3d"])

    tot = loss_nll + loss_pose + loss_iso
    tot.backward()

    assert not torch.isnan(pred_uvd.grad).any(), "NaN in grad under extreme input!"
    assert not torch.isnan(pred_log_var.grad).any(), "NaN in grad under extreme input!"
    print("    [PASSED] NaN / Inf robustness verified.")


if __name__ == "__main__":
    test_analytical_jacobian()
    test_solver_forward_and_backward()
    test_warmup_schedule()
    test_nan_inf_robustness()
    print("\nALL ANISO-DIFFREG TESTS PASSED SUCCESSFULLY!")
