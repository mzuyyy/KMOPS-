# KMOPS with Aniso-DiffReg (Thesis Codebase)

This repository builds on the official **KMOPS** codebase (*Keypoint-Driven Method for Multi-Object Pose and Metric Size Estimation from Stereo Images*, WACV 2026) and implements **Aniso-DiffReg** (**Anisotropic Uncertainty-Propagated Differentiable Registration**) for 6D object pose and metric size estimation on the **Falling Things (FAT)** stereo dataset.

## Method Overview: Aniso-DiffReg

Implemented in [utils/aniso_diff_reg.py](utils/aniso_diff_reg.py) and integrated into [kmops/](kmops/):

1. **Analytical Stereo Covariance Propagation** (`stereo_triangulate_and_propagate_covariance`): lifts predicted stereo keypoint coordinates and per-keypoint log-variances into 3D points $p_k \in \mathbb{R}^3$, 3D covariances $\Sigma_{3D,k} = J_{\Phi,k}\Sigma_{uvd,k}J_{\Phi,k}^\top + \epsilon I_3$, and precision matrices $W_k = \Sigma_{3D,k}^{-1}$ in strict FP32.
2. **Two-Stage Differentiable Anisotropic Registration (`AnisoDiffRegSolver`)**:
   - **Stage A (`differentiable_weighted_svd`)**: weighted Kabsch/SVD initialization using inverse covariance traces $w_k \propto 1/\mathrm{tr}(\Sigma_{3D,k})$.
   - **Stage B (`unrolled_gauss_newton_se3`)**: object-centered unrolled Gauss–Newton refinement on $\mathfrak{se}(3)$ minimizing anisotropic Mahalanobis residuals with a 2D reprojection gating check.
3. **End-to-End Geometric Supervision** ([kmops/loss.py](kmops/loss.py)):
   - `anisotropic_nll_loss`: 3D Gaussian NLL calibration loss on triangulated keypoints.
   - `differentiable_pose_loss`: L1 supervision on transformed canonical cuboid corners using $(R^*, t^*)$.
   - `isometric_pairwise_distance_loss`: pairwise 3D distance consistency between triangulated and canonical keypoints.
   - Warm-up ramp schedule `get_warmup_beta(epoch)` over early epochs.

## Repository Structure

```text
├── conf/
│   ├── model/kmops.yaml                 # Backbone & Deformable Transformer settings
│   ├── train_fat.yaml                   # Paper-recipe FAT Baseline (24 epochs)
│   └── train_fat_aniso.yaml             # Paper-recipe FAT Aniso-DiffReg (24 epochs)
├── kmops/                               # Model, encoder, decoder (uncertainty head), matcher, loss
├── dataset/                             # Stereo dataset loaders & transforms
├── evaluators/                          # 6D pose (Pose6DValidator) & 2D keypoint/bbox evaluators
├── utils/
│   ├── aniso_diff_reg.py                # Aniso-DiffReg solver, Jacobian propagation & losses
│   ├── box.py                           # Canonical cuboid fitting (Box.from_keypoints)
│   ├── checkpoint.py                    # Pretrained checkpoint verification & loading
│   ├── training_progress.py             # Session timers, resume verification & progress JSONL
│   └── ...
├── tools/
│   ├── convert_fat.py                   # FAT raw -> train/val/test .pkl converter + image audit
│   ├── launch_kaggle_paper_recipe.py    # Kaggle training launcher (Baseline & Aniso)
│   ├── kaggle_paper_recipe_autopilot.py # Multi-session checkpoint resume & quota rotation
│   ├── launch_kaggle_paper_recipe_test.py # Held-out FAT test evaluation launcher
│   └── render_fig5_3_thesis.py          # Qualitative thesis figure renderer
├── results/                             # Saved ablation, stratified & statistical test summaries
├── figures/bang_chuong_4_5.md           # Summary tables for thesis Chapters 4 & 5
├── train.py                             # PyTorch Lightning training entry point
├── evaluate.py                          # Standard evaluation script (eval_metrics.json)
├── evaluate_and_analyze.py              # Zero-retraining ablation, stratification & calibration suite
├── visualize_comparison.py              # Qualitative wireframe & 2D covariance comparison renderer
├── test_aniso_solver.py                 # CUDA/CPU unit tests for Aniso-DiffReg math & gradients
└── tests/                               # Unit test suite
```

## Environment Setup

1. Build or use the Docker image in [docker/Dockerfile](docker/Dockerfile):
   ```bash
   docker build -t kmops docker/
   ./run_container.sh
   ```
2. Or install Python dependencies into a virtual environment:
   ```bash
   pip install -r docker/requirements.txt
   ```

## Dataset Preparation

### Falling Things (FAT)

Prepare FAT annotations into `data/fat_train.pkl`, `data/fat_val.pkl`, and `data/fat_test.pkl` via [tools/convert_fat.py](tools/convert_fat.py). Location-disjoint split convention (see [figures/bang_chuong_4_5.md](figures/bang_chuong_4_5.md)):

| Split | Location | Scenes (`single` + `mixed`) | Stereo Pairs | Instances |
|---|---|---|---:|---:|
| Train | `0, 1, 2` | `kitchen`, `kitedemo`, `temple` | 36,900 | 117,503 |
| Validation | `3` | `kitchen_3`, `kitedemo_3`, `temple_3` | 12,300 | 38,655 |
| Test | `4` | `kitchen_4`, `kitedemo_4`, `temple_4` | 12,300 | 40,068 |

## Training & Evaluation

### Training (FAT, 24 epochs)

```bash
# Baseline KMOPS
python train.py --config-name=train_fat run_name=kmops_fat_baseline wandb_online=false

# Aniso-DiffReg KMOPS
python train.py --config-name=train_fat_aniso run_name=kmops_fat_aniso wandb_online=false
```

Multi-session Kaggle training launchers are in [tools/launch_kaggle_paper_recipe.py](tools/launch_kaggle_paper_recipe.py) and [tools/kaggle_paper_recipe_autopilot.py](tools/kaggle_paper_recipe_autopilot.py).

### Evaluation & Post-Training Analysis

```bash
# Full evaluation (writes eval_metrics.json and eval_result.log)
python evaluate.py --wandb_folder <path_to_run_dir> --output_dir <out_dir> --no_vis

# Detailed zero-retraining ablation, stratified diagnostics & calibration suite
python evaluate_and_analyze.py \
  --aniso-cfg conf/train_fat_aniso.yaml \
  --aniso-ckpt <aniso_best.ckpt> \
  --base-ckpt <baseline_best.ckpt> \
  --val-pkl <val_or_test.pkl> \
  --output-dir results
```

## Verification & Unit Tests

```bash
python test_aniso_solver.py
python -m unittest discover -s tests -v
```

## Key Experimental Results (FAT Held-out Test Split — 12,300 Frames)

Evaluated with `Pose6DValidator` (`use_matches_for_pose=True`) across 21 YCB object classes:

| Model / Checkpoint | Fitting Method | 3DIoU@25 | 3DIoU@50 | 3DIoU@75 | 5°2cm AP | 10°2cm AP | 10°5cm AP | Acc10°2cm | Acc10°5cm |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (epoch 24) | `legacy_posefit` | 26.62% | 17.02% | 3.66% | 0.67% | 3.30% | 5.23% | 12.96% | 17.20% |
| Aniso-DiffReg (epoch 24) | `aniso_diff_reg` (original gating) | **29.71%** | 18.49% | 3.52% | 0.81% | 3.09% | 5.10% | 11.60% | 16.18% |
| Aniso-DiffReg (epoch 24) | `aniso_diff_reg` (fixed Stage-B gating) | **29.71%** | 18.39% | 3.62% | 0.85% | 3.08% | 5.15% | 11.53% | 16.32% |
| Aniso-DiffReg (epoch 24) | `legacy_posefit` (cross-fitter) | 28.45% | **19.02%** | **4.57%** | **1.09%** | **4.62%** | **7.25%** | **14.39%** | **19.29%** |
| Aniso-DiffReg retrain (epoch 22) | `aniso_diff_reg` (fixed Stage-B gating) | 27.22% | 16.24% | 2.79% | 0.65% | 2.23% | 4.12% | 10.78% | 15.46% |
| Aniso-DiffReg retrain (epoch 22) | `legacy_posefit` (cross-fitter) | 26.27% | 17.01% | 3.78% | 0.95% | 4.19% | 6.99% | 14.14% | 19.27% |

Additional diagnostic artifacts for the 339-frame validation subset (location 3) are stored in [results/ablation_metrics.csv](results/ablation_metrics.csv), [results/stratified_metrics.csv](results/stratified_metrics.csv), [results/statistical_tests.md](results/statistical_tests.md), and [figures/bang_chuong_4_5.md](figures/bang_chuong_4_5.md).

## Acknowledgments

The main structure of the code is adapted from [DETR](https://github.com/facebookresearch/detr), [RTDETR](https://github.com/lyuwenyu/RT-DETR), and [GroupPose](https://github.com/Michel-liu/GroupPose).
Evaluation metrics follow [Ultralytics](https://github.com/ultralytics/ultralytics) and [SPD](https://github.com/mentian/object-deformnet).

## Citation

If you use this codebase, please cite the upstream KMOPS paper:

```bibtex
@InProceedings{Wu_2026_WACV,
    author    = {Wu, Ying-Kun and Shen, Yi and Huang, Tzuhsuan and Fang, I-Sheng and Chen, Jun-Cheng},
    title     = {KMOPS: Keypoint-Driven Method for Multi-Object Pose and Metric Size Estimation from Stereo Images},
    booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
    month     = {March},
    year      = {2026},
    pages     = {7730-7739}
}
```
