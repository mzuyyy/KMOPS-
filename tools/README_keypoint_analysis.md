# Keypoint Error Analysis (baseline diagnostic)

Script: `tools/analyze_keypoint_errors.py`. Chỉ phân tích baseline, **không sửa model**
(không uncertainty head, không đổi SVD/loss/representation, không fine-tune).

## Cách chạy

Trong Docker của repo (xem `docker/`, `run_container.sh`):

```bash
# 1. Chuẩn bị data pkl như README chính (tools/convert_stereobj.py, ...)
# 2. Có wandb run folder từ lúc train (chứa config.yaml + weight/last.ckpt)
python evaluate.py --wandb_folder 8keypoints_o2o_stereobj   # baseline metric (tùy chọn)

# 3. Phân tích sai số từng keypoint
python tools/analyze_keypoint_errors.py \
  --wandb_folder 8keypoints_o2o_stereobj \
  --out_dir outputs/keypoint_analysis

# Smoke test nhanh (chỉ chạy 5 batch đầu):
python tools/analyze_keypoint_errors.py \
  --wandb_folder 8keypoints_o2o_stereobj \
  --out_dir outputs/keypoint_analysis_smoke \
  --max_batches 5
```

Options chính: `--iou_thr` (default 0.25), `--match_score_th` (default 0.1,
giống repo), `--min_score` (default 0.0 = giữ nguyên behavior của evaluator),
`--vis_fail/--vis_good/--vis_low` (số ảnh mỗi nhóm), `--no_vis` (bỏ visualization).

## Input

- `config.yaml` + `weight/last.ckpt` trong `--wandb_folder` (đúng convention của `evaluate.py`).
- Val split `.pkl` mà config trỏ tới (`dataset.val_pkl`).

## Output (`outputs/keypoint_analysis/`)

- `per_keypoint.csv` — mỗi dòng = 1 keypoint của 1 object đã match. Cột gồm:
  `image_id, sample_index, gt_idx, pred_idx, class_id, class_name, det_score,
  keypoint_id, conf, uL/vL/uR/vR_pred, disp_pred, uL/vL/uR/vR_gt, disp_gt,
  x/y/z_pred, x/y/z_gt, err_2d_left, err_2d_right, err_2d_mean, disp_err, err_3d,
  rot_err_deg, trans_err_cm`.
- `per_object.csv` — mỗi dòng = 1 object đã match: pose error, `mean_conf`,
  các error trung bình / max trên keypoints. Tên file vis mã hóa
  `s{sample}_p{pred}_g{gt}` để join ngược lại CSV.
- `summary.json` — xem chi tiết dưới.
- `vis/*.png` — stereo pair (trái|phải): keypoint pred **xanh lá**, GT **đỏ**,
  đoạn **vàng** nối pred→GT. 3 nhóm: `fail_*` (conf cao + error lớn),
  `good_*` (conf cao + error nhỏ), `lowconf_*` (conf thấp + error lớn).
  (File `*.png` bị upstream `.gitignore` bỏ qua — dùng `git add -f` nếu muốn lưu.)

`summary.json` chứa đúng các key yêu cầu (`mean_2d_error`,
`mean_disparity_error`, `mean_3d_error`, `mean_rotation_error`,
`mean_translation_error`) cộng thêm `by_confidence_bucket`, hệ số tương quan
`pearson_conf_err3d`, và đáp án câu hỏi nghiên cứu trong `key_question`.

## Metric được tính như thế nào

- **Matching pred↔GT**: reuse `match_iou` của `evaluators/pose6d_validator.py`,
  vòng lặp per-class + greedy theo score, **y hệt** `Pose6DValidator.add_result`.
  Không bao giờ giả định pred index i = GT index i. Ngưỡng đúng: 3D-IoU ≥
  `--iou_thr` (default 0.25), cùng class.
- **GT 2D**: project GT 3D keypoint (`targets['kpts_3d']`) bằng chính projection
  matrices của sample (`project_3d_to_2d_batch`) — cùng hệ pixel với prediction
  (output của `postprocess` đã là pixel tuyệt đối theo `ori_shape`).
- **Predicted 3D**: `KMOPS.reprojection(PL, PR, baseline, k2d_l, k2d_r)` (reuse).
- `disp = u_left − u_right`; `disparity_error = |disp_pred − disp_gt|`.
- `err_2d_left = ||pred_left − gt_left||₂` (tương tự right);
  `mean_2d_error` = trung bình của `(left+right)/2` trên mọi keypoint.
- `err_3d = ||pred_3d − gt_3d||₂`.
- **Pose error reuse** `compute_rt_error_batch` (không định nghĩa mới):
  rotation = độ, translation = **cm**.
- **Đơn vị**: 2D/disparity = pixels; 3D = meters (đơn vị của dataset);
  rotation = degrees; translation = cm.
- **Bucket**: theo `conf` (sigmoid visibility của model) 0.0–0.2 / … / 0.8–1.0,
  mỗi bucket báo count + mean 2D/disparity/3D.
- **Câu hỏi nghiên cứu** (`key_question`): keypoint “high conf” = conf ≥ 0.8,
  “high err” = err_3d ≥ P90 toàn tập. `exists_highconf_higherr=true` nghĩa là
  tồn tại keypoint confidence cao nhưng 3D error lớn → confidence hiện tại
  không phản ánh đúng geometric error.
