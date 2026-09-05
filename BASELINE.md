# KMOPS baseline record

Upstream: https://github.com/yingkunwu/kmops @ `1358ac1`
(`1358ac17eb19b2f091d73e98d7fc33a5c1f236b0`). Không sửa logic model.

## 1. Environment (theo repo, chạy trong Docker)

```bash
docker build -t kmops docker/
./run_container.sh          # sửa $WORKSPACE_DIR trong script trước khi chạy
```

Docker: `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel` + `docker/requirements.txt`
(`pip install -r` + `lightning`, `hydra-core`, `wandb`).

## 2. Demo (pretrained, tự tải weight lần đầu)

```bash
python demo.py
```

- Weight: Google Drive `1I8Zo8qardnml8EGhLZwWL3HqjzJITfrW`
  (tải + giải nén tự động thành `8keypoints_o2o_stereobj/`; nếu lỗi mạng thì tải
  tay theo link trong `demo.py`).
- Input: `demo/*.jpg` (ảnh stereo ghép trái|phải). Output: `demo_vis/`.
- Config suy luận nằm cứng trong `demo.py`: `num_k=8`, backbone resnet50,
  `num_queries=150`, PL/PR + baseline của StereOBJ-1M.

## 3. Evaluation bằng pretrained weight (khi đã có data)

```bash
# Chuẩn bị data pkl trước:
python tools/convert_stereobj.py   # data/stereobj_1m -> data/stereobj_{train,val}.pkl
python evaluate.py --wandb_folder 8keypoints_o2o_stereobj
```

- `--wandb_folder` phải chứa `config.yaml` + `weight/last.ckpt`
  (thư mục wandb được lưu lúc train để eval đúng setting).
- Metric: `evaluators/pose6d_validator.py` → 3D-IoU AP + pose AP
  (5°2cm / 5°5cm / 10°5cm / …), log ra `<wandb_folder>/eval_result.log`,
  vis mẫu vào `<wandb_folder>/vis/`.

## 4. Keypoint diagnostic (task này)

```bash
python tools/analyze_keypoint_errors.py \
  --wandb_folder 8keypoints_o2o_stereobj \
  --out_dir outputs/keypoint_analysis
```

Chi tiết: `tools/README_keypoint_analysis.md`.
Output: `outputs/keypoint_analysis/{per_keypoint.csv,per_object.csv,summary.json,vis/}`.

## 5. Trạng thái baseline ở sandbox hiện tại (2026-09-04)

**Chưa chạy được tại đây**: sandbox không có internet (không `pip install`,
không tải weight/Data), không GPU, không torch/numpy, chưa có data `.pkl`.
`demo.py`/`evaluate.py`/script diagnostic đều cần môi trường Docker ở mục 1
+ data + checkpoint. Script diagnostic đã được `py_compile` và review kỹ
đường đi suy luận (mirror `evaluate.py`), reuse `match_iou`,
`compute_rt_error_batch`, `KMOPS.reprojection/posefitting` — sẵn sàng chạy
ngay khi có môi trường.

Metric baseline (`eval_result.log` + `summary.json`) sẽ được điền sau lần chạy
đầu tiên trong Docker.
