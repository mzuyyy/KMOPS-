# RUNBOOK — chạy baseline KMOPS hoàn chỉnh (Docker / native)

Môi trường khuyến nghị: Windows 11 + WSL2 + Docker Desktop (bật WSL integration)
+ GPU NVIDIA (driver mới, `nvidia-smi` chạy được). Demo chạy được trên CPU nhưng
chậm; evaluation/analysis nên có GPU ≥ 8GB VRAM.

## 0. Lấy code

```bash
git clone <url-repo-nay> KMOPS-
cd KMOPS-
```

## 1. Dựng môi trường

### Cách A — Docker (khuyến nghị, đúng môi trường tác giả)

```bash
docker build -t kmops docker/
```

Chạy container (Windows PowerShell, đứng tại thư mục repo):

```powershell
docker run -it --rm --gpus all -v ${PWD}:/workspace kmops:latest bash
```

Linux (dùng script của repo — sửa `$WORKSPACE_DIR` thành đường dẫn tuyệt đối
tới repo trước):

```bash
./run_container.sh
```

Kiểm tra trong container:

```bash
nvidia-smi
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
# kỳ vọng: 2.5.1+cu124 True (True nếu có GPU)
```

> `run_container.sh` gốc mount X11 (`/tmp/.X11-unix`, `.Xauthority`) chỉ có trên
> Linux desktop — trên Windows/WSL headless thì dùng lệnh `docker run` ở trên.
> Script phân tích chỉ dùng `cv2.imwrite` nên không cần DISPLAY.

### Cách B — native, không Docker (Python 3.11)

```bash
python3.11 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
pip install -r docker/requirements.txt
pip install lightning hydra-core "wandb>=0.12.10"
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## 2. Demo pretrained (không cần dataset)

```bash
python demo.py
```

- Lần đầu tự tải weight qua `gdown` (Drive id `1I8Zo8qardnml8EGhLZwWL3HqjzJITfrW`)
  và giải nén thành `8keypoints_o2o_stereobj/` ngay tại root repo.
- Input: `demo/*.jpg` (có sẵn). Output: `demo_vis/`.
- **Nếu tải tự động lỗi** (mạng chặn Drive): tải tay tại
  https://drive.google.com/file/d/1I8Zo8qardnml8EGhLZwWL3HqjzJITfrW/view?usp=sharing
  → giải nén ra `8keypoints_o2o_stereobj/` → chạy lại `python demo.py`.

## 3. Chuẩn bị data cho evaluation (cần StereOBJ-1M)

Tải StereOBJ-1M (https://sites.google.com/view/stereobj-1m/home) và xếp đúng:

```
data/stereobj_1m/
├── images_annotations/<scene>/{*.jpg, *_rt_label.json}
├── objects/*.kp (+ blade_razor.bbox, ...)
├── split/{train_*.json, val_*.json}
└── camera.json
```

Convert (chạy từ root repo — script ghi đường dẫn tương đối):

```bash
python tools/convert_stereobj.py
# -> data/stereobj_train.pkl, data/stereobj_val.pkl
```

Kiểm tra thư mục weight có đủ 2 file cho evaluation không:

```bash
ls 8keypoints_o2o_stereobj/ 8keypoints_o2o_stereobj/weight/
# cần: config.yaml  +  weight/last.ckpt
```

- Thiếu `config.yaml` (zip Drive đôi khi chỉ có weight) → tạo từ config train:

  ```bash
  cp conf/train_stereobj.yaml 8keypoints_o2o_stereobj/config.yaml
  ```

  rồi sửa `dataset.train_pkl/val_pkl` trỏ đúng file `.pkl` ở bước trên.
- Hết VRAM → giảm `batch_size` (mặc định 16) trong `config.yaml` của wandb folder,
  ví dụ 4–8 cho GPU 8GB. Native Windows lỗi DataLoader → đặt `num_workers: 0`.

## 4. Evaluation baseline

```bash
python evaluate.py --wandb_folder 8keypoints_o2o_stereobj
```

- Metric (3D-IoU AP, pose AP 5°2cm/5°5cm/10°5cm/…) in ra console và lưu vào
  `8keypoints_o2o_stereobj/eval_result.log`; ảnh mẫu vào `.../vis/`.
- Ghi các số này vào `BASELINE.md` (mục 5).

## 5. Phân tích sai số từng keypoint (script của task này)

```bash
# Smoke test trước (5 batch đầu):
python tools/analyze_keypoint_errors.py \
  --wandb_folder 8keypoints_o2o_stereobj \
  --out_dir outputs/keypoint_analysis_smoke \
  --max_batches 5

# Chạy full:
python tools/analyze_keypoint_errors.py \
  --wandb_folder 8keypoints_o2o_stereobj \
  --out_dir outputs/keypoint_analysis
```

Options: `--iou_thr` (default 0.25), `--match_score_th` (0.1 = repo),
`--min_score` (0.0), `--vis_fail/--vis_good/--vis_low` (8/3/3),
`--no_vis` (bỏ visualization).

Đọc kết quả:

```bash
ls outputs/keypoint_analysis/ outputs/keypoint_analysis/vis/
python -c "import json; print(json.load(open('outputs/keypoint_analysis/summary.json'))['key_question'])"
```

- `key_question.exists_highconf_higherr = true` ⇒ tồn tại keypoint conf ≥ 0.8
  mà 3D error ≥ P90 → confidence hiện tại không phản ánh geometric error.
- Mở ảnh `vis/fail_*.png` (pred xanh lá, GT đỏ, đoạn vàng = error) — cần ≥ 5 ảnh.
- Chi tiết cột/output/metric: `tools/README_keypoint_analysis.md`.
- Lưu ý: `*.png` đang bị upstream `.gitignore` bỏ qua — muốn commit ảnh thì
  `git add -f outputs/keypoint_analysis/vis/`.

## 6. Sự cố thường gặp

| Hiện tượng | Cách xử |
|---|---|
| `gdown` báo không tải được weight | Tải tay từ link Drive (mục 2), giải nén, chạy lại |
| `FileNotFoundError: data/stereobj_val.pkl` | Chạy mục 3 từ root repo; kiểm tra `dataset.val_pkl` trong `config.yaml` của wandb folder |
| `Missing key config.yaml` / KeyError config | Copy `conf/train_stereobj.yaml` thành `config.yaml` như mục 3 |
| CUDA OOM khi eval/analyze | Giảm `batch_size` trong wandb `config.yaml`; analyze chạy batch giống eval |
| DataLoader lỗi trên Windows native | `num_workers: 0` trong `config.yaml` |
| `strict load` báo thiếu/khác key ckpt | Dùng đúng `last.ckpt` của run tương ứng config; không trộn weight demo khác run |
| Chạy chậm (CPU) | Demo 5 ảnh vẫn OK; eval full-val trên CPU rất lâu → thuê/mượn máy có GPU hoặc chạy `--max_batches` để lấy mẫu |
