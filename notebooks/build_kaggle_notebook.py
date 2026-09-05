#!/usr/bin/env python3
"""Sinh notebooks/kmops_baseline_kaggle.ipynb (chạy bằng json.dump để JSON luôn hợp lệ)."""
import json
from pathlib import Path

MD_TITLE = """# KMOPS baseline end-to-end trên Kaggle
Chạy phase hiện tại từ đầu tới cuối: setup → demo pretrained → evaluation → phân tích sai số keypoint.

**Trước khi Run All:** mở panel Settings (bên phải) → **Internet: ON**, **Accelerator: GPU T4** (khuyến nghị; CPU vẫn chạy được demo nhưng rất chậm).
"""

CODE_CONFIG = """from pathlib import Path

REPO_URL = "https://github.com/mzuyyy/KMOPS-.git"  # repo này (đổi nếu fork khác)
WORK_ROOT = Path("/kaggle/working")
REPO_DIR = WORK_ROOT / "KMOPS-"
WEIGHT_FILE_ID = "1I8Zo8qardnml8EGhLZwWL3HqjzJITfrW"  # weight demo (Google Drive)
WANDB_FOLDER = "8keypoints_o2o_stereobj"

RUN_DEMO = True
RUN_EVAL = True       # cần data StereOBJ-1M (xem cell data)
RUN_ANALYZE = True    # cần data + eval OK
SMOKE_BATCHES = 5
EVAL_BATCH_SIZE = 4   # T4 16GB để 4 cho an toàn (mặc định repo là 16)
DATA_ROOT = "data/stereobj_1m"  # đường dẫn tương đối từ REPO_DIR
"""

CODE_ENV = """import shutil, sys
print("python:", sys.version.split()[0])
try:
    import torch
    print("torch:", torch.__version__, "| cuda:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("gpu:", torch.cuda.get_device_name(0))
except ImportError:
    print("torch: MISSING (Kaggle image thường có sẵn, kiểm tra lại image)")
print(f"disk free: {shutil.disk_usage('/kaggle/working').free / 1e9:.1f} GB")
"""

CODE_REPO = """import os, subprocess
from pathlib import Path
if not (REPO_DIR / "demo.py").exists():
    cand = [p for p in Path("/kaggle/input").rglob("demo.py")] if Path("/kaggle/input").exists() else []
    if cand:
        import shutil
        shutil.copytree(cand[0].parent, REPO_DIR, dirs_exist_ok=True)
        print("dùng repo từ /kaggle/input:", cand[0].parent)
    else:
        try:
            subprocess.run(["git", "clone", REPO_URL, str(REPO_DIR)], check=True)
        except subprocess.CalledProcessError:
            print("Clone thất bại. Nếu repo PRIVATE: Settings repo public, hoặc dùng Personal Access Token,")
            print("hoặc nén repo thành zip upload làm Kaggle Dataset rồi chạy lại cell này.")
            raise
os.chdir(REPO_DIR)
print("repo:", os.getcwd())
print(subprocess.run(["git", "log", "--oneline", "-1"], capture_output=True, text=True).stdout)
"""

CODE_DEPS = """import importlib, subprocess, sys
for pkg, mod in [("einops", "einops"), ("omegaconf", "omegaconf"), ("gdown", "gdown")]:
    try:
        importlib.import_module(mod)
        print(pkg, "có sẵn")
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "-q", "install", pkg], check=True)
        print(pkg, "vừa cài xong")
"""

CODE_WEIGHT = """import os, zipfile
os.chdir(REPO_DIR)
target, zip_path = WANDB_FOLDER, WANDB_FOLDER + ".zip"
if not os.path.isdir(target):
    try:
        import gdown
        gdown.download(f"https://drive.google.com/uc?id={WEIGHT_FILE_ID}", zip_path, quiet=False)
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(".")
        os.remove(zip_path)
    except Exception as e:
        print("TẢI WEIGHT THẤT BẠI:", e)
        print("Cách sửa: tải tay file zip từ Drive (link trong demo.py), upload vào /kaggle/working qua panel Data > Upload,")
        print(f"giải nén ra thư mục {target} rồi chạy lại cell này.")
        raise
print("weight ok:", os.path.exists(f"{target}/weight/last.ckpt"))
"""

CODE_DEMO = """import os, subprocess
os.chdir(REPO_DIR)
if RUN_DEMO:
    subprocess.run(["python", "demo.py"], check=True)
    print(sorted(os.listdir("demo_vis")))
else:
    print("skip demo (RUN_DEMO=False)")
"""

CODE_SHOW_DEMO = """import glob, os
from IPython.display import Image, display
os.chdir(REPO_DIR)
imgs = sorted(glob.glob("demo_vis/*.jpg") + glob.glob("demo_vis/*.png"))
print(f"có {len(imgs)} ảnh")
for p in imgs[:3]:
    display(Image(p, width=900))
"""

MD_DATA = """## Evaluation: cần data StereOBJ-1M
- Nếu **chưa có data**: các cell eval/analyze sẽ tự bỏ qua (in `skip ...`). Muốn chạy full thì chuẩn bị data trước:
  1. Tải StereOBJ-1M, upload lên Kaggle dưới dạng **Dataset** (giữ cấu trúc `images_annotations/`, `objects/`, `split/`, `camera.json`).
  2. Attach dataset vào notebook (panel Data > Add Input). Cell tiếp theo sẽ tự tìm và link vào `data/stereobj_1m`.
- Full StereOBJ-1M rất nặng (quy mô 1M ảnh) — chỉ riêng bước upload/convert đã tốn thời gian; đây là bước duy nhất không làm sẵn được trong notebook.
"""

CODE_DATA = """import os, subprocess
from pathlib import Path
os.chdir(REPO_DIR)
DATA_ABS = Path(DATA_ROOT)
if not DATA_ABS.exists() and Path("/kaggle/input").exists():
    ext = [d for d in Path("/kaggle/input").iterdir() if (d / "camera.json").exists()]
    if ext:
        DATA_ABS.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(ext[0], DATA_ABS)
        print("link data:", ext[0], "->", DATA_ABS)
HAVE_DATA = DATA_ABS.exists() and (DATA_ABS / "camera.json").exists()
print("HAVE_DATA =", HAVE_DATA)
if HAVE_DATA and not Path("data/stereobj_val.pkl").exists():
    subprocess.run(["python", "tools/convert_stereobj.py"], check=True)
    print("convert xong")
else:
    print("bỏ qua convert (thiếu data hoặc đã có pkl)")
"""

CODE_CFG = """import os
os.chdir(REPO_DIR)
DO_EVAL = RUN_EVAL and HAVE_DATA
print("DO_EVAL =", DO_EVAL)
if DO_EVAL:
    import yaml
    cfg_path = f"{WANDB_FOLDER}/config.yaml"
    if not os.path.exists(cfg_path):
        import shutil
        shutil.copy("conf/train_stereobj.yaml", cfg_path)
        print("đã tạo config.yaml từ conf/train_stereobj.yaml")
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    cfg["dataset"]["val_pkl"] = "data/stereobj_val.pkl"
    cfg["batch_size"] = EVAL_BATCH_SIZE
    cfg["num_workers"] = 2
    with open(cfg_path, "w") as f:
        yaml.safe_dump(cfg, f)
    print("val_pkl:", cfg["dataset"]["val_pkl"], "| batch:", cfg["batch_size"])
"""

CODE_EVAL = """import os, subprocess
os.chdir(REPO_DIR)
if DO_EVAL:
    subprocess.run(["python", "evaluate.py", "--wandb_folder", WANDB_FOLDER], check=True)
    print(open(f"{WANDB_FOLDER}/eval_result.log").read())
else:
    print("skip eval (RUN_EVAL=False hoặc thiếu data)")
"""

CODE_ANALYZE = """import os, subprocess
os.chdir(REPO_DIR)
DO_ANALYZE = RUN_ANALYZE and HAVE_DATA
if DO_ANALYZE:
    subprocess.run(["python", "tools/analyze_keypoint_errors.py", "--wandb_folder", WANDB_FOLDER,
                    "--out_dir", "outputs/keypoint_analysis_smoke",
                    "--max_batches", str(SMOKE_BATCHES)], check=True)
    print("smoke OK, chạy full...")
    subprocess.run(["python", "tools/analyze_keypoint_errors.py", "--wandb_folder", WANDB_FOLDER,
                    "--out_dir", "outputs/keypoint_analysis"], check=True)
    print("analyze xong")
else:
    print("skip analyze (RUN_ANALYZE=False hoặc thiếu data)")
"""

CODE_RESULTS = """import glob, json, os
from IPython.display import Image, display
from pathlib import Path
os.chdir(REPO_DIR)
out = Path("outputs/keypoint_analysis")
if out.exists():
    s = json.load(open(out / "summary.json"))
    print("counts:", {k: s[k] for k in ["n_images", "n_gt_objects", "n_matched_objects", "n_keypoints"]})
    print("means:", {k: round(s[k], 4) for k in
          ["mean_2d_error", "mean_disparity_error", "mean_3d_error",
           "mean_rotation_error", "mean_translation_error"]})
    print("key_question:", json.dumps(s["key_question"], indent=2))
    print("bucket confidence -> error:")
    for b in s["by_confidence_bucket"]:
        print(f"  conf {b['range']}: n={b['count']} mean2d={b['mean_2d_error']:.2f}px "
              f"disp={b['mean_disparity_error']:.2f}px err3d={b['mean_3d_error']:.4f}m")
    import matplotlib.pyplot as plt
    xs = [b["range"] for b in s["by_confidence_bucket"]]
    plt.figure()
    plt.bar(xs, [b["mean_3d_error"] for b in s["by_confidence_bucket"]])
    plt.xlabel("confidence bucket")
    plt.ylabel("mean 3D error (m)")
    plt.title("Confidence vs 3D error")
    plt.show()
    fails = sorted(glob.glob(str(out / "vis" / "fail_*.png")))
    print(f"fail vis: {len(fails)} ảnh (xanh lá=pred, đỏ=GT, vàng=error)")
    for p in fails[:8]:
        display(Image(p, width=900))
else:
    print("chưa có outputs/keypoint_analysis (analyze chưa chạy)")
"""

MD_END = """## Lấy output về máy
- File trong `/kaggle/working/KMOPS-/outputs/` → tải tay từ panel Output (File > ...), hoặc **Save Version** để lưu output theo version.
- Muốn lưu về repo: chép `summary.json` + các số metric vào `BASELINE.md`, commit từ máy local.
- Chạy lại toàn bộ sau khi sửa code: Runtime > **Restart & Run All**.
"""

cells = [
    ("markdown", MD_TITLE),
    ("code", CODE_CONFIG),
    ("code", CODE_ENV),
    ("code", CODE_REPO),
    ("code", CODE_DEPS),
    ("code", CODE_WEIGHT),
    ("code", CODE_DEMO),
    ("code", CODE_SHOW_DEMO),
    ("markdown", MD_DATA),
    ("code", CODE_DATA),
    ("code", CODE_CFG),
    ("code", CODE_EVAL),
    ("code", CODE_ANALYZE),
    ("code", CODE_RESULTS),
    ("markdown", MD_END),
]


def main():
    nb_cells = []
    for kind, src in cells:
        if kind == "markdown":
            nb_cells.append({"cell_type": "markdown", "metadata": {},
                             "source": src})
        else:
            nb_cells.append({"cell_type": "code", "execution_count": None,
                             "metadata": {}, "outputs": [], "source": src})
    nb = {
        "cells": nb_cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3",
                           "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out = Path(__file__).resolve().parent / "kmops_baseline_kaggle.ipynb"
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    print("wrote", out, f"({len(nb_cells)} cells)")


if __name__ == "__main__":
    main()
