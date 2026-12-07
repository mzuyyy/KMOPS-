#!/usr/bin/env python3
"""Kaggle runner for the FAT paper-recipe test split.

The launcher injects TEST_PARAMETERS and EMBEDDED_CODE_ZIP. This evaluates
location-4 test (12300 frames) with the same fit_predictions path as training
validation. It does not draw visualizations.
"""
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import traceback
import zipfile

WORK = Path('/kaggle/working/KMOPS-')
OUTPUT_DIR = Path('/kaggle/working')
TEST_FRAMES = 12300


def setup_source():
    embedded = globals().get('EMBEDDED_CODE_ZIP')
    if embedded is None:
        raise RuntimeError('EMBEDDED_CODE_ZIP is not defined')
    WORK.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(embedded)) as archive:
        archive.extractall(WORK)
    os.chdir(WORK)
    if str(WORK) not in sys.path:
        sys.path.insert(0, str(WORK))
    print(f"[setup] extracted hash={hashlib.sha256(embedded).hexdigest()[:16]}", flush=True)


def install_dependencies():
    constraints = Path('/kaggle/working/fat_cuda_constraints.txt')
    constraints.write_text('\n'.join(
        f'{name}=={importlib.metadata.version(name)}'
        for name in ('torch', 'torchvision', 'numpy')) + '\n')
    subprocess.run([
        sys.executable, '-m', 'pip', 'install', '-q',
        '-c', str(constraints),
        'lightning>=2.5,<2.7', 'hydra-core>=1.3,<1.4',
        'wandb>=0.20,<0.31',
    ], check=True)
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('No CUDA GPU detected')
    print(f"[setup] GPU {torch.cuda.get_device_name(0)}", flush=True)


def first_dir(candidates, marker):
    for path in candidates:
        if marker(path):
            return path
    raise FileNotFoundError(f'None of {candidates} matched')


def prepare_test():
    fat_root = first_dir([
        Path('/kaggle/input/kmops-fat-complete-20260929/fat'),
        Path('/kaggle/input/datasets/duymaingoc/kmops-fat-complete-20260929/fat'),
        Path('/kaggle/input/duymaingoc/kmops-fat-complete-20260929/fat'),
        Path('/kaggle/input/kmops-fat-complete-20260929'),
    ], lambda path: (path / 'single').is_dir() and (path / 'mixed').is_dir())
    labels = first_dir([
        Path('/kaggle/input/kmops-fat-prepare/fat_prepared'),
        Path('/kaggle/input/kmops-fat-prepare'),
        Path('/kaggle/input/notebooks/duymaingoc/kmops-fat-prepare/fat_prepared'),
        Path('/kaggle/input/notebooks/duymaingoc/kmops-fat-prepare'),
        Path('/kaggle/input/duymaingoc/kmops-fat-prepare/fat_prepared'),
        Path('/kaggle/input/duymaingoc/kmops-fat-prepare'),
    ], lambda path: (path / 'fat_test.pkl').is_file())
    with (labels / 'fat_test.pkl').open('rb') as stream:
        records = pickle.load(stream)
    if len(records) != TEST_FRAMES:
        raise RuntimeError(f'fat_test.pkl has {len(records)} frames, expected {TEST_FRAMES}')
    for record in records:
        record['img_path'] = [str(fat_root / f"{record['image_id']}.{side}.jpg")
                              for side in ('left', 'right')]
    (WORK / 'data').mkdir(parents=True, exist_ok=True)
    with (WORK / 'data/fat_test.pkl').open('wb') as stream:
        pickle.dump(records, stream, protocol=pickle.HIGHEST_PROTOCOL)
    print(f'[data] test frames={len(records)}', flush=True)


def locate_checkpoint(kernel_slug, filename, expected_epochs, expected_step):
    owner, slug = kernel_slug.split('/', 1)
    roots = [
        Path('/kaggle/input') / slug,
        Path('/kaggle/input/notebooks') / owner / slug,
        Path('/kaggle/input') / owner / slug,
    ]
    import torch
    seen = []
    for root in roots:
        if not root.is_dir():
            continue
        for path in sorted(root.rglob(filename)):
            if path.stat().st_size < 1024 * 1024:
                continue
            saved = torch.load(path, map_location='cpu', weights_only=False)
            completed = int(saved.get('epoch', -1)) + 1
            step = int(saved.get('global_step', -1))
            print(f'[ckpt] {path} epoch={completed} step={step}', flush=True)
            seen.append((completed, step, str(path)))
            if completed == expected_epochs and step == expected_step:
                return path
    raise FileNotFoundError(
        f'No {filename} with epoch={expected_epochs} step={expected_step} '
        f'under {kernel_slug}; saw {seen}')


def main():
    params = globals()['TEST_PARAMETERS']
    setup_source()
    install_dependencies()
    prepare_test()
    checkpoint = locate_checkpoint(
        params['checkpoint_kernel'],
        params.get('checkpoint_name', 'last.ckpt'),
        int(params['expected_completed_epochs']),
        int(params['expected_step']),
    )
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    cfg_name = 'train_fat_aniso' if params['variant'] == 'aniso' else 'train_fat'
    with initialize_config_dir(config_dir=str(WORK / 'conf'), version_base='1.3'):
        cfg = compose(config_name=cfg_name, overrides=[
            'run_name=paper_test',
            'dataset.val_pkl=data/fat_test.pkl',
            'batch_size=2',
            'num_workers=2',
        ])
    if 'model' not in cfg or cfg.model.get('backbone') is None:
        raise RuntimeError('Hydra did not resolve cfg.model')
    run = WORK / 'paper_test_run'
    (run / 'weight').mkdir(parents=True)
    (run / 'weight/last.ckpt').symlink_to(checkpoint)
    OmegaConf.save(cfg, run / 'config.yaml')
    out = OUTPUT_DIR / 'paper_test'
    subprocess.run([
        sys.executable, '-u', 'evaluate.py',
        '--wandb_folder', str(run),
        '--fit_mode', 'config',
        '--output_dir', str(out),
        '--no_vis',
    ], check=True)
    metrics = json.loads((out / 'eval_metrics.json').read_text())
    metrics['variant'] = params['variant']
    metrics['checkpoint_kernel'] = params['checkpoint_kernel']
    metrics['checkpoint'] = str(checkpoint)
    (OUTPUT_DIR / 'paper_test_metrics.json').write_text(json.dumps(metrics) + '\n')
    print('[done] paper_test_metrics.json', flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
