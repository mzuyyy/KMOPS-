#!/usr/bin/env python3
"""Kaggle runner for a fresh or resumed paper-recipe FAT run.

The launcher injects RECIPE_PARAMETERS and EMBEDDED_CODE_ZIP. Session 1 starts
from ImageNet. Later sessions resume the checkpoint named in the parameters.
"""
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
import time
import traceback
import zipfile

WORK = Path('/kaggle/working/KMOPS-')
OUTPUT_DIR = Path('/kaggle/working')
TRAIN_FRAMES = 36900


def attached(slug, kind='notebooks', root=Path('/kaggle/input')):
    owner = 'duymaingoc'
    if '/' in slug:
        owner, slug = slug.split('/', 1)
    candidates = (root / slug, root / kind / owner / slug, root / owner / slug)
    for path in candidates:
        if path.is_dir():
            return path
    raise FileNotFoundError(f'Attach Kaggle {kind} input: {owner}/{slug}; checked {candidates}')


def setup_source():
    embedded = globals().get('EMBEDDED_CODE_ZIP')
    if embedded is None:
        raise RuntimeError('EMBEDDED_CODE_ZIP is not defined in globals.')
    WORK.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(embedded)) as archive:
        archive.extractall(WORK)
    os.chdir(WORK)
    if str(WORK) not in sys.path:
        sys.path.insert(0, str(WORK))
    print(f"[setup] Codebase extracted to {WORK} "
          f"(hash={hashlib.sha256(embedded).hexdigest()[:16]})", flush=True)


def install_dependencies():
    print("[setup] Installing required packages under CUDA constraints...", flush=True)
    constraints = Path('/kaggle/working/fat_cuda_constraints.txt')
    constraints.write_text('\n'.join(
        f'{name}=={importlib.metadata.version(name)}'
        for name in ('torch', 'torchvision', 'numpy')) + '\n')
    subprocess.run([
        sys.executable, '-m', 'pip', 'install', '-q',
        '-c', str(constraints),
        'lightning>=2.5,<2.7', 'hydra-core>=1.3,<1.4',
        'wandb>=0.20,<0.31'
    ], check=True)
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('No CUDA GPU detected.')
    free_mem, total_mem = torch.cuda.mem_get_info()
    print(f"[setup] CUDA GPU active: {torch.cuda.get_device_name(0)} "
          f"(Free: {free_mem / (1024 ** 3):.2f} GB / "
          f"Total: {total_mem / (1024 ** 3):.2f} GB)", flush=True)


def run_unit_tests(variant):
    if variant != 'aniso':
        print('[test] Baseline run skips the aniso solver test.', flush=True)
        return
    print('[test] Running test_aniso_solver.py on Kaggle GPU...', flush=True)
    result = subprocess.run([sys.executable, 'test_aniso_solver.py'],
                            capture_output=True, text=True)
    print(result.stdout, flush=True)
    if result.returncode != 0:
        print(result.stderr, flush=True)
        raise RuntimeError(f'test_aniso_solver.py failed with return code {result.returncode}')


def prepare_data():
    fat_candidates = [
        Path('/kaggle/input/kmops-fat-complete-20260929/fat'),
        Path('/kaggle/input/datasets/duymaingoc/kmops-fat-complete-20260929/fat'),
        Path('/kaggle/input/duymaingoc/kmops-fat-complete-20260929/fat'),
        Path('/kaggle/input/kmops-fat-complete-20260929'),
    ]
    fat_root = None
    for cand in fat_candidates:
        if (cand / 'single').is_dir() and (cand / 'mixed').is_dir():
            fat_root = cand
            break
        if cand.is_dir() and (cand / 'fat/single').is_dir():
            fat_root = cand / 'fat'
            break
    if fat_root is None:
        raise FileNotFoundError(f'Could not locate FAT images. Checked: {fat_candidates}')
    prepare_candidates = [
        Path('/kaggle/input/kmops-fat-prepare/fat_prepared'),
        Path('/kaggle/input/kmops-fat-prepare'),
        Path('/kaggle/input/notebooks/duymaingoc/kmops-fat-prepare/fat_prepared'),
        Path('/kaggle/input/notebooks/duymaingoc/kmops-fat-prepare'),
        Path('/kaggle/input/duymaingoc/kmops-fat-prepare/fat_prepared'),
        Path('/kaggle/input/duymaingoc/kmops-fat-prepare'),
    ]
    prepare_dir = None
    for cand in prepare_candidates:
        if (cand / 'fat_train.pkl').is_file() and (cand / 'fat_val.pkl').is_file():
            prepare_dir = cand
            break
    if prepare_dir is None:
        raise FileNotFoundError(f'Could not locate prepared labels. Checked: {prepare_candidates}')
    (WORK / 'data').mkdir(parents=True, exist_ok=True)
    counts = {}
    for split in ('train', 'val'):
        with (prepare_dir / f'fat_{split}.pkl').open('rb') as stream:
            records = pickle.load(stream)
        for record in records:
            record['img_path'] = [
                str(fat_root / f"{record['image_id']}.{side}.jpg")
                for side in ('left', 'right')
            ]
        with (WORK / 'data' / f'fat_{split}.pkl').open('wb') as stream:
            pickle.dump(records, stream, protocol=pickle.HIGHEST_PROTOCOL)
        counts[split] = len(records)
        print(f"[data] Wrote {counts[split]} records for split '{split}'", flush=True)
    if counts['train'] != TRAIN_FRAMES:
        raise ValueError(f'Expected {TRAIN_FRAMES} FAT train frames, found {counts["train"]}')
    (OUTPUT_DIR / 'fat_split_manifest.json').write_text(json.dumps(
        {'splits': {key: {'frames': value} for key, value in counts.items()}}, indent=2) + '\n')


def locate_resume_checkpoint(parameters):
    source = attached(parameters['checkpoint_dataset'], kind='datasets')
    candidates = [source / 'last.ckpt'] if (source / 'last.ckpt').is_file() else []
    if len(candidates) != 1:
        raise ValueError(f'Expected exactly one resume checkpoint under {source}, got {candidates}')
    checkpoint = candidates[0]
    import torch
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    completed_epochs = int(saved.get('epoch', -1)) + 1
    global_step = int(saved.get('global_step', -1))
    record = {
        'path': str(checkpoint),
        'completed_epochs': completed_epochs,
        'global_step': global_step,
        'optimizer_states': len(saved.get('optimizer_states', [])),
        'scheduler_states': len(saved.get('lr_schedulers', [])),
        'expected_epoch': parameters['expected_epoch'],
        'expected_step': parameters['expected_step'],
    }
    with checkpoint.open('rb') as stream:
        record['checkpoint_sha256'] = hashlib.file_digest(stream, 'sha256').hexdigest()
    print('[resume] checkpoint_metadata ' + json.dumps(record), flush=True)
    if (record['completed_epochs'] != parameters['expected_epoch']
            or record['global_step'] != parameters['expected_step']):
        raise ValueError('Resume position does not match the published checkpoint')
    if record['optimizer_states'] != 1 or record['scheduler_states'] != 1:
        raise ValueError('Checkpoint is missing optimizer or scheduler state')
    return checkpoint


def launch_training(parameters, checkpoint):
    variant = parameters['variant']
    config = 'train_fat_aniso' if variant == 'aniso' else 'train_fat'
    cmd = [
        sys.executable, '-u', 'train.py',
        f'--config-name={config}',
        'num_k=8',
        'batch_size=2',
        f"num_epochs={int(parameters['target_epochs'])}",
        'gpu=0',
        'num_workers=2',
        'backbone_pretrained=true',
        'pretrained_model=',
        'learning_rate=1e-4',
        'backbone_learning_rate=1e-5',
        'scheduler.milestones=[9]',
        'scheduler.gamma=0.1',
        'augments.flip=0.5',
        'augments.random_size_crop=[0.6,1]',
        'augments.scale_jitter=[0.6,1.1]',
        'augments.resize=[640,640]',
        f"trainer.precision={parameters['precision']}",
        'trainer.accumulate_grad_batches=8',
        f"trainer.epoch_budget_hours={parameters['epoch_budget_hours']}",
        'trainer.max_time=null',
        'trainer.limit_train_batches=1.0',
        'trainer.limit_val_batches=1.0',
        'trainer.num_sanity_val_steps=1',
        'trainer.progress_interval_seconds=30',
        'trainer.enable_progress_bar=false',
        f"run_name=kmops_fat_paper_{variant}_s{parameters['session']}",
        'wandb_online=false',
    ]
    if checkpoint is not None:
        cmd += [
            f'ckpt_path={checkpoint}',
            f"+trainer.resume_expected_step={parameters['expected_step']}",
            f"+trainer.resume_expected_epoch={parameters['expected_epoch']}",
        ]
    else:
        cmd.append('ckpt_path=')
    print(f"[train] Command: {' '.join(cmd)}", flush=True)
    started = time.monotonic()
    proc = subprocess.run(cmd)
    print(f"[train] exit {proc.returncode} after "
          f"{(time.monotonic() - started) / 3600:.2f} h", flush=True)
    run_dirs = sorted(WORK.glob('wandb/offline-run*/weight'))
    if not run_dirs:
        raise RuntimeError('No offline run weight directory was produced')
    for ckpt_path in sorted(run_dirs[-1].glob('*.ckpt')):
        dest = OUTPUT_DIR / ckpt_path.name
        shutil.copy2(ckpt_path, dest)
        print(f"[output] Saved checkpoint {ckpt_path.name} to {dest}", flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f'Training failed with exit code {proc.returncode}')


def main():
    parameters = RECIPE_PARAMETERS
    try:
        setup_source()
        install_dependencies()
        run_unit_tests(parameters['variant'])
        prepare_data()
        checkpoint = None
        if parameters.get('expected_epoch', 0):
            checkpoint = locate_resume_checkpoint(parameters)
        launch_training(parameters, checkpoint)
        print(f"[done] paper-recipe {parameters['variant']} session completed", flush=True)
    except Exception as error:
        report = {
            'status': 'error',
            'error_type': type(error).__name__,
            'message': str(error),
            'traceback': traceback.format_exc(),
        }
        (OUTPUT_DIR / 'error_report.json').write_text(json.dumps(report, indent=2))
        print(f"[error]\n{report['traceback']}", flush=True)
        raise


if __name__ == '__main__':
    main()
