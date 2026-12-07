#!/usr/bin/env python3
"""Push one paper-recipe FAT session (baseline or aniso) to Kaggle."""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('KAGGLE_CONFIG_DIR', str(ROOT / '.venv/kaggle-config'))

from kaggle.api.kaggle_api_extended import KaggleApi
from tools.kaggle_accounts import activate
from tools.kaggle_auth import authenticate, read

OUT_DIR = ROOT / 'outputs/paper_recipe'
SOURCE_DIRS = ('kmops', 'dataset', 'evaluators', 'utils', 'conf')
SOURCE_FILES = ('train.py', 'docker/requirements.txt', 'test_aniso_solver.py')
SUFFIXES = {'.py', '.yaml', '.txt'}


def package_training_code(output_zip: Path):
    paths = [ROOT / path for path in SOURCE_FILES]
    for directory in SOURCE_DIRS:
        paths.extend(path for path in (ROOT / directory).rglob('*')
                     if path.is_file() and path.suffix in SUFFIXES)
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_zip, 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(set(paths)):
            archive.write(path, path.relative_to(ROOT))
    return len(set(paths))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--owner', required=True)
    parser.add_argument('--variant', choices=('baseline', 'aniso'), required=True)
    parser.add_argument('--session', type=int, required=True)
    parser.add_argument('--expected-epoch', type=int, default=0)
    parser.add_argument('--expected-step', type=int, default=0)
    parser.add_argument('--checkpoint-dataset', default='')
    parser.add_argument('--epoch-budget-hours', type=float, default=11.0)
    parser.add_argument('--precision', default='16-mixed')
    parser.add_argument('--target-epochs', type=int, default=24)
    args = parser.parse_args()

    activate(args.owner)
    api = KaggleApi()
    authenticate(api)
    authed = api.get_config_value('username')
    if authed != args.owner:
        raise SystemExit(f'Authenticated as {authed}, expected {args.owner}')
    if args.expected_epoch and not args.checkpoint_dataset:
        raise SystemExit('A resumed session needs --checkpoint-dataset')
    if args.expected_epoch >= args.target_epochs:
        raise SystemExit(f'Checkpoint already completes {args.target_epochs} epochs')

    session_dir = OUT_DIR / args.variant / f'session{args.session}'
    session_dir.mkdir(parents=True, exist_ok=True)
    parameters = {
        'variant': args.variant,
        'session': args.session,
        'expected_epoch': args.expected_epoch,
        'expected_step': args.expected_step,
        'checkpoint_dataset': args.checkpoint_dataset,
        'epoch_budget_hours': args.epoch_budget_hours,
        'precision': args.precision,
        'target_epochs': args.target_epochs,
    }
    (session_dir / 'recipe_parameters.json').write_text(json.dumps(parameters, indent=2) + '\n')

    zip_path = session_dir / 'source_snapshot.zip'
    n_files = package_training_code(zip_path)
    zip_bytes = zip_path.read_bytes()
    zip_sha = hashlib.sha256(zip_bytes).hexdigest()
    runner = (
        'import base64\n'
        f'RECIPE_PARAMETERS = {parameters!r}\n'
        f'EMBEDDED_CODE_ZIP = base64.b64decode({base64.b64encode(zip_bytes).decode("ascii")!r})\n\n'
        + (ROOT / 'tools/kaggle_paper_recipe_runner.py').read_text()
    )
    compile(runner, 'runner.py', 'exec')
    kernel_dir = session_dir / 'kernel'
    kernel_dir.mkdir(parents=True, exist_ok=True)
    (kernel_dir / 'runner.py').write_text(runner)

    slug = f'kmops-fat-paper-{args.variant}-s{args.session}'
    kernel_id = f'{args.owner}/{slug}'
    datasets = [
        'duymaingoc/kmops-fat-complete-20260929',
    ]
    if args.checkpoint_dataset:
        datasets.append(args.checkpoint_dataset)
    metadata = {
        'id': kernel_id,
        'title': f'KMOPS FAT paper {args.variant} s{args.session}',
        'code_file': 'runner.py',
        'language': 'python',
        'kernel_type': 'script',
        'is_private': True,
        'enable_gpu': True,
        'enable_tpu': False,
        'enable_internet': True,
        'machine_shape': 'NvidiaTeslaT4',
        'dataset_sources': datasets,
        'kernel_sources': ['duymaingoc/kmops-fat-prepare'],
        'competition_sources': [],
        'model_sources': [],
    }
    (kernel_dir / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(f'[push] {kernel_id} files={n_files} sha={zip_sha[:16]} '
          f'epoch={args.expected_epoch} budget={args.epoch_budget_hours}h', flush=True)
    response = api.kernels_push(str(kernel_dir))
    invalid = (response.invalid_dataset_sources or []) + (response.invalid_kernel_sources or [])
    if response.error or invalid:
        raise RuntimeError(f'Kaggle rejected kernel: {response.error}; invalid inputs: {invalid}')
    submission = {
        'kernel_id': kernel_id,
        'url': response.url or f'https://www.kaggle.com/code/{kernel_id}',
        'version': response.version_number,
        'pushed_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'source_sha256': zip_sha,
        'parameters': parameters,
    }
    (session_dir / 'submission.json').write_text(json.dumps(submission, indent=2) + '\n')
    time.sleep(5)
    status = read(api, api.kernels_status, kernel_id).status.name
    print(f'[push] {submission["url"]} status={status}', flush=True)


if __name__ == '__main__':
    main()
