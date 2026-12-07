#!/usr/bin/env python3
"""Push the FAT paper-recipe test-split eval for baseline or aniso."""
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

SOURCE_DIRS = ('kmops', 'dataset', 'evaluators', 'utils', 'conf')
SOURCE_FILES = ('evaluate.py', 'docker/requirements.txt')
SUFFIXES = {'.py', '.yaml', '.txt'}
SUITES = {
    'epoch24': {
        'dir': 'test_epoch24',
        'baseline': {
            'owner': 'mzuyyy',
            'checkpoint_kernel': 'mzuyyy/kmops-fat-paper-baseline-s7',
            'checkpoint_name': 'last.ckpt',
            'expected_completed_epochs': 24,
            'expected_step': 55368,
            'slug': 'kmops-fat-paper-baseline-test-epoch-24',
            'title': 'KMOPS FAT paper baseline test epoch 24',
        },
        'aniso': {
            'owner': 'duymaingoc',
            'checkpoint_kernel': 'duymaingoc/kmops-fat-paper-aniso-s6',
            'checkpoint_name': 'last.ckpt',
            'expected_completed_epochs': 24,
            'expected_step': 55368,
            'slug': 'kmops-fat-paper-aniso-test24',
            'title': 'KMOPS FAT paper aniso test24',
        },
    },
    'best': {
        'dir': 'test_best',
        'baseline': {
            'owner': 'mzuyyy',
            'checkpoint_kernel': 'mzuyyy/kmops-fat-paper-baseline-s6',
            'checkpoint_name': 'best.ckpt',
            'expected_completed_epochs': 18,
            'expected_step': 41526,
            'slug': 'kmops-fat-paper-baseline-test-best',
            'title': 'KMOPS FAT paper baseline test best',
        },
        'aniso': {
            'owner': 'duymaingoc',
            'checkpoint_kernel': 'duymaingoc/kmops-fat-paper-aniso-s5',
            'checkpoint_name': 'best.ckpt',
            'expected_completed_epochs': 19,
            'expected_step': 43833,
            'slug': 'kmops-fat-paper-aniso-test-best',
            'title': 'KMOPS FAT paper aniso test best',
        },
    },
}


def package_code(output_zip: Path):
    paths = [ROOT / path for path in SOURCE_FILES]
    for directory in SOURCE_DIRS:
        paths.extend(path for path in (ROOT / directory).rglob('*')
                     if path.is_file() and path.suffix in SUFFIXES)
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_zip, 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(set(paths)):
            archive.write(path, path.relative_to(ROOT))
    return len(set(paths))


def push(variant, suite):
    spec = SUITES[suite][variant]
    owner = spec['owner']
    os.environ['KAGGLE_CONFIG_DIR'] = str(ROOT / 'outputs/paper_recipe' / variant / 'kaggle-config')
    activate(owner)
    api = KaggleApi()
    authenticate(api)
    authed = api.get_config_value('username')
    if authed != owner:
        raise SystemExit(f'Authenticated as {authed}, expected {owner}')

    session_dir = ROOT / 'outputs/paper_recipe' / variant / SUITES[suite]['dir']
    session_dir.mkdir(parents=True, exist_ok=True)
    parameters = {
        'variant': variant,
        'checkpoint_kernel': spec['checkpoint_kernel'],
        'checkpoint_name': spec['checkpoint_name'],
        'split': 'test',
        'expected_step': spec['expected_step'],
        'expected_completed_epochs': spec['expected_completed_epochs'],
    }
    zip_path = session_dir / 'source_snapshot.zip'
    n_files = package_code(zip_path)
    zip_bytes = zip_path.read_bytes()
    runner = (
        'import base64\n'
        f'TEST_PARAMETERS = {parameters!r}\n'
        f'EMBEDDED_CODE_ZIP = base64.b64decode({base64.b64encode(zip_bytes).decode("ascii")!r})\n\n'
        + (ROOT / 'tools/kaggle_paper_recipe_test_runner.py').read_text()
    )
    compile(runner, 'runner.py', 'exec')
    kernel_dir = session_dir / 'kernel'
    kernel_dir.mkdir(parents=True, exist_ok=True)
    (kernel_dir / 'runner.py').write_text(runner)
    slug = spec['slug']
    kernel_id = f'{owner}/{slug}'
    metadata = {
        'id': kernel_id,
        'title': spec['title'],
        'code_file': 'runner.py',
        'language': 'python',
        'kernel_type': 'script',
        'is_private': True,
        'enable_gpu': True,
        'enable_tpu': False,
        'enable_internet': True,
        'machine_shape': 'NvidiaTeslaT4',
        'dataset_sources': ['duymaingoc/kmops-fat-complete-20260929'],
        'kernel_sources': [
            'duymaingoc/kmops-fat-prepare',
            spec['checkpoint_kernel'],
        ],
        'competition_sources': [],
        'model_sources': [],
    }
    (kernel_dir / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(f'[push] {kernel_id} files={n_files} sha={hashlib.sha256(zip_bytes).hexdigest()[:16]}', flush=True)
    response = api.kernels_push(str(kernel_dir))
    invalid = (response.invalid_dataset_sources or []) + (response.invalid_kernel_sources or [])
    if response.error or invalid:
        raise RuntimeError(f'Kaggle rejected kernel: {response.error}; invalid inputs: {invalid}')
    submission = {
        'kernel_id': kernel_id,
        'url': response.url or f'https://www.kaggle.com/code/{kernel_id}',
        'version': response.version_number,
        'pushed_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'parameters': parameters,
    }
    (session_dir / 'submission.json').write_text(json.dumps(submission, indent=2) + '\n')
    time.sleep(5)
    status = read(api, api.kernels_status, kernel_id).status.name
    print(f'[push] {submission["url"]} status={status}', flush=True)
    return submission


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', choices=('baseline', 'aniso', 'both'), default='both')
    parser.add_argument('--suite', choices=tuple(SUITES), default='epoch24')
    args = parser.parse_args()
    variants = ('baseline', 'aniso') if args.variant == 'both' else (args.variant,)
    for variant in variants:
        push(variant, args.suite)


if __name__ == '__main__':
    main()
