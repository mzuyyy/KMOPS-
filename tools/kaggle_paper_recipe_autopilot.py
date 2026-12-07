#!/usr/bin/env python3
"""Continue one paper-recipe FAT variant until 24 epochs."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('KAGGLE_CONFIG_DIR', str(ROOT / '.venv/kaggle-config'))

from kaggle.api.kaggle_api_extended import KaggleApi
from tools.kaggle_accounts import activate, canonical, other_account
from tools.kaggle_auth import authenticate, read

TARGET_EPOCHS = 24
TERMINAL = ('COMPLETE', 'ERROR', 'CANCEL_ACKNOWLEDGED', 'CANCEL_REQUESTED')


def log(path, message):
    stamp = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    line = f'[{stamp}] {message}'
    print(line, flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
        stream.write(line + '\n')


def remaining_quota_hours(api):
    quota = api.quota_view().gpu_quota
    if not quota:
        return 0.0
    return max(0.0, (quota.total_time_allowed - quota.time_used).total_seconds() / 3600)


def download_output(api, kernel, out_dir, log_path):
    if out_dir.exists() and any(out_dir.glob('last*.ckpt')):
        return out_dir
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    import urllib.request
    with api.build_kaggle_client() as kaggle:
        from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
        owner_slug, kernel_slug, _ = api.parse_kernel_string(kernel)
        req = ApiListKernelSessionOutputRequest()
        req.user_name = owner_slug
        req.kernel_slug = kernel_slug
        resp = kaggle.kernels.kernels_api_client.list_kernel_session_output(req)
        for index, item in enumerate(resp.files or []):
            name = item.file_name or ''
            if name != 'last.ckpt' and not name.endswith('/last.ckpt'):
                continue
            target = out_dir / f'last-{index}.ckpt'
            log(log_path, f'Downloading {name} to {target}')
            urllib.request.urlretrieve(item.url, str(target))
    return out_dir


def find_checkpoint(out_dir):
    import torch
    candidates = list(out_dir.glob('last*.ckpt'))
    candidates += list(out_dir.glob('KMOPS-/wandb/offline-run*/weight/last.ckpt'))
    best = None
    for path in candidates:
        if path.stat().st_size < 1024 * 1024:
            continue
        saved = torch.load(path, map_location='cpu', weights_only=False)
        record = {
            'path': path,
            'completed_epochs': int(saved.get('epoch', -1)) + 1,
            'global_step': int(saved.get('global_step', -1)),
            'optimizer_states': len(saved.get('optimizer_states', [])),
            'scheduler_states': len(saved.get('lr_schedulers', [])),
        }
        if best is None or record['global_step'] > best['global_step']:
            best = record
    return best


def publish_checkpoint(api, checkpoint, variant, epoch, owner, log_path):
    folder = ROOT / 'outputs/paper_recipe' / variant / f'dataset_epoch{epoch}'
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / 'last.ckpt'
    if not target.exists() or target.stat().st_size != checkpoint['path'].stat().st_size:
        shutil.copy2(checkpoint['path'], target)
    slug = f'{owner}/kmops-fat-paper-{variant}-epoch{epoch}-ckpt'
    (folder / 'dataset-metadata.json').write_text(json.dumps({
        'title': f'KMOPS FAT paper {variant} epoch {epoch}',
        'id': slug,
        'licenses': [{'name': 'CC-BY-NC-SA-4.0'}],
        'description': (f'Paper-recipe {variant} checkpoint, epoch {epoch}, '
                        f'step {checkpoint["global_step"]}.'),
    }, indent=2) + '\n')
    try:
        api.dataset_create_new(str(folder), public=False, quiet=True, dir_mode='skip')
    except Exception as error:
        message = str(error)
        if 'already in use' not in message and 'already exists' not in message:
            raise
        api.dataset_create_version(str(folder), f'Epoch {epoch} checkpoint', quiet=True, dir_mode='skip')
    deadline = time.monotonic() + 1800
    while time.monotonic() < deadline:
        try:
            status = str(api.dataset_status(slug)).lower()
            if 'ready' in status:
                log(log_path, f'checkpoint dataset ready: {slug}')
                return slug
        except Exception:
            pass
        time.sleep(30)
    raise RuntimeError(f'Dataset did not become ready: {slug}')


def launch(variant, session, epoch, step, owner, dataset, budget):
    cmd = [
        sys.executable, str(ROOT / 'tools/launch_kaggle_paper_recipe.py'),
        '--owner', owner,
        '--variant', variant,
        '--session', str(session),
        '--expected-epoch', str(epoch),
        '--expected-step', str(step),
        '--epoch-budget-hours', str(budget),
        '--precision', '16-mixed',
        '--target-epochs', str(TARGET_EPOCHS),
    ]
    if dataset:
        cmd += ['--checkpoint-dataset', dataset]
    result = subprocess.run(cmd, capture_output=True, text=True, env=os.environ.copy())
    if result.returncode != 0:
        raise RuntimeError(result.stderr[-4000:] or result.stdout[-4000:])
    submission = json.loads((ROOT / 'outputs/paper_recipe' / variant / f'session{session}' / 'submission.json').read_text())
    return submission['kernel_id'], result.stdout[-2000:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', choices=('baseline', 'aniso'), required=True)
    parser.add_argument('--owner', required=True)
    parser.add_argument('--poll-seconds', type=int, default=300)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()

    out_dir = ROOT / 'outputs/paper_recipe' / args.variant
    state_path = out_dir / 'autopilot_state.json'
    log_path = out_dir / 'autopilot.log'
    state = json.loads(state_path.read_text()) if state_path.exists() else {
        'source': None, 'session': 0, 'expected_epoch': 0, 'expected_step': 0,
        'target_epochs': TARGET_EPOCHS, 'phase': 'idle', 'owner': args.owner,
        'failures': 0,
    }
    log(log_path, f'start {args.variant}: {json.dumps(state)}')
    owner = canonical(args.owner or state.get('owner'))
    activate(owner)
    api = KaggleApi()
    authenticate(api)
    if api.get_config_value('username') != owner:
        raise SystemExit(f'Authenticated as the wrong account, expected {owner}')

    while True:
        if not state.get('source'):
            quota = remaining_quota_hours(api)
            budget = round(min(11.0, max(2.0, quota - 0.5)), 2)
            kernel, output = launch(args.variant, state.get('session', 0) + 1,
                                     state.get('expected_epoch', 0),
                                     state.get('expected_step', 0), owner,
                                     '', budget)
            log(log_path, output)
            state.update(source=kernel, session=state.get('session', 0) + 1,
                         phase='submitted', owner=owner)
            state_path.write_text(json.dumps(state, indent=2) + '\n')
            if args.once:
                return
            time.sleep(args.poll_seconds)
            continue

        kernel = state['source']
        try:
            status = read(api, api.kernels_status, kernel).status.name
        except Exception as error:
            log(log_path, f'status check failed: {error}')
            if args.once:
                return
            time.sleep(args.poll_seconds)
            continue
        log(log_path, f'{kernel}: {status}')
        if status not in TERMINAL:
            if args.once:
                return
            time.sleep(args.poll_seconds)
            continue
        if status != 'COMPLETE':
            state['failures'] = state.get('failures', 0) + 1
            state['phase'] = 'failed'
            state_path.write_text(json.dumps(state, indent=2) + '\n')
            raise SystemExit(f'{kernel} ended {status}')

        out = out_dir / f'run_session{state["session"]}_output'
        download_output(api, kernel, out, log_path)
        checkpoint = find_checkpoint(out)
        if checkpoint is None or checkpoint['optimizer_states'] != 1:
            state['failures'] = state.get('failures', 0) + 1
            state_path.write_text(json.dumps(state, indent=2) + '\n')
            raise SystemExit(f'No usable checkpoint from {kernel}')
        log(log_path, 'checkpoint ' + json.dumps({k: str(v) for k, v in checkpoint.items()}))
        if checkpoint['completed_epochs'] >= TARGET_EPOCHS:
            state.update(phase='complete', expected_epoch=checkpoint['completed_epochs'],
                         expected_step=checkpoint['global_step'])
            state_path.write_text(json.dumps(state, indent=2) + '\n')
            log(log_path, f'TARGET REACHED: {TARGET_EPOCHS} epochs')
            return
        stalled = (state.get('phase') == 'submitted'
                   and checkpoint['global_step'] <= state.get('expected_step', 0)
                   and state.get('expected_epoch', 0))
        if stalled:
            state['failures'] = state.get('failures', 0) + 1
            state_path.write_text(json.dumps(state, indent=2) + '\n')
            if state['failures'] >= 3:
                raise SystemExit('No training progress across sessions')
        else:
            state['failures'] = 0
        state.update(expected_epoch=checkpoint['completed_epochs'],
                     expected_step=checkpoint['global_step'])
        quota = remaining_quota_hours(api)
        log(log_path, f'{owner} GPU quota: {quota:.2f} h')
        if quota < 2.0:
            alternate = other_account(owner)
            log(log_path, f'switching to {alternate}')
            activate(alternate)
            api = KaggleApi()
            authenticate(api)
            if api.get_config_value('username') != alternate:
                raise SystemExit(f'Could not switch to {alternate}')
            quota = remaining_quota_hours(api)
            if quota < 2.0:
                state['phase'] = 'blocked_quota'
                state_path.write_text(json.dumps(state, indent=2) + '\n')
                raise SystemExit('Both accounts are below 2 GPU hours')
            owner = alternate
        budget = round(min(11.0, max(2.0, quota - 0.5)), 2)
        dataset = publish_checkpoint(api, checkpoint, args.variant,
                                     checkpoint['completed_epochs'], owner, log_path)
        next_session = state['session'] + 1
        kernel, output = launch(args.variant, next_session, checkpoint['completed_epochs'],
                                checkpoint['global_step'], owner, dataset, budget)
        log(log_path, output)
        state.update(source=kernel, session=next_session, phase='submitted', owner=owner)
        state_path.write_text(json.dumps(state, indent=2) + '\n')
        if args.once:
            return


if __name__ == '__main__':
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        raise
