"""Plain, flushed progress records for cloud job logs."""
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from lightning.pytorch.callbacks import Callback, ModelCheckpoint, Timer


class LatestEpochCheckpoint(ModelCheckpoint):
    """Save the latest training state even when the monitored score decreases.

    Lightning 2.6.6 only updates save_last at epoch end if top-k was saved in
    that step. A continuation checkpoint must also include non-improving epochs.
    Keep the original best-model selection and save a full last checkpoint.
    """
    def on_train_epoch_end(self, trainer, pl_module):
        super().on_train_epoch_end(trainer, pl_module)
        if (self.save_last and not self._should_skip_saving_checkpoint(trainer)
                and self._should_save_on_train_epoch_end(trainer)):
            self._save_last_checkpoint(trainer, self._monitor_candidates(trainer))

    def on_validation_end(self, trainer, pl_module):
        super().on_validation_end(trainer, pl_module)
        if (self.save_last and not self._should_skip_saving_checkpoint(trainer)
                and not self._should_save_on_train_epoch_end(trainer)):
            self._save_last_checkpoint(trainer, self._monitor_candidates(trainer))


class SessionTimer(Timer):
    """A cloud session has its own wall-clock budget after checkpoint restore."""
    def load_state_dict(self, state_dict):
        # Keep optimizer/scheduler/loop state, but do not debit the new GPU
        # session for time consumed in an earlier session.
        super().load_state_dict({'time_elapsed': {}})


class TrainingProgress(Callback):
    def __init__(self, directory, interval_seconds=30):
        self.directory = Path(directory)
        self.interval = float(interval_seconds)
        self.started = None
        self.last_update = None

    def emit(self, trainer, phase, batch_idx=None, outputs=None, force=False):
        if not trainer.is_global_zero:
            return
        now = time.monotonic()
        if self.started is None:
            self.started = now
        if not force and self.last_update is not None and now - self.last_update < self.interval:
            return
        self.last_update = now
        record = dict(timestamp=datetime.now(timezone.utc).isoformat(), phase=phase,
                      epoch=int(trainer.current_epoch) + 1,
                      global_step=int(trainer.global_step),
                      elapsed_seconds=round(now - self.started, 1))
        if batch_idx is not None:
            record['batch'] = int(batch_idx) + 1
        if phase == 'train':
            total = trainer.num_training_batches
            if total != float('inf'):
                record['batches_per_epoch'] = int(total)
        if isinstance(outputs, dict) and outputs.get('loss') is not None:
            record['loss'] = float(outputs['loss'].detach().cpu())
        if torch.cuda.is_available():
            record['gpu_allocated_mb'] = round(torch.cuda.memory_allocated() / 2**20, 1)
            record['gpu_reserved_mb'] = round(torch.cuda.memory_reserved() / 2**20, 1)
        line = json.dumps(record, allow_nan=False)
        print('[progress] ' + line, flush=True)
        self.directory.mkdir(parents=True, exist_ok=True)
        target = self.directory / 'training_progress.json'
        temporary = target.with_suffix('.tmp')
        temporary.write_text(line + '\n')
        temporary.replace(target)
        with (self.directory / 'training_progress.jsonl').open('a') as stream:
            stream.write(line + '\n')

    def on_train_start(self, trainer, pl_module):
        self.emit(trainer, 'train_start', force=True)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self.emit(trainer, 'train', batch_idx, outputs, force=batch_idx == 0)

    def on_validation_start(self, trainer, pl_module):
        self.emit(trainer, 'sanity_validation' if trainer.sanity_checking else 'validation_start', force=True)

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        self.emit(trainer, 'validation', batch_idx)

    def on_validation_end(self, trainer, pl_module):
        self.emit(trainer, 'validation_end', force=True)

    def on_train_end(self, trainer, pl_module):
        self.emit(trainer, 'train_end', force=True)


class VerifyResume(Callback):
    def __init__(self, expected_step, expected_epoch, directory):
        self.expected_step = int(expected_step)
        self.expected_epoch = int(expected_epoch)
        self.directory = Path(directory)

    def on_train_start(self, trainer, pl_module):
        if trainer.global_step != self.expected_step or trainer.current_epoch != self.expected_epoch:
            raise RuntimeError(f'Resume position mismatch: step={trainer.global_step}, '
                               f'epoch={trainer.current_epoch}; expected '
                               f'{self.expected_step}, {self.expected_epoch}')
        if not all(optimizer.state for optimizer in trainer.optimizers):
            raise RuntimeError('Optimizer state was not restored')
        record = dict(status='passed', global_step=trainer.global_step,
                      next_epoch=trainer.current_epoch + 1,
                      optimizer_state_entries=[len(opt.state) for opt in trainer.optimizers],
                      scheduler_last_epochs=[item.scheduler.last_epoch for item in trainer.lr_scheduler_configs])
        print('[resume verified] ' + json.dumps(record), flush=True)
        self.directory.mkdir(parents=True, exist_ok=True)
        (self.directory / 'fat_resume_verification.json').write_text(json.dumps(record, indent=2) + '\n')
