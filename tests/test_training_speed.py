import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from omegaconf import OmegaConf

from dataset import build_dataset
from utils.util import float32_tree, NestedTensor
from utils.training_progress import VerifyResume, SessionTimer


class TrainingSpeedTests(unittest.TestCase):
    def test_real_lightning_trainer_runs_custom_amp_plugin(self):
        from lightning.pytorch import LightningModule, Trainer
        from train import trainer_precision_options

        class TinyModel(LightningModule):
            def __init__(self):
                super().__init__()
                self.layer = torch.nn.Linear(2, 1)

            def training_step(self, batch, batch_idx):
                x, y = batch
                return torch.nn.functional.mse_loss(self.layer(x).float(), y)

            def configure_optimizers(self):
                return torch.optim.AdamW(self.parameters(), lr=1e-3)

        loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(
            torch.ones(4, 2), torch.zeros(4, 1)), batch_size=2)
        with tempfile.TemporaryDirectory() as directory:
            from pathlib import Path
            options = dict(accelerator='cpu', logger=False, enable_checkpointing=False,
                           enable_progress_bar=False, enable_model_summary=False)
            original = Trainer(max_epochs=1, **options, **trainer_precision_options(32))
            original.fit(TinyModel(), loader)
            checkpoint = str(Path(directory) / 'last.ckpt')
            original.save_checkpoint(checkpoint)
            trainer = Trainer(max_epochs=2, **options,
                              callbacks=[VerifyResume(2, 1, directory)],
                              **trainer_precision_options('16-mixed', device='cpu'))
            model = TinyModel()
            trainer.fit(model, loader, ckpt_path=checkpoint)
            self.assertEqual(trainer.global_step, 4)
            self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))
            self.assertEqual(trainer.precision_plugin.scaler.get_scale(), 128)

    def test_resume_does_not_charge_old_session_time(self):
        from lightning.pytorch.callbacks import Timer
        old_state = {'time_elapsed': {'train': 22433.8}}
        stock = Timer(duration='00:09:00:00')
        stock.load_state_dict(old_state)
        self.assertGreater(stock.time_elapsed('train'), 22000)
        timer = SessionTimer(duration='00:09:00:00')
        timer.load_state_dict(old_state)
        self.assertEqual(timer.time_elapsed('train'), 0)

    def test_amp_outputs_keep_exponentials_finite_and_gradients(self):
        half = torch.tensor([-7.0], dtype=torch.float16, requires_grad=True)
        tree = float32_tree({'aux_outputs': [{'pred_log_sigma': half}],
                             'labels': torch.tensor([3]), 'geometry': torch.ones(1, dtype=torch.float64)})
        value = tree['aux_outputs'][0]['pred_log_sigma']
        self.assertEqual(value.dtype, torch.float32)
        self.assertEqual(tree['labels'].dtype, torch.int64)
        self.assertEqual(tree['geometry'].dtype, torch.float64)
        nll = .5 * .001 ** 2 * torch.exp(-2 * value)
        self.assertTrue(torch.isfinite(nll).all())
        nll.sum().backward()
        self.assertTrue(torch.isfinite(half.grad).all())

    def test_zero_workers_omit_worker_only_options(self):
        for workers in (0, 4):
            cfg = OmegaConf.create(dict(batch_size=2, num_workers=workers,
                                       persistent_workers=True, prefetch_factor=2))
            with patch('dataset.BaseDataset'), patch('torch.utils.data.DataLoader') as loader:
                build_dataset(cfg, 'train')
                options = loader.call_args.kwargs
                self.assertEqual('persistent_workers' in options, workers > 0)

    def test_resume_requires_exact_position_and_restored_optimizer(self):
        with tempfile.TemporaryDirectory() as directory:
            check = VerifyResume(55350, 3, directory)
            trainer = SimpleNamespace(global_step=0, current_epoch=0, optimizers=[], lr_scheduler_configs=[])
            with self.assertRaisesRegex(RuntimeError, 'position mismatch'):
                check.on_train_start(trainer, None)
            trainer.global_step, trainer.current_epoch = 55350, 3
            trainer.optimizers = [SimpleNamespace(state={1: {}})]
            check.on_train_start(trainer, None)


if __name__ == '__main__':
    unittest.main()
