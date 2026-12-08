"""CPU checks without downloading STL10 or touching Google Drive."""
import tempfile
import unittest
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

import stl10_pseudolabels as experiment


class TinyClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.ReLU(),
                                    nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4, 10))

    def forward(self, x):
        return self.layers(x)


class ExperimentChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_wrn_real_forward_backward(self):
        model = experiment.WideResNet()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 1_467_610)
        logits = model(torch.randn(2, 3, 96, 96))
        self.assertEqual(tuple(logits.shape), (2, 10))
        loss = nn.functional.cross_entropy(logits, torch.tensor([1, 7]))
        loss.backward()
        self.assertTrue(torch.isfinite(model.stem.weight.grad).all())

    def test_splits_do_not_leak_validation(self):
        cfg = experiment.Config()
        y = np.repeat(np.arange(10), 500)
        split = experiment.make_split(y, cfg, 0)
        self.assertEqual(len(split['val']), 1000)
        self.assertEqual(len(split['labelled']), 400)
        self.assertFalse(set(split['labelled']) & set(split['val']))
        np.testing.assert_array_equal(np.bincount(y[split['labelled']]), np.full(10, 40))
        other = experiment.make_split(y, cfg, 1)
        self.assertEqual(split['val'], other['val'])
        self.assertNotEqual(split['labelled'], other['labelled'])

    def test_selection_exact_nested_balanced_and_not_enough(self):
        pseudo = np.repeat(np.arange(10), 300)
        confidence = np.random.default_rng(1).random(len(pseudo)).astype(np.float32)
        previous = set()
        for n in experiment.Config().pseudo_counts:
            selected = experiment.select_pseudo(pseudo, confidence, n)
            self.assertEqual(len(selected), n)
            self.assertTrue(previous <= set(selected))
            np.testing.assert_array_equal(np.bincount(pseudo[selected], minlength=10), np.full(10, n // 10))
            previous = set(selected)
        with self.assertRaisesRegex(ValueError, 'only'):
            experiment.select_pseudo(np.zeros(100, dtype=int), np.ones(100), 10)

    def test_binary_reader_orientation(self):
        reference = np.random.default_rng(0).integers(0, 256, (96, 96, 3), dtype=np.uint8)
        encoded = b''.join(reference[:, :, c].tobytes(order='F') for c in range(3))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'images.bin'
            path.write_bytes(encoded)
            ds = experiment.BinaryImages(path, [0], [7], experiment.transforms.ToTensor())
            image, label = ds[0]
            np.testing.assert_allclose(image.permute(1, 2, 0).numpy(), reference / 255, atol=1e-7)
            self.assertEqual(label, 7)
            del ds

    def test_checkpoint_resume_and_pseudo_branch(self):
        cfg = experiment.Config(baseline_epochs=2, finetune_epochs=2, steps_per_epoch=2,
                                batch_size=4, pseudo_batch_size=4, eval_batch_size=8,
                                workers=0, amp=False)
        experiment.seed_everything(9)
        dataset = TensorDataset(torch.randn(12, 3, 8, 8), torch.arange(12) % 10)
        device = torch.device('cpu')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            common = dict(cfg=cfg, seed=2, labelled_ds=dataset, val_ds=dataset,
                          device=device, model_factory=TinyClassifier)
            experiment.train_stage(stage_dir=root / 'continuous', **common)
            experiment.train_stage(stage_dir=root / 'resumed', stop_after_epoch=1, **common)
            resumed = experiment.train_stage(stage_dir=root / 'resumed', **common)
            self.assertEqual(resumed['epochs'], 2)
            full = experiment.load_checkpoint(root / 'continuous' / 'last.pt')
            split = experiment.load_checkpoint(root / 'resumed' / 'last.pt')
            for key in full['model']:
                torch.testing.assert_close(full['model'][key], split['model'][key], rtol=0, atol=0)
            self.assertEqual(full['scheduler'], split['scheduler'])
            # A completed run is reused, including its original logged history.
            before = (root / 'resumed' / 'last.pt').stat().st_mtime_ns
            experiment.train_stage(stage_dir=root / 'resumed', **common)
            self.assertEqual(before, (root / 'resumed' / 'last.pt').stat().st_mtime_ns)
            experiment.train_stage(stage_dir=root / 'with_pseudo',
                                   initial_checkpoint=root / 'resumed' / 'best.pt',
                                   pseudo_ds=dataset, **common)
            event = EventAccumulator(str(root / 'with_pseudo' / 'tensorboard')).Reload()
            self.assertIn('val/accuracy', event.Tags()['scalars'])
            self.assertGreater(event.Scalars('train/loss_pseudo')[-1].value, 0)
            self.assertTrue((root / 'with_pseudo' / 'history.csv').exists())
            with self.assertRaisesRegex(RuntimeError, 'Finish all training'):
                experiment.final_evaluation(cfg, root, root / 'no_dataset')

    def test_configuration_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = experiment.Config()
            root = experiment.create_experiment(cfg, tmp)
            experiment.validate_experiment(cfg, root)
            with self.assertRaisesRegex(RuntimeError, 'Config or code changed'):
                experiment.validate_experiment(replace(cfg, finetune_lr=0.1), root)
            self.assertTrue((root / 'journal.md').exists())

    def test_final_evaluation_and_cached_metrics(self):
        cfg = experiment.Config(pseudo_counts=(0,), workers=0, eval_batch_size=10)
        with tempfile.TemporaryDirectory() as tmp:
            root = experiment.create_experiment(cfg, tmp)
            experiment.atomic_json(root / 'training_complete.json', {'stages': 2})
            path = root / 'tiny_test.bin'
            path.write_bytes(bytes(20 * 3 * 96 * 96))
            labels = np.tile(np.arange(10), 2)
            model = experiment.WideResNet()
            records = []
            for stage, dirname in [('baseline', 'baseline'), ('finetune', 'pseudo_00000')]:
                directory = root / 'seed_0' / dirname
                directory.mkdir(parents=True)
                experiment.atomic_torch(directory / 'best.pt', {'model': model.state_dict()})
                records.append(dict(seed=0, n_pseudo=0, stage=stage, best_epoch=1))
            experiment.save_csv(root / 'validation_summary.csv', records)
            with patch.object(experiment, 'prepare_data', return_value=({'test': path}, labels, labels)):
                results = experiment.final_evaluation(cfg, root, root)
                with patch.object(experiment, 'WideResNet', side_effect=AssertionError('Must use cache')):
                    cached = experiment.final_evaluation(cfg, root, root)
            self.assertEqual(results, cached)
            self.assertEqual(results[1]['gain_vs_control_pp'], 0)
            self.assertEqual(results[1]['gain_vs_baseline_pp'], 0)
            self.assertTrue((root / 'seed_0' / 'baseline' / 'test_predictions.npz').exists())
            self.assertEqual(len(list(root.glob('seed_0/*/test_metrics.json'))), 2)


if __name__ == '__main__':
    unittest.main(verbosity=2)
