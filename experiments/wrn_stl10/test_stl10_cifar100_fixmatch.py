"""Checks for pretrained loading, warm-up, exact resume, and budget extensions."""
import ast
import gc
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

import stl10_cifar100_fixmatch as e


class TinyClassifier(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.ReLU(),
                                    nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4, 10))

    def forward(self, x):
        return self.layers(x)


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def assert_states_equal(self, a, b):
        for section in ['model', 'best_model']:
            for key in a[section]:
                torch.testing.assert_close(a[section][key], b[section][key], rtol=0, atol=0)
        self.assertEqual(a['scheduler'], b['scheduler'])
        self.assertEqual(a['successful_updates'], b['successful_updates'])
        self.assertEqual(a['best_epoch'], b['best_epoch'])
        for ar, br in zip(a['history'], b['history']):
            self.assertEqual({k: v for k, v in ar.items() if k != 'seconds'},
                             {k: v for k, v in br.items() if k != 'seconds'})

    def test_official_pretrained_weights_and_96px_backward(self):
        weights = torch.hub.load_state_dict_from_url(
            e.PRETRAINED_URL, map_location='cpu', check_hash=True, weights_only=True)
        model = e.make_model(pretrained=True)
        torch.testing.assert_close(model.conv1.weight, weights['conv1.weight'])
        self.assertEqual(model.fc.out_features, 10)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 466906)
        logits = model(torch.randn(2, 3, 96, 96))
        self.assertEqual(tuple(logits.shape), (2, 10))
        nn.functional.cross_entropy(logits, torch.tensor([0, 9])).backward()
        self.assertTrue(torch.isfinite(model.conv1.weight.grad).all())
        self.assertGreater(model.conv1.weight.grad.abs().sum().item(), 0)

    def test_warmup_plateau_and_interrupted_resume(self):
        cfg = e.Config(baseline_epochs=5, finetune_epochs=5, warmup_epochs=2,
                       steps_per_epoch=2, batch_size=2, workers=0, amp=False,
                       plateau_patience=0, baseline_lr=0.01)
        self.assertEqual(e.warmup_lr(replace(cfg, warmup_epochs=1, steps_per_epoch=1), 0.01, 0), 0.01)
        dataset = TensorDataset(torch.randn(8, 3, 8, 8), torch.arange(8))
        common = dict(cfg=cfg, seed=3, labelled_ds=dataset, val_ds=dataset,
                      device=torch.device('cpu'), model_factory=TinyClassifier)
        with tempfile.TemporaryDirectory() as tmp, patch.object(e, 'evaluate', return_value=dict(acc=0.5, loss=1.0)):
            root = Path(tmp)
            e.train_stage(stage_dir=root / 'full', **common)
            e.train_stage(stage_dir=root / 'resume', stop_after_epoch=1, **common)
            e.train_stage(stage_dir=root / 'resume', **common)
            a = e.load_checkpoint(root / 'full' / 'last.pt')
            b = e.load_checkpoint(root / 'resume' / 'last.pt')
            self.assert_states_equal(a, b)
            h = a['history']
            self.assertAlmostEqual(h[0]['lr_first'], 0.001)
            self.assertAlmostEqual(h[1]['lr_last'], 0.01)
            self.assertAlmostEqual(h[2]['lr_first'], 0.01)
            self.assertAlmostEqual(h[3]['lr_first'], 0.005)
            self.assertAlmostEqual(h[4]['lr_first'], 0.0025)
            tags = EventAccumulator(str(root / 'full' / 'tensorboard')).Reload().Tags()['scalars']
            self.assertIn('optimizer/lr', tags)
            self.assertIn('val/epochs_since_best', tags)

    def test_online_mask_gradient(self):
        weak = torch.tensor([[12., 0.], [0., 0.]], requires_grad=True)
        strong = torch.tensor([[1., 0.], [0., 1.]], requires_grad=True)
        loss, mask, _, _ = e.fixmatch_loss(weak, strong, 0.95)
        loss.backward()
        self.assertEqual(mask.tolist(), [True, False])
        self.assertIsNone(weak.grad)
        self.assertEqual(strong.grad[1].abs().sum().item(), 0)
        self.assertGreater(strong.grad[0].abs().sum().item(), 0)

    def test_complete_pipeline_extension_and_test_seal(self):
        cfg = e.Config(labels_per_class=2, val_per_class=1, unlabeled_counts=(0, 10, 20),
                       baseline_epochs=2, finetune_epochs=2, warmup_epochs=1,
                       steps_per_epoch=1, batch_size=2, unlabeled_batch_size=2,
                       eval_batch_size=10, workers=0, amp=False, threshold=0.0)
        extended = replace(cfg, finetune_epochs=4)
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)
            root = e.create_experiment(cfg, parent / 'extended')
            paths = {}
            rng = np.random.default_rng(0)
            for split, n in [('train', 30), ('test', 20), ('unlabeled', 20)]:
                paths[split] = parent / f'{split}.bin'
                paths[split].write_bytes(rng.integers(0, 256, n * 3 * 96 * 96, dtype=np.uint8).tobytes())
            y, yt = np.repeat(np.arange(10), 3), np.repeat(np.arange(10), 2)
            with patch.object(e, 'prepare_data', return_value=(paths, y, yt)), \
                 patch.object(e, 'make_model', side_effect=TinyClassifier):
                rows = e.run_experiment(cfg, root, parent, allow_cpu=True)
                self.assertEqual(len(rows), 4)
                base_time = (root / 'seed_0/baseline/last.pt').stat().st_mtime_ns
                with self.assertRaisesRegex(RuntimeError, 'new epoch target'):
                    e.final_evaluation(extended, root, parent)
                self.assertEqual(e.create_experiment(extended, parent / 'extended'), root)
                rows = e.run_experiment(extended, root, parent, allow_cpu=True)
                self.assertEqual(base_time, (root / 'seed_0/baseline/last.pt').stat().st_mtime_ns)
                self.assertEqual([r['epochs'] for r in rows], [2, 4, 4, 4])
                full_root = e.create_experiment(extended, parent / 'full')
                e.run_experiment(extended, full_root, parent, allow_cpu=True)
                for name in ['baseline', 'fixmatch_00000', 'fixmatch_00010', 'fixmatch_00020']:
                    a = e.load_checkpoint(root / 'seed_0' / name / 'last.pt')
                    b = e.load_checkpoint(full_root / 'seed_0' / name / 'last.pt')
                    self.assert_states_equal(a, b)
                u = e.load_checkpoint(root / 'seed_0/fixmatch_00020/last.pt')
                self.assertGreater(u['history'][-1]['unsupervised_loss'], 0)
                self.assertEqual(u['history'][-1]['mask_ratio'], 1.0)
                import matplotlib
                matplotlib.use('Agg')
                import matplotlib.pyplot as plt
                import pandas as pd
                nb = json.loads(Path('stl10_cifar100_fixmatch_colab.ipynb').read_text(encoding='utf-8'))
                plot_cell = next(''.join(c['source']) for c in nb['cells']
                                 if ''.join(c['source']).startswith('def plot_dynamics():'))
                with patch.object(plt, 'show'):
                    exec(plot_cell, dict(cfg=extended, RUN_DIR=root, experiment=e,
                                         pd=pd, plt=plt, display=lambda x: None))
                self.assertGreater((root / 'dynamics_seed_0.png').stat().st_size, 10000)
                plt.close('all')
                results = e.final_evaluation(extended, root, parent)
                with patch.object(e, 'make_model', side_effect=AssertionError('Use test cache')):
                    cached = e.final_evaluation(extended, root, parent)
                self.assertEqual(results, cached)
                self.assertEqual(results[1]['gain_vs_control_pp'], 0.0)
                with self.assertRaisesRegex(RuntimeError, 'Test evaluation has started'):
                    e.create_experiment(replace(extended, finetune_epochs=6), parent / 'extended')
                with self.assertRaisesRegex(ValueError, 'Do not reduce'):
                    e.create_experiment(cfg, parent / 'extended')
                with self.assertRaisesRegex(RuntimeError, 'Config or code changed'):
                    e.validate_experiment(replace(extended, baseline_epochs=3), root)
            gc.collect()  # Release mocked memmap datasets before Windows directory cleanup.

    def test_notebook_embedded_source_and_python_cells(self):
        nb = json.loads(Path('stl10_cifar100_fixmatch_colab.ipynb').read_text(encoding='utf-8'))
        core = Path('stl10_cifar100_fixmatch.py').read_text(encoding='utf-8')
        found = False
        for cell in nb['cells']:
            if cell['cell_type'] != 'code':
                continue
            s = ''.join(cell['source'])
            self.assertEqual(cell['outputs'], [])
            if s.startswith('%%writefile'):
                self.assertEqual(s.split('\n', 1)[1].rstrip(), core.rstrip())
                found = True
            else:
                ast.parse('\n'.join(line for line in s.splitlines() if not line.startswith('%')))
        self.assertTrue(found)


if __name__ == '__main__':
    unittest.main(verbosity=2)
