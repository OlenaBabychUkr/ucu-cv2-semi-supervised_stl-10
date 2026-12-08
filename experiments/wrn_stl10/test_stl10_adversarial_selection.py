"""Dual checkpoint selection and reuse tests on CPU synthetic data."""
import ast
import gc
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset

import stl10_consistency as old
import stl10_adversarial_selection as e


class TinyModel(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.BatchNorm2d(4), nn.ReLU(),
                                    nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4, 10))

    def forward(self, x):
        return self.layers(x)


def dataset():
    x = (torch.rand(8, 3, 8, 8) - torch.tensor(e.MEAN)[None, :, None, None]) / torch.tensor(e.STD)[None, :, None, None]
    return TensorDataset(x, torch.arange(8))


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_clean_and_fgsm_choose_different_epochs_and_resume_exactly(self):
        cfg = e.Config(baseline_epochs=2, finetune_epochs=2, warmup_epochs=1, steps_per_epoch=1,
                       batch_size=2, workers=0, amp=False)
        ds = dataset()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            e.atomic_torch(root/'initial.pt', dict(model=TinyModel().state_dict()))
            args = dict(cfg=cfg, seed=0, labelled_ds=ds, val_ds=ds, device=torch.device('cpu'),
                        mode='adversarial', model_factory=TinyModel, initial_checkpoint=root/'initial.pt')
            with patch.object(e, 'evaluate', side_effect=[dict(acc=a, loss=1.0) for a in [.60, .59, .61]]), \
                 patch.object(e, 'evaluate_fgsm', side_effect=[.10, .30, .20]):
                result = e.train_stage(stage_dir=root/'full', **args)
            clean = e.load_checkpoint(root/'full/best.pt')
            robust = e.load_checkpoint(root/'full/best_fgsm.pt')
            self.assertEqual(clean['epoch'], 2)
            self.assertEqual(robust['epoch'], 1)
            self.assertEqual(robust['val_acc'], .59)
            self.assertEqual(robust['val_fgsm_acc'], .30)
            self.assertEqual(result['best_fgsm_epoch'], 1)
            self.assertEqual(result['epochs'], 2)
            with patch.object(e, 'evaluate', side_effect=[dict(acc=a, loss=1.0) for a in [.60, .59]]), \
                 patch.object(e, 'evaluate_fgsm', side_effect=[.10, .30]):
                e.train_stage(stage_dir=root/'resume', stop_after_epoch=1, **args)
            with patch.object(e, 'evaluate', return_value=dict(acc=.61, loss=1.0)), \
                 patch.object(e, 'evaluate_fgsm', return_value=.20):
                e.train_stage(stage_dir=root/'resume', **args)
            a, b = [e.load_checkpoint(root/stage/'last.pt') for stage in ['full', 'resume']]
            for section in ['model', 'best_model', 'best_fgsm_model']:
                for key in a[section]:
                    torch.testing.assert_close(a[section][key], b[section][key], rtol=0, atol=0)
            self.assertEqual(a['scheduler'], b['scheduler'])
            self.assertEqual(a['best_fgsm_epoch'], b['best_fgsm_epoch'])

    def test_fgsm_evaluation_does_not_update_weights_or_bn(self):
        model = TinyModel().train()
        before = {k: v.clone() for k, v in model.state_dict().items()}
        ds = dataset()
        score = e.evaluate_fgsm(model, torch.utils.data.DataLoader(ds, batch_size=4), torch.device('cpu'), 4/255)
        self.assertTrue(0 <= score <= 1)
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        for key, value in model.state_dict().items():
            torch.testing.assert_close(before[key], value, rtol=0, atol=0)

    def test_reuse_audit_pipeline_and_separate_test_caches(self):
        old_cfg = old.Config(method='adversarial', unlabeled_counts=(), labels_per_class=2,
                             val_per_class=1, baseline_epochs=1, finetune_epochs=2, warmup_epochs=1,
                             steps_per_epoch=1, batch_size=2, eval_batch_size=10, workers=0, amp=False)
        cfg = e.Config(**asdict(old_cfg))
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)
            paths = {}
            rng = np.random.default_rng(4)
            for split, n in [('train', 30), ('test', 20), ('unlabeled', 10)]:
                paths[split] = parent/f'{split}.bin'
                paths[split].write_bytes(rng.integers(0, 256, n*3*96*96, dtype=np.uint8).tobytes())
            labels, yt = np.repeat(np.arange(10), 3), np.repeat(np.arange(10), 2)
            with patch.object(old, 'prepare_data', return_value=(paths, labels, yt)), \
                 patch.object(old, 'make_model', side_effect=TinyModel):
                previous_root = old.create_experiment(old_cfg, parent)
                old.run_experiment(old_cfg, previous_root, parent, allow_cpu=True)
            hashes = {str(p): e.file_sha256(p) for p in previous_root.rglob('*') if p.is_file()}
            root = e.create_experiment(cfg, parent)
            e.reuse_supervised_stages(cfg, root, previous_root)
            with patch.object(e, 'prepare_data', return_value=(paths, labels, yt)), \
                 patch.object(e, 'make_model', side_effect=TinyModel):
                audit = e.audit_previous_validation(cfg, previous_root, parent, allow_cpu=True)
                self.assertEqual(len(audit), 4)
                self.assertEqual(audit[-1]['checkpoint'], 'last.pt')
                self.assertEqual(audit[-1]['epoch'], 2)
                pilot = e.run_experiment(cfg, root, parent, allow_cpu=True, stop_after_epoch=1)
                self.assertEqual([r['epochs'] for r in pilot], [1, 2, 1])
                self.assertFalse((root/'training_complete.json').exists())
                with self.assertRaisesRegex(RuntimeError, 'Complete all training'):
                    e.final_evaluation(cfg, root, parent)
                e.reuse_supervised_stages(cfg, root, previous_root)
                e.run_experiment(cfg, root, parent, allow_cpu=True)
                import matplotlib
                matplotlib.use('Agg')
                import matplotlib.pyplot as plt
                import pandas as pd
                nb = json.loads(Path('stl10_adversarial_selection_colab.ipynb').read_text(encoding='utf-8'))
                cell = next(''.join(c['source']) for c in nb['cells'] if 'def plot_selections():' in ''.join(c['source']))
                with patch.object(plt, 'show'):
                    exec(cell, dict(cfg=cfg, RUN_DIR=root, experiment=e, pd=pd))
                self.assertGreater((root/'selection_curves_seed_0.png').stat().st_size, 10000)
                plt.close('all')
                results = e.final_evaluation(cfg, root, parent)
                self.assertEqual(len(results), 4)
                self.assertEqual(results[-1]['checkpoint_selection'], 'fgsm_validation')
                self.assertEqual(len(list(root.rglob('test_metrics*.json'))), 4)
                self.assertTrue((root/'seed_0/adversarial_00000/test_predictions_fgsm_selected.npz').exists())
                with patch.object(e, 'make_model', side_effect=AssertionError('Use separate caches')):
                    self.assertEqual(e.final_evaluation(cfg, root, parent), results)
            self.assertEqual(hashes, {str(p): e.file_sha256(p) for p in previous_root.rglob('*') if p.is_file()})
            gc.collect()

    def test_notebook_cells_and_core(self):
        nb = json.loads(Path('stl10_adversarial_selection_colab.ipynb').read_text(encoding='utf-8'))
        core = Path('stl10_adversarial_selection.py').read_text(encoding='utf-8')
        embedded = 0
        for cell in nb['cells']:
            if cell['cell_type'] != 'code':
                continue
            self.assertEqual(cell['outputs'], [])
            s = ''.join(cell['source'])
            if s.startswith('%%writefile'):
                self.assertEqual(s.split('\n', 1)[1].rstrip(), core.rstrip())
                embedded += 1
            else:
                ast.parse('\n'.join(line for line in s.splitlines() if not line.startswith('%')))
        self.assertEqual(embedded, 1)


if __name__ == '__main__':
    unittest.main(verbosity=2)
