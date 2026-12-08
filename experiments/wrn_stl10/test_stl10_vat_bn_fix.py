"""Check corrected BN behavior and safe reuse of the user's supervised stages."""
import ast
import copy
import gc
import json
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset

import stl10_consistency as previous
import stl10_vat_bn_fix as e


class TinyModel(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(3, 6, 3, padding=1), nn.BatchNorm2d(6),
                                    nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(6, 10))

    def forward(self, x):
        return self.layers(x)


def inputs(n=4, size=8):
    return (torch.rand(n, 3, size, size) - torch.tensor(e.MEAN)[None, :, None, None]) / torch.tensor(e.STD)[None, :, None, None]


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_vat_uses_batch_statistics_restores_flags_and_preserves_buffers(self):
        model = TinyModel().train()
        bn = model.layers[1]
        buffers = {key: value.clone() for key, value in model.named_buffers()}
        seen = []
        hook = bn.register_forward_pre_hook(lambda m, x: seen.append((m.training, m.track_running_stats)))
        x = inputs()
        loss, perturbation, target = e.vat_loss(model, x, epsilon=0.5)
        hook.remove()
        self.assertEqual(seen, [(True, False)] * 3)
        self.assertTrue(model.training and bn.training and bn.track_running_stats)
        for key, value in model.named_buffers():
            torch.testing.assert_close(value, buffers[key], rtol=0, atol=0)
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        self.assertFalse(target.requires_grad or perturbation.requires_grad)
        torch.testing.assert_close(perturbation.flatten(1).norm(dim=1), torch.full((4,), 0.5))
        loss.backward()
        self.assertGreater(model.layers[0].weight.grad.abs().sum().item(), 0)
        with torch.no_grad():
            bn.running_mean.fill_(100)
            bn.running_var.fill_(0.001)
        _, _, changed_target = e.vat_loss(model, x)
        torch.testing.assert_close(target, changed_target, rtol=0, atol=0)
        # Exceptions must restore mixed train/eval flags and tracking too.
        model.eval()
        bn.track_running_stats = False
        with self.assertRaisesRegex(RuntimeError, 'intentional'):
            with e.vat_batch_statistics(model):
                raise RuntimeError('intentional')
        self.assertFalse(model.training or bn.training or bn.track_running_stats)

    def test_real_wrn_vat_forward_backward_and_no_running_updates(self):
        model = e.WideResNet().train()
        before = {k: v.clone() for k, v in model.named_buffers()}
        loss, _, _ = e.vat_loss(model, inputs(2, 96))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(model.stem.weight.grad).all())
        self.assertGreater(model.stem.weight.grad.abs().sum().item(), 0)
        for k, v in model.named_buffers():
            torch.testing.assert_close(before[k], v, rtol=0, atol=0)

    def test_interrupted_resume_matches_continuous_training(self):
        cfg = e.Config(baseline_epochs=3, finetune_epochs=3, warmup_epochs=1,
                       steps_per_epoch=2, batch_size=4, unlabeled_batch_size=4,
                       eval_batch_size=8, workers=0, amp=False)
        ds = TensorDataset(inputs(12), torch.arange(12) % 10)
        u = TensorDataset(inputs(12), torch.full((12,), -1))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            common = dict(cfg=cfg, seed=0, labelled_ds=ds, val_ds=ds, device=torch.device('cpu'), model_factory=TinyModel)
            e.train_stage(stage_dir=root/'base', **common)
            branch = dict(**common, mode='vat', initial_checkpoint=root/'base/best.pt', unlabeled_ds=u, train_eval_ds=ds)
            e.train_stage(stage_dir=root/'full', **branch)
            e.train_stage(stage_dir=root/'resume', stop_after_epoch=1, **branch)
            stamp = (root/'resume/last.pt').stat().st_mtime_ns
            e.train_stage(stage_dir=root/'resume', stop_after_epoch=1, **branch)
            self.assertEqual(stamp, (root/'resume/last.pt').stat().st_mtime_ns)
            e.train_stage(stage_dir=root/'resume', **branch)
            a, b = [e.load_checkpoint(root/stage/'last.pt') for stage in ['full', 'resume']]
            for k in a['model']:
                torch.testing.assert_close(a['model'][k], b['model'][k], rtol=0, atol=0)
            self.assertEqual(a['scheduler'], b['scheduler'])
            self.assertIsNotNone(a['history'][-1]['train_eval_acc'])

    def test_import_pilot_resume_diagnostics_and_old_run_unchanged(self):
        old_cfg = previous.Config(labels_per_class=2, val_per_class=1, unlabeled_counts=(4,),
                                  baseline_epochs=2, finetune_epochs=3, warmup_epochs=1,
                                  steps_per_epoch=1, batch_size=2, unlabeled_batch_size=2,
                                  eval_batch_size=10, workers=0, amp=False, evaluate_fgsm=False)
        cfg = e.Config(**asdict(old_cfg))
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)
            paths = {}
            rng = np.random.default_rng(4)
            for split, n in [('train', 30), ('test', 20), ('unlabeled', 10)]:
                paths[split] = parent/f'{split}.bin'
                paths[split].write_bytes(rng.integers(0, 256, n*3*96*96, dtype=np.uint8).tobytes())
            labels, yt = np.repeat(np.arange(10), 3), np.repeat(np.arange(10), 2)
            with patch.object(previous, 'prepare_data', return_value=(paths, labels, yt)), \
                 patch.object(previous, 'make_model', side_effect=TinyModel):
                old_root = previous.create_experiment(old_cfg, parent)
                previous.run_experiment(old_cfg, old_root, parent, allow_cpu=True)
            hashes = {str(p): e.file_sha256(p) for p in old_root.rglob('*') if p.is_file()}
            root = e.create_experiment(cfg, parent)
            e.reuse_supervised_stages(cfg, root, old_root)
            self.assertFalse(list(root.glob('seed_*/vat_*/last.pt')))
            shared = Path(json.loads((root/'shared_baseline.json').read_text())['path'])
            base_hash = e.file_sha256(shared/'seed_0/baseline/last.pt')
            with patch.object(e, 'prepare_data', return_value=(paths, labels, yt)), \
                 patch.object(e, 'make_model', side_effect=TinyModel):
                pilot = e.run_experiment(cfg, root, parent, allow_cpu=True, stop_after_epoch=1)
                self.assertEqual([r['epochs'] for r in pilot], [2, 3, 1, 1])
                self.assertFalse((root/'training_complete.json').exists())
                with self.assertRaisesRegex(RuntimeError, 'Complete all training'):
                    e.final_evaluation(cfg, root, parent)
                e.reuse_supervised_stages(cfg, root, old_root)
                complete = e.run_experiment(cfg, root, parent, allow_cpu=True)
                self.assertEqual([r['epochs'] for r in complete], [2, 3, 3, 3])
                self.assertEqual(base_hash, e.file_sha256(shared/'seed_0/baseline/last.pt'))
                import matplotlib
                matplotlib.use('Agg')
                import matplotlib.pyplot as plt
                import pandas as pd
                nb = json.loads(Path('stl10_vat_bn_fix_colab.ipynb').read_text(encoding='utf-8'))
                cell = next(''.join(c['source']) for c in nb['cells'] if 'def show_vat_diagnostics():' in ''.join(c['source']))
                with patch.object(plt, 'show'):
                    exec(cell, dict(cfg=cfg, RUN_DIR=root, PREVIOUS_RUN=old_root,
                                    experiment=e, pd=pd, display=lambda x: None))
                self.assertGreater((root/'bn_diagnostics_seed_0.png').stat().st_size, 10000)
                plt.close('all')
                results = e.final_evaluation(cfg, root, parent)
                self.assertEqual(len(results), 4)
            self.assertEqual(hashes, {str(p): e.file_sha256(p) for p in old_root.rglob('*') if p.is_file()})
            wrong_cfg = replace(cfg, baseline_lr=0.01)
            wrong_root = e.create_experiment(wrong_cfg, parent)
            with self.assertRaisesRegex(ValueError, 'settings differ'):
                e.reuse_supervised_stages(wrong_cfg, wrong_root, old_root)
            gc.collect()

    def test_notebook_is_standalone_and_matches_core(self):
        nb = json.loads(Path('stl10_vat_bn_fix_colab.ipynb').read_text(encoding='utf-8'))
        core = Path('stl10_vat_bn_fix.py').read_text(encoding='utf-8')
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
