"""Algorithm and pipeline checks using synthetic data, CPU, and temporary folders."""
import copy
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

import stl10_consistency as e


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(3, 6, 3, padding=1), nn.BatchNorm2d(6), nn.ReLU(),
                                    nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(6, 10))

    def forward(self, x):
        return self.layers(x)


def normalized_random(n=4, size=8):
    mean = torch.tensor(e.MEAN).view(1, 3, 1, 1)
    std = torch.tensor(e.STD).view(1, 3, 1, 1)
    return (torch.rand(n, 3, size, size)-mean)/std


class ConsistencyChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_vat_bound_stop_gradient_bn_and_backward(self):
        e.seed_everything(7)
        model = TinyModel().train()
        before = {k: v.clone() for k, v in model.named_buffers()}
        loss, perturbation, target = e.vat_loss(model, normalized_random(), epsilon=1.5)
        self.assertTrue(torch.isfinite(loss))
        self.assertFalse(target.requires_grad)
        self.assertFalse(perturbation.requires_grad)
        torch.testing.assert_close(perturbation.flatten(1).norm(dim=1), torch.full((4,), 1.5))
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        self.assertTrue(model.training)
        for key, value in model.named_buffers():
            torch.testing.assert_close(value, before[key], rtol=0, atol=0)
        loss.backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in model.parameters()))

    def test_fgsm_pixel_bound_and_no_parameter_gradients(self):
        model = TinyModel().train()
        x, y = normalized_random(), torch.tensor([0, 1, 2, 3])
        before = {k: v.clone() for k, v in model.named_buffers()}
        adv = e.fgsm_examples(model, x, y, epsilon=4/255)
        mean = x.new_tensor(e.MEAN).view(1, 3, 1, 1)
        std = x.new_tensor(e.STD).view(1, 3, 1, 1)
        pixels = adv*std+mean
        self.assertLessEqual(((adv-x)*std).abs().max().item(), 4/255 + 1e-6)
        self.assertGreaterEqual(pixels.min().item(), -1e-6)
        self.assertLessEqual(pixels.max().item(), 1+1e-6)
        self.assertFalse(adv.requires_grad)
        self.assertTrue(model.training)
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        for key, value in model.named_buffers():
            torch.testing.assert_close(value, before[key], rtol=0, atol=0)
        zero = e.fgsm_examples(model, x, y, epsilon=0)
        torch.testing.assert_close(zero, x)

    def test_ict_same_mixing_coefficient_and_teacher_no_grad(self):
        x = torch.stack([torch.zeros(3, 8, 8), torch.ones(3, 8, 8)])
        targets = torch.tensor([[1., 0.], [0., 1.]], requires_grad=True)
        mixed, target = e.mix_inputs_targets(x, targets, 0.25, torch.tensor([1, 0]))
        torch.testing.assert_close(mixed[0], torch.full_like(x[0], 0.75))
        torch.testing.assert_close(target[0], torch.tensor([0.25, 0.75]))
        self.assertFalse(target.requires_grad)
        student = TinyModel()
        teacher = copy.deepcopy(student).requires_grad_(False).eval()
        loss, lam, probabilities = e.ict_loss(student, teacher, normalized_random(), 0.75)
        loss.backward()
        self.assertTrue(0 <= lam <= 1)
        torch.testing.assert_close(probabilities.sum(1), torch.ones(4))
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))
        self.assertTrue(any(p.grad is not None for p in student.parameters()))

    def test_ema_update_includes_buffers(self):
        student = TinyModel()
        teacher = copy.deepcopy(student).requires_grad_(False).eval()
        before = [p.clone() for p in teacher.parameters()]
        with torch.no_grad():
            for parameter in student.parameters():
                parameter.add_(1)
            student.layers[1].running_mean.add_(3)
        e.update_teacher(teacher, student, 0.9)
        for old, current in zip(before, teacher.parameters()):
            torch.testing.assert_close(current, old+0.1)
        torch.testing.assert_close(teacher.layers[1].running_mean, student.layers[1].running_mean)
        self.assertFalse(teacher.training)

    def test_real_backbone_vat_gradients(self):
        model = e.make_model(pretrained=False)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 1467610)
        with self.assertRaisesRegex(ValueError, 'from scratch'):
            e.make_model(pretrained=True)
        loss, _, _ = e.vat_loss(model, normalized_random(2, 96), epsilon=0.5)
        loss.backward()
        first_conv = next(m for m in model.modules() if isinstance(m, nn.Conv2d))
        self.assertTrue(torch.isfinite(first_conv.weight.grad).all())

    def test_resume_each_method_including_ema(self):
        cfg = e.Config(baseline_epochs=2, finetune_epochs=2, warmup_epochs=1, steps_per_epoch=2,
                       batch_size=4, unlabeled_batch_size=4, eval_batch_size=8, workers=0, amp=False,
                       threshold=0.0)
        e.seed_everything(6)
        ds = TensorDataset(normalized_random(12), torch.arange(12)%10)
        u = TensorDataset(normalized_random(12), torch.full((12,), -1))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = dict(cfg=cfg, seed=0, labelled_ds=ds, val_ds=ds, device=torch.device('cpu'), model_factory=TinyModel)
            e.train_stage(stage_dir=root/'baseline', **args)
            for mode in ('vat', 'ict', 'adversarial', 'fixmatch', 'combined'):
                u_data = (TensorDataset(u.tensors[0], u.tensors[0] * 0.5, torch.arange(12))
                          if mode in ('fixmatch', 'combined') else u if mode in ('vat', 'ict') else None)
                branch = dict(mode=mode, initial_checkpoint=root/'baseline'/'best.pt',
                              unlabeled_ds=u_data, **args)
                e.train_stage(stage_dir=root/f'{mode}_full', **branch)
                e.train_stage(stage_dir=root/f'{mode}_resume', stop_after_epoch=1, **branch)
                e.train_stage(stage_dir=root/f'{mode}_resume', **branch)
                a = e.load_checkpoint(root/f'{mode}_full'/'last.pt')
                b = e.load_checkpoint(root/f'{mode}_resume'/'last.pt')
                for key in a['model']:
                    torch.testing.assert_close(a['model'][key], b['model'][key], rtol=0, atol=0)
                self.assertEqual(a['scheduler'], b['scheduler'])
                self.assertEqual(a['successful_updates'], b['successful_updates'])
                self.assertAlmostEqual(a['history'][0]['lr_first'], cfg.finetune_lr * cfg.warmup_start_factor)
                self.assertAlmostEqual(a['history'][0]['lr_last'], cfg.finetune_lr)
                if mode in ('fixmatch', 'combined'):
                    self.assertEqual(a['history'][-1]['mask_ratio'], 1.0)
                    self.assertGreater(a['history'][-1]['loss_regularizer'], 0)
                if mode in ('ict', 'combined'):
                    for key in a['teacher']:
                        torch.testing.assert_close(a['teacher'][key], b['teacher'][key], rtol=0, atol=0)
                events = EventAccumulator(str(root/f'{mode}_full'/'tensorboard')).Reload()
                self.assertIn('metrics/loss_regularizer', events.Tags()['scalars'])
                # Raising the target after completion must match a longer run
                # chosen up front, including the ICT teacher and plateau state.
                longer = {**branch, 'cfg': replace(cfg, finetune_epochs=4)}
                e.train_stage(stage_dir=root/f'{mode}_full', **longer)
                e.train_stage(stage_dir=root/f'{mode}_long', **longer)
                a = e.load_checkpoint(root/f'{mode}_full'/'last.pt')
                b = e.load_checkpoint(root/f'{mode}_long'/'last.pt')
                for section in ['model', 'best_model'] + (['teacher'] if mode in ('ict', 'combined') else []):
                    for key in a[section]:
                        torch.testing.assert_close(a[section][key], b[section][key], rtol=0, atol=0)
                self.assertEqual(a['scheduler'], b['scheduler'])

    def test_four_independent_runs_reuse_baseline_control_and_plot(self):
        cfg = e.Config(labels_per_class=2, val_per_class=1, unlabeled_counts=(2, 4),
                       baseline_epochs=1, finetune_epochs=1, warmup_epochs=1, steps_per_epoch=1,
                       batch_size=2, unlabeled_batch_size=2, eval_batch_size=10, workers=0, amp=False)
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            paths = {}
            rng = np.random.default_rng(9)
            for split, n in [('train', 30), ('test', 20), ('unlabeled', 20)]:
                paths[split] = base/f'{split}.bin'
                paths[split].write_bytes(rng.integers(0, 256, n*3*96*96, dtype=np.uint8).tobytes())
            labels, test_labels = np.repeat(np.arange(10), 3), np.repeat(np.arange(10), 2)
            roots, shared_paths, mtimes = [], [], []
            with patch.object(e, 'prepare_data', return_value=(paths, labels, test_labels)), \
                 patch.object(e, 'make_model', side_effect=lambda **kwargs: TinyModel()):
                for method, length in [('vat', 5), ('ict', 4), ('adversarial', 3), ('fixmatch', 4)]:
                    current = replace(cfg, method=method, unlabeled_counts=() if method=='adversarial' else (2,4))
                    root = e.create_experiment(current, base)
                    roots.append(root)
                    with self.assertRaisesRegex(RuntimeError, 'Complete all training'):
                        e.final_evaluation(current, root, base)
                    self.assertEqual(len(e.run_experiment(current, root, base, allow_cpu=True)), length)
                    import matplotlib
                    matplotlib.use('Agg')
                    import matplotlib.pyplot as plt
                    import pandas as pd
                    name = 'stl10_fixmatch_warmup_colab.ipynb' if method == 'fixmatch' else f'stl10_{method}_colab.ipynb'
                    nb = json.loads(Path(name).read_text(encoding='utf-8'))
                    plot = next(''.join(c['source']) for c in nb['cells']
                                if 'def plot_dynamics():' in ''.join(c['source']))
                    with patch.object(plt, 'show'):
                        exec(plot, dict(cfg=current, RUN_DIR=root, experiment=e, pd=pd,
                                        display=lambda x: None))
                    self.assertGreater((root/'dynamics_seed_0.png').stat().st_size, 10000)
                    plt.close('all')
                    results = e.final_evaluation(current, root, base)
                    self.assertEqual(len(results), length + (1 if method == 'adversarial' else 0))
                    self.assertTrue(all(0 <= row['test_fgsm_acc'] <= 1 for row in results))
                    shared = Path(json.loads((root/'shared_baseline.json').read_text())['path'])
                    shared_paths.append(shared)
                    mtimes.append([(shared/'seed_0'/stage/'last.pt').stat().st_mtime_ns for stage in ['baseline','control_00001']])
                    with patch.object(e, 'make_model', side_effect=AssertionError('Cache should be used')):
                        self.assertEqual(e.final_evaluation(current, root, base), results)
                    with self.assertRaisesRegex(RuntimeError, 'Config/code changed'):
                        e.validate_experiment(replace(current, finetune_lr=1), root)
                    with self.assertRaisesRegex(RuntimeError, 'Test evaluation has started'):
                        e.create_experiment(replace(current, finetune_epochs=2), base)
            self.assertEqual(len(set(roots)), 4)
            self.assertEqual(len(set(shared_paths)), 1)
            self.assertEqual(mtimes[0], mtimes[1])
            self.assertEqual(mtimes[0], mtimes[2])
            self.assertEqual(mtimes[0], mtimes[3])
            a = json.loads((roots[0]/'seed_0'/'vat_00004'/'selection.json').read_text())['indices']
            b = json.loads((roots[1]/'seed_0'/'ict_00004'/'selection.json').read_text())['indices']
            self.assertEqual(a, b)
            gc.collect()

    def test_shared_control_extension_preserves_shorter_snapshot(self):
        cfg = e.Config(labels_per_class=2, val_per_class=1, unlabeled_counts=(4,),
                       baseline_epochs=1, finetune_epochs=1, warmup_epochs=1, steps_per_epoch=1,
                       batch_size=2, unlabeled_batch_size=2, eval_batch_size=10, workers=0, amp=False)
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            paths = {}
            for split, n in [('train', 30), ('test', 20), ('unlabeled', 10)]:
                paths[split] = base/f'{split}.bin'
                paths[split].write_bytes(bytes(n*3*96*96))
            labels, yt = np.repeat(np.arange(10), 3), np.repeat(np.arange(10), 2)
            with patch.object(e, 'prepare_data', return_value=(paths, labels, yt)), \
                 patch.object(e, 'make_model', side_effect=lambda **kwargs: TinyModel()):
                root = e.create_experiment(cfg, base)
                e.run_experiment(cfg, root, base, allow_cpu=True)
                shared = Path(json.loads((root/'shared_baseline.json').read_text())['path'])/'seed_0'
                old = (shared/'control_00001/last.pt').read_bytes()
                long_cfg = replace(cfg, finetune_epochs=3)
                self.assertEqual(root, e.create_experiment(long_cfg, base))
                with self.assertRaisesRegex(RuntimeError, 'new epoch target'):
                    e.final_evaluation(long_cfg, root, base)
                rows = e.run_experiment(long_cfg, root, base, allow_cpu=True)
                self.assertEqual([r['epochs'] for r in rows], [1, 3, 3, 3])
                self.assertEqual(old, (shared/'control_00001/last.pt').read_bytes())
                other = replace(cfg, method='ict')
                other_root = e.create_experiment(other, base)
                e.run_experiment(other, other_root, base, allow_cpu=True)
                self.assertEqual(e.load_checkpoint(other_root/'seed_0/control/last.pt')['epoch'], 1)
                self.assertEqual(old, (shared/'control_00001/last.pt').read_bytes())
                with self.assertRaisesRegex(ValueError, 'Do not reduce'):
                    e.create_experiment(cfg, base)
            gc.collect()

    def test_notebooks_use_same_embedded_core_and_parse(self):
        core = Path('stl10_consistency.py').read_text(encoding='utf-8')
        for name in ['stl10_vat_colab.ipynb', 'stl10_combined_colab.ipynb',
                     'stl10_fixmatch_warmup_colab.ipynb', 'stl10_ict_colab.ipynb', 'stl10_adversarial_colab.ipynb']:
            nb = json.loads(Path(name).read_text(encoding='utf-8'))
            embedded = 0
            for cell in nb['cells']:
                if cell['cell_type'] != 'code':
                    continue
                self.assertEqual(cell['outputs'], [])
                s = ''.join(cell['source'])
                if s.startswith('%%writefile'):
                    file = s.splitlines()[0].split('/')[-1]
                    expected = Path(file).read_text(encoding='utf-8')
                    self.assertEqual(s.split('\n', 1)[1].rstrip(), expected.rstrip())
                    ast.parse(s.split('\n', 1)[1])
                    embedded += 1
                else:
                    ast.parse('\n'.join(line for line in s.splitlines() if not line.startswith('%')))
            self.assertEqual(embedded, 2)

    def test_vat_batch_stats_ignore_running_stats_and_preserve_buffers(self):
        model = TinyModel().train()
        x = normalized_random()
        bn = model.layers[1]
        before = {k: v.clone() for k, v in model.named_buffers()}
        observed = []
        hook = bn.register_forward_pre_hook(lambda m, args: observed.append((m.training, m.track_running_stats)))
        _, _, target = e.vat_loss(model, x)
        hook.remove()
        self.assertEqual(observed, [(True, False)] * 3)
        self.assertTrue(model.training and bn.training and bn.track_running_stats)
        for k, v in model.named_buffers():
            torch.testing.assert_close(before[k], v, rtol=0, atol=0)
        with torch.no_grad():
            bn.running_mean.fill_(100)
            bn.running_var.fill_(0.001)
        _, _, other = e.vat_loss(model, x)
        torch.testing.assert_close(target, other, rtol=0, atol=0)

    def test_adversarial_clean_and_fgsm_selection_are_separate(self):
        cfg = e.Config(method='adversarial', unlabeled_counts=(), baseline_epochs=2,
                       finetune_epochs=2, warmup_epochs=1, steps_per_epoch=1, batch_size=2,
                       workers=0, amp=False)
        ds = TensorDataset(normalized_random(8), torch.arange(8))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            e.atomic_torch(root/'initial.pt', {'model': TinyModel().state_dict()})
            with patch.object(e, 'evaluate', side_effect=[dict(acc=a, loss=1.0) for a in [.6, .59, .61]]), \
                 patch.object(e, 'evaluate_fgsm', side_effect=[.1, .3, .2]):
                result = e.train_stage(cfg, 0, root/'branch', ds, ds, torch.device('cpu'),
                                       mode='adversarial', model_factory=TinyModel,
                                       initial_checkpoint=root/'initial.pt')
            self.assertEqual(result['best_epoch'], 2)
            self.assertEqual(result['best_fgsm_epoch'], 1)
            robust = e.load_checkpoint(root/'branch/best_fgsm.pt')
            self.assertEqual(robust['val_acc'], .59)
            self.assertEqual(robust['val_fgsm_acc'], .3)

    def test_ict_import_audit_teacher_diagnostics_and_pilot(self):
        cfg = e.Config(method='ict', labels_per_class=2, val_per_class=1, unlabeled_counts=(4,),
                       baseline_epochs=1, finetune_epochs=2, warmup_epochs=1, steps_per_epoch=1,
                       batch_size=2, unlabeled_batch_size=2, eval_batch_size=10, workers=0, amp=False)
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            paths = {}
            for split, n in [('train', 30), ('test', 20), ('unlabeled', 10)]:
                paths[split] = base/f'{split}.bin'
                paths[split].write_bytes(bytes(n*3*96*96))
            y, yt = np.repeat(np.arange(10), 3), np.repeat(np.arange(10), 2)
            with patch.object(e, 'prepare_data', return_value=(paths, y, yt)), \
                 patch.object(e, 'make_model', side_effect=lambda **kwargs: TinyModel()):
                previous = e.create_experiment(cfg, base/'previous')
                e.run_experiment(cfg, previous, base, allow_cpu=True)
                digest = {str(p): e.file_sha256(p) for p in previous.rglob('*') if p.is_file()}
                root = e.create_experiment(cfg, base/'new')
                e.reuse_supervised_stages(cfg, root, previous)
                audit = e.audit_previous_validation(cfg, previous, base, allow_cpu=True)
                self.assertEqual(len(audit), 5)
                self.assertEqual(audit[-1]['model'], 'EMA teacher')
                rows = e.run_experiment(cfg, root, base, allow_cpu=True, stop_after_epoch=1)
                self.assertEqual([r['epochs'] for r in rows], [1, 2, 1])
                self.assertFalse((root/'training_complete.json').exists())
                saved = e.load_checkpoint(root/'seed_0/ict_00004/last.pt')
                self.assertIsNotNone(saved['history'][0]['train_eval_acc'])
                self.assertIsNotNone(saved['history'][0]['teacher_val_acc'])
                stamp = (root/'seed_0/ict_00004/last.pt').stat().st_mtime_ns
                e.run_experiment(cfg, root, base, allow_cpu=True, stop_after_epoch=1)
                self.assertEqual(stamp, (root/'seed_0/ict_00004/last.pt').stat().st_mtime_ns)
                e.run_experiment(cfg, root, base, allow_cpu=True)
                # A second method must also import the same supervised stages
                # after the first method has already reconstructed best.pt.
                vat_cfg = replace(cfg, method='vat')
                vat_root = e.create_experiment(vat_cfg, base/'new')
                e.reuse_supervised_stages(vat_cfg, vat_root, previous)
                self.assertEqual(digest, {str(p): e.file_sha256(p) for p in previous.rglob('*') if p.is_file()})
            gc.collect()

    def test_plateau_reduces_lr_after_warmup(self):
        cfg = e.Config(baseline_epochs=5, finetune_epochs=5, warmup_epochs=2,
                       steps_per_epoch=2, batch_size=2, workers=0, amp=False,
                       plateau_patience=0, baseline_lr=0.01, min_lr=0.0025)
        ds = TensorDataset(normalized_random(8), torch.arange(8))
        with tempfile.TemporaryDirectory() as tmp, patch.object(e, 'evaluate', return_value=dict(acc=0.5, loss=1.0)):
            root = Path(tmp)
            e.train_stage(cfg, 0, root, ds, ds, torch.device('cpu'), model_factory=TinyModel)
            h = e.load_checkpoint(root/'last.pt')['history']
            self.assertAlmostEqual(h[0]['lr_first'], 0.001)
            self.assertAlmostEqual(h[1]['lr_last'], 0.01)
            self.assertAlmostEqual(h[2]['lr_first'], 0.01)
            self.assertAlmostEqual(h[3]['lr_first'], 0.005)
            self.assertAlmostEqual(h[4]['lr_first'], 0.0025)


if __name__ == '__main__':
    unittest.main(verbosity=2)
