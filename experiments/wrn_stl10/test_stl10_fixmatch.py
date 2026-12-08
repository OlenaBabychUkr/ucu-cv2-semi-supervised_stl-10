"""CPU checks without downloading STL10 or touching Google Drive."""
import tempfile
import unittest
import gc
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

import stl10_fixmatch as experiment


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

    def test_random_pools_exact_nested_reproducible(self):
        cfg = experiment.Config()
        pools = experiment.select_unlabeled_pools(100000, cfg.unlabeled_counts, 0)
        previous = set()
        for n, selected in pools.items():
            self.assertEqual(len(selected), n)
            self.assertTrue(previous <= set(selected))
            previous = set(selected)
        repeat = experiment.select_unlabeled_pools(100000, cfg.unlabeled_counts, 0)
        np.testing.assert_array_equal(pools[2500], repeat[2500])
        with self.assertRaises(ValueError):
            experiment.select_unlabeled_pools(100, [0, 150], 0)

    def test_fixmatch_mask_stop_gradient_and_online_targets(self):
        weak = torch.tensor([[10., 0.], [0., 0.]], requires_grad=True)
        strong = torch.tensor([[0., 2.], [1., 0.]], requires_grad=True)
        loss, mask, confidence, targets = experiment.fixmatch_loss(weak, strong, 0.95)
        self.assertEqual(mask.tolist(), [True, False])
        expected = nn.functional.cross_entropy(strong[:1], torch.tensor([0])) / 2
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertIsNone(weak.grad)
        self.assertFalse(confidence.requires_grad)
        self.assertGreater(strong.grad[0].abs().sum().item(), 0)
        self.assertEqual(strong.grad[1].abs().sum().item(), 0)
        changed = torch.tensor([[0., 10.], [0., 0.]])
        _, _, _, new_targets = experiment.fixmatch_loss(changed, strong.detach(), 0.95)
        self.assertNotEqual(targets[0].item(), new_targets[0].item())
        zero, mask, _, _ = experiment.fixmatch_loss(torch.zeros(2, 2), strong, 0.95)
        self.assertEqual(zero.item(), 0)
        self.assertFalse(mask.any())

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

    def test_weak_and_strong_views_of_same_image(self):
        reference = np.random.default_rng(8).integers(0, 256, (96, 96, 3), dtype=np.uint8)
        encoded = b''.join(reference[:, :, c].tobytes(order='F') for c in range(3))
        weak_tf, _ = experiment.make_transforms()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'images.bin'
            path.write_bytes(encoded)
            ds = experiment.UnlabeledViews(path, [0], weak_tf, experiment.strong_transform())
            weak, strong, position = ds[0]
            self.assertEqual(position, 0)
            self.assertEqual(tuple(weak.shape), (3, 96, 96))
            self.assertEqual(tuple(strong.shape), tuple(weak.shape))
            self.assertFalse(torch.equal(weak, strong))
            self.assertEqual(ds.targets.tolist(), [-1])
            del ds

    def test_checkpoint_resume_and_pseudo_branch(self):
        cfg = experiment.Config(baseline_epochs=2, finetune_epochs=2, steps_per_epoch=2,
                                batch_size=4, unlabeled_batch_size=4, eval_batch_size=8,
                                workers=0, amp=False, threshold=0.0)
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
            views = TensorDataset(dataset.tensors[0], dataset.tensors[0] * 0.5, torch.arange(12))
            branch = dict(initial_checkpoint=root / 'resumed' / 'best.pt', unlabeled_ds=views, **common)
            experiment.train_stage(stage_dir=root / 'with_pseudo', **branch)
            experiment.train_stage(stage_dir=root / 'fixmatch_resumed', stop_after_epoch=1, **branch)
            experiment.train_stage(stage_dir=root / 'fixmatch_resumed', **branch)
            continuous = experiment.load_checkpoint(root / 'with_pseudo' / 'last.pt')
            resumed_u = experiment.load_checkpoint(root / 'fixmatch_resumed' / 'last.pt')
            for key in continuous['model']:
                torch.testing.assert_close(continuous['model'][key], resumed_u['model'][key], rtol=0, atol=0)
            event = EventAccumulator(str(root / 'with_pseudo' / 'tensorboard')).Reload()
            self.assertIn('val/accuracy', event.Tags()['scalars'])
            self.assertGreater(event.Scalars('train/loss_unsupervised')[-1].value, 0)
            self.assertEqual(event.Scalars('unlabeled/mask_ratio')[-1].value, 1.0)
            self.assertLessEqual(event.Scalars('unlabeled/accepted_unique')[-1].value, 12)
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
        cfg = experiment.Config(unlabeled_counts=(0,), workers=0, eval_batch_size=10)
        with tempfile.TemporaryDirectory() as tmp:
            root = experiment.create_experiment(cfg, tmp)
            experiment.atomic_json(root / 'training_complete.json', {'stages': 2})
            path = root / 'tiny_test.bin'
            path.write_bytes(bytes(20 * 3 * 96 * 96))
            labels = np.tile(np.arange(10), 2)
            model = experiment.WideResNet()
            records = []
            for stage, dirname in [('baseline', 'baseline'), ('finetune', 'fixmatch_00000')]:
                directory = root / 'seed_0' / dirname
                directory.mkdir(parents=True)
                experiment.atomic_torch(directory / 'best.pt', {'model': model.state_dict()})
                records.append(dict(seed=0, n_unlabeled=0, stage=stage, best_epoch=1))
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

    def test_complete_experiment_on_small_binary_dataset(self):
        cfg = experiment.Config(labels_per_class=2, val_per_class=1, unlabeled_counts=(0, 10, 20),
                                baseline_epochs=1, finetune_epochs=1, steps_per_epoch=1,
                                batch_size=2, unlabeled_batch_size=2, eval_batch_size=10,
                                workers=0, amp=False, threshold=0.0)
        with tempfile.TemporaryDirectory() as tmp:
            root = experiment.create_experiment(cfg, tmp)
            paths = {}
            rng = np.random.default_rng(0)
            for split, n in [('train', 30), ('test', 20), ('unlabeled', 20)]:
                paths[split] = root / f'{split}.bin'
                paths[split].write_bytes(rng.integers(0, 256, n * 3 * 96 * 96, dtype=np.uint8).tobytes())
            y, yt = np.repeat(np.arange(10), 3), np.repeat(np.arange(10), 2)
            real_train_stage = experiment.train_stage
            def small_stage(*args, **kwargs):
                return real_train_stage(*args, model_factory=TinyClassifier, **kwargs)
            with patch.object(experiment, 'prepare_data', return_value=(paths, y, yt)), \
                 patch.object(experiment, 'train_stage', side_effect=small_stage), \
                 patch.object(experiment, 'WideResNet', TinyClassifier):
                validation = experiment.run_experiment(cfg, root, root, allow_cpu=True)
                results = experiment.final_evaluation(cfg, root, root)
            self.assertEqual(len(validation), 4)
            self.assertEqual(len(results), 4)
            self.assertTrue((root / 'training_complete.json').exists())
            self.assertTrue((root / 'seed_0' / 'fixmatch_00020' / 'selection.json').exists())
            self.assertFalse(list(root.rglob('teacher_predictions.npz')))
            # Mock call histories retain datasets/memmaps until cycle collection.
            # Release them before Windows attempts to remove the temporary files.
            gc.collect()


if __name__ == '__main__':
    unittest.main(verbosity=2)
