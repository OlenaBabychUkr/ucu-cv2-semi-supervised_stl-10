"""Synthetic checks only; these are not results on the real STL10 dataset."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import TensorDataset

import stl10_consistency as e
import stl10_error_analysis as a
from test_stl10_consistency import TinyModel, normalized_random


class AnalysisChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def tearDown(self):
        plt.close('all')

    def test_selection_uses_validation_not_test_or_best_seed(self):
        rows = [dict(seed=0, stage='baseline', checkpoint='baseline/best.pt', best_val_acc=.6, test_acc=.9),
                dict(seed=0, stage='combined', checkpoint='combined/best.pt', best_val_acc=.7, test_acc=.1),
                dict(seed=1, stage='combined', checkpoint='combined/best.pt', best_val_acc=.99, test_acc=.99),
                dict(seed=0, stage='adversarial', checkpoint='adversarial/best_fgsm.pt', best_val_acc=.9)]
        self.assertEqual(a.choose_checkpoint(rows, seed=0)['stage'], 'combined')
        cm = a.confusion_matrix([0, 0, 1, 2], [0, 1, 2, 2], n_classes=3)
        np.testing.assert_array_equal(cm, [[1, 1, 0], [0, 0, 1], [0, 0, 1]])

    def test_combined_loss_decomposition_and_gradients(self):
        cfg = e.Config(method='combined', unlabeled_counts=(4,), baseline_epochs=1, finetune_epochs=1,
                       warmup_epochs=0, steps_per_epoch=1, batch_size=4, unlabeled_batch_size=4,
                       eval_batch_size=4, workers=0, amp=False, threshold=0)
        cfg.validate()
        ds = TensorDataset(normalized_random(8), torch.arange(8)%10)
        u = TensorDataset(normalized_random(8), normalized_random(8), torch.arange(8))
        seen = {}

        def inspect_loss(name, function):
            def wrapper(*args, **kwargs):
                result = function(*args, **kwargs)
                def record(grad):
                    seen[name] = float(grad)
                result[0].register_hook(record)
                return result
            return wrapper

        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(e, 'fixmatch_loss', side_effect=inspect_loss('fm', e.fixmatch_loss)), \
             patch.object(e, 'vat_loss', side_effect=inspect_loss('vat', e.vat_loss)), \
             patch.object(e, 'ict_loss', side_effect=inspect_loss('ict', e.ict_loss)):
            root = Path(tmp)
            args = dict(cfg=cfg, seed=3, labelled_ds=ds, val_ds=ds, device=torch.device('cpu'), model_factory=TinyModel)
            e.train_stage(stage_dir=root/'baseline', **args)
            e.train_stage(stage_dir=root/'joint', mode='combined', initial_checkpoint=root/'baseline/best.pt',
                          unlabeled_ds=u, **args)
            checkpoint = e.load_checkpoint(root/'joint/last.pt')
            row = checkpoint['history'][0]
            self.assertEqual(checkpoint['successful_updates'], 1)
            self.assertIsNotNone(checkpoint['teacher'])
            weights = dict(fixmatch=cfg.lambda_u, vat=cfg.vat_weight, ict=e.ict_coefficient(cfg, 1),
                           adversarial=cfg.adversarial_weight)
            for name, weight in weights.items():
                self.assertAlmostEqual(row[f'loss_{name}_weighted'], weight*row[f'loss_{name}'], places=5)
                self.assertTrue(np.isfinite(row[f'loss_{name}']))
            self.assertGreater(row['loss_adversarial'], 0)
            self.assertAlmostEqual(row['loss_total'], row['loss_clean_weighted'] +
                                   sum(row[f'loss_{name}_weighted'] for name in weights), places=5)
            self.assertEqual(seen['fm'], cfg.lambda_u)
            self.assertEqual(seen['vat'], cfg.vat_weight)
            self.assertAlmostEqual(seen['ict'], e.ict_coefficient(cfg, 1), places=6)
            self.assertEqual(row['mask_ratio'], 1)

    def test_gradcam_real_wrn_preserves_model_and_hooks(self):
        model = e.make_model().train()
        state = copy.deepcopy(model.state_dict())
        hooks = len(model.blocks[-1].conv2._forward_hooks)
        cam = a.gradcam(model, normalized_random(1, size=32), 3)
        self.assertEqual(cam.shape, (1, 32, 32))
        self.assertTrue(np.isfinite(cam).all())
        self.assertTrue(((cam >= 0) & (cam <= 1)).all())
        self.assertTrue(model.training)
        self.assertEqual(hooks, len(model.blocks[-1].conv2._forward_hooks))
        for k, v in model.state_dict().items():
            torch.testing.assert_close(v, state[k], rtol=0, atol=0)
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        with self.assertRaises(IndexError):
            a.gradcam(model, normalized_random(1, size=32), 100)
        self.assertEqual(hooks, len(model.blocks[-1].conv2._forward_hooks))
        self.assertTrue(model.training)

    def test_full_pipeline_taxonomy_persistence_and_completion(self):
        cfg = e.Config(method='combined', labels_per_class=2, val_per_class=1, unlabeled_counts=(4,),
                       baseline_epochs=1, finetune_epochs=1, warmup_epochs=1, steps_per_epoch=1,
                       batch_size=2, unlabeled_batch_size=2, eval_batch_size=10, workers=0, amp=False,
                       evaluate_fgsm=False)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rng = np.random.default_rng(34)
            paths = {}
            for split, n in [('train', 30), ('unlabeled', 10), ('test', 80)]:
                paths[split] = root/f'{split}.bin'
                paths[split].write_bytes(rng.integers(0, 256, n*3*96*96, dtype=np.uint8).tobytes())
            labels, y_test = np.repeat(np.arange(10), 3), np.repeat(np.arange(10), 8)
            with patch.object(e, 'prepare_data', return_value=(paths, labels, y_test)):
                run = e.create_experiment(cfg, root)
                e.run_experiment(cfg, run, root, allow_cpu=True)
                analysis = a.run_analysis(cfg, run, root)
                folder = analysis['folder']
                self.assertTrue((run/'test_started.json').exists())
                self.assertTrue((folder/'confusion_matrix.png').exists())
                self.assertTrue((folder/'gradcam_correct_wrong.png').exists())
                self.assertEqual(len(a.read_csv(folder/'error_taxonomy.csv')), 50)
                with self.assertRaisesRegex(ValueError, 'Annotated 0/50'):
                    a.taxonomy_counts(analysis)
                with self.assertRaises(ValueError):
                    a.save_interpretation(analysis, '', 'hypothesis', 'evidence', 'limitations')
                rows = a.read_csv(folder/'error_taxonomy.csv')
                for i, row in enumerate(rows):
                    row.update(category='look_alike' if i < 20 else 'other_uncertain', note='Synthetic test only')
                e.save_csv(folder/'error_taxonomy.csv', rows)
                saved = (folder/'error_taxonomy.csv').read_bytes()
                a.prepare_taxonomy(analysis)
                self.assertEqual(saved, (folder/'error_taxonomy.csv').read_bytes())
                counts = a.taxonomy_counts(analysis)
                self.assertEqual(sum(r['count'] for r in counts), 50)
                self.assertEqual(next(r['count'] for r in counts if r['category'] == 'look_alike'), 20)
                report = a.save_interpretation(analysis, 'Synthetic observation', 'Synthetic hypothesis',
                                              'Synthetic evidence', 'Not real STL10 results')
                self.assertTrue(report.exists())
                original = analysis['selection']
                analysis['selection'] = dict(original, checkpoint_sha256='changed')
                with self.assertRaises(RuntimeError):
                    a.prepare_taxonomy(analysis)
                analysis['selection'] = original
                rows[0]['test_index'] = rows[1]['test_index']
                e.save_csv(folder/'error_taxonomy.csv', rows)
                with self.assertRaises(RuntimeError):
                    a.taxonomy_counts(analysis)
                # Persistent preview for visual QA, clearly synthetic.
                import shutil
                shutil.copy2(folder/'gradcam_correct_wrong.png', Path(tempfile.gettempdir())/'stl10_synthetic_gradcam_preview.png')
                analysis['dataset']._raw = None  # Release Windows memmap before TemporaryDirectory cleanup.


if __name__ == '__main__':
    unittest.main()
