"""Verify explicit interrupted-run finalization without falsifying completed budgets."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
import stl10_consistency as e
from finalize_partial import install
from test_stl10_consistency import TinyModel


class FinalizeChecks(unittest.TestCase):
    def test_freeze_actual_epochs_evaluate_and_reject_changed_weights(self):
        torch.set_num_threads(1)
        cfg = e.Config(method='combined', labels_per_class=2, val_per_class=1, unlabeled_counts=(4,),
                       baseline_epochs=1, finetune_epochs=2, warmup_epochs=1, steps_per_epoch=1,
                       batch_size=2, unlabeled_batch_size=2, eval_batch_size=10, workers=0, amp=False,
                       evaluate_fgsm=False)
        original_eval, original_train = e.final_evaluation, e.run_experiment
        try:
            with tempfile.TemporaryDirectory() as tmp:
                base = Path(tmp)
                paths, rng = {}, np.random.default_rng(27)
                for split, n in [('train', 30), ('test', 20), ('unlabeled', 10)]:
                    paths[split] = base/f'{split}.bin'
                    paths[split].write_bytes(rng.integers(0,256,n*3*96*96,dtype=np.uint8).tobytes())
                with patch.object(e, 'prepare_data', return_value=(paths, np.repeat(np.arange(10),3), np.repeat(np.arange(10),2))), \
                     patch.object(e, 'make_model', side_effect=lambda **kw: TinyModel()):
                    root = e.create_experiment(cfg, base)
                    e.run_experiment(cfg, root, base, allow_cpu=True, stop_after_epoch=1)
                    with self.assertRaises(RuntimeError):
                        e.final_evaluation(cfg, root, base)
                    config_bytes = (root/'config.json').read_bytes()
                    checkpoint_bytes = (root/'seed_0/combined_00004/last.pt').read_bytes()
                    rows = install(e, cfg, root)
                    self.assertEqual([r['epochs'] for r in rows], [1, 2, 1])
                    self.assertEqual(rows[-1]['planned_epochs'], 2)
                    self.assertTrue(rows[-1]['stopped_early'])
                    self.assertFalse((root/'training_complete.json').exists())
                    self.assertEqual(config_bytes, (root/'config.json').read_bytes())
                    self.assertEqual(checkpoint_bytes, (root/'seed_0/combined_00004/last.pt').read_bytes())
                    metrics = e.final_evaluation(cfg, root, base)
                    self.assertEqual(len(metrics), 3)
                    self.assertTrue(all(0 <= r['test_acc'] <= 1 for r in metrics))
                    self.assertTrue((root/'test_started.json').exists())
                    self.assertEqual(install(e, cfg, root), rows)
                    with self.assertRaisesRegex(RuntimeError, 'finalized early'):
                        e.run_experiment(cfg, root, base, allow_cpu=True)
                    # The cached metrics cannot silently survive a changed checkpoint.
                    best = root/'seed_0/combined_00004/best.pt'
                    saved = e.load_checkpoint(best)
                    saved['epoch'] += 1
                    e.atomic_torch(best, saved)
                    with self.assertRaisesRegex(RuntimeError, 'artifact changed'):
                        e.final_evaluation(cfg, root, base)
        finally:
            e.final_evaluation, e.run_experiment = original_eval, original_train
            for key in ('_original_final_evaluation', '_original_run_experiment'):
                if hasattr(e, key):
                    delattr(e, key)


if __name__ == '__main__':
    unittest.main()
