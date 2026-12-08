"""Kaggle adaptation checks with temporary files and synthetic training only."""
import ast
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import stl10_consistency as e
import stl10_kaggle as k
from test_stl10_consistency import TinyModel


class KaggleChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_notebook_is_standalone_without_colab_runtime_calls(self):
        nb = json.loads(Path('stl10_combined_kaggle.ipynb').read_text(encoding='utf-8'))
        embedded = []
        for cell in nb['cells']:
            if cell['cell_type'] != 'code':
                continue
            self.assertEqual(cell['outputs'], [])
            source = ''.join(cell['source'])
            if source.startswith('%%writefile'):
                filename = source.splitlines()[0].split('/')[-1]
                self.assertEqual(source.split('\n', 1)[1].rstrip(), Path(filename).read_text(encoding='utf-8').rstrip())
                embedded.append(filename)
                ast.parse(source.split('\n', 1)[1])
            else:
                ast.parse(source)
                for forbidden in ('google.colab', '/content', 'DRIVE_ROOT', '%tensorboard'):
                    self.assertNotIn(forbidden, source)
        self.assertEqual(set(embedded), {'stl10_consistency.py', 'stl10_kaggle.py', 'stl10_error_analysis.py'})
        source = '\n'.join(''.join(c['source']) for c in nb['cells'])
        self.assertIn('STOP_AFTER_EPOCH = None', source)
        self.assertIn('RUN_ERROR_ANALYSIS = False', source)

    def test_data_selection_and_ambiguous_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fallback = root/'temp_data'
            self.assertEqual(k.select_data_root(input_root=root/'input', fallback=fallback), fallback)
            binary = root/'input/one/stl10_binary'
            binary.mkdir(parents=True)
            (binary/'train_X.bin').write_bytes(b'input')
            self.assertEqual(k.select_data_root(input_root=root/'input'), binary.parent)
            self.assertEqual(k.select_data_root(source=binary), binary.parent)
            other = root/'input/two/stl10_binary'
            other.mkdir(parents=True)
            (other/'train_X.bin').write_bytes(b'input')
            with self.assertRaisesRegex(ValueError, 'Multiple'):
                k.select_data_root(input_root=root/'input')

    def test_saved_output_restore_resumes_teacher_and_rebases_shared_paths(self):
        cfg = e.Config(method='combined', labels_per_class=2, val_per_class=1, unlabeled_counts=(4,),
                       baseline_epochs=1, finetune_epochs=2, warmup_epochs=1, steps_per_epoch=1,
                       batch_size=2, unlabeled_batch_size=2, eval_batch_size=10, workers=0, amp=False)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            original, writable = folder/'input/saved_outputs', folder/'working/cv_hw2_experiments'
            rng = np.random.default_rng(8)
            paths = {}
            for split, n in [('train', 30), ('test', 20), ('unlabeled', 10)]:
                paths[split] = folder/f'{split}.bin'
                paths[split].write_bytes(rng.integers(0, 256, n*3*96*96, dtype=np.uint8).tobytes())
            labels, y_test = np.repeat(np.arange(10), 3), np.repeat(np.arange(10), 2)
            with patch.object(e, 'prepare_data', return_value=(paths, labels, y_test)), \
                 patch.object(e, 'make_model', side_effect=lambda **kwargs: TinyModel()):
                run = e.create_experiment(cfg, original)
                e.run_experiment(cfg, run, folder, allow_cpu=True, stop_after_epoch=1)
                stage = 'seed_0/combined_00004/last.pt'
                original_checkpoint = (run/stage).read_bytes()
                k.restore_outputs(original, writable)
                resumed = writable/run.name
                restored_cfg = k.config_from_run(resumed)
                self.assertEqual(restored_cfg.finetune_epochs, 2)
                k.resume_run(restored_cfg, resumed, writable)
                shared = Path(json.loads((resumed/'shared_baseline.json').read_text())['path'])
                self.assertTrue(shared.is_relative_to(writable.resolve()))
                self.assertTrue((shared/'seed_0/baseline/last.pt').exists())
                self.assertEqual(original_checkpoint, (resumed/stage).read_bytes())
                e.run_experiment(restored_cfg, resumed, folder, allow_cpu=True)
                finished = e.load_checkpoint(resumed/stage)
                self.assertEqual(finished['epoch'], 2)
                self.assertEqual(finished['successful_updates'], 2)
                self.assertIsNotNone(finished['teacher'])
                # Repeat restore is idempotent and cannot clobber new progress.
                advanced = (resumed/stage).read_bytes()
                k.restore_outputs(original, writable)
                self.assertEqual(advanced, (resumed/stage).read_bytes())
                self.assertEqual(original_checkpoint, (run/stage).read_bytes())
                # Compare resumed updates to uninterrupted continuation of the original.
                e.run_experiment(cfg, run, folder, allow_cpu=True)
                reference = e.load_checkpoint(run/stage)
                for section in ('model', 'teacher'):
                    for key in reference[section]:
                        torch.testing.assert_close(reference[section][key], finished[section][key], rtol=0, atol=0)
                # Runtime changes are recorded without creating a fresh run/hash.
                with patch.object(k.platform, 'python_version', return_value='different-runtime'):
                    self.assertEqual(k.resume_run(restored_cfg, resumed, writable), resumed.resolve())
                self.assertEqual(json.loads((resumed/'kaggle_resume_environments.json').read_text())[-1]['python'],
                                 'different-runtime')
                with self.assertRaises(RuntimeError):
                    k.resume_run(replace(cfg, ict_weight=1), resumed, writable)
                other_source = folder/'other_source'
                (other_source/run.name).mkdir(parents=True)
                (other_source/run.name/'config.json').write_text('{}')
                with self.assertRaises(RuntimeError):
                    k.restore_outputs(other_source, writable)


if __name__ == '__main__':
    unittest.main()
