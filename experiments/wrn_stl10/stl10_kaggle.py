"""Filesystem and restart helpers for Kaggle; no changes to training algorithms."""
import json
import platform
import shutil
from pathlib import Path

import numpy as np
import torch
import torchvision

import stl10_consistency as experiment


def restore_outputs(source, destination):
    """Restore a saved cv_hw2_experiments directory once; never overwrite newer work."""
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if not source.is_dir() or not list(source.glob('wrn_revised_combined_*/config.json')):
        raise ValueError('Choose the saved cv_hw2_experiments folder containing a combined run.')
    if destination == source or source in destination.parents or destination in source.parents:
        raise ValueError('Restore source and output must be separate directories.')
    receipt = destination/'kaggle_restore.json'
    if receipt.exists():
        if json.loads(receipt.read_text(encoding='utf-8'))['source'] != str(source):
            raise RuntimeError('A different source was already restored. Use a new output folder.')
        return destination
    if destination.exists() and any(destination.iterdir()):
        raise RuntimeError('Output is not empty. Set RESTORE_OUTPUTS_FROM=None to continue local work.')
    # Write into a staging directory; interrupted copies cannot be mistaken for a complete restore.
    staging = destination.with_name(destination.name+'.restoring')
    if staging.exists():
        raise RuntimeError(f'Incomplete restore at {staging}; inspect it before retrying into a new output folder.')
    shutil.copytree(source, staging)
    if destination.exists():
        destination.rmdir()  # Empty directory only, never recursive.
    staging.rename(destination)
    experiment.atomic_json(receipt, dict(source=str(source)))
    return destination


def select_data_root(source=None, input_root='/kaggle/input', fallback='/tmp/stl10_data'):
    """Use extracted official binary data as read-only input, or download into a temp folder."""
    if source is not None:
        selected = Path(source)
        if selected.name == 'stl10_binary':
            selected = selected.parent
        if not (selected/'stl10_binary/train_X.bin').is_file():
            raise ValueError('STL10_SOURCE must contain the extracted stl10_binary/train_X.bin.')
        return selected
    candidates = sorted({p.parent.parent for p in Path(input_root).rglob('stl10_binary/train_X.bin')})
    if len(candidates) > 1:
        raise ValueError(f'Multiple STL10 inputs; specify STL10_SOURCE: {candidates}')
    if candidates:
        return candidates[0]
    fallback = Path(fallback)
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


def config_from_run(root):
    root = Path(root)
    values = dict(json.loads((root/'config.json').read_text(encoding='utf-8'))['config'])
    # JSON converts tuple fields to lists. The core compares checkpoint configs
    # directly, so recover their original sequence types before resuming a stage.
    checkpoints = sorted(root.glob(f'seed_*/{values["method"]}_*/last.pt'))
    if checkpoints:
        saved = experiment.load_checkpoint(checkpoints[0])['config']
        identity = dict(saved)
        identity.pop('finetune_epochs', None)
        expected = dict(values)
        expected.pop('finetune_epochs', None)
        if json.loads(json.dumps(identity)) != json.loads(json.dumps(expected)):
            raise RuntimeError('Saved method checkpoint and experiment config disagree.')
        for key in ('seeds', 'unlabeled_counts'):
            values[key] = saved[key]
    targets = root/'epoch_targets.json'
    if targets.exists():
        values['finetune_epochs'] = json.loads(targets.read_text(encoding='utf-8'))[-1]['finetune_epochs']
    else:
        values.setdefault('finetune_epochs', 100)
    return experiment.Config(**values)


def resume_run(cfg, root, output_root):
    """Keep saved optimizer/teacher and run identity; record hardware changes explicitly."""
    root, output_root = Path(root).resolve(), Path(output_root).resolve()
    if root.parent != output_root:
        raise ValueError('Resume only the writable restored copy inside OUTPUT_ROOT.')
    experiment.validate_experiment(cfg, root)
    experiment.record_epoch_target(cfg, root)
    manifest = json.loads((root/'shared_baseline.json').read_text(encoding='utf-8'))
    shared = output_root/'_shared_wrn_revised_baselines'/Path(manifest['path']).name
    # A complete output restore includes partially trained shared baseline/control.
    # For a completed run-only copy, reconstruct them from its local snapshots.
    for seed in cfg.seeds:
        for stage, shared_name in [('baseline', 'baseline'), ('control', f'control_{cfg.finetune_epochs:05d}')]:
            dst = shared/f'seed_{seed}'/shared_name
            src = root/f'seed_{seed}'/stage
            if not dst.exists() and src.exists():
                shutil.copytree(src, dst)
            if not dst.exists():
                print(f'No saved {stage} for seed {seed}; this stage will start from scratch.')
    manifest['path'] = str(shared)
    experiment.atomic_json(root/'shared_baseline.json', manifest)
    env = dict(python=platform.python_version(), torch=torch.__version__, torchvision=torchvision.__version__,
               numpy=np.__version__, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')
    original = json.loads((root/'config.json').read_text(encoding='utf-8'))['environment']
    log = root/'kaggle_resume_environments.json'
    history = json.loads(log.read_text(encoding='utf-8')) if log.exists() else []
    if not history or history[-1] != env:
        history.append(env)
        experiment.atomic_json(log, history)
    if env != original:
        print('Runtime differs from the original run; state is restored, bitwise reproducibility is not guaranteed.')
    return root
