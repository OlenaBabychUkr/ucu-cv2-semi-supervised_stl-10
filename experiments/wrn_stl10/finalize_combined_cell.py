"""Explicitly freeze an interrupted combined run for final evaluation at its actual budget.

Notebook adapter: does not rewrite core source/config or claim 100 completed epochs.
Call install(experiment, cfg, RUN_DIR), then use the existing test/analysis cells.
"""
import ast
from dataclasses import asdict
import inspect
import json
from pathlib import Path
import textwrap


def install(experiment, cfg, run_dir):
    root = Path(run_dir)
    experiment.validate_experiment(cfg, root)
    if cfg.method != 'combined':
        raise ValueError('This adapter is for the combined notebook only.')
    original = getattr(experiment, '_original_final_evaluation', experiment.final_evaluation)
    tree = ast.parse(textwrap.dedent(inspect.getsource(original)))
    function = tree.body[0]
    # Recognize this known core before replacing only the full-budget gate.
    cut = next(i for i, node in enumerate(function.body)
               if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
               and isinstance(node.value.func, ast.Name) and node.value.func.id == 'atomic_json'
               and 'test_started.json' in ast.unparse(node))
    prefix = '\n'.join(ast.unparse(n) for n in function.body[:cut])
    if 'validate_experiment(cfg, root)' not in prefix or 'training_complete.json' not in prefix:
        raise RuntimeError('Unrecognized evaluator; no files were changed.')
    marker = root/'stopped_early.json'

    def verify(frozen_cfg, frozen_root):
        frozen_root = Path(frozen_root)
        frozen = json.loads((frozen_root/'stopped_early.json').read_text(encoding='utf-8'))
        if frozen['config'] != json.loads(json.dumps(asdict(frozen_cfg))):
            raise RuntimeError('The finalized configuration changed.')
        for relative, digest in frozen['files'].items():
            if experiment.file_sha256(frozen_root/relative) != digest:
                raise RuntimeError(f'Finalized artifact changed: {relative}. Do not continue this run after test.')

    if marker.exists():
        verify(cfg, root)
        rows = json.loads(marker.read_text(encoding='utf-8'))['rows']
    else:
        if (root/'test_started.json').exists():
            raise RuntimeError('Test already started; refusing to redefine the run retrospectively.')
        rows, files = [], {}
        for seed in cfg.seeds:
            stages = [('baseline', 'supervised', 0, cfg.baseline_epochs),
                      ('control', 'supervised', 0, cfg.finetune_epochs)] + [
                      (f'{method}_{n:05d}', method, n, cfg.finetune_epochs)
                      for method, n in experiment.stage_plan(cfg)]
            for stage, method, n, target in stages:
                directory = root/f'seed_{seed}'/stage
                last = experiment.load_checkpoint(directory/'last.pt')
                if not 1 <= last['epoch'] <= target:
                    raise RuntimeError('Invalid saved epoch count.')
                # last.pt is authoritative even if interruption happened between saves.
                experiment.atomic_torch(directory/'best.pt', dict(model=last['best_model'],
                    val_acc=last['best_acc'], epoch=last['best_epoch']))
                experiment.save_csv(directory/'history.csv', last['history'])
                rows.append(dict(seed=seed, stage=stage, method=method, n_unlabeled=n,
                    checkpoint=f'seed_{seed}/{stage}/best.pt', best_val_acc=last['best_acc'],
                    best_epoch=last['best_epoch'], epochs=last['epoch'], planned_epochs=target,
                    train_seconds=sum(r['seconds'] for r in last['history']),
                    stopped_early=last['epoch'] < target,
                    comparison_note='Report actual stage budgets; unequal budgets are not a controlled method comparison.'))
                for name in ('last.pt', 'best.pt', 'history.csv'):
                    files[str((directory/name).relative_to(root))] = experiment.file_sha256(directory/name)
        experiment.save_csv(root/'validation_summary.csv', rows)
        files['validation_summary.csv'] = experiment.file_sha256(root/'validation_summary.csv')
        experiment.atomic_json(marker, dict(reason='User chose to finalize at the last saved epoch',
                              config=asdict(cfg), rows=rows, files=files))
    # The numerical test procedure remains the existing implementation. Its former
    # completion gate becomes a check of explicit finalization and immutable artifacts.
    function.body = function.body[:2] + ast.parse('_verify_stopped_run(cfg, root)').body + function.body[cut:]
    namespace = dict(original.__globals__, _verify_stopped_run=verify)
    exec(compile(ast.fix_missing_locations(tree), '<finalized_partial_evaluation>', 'exec'), namespace)
    experiment._original_final_evaluation = original
    patched = namespace[function.name]

    def evaluate(config, experiment_root, data_root):
        if (Path(experiment_root)/'stopped_early.json').exists():
            return patched(config, experiment_root, data_root)
        return original(config, experiment_root, data_root)

    experiment.final_evaluation = evaluate
    original_train = getattr(experiment, '_original_run_experiment', experiment.run_experiment)
    experiment._original_run_experiment = original_train

    def train(config, experiment_root, data_root, *args, **kwargs):
        if (Path(experiment_root)/'stopped_early.json').exists():
            raise RuntimeError('This run was finalized early. Use the test/analysis cells; start a new run for training.')
        return original_train(config, experiment_root, data_root, *args, **kwargs)

    experiment.run_experiment = train
    return rows


# Execute this whole cell in the existing notebook session after stopping training.
import pandas as pd
rows = install(experiment, cfg, RUN_DIR)
display(pd.DataFrame(rows)[["stage", "epochs", "planned_epochs", "best_epoch", "best_val_acc", "stopped_early"]])
print("Run finalized at the saved epochs. Do not run training again.")
print("You can now run the cells with RUN_FINAL_TEST=True and RUN_ERROR_ANALYSIS=True.")
