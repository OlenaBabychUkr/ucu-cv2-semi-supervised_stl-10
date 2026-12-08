"""Run the same WRN experiments as the notebooks from a repository checkout."""
import argparse
from dataclasses import replace
from pathlib import Path

import stl10_consistency as experiment
from stl10_kaggle import config_from_run, resume_run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=['fixmatch', 'vat', 'ict', 'adversarial', 'combined'])
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    parser.add_argument('--output-root', type=Path, default=Path('runs'))
    parser.add_argument('--resume-run', type=Path)
    parser.add_argument('--import-supervised', type=Path)
    parser.add_argument('--epochs', type=int, help='Finetuning target; default 100 or saved target on resume.')
    parser.add_argument('--unlabeled-counts', type=int, nargs='+')
    parser.add_argument('--seeds', type=int, nargs='+')
    parser.add_argument('--stop-after-epoch', type=int)
    parser.add_argument('--test', action='store_true', help='Final evaluation only after all training completes.')
    parser.add_argument('--error-analysis', action='store_true', help='Also enables final test; taxonomy remains manual.')
    parser.add_argument('--allow-cpu', action='store_true', help='For small development checks only.')
    args = parser.parse_args(argv)
    if args.resume_run and args.import_supervised:
        parser.error('Choose resume OR supervised import.')
    if args.resume_run:
        if args.unlabeled_counts is not None or args.seeds is not None:
            parser.error('Do not change data/seed selection on resume; start a new experiment.')
        cfg = config_from_run(args.resume_run)
        if args.method is not None and args.method != cfg.method:
            parser.error('Resume method differs from the saved experiment.')
        if args.epochs is not None:
            cfg = replace(cfg, finetune_epochs=args.epochs)
        root = resume_run(cfg, args.resume_run, args.resume_run.resolve().parent)
    else:
        if args.method is None:
            parser.error('--method is required for a new run.')
        cfg = config_from_run(args.import_supervised) if args.import_supervised else experiment.Config()
        if args.method == 'adversarial' and args.unlabeled_counts is not None:
            parser.error('Adversarial Training uses labeled data only.')
        cfg = replace(cfg, method=args.method,
                      unlabeled_counts=() if args.method == 'adversarial' else tuple(args.unlabeled_counts or [2500]),
                      seeds=tuple(args.seeds) if args.seeds else cfg.seeds,
                      finetune_epochs=args.epochs if args.epochs is not None else cfg.finetune_epochs)
        root = experiment.create_experiment(cfg, args.output_root)
        if args.import_supervised:
            experiment.reuse_supervised_stages(cfg, root, args.import_supervised)
    experiment.run_experiment(cfg, root, args.data_root, allow_cpu=args.allow_cpu,
                              stop_after_epoch=args.stop_after_epoch)
    if args.error_analysis:
        import stl10_error_analysis
        stl10_error_analysis.run_analysis(cfg, root, args.data_root)
    elif args.test:
        experiment.final_evaluation(cfg, root, args.data_root)
    print('Artifacts:', root)


if __name__ == '__main__':
    main()
