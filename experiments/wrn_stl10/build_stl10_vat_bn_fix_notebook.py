"""Build an isolated VAT BatchNorm correction notebook with checkpoint reuse."""
import json
from pathlib import Path


def md(text):
    return dict(cell_type='markdown', metadata={}, source=text.strip().splitlines(keepends=True))


def code(text):
    return dict(cell_type='code', metadata={}, execution_count=None, outputs=[],
                source=text.strip().splitlines(keepends=True))


source = Path('stl10_vat_bn_fix.py').read_text(encoding='utf-8')
cells = [
    md('''# STL10 VAT — перевірка виправлення BatchNorm

Попередній запуск: train accuracy ≈98–100%, validation падала до ≈10%.
У ньому supervised-прохід використовував batch-статистики, а VAT — накопичені статистики в eval-mode.
Тепер **усі VAT-проходи використовують batch-статистики**, без оновлення running mean/var/counters.
Після VAT режими шарів відновлюються. Supervised-прохід і звичайна validation працюють як раніше.

Це контрольована зміна реалізації, **не гарантія покращення accuracy**.
Зберігаємо WideResNet-28-2 з нуля, splits, пули U, epsilon, weight, LR та scheduler зі старого запуску.
З Drive копіюємо тільки supervised baseline і control; обидві VAT-гілки стартують із baseline best.pt.
Старі VAT checkpoints та test-результати не переносяться. Старі файли не змінюються.

За замовчуванням запускаємо **15 епох кожної VAT-гілки для діагностики**.
Потім можна продовжити до початкового бюджету без скидання стану.
Підхід до BN можна порівняти з [VAT-pytorch](https://github.com/lyakaap/VAT-pytorch/blob/master/vat.py).
'''),
    code('''
%pip -q install tensorboard
import torch
assert torch.cuda.is_available(), 'Обери GPU у налаштуваннях Colab.'
print(torch.__version__, torch.cuda.get_device_name(0))
'''),
    code('''
from google.colab import drive
from pathlib import Path
drive.mount('/content/drive')
DRIVE_ROOT = Path('/content/drive/MyDrive/cv_hw2_experiments')
DATA_ROOT = Path('/content/data')
'''),
    code('%%writefile /content/stl10_vat_bn_fix.py\n' + source),
    md('''## Вибрати попередній запуск VAT

Якщо на Drive є рівно одна папка `wrn_warmup_vat_*`, її буде знайдено автоматично.
Якщо папок кілька — скопіюй потрібну назву з виведеного списку в `PREVIOUS_RUN_NAME`.
Потрібна папка попереднього завершеного VAT-запуску, де лежать config.json та seed_0.
'''),
    code('''
import sys, importlib, json
if '/content' not in sys.path:
    sys.path.insert(0, '/content')
import stl10_vat_bn_fix as experiment
importlib.reload(experiment)

PREVIOUS_RUN_NAME = None  # Наприклад 'wrn_warmup_vat_ваш_hash'.
candidates = sorted(p for p in DRIVE_ROOT.glob('wrn_warmup_vat_*') if (p / 'config.json').exists())
if PREVIOUS_RUN_NAME is None:
    if len(candidates) != 1:
        print('Знайдені VAT-запуски:', [p.name for p in candidates])
        raise ValueError('Вкажи PREVIOUS_RUN_NAME із потрібною папкою VAT на Drive.')
    PREVIOUS_RUN = candidates[0]
else:
    PREVIOUS_RUN = DRIVE_ROOT / PREVIOUS_RUN_NAME
print('Попередній запуск:', PREVIOUS_RUN)
old_manifest = json.loads((PREVIOUS_RUN / 'config.json').read_text())
old_complete = json.loads((PREVIOUS_RUN / 'training_complete.json').read_text())
cfg = experiment.Config(**{
    **old_manifest['config'],
    'finetune_epochs': old_complete['config']['finetune_epochs'],
})
assert cfg.method == 'vat'
RUN_DIR = experiment.create_experiment(cfg, DRIVE_ROOT)
experiment.reuse_supervised_stages(cfg, RUN_DIR, PREVIOUS_RUN)
print('Параметри збережено: epsilon=', cfg.vat_epsilon,
      'weight=', cfg.vat_weight, 'LR=', cfg.finetune_lr, 'U=', cfg.unlabeled_counts)
print('Новий запуск:', RUN_DIR)
'''),
    md('''## Навчання та логи

Checkpoint-імпорт перевіряє конфігурацію, seed, бюджет і відповідність best.pt до last.pt.
Нові результати зберігаються в `wrn_vat_batchstats_vat_*`.
Не запускай старий та новий notebook одночасно в одному kernel.

Додаткові метрики: `train_eval_acc` — accuracy тих самих розмічених даних у eval-mode без аугментацій;
`val_dominant_class_fraction` — частка найчастіше передбаченого класу;
`val_predicted_classes` — кількість різних передбачених класів на validation.
Dominant ≈1 і classes=1 означають, що модель відповідає одним класом майже на все.
Train accuracy під час навчання та train_eval_acc не цілком зіставні: різняться аугментації
і момент обчислення; великий розрив — діагностичний сигнал, не доказ причини.
'''),
    code('''
%load_ext tensorboard
%tensorboard --logdir "$RUN_DIR"
'''),
    code('''
import pandas as pd
STOP_AFTER_EPOCH = 15  # None — продовжити всі VAT-гілки до повного бюджету cfg.finetune_epochs.
rows = experiment.run_experiment(cfg, RUN_DIR, DATA_ROOT, stop_after_epoch=STOP_AFTER_EPOCH)
display(pd.DataFrame(rows))
'''),
    code('''
import matplotlib.pyplot as plt
def show_vat_diagnostics():
    for seed in cfg.seeds:
        fig, axes = plt.subplots(1, 3, figsize=(16, 4))
        for mode, n in experiment.stage_plan(cfg):
            name = f'{mode}_{n:05d}'
            directory = RUN_DIR / f'seed_{seed}' / name
            h = pd.read_csv(directory / 'history.csv')
            old_path = PREVIOUS_RUN / f'seed_{seed}' / name / 'history.csv'
            if old_path.exists():
                old = pd.read_csv(old_path)
                old = old[old.epoch <= h.epoch.max()]
                axes[0].plot(old.epoch, old.val_acc * 100, '--', alpha=0.5, label=f'old {name}')
            axes[0].plot(h.epoch, h.val_acc * 100, label=f'new {name}')
            axes[1].plot(h.epoch, h.train_acc * 100, '--', label=f'{name} train')
            axes[1].plot(h.epoch, h.train_eval_acc * 100, label=f'{name} train eval')
            axes[2].plot(h.epoch, h.val_dominant_class_fraction * 100, label=name)
            display(h[['epoch', 'train_acc', 'train_eval_acc', 'val_acc', 'loss_supervised',
                       'loss_regularizer', 'val_predicted_classes', 'val_dominant_class_fraction']].tail(15))
        for ax, title in zip(axes, ['Validation accuracy, %', 'Labelled train accuracy, %', 'Dominant class, %']):
            ax.set(title=title, xlabel='Epoch within stage')
            ax.legend(fontsize=7)
            ax.grid(alpha=0.25)
        plt.tight_layout()
        fig.savefig(RUN_DIR / f'bn_diagnostics_seed_{seed}.png', dpi=150)
        plt.show()
show_vat_diagnostics()
'''),
    md('''## Продовжити

Якщо короткий запуск більше не показує падіння до 10%, у training-комірці постав
`STOP_AFTER_EPOCH = None` і запусти її знову: продовжиться з 16-ї епохи.
Це ще не доказ користі VAT; фінальне порівняння робимо після однакового бюджету кроків.
Якщо колапс повторюється — нові метрики допоможуть перевірити наступну гіпотезу.
Не змінюй кілька гіперпараметрів одночасно.
'''),
    md('''## Фінальна оцінка (за замовчуванням вимкнена)

Test — після всіх гілок і остаточного вибору налаштувань за validation.
На короткому 15-епоховому запуску ця комірка відмовиться оцінювати test.
'''),
    code('''
RUN_FINAL_TEST = False
if RUN_FINAL_TEST:
    results = pd.DataFrame(experiment.final_evaluation(cfg, RUN_DIR, DATA_ROOT))
    display(results[['seed', 'stage', 'n_unlabeled', 'best_epoch', 'test_acc',
                     'gain_vs_control_pp', 'gain_vs_vat_labeled_only_pp']])
else:
    print('Test вимкнено. Порівнюй validation та діагностичні метрики.')
print('Артефакти на Drive:', RUN_DIR)
'''),
]
nb = dict(cells=cells, metadata={'colab': {'provenance': []}, 'accelerator': 'GPU',
          'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
          'language_info': {'name': 'python'}}, nbformat=4, nbformat_minor=4)
path = Path('stl10_vat_bn_fix_colab.ipynb')
path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
print(f'Created {path}: {len(cells)} cells.')
