"""Regenerate the self-contained Colab notebook from the reviewed Python source."""
import json
from pathlib import Path


def markdown(text):
    return dict(cell_type='markdown', metadata={}, source=text.strip().splitlines(keepends=True))


def code(text, hidden=False):
    return dict(cell_type='code', execution_count=None,
                metadata={'cellView': 'form'} if hidden else {}, outputs=[],
                source=text.strip().splitlines(keepends=True))


source = Path('stl10_pseudolabels.py').read_text(encoding='utf-8')
cells = [
    markdown('''
# STL10: як кількість псевдоміток впливає на результат

**WideResNet-28-2 з нуля · 40 справжніх міток/клас · 0 / 150 / 300 / 600 / 1200 / 2500 псевдоміток.**

Відкрий у Google Colab, обери GPU та запускай комірки послідовно. Ноутбук самодостатній:
завантажувати репозиторій колег або окремий `.py` не потрібно.

1. Відокремлюємо validation: 100 зображень/клас. Із решти беремо 40/клас для baseline.
2. Навчаємо baseline з випадкових ваг. Найкращий checkpoint вибираємо **лише за validation**.
3. Цей teacher один раз передбачає класи офіційних 100 000 unlabeled-зображень.
4. Відбираємо top-k за впевненістю, порівну **за передбаченим класом**. Набори вкладені:
   150 ⊂ 300 ⊂ 600 ⊂ 1200 ⊂ 2500. 2500 — це 50% від усіх 5000 train, а не від 400 використаних міток.
5. **Кожна гілка незалежно стартує з того самого teacher-checkpoint**, з новим optimizer.
   Донавчаємо на справжніх + фіксованих псевдомітках. Гілка 0 отримує ті самі додаткові кроки без псевдоміток.

Це self-training із фіксованим teacher, **не online FixMatch**. Ознаки мережі донавчаються.
Test не використовуємо для вибору гіперпараметрів чи checkpoint.
'''),
    code('''
# Вбудовані torch/torchvision Colab залишаємо узгодженими між собою.
%pip -q install tensorboard
import torch
print('PyTorch:', torch.__version__)
assert torch.cuda.is_available(), 'Обери Runtime → Change runtime type → GPU.'
print('GPU:', torch.cuda.get_device_name(0))
'''),
    markdown('''
## Google Drive

Підтвердь доступ у стандартному вікні Colab. Дані STL10 тримаємо локально в `/content/data`;
checkpoints, CSV, TensorBoard, конфігурацію, код і журнал зберігаємо у власній папці Drive.
Повторний запуск із тим самим кодом і конфігурацією продовжить з останньої завершеної епохи.
Після зміни конфігурації автоматично створюється інша папка експерименту.
'''),
    code('''
from google.colab import drive
from pathlib import Path

drive.mount('/content/drive')
DRIVE_ROOT = Path('/content/drive/MyDrive/cv_hw2_experiments')
DATA_ROOT = Path('/content/data')
DRIVE_ROOT.mkdir(parents=True, exist_ok=True)
'''),
    markdown('''
## Код експерименту

Наступна комірка записує весь код у Colab. Її не потрібно редагувати для зміни параметрів.
'''),
    code('%%writefile /content/stl10_pseudolabels.py\n' + source),
    code('''
import sys
import importlib
if '/content' not in sys.path:
    sys.path.insert(0, '/content')
import stl10_pseudolabels as experiment
importlib.reload(experiment)

cfg = experiment.Config(
    labels_per_class=40,
    val_per_class=100,
    pseudo_counts=(0, 150, 300, 600, 1200, 2500),
    seeds=(0,),  # Попередній запуск; для повторів: (0, 1, 2).
    baseline_epochs=30,
    finetune_epochs=10,
    steps_per_epoch=64,
    batch_size=32,
    pseudo_batch_size=32,
    eval_batch_size=256,
    baseline_lr=0.03,
    finetune_lr=0.003,
    lambda_pseudo=1.0,
    workers=2,
    amp=True,
)
RUN_DIR = experiment.create_experiment(cfg, DRIVE_ROOT)
print('Параметрів:', sum(p.numel() for p in experiment.WideResNet().parameters()))
steps = cfg.steps_per_epoch * (cfg.baseline_epochs + len(cfg.pseudo_counts) * cfg.finetune_epochs)
print(f'На seed: {steps:,} optimizer updates + inference teacher на 100k зображеннях.')
print('Час залежить від GPU. Тривалість кожної епохи буде виведена й залогована.')
'''),
    markdown('''
## Гіпотеза й контроль умов

Очікуємо, що невелика кількість впевнених псевдоміток може допомогти. За більшого відбору
середня впевненість падає, тому користь може насититися або змінитися на шкоду.
Конкурентна гіпотеза: більша різноманітність переважить помилки псевдоміток.
Це гіпотези, не результати; журнал уже записаний на Drive **до навчання**.

- У всіх гілках однакові labelled split, початкові ваги, LR, кількість кроків і вага pseudo-loss.
- `loss = mean(CE_labelled) + lambda_pseudo * mean(CE_pseudo)`; labelled/pseudo batch фіксовані.
  Змінюємо кількість **унікальних** псевдорозмічених зображень. Sampling з поверненням.
- Для train і pseudo використовуємо однакові crop + flip; порогу 0.95 немає:
  відбір за рейтингом потрібен, щоб контролювати саме кількість.
- Псевдомітки не перераховуються після донавчання. Їхня справжня точність невідома:
  official unlabeled має сторонні категорії та не має ground-truth labels.
- 1000 validation-міток — додатковий бюджет розмітки. Один seed дає лише попередній результат.
- Це одна серія експериментів за умовою assignment. Числа епох — початкове налаштування,
  а не гарантія збіжності. Дивись validation-криві; test не використовуй для налаштування.
'''),
    markdown('''
## TensorBoard

Логи оновлюються після кожної епохи. Вибери потрібні runs: `baseline`, `pseudo_00000`, …,
`pseudo_02500`. Accuracy записана як частка 0–1. Після перепідключення запусти цю комірку знову.
'''),
    code('''
%load_ext tensorboard
%tensorboard --logdir "$RUN_DIR"
'''),
    markdown('''
## Навчання

Перший запуск завантажить повний STL10. Checkpoint `last.pt` містить стан мережі, optimizer,
scheduler, AMP і історію; `best.pt` — найкращу модель за validation (включно зі стартовою точкою).
У разі обриву повтори комірки налаштування та цю комірку: завершені етапи пропускаються,
незавершена епоха повторюється. Для відновлення потрібні ті самі версії бібліотек і тип GPU.
'''),
    code('''
validation_rows = experiment.run_experiment(cfg, RUN_DIR, DATA_ROOT)
import pandas as pd
display(pd.DataFrame(validation_rows))
'''),
    code('''
# Validation-криві: доступні також після перезапуску kernel.
import pandas as pd
import matplotlib.pyplot as plt

fig, axes = plt.subplots(len(cfg.seeds), 1, figsize=(10, 4 * len(cfg.seeds)), squeeze=False)
for ax, seed in zip(axes.flat, cfg.seeds):
    seed_dir = RUN_DIR / f'seed_{seed}'
    for stage in ['baseline'] + [f'pseudo_{n:05d}' for n in cfg.pseudo_counts]:
        history = pd.read_csv(seed_dir / stage / 'history.csv')
        ax.plot(history['epoch'], history['val_acc'] * 100, label=stage)
    ax.set(title=f'Validation accuracy — seed {seed}', xlabel='Епоха всередині етапу', ylabel='Accuracy, %')
    ax.grid(alpha=0.25)
    ax.legend()
plt.tight_layout()
fig.savefig(RUN_DIR / 'validation_curves.png', dpi=160)
plt.show()
'''),
    markdown('''
## Фінальна оцінка test

Запускай після завершення **всіх** гілок та фіксації налаштувань. У кожній гілці оцінюється
checkpoint, вибраний за validation; test не бере участі у виборі. Результати кешуються.
Основне порівняння — з **контролем 0**, який отримав стільки ж кроків донавчання.
Також зберігаємо різницю з початковим baseline, per-class accuracy і передбачення для аналізу помилок.
'''),
    code('''
rows = experiment.final_evaluation(cfg, RUN_DIR, DATA_ROOT)
results = pd.DataFrame(rows)
display(results[['seed', 'stage', 'n_pseudo', 'best_val_acc', 'test_acc',
                 'gain_vs_baseline_pp', 'gain_vs_control_pp']])
'''),
    code('''
results = pd.read_csv(RUN_DIR / 'summary.csv')
branches = results[results['stage'] == 'finetune']
summary = branches.groupby('n_pseudo').agg(
    test_mean=('test_acc', 'mean'), test_std=('test_acc', 'std'),
    gain_mean=('gain_vs_control_pp', 'mean'), gain_std=('gain_vs_control_pp', 'std'),
    mean_confidence=('mean_confidence', 'mean'), n_seeds=('seed', 'nunique'),
).reset_index()
summary.to_csv(RUN_DIR / 'summary_by_count.csv', index=False)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].errorbar(summary['n_pseudo'], 100 * summary['test_mean'],
                 yerr=100 * summary['test_std'].fillna(0), marker='o', capsize=4)
baseline_acc = results.loc[results['stage'] == 'baseline', 'test_acc'].mean() * 100
axes[0].axhline(baseline_acc, linestyle='--', color='gray', label='Baseline до донавчання')
axes[0].set(ylabel='Test accuracy, %', title='Точність після донавчання')
axes[0].legend()
axes[1].errorbar(summary['n_pseudo'], summary['gain_mean'],
                 yerr=summary['gain_std'].fillna(0), marker='o', capsize=4)
axes[1].axhline(0, color='gray', linestyle='--')
axes[1].set(ylabel='Різниця, відсоткові пункти', title='Приріст проти контролю без псевдоміток')
for ax in axes:
    ax.set_xlabel('Кількість унікальних псевдоміток')
    ax.grid(alpha=0.25)
fig.suptitle(f'WideResNet-28-2, 40 міток/клас; seeds: {list(cfg.seeds)}')
plt.tight_layout()
fig.savefig(RUN_DIR / 'pseudo_amount_results.png', dpi=160)
plt.show()
display(summary)
print('За одного seed похибка між запусками невідома; error bars не оцінюються.')
print('Усі результати:', RUN_DIR)
'''),
    markdown('''
## Що залишиться на Drive

- `config.json`, `environment.json`, копія коду та `journal.md` з гіпотезою.
- `seed_*/splits.json`, передбачення teacher та окремі папки baseline / pseudo-бюджетів.
- `best.pt`, `last.pt`, `history.csv`, `tensorboard/` у кожній папці.
- Для псевдоміток: індекси, передбачені класи й упевненість у `pseudo_labels.csv`.
- `validation_summary.csv`, `summary.csv`, `summary_by_count.csv`, графіки, фінальні test-передбачення.

Після запуску допиши Result і Conclusion у `journal.md`, спираючись на виміряні числа.

Довідка: [PyTorch TensorBoard](https://docs.pytorch.org/docs/stable/tensorboard.html),
[AMP](https://docs.pytorch.org/docs/stable/notes/amp_examples.html),
[Colab і Google Drive](https://research.google.com/colaboratory/faq.html).
'''),
]
notebook = dict(cells=cells, metadata={
    'colab': {'provenance': []}, 'accelerator': 'GPU',
    'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
    'language_info': {'name': 'python'},
}, nbformat=4, nbformat_minor=4)
Path('stl10_pseudolabels_colab.ipynb').write_text(
    json.dumps(notebook, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
print(f'Created notebook: {len(cells)} cells; embedded source: {len(source.splitlines())} lines.')
