"""Build a standalone Colab notebook, preserving all earlier notebooks."""
import json
from pathlib import Path


def md(text):
    return dict(cell_type='markdown', metadata={}, source=text.strip().splitlines(keepends=True))


def code(text):
    return dict(cell_type='code', metadata={}, execution_count=None, outputs=[],
                source=text.strip().splitlines(keepends=True))


source = Path('stl10_cifar100_fixmatch.py').read_text(encoding='utf-8')
cells = [
    md('''
# STL10: CIFAR-100 pretrained ResNet-32 + FixMatch + warm-up

Перший запуск: **baseline 100 епох → контроль 100 епох + FixMatch 100 епох із 2500 unlabeled**.
Обери GPU в Colab і запускай комірки послідовно. Репозиторій завантажувати не потрібно.

- 40 train-зображень/клас = 400 для навчання; окремо 100/клас = 1000 для validation.
- Готовий ResNet-32 навчений на CIFAR-100 за описом авторів, без ImageNet pretraining.
  Завантажуємо конкретний файл ваг із перевіркою hash; замінюємо head 100 → 10.
  Усі шари донавчаються. Це інша модель, ніж попередній WideResNet.
- Зберігаємо STL10 96×96 і нормалізацію з CIFAR-100 конфігурації авторів.
  Перенесення з CIFAR 32×32 на STL10 треба перевірити експериментом.
- Обидві гілки стартують із **того самого найкращого baseline**, обраного за validation.
  Контроль отримує лише справжні мітки; FixMatch — справжні мітки + weak/strong unlabeled.
- 2500 — розмір випадкового пулу U, а не кількість прийнятих псевдоміток.
  Повна серія за бажанням: 0 / 150 / 300 / 600 / 1200 / 2500.

Гіпотеза: consistency на unlabeled покращить результат проти однакового бюджету supervised-донавчання.
Приріст не гарантований. Це адаптація FixMatch із pretrained warm-start, без EMA.
Один seed — попередній результат. Зміна pretraining, архітектури та розкладу разом
не дозволяє приписати різницю з минулим запуском лише warm-up.

Джерела: [ваги й опис навчання](https://github.com/chenyaofo/pytorch-cifar-models),
[нормалізація CIFAR-100](https://github.com/chenyaofo/image-classification-codebase/blob/master/conf/cifar100.conf),
[FixMatch](https://github.com/google-research/fixmatch).
Відсутність ImageNet pretraining сама по собі не доводить відсутності дублікатів між датасетами.
'''),
    code('''
%pip -q install tensorboard
import torch
assert torch.cuda.is_available(), 'Runtime → Change runtime type → GPU'
print('PyTorch:', torch.__version__, '| GPU:', torch.cuda.get_device_name(0))
'''),
    code('''
from google.colab import drive
from pathlib import Path
drive.mount('/content/drive')
DRIVE_ROOT = Path('/content/drive/MyDrive/cv_hw2_experiments')
DATA_ROOT = Path('/content/data')
DRIVE_ROOT.mkdir(parents=True, exist_ok=True)
'''),
    md('''
## Код експерименту

Самодостатнє ядро. Налаштування змінюй у наступній комірці.
'''),
    code('%%writefile /content/stl10_cifar100_fixmatch.py\n' + source),
    code('''
import sys
import importlib
if '/content' not in sys.path:
    sys.path.insert(0, '/content')
import stl10_cifar100_fixmatch as experiment
importlib.reload(experiment)

cfg = experiment.Config(
    labels_per_class=40,
    val_per_class=100,
    unlabeled_counts=(0, 2500),  # Повна серія: (0, 150, 300, 600, 1200, 2500).
    seeds=(0,),
    baseline_epochs=100,
    finetune_epochs=100,  # Після продовження до 200 збережи тут 200 для наступного reconnect.
    steps_per_epoch=64,
    batch_size=32,
    unlabeled_batch_size=32,
    eval_batch_size=256,
    baseline_lr=0.01,
    finetune_lr=0.003,
    warmup_epochs=5,
    warmup_start_factor=0.1,
    plateau_patience=10,
    plateau_factor=0.5,
    min_lr=1e-5,
    threshold=0.95,
    lambda_u=1.0,
    workers=2,
    amp=True,
)
RUN_DIR = experiment.create_experiment(cfg, DRIVE_ROOT)
probe = experiment.make_model(pretrained=True)
print('Параметрів:', f'{sum(p.numel() for p in probe.parameters()):,}')
del probe
updates = cfg.steps_per_epoch * (cfg.baseline_epochs + len(cfg.unlabeled_counts) * cfg.finetune_epochs)
print(f'Заплановано {updates:,} кроків/seed; 1 епоха = {cfg.steps_per_epoch} sampled batches.')
print('Дані семплуються з поверненням. Епоха тут не дорівнює одному проходу по 400 зображеннях.')
'''),
    md('''
## Warm-up, scheduler і збереження

Перші **5 епох** LR лінійно зростає від 10% до заданого максимуму, на кожному успішному кроці.
Далі **ReduceLROnPlateau** зменшує LR удвічі після понад 10 епох без нового максимуму
validation accuracy, до мінімуму 1e-5. Scheduler не залежить від кінцевого числа епох:
збільшення бюджету не перезапускає warm-up і не скидає optimizer.
Правило однакове для гілок; фактичні LR можуть різнитися через їхню validation-динаміку.

Усі гілки проходять однаковий заданий бюджет без early stopping. Якщо validation погіршується,
найкращі ваги залишаються у `best.pt`; `last.pt` потрібний для продовження.
Після відключення повтори setup і навчання — відновиться остання завершена епоха.
Незавершена епоха повториться. Не запускай одну папку з двох Colab одночасно.

`finetune_epochs` можна **збільшувати** у тій самій папці до фінального test.
Інші зміни, включно з `baseline_epochs` чи набором U, створять окремий експеримент.
Baseline фіксуємо перед гілками: зміна його ваг посеред порівняння змінила б початкові умови.
'''),
    md('''
## Слабкі та сильні аугментації

Weak: crop + flip. Strong: crop + flip + RandAugment + RandomErasing.
На кожному кроці поточна модель прогнозує weak; якщо confidence ≥ 0.95,
цей клас стає ціллю strong. Псевдомітка від'єднана від градієнтів.
Loss: `CE(labelled) + mean(mask * CE(strong))`, середнє по всьому U-батчу.
'''),
    code('''
import numpy as np
import matplotlib.pyplot as plt
paths, _, _ = experiment.prepare_data(DATA_ROOT)
weak, _ = experiment.make_transforms()
strong = experiment.strong_transform()
indices = np.random.default_rng(42).choice(100000, 4, replace=False)
preview = experiment.BinaryImages(paths['unlabeled'], indices, [-1] * 4, weak)
mean = torch.tensor(experiment.MEAN)[:, None, None]
std = torch.tensor(experiment.STD)[:, None, None]
fig, axes = plt.subplots(4, 3, figsize=(8, 9))
with torch.random.fork_rng(devices=[]):
    torch.random.default_generator.manual_seed(42)
    for i in range(4):
        original = preview.image_at(i)
        variants = [original] + [
            (tf(original.copy()) * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
            for tf in (weak, strong)]
        for ax, view, title in zip(axes[i], variants, ['Original', 'Weak', 'Strong']):
            ax.imshow(view)
            ax.set_title(title)
            ax.axis('off')
plt.tight_layout()
fig.savefig(RUN_DIR / 'augmentation_preview.png', dpi=140)
plt.show()
del preview
'''),
    md('''
## TensorBoard — динаміка під час навчання

Оновлення після кожної епохи: train/validation accuracy та loss, LR, best accuracy,
mask_ratio, кількість унікальних прийнятих U-зображень і розподіл псевдокласів.
`mask_ratio` не вимірює правильність псевдоміток: справжніх міток official U немає.
'''),
    code('''
%load_ext tensorboard
%tensorboard --logdir "$RUN_DIR"
'''),
    code('''
import pandas as pd
validation_rows = experiment.run_experiment(cfg, RUN_DIR, DATA_ROOT)
display(pd.DataFrame(validation_rows))
'''),
    code('''
def plot_dynamics():
    for seed in cfg.seeds:
        seed_root = RUN_DIR / f'seed_{seed}'
        base = experiment.load_checkpoint(seed_root / 'baseline' / 'best.pt')
        fig, axes = plt.subplots(2, 3, figsize=(16, 8))
        names = ['baseline'] + [f'fixmatch_{n:05d}' for n in cfg.unlabeled_counts]
        for name in names:
            directory = seed_root / name
            if not (directory / 'history.csv').exists():
                continue
            h = pd.read_csv(directory / 'history.csv')
            label = 'supervised control' if name == 'fixmatch_00000' else name
            x, y = h['epoch'].tolist(), (h['val_acc'] * 100).tolist()
            if name != 'baseline':
                x, y = [0] + x, [100 * base['val_acc']] + y
            line, = axes[0, 0].plot(x, y, label=label)
            best = experiment.load_checkpoint(directory / 'best.pt')
            axes[0, 0].scatter(best['epoch'], 100 * best['val_acc'], marker='*', s=100,
                               color=line.get_color())
            for ax, field, scale in [
                (axes[0, 1], 'train_acc', 100), (axes[0, 2], 'lr', 1),
                (axes[1, 0], 'val_loss', 1), (axes[1, 1], 'unsupervised_loss', 1),
                (axes[1, 2], 'mask_ratio', 100)]:
                ax.plot(h['epoch'], h[field] * scale, label=label)
        titles = ['Validation accuracy, % (* best)', 'Augmented train accuracy, %', 'Learning rate',
                  'Validation cross-entropy', 'Unsupervised loss', 'Accepted U, %']
        axes[0, 2].set_yscale('log')
        for ax, title in zip(axes.flat, titles):
            ax.set(title=title, xlabel='Epoch within stage')
            ax.grid(alpha=0.25)
        axes[0, 0].legend(fontsize=8)
        fig.suptitle(f'CIFAR-100 pretrained ResNet-32 → STL10 | seed {seed}')
        plt.tight_layout()
        fig.savefig(RUN_DIR / f'dynamics_seed_{seed}.png', dpi=150)
        plt.show()
    display(pd.read_csv(RUN_DIR / 'validation_summary.csv'))

plot_dynamics()
'''),
    md('''
## Продовжити до 200+ епох, якщо validation ще покращується

Дивись на validation-криві й `best_epoch`, а не на test. Якщо обидві гілки тривалий час
не покращуються і LR вже малий, самі додаткові епохи можуть не допомогти.
Для продовження постав `EXTEND_TO = 200` (це **всього** 200, не ще 200).
Обидві гілки продовжаться з last.pt; baseline залишиться фіксованим.
Після цього збережи `finetune_epochs=200` у верхній конфігурації для наступного підключення.
За замовчуванням комірка нічого не запускає.
'''),
    code('''
from dataclasses import replace
EXTEND_TO = None  # Наприклад 200, потім 300. Рішення лише за validation.
if EXTEND_TO is not None:
    assert EXTEND_TO > cfg.finetune_epochs, 'Вкажи більшу загальну кількість епох.'
    cfg = replace(cfg, finetune_epochs=EXTEND_TO)
    resumed_dir = experiment.create_experiment(cfg, DRIVE_ROOT)
    assert resumed_dir == RUN_DIR
    validation_rows = experiment.run_experiment(cfg, RUN_DIR, DATA_ROOT)
    plot_dynamics()
else:
    print('Продовження вимкнене. Поточний бюджет:', cfg.finetune_epochs)
'''),
    md('''
## Фінальний test — після завершення вибору бюджету

Постав `RUN_FINAL_TEST = True` лише коли більше не плануєш налаштовувати цей запуск.
Обираємо best.pt за validation, тому `best_epoch=0` означає, що гілка не перевершила baseline.
Після початку test код блокує продовження цього експерименту; повторна оцінка читає кеш.
Основний результат — приріст FixMatch проти supervised control, не лише проти baseline.
'''),
    code('''
RUN_FINAL_TEST = False
if RUN_FINAL_TEST:
    results = pd.DataFrame(experiment.final_evaluation(cfg, RUN_DIR, DATA_ROOT))
    display(results[['seed', 'stage', 'n_unlabeled', 'best_epoch', 'best_val_acc',
                     'test_acc', 'gain_vs_baseline_pp', 'gain_vs_control_pp']])
    print('Один seed не дозволяє оцінити варіативність між запусками.')
else:
    print('Test поки не оцінюємо. Використовуй validation для рішення про продовження.')
print('Усі результати:', RUN_DIR)
'''),
    md('''
На Drive: конфігурація, джерело pretrained-ваг, копія коду, журнал гіпотези,
splits та індекси U, історія запитаних бюджетів, `best.pt` / `last.pt`, CSV,
TensorBoard і графіки. Після фінальної оцінки — test-метрики та передбачення.
Заповни Result / Conclusion у `journal.md` за отриманими числами.
'''),
]
notebook = dict(cells=cells, metadata={
    'colab': {'provenance': []}, 'accelerator': 'GPU',
    'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
    'language_info': {'name': 'python'},
}, nbformat=4, nbformat_minor=4)
path = Path('stl10_cifar100_fixmatch_colab.ipynb')
path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
print(f'Created {path}: {len(cells)} cells.')
