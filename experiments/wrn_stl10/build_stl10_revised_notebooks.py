"""Build four standalone methods and joint training, each with post-training analysis."""
import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path
from stl10_analysis_cells import analysis_cells


def md(s):
    return dict(cell_type='markdown', metadata={}, source=s.strip().splitlines(keepends=True))


def code(s):
    return dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=s.strip().splitlines(keepends=True))


descriptions = {
    'combined': '''
**Одна модель: FixMatch + VAT + ICT + FGSM Adversarial Training одночасно.**
`L = (1-w_adv)*CE(L) + w_adv*CE(FGSM(L)) + lambda_u*FixMatch(U) + w_vat*VAT(L+U) + w_ict(epoch)*ICT(U)`.
За замовчуванням: w_adv=0.5, lambda_u=1, w_vat=1, w_ict зростає до 10 за 5 епох.
Це початкові налаштування окремих методів, **не перевірені оптимальні ваги їхньої комбінації**.
FixMatch: незалежні weak/strong аугментації, threshold=0.95, цілі без градієнта.
VAT: float32, L2 epsilon=2 у нормалізованих координатах, batch BN без оновлення буферів.
ICT: weak U, mixup alpha=0.75, EMA teacher decay=0.99; teacher оновлюється один раз після optimizer step.
FGSM: тільки L, epsilon=4/255 у сирих пікселях. Усі loss входять в один backward/optimizer step.
Окремо логуються сирі та зважені компоненти; loss_regularizer — сума зважених компонентів.
Checkpoint і scheduler обираються за clean validation student; teacher — лише джерело цілей.
Це **одна додаткова гіпотеза**, а не чотири незалежні експерименти. Поєднання може погіршити результат.
''',
    'fixmatch': '''
**FixMatch:** weak-view дає псевдомітку без градієнта, strong-view навчається її відтворювати.
Поріг confidence=0.95, lambda_u=1; masked CE усереднюється по всьому U batch.
`loss = CE(L) + lambda_u * FixMatch(U)`. Випадковий пул U=2500, а не відбір найвпевненіших з усіх 100k.
Додано той самий error analysis, що й для інших методів. Попередні виконані ноутбуки збережено в backups.
''',
    'vat': '''
**Виправлення VAT:** ціль, пошук збурення та фінальний VAT-loss використовують batch-статистики BN.
Running mean/variance/counters під час цих допоміжних проходів не оновлюються; режими шарів відновлюються.
Це усуває різницю train/eval-нормалізації між supervised і VAT-проходами; користь треба перевірити на validation.
`loss = CE(L) + vat_weight * KL(p(x).detach() || p(x+r))` для L+U, або тільки L у `vat_00000`.
Epsilon=2 — L2 у нормалізованих координатах по всьому зображенню; xi=0.001, weight=1.
VAT виконується у float32. Значення параметрів залишаються як у попередньому запуску.
Нові метрики: train accuracy в eval-mode, кількість передбачених класів, частка домінантного класу.
[Підхід до BN у VAT-pytorch](https://github.com/lyakaap/VAT-pytorch/blob/master/vat.py).
''',
    'ict': '''
**ICT:** EMA teacher передбачає soft-targets для U; картинки і цілі змішуються з однаковим λ.
`loss = CE(L) + weight(epoch) * MSE(student(mix(U)), mix(teacher(U)))`.
MSE усереднюється по batch і класах; λ ~ Beta(0.75,0.75), максимальна вага=10, ramp-up=5 епох.
EMA decay=0.99; teacher не отримує градієнтів, його BN-буфери копіюються зі student.

**Підтвердженої помилки алгоритму ICT не знайдено.** У старому запуску validation поступово знижувалася,
тому не застосовуємо до ICT виправлення VAT навмання. Додано окремі validation-метрики teacher/student,
перевірку старого last.pt, train accuracy у eval-mode та розподіл прогнозів.
Checkpoint і scheduler як раніше обираються за student clean validation accuracy.
Teacher-метрики лише діагностичні. За бажанням `ICT_WEIGHT_OVERRIDE=1.0` запускає окрему гіпотезу
зі слабшою регуляризацією; за замовчуванням вага не змінюється.
[Стаття ICT](https://arxiv.org/abs/1903.03825).
''',
    'adversarial': '''
**Adversarial Training:** лише розмічені дані, без U; FGSM epsilon=4/255 у сирих пікселях [0,1].
`loss = 0.5 * CE(clean,y) + 0.5 * CE(FGSM(clean),y)`.
Пошук атаки в eval-mode із градієнтом лише по входу; атаковані пікселі обмежені [0,1].

Тепер зберігаються **два checkpoints**: `best.pt` за clean validation accuracy і `best_fgsm.pt`
за FGSM validation accuracy. `best_epoch=0` у clean-виборі не доводить відсутності приросту стійкості.
Scheduler залишається за clean accuracy. Звичайне порівняння з іншими методами використовує clean-best;
FGSM-best — окремий аналіз, із зазначенням clean accuracy цієї ж моделі.
Старий last.pt можна перевірити без повторного навчання. Відновити найкращу FGSM-епоху старого запуску
неможливо, якщо її ваги не були збережені. FGSM-оцінка не доводить стійкості до сильніших атак.
''',
}


def save_notebook(path, notebook):
    # Preserve user-generated outputs and any additional cells before regeneration.
    if path.exists():
        previous = json.loads(path.read_text(encoding='utf-8'))
        if any(c.get('execution_count') is not None or c.get('outputs') for c in previous['cells']):
            digest = hashlib.sha256(path.read_bytes()).hexdigest()[:10]
            folder = Path('backups') / f'executed_notebooks_{datetime.now():%Y%m%d}_{digest}'
            folder.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, folder/path.name)
            print('Preserved executed notebook:', folder/path.name)
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1)+'\n', encoding='utf-8')


source = Path('stl10_consistency.py').read_text(encoding='utf-8')
for method, description in descriptions.items():
    cells = [
        md(f'''# STL10 — {method.upper()} · оновлений основний ноутбук

**WideResNet-28-2 з нуля**, 40 train-міток/клас; окремо 100 validation-міток/клас.
Параметри та supervised checkpoints попереднього запуску можна підхопити з Drive.
Старі результати залишаються окремо, нові зберігаються у `wrn_revised_{method}_*`.

{description}

Це адаптації методів після supervised baseline, не точне відтворення статей.
Однакова кількість кроків не означає однакового GPU-часу. Один seed — попередній результат.
Користь методу перевіряємо проти supervised control; для VAT також проти VAT лише на L.
'''),
        code('''
%pip -q install tensorboard ipywidgets
import torch
assert torch.cuda.is_available(), 'Runtime → Change runtime type → GPU'
print(torch.__version__, torch.cuda.get_device_name(0))
from google.colab import drive
from pathlib import Path
drive.mount('/content/drive')
DRIVE_ROOT = Path('/content/drive/MyDrive/cv_hw2_experiments')
DATA_ROOT = Path('/content/data')
DRIVE_ROOT.mkdir(parents=True, exist_ok=True)
'''),
        md('''## Самодостатній код

Не потрібно завантажувати окремі Python-файли. Код однаковий у всіх оновлених ноутбуках.
Запускай їх по черзі в одному DRIVE_ROOT — спільні baseline/control повторно використовуються.
'''),
        code('%%writefile /content/stl10_consistency.py\n' + source),
        md('''## Налаштування та попередній запуск

`PREVIOUS_RUN_NAME='auto'`: шукаємо стару папку відповідного методу `wrn_warmup_*`.
Для COMBINED шукаємо попередній FixMatch і переносимо лише supervised baseline/control.
Якщо папок кілька, буде виведено список: вкажи потрібну назву й повтори комірку.
Якщо старого запуску немає, baseline і контроль навчатимуться з нуля.
`None` явно вимикає імпорт. Можна також вказати назву іншої сумісної папки вручну.

При імпорті зберігаємо попередні дані, параметри та бюджет; переносимо **лише supervised baseline/control**.
Метод починається від baseline best.pt, а не від невдалого last.pt.
Імпорт перевіряє конфігурацію, splits і checkpoints та записує їх походження.
'''),
        code(f'''
import sys, importlib, json
import pandas as pd
from dataclasses import replace
if '/content' not in sys.path:
    sys.path.insert(0, '/content')
import stl10_consistency as experiment
importlib.reload(experiment)

METHOD = '{method}'
PREVIOUS_RUN_NAME = 'auto'  # Або конкретна назва папки; None — новий baseline.
ICT_WEIGHT_OVERRIDE = None  # Тільки для ICT: 1.0 — окремий експеримент; None — без зміни.
PREVIOUS_RUN = None
if PREVIOUS_RUN_NAME == 'auto':
    source_method = 'fixmatch' if METHOD == 'combined' else METHOD
    candidates = sorted(p for p in DRIVE_ROOT.glob(f'wrn_warmup_{{source_method}}_*') if (p/'config.json').exists())
    if len(candidates) > 1:
        print([p.name for p in candidates])
        raise ValueError('Вкажи потрібну папку в PREVIOUS_RUN_NAME.')
    if candidates:
        PREVIOUS_RUN = candidates[0]
elif PREVIOUS_RUN_NAME is not None:
    PREVIOUS_RUN = DRIVE_ROOT / PREVIOUS_RUN_NAME

if PREVIOUS_RUN is not None:
    manifest = json.loads((PREVIOUS_RUN/'config.json').read_text())
    values = dict(manifest['config'])
    targets = PREVIOUS_RUN/'epoch_targets.json'
    values.setdefault('finetune_epochs', 100)
    if targets.exists():
        values['finetune_epochs'] = json.loads(targets.read_text())[-1]['finetune_epochs']
    if METHOD != 'combined':
        assert values['method'] == METHOD, 'Обери папку цього методу.'
    else:
        values.update(method='combined', unlabeled_counts=(2500,))
    cfg = experiment.Config(**values)
else:
    cfg = experiment.Config(method=METHOD, unlabeled_counts=() if METHOD == 'adversarial' else (2500,),
                            baseline_epochs=100, finetune_epochs=100, warmup_epochs=5)

if METHOD == 'ict' and ICT_WEIGHT_OVERRIDE is not None:
    cfg = replace(cfg, ict_weight=ICT_WEIGHT_OVERRIDE)
RUN_DIR = experiment.create_experiment(cfg, DRIVE_ROOT)
if PREVIOUS_RUN is not None:
    experiment.reuse_supervised_stages(cfg, RUN_DIR, PREVIOUS_RUN)
print('Папка:', RUN_DIR)
print('Конфігурація:', cfg)
print('Гілки:', experiment.stage_plan(cfg))
'''),
        md('''## Перевірити вже збережені моделі без навчання

Порівнюємо попередні best.pt та last.pt на validation. Для ICT також перевіряємо EMA teacher із last.pt;
для Adversarial Training — clean і FGSM accuracy. Test не використовується, ваги не оновлюються.
'''),
        code('''
if PREVIOUS_RUN is not None:
    audit = pd.DataFrame(experiment.audit_previous_validation(cfg, PREVIOUS_RUN, DATA_ROOT))
    audit.to_csv(RUN_DIR/'previous_validation_audit.csv', index=False)
    display(audit)
else:
    print('Попереднього запуску немає; перевірку пропущено.')
'''),
        md('''## Навчання: спочатку коротка перевірка

`STOP_AFTER_EPOCH=15` обмежує **гілки методу**, але не baseline/control.
Після перевірки постав `None` і повтори training-комірку — продовжиться до початкового бюджету.
Повторний запуск з тим самим лімітом не додає зайву епоху. Незавершена епоха після відключення повториться.
Зберігаються optimizer, scheduler, AMP та ICT teacher. Warm-up: 5 епох за замовчуванням;
потім ReduceLROnPlateau за clean validation accuracy. Early stopping тут немає.
Проміжні 15 епох не порівнюй як фінальний результат зі 100 епохами іншого методу.
'''),
        code('''
%load_ext tensorboard
%tensorboard --logdir "$RUN_DIR"
'''),
        code('''
STOP_AFTER_EPOCH = 15  # None — повний бюджет cfg.finetune_epochs.
rows = experiment.run_experiment(cfg, RUN_DIR, DATA_ROOT, stop_after_epoch=STOP_AFTER_EPOCH)
display(pd.DataFrame(rows))
'''),
        md('''## Динаміка

`train_eval_acc` — ті самі розмічені дані у eval-mode без аугментацій.
Розрив із train accuracy — діагностичний сигнал, не самостійний доказ причини.
`val_dominant_class_fraction≈1` і `val_predicted_classes=1` означають майже постійну відповідь одним класом.
ICT оцінює teacher тільки для діагностики; checkpoint залишається student.
'''),
        code('''
import matplotlib.pyplot as plt
def plot_dynamics():
    validation = pd.read_csv(RUN_DIR/'validation_summary.csv')
    for seed in cfg.seeds:
        fig, axes = plt.subplots(2, 3, figsize=(16, 8))
        base = experiment.load_checkpoint(RUN_DIR/f'seed_{seed}/baseline/best.pt')
        for row in validation[validation.seed == seed].itertuples():
            directory = (RUN_DIR/row.checkpoint).parent
            h = pd.read_csv(directory/'history.csv')
            x, y = h.epoch.tolist(), (h.val_acc*100).tolist()
            if row.stage != 'baseline':
                x, y = [0]+x, [100*base['val_acc']]+y
            line, = axes[0,0].plot(x, y, label=row.stage)
            best = experiment.load_checkpoint(directory/'best.pt')
            axes[0,0].scatter(best['epoch'], best['val_acc']*100, marker='*', s=100, color=line.get_color())
            axes[0,1].plot(h.epoch, h.train_acc*100, '--', label=f'{row.stage} train')
            if 'train_eval_acc' in h and h.train_eval_acc.notna().any():
                axes[0,1].plot(h.epoch, h.train_eval_acc*100, label=f'{row.stage} eval')
            axes[0,2].plot(h.epoch, h.lr, label=row.stage)
            axes[1,0].plot(h.epoch, h.loss_supervised, label=f'{row.stage} supervised')
            if row.method != 'supervised':
                axes[1,0].plot(h.epoch, h.loss_regularizer, '--', label=f'{row.stage} regularizer')
                if cfg.method == 'adversarial':
                    axes[1,1].plot(h.epoch, h.val_acc*100, label='Clean validation')
                    axes[1,1].plot(h.epoch, h.val_fgsm_acc*100, label='FGSM validation')
                    robust = experiment.load_checkpoint(directory/'best_fgsm.pt')
                    axes[1,1].scatter(robust['epoch'], robust['val_fgsm_acc']*100, marker='*', s=100)
                elif cfg.method == 'ict':
                    axes[1,1].plot(h.epoch, h.val_acc*100, label=f'{row.stage} student')
                    axes[1,1].plot(h.epoch, h.teacher_val_acc*100, label=f'{row.stage} teacher')
                else:
                    axes[1,1].plot(h.epoch, h.val_dominant_class_fraction*100, label=row.stage)
                axes[1,2].plot(h.epoch, h.val_predicted_classes, label=row.stage)
        special = 'Clean / FGSM validation, %' if cfg.method == 'adversarial' else (
            'Student / teacher validation, %' if cfg.method == 'ict' else 'Dominant predicted class, %')
        titles = ['Validation accuracy, % (* clean best)', 'Labelled train accuracy, %', 'Learning rate',
                  'Training losses (different scales)', special, 'Predicted classes on validation']
        axes[0,2].set_yscale('log')
        axes[1,2].set_ylim(0, 10.5)
        for ax, title in zip(axes.flat, titles):
            ax.set(title=title, xlabel='Epoch within stage')
            ax.grid(alpha=0.25)
            if ax.lines:
                ax.legend(fontsize=6)
        fig.suptitle(f'WideResNet from scratch | {cfg.method.upper()} | seed {seed}')
        fig.tight_layout()
        fig.savefig(RUN_DIR/f'dynamics_seed_{seed}.png', dpi=150)
        plt.show()
    display(validation)
plot_dynamics()
'''),
        md('''## Збільшити загальний бюджет після завершення короткої перевірки

Для завершення початкових 100 епох достатньо `STOP_AFTER_EPOCH=None` у training-комірці.
`EXTEND_TO=200` нижче — окреме продовження понад початковий бюджет, без скидання стану.
Продовжуються контроль та всі гілки методу; baseline фіксований. Рішення — лише за validation.
Для наступного reconnect після продовження віднови `finetune_epochs=200` у конфігурації перед create_experiment.
'''),
        code('''
EXTEND_TO = None
if EXTEND_TO is not None:
    assert EXTEND_TO > cfg.finetune_epochs
    cfg = replace(cfg, finetune_epochs=EXTEND_TO)
    assert experiment.create_experiment(cfg, DRIVE_ROOT) == RUN_DIR
    rows = experiment.run_experiment(cfg, RUN_DIR, DATA_ROOT)
    plot_dynamics()
'''),
        md('''## Фінальний test

Лише після повного бюджету всіх гілок та фіксації налаштувань. На короткій перевірці код відмовиться оцінювати test.
Основне порівняння використовує clean-selected checkpoints для всіх методів.
AT додатково має рядок `fgsm_validation`: окрема оцінка стійкості, не заміна clean-порівняння.
Baseline/control для цього додаткового аналізу залишаються clean-selected reference models.
Кеші двох AT-checkpoints розділені. Після початку test продовження цього запуску блокується.
'''),
        code('''
RUN_FINAL_TEST = False
if RUN_FINAL_TEST:
    results = pd.DataFrame(experiment.final_evaluation(cfg, RUN_DIR, DATA_ROOT))
    display(results[['seed', 'stage', 'checkpoint_selection', 'best_epoch', 'best_val_acc',
                     'test_acc', 'test_fgsm_acc', 'gain_vs_control_pp', 'gain_vs_vat_labeled_only_pp']])
else:
    print('Test вимкнений. Аналізуй validation перед остаточним порівнянням.')
print('Артефакти:', RUN_DIR)
'''),
    ]
    if method == 'combined':
        cells.insert(13, md('''### Внесок кожного loss

Зважені величини показують внесок у числовий loss, але не вимірюють величину чи напрям градієнтів.
Якщо один компонент великий, це ще не доводить, що він корисний або шкідливий.
Зміни ваг створюють окремий запуск: порівнюй за validation, а не за test.
'''))
        cells.insert(14, code('''
for seed in cfg.seeds:
    for n in cfg.unlabeled_counts:
        h = pd.read_csv(RUN_DIR/f'seed_{seed}/combined_{n:05d}/history.csv')
        fig, axes = plt.subplots(1, 2, figsize=(14, 4))
        for term in ['fixmatch', 'vat', 'ict', 'adversarial']:
            axes[0].plot(h.epoch, h[f'loss_{term}'], label=term)
            axes[1].plot(h.epoch, h[f'loss_{term}_weighted'], label=term)
        axes[1].plot(h.epoch, h.loss_clean_weighted, label='clean CE')
        for ax, title in zip(axes, ['Raw component losses', 'Weighted contributions']):
            ax.set(xlabel='Epoch', ylabel='Loss', title=title)
            ax.legend()
            ax.grid(alpha=.25)
        fig.tight_layout()
        fig.savefig(RUN_DIR/f'joint_losses_seed_{seed}_u{n}.png', dpi=150)
        plt.show()
'''))
    cells.extend(analysis_cells(md, code))
    nb = dict(cells=cells, metadata={'colab': {'provenance': []}, 'accelerator': 'GPU',
              'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
              'language_info': {'name': 'python'}}, nbformat=4, nbformat_minor=4)
    path = Path('stl10_fixmatch_warmup_colab.ipynb' if method == 'fixmatch' else f'stl10_{method}_colab.ipynb')
    save_notebook(path, nb)
    print(path, len(cells), 'cells')
