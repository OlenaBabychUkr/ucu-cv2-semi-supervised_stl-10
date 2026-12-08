"""Create an AT notebook keeping clean and FGSM validation selections separate."""
import json
from pathlib import Path


def md(s):
    return dict(cell_type='markdown', metadata={}, source=s.strip().splitlines(keepends=True))


def code(s):
    return dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=s.strip().splitlines(keepends=True))


source = Path('stl10_adversarial_selection.py').read_text(encoding='utf-8')
cells = [
    md('''# Adversarial Training: окремий вибір за clean і FGSM validation

Попередній `best_epoch=0` означає: AT не перевершив baseline **за clean accuracy**.
Це коректно для мети звичайної класифікації, але не відповідає на питання про стійкість до FGSM.

Тепер зберігаємо два checkpoints:
- `best.pt` — максимум clean validation accuracy (попереднє правило).
- `best_fgsm.pt` — максимум FGSM validation accuracy, із clean accuracy тієї самої моделі.

Спочатку перевіряємо вже збережений `last.pt` на validation **без навчання**.
У старому запуску не зберігалися ваги кожної епохи, тому знайти серед них FGSM-best заднім числом неможливо.
Для вибору FGSM-best по всій траєкторії є новий запуск від того самого baseline.
Налаштування атаки, LR, scheduler і дані залишаються як раніше; додається оцінка й другий checkpoint.
Scheduler продовжує стежити за clean accuracy. Це не гарантує покращення стійкості.
FGSM — однокрокова перевірка, не доказ стійкості до сильніших атак.
'''),
    code('''
%pip -q install tensorboard
import torch
assert torch.cuda.is_available(), 'Обери GPU у Colab.'
from google.colab import drive
from pathlib import Path
drive.mount('/content/drive')
DRIVE_ROOT = Path('/content/drive/MyDrive/cv_hw2_experiments')
DATA_ROOT = Path('/content/data')
'''),
    code('%%writefile /content/stl10_adversarial_selection.py\n' + source),
    code('''
import sys, importlib, json
import pandas as pd
if '/content' not in sys.path:
    sys.path.insert(0, '/content')
import stl10_adversarial_selection as experiment
importlib.reload(experiment)

PREVIOUS_RUN_NAME = None  # Якщо папок кілька, вкажи 'wrn_warmup_adversarial_твій_hash'.
candidates = sorted(p for p in DRIVE_ROOT.glob('wrn_warmup_adversarial_*') if (p/'config.json').exists())
if PREVIOUS_RUN_NAME is None:
    if len(candidates) != 1:
        print([p.name for p in candidates])
        raise ValueError('Вкажи потрібну папку в PREVIOUS_RUN_NAME.')
    PREVIOUS_RUN = candidates[0]
else:
    PREVIOUS_RUN = DRIVE_ROOT / PREVIOUS_RUN_NAME
old_manifest = json.loads((PREVIOUS_RUN/'config.json').read_text())
old_complete = json.loads((PREVIOUS_RUN/'training_complete.json').read_text())
cfg = experiment.Config(**{**old_manifest['config'], 'finetune_epochs': old_complete['config']['finetune_epochs']})
assert cfg.method == 'adversarial'
RUN_DIR = experiment.create_experiment(cfg, DRIVE_ROOT)
experiment.reuse_supervised_stages(cfg, RUN_DIR, PREVIOUS_RUN)
print('Новий запуск:', RUN_DIR)
'''),
    md('''## Перевірка вже навчених моделей — без повторного навчання

Порівнюємо baseline, control, clean-best AT та останню AT-модель на одній validation-вибірці.
Атака створюється окремо для кожної моделі, epsilon залишається як у твоєму запуску.
Ваги не оновлюються, test не використовується.
'''),
    code('''
audit = pd.DataFrame(experiment.audit_previous_validation(cfg, PREVIOUS_RUN, DATA_ROOT))
audit.to_csv(RUN_DIR/'previous_validation_audit.csv', index=False)
display(audit)
'''),
    md('''## Новий запуск із двома checkpoints

Baseline та supervised control скопійовані з Drive. Старі AT-ваги не використовуються як початкові.
Для першої перевірки запускаємо 15 епох. Потім `STOP_AFTER_EPOCH=None` продовжить до початкового бюджету.
Під час навчання виводяться clean і FGSM validation accuracy.
`best_val_acc` і `best_epoch` — clean-вибір; `best_val_fgsm_acc` і `best_fgsm_epoch` — FGSM-вибір.
`clean_acc_at_best_fgsm` показує ціну стійкості у звичайній accuracy.
'''),
    code('''
%load_ext tensorboard
%tensorboard --logdir "$RUN_DIR"
'''),
    code('''
STOP_AFTER_EPOCH = 15  # None — продовжити до cfg.finetune_epochs.
rows = experiment.run_experiment(cfg, RUN_DIR, DATA_ROOT, stop_after_epoch=STOP_AFTER_EPOCH)
display(pd.DataFrame(rows)[['seed', 'stage', 'best_val_acc', 'best_epoch',
                           'best_val_fgsm_acc', 'best_fgsm_epoch', 'clean_acc_at_best_fgsm', 'epochs']])
'''),
    code('''
import matplotlib.pyplot as plt
def plot_selections():
    for seed in cfg.seeds:
        directory = RUN_DIR / f'seed_{seed}/adversarial_00000'
        h = pd.read_csv(directory/'history.csv')
        clean = experiment.load_checkpoint(directory/'best.pt')
        robust = experiment.load_checkpoint(directory/'best_fgsm.pt')
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(h.epoch, h.val_acc*100, label='Clean validation')
        ax.plot(h.epoch, h.val_fgsm_acc*100, label='FGSM validation')
        ax.scatter(clean['epoch'], clean['val_acc']*100, marker='*', s=120, label='Best clean')
        ax.scatter(robust['epoch'], robust['val_fgsm_acc']*100, marker='*', s=120, label='Best FGSM')
        ax.set(xlabel='Epoch within stage', ylabel='Accuracy, %', title=f'Adversarial Training | seed {seed}')
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(RUN_DIR/f'selection_curves_seed_{seed}.png', dpi=150)
        plt.show()
plot_selections()
'''),
    md('''## Фінальний test

Лише після завершення повного бюджету й вибору налаштувань за validation.
Звіт міститиме **два рядки AT** з колонкою `checkpoint_selection`: clean_validation і fgsm_validation.
Порівнюй звичайну accuracy між методами за однаковим clean-критерієм.
FGSM-вибір — окремий аналіз стійкості; baseline/control залишаються clean-selected reference models.
Не обирай між checkpoints за test. Кеші та передбачення двох AT-моделей зберігаються окремо.
'''),
    code('''
RUN_FINAL_TEST = False
if RUN_FINAL_TEST:
    results = pd.DataFrame(experiment.final_evaluation(cfg, RUN_DIR, DATA_ROOT))
    display(results[['seed', 'stage', 'checkpoint_selection', 'best_epoch', 'best_val_acc',
                     'test_acc', 'test_fgsm_acc', 'gain_vs_control_pp']])
else:
    print('Test вимкнено. Використовуй validation для аналізу та вибору бюджету.')
print('Артефакти:', RUN_DIR)
'''),
]
nb = dict(cells=cells, metadata={'colab': {'provenance': []}, 'accelerator': 'GPU',
          'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
          'language_info': {'name': 'python'}}, nbformat=4, nbformat_minor=4)
path = Path('stl10_adversarial_selection_colab.ipynb')
path.write_text(json.dumps(nb, ensure_ascii=False, indent=1)+'\n', encoding='utf-8')
print(f'Created {path}: {len(cells)} cells.')
