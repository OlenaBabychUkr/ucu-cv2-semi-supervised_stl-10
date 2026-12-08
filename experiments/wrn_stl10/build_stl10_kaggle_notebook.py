"""Build a standalone Kaggle adaptation without modifying the Colab notebook."""
import copy
import hashlib
import json
import shutil
from pathlib import Path


def cell(kind, source):
    value = dict(cell_type=kind, metadata={}, source=source.strip().splitlines(keepends=True))
    if kind == 'code':
        value.update(execution_count=None, outputs=[])
    return value


def build():
    notebook = copy.deepcopy(json.loads(Path('stl10_combined_colab.ipynb').read_text(encoding='utf-8')))
    cells = []
    for original in notebook['cells']:
        kind, source = original['cell_type'], ''.join(original['source'])
        if kind == 'markdown':
            source = source.replace('з Drive', 'зі збережених outputs').replace('на Drive', 'у outputs')
            source = source.replace('DRIVE_ROOT', 'OUTPUT_ROOT')
            if source.startswith('# STL10'):
                source = '''# STL10 · Kaggle · FixMatch + VAT + ICT + Adversarial Training

Імпортуй цей `.ipynb` у Kaggle Notebook. У Session options увімкни **GPU** та **Internet**
(Internet потрібен для завантаження STL10 або відсутніх пакетів).
Код використовує **одну GPU**, навіть коли доступні дві T4.

Результати, checkpoints, TensorBoard events і error analysis: `/kaggle/working/cv_hw2_experiments`.
Збережи версію **з outputs**, щоб перенести результати в наступну сесію через Add Input.
`Save & Run All` запускає ноутбук у новій сесії; для продовження додай попередні outputs як Input
і вкажи `RESTORE_OUTPUTS_FROM` нижче. Quick Save має включати збереження outputs.
[Офіційна документація Kaggle](https://www.kaggle.com/docs/notebooks).

''' + source.split('\n', 1)[1]
            elif source.startswith('## Налаштування та попередній запуск'):
                source = '''## Налаштування та відновлення

Новий запуск: залиш усі шляхи `None`. STL10 завантажиться у тимчасову папку `/tmp/stl10_data`.
Альтернатива: додай повністю розпакований офіційний STL10 через Add Input;
`STL10_SOURCE` — папка, що містить `stl10_binary`, або сама `stl10_binary`.
Один такий Input знайдеться автоматично. JPG/PNG-версія датасету тут не підтримується.

Відновлення Kaggle: додай outputs минулої версії через Add Input та вкажи
`RESTORE_OUTPUTS_FROM='/kaggle/input/<...>/cv_hw2_experiments'`.
Копіюється вся папка, включно зі спільним baseline/control. `RESUME_RUN_NAME='auto'` обирає
єдиний combined-запуск; за кількох буде список для явного вибору.
Це продовження optimizer/scheduler/teacher, а не повторний старт методу.
Різниця GPU/версій бібліотек записується; побітова тотожність після зміни середовища не гарантується.

Перенесення supervised baseline/control з Colab: додай його папку як Input і вкажи `SUPERVISED_SOURCE`.
Цей режим переносить лише supervised стадії та починає combined від baseline.
Не використовуй одночасно `SUPERVISED_SOURCE` і відновлення combined.
'''
            elif source.startswith('## Навчання:'):
                source = '''## Навчання

За замовчуванням `STOP_AFTER_EPOCH=None`: 100 епох baseline, 100 control і 100 combined.
Готові сумісні checkpoints повторно використовуються. Для короткої перевірки combined постав `15`;
цей ліміт не скорочує baseline/control. Потім поверни `None` для продовження.
Зберігаються optimizer, scheduler, AMP та EMA teacher. Warm-up 5 епох, далі ReduceLROnPlateau.
Checkpoints пишуться після кожної епохи; незавершена епоха повторюється після відновлення.
'''
            elif source.startswith('## Збільшити загальний бюджет'):
                source = '''## За потреби продовжити понад початковий бюджет

`EXTEND_TO=200` продовжує control і combined без скидання стану; baseline залишається фіксованим.
Рішення приймай лише за validation і до запуску test. Після reconnect новий бюджет зчитується з outputs.
'''
        elif 'drive.mount(' in source:
            source = '''import sys, importlib.util, subprocess
from pathlib import Path
import torch
assert torch.cuda.is_available(), 'Kaggle Session options → Accelerator → GPU'
print('GPU:', torch.cuda.get_device_name(0), '| devices:', torch.cuda.device_count(), '| using cuda:0')
missing = [name for name in ['tensorboard', 'ipywidgets', 'pandas', 'matplotlib']
           if importlib.util.find_spec(name) is None]
if missing:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', *missing])
OUTPUT_ROOT = Path('/kaggle/working/cv_hw2_experiments')
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
'''
        elif source.startswith('%%writefile'):
            filename = source.splitlines()[0].split('/')[-1]
            source = f'%%writefile /kaggle/working/{filename}\n' + Path(filename).read_text(encoding='utf-8')
        elif "METHOD = 'combined'" in source:
            source = '''import sys, importlib, json
import pandas as pd
from dataclasses import replace
from IPython.display import display
if '/kaggle/working' not in sys.path:
    sys.path.insert(0, '/kaggle/working')
import stl10_consistency as experiment
import stl10_kaggle as kaggle_runtime
importlib.reload(experiment)
importlib.reload(kaggle_runtime)

STL10_SOURCE = None
RESTORE_OUTPUTS_FROM = None  # '/kaggle/input/<previous-output>/cv_hw2_experiments'
RESUME_RUN_NAME = 'auto'     # Або назва wrn_revised_combined_...; None — створення за конфігурацією.
SUPERVISED_SOURCE = None    # '/kaggle/input/<colab-run>/wrn_warmup_fixmatch_...'
PREVIOUS_RUN = None

if RESTORE_OUTPUTS_FROM is not None:
    if SUPERVISED_SOURCE is not None:
        raise ValueError('Choose combined restore OR supervised import.')
    kaggle_runtime.restore_outputs(RESTORE_OUTPUTS_FROM, OUTPUT_ROOT)
DATA_ROOT = kaggle_runtime.select_data_root(STL10_SOURCE)
if DATA_ROOT != Path('/tmp/stl10_data'):
    # Fail early for incomplete read-only inputs, before the downloader tries to write there.
    from torchvision.datasets import STL10
    STL10(str(DATA_ROOT), split='train', download=False)
    assert (DATA_ROOT/'stl10_binary/unlabeled_X.bin').exists(), 'Input must include official unlabeled data.'

candidates = sorted(p.parent for p in OUTPUT_ROOT.glob('wrn_revised_combined_*/config.json'))
resume = None
if RESUME_RUN_NAME == 'auto':
    if len(candidates) > 1:
        raise ValueError(f'Choose RESUME_RUN_NAME: {[p.name for p in candidates]}')
    resume = candidates[0] if candidates else None
elif RESUME_RUN_NAME is not None:
    resume = OUTPUT_ROOT/RESUME_RUN_NAME
    if not (resume/'config.json').is_file():
        raise FileNotFoundError(resume)

if resume is not None:
    if SUPERVISED_SOURCE is not None:
        raise ValueError('A combined run already exists. Remove SUPERVISED_SOURCE to resume it.')
    cfg = kaggle_runtime.config_from_run(resume)
    RUN_DIR = kaggle_runtime.resume_run(cfg, resume, OUTPUT_ROOT)
else:
    cfg = experiment.Config(method='combined', unlabeled_counts=(2500,),
                            baseline_epochs=100, finetune_epochs=100, warmup_epochs=5)
    if SUPERVISED_SOURCE is not None:
        PREVIOUS_RUN = Path(SUPERVISED_SOURCE)
        cfg = replace(kaggle_runtime.config_from_run(PREVIOUS_RUN), method='combined', unlabeled_counts=(2500,))
    # Для окремої гіпотези зміни ваги тут ДО create_experiment, наприклад:
    # cfg = replace(cfg, ict_weight=1.0)
    RUN_DIR = experiment.create_experiment(cfg, OUTPUT_ROOT)
    if PREVIOUS_RUN is not None:
        experiment.reuse_supervised_stages(cfg, RUN_DIR, PREVIOUS_RUN)
print('Data:', DATA_ROOT)
print('Results:', RUN_DIR)
print('Config:', cfg)
'''
        elif '%tensorboard' in source:
            source = '''# TensorBoard event-файли зберігаються у кожній seed/stage/tensorboard.
# Динаміка нижче відображається matplotlib прямо в Kaggle.
# Після завантаження outputs відкрий TensorBoard локально:
# tensorboard --logdir ./cv_hw2_experiments
print('TensorBoard logs:', list(RUN_DIR.glob('seed_*/*/tensorboard')))
'''
        elif 'STOP_AFTER_EPOCH = 15' in source:
            source = source.replace('STOP_AFTER_EPOCH = 15', 'STOP_AFTER_EPOCH = None')
        elif 'EXTEND_TO = None' in source:
            source = source.replace('assert experiment.create_experiment(cfg, DRIVE_ROOT) == RUN_DIR',
                                    'kaggle_runtime.resume_run(cfg, RUN_DIR, OUTPUT_ROOT)')
        elif 'from google.colab import output' in source:
            source = source.replace('    from google.colab import output\n    output.enable_custom_widget_manager()\n', '')
        cells.append(cell(kind, source))
        if kind == 'code' and source.startswith('%%writefile /kaggle/working/stl10_consistency.py'):
            cells.append(cell('code', '%%writefile /kaggle/working/stl10_kaggle.py\n' +
                              Path('stl10_kaggle.py').read_text(encoding='utf-8')))
    cells.append(cell('markdown', '''## Збереження результатів

Зберігай версію з outputs після навчання **і після ручної розмітки помилок**.
У `/kaggle/working/cv_hw2_experiments` є також `_shared_wrn_revised_baselines`: перенось усю папку,
щоб відновлювати незавершені supervised стадії. Сам датасет у `/tmp` не входить до outputs.
Опційний ZIP нижче дозволяє завантажити всі checkpoints, логи й error analysis одним файлом.
'''))
    cells.append(cell('code', '''EXPORT_ZIP = False
if EXPORT_ZIP:
    import shutil
    archive = shutil.make_archive('/kaggle/working/cv_hw2_results', 'zip',
                                  root_dir=OUTPUT_ROOT.parent, base_dir=OUTPUT_ROOT.name)
    print('Download from notebook outputs:', archive)
print('Save outputs:', OUTPUT_ROOT)
'''))
    notebook['cells'] = cells
    notebook['metadata'] = dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'),
                                language_info=dict(name='python'))
    path = Path('stl10_combined_kaggle.ipynb')
    if path.exists():
        previous = json.loads(path.read_text(encoding='utf-8'))
        if any(c.get('outputs') or c.get('execution_count') is not None for c in previous['cells']):
            backup = Path('backups')/f'kaggle_{hashlib.sha256(path.read_bytes()).hexdigest()[:12]}'
            backup.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, backup/path.name)
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1)+'\n', encoding='utf-8')
    print(path, len(cells), 'cells')


if __name__ == '__main__':
    build()
