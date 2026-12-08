# WideResNet experiments on STL10

Один спільний Python-код для supervised control, FixMatch, VAT, ICT, FGSM Adversarial Training і їхньої комбінації. WideResNet-28-2 навчається з нуля. Це окрема серія від frozen-feature експериментів у корені репозиторію.

## Запуск

Colab: відкрий `stl10_<method>_colab.ipynb`; для FixMatch — `stl10_fixmatch_warmup_colab.ipynb`. Для Kaggle — `stl10_combined_kaggle.ipynb`. Ноутбуки самодостатні; завантажувати `.py` поруч не потрібно. Colab зберігає результати на Drive, Kaggle — у working/outputs. Інструкції відновлення є всередині.

З кореня репозиторію, у середовищі з відповідною CUDA-версією PyTorch:

```bash
python -m pip install -r experiments/wrn_stl10/requirements.txt
python experiments/wrn_stl10/run_wrn.py --method combined --data-root data --output-root runs
python experiments/wrn_stl10/run_wrn.py --resume-run runs/wrn_revised_combined_<id> --data-root data --test
python experiments/wrn_stl10/run_wrn.py --resume-run runs/wrn_revised_combined_<id> --data-root data --error-analysis
```

Інші `--method`: `fixmatch`, `vat`, `ict`, `adversarial`. `--stop-after-epoch 15` робить коротку перевірку лише гілок методу; без нього завершується повний бюджет. `--epochs 200` при resume продовжує control і метод до 200 епох. Після запуску test розширення бюджету блокується. Змінені гіперпараметри потребують нового експерименту.

При `--import-supervised PATH` переносяться сумісні supervised baseline/control із попереднього запуску. Checkpoints містять optimizer, scheduler, AMP та ICT teacher. Не додавай `.pt` або сам STL10 у Git. При перенесенні запуску зберігай також `_shared_wrn_revised_baselines`; якщо є тільки завершені локальні snapshots, helper відновить з них cache.

## Протокол і файли

Для явного завершення перерваного **combined** без донавчання встав увесь `finalize_combined_cell.py` в одну комірку поточної сесії перед test. Вона відновлює validation-таблицю з last.pt, записує справжні budgets у `stopped_early.json` і дозволяє звичайні test/analysis-комірки. Конфігурацію та `training_complete.json` не підміняє. Після цього навчання цього запуску заблоковане в сесії. Після reconnect повтори цю комірку перед test; гіперпараметри й файли checkpoints мають залишатися незмінними. Control на 100 епох і combined на меншому бюджеті не є порівнянням за однакового числа кроків. Для тестів адаптера: `python -m unittest test_finalize_partial -v`.

- 40 training-міток/клас, додатково 100 validation-міток/клас; seed 0 за замовчуванням.
- 100 епох baseline + 100 епох control/методу, 64 кроки/епоху, L/U batch 32.
- SGD, warm-up 5 епох, ReduceLROnPlateau; checkpoint за student clean validation accuracy.
- У VAT є labeled-only контроль; у AT — додатковий checkpoint за FGSM validation accuracy.
- `stl10_consistency.py`: модель, дані, losses, train/resume/test; `stl10_error_analysis.py`: confusion matrix, приклади, GradCAM, ручна taxonomy.
- `stl10_kaggle.py`: перенесення outputs, відновлення конфігурації та шляхів; `run_wrn.py`: CLI.
- Кожна гілка має `best.pt`, `last.pt`, `history.csv`, TensorBoard events. Для TensorBoard: `tensorboard --logdir runs`.
- Error analysis обирає найкращу модель за validation **всередині одного запуску**. Для загального звіту спочатку порівняй validation різних методів. Вибір 50 помилок автоматичний, причини та висновки заповнюються людиною.

## Ноутбуки та історія

Основні: `stl10_fixmatch_warmup_colab.ipynb`, `stl10_vat_colab.ipynb`, `stl10_ict_colab.ipynb`, `stl10_adversarial_colab.ipynb`, `stl10_combined_colab.ipynb`, `stl10_combined_kaggle.ipynb`.

Історичні: `stl10_pseudolabels_colab.ipynb` (фіксовані псевдомітки), `stl10_fixmatch_colab.ipynb` і `stl10_fixmatch_augmentations_colab.ipynb` (короткий протокол), `stl10_cifar100_fixmatch_colab.ipynb` (альтернативний pretrain), `stl10_vat_bn_fix_colab.ipynb` і `stl10_adversarial_selection_colab.ipynb` (окремі прототипи виправлень). `stl10_colab.ipynb` візуалізує дані.

Runnable-ноутбуки очищено від outputs. Оригінальні виконані snapshots, які підтверджують звіт, лежать у [reports/evidence/notebooks](../../reports/evidence/notebooks). Застарілий embedded code у snapshots збережений для відтворення історії, а не як рекомендована поточна реалізація.

Окремо додано [виконаний Kaggle notebooke1cb249647.ipynb](../../reports/evidence/notebooks/notebooke1cb249647.ipynb): combined завершено після 49 епох, error analysis обрав control. Snapshot збережено разом з outputs і початковими помилками комірок; для нового запуску використовуй основний Kaggle-шаблон вище.

## Перевірка і генерація

```bash
cd experiments/wrn_stl10
python -m unittest test_stl10_consistency test_stl10_error_analysis test_stl10_kaggle -v
python build_stl10_revised_notebooks.py
python build_stl10_kaggle_notebook.py
```

Генератори запускай із цієї папки. Вони вставляють поточні модулі в основні ноутбуки; виконані версії перед перезаписом зберігаються у локальних `backups/`. Не редагуй embedded-копію як основне джерело алгоритму. Генератори історичних ноутбуків збережені для відтворення відповідних старих протоколів.

Короткий звіт: [STL10_REPORT.md](../../reports/STL10_REPORT.md). Вимірювання й provenance: [results.json](../../reports/evidence/results.json).
