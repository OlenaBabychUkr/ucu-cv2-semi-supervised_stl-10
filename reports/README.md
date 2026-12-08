# Звіт та джерела вимірювань

- `STL10_REPORT.md` — односторінковий звіт українською: протокол, методи, результати та короткий error analysis.
- `STL10_REPORT.html` — той самий звіт для офлайн-перегляду та друку на одній сторінці A4. Повні рисунки збережені в `figures/`.
- `evidence/notebooks/` — виконані snapshots, які підтверджують числа. Частина відновлена з локальних backups; вони не видаються за запуск оновленого коду.
- `evidence/extracted_outputs.json` — таблиці та текстові логи з номерами комірок і SHA256 ноутбуків.
- `evidence/results.json` / `.csv` — 31 рядок із семи snapshots: попередні 28 test-рядків та 3 рядки combined-запуску. Для combined і його baseline відсутні відображені test-метрики позначені `null`, а не підставлені з інших запусків. Протоколи 30+10, 100+100 і combined 49/control 100 розділені.
- `evidence/notebook_inventory.json` — стан усіх 14 ноутбуків на момент інтеграції.
- `evidence/notebooks/notebooke1cb249647.ipynb` — незмінений виконаний Kaggle snapshot: 49 епох combined, явне раннє завершення та error analysis control. Це історія сесії, не шаблон для послідовного Run All.
- `evidence/combined_progress.json` — validation-логи всіх трьох стадій, точність обмежена округленням консольного виводу; `combined_figure_provenance.json` — походження п’яти рисунків цього запуску.
- `figures/` — оригінальні зображення з executed output error analysis. Вони належать control, а не AT/FixMatch.
- `evidence/control_confusion_transcribed.json` — ручна транскрипція матриці з рисунка; суми рядків і accuracy перевірені.

Відновити таблиці, рисунки та HTML з наявних snapshots:

```bash
python reports/build_report.py
python reports/build_report.py --standalone /path/to/STL10_REPORT.html
```

Скрипт не навчає моделі й не заповнює людські висновки. Для нових результатів додай окремий executed snapshot, онови зіставлення джерел у `build_report.py` та текст Markdown. В HTML використано простий renderer для конструкцій цього звіту.

У snapshot Adversarial таблиці навчання й test уже завершені, але комірка старого графіка досі містить результат 15 епох. Для таблиці звіту обрано завершену validation-таблицю на 100 епох та фінальний test, а старий графік не використано.

Combined завершено на фактичному бюджеті 49 епох; для повноти його test-таблицю можна додати зі збереженого `summary.csv`. Також бракує вимірювань виправленого VAT, error analysis найкращого FixMatch checkpoint і справжніх підрахунків ручної taxonomy щонайменше 50 помилок. Жодних категорій або відсутніх метрик автоматично не вигадано.
