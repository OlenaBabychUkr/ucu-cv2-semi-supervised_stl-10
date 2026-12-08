"""Notebook cells shared by all standalone Colab notebooks."""
from pathlib import Path


def analysis_cells(md, code):
    source = Path('stl10_error_analysis.py').read_text(encoding='utf-8')
    return [
        md('''## 2.2 Error analysis — найкраща модель за validation

Після фіксації всіх налаштувань постав `RUN_ERROR_ANALYSIS=True`.
Обираємо найкращий clean-validation checkpoint серед baseline, control і гілок цього запуску
для **заздалегідь обраного seed**. Це може бути baseline/control, якщо метод його не перевершив.
Не обираємо модель або seed за test. Після перегляду test не налаштовуй на ньому метод.
Для вибору між різними методами спочатку порівняй їхні validation-таблиці за однакового протоколу,
а фінальний аналіз виконай у ноутбуці переможця; цей блок сам не шукає інші папки.

Блок зберігає confusion matrix (кількості та нормовані рядки), приклади найчастіших плутанин,
окрему випадкову вибірку **50 помилок** і GradCAM для 3 правильних та 3 неправильних прогнозів.
GradCAM показує карту для передбаченого та справжнього класів; це не доказ причинного пояснення.
[Grad-CAM: original paper](https://arxiv.org/abs/1610.02391).
'''),
        code('%%writefile /content/stl10_error_analysis.py\n' + source),
        code('''
import stl10_error_analysis as error_analysis
import matplotlib.pyplot as plt
importlib.reload(error_analysis)
RUN_ERROR_ANALYSIS = False
ANALYSIS_SEED = cfg.seeds[0]  # Визнач до перегляду test; не шукай найкращий seed.
analysis = None
if RUN_ERROR_ANALYSIS:
    analysis = error_analysis.run_analysis(cfg, RUN_DIR, DATA_ROOT, seed=ANALYSIS_SEED, sample_size=50)
else:
    print('Error analysis вимкнений до завершення навчання та фіксації протоколу.')
'''),
        md('''### Error taxonomy: переглянути й розмітити 50 помилок

**Одна основна категорія на кожну помилку.** Якщо є кілька причин, обери основну й допиши інші в нотатці.
Неоднозначна мітка не означає доведену помилку датасету. `other_uncertain` — коректний вибір,
коли причину визначити неможливо. Припущення про фон позначай як припущення.
Натискай «Зберегти → далі»: CSV одразу записується на Drive й підхоплюється після reconnect.
Сторінки `taxonomy_page_*.png` дозволяють перегляд без widgets; тоді заповни колонки
`category` та `note` у `error_taxonomy.csv`, не змінюючи індекси та мітки.
Ключі категорій наведені нижче. Галерея типових плутанин і випадкова вибірка для підрахунків різні.
'''),
        code('''
if analysis is not None:
    display(pd.DataFrame(list(error_analysis.CATEGORIES.items()), columns=['category', 'description']))
    from google.colab import output
    output.enable_custom_widget_manager()
    error_analysis.annotation_widget(analysis)
'''),
        code('''
COUNT_REVIEWED_ERRORS = False  # True після заповнення всіх 50 категорій.
if analysis is not None and COUNT_REVIEWED_ERRORS:
    counts = pd.DataFrame(error_analysis.taxonomy_counts(analysis, require_complete=True))
    display(counts)
    ax = counts.set_index('category')['count'].plot.bar(figsize=(10, 4), ylabel='Errors in reviewed sample')
    ax.figure.tight_layout()
    ax.figure.savefig(analysis['folder']/'taxonomy_counts.png', dpi=150)
    plt.show()
'''),
        md('''### Неочікуваний результат та обмеження

Заповни висновок **після отримання фактичних результатів**: що очікувалось, що виміряно,
яка можлива причина та як її перевірити. Пояснення — гіпотеза, не встановлений факт.
Укажи конкретні рядки/числа з `summary.csv`, `history.csv` або error analysis.

Обмеження, які слід перевірити для свого запуску:
- Один seed не оцінює розкид між запусками; 50 помилок — лише вибірка, не всі причини помилок.
- 400 train-міток **і ще 1000 validation-міток**; це не експеримент із 400 мітками загалом.
- Малий пул U не показує ефекту всіх 100 000 зображень; U може містити сторонні класи.
- Однакові кроки не означають однаковий GPU-час. FGSM не доводить стійкості до сильніших атак.
- Спільний loss не дозволяє встановити внесок кожного методу без окремих порівнянь/абляцій.
- Ручна taxonomy суб’єктивна; GradCAM і низький loss не доводять причину помилки.
- Багато налаштувань за одним validation можуть підлаштувати експеримент під цей split.

Не копіюй обмеження, які не стосуються фактичного запуску; доповни власними.
'''),
        code('''
UNEXPECTED_RESULT = ''  # Очікування → фактичне спостереження.
EVIDENCE = ''  # Метрики, епохи, шлях до таблиці/графіка.
EXPLANATION = ''  # Ймовірна причина та перевірка, яка могла б її спростувати.
LIMITATIONS = ''  # Що саме цей експеримент не доводить.
SAVE_CONCLUSIONS = False
if analysis is not None and SAVE_CONCLUSIONS:
    print(error_analysis.save_interpretation(analysis, UNEXPECTED_RESULT, EXPLANATION, EVIDENCE, LIMITATIONS))
'''),
    ]
