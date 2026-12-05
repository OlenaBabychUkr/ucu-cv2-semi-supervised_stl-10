# Як додати і перевірити нову гіпотезу

Правило: **гіпотеза записується в журнал ДО запуску.** Інакше це не гіпотеза, а підгонка.

---

## Крок 1. Сформулювати (5 хв)

Заповніть чотири рядки:

| | Приклад |
|---|---|
| **Питання** | Чи працює «псевдомітка всім» (frac=1.0), якщо в U є чужі класи? |
| **Очікую ___, тому що ___** | frac=1.0 стане гіршим за frac=0.2, бо картинки чужих класів (корови, вантажівки-фургони) теж отримають одну з 10 міток і зсунуть межі класів |
| **Конкурентна гіпотеза** | CLIP відносить OOD-картинки до найближчого класу узгоджено, тож шкода буде мала |
| **Як виміряю** | test_acc і gain при frac = 0.05 / 0.2 / 1.0 на `stl_unlabeled` vs `clean` (з E5) |

Механізм («тому що…») обов'язковий: на захисті спитають *чому*.

---

## Крок 2. Перевірити, чи вистачає наявних параметрів

Один експеримент = функція `run(...)` з різними аргументами. Можна змінювати:

| Параметр | Значення | Що означає |
|---|---|---|
| `backbone` | `clip`, `convnext_in1k`, `convnext_random` | які ознаки |
| `labels_per_class` | 1, 4, 10, 25, … | скільки розмічених на клас |
| `unlabeled_source` | `clean`, `stl_unlabeled`, `none` | звідки нерозмічені (`clean` — без чужих класів, правду знаємо) |
| `n_unlabeled` | 1000 … 100000 (для `clean` ≤ 3000) | скільки нерозмічених |
| `frac` | 0.05 … 1.0 | яка частка U отримує псевдомітку |
| `n_pseudo` | 0 або число | фіксована к-сть псевдоміток (замість frac) |
| `selection` | `random`, `typical`, `diverse` | які картинки розмічені |
| `label_noise` | 0, 1, 2 | скільки хибних міток на клас |
| `imbalance` | `balanced` або `"25-4"` | дисбаланс міток (5 класів по 25, 5 по 4) |
| `quota` | `True`, `False` | квота псевдоміток на клас |

Seed'и (0, 1, 2) додаються автоматично.

**Не вистачає параметра?** (наприклад, треба змінити кількість ітерацій, вагу псевдоміток
або новий спосіб відбору) — **не копіюйте код у ноутбук.** Напишіть в чат групи: логіка
додається в `ssl_core.py` одним учасником, щоб у всіх була одна версія.

---

## Крок 3. Записати в журнал (до запуску!)

На GitHub: `journal.md` → олівець (Edit) → додати в кінець → **Commit changes**.

```markdown
## E11 — Pseudo-label everything when U contains other classes  (автор: Ім'я)
- **Hypothesis:** frac=1.0 will be WORSE than frac=0.2 on stl_unlabeled, because images
  of other classes also get one of the 10 labels and shift the class boundaries.
  Competing: CLIP maps OOD images to the nearest class consistently, so harm is small.
- **Ran:** frac 0.05 / 0.2 / 1.0; stl_unlabeled n=3000; CLIP; 10 labels/class; 3 seeds.
  Compare with E5 (same setup, clean U).
- **Result:**
- **Conclusion:**
```

Номери: беріть наступний вільний (E11, E12, …) і напишіть у чат, який ви взяли.

---

## Крок 4. Додати конфіг

На GitHub: `run_experiments.py` → Edit → у словник `EXPERIMENTS` (перед закриваючою `}`) додати:

```python
    "E11": lambda: grid("E11", unlabeled_source=["stl_unlabeled"], n_unlabeled=[3000],
                        frac=[0.05, 0.2, 1.0]),
```

Все, що не вказано, береться з `BASE`: `clip`, 10 міток/клас, `stl_unlabeled` 20000,
frac 0.2, random, без шуму, balanced, з квотою.

---

## Крок 5. Запустити

У Colab (після першої клітинки з `drive.mount` / `%cd {PROJECT}`):

```python
!cd /content/repo && git pull -q
!python /content/repo/run_experiments.py --exp E11 --out results/results_<ім'я>.csv
```

Секунди–хвилини на CPU. Якщо сесія обірвалась — запустіть ту саму команду, готове пропуститься.
У консолі друкується **VAL**-точність (для контролю); test-числа для звіту — з `results_*.csv`.

**Швидка перевірка ідеї до оформлення** (не для звіту):
```python
from ssl_core import run
from run_experiments import load_features
from stl_data import load_labels, make_splits
y_train, y_test = load_labels(); splits = make_splits(y_train)
F = load_features("clip")
rows = run(F, y_train, splits, 10, "stl_unlabeled", 3000, frac=1.0, seed=0, y_test=y_test)
print(rows[0]["test_acc"], "->", rows[-1]["test_acc"])
```

---

## Крок 6. Подивитись результат

Додайте в `analysis.py` у словник `VIEWS` один рядок:

```python
    "E11": dict(x="frac", hue=None, extras=["coverage"], title="E11 frac on U with other classes"),
```

і в ноутбуці:

```python
from analysis import *
df = load_results("results/*.csv")
report(df, "E11", iterations=True)
summary(df, "E11", select="val")     # чесний варіант: к-сть ітерацій обрано на val
```

**Як читати:** `sup` — без нерозмічених, `ssl` — після self-training, `gain` — різниця в pp.
Якщо |gain| менше ~1 std або різниця між умовами менша ~2 std — це може бути шум;
так і пишемо.

---

## Крок 7. Дописати журнал

Заповніть **Result** (числа: mean ± std) і **Conclusion** (підтвердилось / ні / не можна
сказати + пояснення механізмом). Негативний результат — теж результат.

---

## Чого не робити

- не чіпати `splits.json`, `labels.npz`, `features/`;
- не писати в чужий `results_*.csv` (кожен — у свій);
- не обирати нічого (поріг, к-сть ітерацій…) за `test_acc` — тільки за `val_acc`;
- не використовувати `results_old_gelu/` (застарілі ознаки CLIP).
