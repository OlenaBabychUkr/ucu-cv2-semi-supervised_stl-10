"""Create a separate FixMatch notebook with a weak/strong augmentation gallery."""
import json
from pathlib import Path


def markdown(source):
    return dict(cell_type='markdown', metadata={}, source=source.strip().splitlines(keepends=True))


def code(source):
    return dict(cell_type='code', metadata={}, execution_count=None, outputs=[],
                source=source.strip().splitlines(keepends=True))


notebook = json.loads(Path('stl10_fixmatch_colab.ipynb').read_text(encoding='utf-8'))
for cell in notebook['cells']:
    if cell['cell_type'] == 'code':
        cell['execution_count'] = None
        cell['outputs'] = []
    cell['metadata'].pop('execution', None)

notebook['cells'][0]['source'][0] = '# STL10: FixMatch зі слабкими й сильними аугментаціями\n'
position = next(i for i, cell in enumerate(notebook['cells'])
                if 'RUN_DIR = experiment.create_experiment' in ''.join(cell['source'])) + 1
notebook['cells'][position:position] = [
    markdown('''
## Подивись на аугментації перед навчанням

Кожен рядок — **одне нерозмічене зображення**: оригінал, дві слабкі та дві сильні версії.
Це ті самі transforms, які використовує цикл FixMatch нижче.

| Варіант | Перетворення |
|---|---|
| Слабкий (weak) | Випадкове горизонтальне віддзеркалення + crop 96×96 із padding 12 |
| Сильний (strong) | Віддзеркалення + crop + RandAugment (2 операції, magnitude 10) + RandomErasing (p=0.5) |

Усі навчальні тензори нормалізовані. Для показу повертаємо початковий масштаб кольорів.
Сильна аугментація випадкова, тому окрема версія не завжди виглядає значно зміненою.
Зміни `PREVIEW_SEED` для іншої добірки. Тут немає справжніх назв класів — лише індекси.
Ця комірка завантажить STL10, якщо його ще немає в `/content/data`.
'''),
    code('''
import numpy as np
import matplotlib.pyplot as plt
import torch

PREVIEW_SEED = 42
PREVIEW_IMAGES = 6


def show_augmentation_pairs(seed=42, n_images=6):
    if not isinstance(n_images, int) or not 1 <= n_images <= 12:
        raise ValueError('n_images має бути від 1 до 12.')
    paths, _, _ = experiment.prepare_data(DATA_ROOT)
    total = paths['unlabeled'].stat().st_size // (3 * 96 * 96)
    indices = np.random.default_rng(seed).choice(total, n_images, replace=False)
    weak, _ = experiment.make_transforms()
    strong = experiment.strong_transform()
    images = experiment.BinaryImages(paths['unlabeled'], indices, np.full(n_images, -1), weak)
    mean = torch.tensor(experiment.MEAN).view(3, 1, 1)
    std = torch.tensor(experiment.STD).view(3, 1, 1)

    def display_tensor(tensor):
        return (tensor.cpu() * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()

    titles = ['Оригінал', 'Weak 1', 'Weak 2', 'Strong 1', 'Strong 2']
    fig, axes = plt.subplots(n_images, 5, figsize=(12, n_images * 2.3),
                             squeeze=False, constrained_layout=True)
    # Preview must not alter the CPU random state used elsewhere in the notebook.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        for row, index in enumerate(indices):
            original = images.image_at(row)
            variants = [np.asarray(original), display_tensor(weak(original.copy())),
                        display_tensor(weak(original.copy())), display_tensor(strong(original.copy())),
                        display_tensor(strong(original.copy()))]
            for col, variant in enumerate(variants):
                ax = axes[row, col]
                ax.imshow(variant)
                ax.set_xticks([])
                ax.set_yticks([])
                if row == 0:
                    ax.set_title(titles[col])
                if col == 0:
                    ax.set_ylabel(f'index {index}')
    fig.suptitle('STL10: слабкі та сильні аугментації одного зображення', fontsize=14)
    preview_path = RUN_DIR / f'augmentation_preview_seed_{seed}.png'
    fig.savefig(preview_path, dpi=150)
    plt.show()
    print('Збережено на Drive:', preview_path)
    return fig


preview = show_augmentation_pairs(PREVIEW_SEED, PREVIEW_IMAGES)
'''),
    markdown('''
**Як це використовується у FixMatch:** на кожному кроці створюємо нові weak і strong версії.
Поточна модель передбачає клас weak-версії. Якщо впевненість ≥0.95, цей клас стає ціллю
для strong-версії; через саму псевдомітку градієнт не проходить.
У таблиці вище дві версії кожного типу лише для порівняння; у навчанні — одна weak і одна strong на приклад.

Нижче — гіпотеза, TensorBoard, навчання всіх бюджетів і фінальна оцінка.
'''),
]
target = Path('stl10_fixmatch_augmentations_colab.ipynb')
target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
print(f'Created {target}: {len(notebook["cells"])} cells.')
