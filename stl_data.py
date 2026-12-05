"""Loading STL-10 (jxie/stl10) with the correct label mapping + fixed splits.

ДЛЯ ЗАХИСТУ:
- У jxie/stl10 імена класів -- це оригінальні номери 1..10, відсортовані ЯК ТЕКСТ:
  "1","10","2",...,"9". Тому індекс мітки 1 -> "10" -> truck, а не bird.
  Ми НЕ хардкодимо таблицю, а читаємо імена з датасету і перетворюємо їх через int(name).
  Так код правильний, навіть якщо порядок у датасеті інший.
- Колонка label у спліті unlabeled -- заглушка. Ми її ніде не використовуємо.
- Спліти фіксуються через seed і зберігаються у файл, щоб усі експерименти бачили
  однакові індекси (відтворюваність).
"""
import json
import os

import numpy as np

# Original STL-10 class order (class 1 = airplane ... class 10 = truck).
STL10_CLASSES = ["airplane", "bird", "car", "cat", "deer",
                 "dog", "horse", "monkey", "ship", "truck"]


def load_stl10():
    """Returns dict of HF splits: train (5000), test (8000), unlabeled (100000)."""
    from datasets import load_dataset
    ds = load_dataset("jxie/stl10")
    return {"train": ds["train"], "test": ds["test"], "unlabeled": ds["unlabeled"]}


def load_labels(cache="labels.npz"):
    """y_train (5000,), y_test (8000,) in STL10_CLASSES order, cached to a small file.
    First call downloads the dataset (~2 GB); later calls (and teammates, if the cache is on
    the shared Drive folder) just read labels.npz -- no download needed for experiments."""
    if os.path.exists(cache):
        z = np.load(cache)
        return z["y_train"], z["y_test"]
    data = load_stl10()
    remap = build_label_remap(data["train"])
    y_train, y_test = get_labels(data["train"], remap), get_labels(data["test"], remap)
    np.savez(cache, y_train=y_train, y_test=y_test)
    return y_train, y_test


def build_label_remap(hf_split):
    """Map dataset label index -> our index in STL10_CLASSES (0..9).

    Dataset names are the original class numbers as strings ("1", "10", "2", ...).
    """
    names = hf_split.features["label"].names
    remap = np.array([int(n) - 1 for n in names])  # "10" -> 9 (truck)
    assert sorted(remap.tolist()) == list(range(10)), names
    return remap


def get_labels(hf_split, remap):
    return remap[np.array(hf_split["label"])]


def make_splits(y_train, n_val_per_class=100, seed=0, path="splits.json"):
    """Split the 5000 labelled train images into
         val  : n_val_per_class per class -- for ALL choices (C, threshold...)
         pool : the rest (4000) -- labelled subsets are drawn from here;
                pool images without kept labels form the 'clean' unlabelled set.
    Test (8000) is only used for final numbers, never for choices.
    """
    if os.path.exists(path):
        with open(path) as f:
            return {k: np.array(v) for k, v in json.load(f).items()}
    rng = np.random.default_rng(seed)
    val, pool = [], []
    for c in range(10):
        idx = rng.permutation(np.where(y_train == c)[0])
        val += idx[:n_val_per_class].tolist()
        pool += idx[n_val_per_class:].tolist()
    splits = {"val": sorted(val), "pool": sorted(pool)}
    with open(path, "w") as f:
        json.dump(splits, f)
    return {k: np.array(v) for k, v in splits.items()}


def sample_labelled(pool_idx, y_train, labels_per_class, seed,
                    strategy="random", feats=None):
    """Choose labelled images per class from the pool.

    labels_per_class: int (same for every class) or array of 10 ints (imbalanced, E8).
    strategy (E6 -- WHICH images get labels):
      'random'  -- uniform random (default; different seed = different subset)
      'typical' -- the k images closest to the class mean in feature space
      'diverse' -- farthest-point sampling: start at the most typical image, then repeatedly
                   add the image farthest from everything chosen so far
    For typical/diverse the selection runs on a random 50% subsample of the class, so that
    different seeds still give different subsets (otherwise std over seeds would be 0).
    LIMITATION: typical/diverse use the class labels of the pool to group images by class
    (an 'oracle' grouping). In reality you choose images before knowing their class.
    """
    rng = np.random.default_rng(1000 + seed)
    lpc = np.broadcast_to(np.asarray(labels_per_class), (10,))
    chosen = []
    for c in range(10):
        cls = pool_idx[y_train[pool_idx] == c]
        k = int(lpc[c])
        if strategy == "random":
            chosen += rng.choice(cls, k, replace=False).tolist()
            continue
        sub = rng.choice(cls, max(k, len(cls) // 2), replace=False)
        Z = feats[sub].astype(np.float32)
        Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8
        d_mean = np.linalg.norm(Z - Z.mean(0), axis=1)
        if strategy == "typical":
            chosen += sub[np.argsort(d_mean)[:k]].tolist()
        elif strategy == "diverse":
            pick = [int(np.argmin(d_mean))]
            min_d = np.linalg.norm(Z - Z[pick[0]], axis=1)
            while len(pick) < k:
                j = int(np.argmax(min_d))
                pick.append(j)
                min_d = np.minimum(min_d, np.linalg.norm(Z - Z[j], axis=1))
            chosen += sub[pick].tolist()
        else:
            raise ValueError(strategy)
    return np.array(sorted(chosen))


def save_label_grid(hf_split, remap, out="label_check.png", per_class=6):
    """SANITY CHECK: grid of images per class with our class names.
    Open it and verify by eye that 'truck' row shows trucks etc."""
    import matplotlib.pyplot as plt
    y = get_labels(hf_split, remap)
    fig, axes = plt.subplots(10, per_class, figsize=(per_class * 1.3, 13))
    for c in range(10):
        idx = np.where(y == c)[0][:per_class]
        for j, i in enumerate(idx):
            ax = axes[c, j]
            ax.imshow(hf_split[int(i)]["image"])
            ax.axis("off")
        axes[c, 0].set_title(STL10_CLASSES[c], fontsize=9, loc="left")
    plt.tight_layout()
    plt.savefig(out, dpi=100)
    print("saved", out)
