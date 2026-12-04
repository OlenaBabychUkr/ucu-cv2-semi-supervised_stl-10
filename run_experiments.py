"""All experiments E1-E5 as configs over ONE function (ssl_core.run).
Results go to results.csv (one row per iteration per run). Already finished runs are skipped,
so you can stop and restart any time.

    python run_experiments.py --exp E1 E2      # run selected experiments
    python run_experiments.py                  # run everything

ГІПОТЕЗИ (записані ДО запуску -- переносимо в журнал):
 E1 Label budget: виграш від U найбільший при 4 мітках/клас і зменшується до ~0 при 250,
    бо з багатьма мітками модель і так близька до стелі лінійного класифікатора.
 E2 Representation: на слабких ознаках (random ConvNeXt) self-training майже не допоможе
    (псевдомітки здебільшого хибні), на сильних (CLIP) базова точність вже висока,
    тож приріст теж невеликий. Найбільший приріст очікуємо посередині (ConvNeXt-IN1k)
    або при найменшій кількості міток.
 E3 Composition: при однаковому розмірі U 'clean' допоможе більше, ніж 'stl_unlabeled',
    бо офіційний unlabeled містить інші класи (OOD), які отримують хибні псевдомітки.
 E4 Amount: більше U -> більше користі, але з насиченням; для OOD-набору може й погіршити.
 E5 Selection fraction (якість vs кількість псевдоміток): мала частка (5%) -> псевдомітки
    точні, але їх мало; frac=1.0 (мітка всім) -> багато хибних міток, confirmation bias.
    Оптимум посередині. Вимірюємо точність псевдоміток напряму (clean U).
 E6 Which labels: ВАЖЛИВІШЕ ЯКІ картинки розмічені, ніж скільки. Наша гіпотеза: різноманітні
    (diverse) дадуть більше, бо покривають більше варіантів класу. Конкурентна: при 4 мітках
    краще типові (typical), бо нетипові можуть бути викидами і зсунуть межу не туди.
    Додатково: після добре обраних міток self-training дасть менший приріст.
 E7 Label noise: 1 хибна мітка на клас ПІДСИЛИТЬСЯ self-training'ом (хибна мітка притягує
    сусідів -> вони отримують ту саму хибну псевдомітку). Сильніше при 4 мітках (25% шуму),
    ніж при 25 (4%). Конкурентна: правильних сусідів більшість, вони 'перевантажать' помилку.
 E8 Imbalance: без квоти псевдомітки зсуваються до класів з більшою к-стю міток (до них
    модель упевненіша) -> рідкісні класи ще гірші. Квота на клас це частково виправляє.
    Ефект сильніший для класів з нечіткими кластерами (cat/dog, car/truck, deer/horse).
 E9 Zero-shot CLIP (zero_shot.py): без жодної мітки CLIP обійде linear probe на <=10 мітках
    на клас, бо вже 'знає' ці класи з пар картинка-текст. Знаходимо k, де навчена модель
    його наздоганяє (точки E1, включно з k=1).
 E10 Selectivity: при ФІКСОВАНІЙ к-сті псевдоміток (2000) більший U -> суворіший відбір
    (ми обираємо з кращих кандидатів) -> вища точність. Разом з E4 (там к-сть псевдоміток
    росте разом з U) це розділяє 'більше псевдоміток' і 'кращі псевдомітки'.
"""
import argparse
import itertools
import os

import numpy as np
import pandas as pd

from ssl_core import run
from stl_data import load_stl10, build_label_remap, get_labels, make_splits

SEEDS = [0, 1, 2]
BASE = dict(backbone="clip", labels_per_class=10, unlabeled_source="stl_unlabeled",
            n_unlabeled=20000, frac=0.2, selection="random", label_noise=0,
            imbalance="balanced", quota=True, n_pseudo=0)


def grid(exp, **axes):
    keys = list(axes)
    for vals in itertools.product(*axes.values()):
        for s in SEEDS:
            yield dict(BASE, exp=exp, seed=s, **dict(zip(keys, vals)))


EXPERIMENTS = {
    "E1": lambda: grid("E1", backbone=["clip", "convnext_in1k"],
                       labels_per_class=[1, 4, 10, 25, 100, 250]),
    "E2": lambda: grid("E2", backbone=["convnext_random", "convnext_in1k", "clip"],
                       labels_per_class=[4, 25]),
    # equal U size (3000) for both sources -> only the composition differs
    "E3": lambda: grid("E3", unlabeled_source=["clean", "stl_unlabeled"],
                       n_unlabeled=[3000], backbone=["clip", "convnext_in1k"]),
    "E4": lambda: grid("E4", n_unlabeled=[1000, 5000, 20000, 100000]),
    # 'clean' U so that we can measure pseudo-label accuracy
    "E5": lambda: grid("E5", unlabeled_source=["clean"], n_unlabeled=[3000],
                       frac=[0.05, 0.1, 0.2, 0.5, 1.0]),
    # baseline row (iter 0) of each run = effect of the label choice WITHOUT unlabelled data
    "E6": lambda: grid("E6", selection=["random", "typical", "diverse"],
                       labels_per_class=[4, 25]),
    # clean U -> pseudo-label accuracy is measurable
    "E7": lambda: grid("E7", label_noise=[0, 1], labels_per_class=[4, 25],
                       unlabeled_source=["clean"], n_unlabeled=[3000]),
    "E8": lambda: grid("E8", imbalance=["25-4"], quota=[True, False],
                       unlabeled_source=["clean"], n_unlabeled=[3000]),
    # 2000 pseudo-labels per iteration; n_unlabeled=2000 -> no selection at all
    "E10": lambda: grid("E10", n_pseudo=[2000], n_unlabeled=[2000, 5000, 20000, 100000]),
}
KEY = ["exp", "backbone", "labels_per_class", "unlabeled_source", "n_unlabeled",
       "frac", "selection", "label_noise", "imbalance", "quota", "n_pseudo", "seed"]


def append_rows(df, path):
    """Append and keep a consistent header even if new columns appear."""
    if os.path.exists(path):
        df = pd.concat([pd.read_csv(path), df], ignore_index=True)
    df.to_csv(path, index=False)


def load_features(backbone, d="features"):
    return {s: np.load(f"{d}/{backbone}_{s}.npy").astype(np.float32)
            for s in ["train", "test", "unlabeled"]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", nargs="+", default=list(EXPERIMENTS))
    ap.add_argument("--out", default="results.csv")
    args = ap.parse_args()

    data = load_stl10()
    remap = build_label_remap(data["train"])
    y_train, y_test = get_labels(data["train"], remap), get_labels(data["test"], remap)
    splits = make_splits(y_train)

    done = set()
    if os.path.exists(args.out):
        prev = pd.read_csv(args.out)
        for c in KEY:  # rows from older versions of this script: fill defaults
            if c not in prev:
                prev[c] = BASE.get(c)
        done = set(map(tuple, prev[KEY].astype(str).values))

    feats = {}
    for e in args.exp:
        for cfg in EXPERIMENTS[e]():
            k = tuple(str(cfg[c]) for c in KEY)
            if k in done:
                continue
            if cfg["backbone"] not in feats:
                feats[cfg["backbone"]] = load_features(cfg["backbone"])
            imb = None if cfg["imbalance"] == "balanced" else \
                tuple(int(v) for v in cfg["imbalance"].split("-"))
            rows = run(feats[cfg["backbone"]], y_train, splits,
                       cfg["labels_per_class"], cfg["unlabeled_source"],
                       cfg["n_unlabeled"], cfg["frac"], cfg["seed"],
                       selection=cfg["selection"], label_noise=cfg["label_noise"],
                       imbalance=imb, quota=cfg["quota"], n_pseudo=cfg["n_pseudo"],
                       y_test=y_test)
            append_rows(pd.DataFrame([{**cfg, **r} for r in rows]), args.out)
            last = rows[-1]
            print(f"{e} {cfg['backbone']:16s} k={cfg['labels_per_class']:3d} "
                  f"{cfg['unlabeled_source']:13s} n={cfg['n_unlabeled']:6d} "
                  f"frac={cfg['frac']} sel={cfg['selection'][:3]} noise={cfg['label_noise']} "
                  f"imb={cfg['imbalance']} q={int(cfg['quota'])} np={cfg['n_pseudo']} "
                  f"s={cfg['seed']} | "
                  f"sup={rows[0]['val_acc']:.3f} -> ssl={last['val_acc']:.3f} "
                  f"cov={last['coverage']:.2f}", flush=True)
