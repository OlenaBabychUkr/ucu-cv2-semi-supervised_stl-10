"""Semi-supervised core: linear probe + self-training (pseudo-labelling) on frozen features.

АЛГОРИТМ SELF-TRAINING (треба вміти пояснити на захисті):
  0. Навчаємо логістичну регресію лише на розмічених (L). Це supervised-бейзлайн (iter 0).
  1. Модель передбачає ймовірності класів для нерозмічених (U).
  2. Для КОЖНОГО класу c беремо top-k найвпевненіших прикладів з U, яким модель дала
     клас c, і даємо їм псевдомітку c.
       k = frac * |U| / 10      (за замовчуванням: частка від U)
       k = n_pseudo / 10        (якщо задано n_pseudo: фіксована кількість, E10)
     quota=False -> без квоти на клас: просто top-(frac*|U|) найвпевненіших загалом (E8).
     Чому не фіксований поріг (напр. 0.9)? Ймовірності логістичної регресії з сильною
     регуляризацією (а з малою к-стю міток C на val виходить малим) плоскі -- поріг 0.9
     не проходить НІХТО (ми це спіймали на тесті, див. журнал E0 / LLM-додаток).
  3. Навчаємо модель заново на L + (вибрані U з псевдомітками).
  4. Повторюємо 1-3 n_iter разів. Псевдомітки щоразу перераховуються.

ВАЖЛИВО: бекбон заморожений -> НОВИХ ОЗНАК модель не вчить. U лише показує, де в просторі
  ознак щільно, а де порожньо, і лінійна межа зсувається в порожні проміжки між кластерами
  (cluster / low-density assumption).
ЧОМУ МОЖЕ ШКОДИТИ (confirmation bias): впевнені, але хибні псевдомітки закріплюються.

Що логуємо на кожній ітерації:
  val_acc / test_acc     -- точність (вибір робимо ТІЛЬКИ за val);
  tacc_<class>           -- точність на test по кожному класу (аналіз 'які класи виграють');
  coverage, n_pseudo_sel -- скільки U отримало псевдомітку;
  mean_conf_sel          -- середня впевненість вибраних (E10: суворіший відбір -> вища);
  pseudo_acc             -- точність псевдоміток (лише для 'clean' U, де правду знаємо);
  pseudo_frac_rare       -- E8: частка псевдоміток, що дісталась 'рідкісним' класам;
  test_acc_rare/_freq    -- E8: точність на рідкісних / частих класах.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from stl_data import STL10_CLASSES, sample_labelled

C_GRID = [0.001, 0.01, 0.1, 1.0]


def _fit(X, y, C, w=None):
    clf = LogisticRegression(C=C, max_iter=2000)
    clf.fit(X, y, sample_weight=w)
    return clf


def pick_C(Xl, yl, Xv, yv):
    """Choose regularisation strength on the VALIDATION split (never on test)."""
    scores = [(_fit(Xl, yl, C).score(Xv, yv), C) for C in C_GRID]
    return max(scores)[1]


def select_pseudo(conf, pseudo, n_select, quota=True, n_classes=10):
    """Boolean mask of unlabelled images that get a pseudo-label.
    quota=True : the k = n_select/n_classes most confident images of EACH predicted class
                 (one class cannot take all pseudo-labels).
    quota=False: the n_select most confident images overall."""
    mask = np.zeros(len(conf), dtype=bool)
    if quota:
        k = int(round(n_select / n_classes))
        for c in range(n_classes):
            idx = np.where(pseudo == c)[0]
            mask[idx[np.argsort(-conf[idx])[:k]]] = True
    else:
        mask[np.argsort(-conf)[:int(n_select)]] = True
    return mask


def rare_classes_for(seed):
    """E8: which 5 classes get few labels. Random per seed, so that the result is not
    tied to 5 particular (easy or hard) classes."""
    return np.sort(np.random.default_rng(2000 + seed).choice(10, 5, replace=False))


def run(F, y_train, splits, labels_per_class, unlabeled_source="stl_unlabeled",
        n_unlabeled=20000, frac=0.2, seed=0, n_iter=5, C=None, pseudo_weight=1.0,
        selection="random", label_noise=0, imbalance=None, quota=True, n_pseudo=0,
        y_test=None, return_preds=False):
    """
    F: dict of feature arrays {'train','test','unlabeled'}
    unlabeled_source: 'clean' (pool images with hidden labels; true labels known),
                      'stl_unlabeled' (official 100k, contains other classes), 'none'
    selection   : 'random' | 'typical' | 'diverse'  -- which images get labels (E6)
    label_noise : number of WRONG labels per class among the labelled ones (E7)
    imbalance   : None or (k_high, k_low): 5 classes get k_high labels, 5 get k_low (E8)
    quota       : per-class quota when choosing pseudo-labels (E8)
    n_pseudo    : if > 0, fixed number of pseudo-labels per iteration instead of frac (E10)
    Returns a list of dicts, one per iteration (iter 0 = supervised baseline).
    """
    rng = np.random.default_rng(seed)

    # ---- labelled set --------------------------------------------------
    rare = None
    lpc = labels_per_class
    if imbalance is not None:
        rare = rare_classes_for(seed)
        lpc = np.full(10, imbalance[0]); lpc[rare] = imbalance[1]
    lab = sample_labelled(splits["pool"], y_train, lpc, seed, selection, F["train"])
    yl = y_train[lab].copy()
    if label_noise:  # flip `label_noise` labels per class to a random OTHER class
        nrng = np.random.default_rng(3000 + seed)
        for c in range(10):
            idx = nrng.choice(np.where(y_train[lab] == c)[0], label_noise, replace=False)
            yl[idx] = (c + nrng.integers(1, 10, size=len(idx))) % 10

    # ---- unlabelled set U ---------------------------------------------
    yu_true = None
    if unlabeled_source == "clean":
        u_idx = np.setdiff1d(splits["pool"], lab)
        if n_unlabeled and n_unlabeled < len(u_idx):
            u_idx = rng.choice(u_idx, n_unlabeled, replace=False)
        Xu, yu_true = F["train"][u_idx], y_train[u_idx]
    elif unlabeled_source == "stl_unlabeled":
        n = min(n_unlabeled or len(F["unlabeled"]), len(F["unlabeled"]))
        Xu = F["unlabeled"][rng.choice(len(F["unlabeled"]), n, replace=False)]
    elif unlabeled_source == "none":
        Xu = np.zeros((0, F["train"].shape[1]))
    else:
        raise ValueError(unlabeled_source)

    # ---- standardise (same scaler for every condition, fit without labels) ----
    scaler = StandardScaler().fit(F["train"][splits["pool"]].astype(np.float32))
    tr = lambda X: scaler.transform(np.asarray(X, dtype=np.float32))
    Xl = tr(F["train"][lab])
    Xv, yv = tr(F["train"][splits["val"]]), y_train[splits["val"]]
    Xt = tr(F["test"])
    Xu = tr(Xu) if len(Xu) else Xu

    if C is None:
        C = pick_C(Xl, yl, Xv, yv)
    n_select = n_pseudo if n_pseudo else frac * len(Xu)

    def evaluate(clf, it, mask=None, conf=None, pseudo=None):
        row = dict(iter=it, C=C, val_acc=clf.score(Xv, yv), coverage=np.nan,
                   n_pseudo_sel=0, mean_conf_sel=np.nan, pseudo_acc=np.nan,
                   pseudo_max_class_frac=np.nan, pseudo_frac_rare=np.nan,
                   test_acc=np.nan, test_acc_rare=np.nan, test_acc_freq=np.nan)
        if mask is not None and mask.any():
            counts = np.bincount(pseudo[mask], minlength=10)
            row.update(coverage=mask.mean(), n_pseudo_sel=int(mask.sum()),
                       mean_conf_sel=float(conf[mask].mean()),
                       pseudo_max_class_frac=float(counts.max() / counts.sum()))
            if yu_true is not None:
                row["pseudo_acc"] = float((pseudo[mask] == yu_true[mask]).mean())
            if rare is not None:
                row["pseudo_frac_rare"] = float(counts[rare].sum() / counts.sum())
        if y_test is not None:
            pred = clf.predict(Xt)
            per_cls = np.array([(pred[y_test == c] == c).mean() for c in range(10)])
            row["test_acc"] = float((pred == y_test).mean())
            for c, name in enumerate(STL10_CLASSES):
                row[f"tacc_{name}"] = per_cls[c]
            if rare is not None:
                row["test_acc_rare"] = per_cls[rare].mean()
                row["test_acc_freq"] = np.delete(per_cls, rare).mean()
        return row

    clf = _fit(Xl, yl, C)
    rows = [evaluate(clf, 0)]
    for it in range(1, n_iter + 1 if len(Xu) else 1):
        proba = clf.predict_proba(Xu)
        conf, pseudo = proba.max(1), clf.classes_[proba.argmax(1)]
        mask = select_pseudo(conf, pseudo, n_select, quota)
        X = np.concatenate([Xl, Xu[mask]])
        y = np.concatenate([yl, pseudo[mask]])
        w = np.concatenate([np.ones(len(yl)), np.full(mask.sum(), pseudo_weight)])
        clf = _fit(X, y, C, w)
        rows.append(evaluate(clf, it, mask, conf, pseudo))

    if return_preds:
        return rows, clf.predict_proba(Xt)
    return rows
