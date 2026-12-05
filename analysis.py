"""Analysis of results/*.csv: summary tables + one plot per experiment.

In the shared notebook:
    from analysis import *
    df = load_results("results/*.csv")      # merges everyone's files, drops duplicates
    report(df, "E3")                         # table + plot for one experiment
    for e in VIEWS: report(df, e, save_dir="figures")   # everything, PNGs for the report

ЯК ЧИТАТИ ЧИСЛА (для захисту):
  sup  = test accuracy на ітерації 0 (лише розмічені)          -- бейзлайн
  ssl  = test accuracy після self-training (ітерація 5 або обрана на val)
  gain = ssl - sup у відсоткових пунктах (pp), mean ± std по seed'ах.
  Правило шуму: якщо |gain| < ~1 std (або < 2 std різниці між умовами) -- це може бути
  шум, з 3 seed'ами сильних висновків не робимо.
  select="val": кількість ітерацій обирається за val_acc -- це чесна процедура (test не
  чіпаємо). select="final": завжди ітерація 5 -- простіше, показує ефект 'якщо не зупинятись'.
"""
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from stl_data import STL10_CLASSES

CFG = ["exp", "backbone", "labels_per_class", "unlabeled_source", "n_unlabeled", "frac",
       "selection", "label_noise", "imbalance", "quota", "n_pseudo"]

# Validated categorical palette (fixed order) + markers so identity is never colour-alone.
COLORS = ["#257de0", "#f47230", "#00b894"]
MARKERS = ["o", "s", "^"]
# Ordinal ramp (one hue, light -> dark) for ORDERED series such as frac or n_unlabeled.
RAMP = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96"]
INK, SEC, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": SEC, "axes.labelcolor": INK,
                     "xtick.color": SEC, "ytick.color": SEC,
                     "axes.spines.top": False, "axes.spines.right": False})

# What each experiment varies: x axis, series (hue), extra per-run metrics to show.
VIEWS = {
    "E1": dict(x="labels_per_class", hue="backbone", log=True,
               title="E1 Label budget"),
    "E2": dict(x="labels_per_class", hue="backbone", title="E2 Representation quality"),
    "E3": dict(x="unlabeled_source", hue="backbone", title="E3 Composition of U (same size)"),
    "E4": dict(x="n_unlabeled", hue=None, log=True, title="E4 Amount of U"),
    "E5": dict(x="frac", hue=None, extras=["pseudo_acc", "coverage"],
               title="E5 Fraction of U pseudo-labelled"),
    "E6": dict(x="selection", hue="labels_per_class", title="E6 Which images get labels"),
    "E7": dict(x="label_noise", hue="labels_per_class", extras=["pseudo_acc"],
               title="E7 Wrong labels per class"),
    "E8": dict(x="quota", hue=None,
               extras=["test_acc_rare", "test_acc_freq", "pseudo_frac_rare", "pseudo_acc"],
               title="E8 Imbalanced labels (25 vs 4): per-class quota"),
    "E10": dict(x="n_unlabeled", hue=None, log=True, extras=["mean_conf_sel", "n_pseudo_sel"],
                title="E10 Fixed 2000 pseudo-labels, more candidates"),
}


# ---------------------------------------------------------------- loading
def load_results(pattern="results/*.csv"):
    """Concatenate all result files; a run present in several files is kept once."""
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(pattern)
    df = pd.concat([pd.read_csv(f).assign(source_file=os.path.basename(f)) for f in files],
                   ignore_index=True)
    n = len(df)
    df = df.drop_duplicates(subset=CFG + ["seed", "iter"], keep="first")
    print(f"{len(files)} files, {n} rows, {n - len(df)} duplicates dropped, "
          f"runs per experiment: {(df[df.iter == 0].groupby('exp').size()).to_dict()}")
    return df


# ---------------------------------------------------------------- per run / summary
def per_run(df, exp, select="final", extras=()):
    """One row per run: sup (iter 0), ssl (chosen iteration), gain in pp, + extra metrics."""
    rows = []
    for key, g in df[df.exp == exp].groupby(CFG + ["seed"]):
        g = g.sort_values("iter")
        pick = g.iloc[-1] if select == "final" else g.loc[g.val_acc.idxmax()]
        row = dict(zip(CFG + ["seed"], key))
        row.update(sup=g.test_acc.iloc[0] * 100, ssl=pick.test_acc * 100,
                   iter_used=int(pick.iter))
        row["gain"] = row["ssl"] - row["sup"]
        for c in extras:
            row[c] = pick[c]
        rows.append(row)
    return pd.DataFrame(rows)


def summary(df, exp, select="final"):
    v = VIEWS[exp]
    by = [c for c in (v.get("hue"), v["x"]) if c]
    r = per_run(df, exp, select, v.get("extras", ()))
    agg = {"sup": ("sup", "mean"), "sup_sd": ("sup", "std"), "ssl": ("ssl", "mean"),
           "gain": ("gain", "mean"), "gain_sd": ("gain", "std"), "n_seeds": ("gain", "size")}
    agg.update({c: (c, "mean") for c in v.get("extras", ())})
    return r.groupby(by).agg(**agg)


# ---------------------------------------------------------------- plots
def _xpos(values, log):
    if log:
        return np.asarray(values, float), None
    cats = list(dict.fromkeys(values))
    return np.arange(len(cats)), cats


def plot_experiment(df, exp, select="final", ax=None):
    """Left: accuracy sup (hollow, dashed) vs ssl (filled). Right: gain ± std with 0 line."""
    v = VIEWS[exp]
    s = summary(df, exp, select).reset_index()
    hue = v.get("hue")
    groups = [(None, s)] if not hue else list(s.groupby(hue))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4)) if ax is None else (None, ax)
    for i, (h, d) in enumerate(groups):
        d = d.sort_values(v["x"]) if v.get("log") else d
        x, cats = _xpos(d[v["x"]].tolist(), v.get("log"))
        c, m = COLORS[i % 3], MARKERS[i % 3]
        lab = f"{hue}={h}" if hue else None
        off = (i - (len(groups) - 1) / 2) * (0.06 if v.get("log") else 0.08)
        xo = x * (1 + off) if v.get("log") else x + off
        a1.plot(xo, d.sup, ls="--", color=c, marker=m, ms=8, mfc="white", mew=2, lw=2)
        a1.plot(xo, d.ssl, ls="-", color=c, marker=m, ms=8, mec="white", mew=1.5, lw=2,
                label=lab)
        a2.errorbar(xo, d.gain, yerr=d.gain_sd, color=c, marker=m, ms=8, lw=2, capsize=3,
                    mec="white", mew=1.5, label=lab, ls="-" if v.get("log") else "none")
    for a in (a1, a2):
        a.grid(axis="y", color=GRID)
        a.set_axisbelow(True)
        a.set_xlabel(v["x"])
        if v.get("log"):
            a.set_xscale("log")
            ticks = sorted(s[v["x"]].unique())
            a.set_xticks(ticks)
            a.set_xticklabels(ticks)
        else:
            a.set_xticks(np.arange(len(cats)))
            a.set_xticklabels(cats)
    a1.set_ylabel("test accuracy, %")
    a1.set_title("supervised (hollow, dashed) vs self-training (filled)", fontsize=9,
                 color=SEC, loc="left")
    a2.axhline(0, color=SEC, lw=1)
    a2.set_ylabel("gain, pp (mean ± std over seeds)")
    a2.set_title("gain from unlabelled data", fontsize=9, color=SEC, loc="left")
    if hue:
        a1.legend(frameon=False, fontsize=9)
    if fig is not None:
        fig.suptitle(v["title"], x=0.01, ha="left", fontsize=11, color=INK)
        fig.tight_layout()
    return fig


def plot_iterations(df, exp, by=None):
    """Mean test accuracy per self-training iteration (iteration 0 = supervised)."""
    by = by or [c for c in (VIEWS[exp].get("hue"), VIEWS[exp]["x"]) if c]
    t = df[df.exp == exp].groupby(by + ["iter"]).test_acc.mean().unstack(by) * 100
    fig, ax = plt.subplots(figsize=(6, 4))
    ordered = len(by) == 1 and pd.api.types.is_numeric_dtype(df[by[0]])
    for i, col in enumerate(t.columns):
        if ordered:  # one series per value of an ordered variable -> light-to-dark ramp
            ramp = np.linspace(0, len(RAMP) - 1, len(t.columns)).round().astype(int)
            style = dict(color=RAMP[ramp[i]], marker="o", ls="-")
        else:
            style = dict(color=COLORS[i % 3], marker=MARKERS[i % 3],
                         ls=["-", "--", ":"][i // 3 % 3])
        ax.plot(t.index, t[col], lw=2, ms=6, label=str(col), **style)
    lo, hi = np.nanmin(t.values), np.nanmax(t.values)
    if ordered:  # direct labels at line ends, spread apart so they never overlap
        ends = sorted((t[c].iloc[-1], str(c)) for c in t.columns)
        gap, ys = 0.06 * max(hi - lo, 1e-9), []
        for y, _ in ends:
            ys.append(max(y, ys[-1] + gap) if ys else y)
        for (y, name), yl in zip(ends, ys):
            ax.annotate(name, (t.index[-1], y), xytext=(t.index[-1] + 0.12, yl),
                        va="center", fontsize=8, color=INK, annotation_clip=False)
    ax.text(0.99, 0.02, f"y range: {hi - lo:.2f} pp", transform=ax.transAxes,
            ha="right", fontsize=8, color=SEC)
    ax.set_xlabel("self-training iteration (0 = supervised only)")
    ax.set_ylabel("test accuracy, %")
    ax.grid(axis="y", color=GRID)
    ax.legend(frameon=False, fontsize=8, title=", ".join(by), title_fontsize=8)
    ax.set_title(f"{exp}: accuracy over iterations", loc="left", fontsize=10)
    fig.tight_layout()
    return fig


def per_class_gain(df, exp, select="final", **filters):
    """Per-class test accuracy, iteration 0 vs chosen iteration (mean over seeds), in %.
    Example: per_class_gain(df, "E1", backbone="clip", labels_per_class=1)"""
    d = df[df.exp == exp]
    for k, val in filters.items():
        d = d[d[k] == val]
    cols = [f"tacc_{c}" for c in STL10_CLASSES]
    first = d[d.iter == 0][cols].mean() * 100
    if select == "final":
        last = d[d.iter == d.iter.max()][cols].mean() * 100
    else:
        idx = d.groupby(CFG + ["seed"]).val_acc.idxmax()
        last = d.loc[idx, cols].mean() * 100
    out = pd.DataFrame({"sup": first.values, "ssl": last.values}, index=STL10_CLASSES)
    out["gain"] = out.ssl - out.sup
    return out.sort_values("gain")


# ---------------------------------------------------------------- one call per experiment
def report(df, exp, select="final", save_dir=None, iterations=False):
    try:
        from IPython.display import display
    except ImportError:  # plain python (not a notebook)
        display = lambda t: print(t.to_string())
    print(f"\n=== {VIEWS[exp]['title']}  (select={select}) ===")
    display(summary(df, exp, select).round(3))
    fig = plot_experiment(df, exp, select)
    figs = {f"{exp}_summary": fig}
    if iterations:
        figs[f"{exp}_iterations"] = plot_iterations(df, exp)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        for name, f in figs.items():
            f.savefig(f"{save_dir}/{name}.png", dpi=160, bbox_inches="tight")
    plt.show()
