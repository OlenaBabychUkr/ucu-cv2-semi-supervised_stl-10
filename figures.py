"""Report figures: one figure per experiment that shows its point.

    from figures import make_all
    make_all("results/*.csv", out="figures")      # PNGs + printed one-line takeaways

Each make_* function returns the figure and prints a TAKEAWAY line with the key numbers
(computed from the data, ready to adapt for the report). Numbers: test accuracy, mean ± std
over 3 seeds; number of self-training iterations chosen on VAL (select="val") unless stated.

ДЛЯ ЗАХИСТУ: кожен графік має одну думку. Підпис під графіком у звіті = TAKEAWAY + що на осях.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis import (COLORS, GRID, INK, MARKERS, RAMP, SEC, VIEWS, load_results,
                      per_run, plot_experiment, plot_iterations, summary)

NAMES = {"clip": "CLIP ViT-B/16", "convnext_in1k": "ConvNeXt-T (ImageNet)",
         "convnext_random": "ConvNeXt-T (random weights)"}


def _style(ax, xlabel=None, ylabel=None, title=None):
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, loc="left", fontsize=10, color=INK)


def _ms(m, s, d=2):
    return f"{m:+.{d}f} ± {s:.{d}f}"


# ------------------------------------------------------------------ E1 + E9
def make_E1(df, zero_shot_csv="zero_shot.csv", select="val"):
    """Accuracy vs labels per class (sup dashed / self-training solid) + gain panel.
    Zero-shot CLIP (E9, template chosen on val) as a horizontal reference line."""
    s = summary(df, "E1", select).reset_index()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    ks = sorted(s.labels_per_class.unique())
    for i, b in enumerate(["clip", "convnext_in1k"]):
        d = s[s.backbone == b].sort_values("labels_per_class")
        if d.empty:
            continue
        c, m = COLORS[i], MARKERS[i]
        a1.plot(d.labels_per_class, d.sup, ls="--", color=c, marker=m, ms=7, mfc="white",
                mew=2, lw=2)
        a1.plot(d.labels_per_class, d.ssl, ls="-", color=c, marker=m, ms=7, mec="white",
                mew=1.5, lw=2, label=NAMES[b])
        x = d.labels_per_class * (1.07 if i == 0 else 0.93)
        a2.errorbar(x, d.gain, yerr=d.gain_sd, color=c, marker=m, ms=7, lw=2, capsize=3,
                    mec="white", mew=1.5, label=NAMES[b])
    zs_txt = ""
    if zero_shot_csv and os.path.exists(zero_shot_csv):
        z = pd.read_csv(zero_shot_csv)
        best = z[z.split == "val"].sort_values("acc").iloc[-1]["variant"]
        zs = float(z[(z.split == "test") & (z.variant == best)].acc.iloc[0]) * 100
        a1.axhline(zs, color=SEC, lw=1.2, ls=":")
        a1.text(ks[0], zs + 0.3, f"zero-shot CLIP, 0 labels: {zs:.1f}%", ha="left",
                fontsize=8.5, color=SEC)
        zs_txt = f" Zero-shot CLIP with no labels: {zs:.2f}%."
    for a in (a1, a2):
        a.set_xscale("log")
        a.set_xticks(ks)
        a.set_xticklabels(ks)
    _style(a1, "labelled images per class (log scale)", "test accuracy, %",
           "supervised (hollow, dashed) vs + self-training (filled)")
    a1.legend(frameon=False, loc="lower right", fontsize=9)
    a2.axhline(0, color=SEC, lw=1)
    _style(a2, "labelled images per class (log scale)", "gain, pp (mean ± std, 3 seeds)",
           "gain from unlabelled data")
    fig.suptitle("E1 / E9  Unlabelled data help only far from the ceiling", x=0.01,
                 ha="left", fontsize=11)
    fig.tight_layout()
    g = s.set_index(["backbone", "labels_per_class"])
    parts = [f"{NAMES[b]}: 1 label {_ms(*g.loc[(b, 1), ['gain', 'gain_sd']], 1)} pp, "
             f"10 labels {_ms(*g.loc[(b, 10), ['gain', 'gain_sd']], 2)} pp"
             for b in ["clip", "convnext_in1k"] if (b, 1) in g.index and (b, 10) in g.index]
    print("TAKEAWAY E1:", "; ".join(parts) + "." + zs_txt)
    return fig


# ------------------------------------------------------------------ E2
def make_E2(df, select="val"):
    """Gain per backbone ordered weak -> strong; baseline accuracy in the tick labels."""
    s = summary(df, "E2", select).reset_index()
    order = [b for b in ["convnext_random", "convnext_in1k", "clip"] if b in set(s.backbone)]
    ks = sorted(s.labels_per_class.unique())
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = np.arange(len(order))
    for i, k in enumerate(ks):
        d = s[s.labels_per_class == k].set_index("backbone").loc[order]
        ax.errorbar(x + (i - (len(ks) - 1) / 2) * 0.12, d.gain, yerr=d.gain_sd,
                    color=COLORS[i], marker=MARKERS[i], ms=8, lw=0, elinewidth=2, capsize=3,
                    mec="white", mew=1.5, label=f"{k} labels per class")
    ticks = []
    for b in order:
        sup = s[s.backbone == b].set_index("labels_per_class").sup
        ticks.append(NAMES[b].replace(" (", "\n(") + "\nsupervised: "
                     + " / ".join(f"{sup[k]:.0f}%" for k in ks))
    ax.set_xticks(x)
    ax.set_xticklabels(ticks, fontsize=8.5)
    ax.axhline(0, color=SEC, lw=1)
    ax.set_xlim(-0.5, len(order) - 0.5)
    _style(ax, None, "gain, pp (mean ± std, 3 seeds)",
           "E2  Gain needs features that are good, but not too good")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    g = s.set_index(["backbone", "labels_per_class"])
    k0 = ks[0]
    print("TAKEAWAY E2: at " + str(k0) + " labels/class gain = " + "; ".join(
        f"{NAMES[b]} {_ms(*g.loc[(b, k0), ['gain', 'gain_sd']])} pp "
        f"(supervised {g.loc[(b, k0), 'sup']:.1f}%)" for b in order) + ".")
    return fig


# ------------------------------------------------------------------ E4
def make_E4(df):
    """Gain vs amount of U: iterations chosen on val vs always 5 iterations."""
    fig, ax = plt.subplots(figsize=(7, 4))
    out = {}
    for i, (sel, lab) in enumerate([("val", "iterations chosen on val"),
                                    ("final", "always 5 iterations")]):
        s = summary(df, "E4", sel).reset_index().sort_values("n_unlabeled")
        out[sel] = s
        ax.errorbar(s.n_unlabeled * (1.04 if i else 0.96), s.gain, yerr=s.gain_sd,
                    color=COLORS[i], marker=MARKERS[i], ms=7, lw=2, capsize=3, mec="white",
                    mew=1.5, ls="-" if i == 0 else "--", label=lab)
    ax.axhline(0, color=SEC, lw=1)
    ax.set_xscale("log")
    n = out["val"].n_unlabeled
    ax.set_xticks(n)
    ax.set_xticklabels([f"{int(v / 1000)}k" for v in n])
    _style(ax, "unlabelled images |U| (official unlabelled set, log scale)",
           "gain, pp (mean ± std, 3 seeds)",
           "E4  More unlabelled data do not help; without early stopping they hurt")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    f = out["final"]
    print(f"TAKEAWAY E4: with val-chosen iterations gain {out['val'].gain.min():+.2f}..."
          f"{out['val'].gain.max():+.2f} pp at every |U|; with 5 iterations "
          f"{f.gain.iloc[0]:+.2f} pp (|U|={int(f.n_unlabeled.iloc[0])}) -> {f.gain.iloc[-1]:+.2f} pp "
          f"(|U|={int(f.n_unlabeled.iloc[-1])}), within ~1 std.")
    return fig


# ------------------------------------------------------------------ E5
def make_E5(df, select="final"):
    """Gain vs fraction of U pseudo-labelled, with pseudo-label accuracy written on points."""
    s = summary(df, "E5", select).reset_index().sort_values("frac")
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.errorbar(s.frac, s.gain, yerr=s.gain_sd, color=COLORS[0], marker="o", ms=8, lw=2,
                capsize=3, mec="white", mew=1.5)
    for _, r in s.iterrows():
        if not np.isnan(r.pseudo_acc):
            ax.annotate(f"{r.pseudo_acc * 100:.1f}%", (r.frac, r.gain + r.gain_sd),
                        xytext=(0, 6), textcoords="offset points", ha="center",
                        fontsize=8, color=SEC)
    ax.text(0.01, 0.98, "grey numbers = accuracy of the pseudo-labels", transform=ax.transAxes,
            fontsize=8, color=SEC, va="top")
    ax.axhline(0, color=SEC, lw=1)
    ax.set_xscale("log")
    ax.set_xticks(s.frac)
    ax.set_xticklabels([f"{f:g}" for f in s.frac])
    _style(ax, "fraction of U given a pseudo-label (log scale)",
           f"gain, pp (mean ± std, 3 seeds; iterations={select})",
           "E5  Quantity wins when pseudo-labels are (almost) all correct")
    fig.tight_layout()
    b = s.loc[s.gain.idxmax()]
    print(f"TAKEAWAY E5: best frac={b.frac:g}: {_ms(b.gain, b.gain_sd)} pp; pseudo-label "
          f"accuracy {s.pseudo_acc.min() * 100:.1f}-{s.pseudo_acc.max() * 100:.1f}% at all fractions "
          f"(clean U).")
    return fig


# ------------------------------------------------------------------ E7
def make_E7(df):
    """Test accuracy over self-training iterations: clean labels vs 1 wrong label per class."""
    d = df[df.exp == "E7"]
    ks = sorted(d.labels_per_class.unique())
    fig, axes = plt.subplots(1, len(ks), figsize=(5.2 * len(ks), 4), sharey=False)
    axes = np.atleast_1d(axes)
    for ax, k in zip(axes, ks):
        t = d[d.labels_per_class == k].groupby(["label_noise", "iter"]).test_acc
        mean, sd = t.mean().unstack(0) * 100, t.std().unstack(0) * 100
        for i, noise in enumerate(mean.columns):
            lab = "all labels correct" if noise == 0 else f"{noise} wrong label per class"
            ax.errorbar(mean.index, mean[noise], yerr=sd[noise], color=COLORS[i],
                        marker=MARKERS[i], ms=6, lw=2, capsize=2, label=lab,
                        ls="-" if noise == 0 else "--")
        _style(ax, "self-training iteration (0 = supervised only)", "test accuracy, %",
               f"{k} labels per class")
        ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.suptitle("E7  Self-training repairs a wrong label instead of amplifying it", x=0.01,
                 ha="left", fontsize=11)
    fig.tight_layout()
    s = summary(df, "E7", "val")
    k = ks[0]
    r = s.loc[(k, 1)]
    print(f"TAKEAWAY E7: {k} labels/class with 1 wrong label: {r.sup:.1f}% -> {r.ssl:.1f}% "
          f"({_ms(r.gain, r.gain_sd, 1)} pp), pseudo-label accuracy {r.pseudo_acc * 100:.0f}%; "
          f"peak at iteration 1, then slow decline -> stop on val.")
    return fig


# ------------------------------------------------------------------ E8
def make_E8(df, select="val"):
    """Dot plot: accuracy on rare vs frequent classes for supervised / no quota / quota."""
    d = df[df.exp == "E8"]
    r = per_run(df, "E8", select, ["test_acc_rare", "test_acc_freq", "pseudo_frac_rare"])
    sup = d[d.iter == 0][["test_acc_rare", "test_acc_freq"]].mean() * 100
    rows = [("supervised only (iter 0)", sup.test_acc_rare, sup.test_acc_freq, None)]
    for q, lab in [(False, "self-training, no quota"), (True, "self-training, per-class quota")]:
        g = r[r.quota == q]
        rows.append((lab, g.test_acc_rare.mean() * 100, g.test_acc_freq.mean() * 100,
                     g.pseudo_frac_rare.mean()))
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    for i, (lab, rare, freq, share) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([rare, freq], [y, y], color=GRID, lw=3, zorder=1)
        ax.scatter([rare], [y], color=COLORS[1], marker="s", s=70, zorder=2,
                   label="rare classes (4 labels)" if i == 0 else None)
        ax.scatter([freq], [y], color=COLORS[0], marker="o", s=70, zorder=2,
                   label="frequent classes (25 labels)" if i == 0 else None)
        if share is not None and not np.isnan(share):
            ax.annotate(f"rare classes got {share * 100:.0f}% of pseudo-labels", (rare, y),
                        xytext=(0, -15), textcoords="offset points", ha="center",
                        fontsize=8, color=SEC)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.set_ylim(-0.7, len(rows) - 0.4)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.set_xlabel("test accuracy on the class group, %")
    ax.legend(frameon=False, fontsize=8.5, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    ax.set_title("E8  Without a quota, pseudo-labels skip the rare classes", loc="left",
                 fontsize=10, pad=24)
    fig.tight_layout()
    print(f"TAKEAWAY E8: rare-class accuracy {rows[0][1]:.1f}% (supervised) -> "
          f"{rows[1][1]:.1f}% without quota (rare share of pseudo-labels "
          f"{rows[1][3] * 100:.0f}%) vs {rows[2][1]:.1f}% with quota "
          f"({rows[2][3] * 100:.0f}%).")
    return fig


# ------------------------------------------------------------------ E10
def make_E10(df, select="final"):
    """Fixed 2000 pseudo-labels: gain and mean confidence of the selected images vs |U|."""
    s = summary(df, "E10", select).reset_index().sort_values("n_unlabeled")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    a1.errorbar(s.n_unlabeled, s.gain, yerr=s.gain_sd, color=COLORS[0], marker="o", ms=7,
                lw=2, capsize=3, mec="white", mew=1.5)
    a1.axhline(0, color=SEC, lw=1)
    a2.plot(s.n_unlabeled, s.mean_conf_sel, color=COLORS[0], marker="o", ms=7, lw=2)
    for a in (a1, a2):
        a.set_xscale("log")
        a.set_xticks(s.n_unlabeled)
        a.set_xticklabels([f"{int(n / 1000)}k" for n in s.n_unlabeled])
    _style(a1, "candidates |U| (2000 pseudo-labels per iteration)",
           f"gain, pp (iterations={select})", "gain")
    _style(a2, "candidates |U| (2000 pseudo-labels per iteration)",
           "mean confidence of selected images", "how strict the selection is")
    fig.suptitle("E10  Choosing from more candidates reduces harm, but adds no accuracy",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    f, l = s.iloc[0], s.iloc[-1]
    print(f"TAKEAWAY E10: |U| {int(f.n_unlabeled)} -> {int(l.n_unlabeled)}: gain "
          f"{_ms(f.gain, f.gain_sd)} -> {_ms(l.gain, l.gain_sd)} pp; confidence of selected "
          f"{f.mean_conf_sel:.2f} -> {l.mean_conf_sel:.2f}.")
    return fig


# ------------------------------------------------------------------ generic ones
def make_generic(df, exp, select="val"):
    fig = plot_experiment(df, exp, select)
    s = summary(df, exp, select)
    best = s.gain.idxmax()
    key = lambda k: ", ".join(map(str, k)) if isinstance(k, tuple) else str(k)
    print(f"TAKEAWAY {exp}: largest gain {_ms(s.gain.max(), s.loc[best, 'gain_sd'])} pp at "
          f"({key(best)}); smallest {s.gain.min():+.2f} pp at ({key(s.gain.idxmin())}).")
    return fig


def make_all(pattern="results/*.csv", out="figures", zero_shot_csv="zero_shot.csv"):
    df = load_results(pattern)
    os.makedirs(out, exist_ok=True)
    makers = {"E1": lambda: make_E1(df, zero_shot_csv), "E2": lambda: make_E2(df),
              "E4": lambda: make_E4(df),
              "E5": lambda: make_E5(df),
              "E7": lambda: make_E7(df), "E8": lambda: make_E8(df),
              "E10": lambda: make_E10(df)}
    for e in ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E10"]:
        if e not in set(df.exp):
            print(f"{e}: no results, skipped")
            continue
        fig = makers[e]() if e in makers else make_generic(df, e)
        fig.savefig(f"{out}/{e}.png", dpi=170, bbox_inches="tight")
        plt.close(fig)
    print(f"saved to {out}/")
    return df
