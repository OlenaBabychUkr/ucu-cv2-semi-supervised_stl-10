# UCU CV2 — Semi-Supervised Learning on STL-10 (Group 2)

Study of **when unlabelled images help, when they do not, and why** on **STL-10** (`5,000` labelled train, `8,000` test, `100,000` unlabelled images with out-of-distribution classes; `jxie/stl10`).

We investigate two regimes:
1. **Frozen-feature linear probe + iterative self-training (`E1–E10`)** across three representation levels (`convnext_random`, `convnext_in1k`, `clip` `ViT-B-16-quickgelu`) and zero-shot CLIP (`E9`).
2. **End-to-end FixMatch from scratch (`E11`)** with `WideResNet-28-2` at native `96×96` resolution (zero ImageNet leakage).
3. **Section 2.2 Error Analysis** on the best model (`clip`, `k=250`, `test_acc = 99.15%`, `68/8000` errors): confusion matrix, manually tagged 68-error taxonomy, CLIP attention maps, ConvNeXt-Tiny GradCAM, and FixMatch WideResNet GradCAM.

---

## Repository structure

| File / Folder | Purpose |
|---|---|
| `stl_data.py` | Load `jxie/stl10`, fix text-sorted class mapping (`"1".."10"`), build fixed `val` (1000) / `pool` (4000) splits (`splits.json`), and `random` / `typical` / `diverse` label sampling. |
| `extract_features.py` | One-time GPU feature extraction for `convnext_random`, `convnext_in1k`, and `clip` (`ViT-B-16-quickgelu`) into `features/`. |
| `ssl_core.py` | Core frozen-feature `LogisticRegression` + per-class top-k self-training loop (`C` tuned on `val` only). |
| `run_experiments.py` | Declarative experiment grid (`E1–E8`, `E10`) over 3 seeds (`0, 1, 2`). |
| `zero_shot.py` | `E9`: Zero-shot CLIP prompt evaluation (`name_only`, `photo`, `ensemble`), template chosen on `val`. |
| `analysis.py` | Merge `results/*.csv`, aggregate `mean ± std` (`sup`, `ssl`, `gain`), and plot per-experiment / per-iteration curves. |
| `figures.py` | Generate report-ready figures and one-line takeaways for `E1–E10`. |
| `fixmatch.py` | `E11`: End-to-end `WideResNet-28-2` FixMatch (`supervised` vs `fixmatch_clean` vs `fixmatch_stl_unlabeled`), checkpoints, and `E11_fixmatch_curves.png`. |
| `error_analysis.py` | Confusion matrix, typical errors gallery, 68-error taxonomy export & summary (`--summarize-taxonomy`), CLIP CLS attention maps, and ConvNeXt / FixMatch GradCAM. |
| `journal.md` | Pre-registered hypotheses, runs, results, conclusions, and bug fixes (`E0`, `E0c`, `E1–E11b`). |
| `HOWTO_hypothesis.md` | Team workflow for adding and logging new hypotheses without modifying `ssl_core.py` or `splits.json`. |
| `results_fixmatch/` | `summary.csv` and `log.csv` from `E11` FixMatch runs. |
| `results_error_analysis/` | Manually tagged `errors_to_label.csv` (`68/68` test errors categorized). |
| `figures/` | Generated PNG figures for `E11` and Section 2.2 Error Analysis. |

---

## Setup

```bash
pip install torch torchvision timm open_clip_torch datasets scikit-learn pandas matplotlib
```

---

## Reproducing the experiments

### 1. Frozen-feature self-training (`E1–E10`)
```bash
# Extract frozen features once on GPU (~5-8 min per backbone)
python extract_features.py --backbones convnext_in1k convnext_random clip

# Run E1-E8, E10 on CPU
python run_experiments.py --out results/results.csv

# Run E9 zero-shot CLIP
python zero_shot.py

# Generate tables and report figures
python -c "from figures import make_all; make_all('results/*.csv', out='figures')"
```

### 2. End-to-end FixMatch from scratch (`E11`)
```bash
python fixmatch.py \
    --out results_fixmatch/summary.csv \
    --log results_fixmatch/log.csv \
    --ckpt-dir checkpoints \
    --fig-dir figures
```
Quick offline verification without downloading STL-10:
```bash
python fixmatch.py --smoke-test
```

### 3. Error analysis & taxonomy (Section 2.2)
```bash
# Generate confusion matrix, 68-error taxonomy sheet/CSV, CLIP attention, ConvNeXt & FixMatch GradCAM
python error_analysis.py \
    --out-dir results_error_analysis \
    --fig-dir figures \
    --n-taxonomy 68 \
    --fixmatch-ckpt checkpoints/fixmatch_fixmatch_clean_k25_s0.pt

# Recompute taxonomy counts and bar chart from tagged CSV
python error_analysis.py \
    --summarize-taxonomy results_error_analysis/errors_to_label.csv \
    --fig-dir figures
```

## Additional WideResNet experiments and report

Експерименти з використання нерозмічених даних STL10.

- [Короткий звіт українською](reports/STL10_REPORT.md) — результати, error analysis та обмеження.
- [WideResNet з нуля](experiments/wrn_stl10/README.md) — Python-код, CLI, усі Colab/Kaggle-ноутбуки, FixMatch/VAT/ICT/Adversarial/Combined.
- [Спільний Kaggle-ноутбук](experiments/wrn_stl10/stl10_combined_kaggle.ipynb) — чотири loss в одній моделі.
- [Виконаний Kaggle-запуск](reports/evidence/notebooks/notebooke1cb249647.ipynb) — combined 49 епох, результати та error analysis control.
- [Джерела результатів](reports/evidence/notebooks) — виконані snapshots; [інвентар ноутбуків](reports/evidence/notebook_inventory.json).

У корені збережено початковий pipeline: `extract_features.py` → `ssl_core.py` / `run_experiments.py` → `analysis.py` / `error_analysis.py`, окремі `zero_shot.py` та `fixmatch.py`. Гіпотези колег — у [journal.md](journal.md), інструкції — у [HOWTO_hypothesis.md](HOWTO_hypothesis.md).

Frozen-feature і end-to-end експерименти мають різні протоколи; їхні абсолютні accuracy не є контрольованим порівнянням методів. Короткий звіт охоплює WRN-протокол; повне походження вимірювань збережено в `reports/evidence/`.
