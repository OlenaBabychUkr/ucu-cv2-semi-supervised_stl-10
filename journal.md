# Experiment journal

Format: Hypothesis (written BEFORE running) → What we ran → Result → Conclusion.
Negative results count.

## E0 — Pipeline check (synthetic data), 2026-12-04
- **Hypothesis:** self-training with a fixed confidence threshold 0.9 adds pseudo-labels.
- **Ran:** `ssl_core.run` on synthetic clustered features, 10 labels/class.
- **Result:** coverage = 0 — no unlabelled image passed the threshold; accuracy unchanged.
  Cause: C is chosen on val; with few labels it is small (strong regularisation), so
  logistic-regression probabilities are flat (max ≈ 0.2–0.4).
- **Conclusion:** replaced the threshold with per-class top-k selection (fraction `frac`
  of U, equal quota per class). Not dependent on probability calibration, prevents one class
  from taking all pseudo-labels. *(LLM appendix candidate: the first version was suggested
  by the LLM and was caught by this test.)*

## E1 — Label budget
- **Hypothesis:** gain from unlabelled data is largest at 4 labels/class and shrinks to ~0 at
  250, because with many labels the linear probe is already near its ceiling.
- **Ran:** CLIP & ConvNeXt-IN1k; 4/10/25/100/250 labels/class; stl_unlabeled 20k; frac 0.2; 3 seeds.
- **Result:** Final (5 iterations): small losses from 10 labels on (CLIP −0.22 pp at 10, ConvNeXt −0.29 pp at 100). Per class (CLIP, 1 label, final): truck +24.2 pp, car +16.3 pp; bird −4.2 pp on average because in seed 0 bird collapses from 96.6 % to 61.0 % over 5 iterations.
- **Conclusion:** confirmed, with the peak at 1 label (not 4). Unlabelled data help only far from the ceiling; the weaker backbone benefits longer. With early stopping on val, self-training switches itself off from 10 labels/class (iteration 0 chosen). The bird collapse is a concrete case of confirmation bias.

## E2 — Representation quality
- **Hypothesis:** on random-ConvNeXt features pseudo-labels are mostly wrong → little or negative
  gain; on CLIP the baseline is already high → small gain; largest gain in between / at 4 labels.
- **Ran:** convnext_random / convnext_in1k / clip; 4 & 25 labels/class; 3 seeds.
- **Result (val, 4 labels):** random 17.36 % → +0.09 ± 0.15 pp; ConvNeXt 92.89 % → +2.65 ± 0.79 pp; CLIP 97.88 % → +0.34 ± 0.41 pp. At 25 labels all ≈ 0. Final: random −0.48 ± 0.97 / −0.67 ± 0.92 pp.
- **Conclusion:** confirmed — the gain is non-monotonic in feature quality. Caveat: the backbones differ in data, architecture, dimension and preprocessing (ConvNeXt crops ~12.5 % of the border), so this is about feature quality, not architecture.

## E3 — Composition of the unlabelled set
- **Hypothesis:** at equal size (3000), clean U helps more than stl_unlabeled, because the
  official unlabelled set contains other classes (OOD) that receive wrong pseudo-labels.
- **Ran:** clean vs stl_unlabeled, n=3000, 10 labels/class, CLIP & ConvNeXt-IN1k; 3 seeds.
- **Result:** ConvNeXt clean +0.42 ± 0.26 vs stl_unlabeled +0.13 ± 0.22 pp; CLIP +0.06 ± 0.10 for both. Final: CLIP −0.14 / −0.08, ConvNeXt +0.01 / −0.01 pp.
- **Conclusion:** direction as expected for ConvNeXt, but the difference is within ~1 std → a tendency, not an established effect. Clearer evidence comes from E11 (FixMatch: clean U 3.0 pp better than OOD U).

## E4 — Amount of unlabelled data
- **Hypothesis:** more U → more gain, saturating; may even drop for the OOD-containing set.
- **Ran:** stl_unlabeled n = 1k / 5k / 20k / 100k; CLIP; 10 labels/class; 3 seeds.
- **Result:** val: 0.00 pp at every size (iteration 0 chosen). Final: −0.00 ± 0.24 (1k), −0.10 ± 0.13 (5k), −0.22 ± 0.11 (20k), −0.24 ± 0.08 pp (100k).
- **Conclusion:** "more is better" refuted. Without early stopping the harm grows with the amount of the OOD-containing set; early stopping on val prevents it.

## E5 — Quantity vs quality of pseudo-labels
- **Hypothesis:** small frac → accurate but few pseudo-labels; frac=1.0 → many wrong labels
  (confirmation bias); optimum in between. Pseudo-label accuracy measured directly (clean U).
- **Ran:** frac = 0.05 / 0.1 / 0.2 / 0.5 / 1.0; clean U 3000; CLIP; 10 labels/class; 3 seeds.
- **Result:** frac = 1.0 best: +0.30 ± 0.29 (val), +0.41 ± 0.18 pp (final); other fractions −0.05 … +0.08 (val). Pseudo-label accuracy 100 % for frac ≤ 0.5, 99.2 % at frac = 1.0.
- **Conclusion:** refuted. With strong features and clean U the pseudo-labels are almost all correct, so quantity wins; the most confident images lie in cluster centres and barely move the boundary. Limitation: clean U only — with OOD images frac = 1.0 may behave differently.

## E6 — Which images get labels
- **Hypothesis:** *which* images are labelled matters more than how many. We expect **diverse**
  labels to help most (they cover more variants of the class). Competing hypothesis: with only
  4 labels **typical** images are better, because atypical ones can be outliers that push the
  boundary the wrong way. Also: after well-chosen labels, self-training adds less.
- **Ran:** random / typical (closest to class mean) / diverse (farthest-point sampling);
  4 & 25 labels/class; CLIP; stl_unlabeled 20k; 3 seeds. Iter 0 = effect without U.
- **Result:** 4 labels, iteration 0: diverse 98.24 %, random 97.88 %, typical 97.55 % (diverse > random in all 3 seeds). Gain (val): diverse +0.37, random +0.34, typical +0.75 pp. 25 labels: typical 98.45 % vs 98.84–98.88 % (lowest in all seeds), gain ≈ 0 for all.
- **Conclusion:** our hypothesis confirmed, the competing one refuted. Typical labels duplicate each other and do not show where the boundary is. Self-training partly compensates for a poor choice of labels (largest gain for typical) — consistent with "after well-chosen labels, self-training adds less". Limitation: selection uses class labels of the pool (oracle grouping).

## E7 — One wrong label per class
- **Hypothesis:** self-training **amplifies** the error: the wrong label pulls its neighbours,
  they get the same wrong pseudo-label (classes "merge"). Stronger at 4 labels (25% noise) than
  at 25 (4%). Competing: correct neighbours are the majority and outweigh one error.
- **Ran:** label_noise 0 / 1; 4 & 25 labels/class; clean U 3000 (pseudo-label accuracy measurable).
- **Result:** 4 labels: 83.62 % → 97.15 % (+13.52 ± 1.60 pp, val), pseudo-label accuracy 100 %. Over iterations: 83.6 → 96.9 (iter 1) → 96.1 % (iter 5). 25 labels: 98.74 %, gain +0.01 pp.
- **Conclusion:** the competing hypothesis holds. The wrong example is a minority and the most confident predictions lie far from it, so the selected pseudo-labels are correct and outweigh it. The slow decline after iteration 1 shows the error partly returns → stop on val. Main unexpected result of the project.

## E8 — Imbalanced labels, with / without per-class quota
- **Hypothesis:** without a quota, pseudo-labels drift to the classes with more labels (the model
  is more confident there) → rare classes get worse. The per-class quota partly fixes this.
  Strongest for classes without compact clusters (cat/dog, car/truck, deer/horse).
- **Ran:** 5 random classes (per seed) with 4 labels, 5 with 25; quota on / off; clean U 3000.
  Metrics: test_acc_rare, test_acc_freq, pseudo_frac_rare.
- **Note (synthetic test):** with very strong regularisation (C=0.001) the model never predicted
  rare classes at all (rare acc = 0, so no pseudo-labels for them either). If this shows up on real
  data, it is a finding in itself; a possible fix to try is `class_weight="balanced"`.
- **Result:** rare-class accuracy 95.0 % (iteration 0) → 96.2 % without quota vs 98.2 % with quota; share of pseudo-labels given to rare classes 0 % vs 50 %. Overall gain +0.60 ± 0.56 vs +1.43 ± 0.73 pp.
- **Conclusion:** confirmed — without a quota rare classes receive no pseudo-labels at all. The quota is a necessary part of the method. (Per-class breakdown by cluster compactness not analysed.)

## E9 — Zero-shot CLIP (no labels)
- **Hypothesis:** CLIP aligns images and text, so with good prompts labels are hardly needed:
  zero-shot beats the linear probe trained on ≤10 labels/class. We look for the k where the
  trained model catches up (E1 now includes k=1).
- **Ran:** `zero_shot.py`, prompts: name only / "a photo of a {}." / ensemble of 8; template
  chosen on val.
- **Result:** test: name only 96.81 %, "a photo of a {}." 98.38 %, ensemble 98.25 % (chosen on val, val 98.3 %). Linear probe: 1 label 86.85 % (93.31 % with self-training), 4 labels 97.88 %, 10 labels 98.59 %.
- **Conclusion:** confirmed. Zero-shot ≈ 10 labels/class and beats 1 label/class even with self-training. The prompt wording matters ~1.5 pp. Limitation: STL-10 class names are simple words.

## E10 — Choosing from better candidates
- **Hypothesis:** with a FIXED number of pseudo-labels (2000/iteration), a larger U means a
  stricter selection (we choose from better candidates) → higher accuracy. Together with E4
  (where the number of pseudo-labels grows with U) this separates "more pseudo-labels" from
  "better pseudo-labels". Risk: the extra candidates in the 100k set include other classes.
- **Ran:** n_pseudo 2000; stl_unlabeled n = 2000 (no selection) / 5k / 20k / 100k; CLIP; 10 labels/class.
  Extra metric: mean confidence of the selected images.
- **Result:** mean confidence of selected images 0.84 → 0.92 → 0.94 → 0.96. Gain (final): −0.54 ± 0.44, −0.58 ± 0.35, −0.40 ± 0.21, −0.87 ± 0.94 pp (100k seeds: −1.55, +0.20, −1.26). Val: 0.00 … +0.06 pp (iteration 0 chosen in most runs).
- **Conclusion:** Higher confidence does not give higher accuracy: among 100k candidates there are OOD images the model is confidently wrong about. Note: before the E0c fix this experiment suggested the opposite ("less harm with more candidates") — the effect is fragile.

## E0c — CLIP activation mismatch (bug fix), 2026-12-05
- **Observed:** open_clip warned "QuickGELU mismatch ... pretrained tag 'openai' (quick_gelu=True)".
  The first version loaded OpenAI CLIP weights into the `ViT-B-16` config (standard GELU), so every
  layer computed a slightly different activation than the one the weights were trained with.
- **Fix:** config `ViT-B-16-quickgelu`; CLIP features re-extracted, all CLIP experiments re-run.
  Old results kept in `results_old_gelu/` for comparison.
- **Before fix:** linear probe (4000 labels) 98.9%; zero-shot test 97.4% (name) / 97.7% (photo) /
  97.6% (ensemble). **After fix:** _fill in_.
- *(LLM appendix: bug in LLM-written code, caught via the library warning.)*

## E11 — End-to-end FixMatch from scratch (WideResNet-28-2)
- **Hypothesis:** unlike frozen random features (`E2`), training a `WideResNet-28-2` end-to-end from scratch with FixMatch (`weak` + `strong` RandAugment consistency at threshold `0.95`) will give a large gain (+10–25 pp) over the supervised baseline at 25 labels/class, because gradients from unlabelled images learn invariant visual features (with zero ImageNet leakage). `clean` U will outperform `stl_unlabeled`, because some OOD images in `stl_unlabeled` will cross `0.95` and corrupt feature learning.
  Competing: the strict `0.95` confidence threshold + strong augmentations filter out most OOD images, so `stl_unlabeled` (20k) matches or beats `clean` U (3.75k) thanks to more confident in-domain examples.
- **Ran:** `fixmatch.py` (`WideResNet-28-2`, 96×96, SGD + cosine + EMA, 4000 steps, 25 labels/class, seed 0) in 3 modes: `supervised` vs `fixmatch_clean` (3750 U, measuring `pseudo_acc`) vs `fixmatch_stl_unlabeled` (20k U). Best checkpoint chosen on `val` only.
- **Result:**
  - `supervised`: `best_val = 40.80%` (step 1400), `test_acc = 40.41%`.
  - `fixmatch_clean` (`3750` clean U): `best_val = 47.00%` (step 3800), `test_acc = 47.56%` (`+7.15 pp` vs supervised). Mask pass rate (`>=0.95`) climbs `2.1% -> 50.4%` and `pseudo_acc` climbs `50.6% -> 61.3%` (60.9% at step 4000). Strongest per-class gains: `airplane` (`52.8% -> 75.9%`), `car` (`50.5% -> 69.0%`), `horse` (`43.6% -> 61.0%`), while fine-grained animal classes (`cat` `31.9% -> 22.4%`, `dog` `29.9% -> 16.8%`) lose accuracy.
  - `fixmatch_stl_unlabeled` (`20000` official U with OOD): `best_val = 44.30%` (step 2800), `test_acc = 44.54%` (`+4.13 pp` vs supervised, `-3.02 pp` behind `clean` despite 5.3× more U). Mask pass rate stays ~9–10 pp lower (`41.2%` at step 4000); `val_acc` peaks at step 2800 (`44.3%`) and drifts down (`41.1–42.5%`) as more OOD images pass `0.95`.
- **Conclusion:** Hypothesis **confirmed** (and competing hypothesis rejected). Unlike frozen random features (`E2`), end-to-end FixMatch from scratch learns useful features from unlabelled images (`+7.15 pp` clean, `+4.13 pp` OOD) with zero ImageNet leakage. However, `0.95` + strong augmentations only partially filter OOD: `stl_unlabeled` trails `clean` by `3.02 pp` and degrades after step 2800. Limitations: single seed (`seed=0`) and 4,000-step budget (`fixmatch_clean` had not plateaued by step 4000).

## E11b — FixMatch BatchNorm momentum & EMA lag (bug fix), 2026-12-07
- **Observed:** First run of `fixmatch.py` (`supervised` mode) kept EMA `val_acc` stuck near random (`0.101–0.112`) for the first 1,000 steps and collapsed from `0.358` (step 1800) to `0.166` (step 2400) even though `loss_s` dropped to `0.008`.
- **Cause:** Copied `BatchNorm2d(momentum=0.001)` + `ema_decay=0.999` from 1M-step FixMatch defaults into a 4,000-step training run, creating a ~2,000-step double lag in EMA BatchNorm running statistics.
- **Fix:** Switched to PyTorch default `BatchNorm2d(momentum=0.1)` and `ema_decay=0.99`, and logged `raw_val_acc` alongside EMA `val_acc`. Re-run immediately converged (`val_acc = 0.368` at step 200, peak `0.408` supervised, `0.470` FixMatch clean).
- *(LLM appendix: bug in LLM-written training config, caught via stalled validation curve inspection.)*
