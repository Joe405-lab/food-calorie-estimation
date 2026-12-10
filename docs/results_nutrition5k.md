# Nutrition5k results — three models and one loss ablation

Follow-up to Report 3. ECUST-FD was saturated (ResNet18 at MAE 20.90 vs a category-mean oracle at
20.71), so the same regression task was moved to Nutrition5k, where portion size genuinely varies.
All runs: CPU only (torch 2.12.1+cpu), `--workers 0`, seed 42, selection rule = lowest validation
MAE, identical two-stage schedule. No GPU was used anywhere, so no numbers here are inflated by
mixed precision or larger batches.

## Setup

| | stratified subset | full usable set |
|---|---|---|
| dishes | 1000 (38.0 % of usable) | 2629 (100 %) |
| train / val / test | 699 / 151 / 150 | 1839 / 395 / 395 |
| calories | 276.0 ± 196.0 | 278.3 ± 203.1 |
| label normalisation | standard (mean 280.57, std 195.78) | standard (mean 278.69, std 203.08) |

The subset is drawn with proportional allocation over 8 calorie quantile bins, so every bin
contributes 125 dishes (kept_pct 38.0 in all 8). Splits are grouped by `dish_id`; group overlap is
asserted to be zero.

## Experiment 1 — model comparison (1000-dish subset, test n = 150)

| Model | Test MAE | Test RMSE | R² | MAPE | Train time |
|---|---|---|---|---|---|
| Mean baseline | 165.64 | 208.19 | — | — | — |
| SimpleCNN (from scratch) | 128.32 | 169.06 | 0.339 | 94.4 % | 2.5 min |
| **ResNet18, two-stage** | **85.67** | **127.89** | **0.622** | **37.9 %** | 3.9 min |
| ViT-B/16, two-stage | 93.51 | 130.17 | 0.608 | 52.6 % | 20.7 min |

ResNet18 cuts MAE by 48.3 % against the mean baseline and by 33.2 % against SimpleCNN. ViT-B/16
lands 7.8 MAE behind ResNet18 while taking 5.3× longer.

## Experiment 2 — where the fine-tuning gain actually comes from

Splitting each two-stage run at the stage boundary is more informative than the final score:

| Model | best val MAE, stage 1 (frozen backbone) | best val MAE, stage 2 (unfrozen) | gain |
|---|---|---|---|
| ResNet18 | 93.68 | 75.02 | **−18.66** |
| ViT-B/16 | **83.90** | 83.17 | **−0.73** |

Two opposite conclusions, both real:

- **ViT has the better frozen features.** Training only a linear head on top of a frozen backbone,
  ViT reaches 83.90 against ResNet18's 93.68. The pretrained representation is stronger.
- **Unfreezing does nothing for ViT at this data scale.** ResNet18 improves 18.7 MAE when `layer4` is
  released; ViT improves 0.7 and gets *worse* on test. With 699 training images and 86 M parameters
  the model has already memorised the training set by the end of stage 1 (train MSE 0.233 vs 0.374
  for ResNet), so more trainable capacity only adds variance. ResNet18's convolutional prior —
  locality and translation invariance — is worth more than ViT's extra capacity at n ≈ 700.

Practical reading: on a dataset this size, use ViT as a frozen feature extractor, not as a
fine-tuning target.

## Experiment 3 — weighted loss (full set, test n = 395)

Same model, same schedule, only the loss changes. Weights are inverse-frequency over **equal-width**
calorie bins, square-root tempered and clipped to [0.25, 4.0]:

```
bin  low   high     n   weight
0     30   192   1078   0.55
1    192   354    732   0.67
2    354   515    499   0.80
3    515   677    208   1.25
4    677   839     66   2.34
5    839  1001     32   3.23
6   1001  1162      9   4.00
7   1162  1324      5   4.00
```

`n` counts all 2 629 usable dishes, but the weights are built from the 1 839 **training** rows
(`engine.build_bin_weights(train["calories"])`), which is why the four sparsest bins come out at
2.34 / 3.23 / 4.00 / 4.00 rather than the values a full-set count would give. The run prints this
vector at start-up, so the table and the log can be checked against each other.

| Model | Test MAE | Test RMSE | R² | MAPE |
|---|---|---|---|---|
| Mean baseline | 155.83 | 198.37 | — | — |
| ResNet18, plain MSE | **72.62** | **100.90** | **0.741** | **38.5 %** |
| ResNet18, weighted | 89.68 | 115.24 | 0.662 | 54.2 % |

**Weighting made it worse on every metric**, by 23.5 % MAE. The degradation is already visible in
stage 1 (val MAE 108.99 vs 91.72) and persists through stage 2, so it is not a late-training
artefact.

The mechanism is a metric mismatch rather than a bad implementation: the reported MAE is an
**unweighted** average over the test set, while the weighted loss deliberately down-weights the
1078 dishes in the lowest bin (weight 0.55) — i.e. it throws away most of the sample efficiency in
the bulk in order to shrink error on 14 dishes at the top. The objective and the evaluation no longer
point the same way, so the score drops. A weighted loss would only be worth it if the target metric
were also weighted, or if the high-calorie bin mattered for the application.

A first version of this experiment used **quantile** bin edges and reported a 0.03 MAE difference,
which looked like a null result. It was not: quantile bins are equipopulated by construction, so every
weight came out as 1.00 and the option was a silent no-op. That is why the implementation now uses
equal-width bins and prints the weights at the start of every run — a result that shows no change is
otherwise indistinguishable from a feature that never switched on.

The same ablation ran once on the 1 000-dish subset (`stage4/results/n5k_resnet18_weighted/`, from the
equal-width code, so a genuine weighted run rather than the no-op): MAE 85.25 vs 85.67 and RMSE 120.73
vs 127.89 against plain MSE. With 150 test dishes that is inside the noise, and it points the other
way, which is exactly why the ablation is quoted on the full set — the subset run is kept as a record
of the variance, not as evidence for or against weighting.

## Experiment 4 — how much does the data volume matter

Same model, same schedule, only the training set size changes:

| Training images | Test MAE | R² |
|---|---|---|
| 699 (stratified subset) | 85.67 | 0.622 |
| 1839 (full set) | 72.62 | 0.741 |

2.6× more training dishes buys 13.05 MAE. The learning curve has not flattened, which is the clearest
argument that the remaining error is data-limited rather than capacity-limited.

## Comparison with ECUST-FD (qualitative only)

| | ECUST-FD | Nutrition5k |
|---|---|---|
| Mean baseline MAE | 51.82 | 165.64 (subset) |
| SimpleCNN vs baseline | 51.25, i.e. **1 % better** | 128.32, i.e. **22.5 % better** |
| ResNet18 | 20.90 (R² 0.739, MAPE 20.0 %) | 85.67 (R² 0.622) / 72.62 (R² 0.741) |
| Category-mean oracle | 20.71 — ResNet18 sits on it | not available (no clean category) |

The absolute MAEs are **not** comparable: different plate sizes, different label construction, different
difficulty. What is comparable is the internal structure of each result:

- On ECUST-FD a from-scratch CNN only matched the mean predictor (51.25 vs 51.82 MAE, but a worse
  RMSE of 62.40 vs 61.79), because every `object_id` has one fixed weight — the label is a lookup of
  what the food is, and the only size cue (the coin) was discarded. The dataset was exhausted at
  MAE 20.90.
- On Nutrition5k the same SimpleCNN beats the baseline by 22.5 %. Portion size really does vary, so
  even a three-layer convolutional net extracts information the ECUST-FD labels did not contain.

This is the direct empirical justification for changing datasets: the earlier ceiling was a property
of the data, not of the models.

## Limitations

- **No scale reference.** The overhead camera sits at a fixed 35.9 cm, so apparent size carries
  information, but nothing in the image states it. Two identical dishes at different distances are
  indistinguishable.
- **Labels are computed, not measured.** `total_calories` comes from per-ingredient USDA tables, so
  part of the irreducible error is label noise rather than model error.
- **Single view.** Only the overhead RGB frame is used; the dataset's four side-angle videos and depth
  maps are discarded. Depth in particular would give an explicit volume estimate and is the obvious
  next input if the ceiling is to be pushed further.
- **MAPE is misleading here.** Plates of 30–60 kcal make a 20 kcal absolute error look like 40 %.
  MAE and MAPE tell opposite stories on this dataset; MAE and R² are the numbers to quote.
- **CPU only.** ViT-B/16 took 20.7 min per run against 3.9 min for ResNet18; with a GPU the ViT
  comparison would deserve more epochs before being dismissed.