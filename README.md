# Food Calorie Estimator — ECUST-FD

Course project for **Machine Learning** (ECUST). Given a single RGB photo of a plate of food,
predict its total energy in kcal. Cleaned data, leak-free splitting, a from-scratch CNN baseline,
and a two-stage fine-tuned ResNet18.

Group 9 · 2026

---

## Task

Image → calories (a **regression** task, not classification). The dataset ships the real weight and
energy of every photographed portion, obtained by weighing each item and using a coin in the image as
a physical scale reference.

## Dataset — ECUST-FD

| | |
|---|---|
| Food types | 19 |
| Images | 2978 raw → **2977** after cleaning |
| Annotations | 6062 rows (2976 of them are the coin) |
| Label | total kcal of all food in the image, mean 116.88, std 71.10 |
| Split | 1998 / 446 / 533 (train / val / test), grouped so that no physical object crosses splits |

Downloaded with `huggingface_hub` from `ai5labsOfficial/ecustfd` (see `scripts/download_data.py`).

## Results (test split, n = 533)

| Model | Test MAE | Test RMSE | R² |
|---|---|---|---|
| Mean baseline (always 112.42 kcal) | 51.82 | 61.79 | — |
| SimpleCNN (from scratch) | 51.25 | 62.40 | — |
| Category-mean oracle (diagnostic) | 20.71 | 33.65 | — |
| **ResNet18, two-stage** | **20.90** | **31.56** | **0.739** |

ResNet18 also reaches MAPE 20.0 %. It cuts MAE by 60 % against the baseline; the from-scratch CNN
does not beat the mean predictor at all (its RMSE is worse).

## Pipeline

1. **Merge annotations with portions using a joint key.** Mixed-food images carry several objects under
   one `object_id`, so a single-key merge inflates 3086 rows into 3302. Merging on `(object_id, name)`
   with `validate="many_to_one"` preserves the row count: 3085 matched, 1 unmatched.
2. **Drop the one conflicting image.** `mix012T(4).JPG` is annotated as mango but has no mango entry in
   `portions.csv`; the whole image is removed rather than a single row.
3. **Aggregate to image level.** Calories are summed per image → 2977 labelled images.
4. **Group before splitting.** Several photos of the same object share an `object_id`, so a random split
   would leak the same physical object across train and test. Union-Find links the images into 160
   components, and `GroupShuffleSplit` assigns whole components to one side only (zero overlap verified).
5. **Normalise with ImageNet statistics.** Images are resized to 224×224 and normalised with
   mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`. Feeding raw 0–1 pixels to a pretrained
   backbone was the single largest bug in this project (MAE 97.01 → 20.90 after the fix).
6. **Two-stage fine-tuning.** Stage 1 freezes the backbone (BatchNorm kept in eval mode) and trains the
   regression head only; Stage 2 unfreezes `layer4` plus the head at a 10× lower learning rate.
   Checkpoints are selected by validation MAE.

## Main finding

The category-mean oracle — which is told the true food type and only predicts that type's mean calories,
ignoring portion size — scores MAE 20.71. ResNet18 scores 20.90, i.e. it sits on that ceiling.
Predictions also collapse onto ~12 discrete calorie levels.

So the model has fully exploited the *identity* of the food but learns nothing about *portion size*:
every `object_id` has a single fixed weight and energy, and the only physical size cue (the coin) was
discarded during cleaning. **20.90 is the ceiling of this dataset, not of the model.** The next step is a
dataset where portion size genuinely varies (see Section 5 of Report 3).

## Repository layout

```
.
├── food_calorie_estimator.ipynb   # full pipeline + training + evaluation, run top to bottom
├── requirements.txt
├── scripts/
│   ├── download_data.py           # fetches ECUST-FD into data/ecustfd
│   └── prepare_nutrition5k.py     # builds a laptop-sized Nutrition5k subset (next step)
├── docs/
│   ├── nutrition5k_subset.md      # how and why the Nutrition5k subset is reduced
│   └── results_nutrition5k.md     # three-model comparison, loss ablation, data-scaling
├── figures/
│   └── pred_vs_true.png           # produced by the notebook
└── reports/
    └── Project_Report_3_Food_Calorie_Estimator.pdf
```

## Next step — moving to a dataset with real portion variation

Report 3 concludes that 20.90 is the ceiling of ECUST-FD, not of the model, so the follow-up switches
to **Nutrition5k** (plated cafeteria dishes, per-dish weight and calories measured rather than
looked up). Its full archive is 181.4 GB, which does not fit on a student laptop: `scripts/prepare_nutrition5k.py`
keeps only the overhead RGB frames and the metadata (dropping video, depth and the second viewpoint —
none of the training examples are lost) and optionally draws a calorie-stratified subset of dishes.
See `docs/nutrition5k_subset.md` for the reduction strategy, the split rule (`dish_id` as the group
key) and the verified funnel numbers.

## How to run

```bash
pip install -r requirements.txt      # Python 3.11
python scripts/download_data.py      # ~2978 images into data/ecustfd
jupyter lab food_calorie_estimator.ipynb
```

Then **run all cells top to bottom**. The notebook is self-contained and needs no GPU (~all runs were on
CPU). If the dataset already lives elsewhere, point to it instead of downloading again:

```bash
set ECUSTFD_DIR=D:\path\to\ecustfd      # Windows
export ECUSTFD_DIR=/path/to/ecustfd     # Linux / macOS
```

Training writes `best_simplecnn.pth` and `best_resnet18.pth`. These checkpoints are not committed; they
are regenerated by running the notebook.

## Reproducibility notes

- All random seeds are fixed to 42 (`random`, `numpy`, `torch`).
- Test metrics are always reported from the checkpoint with the best validation MAE, so all models are
  compared under the same selection rule.
- The dataset download may fail behind a strict network with `WinError 10060`; in that case download the
  three CSV files plus the `images/` folder manually into `data/ecustfd`.