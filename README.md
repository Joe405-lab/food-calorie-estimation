# Food Calorie Estimator — from ECUST-FD to Nutrition5k

Course project for **CS 1675 Introduction to Machine Learning** (Fall 2026). Given a single RGB photo of a plate of food, predict
its total energy in kcal. Framed as **regression, not classification**: two plates of the same dish
differ in portion size, so the class label is not the quantity of interest.

**Repository:** <https://github.com/Joe405-lab/food-calorie-estimation>

The repository covers two stages of the same question:

- **Stage 3 — ECUST-FD.** Cleaned data, leak-free splitting, a from-scratch CNN, a two-stage
  fine-tuned ResNet18, and a diagnostic that showed why this dataset cannot go further.
- **Stage 4 — Nutrition5k.** The same protocol re-run on a dataset where portion size genuinely
  varies: three models compared under identical conditions, plus a loss ablation and a data-scaling
  comparison. All runs on a laptop CPU, no GPU.


Reports: [`reports/Project_Report_3_Food_Calorie_Estimator.pdf`](reports/Project_Report_3_Food_Calorie_Estimator.pdf) ·
[`reports/Project_Report_4_Food_Calorie_Estimator.pdf`](reports/Project_Report_4_Food_Calorie_Estimator.pdf)

---

## Stage 3 — ECUST-FD

### Dataset

| | |
|---|---|
| Food types | 19 |
| Images | 2978 raw → **2977** after cleaning |
| Annotations | 6062 rows (2976 of them are the coin) |
| Label | total kcal of all food in the image, mean 116.88, std 71.10 |
| Split | 1998 / 446 / 533 (train / val / test), grouped so that no physical object crosses splits |

Downloaded with `huggingface_hub` from `ai5labsOfficial/ecustfd` (see `scripts/download_data.py`).

### Results (test split, n = 533)

| Model | Test MAE | Test RMSE | R² |
|---|---|---|---|
| Mean baseline (always 112.42 kcal) | 51.82 | 61.79 | — |
| SimpleCNN (from scratch) | 51.25 | 62.40 | — |
| Category-mean oracle (diagnostic) | 20.71 | 33.65 | — |
| **ResNet18, two-stage** | **20.90** | **31.56** | **0.739** |

ResNet18 also reaches MAPE 20.0 %. It cuts MAE by 60 % against the baseline. The from-scratch CNN
only just matches the mean predictor — its MAE is 1 % lower (51.25 vs 51.82) while its RMSE is
worse (62.40 vs 61.79) — so it learns nothing usable about calories.

### Pipeline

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

### Main finding

The category-mean oracle — which is told the true food type and only predicts that type's mean calories,
ignoring portion size — scores MAE 20.71. ResNet18 scores 20.90, i.e. it sits on that ceiling.
Predictions also collapse onto ~12 discrete calorie levels.

So the model has fully exploited the *identity* of the food but learns nothing about *portion size*:
every `object_id` has a single fixed weight and energy, and the only physical size cue (the coin) was
discarded during cleaning. **20.90 is the ceiling of this dataset, not of the model.**

---

## Stage 4 — Nutrition5k

### Why move

Nutrition5k plates cafeteria dishes whose weight and energy were measured rather than looked up, so the
same dish appears at several portion sizes. If the Stage 3 diagnosis is right, a model should now be able
to beat the mean predictor and separate itself from the category-mean oracle. If it cannot, the problem
was the model after all.

### Data reduction

The full archive is **181.4 GB** (video, depth, two viewpoints) and does not fit on a student laptop.
Only the overhead RGB frame of each dish is kept — ~3490 images, ~1.5 GB, **no training example lost** —
fetched with a resumable, depth-excluding `gsutil rsync`:

```bash
gsutil -m rsync -r -x ".*depth.*" \
  gs://nutrition5k_dataset/nutrition5k_dataset/imagery/realsense_overhead data/nutrition5k/images
```

The metadata is then cleaned and joined with the frames. Verified funnel:

| Step | Dishes left |
|---|---|
| `dish_metadata_cafe1.csv` + `cafe2.csv` | 5006 |
| calorie label in 30–1500 kcal | 4141 |
| mass in 30–1200 g | 3984 |
| density in 0.2–2.5 kcal/g | 3641 |
| has a matching overhead frame | **2629** |

Cleaning collapses the label spread from mean 223.98 / std 312.58 / max 9485.82 to mean 244.72 /
std 193.85 / max 1324.08. Two traps worth knowing: the CSV files have **no header row and ragged rows**
(a dish with many ingredients carries ~190 fields), so `pandas.read_csv` fails and `header=0` would
promote the first dish to column names — `scripts/prepare_nutrition5k.py` parses with the `csv` module
and keeps the first six fields; the 7th is `ingr_1_id`, not `num_ingrs`. And **every row of
`cafe2` has `total_calories = 0.000000`**, so all 238 of them are removed by the calorie rule — the
usable pool is `cafe1` only.

### Splits and subsets

Rows are split by **`dish_id`**, never by row; the code asserts zero group overlap. Two subsets are used:

- **`--n 1000 --bins 8`** — main comparison set. Proportional allocation over 8 calorie quantile bins
  (125 dishes each) keeps the label distribution close to the full set (mean 276.0 vs 278.3 kcal).
  Splits: 699 / 151 / 150.
- **`--n 9999`** — the script early-exits and keeps all 2629 dishes in their natural distribution.
  Splits: 1839 / 395 / 395.

### Models and protocol

Three models, one protocol: MSE on z-scored labels, Adam, batch 32, dropout 0.3, seed 42,
ReduceLROnPlateau, and **one selection rule for everyone** — the epoch with the lowest validation MAE.

- **SimpleCNN** — three convolution blocks, global average pooling, one linear output (from-scratch control).
- **ResNet18** — ImageNet-pretrained, two-stage: frozen backbone + head at 1e-3, then `layer4` + head at 1e-4.
- **ViT-B/16** — ImageNet-pretrained, two-stage: frozen backbone + head, then the last encoder block +
  final LayerNorm at 1e-4.

`timm` weights were unreachable on the target network (`huggingface.co:443` blocked), so the ViT is
torchvision's `vit_b_16` with a `Dropout + Linear(768, 1)` head.

### Results

Main comparison, 1000-dish stratified subset (test n = 150):

| Model | Test MAE | Test RMSE | R² | MAPE | Train time (CPU) |
|---|---|---|---|---|---|
| Mean baseline | 165.64 | 208.19 | — | — | — |
| SimpleCNN (from scratch) | 128.32 | 169.06 | 0.339 | 94.4 % | 2.5 min |
| **ResNet18, two-stage** | **85.67** | **127.89** | **0.622** | **37.9 %** | 3.9 min |
| ViT-B/16, two-stage | 93.51 | 130.17 | 0.608 | 52.6 % | 20.7 min |

ResNet18 cuts MAE by **48.3 %** against the baseline and by **33.2 %** against the from-scratch CNN.
ViT-B/16 ends 7.8 MAE behind while taking 5.3× longer.

Where the two-stage schedule pays off:

| Validation MAE | ResNet18 | ViT-B/16 |
|---|---|---|
| stage 1, frozen backbone | 93.68 | 83.90 |
| stage 2, last block released | 75.02 | 83.17 |
| gain from fine-tuning | −18.66 | −0.73 |

The ViT has the stronger frozen representation but gains almost nothing from fine-tuning, and its test
score gets worse — with 699 training images an 86 M-parameter network has already memorised the training
set by the end of stage 1.

Loss ablation on the full 2629-dish set (test n = 395):

| Model | Test MAE | Test RMSE | R² | MAPE |
|---|---|---|---|---|
| ResNet18, plain MSE | **72.62** | **100.90** | **0.741** | **38.5 %** |
| ResNet18, bin-weighted MSE | 89.68 | 115.24 | 0.662 | 54.2 % |

Weighting costs 23.5 % MAE. The weights are inverse-frequency over **equal-width** calorie bins,
square-root tempered and clipped to [0.25, 4.0]. They are computed on the 1 839 training rows (not on
the whole set), which is why the run prints `[0.55, 0.67, 0.80, 1.25, 2.34, 3.23, 4.00, 4.00]`. The
mechanism is a mismatch between objective and metric: evaluation is an *unweighted* mean MAE, while the
loss pushes the 1 078 low-calorie dishes down to weight 0.55.

The first implementation binned by **quantile**, which is equipopulated by construction — every weight
came out as 1.00 and the option was a silent no-op (two otherwise identical runs 0.03 MAE apart). The
equal-width version is what every committed run uses. The same ablation was also run on the 1 000-dish
subset (`stage4/results/n5k_resnet18_weighted/`): there it is a real weighted run, not a no-op, but it
lands at MAE 85.25 vs 85.67 and RMSE 120.73 vs 127.89 against plain MSE — a 150-dish test set cannot
resolve a difference that small, so the table above quotes the full set, where the degradation is
unambiguous. Treat the subset run as noise, not as evidence either way.

### Findings

1. **The Stage 3 ceiling was the dataset's.** On ECUST-FD a from-scratch CNN only matched the mean
   predictor (51.25 vs 51.82 MAE, worse RMSE); here it beats it by 22.5 %. Portion information is
   present once the labels vary it.
2. **More capacity is not a better model.** At ~700–1800 training images a convolutional prior beats
   86 M parameters of ViT; the ViT belongs here as a frozen feature extractor, not a fine-tuning target.
3. **More data still helps.** ResNet18 reaches 72.62 on the full 2629-dish set against 85.67 on the
   1000-dish subset. The two figures come from different test sets, so this is indicative rather than a
   controlled comparison — but it does not look like the saturation seen on ECUST-FD.
4. **An objective has to agree with the metric.** See the ablation above.
5. **Only within-dataset comparisons are legitimate.** ECUST-FD's 20.90 and Nutrition5k's 72.62 measure
   different tasks; quoting them side by side as an improvement would be dishonest.

Details: [`docs/nutrition5k_subset.md`](docs/nutrition5k_subset.md) (reduction and funnel) and
[`docs/results_nutrition5k.md`](docs/results_nutrition5k.md) (full analysis and limitations).

---

## Repository layout

```
.
├── food_calorie_estimator.ipynb    # Stage 3 — ECUST-FD pipeline, run top to bottom
├── requirements.txt                # Stage 3 — ECUST-FD deps (Stage 4: stage4/code/requirements.txt)
├── figures/
│   └── pred_vs_true.png            # ResNet18 predictions on the ECUST-FD test split
├── scripts/
│   ├── download_data.py            # Stage 3 — fetch ECUST-FD into data/ecustfd
│   └── prepare_nutrition5k.py      # Stage 4 — clean metadata, build the laptop-sized subset
├── docs/
│   ├── nutrition5k_subset.md       # Stage 4 — reduction strategy, funnel, known limitations
│   └── results_nutrition5k.md      # Stage 4 — results, ablations, analysis
├── stage4/                         # Stage 4 — the experiments
│   ├── code/                       #   main.py, models.py, engine.py, datasets.py, ...
│   ├── logs/                       #   full console log of every run
│   └── results/<run>/              #   metrics.json, predictions.csv, pred_vs_true.png
└── reports/
    ├── Project Proposal_ Food Calorie Estimator.docx
    ├── Project Report 2_ Food Calorie Estimator.docx
    ├── Project_Report_3_Food_Calorie_Estimator.pdf
    └── Project_Report_4_Food_Calorie_Estimator.pdf
```

`stage4/results/` holds six runs: `n5k_simplecnn`, `n5k_resnet18`, `n5k_vit`,
`n5k_resnet18_weighted` (subset weighted run, see the loss ablation above), `n5kfull_resnet18`,
`n5kfull_resnet18_weighted`.
Each `metrics.json` records the complete argument set, the seed, the split sizes, the
label-normalisation statistics and the winning checkpoint, so any row of any table can be replayed
exactly. Weights (`*.pth`), the dataset and the image subsets are not committed.

## How to run

### Stage 3 — ECUST-FD

```bash
pip install -r requirements.txt      # Python 3.11
python scripts/download_data.py      # ~2978 images into data/ecustfd
jupyter lab food_calorie_estimator.ipynb
```

Then **run all cells top to bottom**. The notebook is self-contained and needs no GPU. If the dataset
already lives elsewhere, point to it instead of downloading again:

```bash
set ECUSTFD_DIR=D:\path\to\ecustfd      # Windows
export ECUSTFD_DIR=/path/to/ecustfd     # Linux / macOS
```

### Stage 4 — Nutrition5k

The metadata CSV files and the overhead frames come from the public
`gs://nutrition5k_dataset/nutrition5k_dataset` bucket; the command above fetches only the RGB frames.
Then:

```bash
pip install -r stage4/code/requirements.txt

# clean metadata, join with images, draw the stratified 1000-dish subset
python scripts/prepare_nutrition5k.py --meta-dir data/nutrition5k/metadata \
  --image-dir data/nutrition5k/images --out-dir data/n5k_subset_1000 \
  --n 1000 --bins 8 --resize 384

# train (~4 min for ResNet18 on a laptop CPU)
python stage4/code/main.py --dataset nutrition5k --data-root data/n5k_subset_1000 \
  --model resnet18 --out-dir runs/n5k_resnet18 --workers 0
```

Add `--loss weighted`, `--model simplecnn` or `--model vit_b16` to reproduce another row of the tables.

## Reproducibility notes

- All random seeds are fixed to 42 (`random`, `numpy`, `torch`).
- Test metrics are always reported from the checkpoint with the best validation MAE, so all models are
  compared under the same selection rule.
- **Use `--workers 0` on Windows.** Worker processes are spawned, not forked: three loaders × 4 workers
  means 12 interpreters re-importing torch. One epoch of 24 images took 83.6 s with `--workers 4` and
  0.9 s with `--workers 0`.
- Everything reported here ran on CPU with torch 2.12.1+cpu; the only download needed is the ImageNet
  checkpoint (~45 MB for ResNet18, ~330 MB for ViT-B/16) from `download.pytorch.org`.
- The ECUST-FD download may fail behind a strict network with `WinError 10060`; in that case download the
  three CSV files plus the `images/` folder manually into `data/ecustfd`.
