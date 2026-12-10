# Building a laptop-sized Nutrition5k subset

Section 5 of Report 3 argues that ECUST-FD is saturated: every `object_id` has one fixed weight, so
the label is essentially a lookup of the food type and ResNet18 stops at the category-mean oracle
(MAE 20.90 vs 20.71). The follow-up needs a dataset where **portion size actually varies**, which is
what Nutrition5k provides — but its full download is 181.4 GB and a full training run does not fit on
a single laptop CPU/GPU. This document records how the dataset is reduced to something that fits while
keeping the label distribution intact.

`scripts/prepare_nutrition5k.py` implements the whole reduction in one pass.

## 1. What is dropped and what is kept

The archive root (inside the bucket, under the `nutrition5k_dataset/` prefix) is
`imagery/`, `metadata/`, `dish_ids/`, `scripts/`.

| Source material | Decision |
|---|---|
| `imagery/side_angles/<dish_id>/` — 4 rotating videos per dish, ~20k clips | dropped; the bulk of the 181.4 GB |
| `imagery/realsense_overhead/<dish_id>/depth_raw.png` | dropped — the model consumes RGB only |
| `imagery/realsense_overhead/<dish_id>/depth_color.png` | dropped — human-readable visualisation, not model input |
| `imagery/realsense_overhead/<dish_id>/rgb.png` | **kept** |
| `metadata/dish_metadata_cafe1.csv`, `cafe2.csv` | kept, merged |

Note the layout: overhead images are **one folder per dish** containing `rgb.png`,
`depth_raw.png` and `depth_color.png`, not flat files. Keeping only `rgb.png` removes roughly
two thirds of that block without deleting a single training example — this is the "no sample
loss" reduction and the one with the best return per byte.

Measured object sizes on the real bucket (sampled directly from the storage API): `rgb.png`
≈ 410–430 KB, `depth_raw.png` ≈ 84–190 KB, `depth_color.png` ≈ 128–300 KB per dish. With
~3.5k of the 5k dishes having overhead imagery, the RGB-only block lands in the low single-digit
GB. Exact figure: `gsutil du -sh gs://nutrition5k_dataset/nutrition5k_dataset/imagery/realsense_overhead`.

## 2. Two further knobs, both optional

- `--resize 384` re-encodes each kept image to a 384 px long side when copying. Typical padding of
  ~70 % over the original JPEG at 224 training resolution; it is **lossy preprocessing**, so the resize
  is written into `subset_report.json` for reproducibility. Omit the flag to copy files untouched.
- `--n 800` keeps only 800 dishes, sampled with stratification (see below).

At training time the images are resized again to `--img-size` (default 224), so the on-disk resize only
buys disk space and I/O, not accuracy.

## 3. Splitting must happen on `dish_id`, never on images

A dish appears in several frames, and both `cafe1` and `cafe2` describe different dishes. Splitting
per image would put several near-identical frames of the same plate on both sides of the split and
inflate the metrics. Here `dish_id` *is* the group key — unlike ECUST-FD, no Union-Find is needed,
because the dataset already exposes a clean identifier.

## 4. Stratified sampling by calorie quantile

Calories in Nutrition5k are strongly right-skewed (a salad and a pizza differ by an order of
magnitude). A plain `sample(n)` would therefore shift the label distribution whenever the subset is
small. Instead the usable dishes are cut into `--bins` quantile bins and each bin contributes a share
proportional to its size (largest-remainder rounding so the total is exactly `n`). If a bin runs dry,
the shortfall is topped up from the remaining dishes.

## 5. Filtering funnel

```bash
python scripts/prepare_nutrition5k.py \
  --meta-dir  /data/nutrition5k/metadata \
  --image-dir /data/nutrition5k/imagery/realsense_overhead \
  --out-dir   data/nutrition5k_subset \
  --n 1000 --bins 8 --resize 384
```

`--image-dir` accepts either the official per-dish layout (`<dir>/dish_x/rgb.png`) or a flat
folder of one image per dish, so the script can also re-subset its own previous output.

The script prints every step of the funnel so the numbers can be quoted directly. Run against the
real metadata archive (5006 dishes):

```
[3/6] filtering
  start                                5006
  - missing calorie label        0  -> 5006
  - kcal <= 30                 865  -> 4141
  - kcal > 1500                  7  -> 4134
  - mass <= 30                 147  -> 3987
  - mass > 1200                  3  -> 3984
  - kcal/g outside [0.2, 2.5]  343  -> 3641
  - no matching image file    1012  -> 2629
```

The last step is the real bottleneck: ~3 490 overhead RGB frames were downloaded, and 1 012 of the
3 641 clean dishes have no frame among them, so the image join — not the calorie filter — sets the
final pool of **2 629** dishes.

The thresholds matter. Raw calories in the archive run from 0 to **9485 kcal**, mean 224, standard
deviation **312** — the tail is wider than the mean, so a handful of catering trays would dominate a
plain MSE loss. After the filters: mean 244.7, std 193.9, 25–75 % at 90.6–352.5, max 1324.1.

Rows are dropped only when they cannot be trained on. No per-class balancing is applied, because that
would change what the model is asked to predict. Three traps are worth recording:

- **The metadata files have no header row, and rows are ragged.** A dish with many ingredients has
  ~190 fields, a simple one far fewer, so `pd.read_csv` fails with
  `Expected 125 fields in line 21, saw 188`, while `header=0` would silently promote the first dish to
  column names. The script parses with the `csv` module and keeps the first six fields:
  `dish_id, total_calories, total_mass, total_fat, total_carb, total_protein`.
  The 7th field is `ingr_1_id`, **not** `num_ingrs`.
- **`cafe2` carries no calorie labels** — `total_calories` is `0.000000` on all 238 rows while mass and
  macros are populated, so the whole file disappears at the `kcal <= 30` step. All usable dishes come
  from `cafe1`.
- **Only ~3490 of the 5006 dishes have overhead RGB imagery.** The README hedges with "when
  available"; the remaining ~1500 have video only, so the image join, not the calorie filter, is what
  caps the pool.

## 6. Outputs

```
data/nutrition5k_subset/
├── dish_metadata.csv                 # dish_id, total_calories, total_mass, ... (subset rows only)
├── imagery/overhead/<dish_id>.jpg
├── subset_report.json                # all CLI args, funnel counts, per-bin coverage, stats
└── subset_calorie_distribution.png   # full vs subset histogram
```

`subset_report.json` is the audit trail: it records the seed, the number of bins, whether a lossy
resize was applied, and the mean/std/min/max of the full set versus the subset, so a reviewer can
check that the subset did not drift.

## 7. Verified behaviour

Run against the **real** metadata archive (cafe1 + cafe2, 5006 dishes) the parse and the funnel come
out exactly as quoted in §5, ending at 3641 usable rows before the image join.

Stratified sampling itself was validated on a synthetic stand-in (701 metadata rows / 607 images,
8 bins, `--n 150`):

- 150 dishes selected = 24.8 % of the usable pool;
- per-bin retention 24–25 % in every bin, i.e. the stratification holds;
- mean 290.9 → 287.5 kcal, std 157.3 → 149.0;
- 150 images written in 6.7 s.

The end-to-end run was completed afterwards: the ~3 490 overhead RGB frames were downloaded (~1.5 GB),
the join left **2 629** dishes, and `--n 1000 --bins 8` selected the stratified subset used for the
Stage 4 experiments (699 / 151 / 150 train / val / test). The logs in `stage4/logs/` start with the
line `[data] metadata: dish_metadata.csv -> 2629 rows`, so the two numbers can be checked against each
other.

## 8. Suggested subset sizes

| Purpose | Dishes | Rationale |
|---|---|---|
| Debugging the pipeline | 200–400 | one epoch in minutes on CPU |
| Course-scale results | 800–1200 | enough per quantile bin to keep test MAE stable |

Test split is 15 % of dishes, so 1000 dishes leaves ~150 test plates — the same order as ECUST-FD's
533 test images, which keeps the two reports comparable in terms of metric noise.

## 9. Known limitations

- **No scale reference.** ECUST-FD at least had a coin; the overhead camera in Nutrition5k is at a
  fixed 35.9 cm, so apparent size still carries information, but nothing in the image states it.
- **Domain shift.** Plated cafeteria dishes with many ingredients are visually far from single-fruit
  photos. Absolute MAE is therefore not comparable across the two datasets; only within-dataset
  model rankings are.
- **Label noise.** `total_calories` is computed from per-ingredient nutrition tables, not measured by
  bomb calorimetry, so part of the irreducible error is in the labels themselves.