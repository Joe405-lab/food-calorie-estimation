# Food Calorie Regression — server edition

Standalone command-line version of the food-calorie project. No notebook, no cell order,
no hard-coded paths: one command trains, evaluates and dumps results. It runs on any Linux
machine with Python, and uses the GPU automatically if there is one.

Everything from the notebook that is worth keeping is here: leak-free grouped splitting,
ImageNet normalisation, the two-stage fine-tune of ResNet18, checkpoint selection by
validation MAE, plus both baselines. What is gone is the exploratory clutter.

Two datasets are supported through the same interface:

| `--dataset` | source | what changes |
|---|---|---|
| `ecustfd` | fruit + coin scale reference | joint-key merge, whole-image drop, Union-Find groups |
| `nutrition5k` | cafeteria dishes, calories + mass | single metadata CSV, `dish_id` as the group key |

---

## 1. Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Check the GPU is visible (skip on a CPU-only box):

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
```

If `cuda.is_available()` is `False` on a GPU machine, the wheel is the CPU build — reinstall with
`pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121` (pick the CUDA
version your server driver supports).

## 2. Data

### ECUST-FD

```bash
# either copy the folder you already have
scp -r ./ecustfd user@server:/data/ecustfd

# or pull it from Hugging Face on the server
python -c "from huggingface_hub import snapshot_download as d; d(repo_id='ai5labsOfficial/ecustfd', repo_type='dataset', local_dir='/data/ecustfd')"
```

Expected layout — `annotations.csv`, `portions.csv`, `food_types.csv`, `images/` (2978 JPGs).

### Nutrition5k

```bash
# full archive, 181 GB
wget https://storage.googleapis.com/nutrition5k_dataset/nutrition5k_dataset.tar.gz

# or only the parts you need
gsutil -m cp -r gs://nutrition5k_dataset/nutrition5k_dataset/imagery/realsense_overhead /data/nutrition5k/
gsutil -m cp gs://nutrition5k_dataset/nutrition5k_dataset/dish_metadata_cafe1.csv /data/nutrition5k/metadata/
gsutil -m cp gs://nutrition5k_dataset/nutrition5k_dataset/dish_metadata_cafe2.csv /data/nutrition5k/metadata/
```

`main.py` reads a **prepared** subset: a `dish_metadata.csv` **with a header**, plus one image per dish.
The raw `cafe1` / `cafe2` files have no header row and ragged rows, and only
`scripts/prepare_nutrition5k.py` parses them — so build the subset first (see the root README):

```bash
python scripts/prepare_nutrition5k.py --meta-dir /data/nutrition5k/metadata \
    --image-dir /data/nutrition5k/realsense_overhead --out-dir /data/n5k_subset \
    --n 1000 --bins 8 --resize 384
python main.py --dataset nutrition5k --data-root /data/n5k_subset --inspect
```

It prints how many dishes matched an image, the calorie distribution and whether mass labels
are present. If the match count is 0, point `--imagery` at the folder that actually holds the
per-dish images.

> Disk: the full archive is 181 GB but the overhead images plus two CSVs are a small fraction of
> that. Download only what you need; do not fill the shared quota.

## 3. Smoke test (do this first, on every new machine)

```bash
python main.py --dataset ecustfd --data-root /data/ecustfd --model resnet18 --smoke
```

24 training images, 1 epoch per stage, ~1 minute. If it prints a metrics block and writes
`runs/exp/metrics.json`, the environment, data paths and pretrained weights are all fine.
Only then start a real run.

## 4. Reproduce the reported ECUST-FD numbers

```bash
python main.py --dataset ecustfd --data-root /data/ecustfd --model resnet18 \
    --epochs 10 --out-dir runs/ecustfd_resnet18
```

Expected test MAE ≈ 20.9, RMSE ≈ 31.6, R² ≈ 0.74. The mean baseline (≈ 51.8) and the
category oracle (≈ 20.7) are printed alongside, so the "is the model still sitting on the
ceiling?" question is answered automatically.

Baseline for comparison:

```bash
python main.py --dataset ecustfd --data-root /data/ecustfd --model simplecnn \
    --epochs 10 --out-dir runs/ecustfd_simplecnn
```

## 5. Run Nutrition5k

```bash
python main.py --dataset nutrition5k --data-root /data/nutrition5k --model resnet18 \
    --epochs 15 --batch-size 64 --workers 8 --out-dir runs/n5k_resnet18
```

Notes specific to this dataset:

- **Label scale.** Dish calories run into the thousands, so labels are standardised with the
  training mean/std by default (`--label-norm auto`). Metrics are always reported in kcal.
- **Grouping.** One image per dish, so `dish_id` is the group key. If you switch to sampled video
  frames, grouping by `dish_id` is what stops the same dish appearing in train and test — keep it.
- **No oracle.** The category-mean oracle needs a food-type label; Nutrition5k has none, so that
  line is skipped and only the mean baseline is printed.
- **Mass is available.** It is carried through the dataframe as `mass` for a later multi-task head;
  nothing in the current model uses it.

## 6. Running on someone else's server

Long jobs must survive an SSH disconnect, so run them inside `tmux` (or `nohup`).

```bash
# 1. log in and start a session
ssh user@server
tmux new -s train

# 2. inside tmux
cd ~/food-calorie-server
conda activate ml          # or: source .venv/bin/activate
python main.py --dataset nutrition5k --data-root /data/nutrition5k --model resnet18 \
    --epochs 15 --batch-size 64 --workers 8 --out-dir runs/n5k_resnet18 2>&1 | tee runs_n5k.log

# 3. detach, then log out
#    Ctrl-b then d
```

Reattach later with `tmux attach -t train`. Watch progress without attaching:

```bash
tail -f runs_n5k.log
nvidia-smi                # GPU usage; if it sits at 0% the data loader is the bottleneck
```

Prefer `nohup` if `tmux` is not installed:

```bash
nohup python main.py --dataset nutrition5k --data-root /data/nutrition5k \
    --model resnet18 --epochs 15 --out-dir runs/n5k > runs_n5k.log 2>&1 &
```

Pull the results back to your laptop:

```bash
scp -r user@server:~/food-calorie-server/runs/n5k_resnet18 ./results
```

Common snags on a shared server:

- **`CUDA out of memory`** → lower `--batch-size` (64 → 32 → 16). With 224×224 ResNet18, 32 is safe on 8 GB.
- **`DataLoader worker killed`** → reduce `--workers`, or run with `--workers 0`.
- **Very slow epochs, GPU idle** → the image folder is on network storage; `--workers 8` helps a lot.
- **No internet for pretrained weights** → download `resnet18-f37072fd.pth` locally into
  `~/.cache/torch/hub/checkpoints/`, or pass `--no-pretrained` (results will be far worse).

## 7. Outputs

Each run writes into `--out-dir`:

```
runs/n5k_resnet18/
├── best_resnet18.pth    # weights of the epoch with the lowest validation MAE
├── metrics.json         # every argument, split sizes, baselines, test metrics, timing, GPU
├── predictions.csv      # predicted / true, one row per test image
└── pred_vs_true.png     # scatter + residual histogram
```

`metrics.json` records the exact command-line arguments, so a run is reproducible from the file alone.

## 8. Command-line reference

| flag | default | meaning |
|---|---|---|
| `--dataset` | required | `ecustfd` or `nutrition5k` |
| `--data-root` | required | dataset directory |
| `--model` | `resnet18` | `resnet18` / `vit_b16` (both two-stage) or `simplecnn` |
| `--loss` | `mse` | `weighted` = inverse-frequency weights over calorie bins |
| `--bins` | 8 | number of calorie bins used by `--loss weighted` |
| `--out-dir` | `runs/exp` | where artifacts go |
| `--epochs` | 10 | epochs **per stage** (ResNet18 therefore trains 20 in total) |
| `--batch-size` | 32 | lower it if the GPU runs out of memory |
| `--workers` | 4 | DataLoader processes — **use 0 on Windows**, see below |
| `--img-size` | 224 | keep 224 for pretrained weights |
| `--lr-head` | 1e-3 | stage-1 / SimpleCNN learning rate |
| `--lr-finetune` | 1e-4 | stage-2 learning rate |
| `--weight-decay` | 1e-4 | Adam weight decay |
| `--dropout` | 0.3 | dropout before the final linear layer |
| `--label-norm` | `auto` | `auto` / `none` / `standard` |
| `--limit` | 0 | use only N rows (quick trials) |
| `--smoke` | off | tiny subset + 1 epoch per stage |
| `--inspect` | off | print dataset info and exit |
| `--device` | `auto` | `cuda`, `cpu`, `cuda:1`, ... |
| `--no-amp` | off | disable mixed precision |
| `--no-pretrained` | off | random init, debugging only |

## 9. Design notes

- **Leak-free split.** Rows are split by `group`, never by row: on ECUST-FD the group is the union of
  all images sharing an `object_id` (photos of one physical fruit), on Nutrition5k it is `dish_id`.
  The script asserts that no group appears in two splits and fails loudly otherwise.
- **Two-stage fine-tune.** Stage 1 freezes the backbone — BatchNorm included, kept in eval mode so its
  running statistics cannot drift — and trains only the head. Stage 2 unfreezes `layer4` plus the head
  at a 10× lower learning rate. Full unfreezing was measurably worse on ~2000 images.
- **One selection rule.** Both models keep the epoch with the lowest validation MAE, so the test
  comparison is apples to apples.
- **`--workers 0` on Windows.** Worker processes are spawned, not forked: three loaders × 4 workers
  means 12 fresh interpreters, each re-importing torch. Measured on a laptop, one epoch of 24 images
  took **83.6 s with `--workers 4` and 0.9 s with `--workers 0`** — the overhead is all process
  startup, not compute. On Linux the same setting is fine.
- **ViT-B/16 rather than ViT-S/16.** `vit_small_patch16_224` lives in `timm`, and timm pulls weights
  from huggingface.co, which is not reachable from the network this was developed on. torchvision
  ships ViT-B/16 and downloads from download.pytorch.org, which works. Base is ~8× ResNet18's
  parameters, so on CPU expect roughly 2–3 min per epoch on 1000 images.
- **Weighted loss.** `--loss weighted` weights each sample by the inverse frequency of its calorie
  bin, so the sparse high-calorie bins are not drowned by the bulk of the distribution. Two details
  are load-bearing: the bins are **equal-width** (quantile bins are equipopulated by construction,
  which makes every weight 1.0 and the option a silent no-op), and the weight is the *square root* of
  the inverse frequency, clipped to `[0.25, 4.0]` — plain inverse frequency gives the rarest bin a
  weight of ~125 on this subset, letting one plate set the gradient. On the 1000-dish subset the
  weights run `0.57 0.66 0.78 1.22 2.34 3.30 4.00 4.00`. It changes the loss only — the head, the
  schedule and the selection rule stay identical, which keeps the comparison with plain MSE clean.
- **ImageNet normalisation is mandatory.** It is baked into the transforms; feeding 0–1 pixels to the
  pretrained backbone was the single biggest bug in the original project (MAE 97.0 → 20.9).
- **The oracle is a diagnostic, not a model.** It is told the true food type and predicts that type's
  training-set mean, ignoring portion size. If a model matches it, the model has learned *what* the
  food is but nothing about *how much* — which is exactly the ECUST-FD ceiling.