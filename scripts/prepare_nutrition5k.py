"""Build a small, representative Nutrition5k subset that trains on a laptop.

Why this exists
---------------
Nutrition5k ships RGB-D video, depth, side views and ~5k dishes. For a calorie
regression experiment on a single laptop you need three reductions:

1. Modality   -> keep only the overhead RGB frame, drop video/depth/side views.
2. Quality    -> drop dishes with no image, no calorie label, or calories <= 0.
3. Sample size-> keep a subset, but sample it *stratified by calories* so the
                 label distribution stays close to the full set. Random sampling
                 on a heavy-tailed label would silently change the task.

Splitting is NOT done here: train/val/test is built later, grouped by dish_id,
so the subset file only needs to be leakage-free at the dish level (one row per
dish, which this script guarantees).

Output layout (directly consumable by `main.py --dataset nutrition5k`)
----------------------------------------------------------------------
    <out-dir>/
        dish_metadata.csv          # subset only, one row per dish
        imagery/overhead/<dish>.png|jpg
        subset_report.json         # counts, per-bin coverage, calorie stats
        subset_calorie_distribution.png

Usage
-----
    python scripts/prepare_nutrition5k.py \
        --meta-dir  D:/nutrition5k \
        --image-dir D:/nutrition5k/imagery/overhead \
        --out-dir   D:/n5k_subset_1000 \
        --n 1000 --resize 384

    # see what would happen without writing anything
    python scripts/prepare_nutrition5k.py ... --n 1000 --dry-run
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import time

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
IMG_EXTS = {".png", ".jpg", ".jpeg"}


META_COLS = ["dish_id", "total_calories", "total_mass",
             "total_fat", "total_carb", "total_protein"]


def find_metadata_csvs(meta_dir: str) -> list[str]:
    """Any CSV whose first field is a dish id (dish_metadata_cafe1/2.csv).

    `ingredient_metadata.csv` lives in the same folder and starts with ingr_*, so
    it is skipped automatically.
    """
    out = []
    for name in sorted(os.listdir(meta_dir)):
        if not name.lower().endswith(".csv"):
            continue
        path = os.path.join(meta_dir, name)
        with open(path, encoding="utf-8", errors="ignore") as f:
            head = f.readline().split(",")[0].strip().strip('"').lower()
        if head == "dish_id" or head.startswith("dish_"):
            out.append(path)
    return out


def _read_meta_csv(path: str) -> pd.DataFrame:
    """Read the first six fields of a dish metadata file.

    The official files have **no header row** and rows are ragged: a dish with many
    ingredients has ~190 fields, a plain one far fewer. pandas' C parser rejects that
    ("Expected 125 fields, saw 188"), and `header=0` would silently turn the first
    dish into column names. Reading with the csv module and slicing fixes both.
    """
    rows = []
    with open(path, newline="", encoding="utf-8", errors="ignore") as f:
        for rec in csv.reader(f):
            if not rec:
                continue
            if rec[0].strip().lower() == "dish_id":      # tolerated, not expected
                continue
            rows.append((rec + [""] * 6)[:6])
    df = pd.DataFrame(rows, columns=META_COLS)
    for col in META_COLS[1:]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def index_images(image_dir: str) -> dict[str, str]:
    """dish_id -> path relative to image_dir.

    Handles both layouts:
      flat      <image_dir>/dish_1234.jpg          (a subset folder this script wrote earlier)
      per-dish  <image_dir>/dish_1234/rgb.png      (the official imagery/realsense_overhead/)
    Relative paths are returned, so the caller can os.path.join() either way.
    """
    if not os.path.isdir(image_dir):
        raise FileNotFoundError(f"image folder not found: {image_dir}")
    index = {}

    def pick(folder: str, names: list[str]) -> str | None:
        imgs = [n for n in names if os.path.splitext(n)[1].lower() in IMG_EXTS]
        if not imgs:
            return None
        # prefer the plain RGB frame over depth / colorised depth
        for want in ("rgb.png", "rgb.jpg", "rgb.jpeg"):
            for n in imgs:
                if n.lower() == want:
                    return n
        imgs.sort(key=lambda s: (("depth" in s.lower()), len(s)))
        return imgs[0]

    for name in sorted(os.listdir(image_dir)):
        path = os.path.join(image_dir, name)
        if os.path.isdir(path):
            inner = pick(path, os.listdir(path))
            if inner:
                index[name] = os.path.join(name, inner)
            continue

        stem, ext = os.path.splitext(name)
        if ext.lower() not in IMG_EXTS:
            continue
        index.setdefault(stem.split("_frame")[0], name)
    return index


def load_metadata(meta_dir: str) -> pd.DataFrame:
    csvs = find_metadata_csvs(meta_dir)
    if not csvs:
        sys.exit(f"no CSV with a 'dish_id' column under {os.path.abspath(meta_dir)}")

    frames = []
    for path in csvs:
        df = _read_meta_csv(path)
        frames.append(df)
        print(f"  {os.path.basename(path):<34} {len(df):>5} rows")
    meta = pd.concat(frames, ignore_index=True)
    meta = meta.drop_duplicates(subset="dish_id").reset_index(drop=True)
    return meta


def stratified_sample(df: pd.DataFrame, n: int, n_bins: int, seed: int) -> pd.DataFrame:
    """Proportional allocation over calorie quantile bins (largest remainder)."""
    if n >= len(df):
        print(f"[sample] requested {n} >= available {len(df)}, keeping everything")
        return df.copy()

    cal = df["total_calories"].astype(float)
    edges = np.unique(np.quantile(cal, np.linspace(0, 1, n_bins + 1)))
    bins = pd.cut(cal, bins=edges, include_lowest=True, duplicates="drop")
    dv = df.assign(cal_bin=bins)

    sizes = dv["cal_bin"].value_counts().sort_index()
    quota = sizes / sizes.sum() * n
    alloc = np.floor(quota).astype(int)

    # largest remainder, so the total is exactly n
    remainder = (quota - alloc).sort_values(ascending=False)
    for idx in remainder.index:
        if alloc.sum() >= n:
            break
        alloc[idx] += 1

    picked = []
    for b, k in alloc.items():
        pool = dv[dv["cal_bin"] == b]
        k = int(min(k, len(pool)))
        if k > 0:
            picked.append(pool.sample(n=k, random_state=seed))
    subset = pd.concat(picked, ignore_index=True)

    # top up if some bin ran dry
    if len(subset) < n:
        rest = dv[~dv["dish_id"].isin(subset["dish_id"])]
        extra = rest.sample(n=min(n - len(subset), len(rest)), random_state=seed)
        subset = pd.concat([subset, extra], ignore_index=True)

    return subset.sample(frac=1.0, random_state=seed).drop(columns=["cal_bin"]).reset_index(drop=True)


def save_image(src: str, dst_stem: str, out_dir: str, resize: int) -> str:
    """Copy, or re-encode smaller when --resize is given. Returns the new filename."""
    src_ext = os.path.splitext(src)[1].lower()
    if resize and resize > 0:
        from PIL import Image
        dst_name = dst_stem + ".jpg"
        dst = os.path.join(out_dir, dst_name)
        with Image.open(src) as im:
            im = im.convert("RGB")
            im.thumbnail((resize, resize), Image.LANCZOS)
            im.save(dst, quality=92, optimize=True)
        return dst_name

    dst_name = dst_stem + src_ext
    dst = os.path.join(out_dir, dst_name)
    shutil.copy2(src, dst)
    return dst_name


def plot_distributions(full: pd.Series, sub: pd.Series, path: str):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[plot] skipped ({exc})")
        return

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))

    axes[0].hist(full, bins=50, color="#9bb3c9", alpha=0.85, label=f"full (n={len(full)})")
    axes[0].hist(sub, bins=50, color="#1f3a5f", alpha=0.60, label=f"subset (n={len(sub)})")
    axes[0].set_xlabel("Calories per dish (kcal)")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Absolute counts")
    axes[0].legend(frameon=False)

    bins = np.linspace(0, max(float(full.max()), float(sub.max())), 31)
    axes[1].hist(full, bins=bins, density=True, histtype="step", lw=1.6,
                 color="#9bb3c9", label="full")
    axes[1].hist(sub, bins=bins, density=True, histtype="step", lw=1.6,
                 color="#1f3a5f", label="subset")
    axes[1].set_xlabel("Calories per dish (kcal)")
    axes[1].set_ylabel("Density")
    axes[1].set_title("Normalised (shape comparison)")
    axes[1].legend(frameon=False)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[plot] written {path}")


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--meta-dir", required=True, help="folder holding dish_metadata_cafe*.csv")
    p.add_argument("--image-dir", required=True, help="folder holding the overhead RGB images")
    p.add_argument("--out-dir", required=True, help="where to build the subset")
    p.add_argument("--n", type=int, default=1000, help="number of dishes to keep (default 1000)")
    p.add_argument("--bins", type=int, default=10, help="calorie bins for stratified sampling")
    p.add_argument("--resize", type=int, default=0,
                   help="downscale longest side to N px and re-encode as JPEG "
                        "(0 = copy original files untouched)")
    p.add_argument("--min-cal", type=float, default=30.0,
                   help="drop dishes with calories at or below this (default 30)")
    p.add_argument("--max-cal", type=float, default=1500.0,
                   help="drop dishes above this (default 1500)")
    p.add_argument("--min-mass", type=float, default=30.0,
                   help="drop dishes lighter than this many grams (default 30)")
    p.add_argument("--max-mass", type=float, default=1200.0,
                   help="drop dishes heavier than this many grams (default 1200)")
    p.add_argument("--dens-min", type=float, default=0.2,
                   help="drop dishes below this many kcal per gram (default 0.2)")
    p.add_argument("--dens-max", type=float, default=2.5,
                   help="drop dishes above this many kcal per gram (default 2.5)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dry-run", action="store_true", help="report what would be selected, write nothing")
    args = p.parse_args(argv)

    t0 = time.time()
    print("=" * 64)
    print("Nutrition5k subset builder")
    print("=" * 64)

    print("\n[1/6] reading metadata")
    meta = load_metadata(args.meta_dir)
    print(f"  total unique dishes in metadata: {len(meta)}")

    if "total_calories" not in meta.columns:
        sys.exit("the metadata has no 'total_calories' column")

    print("\n[2/6] indexing images")
    index = index_images(args.image_dir)
    print(f"  {len(index)} image files in {args.image_dir}")

    print("\n[3/6] filtering")
    n0 = len(meta)
    meta = meta[meta["total_calories"].notna()]
    n1 = len(meta)
    meta = meta[meta["total_calories"] > args.min_cal]
    n2 = len(meta)
    meta = meta[meta["total_calories"] <= args.max_cal]
    n3 = len(meta)
    meta = meta[meta["total_mass"].notna() & (meta["total_mass"] > args.min_mass)]
    n4 = len(meta)
    meta = meta[meta["total_mass"] <= args.max_mass]
    n5 = len(meta)
    # physical plausibility: kcal/g well below 0.2 is water, above 2.5 is nearly pure fat
    density = meta["total_calories"] / meta["total_mass"]
    meta = meta[(density >= args.dens_min) & (density <= args.dens_max)]
    n6 = len(meta)
    meta["image_name"] = meta["dish_id"].astype(str).map(index)
    meta = meta[meta["image_name"].notna()]
    n7 = len(meta)

    def step(label, before, after):
        print(f"  {label:<26}{before - after:>6}  -> {after}")

    print(f"  {'start':<26}{'':>6}     {n0}")
    step("- missing calorie label", n0, n1)
    step(f"- kcal <= {args.min_cal:g}", n1, n2)
    step(f"- kcal > {args.max_cal:g}", n2, n3)
    step(f"- mass <= {args.min_mass:g}", n3, n4)
    step(f"- mass > {args.max_mass:g}", n4, n5)
    step(f"- kcal/g outside [{args.dens_min:g}, {args.dens_max:g}]", n5, n6)
    step("- no matching image file", n6, n7)

    if len(meta) < 50:
        sys.exit(f"only {len(meta)} usable dishes left; check --meta-dir / --image-dir")

    print("\n[4/6] stratified sampling")
    subset = stratified_sample(meta, args.n, args.bins, args.seed)
    print(f"  selected {len(subset)} dishes ({len(subset) / len(meta):.1%} of usable)")

    full_cal = meta["total_calories"]
    sub_cal = subset["total_calories"]
    print(f"  full   : mean {full_cal.mean():7.1f}  std {full_cal.std():7.1f}  "
          f"min {full_cal.min():6.1f}  max {full_cal.max():7.1f}")
    print(f"  subset : mean {sub_cal.mean():7.1f}  std {sub_cal.std():7.1f}  "
          f"min {sub_cal.min():6.1f}  max {sub_cal.max():7.1f}")

    # per-bin coverage, so you can show the subset is representative in the report
    edges = np.unique(np.quantile(full_cal, np.linspace(0, 1, args.bins + 1)))
    fb = pd.cut(full_cal, bins=edges, include_lowest=True)
    sb = pd.cut(sub_cal, bins=edges, include_lowest=True)
    coverage = pd.DataFrame({
        "bin_low": edges[:-1].round(0),
        "bin_high": edges[1:].round(0),
        "full": fb.value_counts().sort_index().to_numpy(),
        "subset": sb.value_counts().sort_index().to_numpy(),
    })
    coverage["kept_pct"] = (coverage["subset"] / coverage["full"] * 100).round(1)
    print("\n  per-bin coverage")
    print(coverage.to_string(index=False))

    if args.dry_run:
        print("\n[dry-run] nothing written")
        return 0

    print("\n[5/6] writing files")
    img_out = os.path.join(args.out_dir, "imagery", "overhead")
    os.makedirs(img_out, exist_ok=True)

    names = []
    for i, row in enumerate(subset.itertuples(index=False), 1):
        src = os.path.join(args.image_dir, row.image_name)
        names.append(save_image(src, str(row.dish_id), img_out, args.resize))
        if i % 100 == 0 or i == len(subset):
            print(f"  {i}/{len(subset)} images")

    out_meta = pd.DataFrame({
        "dish_id": subset["dish_id"].astype(str).to_numpy(),
        "total_calories": sub_cal.to_numpy(),
        "total_mass": subset["total_mass"].to_numpy() if "total_mass" in subset else np.nan,
        "image_file": names,
    }).sort_values("total_calories").reset_index(drop=True)
    meta_path = os.path.join(args.out_dir, "dish_metadata.csv")
    out_meta.to_csv(meta_path, index=False)

    print("\n[6/6] report")
    report = {
        "source": {"meta_dir": os.path.abspath(args.meta_dir),
                   "image_dir": os.path.abspath(args.image_dir)},
        "args": vars(args),
        "funnel": {"metadata_rows": n0, "has_calorie": n1, "calorie_min": n2,
                   "calorie_max": n3, "mass_min": n4, "mass_max": n5,
                   "density": n6, "has_image": n7, "selected": len(subset)},
        "calories": {
            "full": {"n": int(len(full_cal)), "mean": float(full_cal.mean()),
                     "std": float(full_cal.std()), "min": float(full_cal.min()),
                     "max": float(full_cal.max())},
            "subset": {"n": int(len(sub_cal)), "mean": float(sub_cal.mean()),
                       "std": float(sub_cal.std()), "min": float(sub_cal.min()),
                       "max": float(sub_cal.max())},
        },
        "per_bin": coverage.to_dict(orient="records"),
        "runtime_sec": round(time.time() - t0, 1),
    }
    with open(os.path.join(args.out_dir, "subset_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    plot_distributions(full_cal, sub_cal,
                       os.path.join(args.out_dir, "subset_calorie_distribution.png"))

    print(f"\n  metadata : {meta_path}")
    print(f"  images   : {img_out}  ({len(names)} files)")
    print(f"  report   : {os.path.join(args.out_dir, 'subset_report.json')}")
    print(f"  done in {time.time() - t0:.1f}s")

    print("\nnext step")
    print("-" * 64)
    print(f"  python main.py --dataset nutrition5k --data-root {args.out_dir} --inspect")
    print(f"  python main.py --dataset nutrition5k --data-root {args.out_dir} "
          f"--model resnet18 --smoke")
    return 0


if __name__ == "__main__":
    sys.exit(main())