"""Dataset builders for ECUST-FD and Nutrition5k.

Both return a pandas DataFrame with a unified schema:

    image_path : str   absolute path to the image
    calories   : float target label (kcal)
    group      : str   grouping key used to build leak-free splits
    kind       : str   food type / ingredient signature (used by the oracle baseline)
    mass       : float grams, NaN when the dataset has no mass label

Everything downstream (splitting, training, evaluation) only depends on these
columns, so a new dataset only needs a new builder here.
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

IMG_EXTS = (".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG")


# --------------------------------------------------------------------------- #
# transforms
# --------------------------------------------------------------------------- #
def build_transforms(img_size: int = 224, train: bool = False):
    ops = [transforms.Resize((img_size, img_size))]
    if train:
        ops += [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        ]
    ops += [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return transforms.Compose(ops)


class ImageLabelDataset(Dataset):
    """Reads (image_path, calories) pairs straight from a DataFrame."""

    def __init__(self, df: pd.DataFrame, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        with Image.open(row["image_path"]) as im:
            img = im.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, float(row["calories"])


# --------------------------------------------------------------------------- #
# ECUST-FD
# --------------------------------------------------------------------------- #
def _union_find_groups(df: pd.DataFrame, ids_per_row) -> np.ndarray:
    """Link rows that share any object id (same physical food, several photos)."""
    parent = list(range(len(df)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    first_seen = {}
    for i, ids in enumerate(ids_per_row):
        for oid in ids:
            if oid in first_seen:
                union(i, first_seen[oid])
            else:
                first_seen[oid] = i
    return np.array([find(i) for i in range(len(df))], dtype=object)


def load_ecustfd(root: str) -> pd.DataFrame:
    """Rebuild the cleaned ECUST-FD table (2977 images on the full dataset)."""
    paths = {name: os.path.join(root, name)
             for name in ("annotations.csv", "portions.csv", "food_types.csv")}
    for name, p in paths.items():
        if not os.path.isfile(p):
            raise FileNotFoundError(f"{name} not found in {os.path.abspath(root)}")

    ann = pd.read_csv(paths["annotations.csv"])
    portions = pd.read_csv(paths["portions.csv"])

    # 1. drop the coin: it is the scale reference, not food
    ann = ann[ann["name"].astype(str).str.strip().str.lower() != "coin"].copy()
    ann["name_key"] = ann["name"].astype(str).str.strip().str.lower()
    portions["type_key"] = portions["type"].astype(str).str.strip().str.lower()

    # 2. joint key (object_id, name): a single-key merge inflates rows (3086 -> 3302)
    merged = ann.merge(
        portions,
        left_on=["object_id", "name_key"],
        right_on=["id", "type_key"],
        how="left",
        indicator=True,
        validate="many_to_one",
    )

    unmatched = merged[merged["_merge"] == "left_only"]
    bad_files = set(unmatched["file"].astype(str))
    matched = merged[merged["_merge"] == "both"].copy()

    # 3. aggregate to image level, dropping any image with a half-matched label set
    rows = []
    for fname, g in matched.groupby("file", sort=True):
        if str(fname) in bad_files:
            continue
        ids = sorted({str(v) for v in g["object_id"]})
        types = sorted({str(v) for v in g["type"]})
        rows.append({
            "file": str(fname),
            "calories": float(g["calories"].sum()),
            "object_ids": ids,
            "type_first": types[0] if types else "unknown",
            "mass": float(g["weight_g"].sum()),
        })

    df = pd.DataFrame(rows)
    img_dir = os.path.join(root, "images")
    if not os.path.isdir(img_dir):
        img_dir = root
    df["image_path"] = df["file"].apply(lambda f: os.path.join(img_dir, f))

    missing = ~df["image_path"].apply(os.path.isfile)
    if missing.any():
        print(f"[data] warning: {int(missing.sum())} image files not found, dropping them")
        df = df[~missing].reset_index(drop=True)

    # 4. leak-free groups: photos of the same physical object travel together
    df["group"] = _union_find_groups(df, df["object_ids"]).astype(str)
    df["kind"] = df["type_first"]

    print(f"[data] ECUST-FD: {len(df)} images | {df['group'].nunique()} physical groups "
          f"| {df['kind'].nunique()} food types "
          f"| calories {df['calories'].mean():.1f} ± {df['calories'].std():.1f}")
    return df[["image_path", "calories", "group", "kind", "mass"]]


# --------------------------------------------------------------------------- #
# Nutrition5k
# --------------------------------------------------------------------------- #
def _find_metadata_csvs(root: str) -> list[str]:
    """Any CSV in the root that carries a `dish_id` **header** column.

    This is the `dish_metadata.csv` written by `scripts/prepare_nutrition5k.py`. The raw
    `dish_metadata_cafe1/2.csv` files ship without a header row and with ragged rows, so they are
    deliberately not picked up here: run the prepare script first (it parses them with the csv module).
    """
    found = []
    for p in sorted(glob.glob(os.path.join(root, "*.csv"))):
        try:
            head = pd.read_csv(p, nrows=1)
        except Exception:
            continue
        if "dish_id" in head.columns:
            found.append(p)
    return found


def _index_images(img_dir: str) -> dict[str, str]:
    """dish_id -> path, tolerating extra suffixes such as _frame_1."""
    index = {}
    if not os.path.isdir(img_dir):
        return index
    for fn in os.listdir(img_dir):
        stem, ext = os.path.splitext(fn)
        if ext not in IMG_EXTS:
            continue
        key = stem.split("_frame")[0]
        index.setdefault(key, os.path.join(img_dir, fn))
    return index


def load_nutrition5k(root: str, imagery: str = "overhead") -> pd.DataFrame:
    """One image per dish, continuous calories + mass labels."""
    csvs = _find_metadata_csvs(root)
    if not csvs:
        raise FileNotFoundError(
            f"no dish_id CSV found under {os.path.abspath(root)}. "
            "Expected dish_metadata_cafe1.csv / dish_metadata_cafe2.csv."
        )

    frames = []
    for p in csvs:
        t = pd.read_csv(p, usecols=lambda c: c in
                        ("dish_id", "total_calories", "total_mass"))
        frames.append(t)
        print(f"[data] metadata: {os.path.basename(p)} -> {len(t)} rows")
    meta = pd.concat(frames, ignore_index=True)
    meta = meta.drop_duplicates(subset="dish_id").reset_index(drop=True)

    for col in ("total_calories", "total_mass"):
        if col not in meta.columns:
            meta[col] = np.nan
    meta["total_calories"] = pd.to_numeric(meta["total_calories"], errors="coerce")
    meta["total_mass"] = pd.to_numeric(meta["total_mass"], errors="coerce")

    candidates = [
        os.path.join(root, "imagery", imagery),
        os.path.join(root, imagery),
        os.path.join(root, "images"),
        root,
    ]
    img_dir = next((d for d in candidates if os.path.isdir(d)), None)
    if img_dir is None:
        raise FileNotFoundError(
            f"no image folder found under {os.path.abspath(root)} "
            f"(looked for imagery/{imagery}, {imagery}, images)"
        )
    print(f"[data] images: {img_dir}")

    index = _index_images(img_dir)
    meta["image_path"] = meta["dish_id"].astype(str).map(index)

    n_before = len(meta)
    meta = meta[meta["image_path"].notna()].copy()
    meta = meta[meta["total_calories"].notna()].copy()
    meta = meta[meta["total_calories"] > 0].copy()
    print(f"[data] matched {len(meta)}/{n_before} dishes to an image with a positive calorie label")

    if len(meta) == 0:
        raise RuntimeError(
            "no dish had both an image and a label. Check --imagery and the dish_id naming."
        )

    meta["kind"] = "dish"          # no categorical label; oracle is skipped
    meta["group"] = meta["dish_id"].astype(str)
    meta["calories"] = meta["total_calories"].astype(float)
    meta["mass"] = meta["total_mass"].astype(float)

    print(f"[data] Nutrition5k subset: {len(meta)} images "
          f"| calories {meta['calories'].mean():.1f} ± {meta['calories'].std():.1f} "
          f"| mass {meta['mass'].mean():.1f} g")
    return meta[["image_path", "calories", "group", "kind", "mass"]]


def load_dataset(name: str, root: str, imagery: str = "overhead") -> pd.DataFrame:
    if name == "ecustfd":
        return load_ecustfd(root)
    if name == "nutrition5k":
        return load_nutrition5k(root, imagery=imagery)
    raise ValueError(f"unknown dataset: {name}")