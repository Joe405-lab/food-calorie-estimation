"""Command-line entry point.

Examples
--------
Quick check that the environment works (2 epochs, tiny subset):
    python main.py --dataset ecustfd --data-root /data/ecustfd --model resnet18 --smoke

Reproduce the reported ECUST-FD numbers:
    python main.py --dataset ecustfd --data-root /data/ecustfd --model resnet18 \
        --epochs 10 --out-dir runs/ecustfd_resnet18

Nutrition5k on a GPU server (data-root = the subset built by scripts/prepare_nutrition5k.py,
which provides dish_metadata.csv with a header plus one image per dish):
    python main.py --dataset nutrition5k --data-root /data/n5k_subset --model resnet18 \
        --epochs 10 --batch-size 64 --workers 8 --out-dir runs/n5k_resnet18

Inspect a dataset layout without training:
    python main.py --dataset nutrition5k --data-root /data/n5k_subset --inspect
"""
import argparse
import os
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit

import engine
from datasets import load_dataset
from models import build_model, set_trainable


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Food calorie regression on ECUST-FD / Nutrition5k")
    p.add_argument("--dataset", choices=["ecustfd", "nutrition5k"], required=True)
    p.add_argument("--data-root", required=True, help="dataset directory on this machine")
    p.add_argument("--imagery", default="overhead",
                   help="Nutrition5k image folder to use (overhead / side_angles)")
    p.add_argument("--model", choices=["simplecnn", "resnet18", "vit_b16"], default="resnet18")
    p.add_argument("--loss", choices=["mse", "weighted"], default="mse",
                   help="weighted = inverse-frequency weights over calorie bins")
    p.add_argument("--bins", type=int, default=8,
                   help="number of calorie bins used by --loss weighted")
    p.add_argument("--out-dir", default="runs/exp")
    p.add_argument("--epochs", type=int, default=10, help="epochs per stage")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--lr-head", type=float, default=1e-3)
    p.add_argument("--lr-finetune", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--test-size", type=float, default=0.15)
    p.add_argument("--val-frac", type=float, default=0.1765,
                   help="fraction of train+val held out for validation")
    p.add_argument("--label-norm", choices=["auto", "none", "standard"], default="auto",
                   help="auto = standard for nutrition5k, none for ecustfd")
    p.add_argument("--limit", type=int, default=0, help="use only N rows (0 = all)")
    p.add_argument("--smoke", action="store_true",
                   help="tiny subset, 1 epoch per stage, no plots: validates the setup fast")
    p.add_argument("--inspect", action="store_true", help="print dataset info and exit")
    p.add_argument("--device", default="auto")
    p.add_argument("--no-amp", action="store_true", help="disable mixed precision on GPU")
    p.add_argument("--no-pretrained", action="store_true", help="random init (debugging only)")
    return p.parse_args(argv)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_splits(df, seed, test_size, val_frac):
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    tv_idx, te_idx = next(gss.split(df, groups=df["group"]))
    trainval = df.iloc[tv_idx].reset_index(drop=True)
    test = df.iloc[te_idx].reset_index(drop=True)

    gss2 = GroupShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
    tr_idx, va_idx = next(gss2.split(trainval, groups=trainval["group"]))
    train = trainval.iloc[tr_idx].reset_index(drop=True)
    val = trainval.iloc[va_idx].reset_index(drop=True)

    overlap = (set(train["group"]) & set(val["group"])) | \
              (set(train["group"]) & set(test["group"])) | \
              (set(val["group"]) & set(test["group"]))
    if overlap:
        raise RuntimeError(f"split leak: {len(overlap)} groups appear in more than one split")
    return train, val, test


def save_plots(preds, gts, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:                      # pragma: no cover
        print("plot skipped:", exc)
        return

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].scatter(gts, preds, s=12, alpha=0.6, color="#1f3a5f")
    lo = float(min(gts.min(), preds.min()))
    hi = float(max(gts.max(), preds.max()))
    axes[0].plot([lo, hi], [lo, hi], "r--", lw=1, label="perfect prediction")
    axes[0].set_xlabel("True calories (kcal)")
    axes[0].set_ylabel("Predicted calories (kcal)")
    axes[0].set_title("Predicted vs true")
    axes[0].legend(loc="upper left", frameon=False)

    axes[1].hist(preds - gts, bins=30, color="#3d6a8f", edgecolor="white")
    axes[1].axvline(0, color="r", ls="--", lw=1)
    axes[1].set_xlabel("Residual (pred - true, kcal)")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Residual distribution")

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "pred_vs_true.png"), dpi=150)
    plt.close(fig)


def main(argv=None):
    args = parse_args(argv)
    set_seed(args.seed)

    print(f"=== {args.dataset} / {args.model} / seed {args.seed} ===")
    df = load_dataset(args.dataset, args.data_root, imagery=args.imagery)

    if args.inspect:
        print("\ncolumns:", list(df.columns))
        print("\ncalories describe:\n", df["calories"].describe())
        print("\nmass available:", bool(df["mass"].notna().any()))
        print("\ngroups:", df["group"].nunique(), "| kinds:", df["kind"].nunique())
        print("\nsample rows:\n", df.head(5).to_string())
        return 0

    if args.limit and args.limit < len(df):
        df = df.sample(n=args.limit, random_state=args.seed).reset_index(drop=True)
        print(f"[data] limited to {len(df)} rows")

    train, val, test = make_splits(df, args.seed, args.test_size, args.val_frac)
    print(f"[split] train {len(train)} | val {len(val)} | test {len(test)} "
          f"| group overlap 0")

    if args.smoke:
        args.epochs = 1
        # sample, not head(): GroupShuffleSplit returns indices in label-sorted order, so
        # .head() would hand the smoke run a stack of identical low-calorie dishes
        train = train.sample(n=min(24, len(train)), random_state=args.seed)
        val = val.sample(n=min(12, len(val)), random_state=args.seed)
        test = test.sample(n=min(12, len(test)), random_state=args.seed)
        print(f"[smoke] train {len(train)} val {len(val)} test {len(test)}, 1 epoch per stage")

    device = engine.pick_device(args.device)
    amp_enabled = (not args.no_amp) and device.type == "cuda"
    print(f"[env] device {device} | amp {amp_enabled} | torch {torch.__version__}")

    label_norm = args.label_norm
    if label_norm == "auto":
        label_norm = "standard" if args.dataset == "nutrition5k" else "none"
    if label_norm == "standard":
        label_mean = float(train["calories"].mean())
        label_std = float(train["calories"].std(ddof=0)) or 1.0
    else:
        label_mean, label_std = 0.0, 1.0
    print(f"[label] normalisation '{label_norm}' (mean {label_mean:.2f}, std {label_std:.2f})")

    train_loader, val_loader, test_loader = engine.make_loaders(
        train, val, test, args.img_size, args.batch_size, args.workers
    )

    model = build_model(args.model, dropout=args.dropout,
                        pretrained=not args.no_pretrained).to(device)
    best_state, best_mae, best_stage = None, float("inf"), ""

    weight_rule = None
    if args.loss == "weighted":
        weight_rule = engine.build_bin_weights(train["calories"], args.bins)
        edges, w = weight_rule
        print(f"[loss] weighted over {len(w)} bins | weights "
              f"{np.round(w, 2).tolist()}")
    else:
        print("[loss] plain MSE")

    t_start = time.time()
    if args.model in ("resnet18", "vit_b16"):
        set_trainable(model, "head")
        mae, state, ep = engine.fit(
            model, train_loader, val_loader, device, label_mean, label_std,
            "stage1-head", args.epochs, args.lr_head, args.weight_decay,
            freeze_bn=True, amp_enabled=amp_enabled, weight_rule=weight_rule,
        )
        best_mae, best_state, best_stage = mae, state, f"stage1-head/ep{ep}"

        set_trainable(model, "layer4")
        mae, state, ep = engine.fit(
            model, train_loader, val_loader, device, label_mean, label_std,
            "stage2-layer4", args.epochs, args.lr_finetune, args.weight_decay,
            freeze_bn=False, amp_enabled=amp_enabled, weight_rule=weight_rule,
        )
        if mae < best_mae:
            best_mae, best_state, best_stage = mae, state, f"stage2-layer4/ep{ep}"
    else:
        mae, state, ep = engine.fit(
            model, train_loader, val_loader, device, label_mean, label_std,
            "simplecnn", args.epochs, args.lr_head, args.weight_decay,
            freeze_bn=False, amp_enabled=amp_enabled, weight_rule=weight_rule,
        )
        best_mae, best_state, best_stage = mae, state, f"simplecnn/ep{ep}"

    train_seconds = time.time() - t_start
    if best_state is not None:
        model.load_state_dict(best_state)

    # ---- evaluation -------------------------------------------------------
    train_mean = float(train["calories"].mean())
    base = engine.mean_baseline(test, train_mean)
    oracle = engine.oracle_baseline(train, test)

    preds, gts = engine.predict(model, test_loader, device, label_mean, label_std)
    test_m = engine.regression_metrics(preds, gts)

    print("\n" + "=" * 62)
    print(f"best checkpoint : {best_stage} (val MAE {best_mae:.2f})")
    print(f"mean baseline   : MAE {base['mae']:.2f} | RMSE {base['rmse']:.2f}")
    if oracle:
        print(f"category oracle : MAE {oracle['mae']:.2f} | RMSE {oracle['rmse']:.2f} "
              f"(n={oracle['n']})")
    print(f"{args.model:<15} : MAE {test_m['mae']:.2f} | RMSE {test_m['rmse']:.2f} "
          f"| R2 {test_m['r2']:.3f} | MAPE {test_m['mape']:.1f}% | n={test_m['n']}")
    print(f"training time   : {train_seconds / 60:.1f} min")
    print("=" * 62)

    # ---- artifacts --------------------------------------------------------
    os.makedirs(args.out_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(args.out_dir, f"best_{args.model}.pth"))

    report = {
        "dataset": args.dataset,
        "model": args.model,
        "loss": args.loss,
        "args": vars(args),
        "device": str(device),
        "label_norm": {"mode": label_norm, "mean": label_mean, "std": label_std},
        "split": {"train": len(train), "val": len(val), "test": len(test)},
        "best_checkpoint": best_stage,
        "best_val_mae": best_mae,
        "mean_baseline": base,
        "category_oracle": oracle,
        "test": test_m,
        "train_seconds": train_seconds,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
    }
    engine.save_json(os.path.join(args.out_dir, "metrics.json"), report)
    pd.DataFrame({"predicted": preds, "true": gts}).to_csv(
        os.path.join(args.out_dir, "predictions.csv"), index=False
    )
    if not args.smoke:
        save_plots(preds, gts, args.out_dir)

    print(f"\nartifacts written to {os.path.abspath(args.out_dir)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())