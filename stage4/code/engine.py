"""Training / evaluation loop shared by every model and dataset."""
import json
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from datasets import ImageLabelDataset, build_transforms


def pick_device(pref="auto"):
    if pref != "auto":
        return torch.device(pref)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_loaders(train_df, val_df, test_df, img_size, batch_size, workers):
    tr = ImageLabelDataset(train_df, build_transforms(img_size, train=True))
    va = ImageLabelDataset(val_df, build_transforms(img_size, train=False))
    te = ImageLabelDataset(test_df, build_transforms(img_size, train=False))
    pin = torch.cuda.is_available()
    common = dict(batch_size=batch_size, num_workers=workers, pin_memory=pin)
    return (
        DataLoader(tr, shuffle=True, **common),
        DataLoader(va, shuffle=False, **common),
        DataLoader(te, shuffle=False, **common),
    )


class _Amp:
    """Thin wrapper so the same code runs on old and new torch versions."""

    def __init__(self, enabled):
        self.enabled = enabled
        try:
            self.scaler = torch.amp.GradScaler("cuda", enabled=enabled)
        except Exception:
            self.scaler = torch.cuda.amp.GradScaler(enabled=enabled)

    def autocast(self):
        if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
            return torch.amp.autocast("cuda", enabled=self.enabled)
        return torch.cuda.amp.autocast(enabled=self.enabled)


def _scale(y, mean, std):
    return (y - mean) / std


def build_bin_weights(calories, n_bins=8, alpha=0.5, w_min=0.25, w_max=4.0):
    """Tempered inverse-frequency weights over **equal-width** calorie bins.

    Calorie labels are right-skewed: most dishes sit in the low bins and the expensive plates are
    rare, so a plain mean-squared loss is dominated by the bulk and under-fits the top of the range.
    Weighting each sample by roughly 1 / (number of samples in its bin) pushes back on that.

    Two corrections are needed in practice:

    * The bins must be **equal-width, not quantile**. Quantile bins are equipopulated by
      construction, so every weight comes out as 1.0 and the option silently becomes a no-op. That
      bug shipped once and produced two identical runs before it was caught.
    * Plain inverse frequency is too violent on a long tail: with 8 equal-width bins the last two
      bins of this subset hold one dish each, giving a weight of ~125, and that single plate would
      set the gradient. `alpha=0.5` (square root) softens it and the result is clipped to
      `[w_min, w_max]`, so no single sample can dominate.

    Returns (edges, weights); weights[i] applies to the i-th bin.
    """
    y = np.asarray(calories, dtype=float)
    lo, hi = float(y.min()), float(y.max())
    if hi <= lo:
        return np.array([lo, lo + 1e-6]), np.ones(1)
    edges = np.linspace(lo, hi + 1e-6, n_bins + 1)
    idx = np.clip(np.digitize(y, edges[1:-1]), 0, len(edges) - 2)
    counts = np.bincount(idx, minlength=len(edges) - 1).astype(float)

    weights = np.ones_like(counts)
    nz = counts > 0
    mean_count = counts[nz].mean()
    weights[nz] = (mean_count / counts[nz]) ** alpha
    weights = np.clip(weights, w_min, w_max)
    return edges, weights


def _sample_weights(y, rule, device):
    edges, weights = rule
    idx = np.clip(np.digitize(y.detach().cpu().numpy(), edges[1:-1]), 0, len(weights) - 1)
    return torch.as_tensor(weights[idx], dtype=torch.float32, device=device)


@torch.no_grad()
def predict(model, loader, device, label_mean, label_std):
    model.eval()
    preds, gts = [], []
    for imgs, y in loader:
        imgs = imgs.to(device, non_blocking=True)
        out = model(imgs).squeeze(1)
        preds.append((out.float().cpu() * label_std + label_mean).numpy())
        gts.append(y.numpy())
    return np.concatenate(preds), np.concatenate(gts)


def regression_metrics(preds, gts):
    diff = preds - gts
    mse = float(np.mean(diff ** 2))
    mae = float(np.mean(np.abs(diff)))
    ss_res = float(np.sum(diff ** 2))
    ss_tot = float(np.sum((gts - gts.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    nz = np.abs(gts) > 1e-8
    mape = float(np.mean(np.abs(diff[nz] / gts[nz])) * 100) if nz.any() else float("nan")
    return {
        "mae": mae,
        "rmse": float(np.sqrt(mse)),
        "mse": mse,
        "r2": r2,
        "mape": mape,
        "n": int(len(gts)),
    }


def train_one_epoch(model, loader, opt, amp, device, label_mean, label_std,
                    freeze_bn=False, weight_rule=None):
    model.train()
    if freeze_bn and hasattr(model, "backbone"):
        # keep BatchNorm statistics frozen while the backbone is frozen
        model.backbone.eval()

    total, n = 0.0, 0
    for imgs, y in loader:
        imgs = imgs.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True).float()
        target = _scale(y, label_mean, label_std).unsqueeze(1)

        opt.zero_grad(set_to_none=True)
        with amp.autocast():
            out = model(imgs)
            if weight_rule is None:
                loss = nn.functional.mse_loss(out, target)
            else:
                w = _sample_weights(y, weight_rule, device).unsqueeze(1)
                loss = ((out - target) ** 2 * w).sum() / w.sum()
        amp.scaler.scale(loss).backward()
        amp.scaler.step(opt)
        amp.scaler.update()

        total += loss.item() * imgs.size(0)
        n += imgs.size(0)
    return total / max(n, 1)


def fit(
    model,
    train_loader,
    val_loader,
    device,
    label_mean,
    label_std,
    stage_name,
    epochs,
    lr,
    weight_decay=1e-4,
    freeze_bn=False,
    amp_enabled=True,
    patience_sched=2,
    weight_rule=None,
    log=print,
):
    """One optimisation stage. Returns (best_val_mae, best_state_dict)."""
    amp = _Amp(amp_enabled and device.type == "cuda")
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise RuntimeError("no trainable parameters; check set_trainable()")

    opt = torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=patience_sched
    )

    best_mae, best_state, best_epoch = float("inf"), None, -1
    for ep in range(1, epochs + 1):
        t0 = time.time()
        tr_loss = train_one_epoch(
            model, train_loader, opt, amp, device, label_mean, label_std,
            freeze_bn=freeze_bn, weight_rule=weight_rule,
        )
        val_pred, val_gt = predict(model, val_loader, device, label_mean, label_std)
        vm = regression_metrics(val_pred, val_gt)
        sched.step(vm["mse"])

        flag = ""
        if vm["mae"] < best_mae:
            best_mae, best_state, best_epoch = vm["mae"], _snapshot(model), ep
            flag = "  * best"
        log(f"[{stage_name}] epoch {ep}/{epochs} | train mse(scaled) {tr_loss:.4f} "
            f"| val MAE {vm['mae']:.2f} | val RMSE {vm['rmse']:.2f} "
            f"| val R2 {vm['r2']:.3f} | {time.time() - t0:.1f}s{flag}")

    return best_mae, best_state, best_epoch


def _snapshot(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def save_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def mean_baseline(df, train_mean):
    y = df["calories"].to_numpy()
    return regression_metrics(np.full_like(y, train_mean), y)


def oracle_baseline(train_df, test_df):
    """Predict the training-set mean calories of the food type. Uses true labels,
    so it is an upper bound for any label-only model, not a real model."""
    if train_df["kind"].nunique() <= 1:
        return None
    means = train_df.groupby("kind")["calories"].mean()
    pred = test_df["kind"].map(means)
    mask = pred.notna().to_numpy()
    if mask.sum() == 0:
        return None
    return regression_metrics(pred.to_numpy()[mask], test_df["calories"].to_numpy()[mask])