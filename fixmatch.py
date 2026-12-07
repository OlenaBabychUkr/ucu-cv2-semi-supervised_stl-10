"""E11: End-to-end FixMatch from scratch on STL-10 (WideResNet-28-2, 96x96).

ДЛЯ ЗАХИСТУ:
- На відміну від E1-E10, де бекбон заморожений і вчиться лише лінійна голова,
  тут вся мережа (WideResNet-28-2, ~1.5M параметрів) навчається З НУЛЯ на картинках 96x96.
  Це означає:
    1) нульовий витік ImageNet (на відміну від convnext_in1k, бо STL-10 зібраний з ImageNet);
    2) градієнти від нерозмічених картинок змінюють самі ознаки (representation learning).
- Алгоритм FixMatch (Sohn et al., NeurIPS 2020):
    * Для розміченого батчу L: звичайний cross-entropy зі слабкою аугментацією (flip + crop).
    * Для кожної нерозміченої картинки u з U робимо ДВІ версії:
        - weak (flip + crop) -> прогноз моделі. Якщо max(p) >= 0.95, фіксуємо псевдомітку.
        - strong (RandAugment + RandomErasing) -> вчимо мережу передбачати цю ж псевдомітку
          (consistency regularization).
- 3 контрольовані режими (на тих самих splits.json та sample_labelled):
    1) supervised            -- тільки L (бейзлайн з нуля);
    2) fixmatch_clean        -- L + чистий U з pool (можемо міряти точність псевдоміток);
    3) fixmatch_stl_unlabeled -- L + офіційний U (20k, містить чужі OOD-класи).
- Валідація і чекпоїнт: найкращу EMA-модель обираємо ТІЛЬКИ за val_acc, а test_acc
  рахуємо один раз після завершення навчання.

Запуск у Colab (T4 GPU):
    python fixmatch.py --out results/fixmatch_summary.csv --log results/fixmatch_log.csv
"""
import argparse
import copy
import math
import os
import tempfile
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from stl_data import (
    STL10_CLASSES,
    build_label_remap,
    get_labels,
    load_labels,
    load_stl10,
    make_splits,
    sample_labelled,
)

# STL-10 channel mean/std in [0, 1]
STL10_MEAN = (0.4467, 0.4398, 0.4066)
STL10_STD = (0.2603, 0.2566, 0.2713)


# ---------------------------------------------------------------------------
# WideResNet-28-2 adapted for native 96x96 STL-10 (stride-2 stem -> 48->24->12)
# ---------------------------------------------------------------------------
class BasicBlock(nn.Module):
    """Pre-activation WideResNet residual block."""

    def __init__(self, in_planes, out_planes, stride, drop_rate=0.0):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_planes)
        self.relu1 = nn.LeakyReLU(negative_slope=0.1, inplace=True)
        self.conv1 = nn.Conv2d(
            in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_planes)
        self.relu2 = nn.LeakyReLU(negative_slope=0.1, inplace=True)
        self.conv2 = nn.Conv2d(
            out_planes, out_planes, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.drop_rate = drop_rate
        self.equal_in_out = in_planes == out_planes
        self.shortcut = (
            None
            if self.equal_in_out
            else nn.Conv2d(
                in_planes, out_planes, kernel_size=1, stride=stride, padding=0, bias=False
            )
        )

    def forward(self, x):
        if not self.equal_in_out:
            x = self.relu1(self.bn1(x))
            out = self.conv1(x)
        else:
            out = self.conv1(self.relu1(self.bn1(x)))
        if self.drop_rate > 0:
            out = F.dropout(out, p=self.drop_rate, training=self.training)
        out = self.conv2(self.relu2(self.bn2(out)))
        res = x if self.equal_in_out else self.shortcut(x)
        return res + out


class NetworkBlock(nn.Module):
    def __init__(self, nb_layers, in_planes, out_planes, stride, drop_rate=0.0):
        super().__init__()
        layers = [
            BasicBlock(
                in_planes if i == 0 else out_planes,
                out_planes,
                stride if i == 0 else 1,
                drop_rate,
            )
            for i in range(nb_layers)
        ]
        self.layer = nn.Sequential(*layers)

    def forward(self, x):
        return self.layer(x)


class WideResNet(nn.Module):
    """WideResNet-28-2 for 96x96 images (blocks: 48x48 -> 48x48 -> 24x24 -> 12x12)."""

    def __init__(self, depth=28, widen_factor=2, num_classes=10, drop_rate=0.0):
        super().__init__()
        assert (depth - 4) % 6 == 0, "WideResNet depth should be 6n+4"
        n = (depth - 4) // 6
        channels = [16, 16 * widen_factor, 32 * widen_factor, 64 * widen_factor]

        # Stride-2 stem reduces 96x96 -> 48x48 so block3 is 12x12 (fast & GradCAM-friendly).
        self.conv1 = nn.Conv2d(
            3, channels[0], kernel_size=3, stride=2, padding=1, bias=False
        )
        self.block1 = NetworkBlock(n, channels[0], channels[1], stride=1, drop_rate=drop_rate)
        self.block2 = NetworkBlock(n, channels[1], channels[2], stride=2, drop_rate=drop_rate)
        self.block3 = NetworkBlock(n, channels[2], channels[3], stride=2, drop_rate=drop_rate)
        self.bn1 = nn.BatchNorm2d(channels[3])
        self.relu = nn.LeakyReLU(negative_slope=0.1, inplace=True)
        self.fc = nn.Linear(channels[3], num_classes)
        self.n_channels = channels[3]

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="leaky_relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x):
        out = self.conv1(x)
        out = self.block1(out)
        out = self.block2(out)
        out = self.block3(out)
        out = self.relu(self.bn1(out))
        out = F.adaptive_avg_pool2d(out, 1).flatten(1)
        return self.fc(out)


class ModelEMA:
    """Exponential Moving Average over state_dict (stabilises FixMatch validation)."""

    def __init__(self, model, decay=0.99):
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model, step):
        decay = min(self.decay, (1.0 + step) / (10.0 + step))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            src = msd[k].detach()
            if v.dtype.is_floating_point:
                v.mul_(decay).add_(src, alpha=1.0 - decay)
            else:
                v.copy_(src)


# ---------------------------------------------------------------------------
# Datasets & FixMatch augmentations
# ---------------------------------------------------------------------------
def build_transforms():
    weak_tf = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(96, padding=12, padding_mode="reflect"),
        transforms.ToTensor(),
        transforms.Normalize(STL10_MEAN, STL10_STD),
    ])
    strong_tf = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(96, padding=12, padding_mode="reflect"),
        transforms.RandAugment(num_ops=2, magnitude=10),
        transforms.ToTensor(),
        transforms.Normalize(STL10_MEAN, STL10_STD),
        transforms.RandomErasing(
            p=0.5, scale=(0.02, 0.25), ratio=(0.3, 3.3), value=0.0
        ),
    ])
    eval_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(STL10_MEAN, STL10_STD),
    ])
    return weak_tf, strong_tf, eval_tf


class ImgDataset(Dataset):
    """In-memory uint8 image dataset for labelled train / val / test."""

    def __init__(self, imgs, labels, transform):
        self.imgs = imgs
        self.labels = np.asarray(labels, dtype=np.int64)
        self.transform = transform

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx):
        pil = Image.fromarray(self.imgs[idx])
        return self.transform(pil), int(self.labels[idx])


class UnlabeledFixMatchDataset(Dataset):
    """Returns (weak_aug, strong_aug, true_label_or_-1) for unlabelled images."""

    def __init__(self, imgs, y_true, weak_tf, strong_tf):
        self.imgs = imgs
        self.y_true = (
            np.full(len(imgs), -1, dtype=np.int64)
            if y_true is None
            else np.asarray(y_true, dtype=np.int64)
        )
        self.weak_tf = weak_tf
        self.strong_tf = strong_tf

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx):
        pil = Image.fromarray(self.imgs[idx])
        return self.weak_tf(pil), self.strong_tf(pil), int(self.y_true[idx])


def _preload_uint8(hf_split, indices=None, desc="split"):
    """Preload HF image split into (N, H, W, 3) uint8 array in RAM."""
    sub = hf_split if indices is None else hf_split.select([int(i) for i in indices])
    n = len(sub)
    arr = None
    for i, item in enumerate(sub):
        im = np.asarray(item["image"].convert("RGB"), dtype=np.uint8)
        if arr is None:
            arr = np.empty((n, *im.shape), dtype=np.uint8)
        arr[i] = im
        if n >= 2000 and (i + 1) % 5000 == 0:
            print(f"  preloaded {desc}: {i + 1}/{n}", flush=True)
    return arr if arr is not None else np.empty((0, 96, 96, 3), dtype=np.uint8)


def _infinite_loader(loader):
    while True:
        for batch in loader:
            yield batch


# ---------------------------------------------------------------------------
# Evaluation & AMP helpers
# ---------------------------------------------------------------------------
def _amp_context(device_type):
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type=device_type, enabled=(device_type == "cuda"))
    return torch.cuda.amp.autocast(enabled=(device_type == "cuda"))


def _make_scaler(device_type):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler(device_type, enabled=(device_type == "cuda"))
    return torch.cuda.amp.GradScaler(enabled=(device_type == "cuda"))


@torch.no_grad()
def evaluate_model(model, loader, device, return_proba=False):
    model.eval()
    probs, ys = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with _amp_context(device.type):
            logits = model(x)
        p = F.softmax(logits.float(), dim=-1).cpu().numpy()
        probs.append(p)
        ys.append(y.numpy())
    proba = np.concatenate(probs, axis=0)
    y_true = np.concatenate(ys, axis=0)
    acc = float((proba.argmax(1) == y_true).mean())
    if return_proba:
        return acc, proba, y_true
    return acc


def _append_csv(row_dict, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    df = pd.DataFrame([row_dict])
    if os.path.exists(path):
        df = pd.concat([pd.read_csv(path), df], ignore_index=True)
    df.to_csv(path, index=False)


def _lr_factor(step, total_steps, warmup_steps):
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return max(0.0, math.cos(7.0 * math.pi * progress / 16.0))


# ---------------------------------------------------------------------------
# Core training routine for one mode
# ---------------------------------------------------------------------------
def train_mode(
    mode,
    imgs_train,
    y_train,
    imgs_test,
    y_test,
    splits,
    imgs_unlabeled=None,
    labels_per_class=25,
    n_unlabeled=20000,
    seed=0,
    steps=4000,
    eval_every=200,
    batch_size=32,
    mu=4,
    lr=0.03,
    weight_decay=5e-4,
    threshold=0.95,
    lambda_u=1.0,
    ema_decay=0.99,
    warmup_steps=100,
    workers=2,
    log_csv="results/fixmatch_log.csv",
    summary_csv="results/fixmatch_summary.csv",
    ckpt_dir="checkpoints",
):
    assert mode in ("supervised", "fixmatch_clean", "fixmatch_stl_unlabeled")
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weak_tf, strong_tf, eval_tf = build_transforms()

    # Labelled subset (identical selection to ssl_core.py)
    lab_idx = sample_labelled(
        splits["pool"], y_train, labels_per_class, seed, strategy="random"
    )
    ds_l = ImgDataset(imgs_train[lab_idx], y_train[lab_idx], weak_tf)
    ds_val = ImgDataset(imgs_train[splits["val"]], y_train[splits["val"]], eval_tf)
    ds_test = ImgDataset(imgs_test, y_test, eval_tf)

    pin = device.type == "cuda"
    dl_l = DataLoader(
        ds_l,
        batch_size=min(batch_size, len(ds_l)),
        shuffle=True,
        drop_last=(len(ds_l) >= batch_size),
        num_workers=workers,
        pin_memory=pin,
    )
    dl_val = DataLoader(
        ds_val, batch_size=256, shuffle=False, num_workers=workers, pin_memory=pin
    )
    dl_test = DataLoader(
        ds_test, batch_size=256, shuffle=False, num_workers=workers, pin_memory=pin
    )

    dl_u = None
    u_count = 0
    if mode == "fixmatch_clean":
        u_idx = np.setdiff1d(splits["pool"], lab_idx)
        ds_u = UnlabeledFixMatchDataset(
            imgs_train[u_idx], y_train[u_idx], weak_tf, strong_tf
        )
        u_count = len(ds_u)
    elif mode == "fixmatch_stl_unlabeled":
        assert imgs_unlabeled is not None and len(imgs_unlabeled) > 0
        ds_u = UnlabeledFixMatchDataset(imgs_unlabeled, None, weak_tf, strong_tf)
        u_count = len(ds_u)

    if mode != "supervised":
        ub = min(batch_size * mu, len(ds_u))
        dl_u = DataLoader(
            ds_u,
            batch_size=ub,
            shuffle=True,
            drop_last=(len(ds_u) >= ub),
            num_workers=workers,
            pin_memory=pin,
        )

    model = WideResNet(depth=28, widen_factor=2, num_classes=10, drop_rate=0.0).to(device)
    ema = ModelEMA(model, decay=ema_decay)
    optimizer = torch.optim.SGD(
        model.parameters(), lr=lr, momentum=0.9, nesterov=True, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda s: _lr_factor(s, steps, warmup_steps)
    )
    scaler = _make_scaler(device.type)

    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(
        ckpt_dir, f"fixmatch_{mode}_k{labels_per_class}_s{seed}.pt"
    )
    proba_path = os.path.join(
        ckpt_dir, f"fixmatch_{mode}_k{labels_per_class}_s{seed}_test_proba.npy"
    )

    it_l = _infinite_loader(dl_l)
    it_u = _infinite_loader(dl_u) if dl_u is not None else None

    best_val, best_step = -1.0, 0
    sup_losses, unsup_losses, mask_ratios = [], [], []
    pseudo_correct, pseudo_total = 0, 0
    t0 = time.time()

    print(
        f"\n[E11] mode={mode} k={labels_per_class} u={u_count} seed={seed} "
        f"steps={steps} device={device}",
        flush=True,
    )

    for step in range(1, steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        x_l, y_l = next(it_l)
        x_l = x_l.to(device, non_blocking=True)
        y_l = y_l.to(device, non_blocking=True)

        if it_u is None:
            with _amp_context(device.type):
                logits_l = model(x_l)
                loss_sup = F.cross_entropy(logits_l, y_l)
                loss = loss_sup
            loss_unsup = torch.tensor(0.0, device=device)
        else:
            x_u_w, x_u_s, y_u_true = next(it_u)
            x_u_w = x_u_w.to(device, non_blocking=True)
            x_u_s = x_u_s.to(device, non_blocking=True)
            y_u_true = y_u_true.to(device, non_blocking=True)

            inputs = torch.cat([x_l, x_u_w, x_u_s], dim=0)
            with _amp_context(device.type):
                logits = model(inputs)
                logits_l, logits_u_w, logits_u_s = logits.split(
                    [len(x_l), len(x_u_w), len(x_u_s)], dim=0
                )
                loss_sup = F.cross_entropy(logits_l, y_l)

                with torch.no_grad():
                    probs_u_w = F.softmax(logits_u_w.detach().float(), dim=-1)
                    max_probs, targets_u = probs_u_w.max(dim=-1)
                    mask = max_probs.ge(threshold).float()

                loss_unsup = (
                    F.cross_entropy(logits_u_s, targets_u, reduction="none") * mask
                ).mean()
                loss = loss_sup + lambda_u * loss_unsup

            mask_ratios.append(float(mask.mean().item()))
            if mode == "fixmatch_clean":
                valid = (mask > 0.5) & (y_u_true >= 0)
                if valid.any():
                    pseudo_correct += int((targets_u[valid] == y_u_true[valid]).sum().item())
                    pseudo_total += int(valid.sum().item())

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        ema.update(model, step)

        sup_losses.append(float(loss_sup.item()))
        unsup_losses.append(float(loss_unsup.item()))

        if step % eval_every == 0 or step == steps:
            raw_val = evaluate_model(model, dl_val, device)
            val_acc = evaluate_model(ema.ema, dl_val, device)
            m_ratio = float(np.mean(mask_ratios)) if mask_ratios else np.nan
            p_acc = (
                float(pseudo_correct / pseudo_total)
                if (mode == "fixmatch_clean" and pseudo_total > 0)
                else np.nan
            )
            ls_mean = float(np.mean(sup_losses))
            lu_mean = float(np.mean(unsup_losses))

            if val_acc > best_val:
                best_val = val_acc
                best_step = step
                torch.save(
                    {
                        "model_state_dict": ema.ema.state_dict(),
                        "step": step,
                        "val_acc": val_acc,
                        "cfg": {
                            "mode": mode,
                            "labels_per_class": labels_per_class,
                            "n_unlabeled": u_count,
                            "seed": seed,
                            "threshold": threshold,
                            "lambda_u": lambda_u,
                            "lr": lr,
                        },
                    },
                    ckpt_path,
                )

            _append_csv(
                {
                    "exp": "E11",
                    "mode": mode,
                    "labels_per_class": labels_per_class,
                    "n_unlabeled": u_count,
                    "seed": seed,
                    "step": step,
                    "lr": optimizer.param_groups[0]["lr"],
                    "loss_sup": ls_mean,
                    "loss_unsup": lu_mean,
                    "mask_ratio": m_ratio,
                    "pseudo_acc": p_acc,
                    "raw_val_acc": raw_val,
                    "val_acc": val_acc,
                    "best_val": best_val,
                    "elapsed_s": round(time.time() - t0, 1),
                },
                log_csv,
            )

            p_str = f" p_acc={p_acc:.3f}" if not np.isnan(p_acc) else ""
            m_str = f" mask={m_ratio:.3f}" if not np.isnan(m_ratio) else ""
            print(
                f"  step {step:4d}/{steps} | loss_s={ls_mean:.3f} loss_u={lu_mean:.3f}"
                f"{m_str}{p_str} | raw={raw_val:.3f} val={val_acc:.3f} (best={best_val:.3f} @ {best_step})",
                flush=True,
            )
            sup_losses, unsup_losses, mask_ratios = [], [], []
            pseudo_correct, pseudo_total = 0, 0

    # Final evaluation on TEST using the best-val EMA checkpoint (zero test leakage).
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    ema.ema.load_state_dict(ckpt["model_state_dict"])
    test_acc, test_proba, y_true_test = evaluate_model(
        ema.ema, dl_test, device, return_proba=True
    )
    np.save(proba_path, test_proba.astype(np.float32))

    preds = test_proba.argmax(1)
    summary_row = {
        "exp": "E11",
        "mode": mode,
        "labels_per_class": labels_per_class,
        "n_unlabeled": u_count,
        "seed": seed,
        "steps": steps,
        "best_step": best_step,
        "best_val_acc": best_val,
        "test_acc": test_acc,
        "elapsed_s": round(time.time() - t0, 1),
        "ckpt_path": ckpt_path,
    }
    for c, name in enumerate(STL10_CLASSES):
        summary_row[f"tacc_{name}"] = float((preds[y_true_test == c] == c).mean())
    _append_csv(summary_row, summary_csv)

    print(
        f"  DONE {mode}: best_val={best_val:.4f} (step {best_step}) -> "
        f"test_acc={test_acc:.4f} ({time.time() - t0:.1f}s)",
        flush=True,
    )
    return summary_row


# ---------------------------------------------------------------------------
# Plot training & pseudo-label curves
# ---------------------------------------------------------------------------
def plot_curves(log_csv, summary_csv=None, out_dir="figures"):
    import matplotlib.pyplot as plt

    df = pd.read_csv(log_csv)
    if df.empty:
        print("Empty log:", log_csv)
        return None

    colors = {
        "supervised": "#6b6b6b",
        "fixmatch_clean": "#257de0",
        "fixmatch_stl_unlabeled": "#f47230",
    }
    labels = {
        "supervised": "Supervised (scratch)",
        "fixmatch_clean": "FixMatch (clean U)",
        "fixmatch_stl_unlabeled": "FixMatch (stl_unlabeled OOD)",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    for mode, g in df.groupby("mode"):
        agg = g.groupby("step").val_acc.agg(["mean", "std"]).sort_index()
        c = colors.get(mode, "#1f1f1f")
        ax1.plot(agg.index, agg["mean"] * 100, lw=2, color=c, label=labels.get(mode, mode))
        if agg["std"].notna().any():
            lo = (agg["mean"] - agg["std"].fillna(0)) * 100
            hi = (agg["mean"] + agg["std"].fillna(0)) * 100
            ax1.fill_between(agg.index, lo, hi, color=c, alpha=0.12)

    ax1.set_title("Validation accuracy over training", loc="left", fontsize=10)
    ax1.set_xlabel("training step")
    ax1.set_ylabel("val accuracy, %")
    ax1.grid(axis="y", color="#e6e6e6")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, fontsize=9)

    for mode in ("fixmatch_clean", "fixmatch_stl_unlabeled"):
        g = df[df["mode"] == mode]
        if g.empty:
            continue
        c = colors[mode]
        m_agg = g.groupby("step").mask_ratio.mean().sort_index()
        ax2.plot(
            m_agg.index, m_agg.values * 100, lw=2, color=c,
            label=f"{labels[mode]}: mask >= 0.95",
        )
        if mode == "fixmatch_clean" and g["pseudo_acc"].notna().any():
            p_agg = g.groupby("step").pseudo_acc.mean().sort_index()
            ax2.plot(
                p_agg.index, p_agg.values * 100, lw=2, ls="--", color="#00b894",
                label="Clean U pseudo-label acc",
            )

    ax2.set_title("Pseudo-label acceptance & accuracy", loc="left", fontsize=10)
    ax2.set_xlabel("training step")
    ax2.set_ylabel("%")
    ax2.set_ylim(0, 102)
    ax2.grid(axis="y", color="#e6e6e6")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False, fontsize=8)

    if summary_csv and os.path.exists(summary_csv):
        sdf = pd.read_csv(summary_csv)
        parts = [
            f"{r['mode']}: {r['test_acc']*100:.1f}%"
            for _, r in sdf.groupby("mode")["test_acc"].mean().reset_index().iterrows()
        ]
        fig.suptitle("E11 FixMatch from scratch  |  test: " + "  |  ".join(parts),
                     x=0.01, ha="left", fontsize=10)
    else:
        fig.suptitle("E11 FixMatch from scratch (WideResNet-28-2)", x=0.01, ha="left", fontsize=10)

    fig.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "E11_fixmatch_curves.png")
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("saved", out_path)
    return out_path


# ---------------------------------------------------------------------------
# Synthetic smoke test (no dataset download required)
# ---------------------------------------------------------------------------
def run_smoke_test():
    rng = np.random.default_rng(0)
    n_train, n_test, n_unlab = 200, 50, 80
    y_train = np.tile(np.arange(10), n_train // 10)
    y_test = np.tile(np.arange(10), n_test // 10)
    imgs_train = rng.integers(0, 256, size=(n_train, 96, 96, 3), dtype=np.uint8)
    imgs_test = rng.integers(0, 256, size=(n_test, 96, 96, 3), dtype=np.uint8)
    imgs_unlabeled = rng.integers(0, 256, size=(n_unlab, 96, 96, 3), dtype=np.uint8)

    with tempfile.TemporaryDirectory() as tmp:
        splits = make_splits(y_train, n_val_per_class=5, seed=0,
                             path=os.path.join(tmp, "splits.json"))
        log_csv = os.path.join(tmp, "fixmatch_log.csv")
        sum_csv = os.path.join(tmp, "fixmatch_summary.csv")
        ckpt_dir = os.path.join(tmp, "checkpoints")
        fig_dir = os.path.join(tmp, "figures")

        for mode in ("supervised", "fixmatch_clean", "fixmatch_stl_unlabeled"):
            row = train_mode(
                mode=mode,
                imgs_train=imgs_train,
                y_train=y_train,
                imgs_test=imgs_test,
                y_test=y_test,
                splits=splits,
                imgs_unlabeled=imgs_unlabeled,
                labels_per_class=4,
                n_unlabeled=n_unlab,
                seed=0,
                steps=4,
                eval_every=2,
                batch_size=8,
                mu=2,
                warmup_steps=2,
                workers=0,
                log_csv=log_csv,
                summary_csv=sum_csv,
                ckpt_dir=ckpt_dir,
            )
            assert not np.isnan(row["test_acc"])
            assert os.path.exists(row["ckpt_path"])
            assert os.path.exists(
                os.path.join(ckpt_dir, f"fixmatch_{mode}_k4_s0_test_proba.npy")
            )

        plot_path = plot_curves(log_csv, sum_csv, out_dir=fig_dir)
        assert os.path.exists(plot_path)
        sdf = pd.read_csv(sum_csv)
        ldf = pd.read_csv(log_csv)
        assert len(sdf) == 3, len(sdf)
        assert len(ldf) == 6, len(ldf)
        print("SMOKE TEST PASSED")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--modes",
        nargs="+",
        default=["supervised", "fixmatch_clean", "fixmatch_stl_unlabeled"],
        choices=["supervised", "fixmatch_clean", "fixmatch_stl_unlabeled"],
    )
    ap.add_argument("--labels-per-class", type=int, default=25)
    ap.add_argument("--n-unlabeled", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--mu", type=int, default=4)
    ap.add_argument("--threshold", type=float, default=0.95)
    ap.add_argument("--lambda-u", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default="results/fixmatch_summary.csv")
    ap.add_argument("--log", default="results/fixmatch_log.csv")
    ap.add_argument("--ckpt-dir", default="checkpoints")
    ap.add_argument("--fig-dir", default="figures")
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return

    if args.plot_only:
        plot_curves(args.log, args.out, out_dir=args.fig_dir)
        return

    # Check which modes are already finished in summary CSV
    done = set()
    if os.path.exists(args.out):
        prev = pd.read_csv(args.out)
        for _, r in prev.iterrows():
            done.add((str(r["mode"]), int(r["labels_per_class"]), int(r["seed"])))

    todo = [
        m for m in args.modes
        if (m, args.labels_per_class, args.seed) not in done
    ]
    if not todo:
        print("All requested modes already present in", args.out)
        plot_curves(args.log, args.out, out_dir=args.fig_dir)
        return

    print("Loading STL-10 dataset & fixed splits...", flush=True)
    hf = load_stl10()
    remap = build_label_remap(hf["train"])
    if os.path.exists("labels.npz"):
        y_train, y_test = load_labels()
    else:
        y_train = get_labels(hf["train"], remap)
        y_test = get_labels(hf["test"], remap)
        np.savez("labels.npz", y_train=y_train, y_test=y_test)
    splits = make_splits(y_train)

    imgs_train = _preload_uint8(hf["train"], desc="train (5k)")
    imgs_test = _preload_uint8(hf["test"], desc="test (8k)")
    imgs_unlabeled = None
    if "fixmatch_stl_unlabeled" in todo:
        rng = np.random.default_rng(args.seed)
        n_total = len(hf["unlabeled"])
        n_take = min(args.n_unlabeled, n_total)
        u_idx = rng.choice(n_total, n_take, replace=False)
        imgs_unlabeled = _preload_uint8(
            hf["unlabeled"], u_idx, desc=f"stl_unlabeled ({n_take})"
        )

    for mode in todo:
        train_mode(
            mode=mode,
            imgs_train=imgs_train,
            y_train=y_train,
            imgs_test=imgs_test,
            y_test=y_test,
            splits=splits,
            imgs_unlabeled=imgs_unlabeled,
            labels_per_class=args.labels_per_class,
            n_unlabeled=args.n_unlabeled,
            seed=args.seed,
            steps=args.steps,
            eval_every=args.eval_every,
            batch_size=args.batch_size,
            mu=args.mu,
            lr=args.lr,
            threshold=args.threshold,
            lambda_u=args.lambda_u,
            workers=args.workers,
            log_csv=args.log,
            summary_csv=args.out,
            ckpt_dir=args.ckpt_dir,
        )

    plot_curves(args.log, args.out, out_dir=args.fig_dir)


if __name__ == "__main__":
    main()
