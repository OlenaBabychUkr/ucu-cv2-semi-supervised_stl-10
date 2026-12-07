"""Section 2.2 Error Analysis for STL-10 Semi-Supervised Learning.

ДЛЯ ЗАХИСТУ (що покриває цей скрипт, вимоги розділу 2.2):
  1. Confusion matrix (figures/error_confusion_matrix.png) + топ пар плутанини.
  2. Галерея типових помилок картинками (figures/error_typical_examples.png).
  3. Таксономія помилок на вибірці >= 50 помилок:
       - Контакт-лист нумерованих помилок (figures/error_taxonomy_sheet.png)
       - Таблиця для ручної розмітки категорій (results_error_analysis/errors_to_label.csv)
       - Режим `--summarize-taxonomy` для підрахунку категорій і графіка
         (figures/error_taxonomy_counts.png).
  4. Візуальні пояснення (кілька правильних і хибних передбачень):
       - Attention maps останнього шару CLIP ViT-B/16 (figures/error_clip_attention.png)
       - GradCAM на ConvNeXt-Tiny + лінійній голові (figures/error_convnext_gradcam.png)
       - (Опційно) GradCAM на WideResNet-28-2 з FixMatch (`--fixmatch-ckpt`)

Запуск у Colab (після mount Drive і переходу в PROJECT):
    python /content/repo/error_analysis.py
    # після заповнення колонки category у results_error_analysis/errors_to_label.csv:
    python /content/repo/error_analysis.py --summarize-taxonomy results_error_analysis/errors_to_label.csv
"""
import argparse
import math
import os
import sys
import tempfile

if "ipykernel" not in sys.modules:
    import matplotlib

    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import StandardScaler
from torchvision import transforms

from fixmatch import STL10_MEAN, STL10_STD, WideResNet
from ssl_core import _fit, pick_C, select_pseudo
from stl_data import STL10_CLASSES, load_labels, load_stl10, make_splits, sample_labelled

TAXONOMY_CATEGORIES = [
    "look_alike",       # схожі класи: cat/dog, car/truck, deer/horse
    "image_quality",    # розмиття, низька роздільність 96px, темрява/шум
    "occlusion_crop",   # перекритий або сильно обрізаний об'єкт
    "ambiguous_multi",  # кілька об'єктів різних класів на фото або нечітка мітка
    "unusual_pose_bg",  # нетиповий ракурс або домінантний фон (напр. небо/вода)
    "label_noise",      # ймовірна помилка в оригінальній розмітці датасету
]


# ---------------------------------------------------------------------------
# Reproduce best SSL model cleanly (val selection only, zero test leakage)
# ---------------------------------------------------------------------------
def fit_best_ssl_model(
    F_dict,
    y_train,
    splits,
    y_test,
    labels_per_class=250,
    unlabeled_source="stl_unlabeled",
    n_unlabeled=20000,
    frac=0.2,
    seed=0,
    n_iter=5,
    quota=True,
):
    """Fit linear-probe + iterative self-training and pick iteration by val_acc."""
    rng = np.random.default_rng(seed)
    lab = sample_labelled(
        splits["pool"], y_train, labels_per_class, seed, strategy="random"
    )
    yl = y_train[lab].copy()

    if unlabeled_source == "clean":
        u_idx = np.setdiff1d(splits["pool"], lab)
        if n_unlabeled and n_unlabeled < len(u_idx):
            u_idx = rng.choice(u_idx, n_unlabeled, replace=False)
        Xu = F_dict["train"][u_idx]
    elif unlabeled_source == "stl_unlabeled":
        n = min(n_unlabeled or len(F_dict["unlabeled"]), len(F_dict["unlabeled"]))
        Xu = F_dict["unlabeled"][rng.choice(len(F_dict["unlabeled"]), n, replace=False)]
    elif unlabeled_source == "none":
        Xu = np.zeros((0, F_dict["train"].shape[1]), dtype=np.float32)
    else:
        raise ValueError(unlabeled_source)

    scaler = StandardScaler().fit(F_dict["train"][splits["pool"]].astype(np.float32))
    tr = lambda X: scaler.transform(np.asarray(X, dtype=np.float32))
    Xl = tr(F_dict["train"][lab])
    Xv, yv = tr(F_dict["train"][splits["val"]]), y_train[splits["val"]]
    Xt = tr(F_dict["test"])
    Xu = tr(Xu) if len(Xu) else Xu

    C = pick_C(Xl, yl, Xv, yv)
    n_select = frac * len(Xu)

    clf = _fit(Xl, yl, C)
    best_val = clf.score(Xv, yv)
    best_clf, best_it = clf, 0

    for it in range(1, n_iter + 1 if len(Xu) else 1):
        proba_u = clf.predict_proba(Xu)
        conf, pseudo = proba_u.max(1), clf.classes_[proba_u.argmax(1)]
        mask = select_pseudo(conf, pseudo, n_select, quota=quota)
        X = np.concatenate([Xl, Xu[mask]])
        y = np.concatenate([yl, pseudo[mask]])
        clf = _fit(X, y, C)
        val_acc = clf.score(Xv, yv)
        if val_acc > best_val:
            best_val = val_acc
            best_clf, best_it = clf, it

    test_proba = best_clf.predict_proba(Xt)
    test_acc = float((test_proba.argmax(1) == y_test).mean())
    meta = {
        "C": C,
        "best_iter": best_it,
        "best_val_acc": float(best_val),
        "test_acc": test_acc,
        "n_errors": int((test_proba.argmax(1) != y_test).sum()),
    }
    return best_clf, scaler, test_proba, meta


# ---------------------------------------------------------------------------
# Confusion matrix, typical errors, and taxonomy contact sheet + CSV
# ---------------------------------------------------------------------------
def plot_confusion_matrix(y_true, y_pred, out_path, title="Confusion matrix"):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(10)))
    cm_pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100.0

    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xticklabels(STL10_CLASSES, rotation=35, ha="right", fontsize=9)
    ax.set_yticklabels(STL10_CLASSES, fontsize=9)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(title, loc="left", fontsize=11)

    for i in range(10):
        for j in range(10):
            if cm[i, j] == 0:
                continue
            color = "white" if cm_pct[i, j] > 50 else "#1f1f1f"
            txt = f"{cm[i, j]}\n({cm_pct[i, j]:.0f}%)" if i == j else f"{cm[i, j]}"
            ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=8)

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="% of true class")
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    pairs = []
    for i in range(10):
        for j in range(10):
            if i != j and cm[i, j] > 0:
                pairs.append((int(cm[i, j]), STL10_CLASSES[i], STL10_CLASSES[j]))
    pairs.sort(reverse=True)
    return cm, pairs


def select_typical_errors(y_true, test_proba, n=16):
    """Select misclassified test indices prioritizing top confused pairs & high conf."""
    y_pred = test_proba.argmax(1)
    err_idx = np.where(y_pred != y_true)[0]
    if len(err_idx) == 0:
        return np.array([], dtype=int)

    conf = test_proba[err_idx, y_pred[err_idx]]
    cm = confusion_matrix(y_true, y_pred, labels=list(range(10)))
    np.fill_diagonal(cm, 0)
    pair_freq = np.array([cm[y_true[i], y_pred[i]] for i in err_idx], dtype=float)
    score = pair_freq * 10.0 + conf
    order = np.argsort(-score)
    return err_idx[order[: min(n, len(err_idx))]]


def _get_image_rgb(test_source, idx):
    if isinstance(test_source, np.ndarray):
        return Image.fromarray(test_source[int(idx)])
    return test_source[int(idx)]["image"].convert("RGB")


def save_error_grid(
    test_source,
    indices,
    y_true,
    test_proba,
    out_path,
    ncols=4,
    title="Typical errors",
    numbered=False,
):
    n = len(indices)
    if n == 0:
        print("No errors to plot for", out_path)
        return
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 2.5, nrows * 2.55))
    axes = np.atleast_2d(axes)
    y_pred = test_proba.argmax(1)

    for k, ax in enumerate(axes.flat):
        ax.axis("off")
        if k >= n:
            continue
        idx = int(indices[k])
        ax.imshow(_get_image_rgb(test_source, idx))
        t_name = STL10_CLASSES[int(y_true[idx])]
        p_name = STL10_CLASSES[int(y_pred[idx])]
        conf = float(test_proba[idx, y_pred[idx]])
        prefix = f"#{k + 1:02d} " if numbered else ""
        ax.set_title(f"{prefix}{t_name} -> {p_name}\nconf={conf:.2f} (id={idx})", fontsize=8)

    fig.suptitle(title, x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def export_taxonomy_pack(
    test_source, y_true, test_proba, n_taxonomy=60, out_dir="results_error_analysis", fig_dir="figures"
):
    """Export >=50 numbered errors as a contact sheet + CSV template for manual tagging."""
    y_pred = test_proba.argmax(1)
    err_idx = np.where(y_pred != y_true)[0]
    rng = np.random.default_rng(42)
    take = min(n_taxonomy, len(err_idx))
    if len(err_idx) > take:
        # Stratified-like sample over confused pairs by shuffling reproducibly
        chosen = np.sort(rng.choice(err_idx, size=take, replace=False))
    else:
        chosen = err_idx

    rows = []
    for i, idx in enumerate(chosen, start=1):
        t = int(y_true[idx])
        p = int(y_pred[idx])
        rows.append(
            {
                "err_num": i,
                "test_idx": int(idx),
                "true_class": STL10_CLASSES[t],
                "pred_class": STL10_CLASSES[p],
                "conf": round(float(test_proba[idx, p]), 4),
                "true_prob": round(float(test_proba[idx, t]), 4),
                "category": "",
                "notes": "",
            }
        )
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "errors_to_label.csv")
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    sheet_path = os.path.join(fig_dir, "error_taxonomy_sheet.png")
    save_error_grid(
        test_source,
        chosen,
        y_true,
        test_proba,
        sheet_path,
        ncols=6,
        title=f"Error taxonomy sample (n={len(chosen)}). Allowed categories: {', '.join(TAXONOMY_CATEGORIES)}",
        numbered=True,
    )
    return csv_path, sheet_path, len(chosen)


def summarize_taxonomy(csv_path, out_fig="figures/error_taxonomy_counts.png"):
    df = pd.read_csv(csv_path)
    df["category"] = df["category"].fillna("").astype(str).str.strip()
    tagged = df[df["category"] != ""].copy()
    print(f"Loaded {len(df)} rows from {csv_path}; tagged={len(tagged)}")
    if len(tagged) < 50:
        print(
            f"WARNING: assignment requires counting on >= 50 errors (currently {len(tagged)} tagged)."
        )
    if tagged.empty:
        return None

    counts = tagged["category"].value_counts()
    pct = counts / len(tagged) * 100.0
    table = pd.DataFrame({"count": counts, "percent": pct.round(1)})
    print("\n=== Error Taxonomy Summary ===")
    print(table.to_string())

    fig, ax = plt.subplots(figsize=(7, 3.8))
    bars = ax.barh(counts.index[::-1], counts.values[::-1], color="#257de0")
    for b, v in zip(bars, counts.values[::-1]):
        ax.text(
            v + 0.3,
            b.get_y() + b.get_height() / 2,
            f"{v} ({v / len(tagged) * 100:.0f}%)",
            va="center",
            fontsize=9,
        )
    ax.set_xlabel("Number of errors")
    ax.set_title(f"Error taxonomy (n={len(tagged)} tagged errors)", loc="left", fontsize=11)
    ax.set_xlim(0, counts.max() * 1.22)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", color="#e6e6e6")
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_fig) or ".", exist_ok=True)
    fig.savefig(out_fig, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("saved", out_fig)
    return table


# ---------------------------------------------------------------------------
# Visual explanations: CLIP ViT attention maps + ConvNeXt / FixMatch GradCAM
# ---------------------------------------------------------------------------
def pick_correct_and_wrong(y_true, test_proba, n_each=4):
    """Pick n_each diverse high-conf wrong predictions and n_each matching-class correct ones."""
    y_pred = test_proba.argmax(1)
    wrong_idx = np.where(y_pred != y_true)[0]
    corr_idx = np.where(y_pred == y_true)[0]

    # Sort wrong by confidence descending and diversify true classes
    wrong_order = wrong_idx[np.argsort(-test_proba[wrong_idx, y_pred[wrong_idx]])]
    picked_wrong, seen_pairs = [], set()
    for idx in wrong_order:
        pair = (int(y_true[idx]), int(y_pred[idx]))
        if pair not in seen_pairs:
            picked_wrong.append(int(idx))
            seen_pairs.add(pair)
        if len(picked_wrong) == n_each:
            break
    for idx in wrong_order:
        if len(picked_wrong) >= n_each:
            break
        if int(idx) not in picked_wrong:
            picked_wrong.append(int(idx))

    target_classes = [int(y_true[i]) for i in picked_wrong] or list(range(n_each))
    picked_corr = []
    for c in target_classes:
        cand = corr_idx[y_true[corr_idx] == c]
        if len(cand):
            best = int(cand[np.argmax(test_proba[cand, c])])
            if best not in picked_corr:
                picked_corr.append(best)
    for idx in corr_idx:
        if len(picked_corr) >= n_each:
            break
        if int(idx) not in picked_corr:
            picked_corr.append(int(idx))
    return picked_corr[:n_each], picked_wrong[:n_each]


def _overlay_heatmap(pil_img, heatmap_2d, size=(96, 96)):
    img_np = np.asarray(pil_img.resize(size), dtype=np.float32) / 255.0
    hm = torch.tensor(heatmap_2d, dtype=torch.float32)[None, None]
    hm_up = F.interpolate(hm, size=size, mode="bilinear", align_corners=False)[0, 0].numpy()
    hm_up = (hm_up - hm_up.min()) / (hm_up.max() - hm_up.min() + 1e-8)
    cmap_rgb = plt.get_cmap("jet")(hm_up)[..., :3]
    blend = 0.55 * img_np + 0.45 * cmap_rgb
    return np.clip(blend, 0.0, 1.0)


def _save_explanation_figure(
    test_source, corr_idx, wrong_idx, corr_maps, wrong_maps, y_true, proba, out_path, title
):
    rows = [("Correct", corr_idx, corr_maps), ("Wrong", wrong_idx, wrong_maps)]
    ncols = max(len(corr_idx), len(wrong_idx), 1)
    fig, axes = plt.subplots(2, ncols, figsize=(ncols * 2.7, 5.6))
    axes = np.atleast_2d(axes)
    y_pred = proba.argmax(1)

    for r, (tag, idxs, maps) in enumerate(rows):
        for c in range(ncols):
            ax = axes[r, c]
            ax.axis("off")
            if c >= len(idxs):
                continue
            idx = int(idxs[c])
            pil = _get_image_rgb(test_source, idx)
            ax.imshow(_overlay_heatmap(pil, maps[c]))
            t_name = STL10_CLASSES[int(y_true[idx])]
            p_name = STL10_CLASSES[int(y_pred[idx])]
            conf = float(proba[idx, y_pred[idx]])
            ax.set_title(
                f"[{tag}] {t_name} -> {p_name}\nconf={conf:.2f} (id={idx})",
                fontsize=8.5,
                color="#00875a" if tag == "Correct" else "#c93b2b",
            )

    fig.suptitle(title, x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("saved", out_path)


def _gradcam_from_module(forward_fn, target_layer, x_tensor, target_class):
    """Compute normalized 2D GradCAM map for a single image tensor (1, C, H, W)."""
    acts = {}

    def _hook(_mod, _inp, out):
        out.retain_grad()
        acts["val"] = out

    handle = target_layer.register_forward_hook(_hook)
    try:
        logits = forward_fn(x_tensor)
        score = logits[0, int(target_class)]
        score.backward()
        feat = acts["val"]
        grad = feat.grad
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * feat).sum(dim=1, keepdim=False))[0]
        cam = cam.detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam
    finally:
        handle.remove()


def _extract_qk_attention(x_ln, attn):
    """Compute last-layer CLS-to-patch attention grid across open_clip / MHA variants."""
    if x_ln.shape[0] != 1:
        x_ln = x_ln.transpose(0, 1)
    B, L, D = x_ln.shape
    num_heads = attn.num_heads
    head_dim = getattr(attn, "head_dim", D // num_heads)

    if getattr(attn, "in_proj_weight", None) is not None:
        qkv = F.linear(x_ln, attn.in_proj_weight, getattr(attn, "in_proj_bias", None))
        q, k, _ = qkv.chunk(3, dim=-1)
    elif hasattr(attn, "qkv"):
        qkv = attn.qkv(x_ln)
        q, k, _ = qkv.chunk(3, dim=-1)
    elif hasattr(attn, "q_proj") and hasattr(attn, "k_proj"):
        q = attn.q_proj(x_ln)
        k = attn.k_proj(x_ln)
    else:
        raise AttributeError(
            f"Unsupported attention module {type(attn).__name__}; attrs={dir(attn)}"
        )

    q = q.view(B, L, num_heads, head_dim).permute(0, 2, 1, 3)  # (B, H, L, d)
    k = k.view(B, L, num_heads, head_dim).permute(0, 2, 1, 3)
    if getattr(attn, "q_norm", None) is not None:
        q = attn.q_norm(q)
    if getattr(attn, "k_norm", None) is not None:
        k = attn.k_norm(k)

    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(head_dim)
    weights = F.softmax(scores, dim=-1)
    cls_patch = weights[0, :, 0, 1:].mean(dim=0)
    g = int(round(math.sqrt(cls_patch.numel())))
    return cls_patch.view(g, g).detach().cpu().numpy()


def run_clip_attention_explanations(
    test_source, y_true, proba, corr_idx, wrong_idx, out_path, device
):
    """Last-block CLS-to-patch attention maps for CLIP ViT-B-16-quickgelu."""
    import open_clip

    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-16-quickgelu", pretrained="openai"
    )
    model.eval().to(device)

    block = model.visual.transformer.resblocks[-1]
    attn = block.attn
    captured = {}

    def _ln_hook(_mod, _inp, out):
        captured["x"] = out.detach()

    handle = block.ln_1.register_forward_hook(_ln_hook)

    def _attn_for(idx):
        pil = _get_image_rgb(test_source, idx)
        x_img = preprocess(pil).unsqueeze(0).to(device)
        with torch.no_grad():
            model.encode_image(x_img)
        return _extract_qk_attention(captured["x"], attn)

    try:
        corr_maps = [_attn_for(i) for i in corr_idx]
        wrong_maps = [_attn_for(i) for i in wrong_idx]
    finally:
        handle.remove()

    _save_explanation_figure(
        test_source,
        corr_idx,
        wrong_idx,
        corr_maps,
        wrong_maps,
        y_true,
        proba,
        out_path,
        title="CLIP ViT-B/16 last-layer CLS attention maps (correct vs wrong)",
    )


def run_convnext_gradcam_explanations(
    test_source, y_true, clf, scaler, proba, corr_idx, wrong_idx, out_path, device
):
    """GradCAM on ConvNeXt-Tiny.fb_in1k + fitted StandardScaler & LogisticRegression head."""
    import timm

    backbone = timm.create_model("convnext_tiny.fb_in1k", pretrained=True, num_classes=0)
    backbone.eval().to(device)
    cfg = timm.data.resolve_data_config({}, model=backbone)
    transform = timm.data.create_transform(**cfg)

    mean_t = torch.tensor(scaler.mean_, dtype=torch.float32, device=device)
    scale_t = torch.tensor(scaler.scale_, dtype=torch.float32, device=device)
    coef_t = torch.tensor(clf.coef_, dtype=torch.float32, device=device)
    bias_t = torch.tensor(clf.intercept_, dtype=torch.float32, device=device)

    def _forward(x):
        feats = backbone(x)
        feats_norm = (feats - mean_t) / scale_t
        return F.linear(feats_norm, coef_t, bias_t)

    y_pred = proba.argmax(1)

    def _cam_for(idx):
        backbone.zero_grad(set_to_none=True)
        pil = _get_image_rgb(test_source, idx)
        x = transform(pil).unsqueeze(0).to(device)
        return _gradcam_from_module(_forward, backbone.stages[-1], x, y_pred[idx])

    corr_maps = [_cam_for(i) for i in corr_idx]
    wrong_maps = [_cam_for(i) for i in wrong_idx]
    _save_explanation_figure(
        test_source,
        corr_idx,
        wrong_idx,
        corr_maps,
        wrong_maps,
        y_true,
        proba,
        out_path,
        title="ConvNeXt-Tiny GradCAM (correct vs wrong)",
    )


def run_fixmatch_gradcam_explanations(
    ckpt_path, test_source, y_true, out_path, device, n_each=4
):
    """GradCAM on WideResNet-28-2 checkpoint from fixmatch.py (block3 = 12x12)."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = WideResNet(depth=28, widen_factor=2, num_classes=10, drop_rate=0.0).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    eval_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(STL10_MEAN, STL10_STD),
    ])

    # Load precomputed test_proba if alongside checkpoint, else compute it
    proba_path = ckpt_path.replace(".pt", "_test_proba.npy")
    if os.path.exists(proba_path):
        proba = np.load(proba_path)
    else:
        probs = []
        with torch.no_grad():
            for i in range(len(y_true)):
                x = eval_tf(_get_image_rgb(test_source, i)).unsqueeze(0).to(device)
                probs.append(F.softmax(model(x), dim=-1).cpu().numpy())
        proba = np.concatenate(probs, axis=0)

    corr_idx, wrong_idx = pick_correct_and_wrong(y_true, proba, n_each=n_each)
    y_pred = proba.argmax(1)

    def _cam_for(idx):
        model.zero_grad(set_to_none=True)
        x = eval_tf(_get_image_rgb(test_source, idx)).unsqueeze(0).to(device)
        return _gradcam_from_module(model, model.block3, x, y_pred[idx])

    corr_maps = [_cam_for(i) for i in corr_idx]
    wrong_maps = [_cam_for(i) for i in wrong_idx]
    _save_explanation_figure(
        test_source,
        corr_idx,
        wrong_idx,
        corr_maps,
        wrong_maps,
        y_true,
        proba,
        out_path,
        title=f"FixMatch WideResNet-28-2 GradCAM ({os.path.basename(ckpt_path)})",
    )


# ---------------------------------------------------------------------------
# Offline smoke test (no HF download or pretrained weights needed)
# ---------------------------------------------------------------------------
def run_smoke_test():
    rng = np.random.default_rng(0)
    n_train, n_test, n_unlab, dim = 200, 120, 100, 32
    y_train = np.tile(np.arange(10), n_train // 10)
    y_test = np.tile(np.arange(10), n_test // 10)

    centers = rng.normal(0, 1.5, size=(10, dim)).astype(np.float32)
    F_dict = {
        "train": centers[y_train] + rng.normal(0, 1.2, size=(n_train, dim)).astype(np.float32),
        "test": centers[y_test] + rng.normal(0, 1.8, size=(n_test, dim)).astype(np.float32),
        "unlabeled": rng.normal(0, 1.5, size=(n_unlab, dim)).astype(np.float32),
    }
    imgs_test = rng.integers(0, 256, size=(n_test, 96, 96, 3), dtype=np.uint8)

    with tempfile.TemporaryDirectory() as tmp:
        splits = make_splits(
            y_train, n_val_per_class=5, seed=0, path=os.path.join(tmp, "splits.json")
        )
        clf, scaler, proba, meta = fit_best_ssl_model(
            F_dict, y_train, splits, y_test, labels_per_class=4, n_unlabeled=60
        )
        assert meta["n_errors"] > 0

        out_dir = os.path.join(tmp, "results_error_analysis")
        fig_dir = os.path.join(tmp, "figures")
        cm, pairs = plot_confusion_matrix(
            y_test, proba.argmax(1), os.path.join(fig_dir, "error_confusion_matrix.png")
        )
        assert cm.shape == (10, 10)

        typ_idx = select_typical_errors(y_test, proba, n=16)
        save_error_grid(
            imgs_test,
            typ_idx,
            y_test,
            proba,
            os.path.join(fig_dir, "error_typical_examples.png"),
        )
        csv_path, sheet_path, n_exp = export_taxonomy_pack(
            imgs_test, y_test, proba, n_taxonomy=60, out_dir=out_dir, fig_dir=fig_dir
        )
        assert os.path.exists(csv_path) and os.path.exists(sheet_path)

        # Simulate filled taxonomy CSV with >=50 tagged rows
        tdf = pd.read_csv(csv_path)
        tdf["category"] = [TAXONOMY_CATEGORIES[i % len(TAXONOMY_CATEGORIES)] for i in range(len(tdf))]
        tagged_csv = os.path.join(out_dir, "errors_tagged.csv")
        tdf.to_csv(tagged_csv, index=False)
        summarize_taxonomy(tagged_csv, os.path.join(fig_dir, "error_taxonomy_counts.png"))

        # Test WideResNet GradCAM path on a dummy checkpoint
        model = WideResNet(depth=28, widen_factor=2, num_classes=10)
        ckpt_path = os.path.join(tmp, "dummy.pt")
        torch.save({"model_state_dict": model.state_dict()}, ckpt_path)
        np.save(ckpt_path.replace(".pt", "_test_proba.npy"), proba)
        run_fixmatch_gradcam_explanations(
            ckpt_path,
            imgs_test,
            y_test,
            os.path.join(fig_dir, "error_fixmatch_gradcam.png"),
            torch.device("cpu"),
        )
        assert os.path.exists(os.path.join(fig_dir, "error_fixmatch_gradcam.png"))

        # Test _extract_qk_attention on both nn.MultiheadAttention and open_clip-like Attention (no embed_dim)
        mha = torch.nn.MultiheadAttention(32, 4)
        hm1 = _extract_qk_attention(torch.randn(17, 1, 32), mha)
        assert hm1.shape == (4, 4)

        class _MockAttn(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.num_heads = 4
                self.qkv = torch.nn.Linear(32, 96)

        hm2 = _extract_qk_attention(torch.randn(1, 17, 32), _MockAttn())
        assert hm2.shape == (4, 4)

        print("SMOKE TEST PASSED (n_errors=", meta["n_errors"], "exported=", n_exp, ")")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="clip", choices=["clip", "convnext_in1k"])
    ap.add_argument("--labels-per-class", type=int, default=250)
    ap.add_argument("--unlabeled-source", default="stl_unlabeled")
    ap.add_argument("--n-unlabeled", type=int, default=20000)
    ap.add_argument("--frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-taxonomy", type=int, default=60)
    ap.add_argument("--feat-dir", default="features")
    ap.add_argument("--out-dir", default="results_error_analysis")
    ap.add_argument("--fig-dir", default="figures")
    ap.add_argument("--skip-visual-explanations", action="store_true")
    ap.add_argument("--no-convnext-gradcam", action="store_true")
    ap.add_argument("--fixmatch-ckpt", default=None)
    ap.add_argument("--summarize-taxonomy", default=None)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return

    if args.summarize_taxonomy:
        summarize_taxonomy(
            args.summarize_taxonomy,
            os.path.join(args.fig_dir, "error_taxonomy_counts.png"),
        )
        return

    y_train, y_test = load_labels()
    splits = make_splits(y_train)
    F_dict = {
        s: np.load(f"{args.feat_dir}/{args.backbone}_{s}.npy").astype(np.float32)
        for s in ["train", "test", "unlabeled"]
    }
    clf, scaler, test_proba, meta = fit_best_ssl_model(
        F_dict,
        y_train,
        splits,
        y_test,
        labels_per_class=args.labels_per_class,
        unlabeled_source=args.unlabeled_source,
        n_unlabeled=args.n_unlabeled,
        frac=args.frac,
        seed=args.seed,
    )
    print(
        f"Best model ({args.backbone}, k={args.labels_per_class}, {args.unlabeled_source}): "
        f"C={meta['C']} iter={meta['best_iter']} val={meta['best_val_acc']:.4f} "
        f"test={meta['test_acc']:.4f} errors={meta['n_errors']}/{len(y_test)}"
    )
    if meta["n_errors"] < 50:
        print(
            f"NOTE: only {meta['n_errors']} errors (< 50). Consider passing "
            f"--labels-per-class 25 or --backbone convnext_in1k for >= 50 taxonomy errors."
        )

    y_pred = test_proba.argmax(1)
    cm, pairs = plot_confusion_matrix(
        y_test,
        y_pred,
        os.path.join(args.fig_dir, "error_confusion_matrix.png"),
        title=f"Confusion matrix: {args.backbone} SSL (k={args.labels_per_class}, acc={meta['test_acc']*100:.2f}%)",
    )
    print("Top confused pairs (count, true -> pred):")
    for cnt, t_name, p_name in pairs[:10]:
        print(f"  {cnt:3d}  {t_name:10s} -> {p_name}")

    hf_test = load_stl10()["test"]
    typ_idx = select_typical_errors(y_test, test_proba, n=16)
    save_error_grid(
        hf_test,
        typ_idx,
        y_test,
        test_proba,
        os.path.join(args.fig_dir, "error_typical_examples.png"),
        ncols=4,
        title=f"Typical errors ({args.backbone}, k={args.labels_per_class})",
    )
    csv_path, sheet_path, n_exp = export_taxonomy_pack(
        hf_test,
        y_test,
        test_proba,
        n_taxonomy=args.n_taxonomy,
        out_dir=args.out_dir,
        fig_dir=args.fig_dir,
    )
    print(f"Exported {n_exp} errors for taxonomy:\n  CSV:   {csv_path}\n  Sheet: {sheet_path}")

    if args.skip_visual_explanations:
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    corr_idx, wrong_idx = pick_correct_and_wrong(y_test, test_proba, n_each=4)
    if args.backbone == "clip":
        run_clip_attention_explanations(
            hf_test,
            y_test,
            test_proba,
            corr_idx,
            wrong_idx,
            os.path.join(args.fig_dir, "error_clip_attention.png"),
            device,
        )

    if not args.no_convnext_gradcam:
        if args.backbone == "convnext_in1k":
            cn_clf, cn_scaler, cn_proba = clf, scaler, test_proba
            cn_corr, cn_wrong = corr_idx, wrong_idx
        else:
            F_cn = {
                s: np.load(f"{args.feat_dir}/convnext_in1k_{s}.npy").astype(np.float32)
                for s in ["train", "test", "unlabeled"]
            }
            cn_clf, cn_scaler, cn_proba, cn_meta = fit_best_ssl_model(
                F_cn,
                y_train,
                splits,
                y_test,
                labels_per_class=args.labels_per_class,
                unlabeled_source=args.unlabeled_source,
                n_unlabeled=args.n_unlabeled,
                frac=args.frac,
                seed=args.seed,
            )
            print(
                f"ConvNeXt-IN1k SSL (for GradCAM): iter={cn_meta['best_iter']} "
                f"test={cn_meta['test_acc']:.4f}"
            )
            cn_corr, cn_wrong = pick_correct_and_wrong(y_test, cn_proba, n_each=4)
        run_convnext_gradcam_explanations(
            hf_test,
            y_test,
            cn_clf,
            cn_scaler,
            cn_proba,
            cn_corr,
            cn_wrong,
            os.path.join(args.fig_dir, "error_convnext_gradcam.png"),
            device,
        )

    if args.fixmatch_ckpt:
        run_fixmatch_gradcam_explanations(
            args.fixmatch_ckpt,
            hf_test,
            y_test,
            os.path.join(args.fig_dir, "error_fixmatch_gradcam.png"),
            device,
        )


if __name__ == "__main__":
    main()
