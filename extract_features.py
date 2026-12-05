"""Extract frozen features once for all images (train / test / unlabeled).
Run on GPU (Colab T4 ok): ~5-8 min per backbone. Output: features/<backbone>_<split>.npy

ДЛЯ ЗАХИСТУ:
- Бекбон ЗАМОРОЖЕНИЙ: ваги не змінюються, ми лише рахуємо вектор-представлення
  кожної картинки. Тому всі SSL-експерименти далі -- це навчання маленького
  лінійного класифікатора на цих векторах (секунди на CPU). Так ми вкладаємось у бюджет.
- 3 бекбони = 3 рівні якості представлення (експеримент E2):
    convnext_random -- ConvNeXt-Tiny з випадковими вагами (немає жодного pretraining);
    convnext_in1k   -- ConvNeXt-Tiny, навчений на ImageNet-1k (supervised);
    clip            -- CLIP ViT-B/16, навчений на парах картинка-текст з інтернету.
- Картинки 96 px збільшуємо до 224, бо на такому розмірі бекбони навчались.
- Нормалізація: кожна модель має свої mean/std -- беремо їх з конфігу моделі.
- CLIP: конфіг 'ViT-B-16-quickgelu'. Ваги OpenAI навчені з активацією QuickGELU; зі звичайним
  'ViT-B-16' (GELU) модель завантажується з попередженням і рахує трохи інші ознаки
  (баг першої версії, див. журнал / LLM-додаток).
- УВАГА (limitation): STL-10 зібраний з ImageNet, тож ImageNet-модель могла бачити
  дуже схожі/ті самі зображення -> її результат може бути завищеним.
"""
import argparse
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from stl_data import load_stl10


def get_backbone(name, device):
    if name in ("convnext_in1k", "convnext_random"):
        import timm
        model = timm.create_model("convnext_tiny.fb_in1k",
                                  pretrained=(name == "convnext_in1k"),
                                  num_classes=0)  # num_classes=0 -> pooled features (768)
        cfg = timm.data.resolve_data_config({}, model=model)
        transform = timm.data.create_transform(**cfg)  # resize to 224 + normalize
        encode = model
    elif name == "clip":
        import open_clip
        model, _, transform = open_clip.create_model_and_transforms(
            "ViT-B-16-quickgelu", pretrained="openai")  # OpenAI weights use QuickGELU
        encode = model.encode_image  # 512-d image embedding
    else:
        raise ValueError(name)
    model.eval().to(device)
    return encode, transform


@torch.no_grad()
def extract(hf_split, encode, transform, device, bs=256, workers=2):
    ds = hf_split.with_transform(
        lambda b: {"x": [transform(im.convert("RGB")) for im in b["image"]]})
    dl = DataLoader(ds, batch_size=bs, num_workers=workers,
                    collate_fn=lambda b: torch.stack([e["x"] for e in b]))
    out = []
    for i, x in enumerate(dl):
        with torch.autocast(device_type=device, enabled=(device == "cuda")):
            f = encode(x.to(device))
        out.append(f.float().cpu().numpy().astype(np.float16))
        if i % 50 == 0:
            print(f"  batch {i}/{len(dl)}", flush=True)
    return np.concatenate(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbones", nargs="+",
                    default=["convnext_in1k", "convnext_random", "clip"])
    ap.add_argument("--splits", nargs="+", default=["train", "test", "unlabeled"])
    ap.add_argument("--out", default="features")
    args = ap.parse_args()

    torch.manual_seed(0)  # makes convnext_random weights reproducible
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    data = load_stl10()
    for b in args.backbones:
        encode, transform = get_backbone(b, device)
        for s in args.splits:
            path = f"{args.out}/{b}_{s}.npy"
            if os.path.exists(path):
                print("skip", path); continue
            print(b, s)
            np.save(path, extract(data[s], encode, transform, device))
