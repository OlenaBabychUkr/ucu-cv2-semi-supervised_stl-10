"""E9: zero-shot CLIP -- how far do we get with NO labels at all?
Needs features/clip_{train,test}.npy (from extract_features.py) + open_clip for the text encoder.

    python zero_shot.py            # -> zero_shot.csv, zs_test_proba.npy

ЯК ПРАЦЮЄ ZERO-SHOT (для захисту):
  CLIP навчений зводити картинку і її текстовий опис в один простір так, щоб пари
  картинка-текст були близькі (контрастне навчання на ~400M пар з інтернету).
  Для класифікації ми кодуємо тексти 'a photo of a {class}' для 10 класів і для кожної
  картинки обираємо клас, чий текст найближчий (косинусна схожість). Мітки не потрібні.
  Варіант підказки (template) обираємо на VAL, а не на test.
LIMITATION: назви класів STL-10 дуже прості ('cat', 'ship') -> CLIP у вигідних умовах;
  на спеціалізованих даних (медичних тощо) zero-shot зазвичай значно гірший.
"""
import numpy as np
import pandas as pd

from stl_data import STL10_CLASSES, load_stl10, build_label_remap, get_labels, make_splits

TEMPLATES = {
    "name_only": ["{}"],
    "photo": ["a photo of a {}."],
    "ensemble": ["a photo of a {}.", "a blurry photo of a {}.", "a low resolution photo of a {}.",
                 "a photo of the {}.", "a close-up photo of a {}.", "a photo of a small {}.",
                 "a photo of a large {}.", "a cropped photo of a {}."],
}


def l2n(x):
    x = np.asarray(x, dtype=np.float32)
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)


def text_embeddings(templates, model_name="ViT-B-16", pretrained="openai"):
    """One embedding per class: mean of the normalised embeddings of all its prompts."""
    import open_clip
    import torch
    model, _, _ = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
    tok = open_clip.get_tokenizer(model_name)
    model.eval()
    out = []
    with torch.no_grad():
        for name in STL10_CLASSES:
            e = model.encode_text(tok([t.format(name) for t in templates])).float().numpy()
            out.append(l2n(l2n(e).mean(0)))
    return np.stack(out)


def zero_shot_proba(img_feats, text_feats, temperature=100.0):
    logits = temperature * l2n(img_feats) @ l2n(text_feats).T
    logits -= logits.max(1, keepdims=True)
    p = np.exp(logits)
    return p / p.sum(1, keepdims=True)


def evaluate(proba, y):
    pred = proba.argmax(1)
    row = {"acc": float((pred == y).mean())}
    for c, name in enumerate(STL10_CLASSES):
        row[f"acc_{name}"] = float((pred[y == c] == c).mean())
    return row


if __name__ == "__main__":
    data = load_stl10()
    remap = build_label_remap(data["train"])
    y_train, y_test = get_labels(data["train"], remap), get_labels(data["test"], remap)
    splits = make_splits(y_train)
    f_train = np.load("features/clip_train.npy")
    f_test = np.load("features/clip_test.npy")

    rows, probas = [], {}
    for variant, templates in TEMPLATES.items():
        T = text_embeddings(templates)
        pv = zero_shot_proba(f_train[splits["val"]], T)
        pt = zero_shot_proba(f_test, T)
        probas[variant] = pt
        rows.append({"variant": variant, "split": "val", **evaluate(pv, y_train[splits["val"]])})
        rows.append({"variant": variant, "split": "test", **evaluate(pt, y_test)})
    df = pd.DataFrame(rows)
    df.to_csv("zero_shot.csv", index=False)
    best = df[df.split == "val"].sort_values("acc").iloc[-1]["variant"]  # chosen on VAL
    np.save("zs_test_proba.npy", probas[best])
    print(df[["variant", "split", "acc"]].to_string(index=False))
    print("best on val:", best)
