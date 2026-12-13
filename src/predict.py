"""
predict.py - classify product images with the trained CNN.

  python src/predict.py path/to/photo.jpg [more images...]
  python src/predict.py --demo            # 8 random test images

Real photos are converted to the Fashion-MNIST format: grayscale, product
centred on a dark background, 28x28. Photos of a product on a white background
are inverted automatically. Predictions below the confidence threshold are
flagged for human review, matching the policy in the notebook.
"""
import json, os, sys
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
from pathlib import Path
import numpy as np
import keras
from fashion import CLASSES, MODELS, ROOT, load_fashion_mnist, prepare

MODEL = keras.models.load_model(MODELS / "cnn_improved.keras")
try:
    THRESH = json.load(open(ROOT / "data" / "key_results.json"))["threshold"]["t"]
except Exception:
    THRESH = 0.9


def load_image(path):
    from PIL import Image, ImageOps
    img = ImageOps.grayscale(Image.open(path))
    img = ImageOps.pad(img, (max(img.size),) * 2, color=255 if np.asarray(img).mean() > 127 else 0)  # square, keep aspect
    arr = np.asarray(img.resize((28, 28), Image.LANCZOS), dtype="float32")
    if arr.mean() > 127:            # white background -> invert to match training data
        arr = 255 - arr
    return arr / 255.0


def classify(batch):
    p = MODEL.predict(batch[..., None] if batch.ndim == 3 else batch, verbose=0)
    out = []
    for row in p:
        top = np.argsort(row)[::-1][:3]
        out.append({"label": CLASSES[top[0]], "confidence": float(row[top[0]]),
                    "action": "AUTO-TAG" if row[top[0]] >= THRESH else "HUMAN REVIEW",
                    "top3": [(CLASSES[i], round(float(row[i]), 3)) for i in top]})
    return out


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__); sys.exit(0)
    if sys.argv[1] == "--demo":
        _, (Xte, yte) = load_fashion_mnist()
        idx = np.random.default_rng().choice(len(yte), 8, replace=False)
        for i, r in zip(idx, classify(prepare(Xte[idx]))):
            print(f"#{i:5d}  true={CLASSES[yte[i]]:12s} pred={r['label']:12s} {r['confidence']:.1%}  {r['action']}")
    else:
        paths = sys.argv[1:]
        for pth, r in zip(paths, classify(np.stack([load_image(p) for p in paths]))):
            print(f"{Path(pth).name:30s} {r['label']:12s} {r['confidence']:.1%}  {r['action']}   top3={r['top3']}")
