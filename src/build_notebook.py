"""Builds notebooks/fashion_cnn_classifier.ipynb (then executed with nbconvert)."""
import nbformat as nbf
from pathlib import Path

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# 👕 Fashion Product Image Classifier: Python + Deep Learning (CNN)
**Project 6 of 10 · Data Analytics Portfolio**

**Business goal:** an online fashion marketplace receives thousands of new product photos a day, and sellers often pick the wrong category. We build a **Convolutional Neural Network** that tags each image automatically, and decide **when the model is confident enough to tag without human review**.

**Dataset:** [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) by Zalando Research (MIT licence). It has 70,000 real product images (28×28 grayscale) in 10 categories: 60,000 for training and 10,000 for testing. This is a real dataset, also available on Kaggle as *"Fashion MNIST"*.

| Step | What we do |
|---|---|
| 1-2 | Load and explore the images |
| 3 | Preprocess: scale pixels, stratified validation split |
| 4 | Build 3 models: dense ANN → simple CNN → improved CNN (BatchNorm, Dropout, augmentation) |
| 5 | Train with EarlyStopping + ReduceLROnPlateau |
| 6 | Evaluate on 10,000 unseen test images: accuracy, confusion matrix, errors |
| 7 | Confidence threshold → how much can be auto-tagged safely |
| 8 | Grad-CAM: *where* does the CNN look? |

**Framework:** TensorFlow / Keras 3
""")

code("""
import os, sys, json, time
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from pathlib import Path
import tensorflow as tf, keras
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

BASE = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(BASE / "src"))
from fashion import load_fashion_mnist, prepare, train_val_split, build_ann, build_cnn_simple, build_cnn_improved, CLASSES, SEED

IMG, MODELS = BASE / "images", BASE / "models"; IMG.mkdir(exist_ok=True)
keras.utils.set_random_seed(SEED)
sns.set_theme(style="whitegrid")
PLUM, MINT, AMBER, INK, GREY = "#5B2A86", "#3BB273", "#F2A541", "#22223B", "#A5A5B5"
def save(fig, name):
    fig.tight_layout(); fig.savefig(IMG / f"{name}.png", dpi=150); plt.show()
print("TensorFlow", tf.__version__, "| Keras", keras.__version__, "| GPU:", tf.config.list_physical_devices("GPU") or "none (CPU)")
""")

md("## 1. Load the data")
code("""
(X_train_raw, y_train_raw), (X_test_raw, y_test) = load_fashion_mnist()
print("Train:", X_train_raw.shape, "Test:", X_test_raw.shape, "| pixel range:", X_train_raw.min(), "-", X_train_raw.max())
counts = pd.Series(y_train_raw).map(dict(enumerate(CLASSES))).value_counts().reindex(CLASSES)
counts.to_frame("train_images").T
""")
md("The classes are **perfectly balanced** (6,000 each), so accuracy is a fair headline metric and we don't need class weights.")

md("## 2. Explore the images")
code("""
fig, axes = plt.subplots(10, 8, figsize=(8, 10.5))
for c in range(10):
    idx = np.where(y_train_raw == c)[0][:8]
    for j, i in enumerate(idx):
        ax = axes[c, j]; ax.imshow(X_train_raw[i], cmap="gray_r"); ax.set_xticks([]); ax.set_yticks([])
        if j == 0: ax.set_ylabel(CLASSES[c], rotation=0, ha="right", va="center", fontsize=9)
fig.suptitle("8 examples per class", fontweight="bold", x=0.02, ha="left")
save(fig, "01_sample_grid")
""")
code("""
fig, axes = plt.subplots(1, 10, figsize=(14, 2))
for c, ax in enumerate(axes):
    ax.imshow(X_train_raw[y_train_raw == c].mean(0), cmap="magma"); ax.set_title(CLASSES[c], fontsize=9); ax.axis("off")
fig.suptitle("Average image per class: shirts, T-shirts, pullovers and coats look very alike", fontweight="bold", x=0.01, ha="left")
save(fig, "02_mean_images")
""")
md("The average images already hint at the hard part: **Shirt, T-shirt/top, Pullover and Coat** share almost the same silhouette. Footwear and bags are very distinct.")

md("## 3. Preprocessing")
code("""
X_all = prepare(X_train_raw)                         # scale to [0,1], add channel axis -> (n, 28, 28, 1)
X_tr, y_tr, X_val, y_val = train_val_split(X_all, y_train_raw, val_frac=0.1)
X_test = prepare(X_test_raw)
print(f"train {X_tr.shape} | validation {X_val.shape} | test {X_test.shape}")
print("Validation class shares:", np.bincount(y_val) / len(y_val))
""")
md("""
* **Scaling to [0, 1]** keeps gradients well-behaved.
* **Stratified 10% validation split**: used for early stopping and learning-rate decisions. The **test set is touched only once**, at the end.
* **Augmentation** (random shifts up to 8% and horizontal flips) is built *into* the improved model as layers, so it runs only during training.
""")

md("## 4. Three architectures")
code("""
models_def = {"ann": build_ann(), "cnn_simple": build_cnn_simple(), "cnn_improved": build_cnn_improved()}
for name, m in models_def.items():
    print(f"{m.name:14s} parameters: {m.count_params():>9,}")
models_def["cnn_improved"].summary()
""")
md("""
| Model | Idea |
|---|---|
| **ANN baseline** | Flattens the image to 784 numbers, so it **loses spatial structure** |
| **Simple CNN** | Convolutions learn local patterns (edges, collars, laces) that are shared across the image |
| **Improved CNN** | Two VGG-style conv blocks, **BatchNorm** (stable training), **Dropout** (less overfitting), **augmentation** (robust to shifted or flipped photos) |
""")

md("""
## 5. Training
Training on a 2-core CPU takes about 18 minutes in total, so models trained by `src/train.py` are **loaded if they already exist**. Set `RETRAIN = True` to train from scratch with the exact same code (on Google Colab with a GPU it takes about 2 minutes).
""")
code("""
RETRAIN = False
CONFIG = {"ann": 25, "cnn_simple": 10, "cnn_improved": 14}   # max epochs (EarlyStopping usually stops sooner)
models, histories = {}, {}
for name, max_epochs in CONFIG.items():
    path = MODELS / f"{name}.keras"
    if RETRAIN or not path.exists():
        m = models_def[name]
        m.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        cbs = [keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True),
               keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5)]
        t = time.time()
        h = m.fit(X_tr, y_tr, validation_data=(X_val, y_val), epochs=max_epochs, batch_size=128, callbacks=cbs, verbose=2)
        hist = {k: [float(v) for v in vals] for k, vals in h.history.items()}
        hist["train_seconds"] = time.time() - t; hist["params"] = int(m.count_params())
        m.save(path); json.dump(hist, open(MODELS / f"{name}_history.json", "w"), indent=1)
    models[name] = keras.models.load_model(path)
    histories[name] = json.load(open(MODELS / f"{name}_history.json"))
    hh = histories[name]
    print(f"{name:13s} epochs={len(hh['loss']):2d}  best val_acc={max(hh['val_accuracy']):.4f}  train time={hh['train_seconds']/60:.1f} min")
""")
code("""
fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for ax, (name, col) in zip(axes, [("ann", GREY), ("cnn_simple", AMBER), ("cnn_improved", PLUM)]):
    h = histories[name]; ep = range(1, len(h["loss"]) + 1)
    ax.plot(ep, h["accuracy"], color=col, lw=2, label="train"); ax.plot(ep, h["val_accuracy"], color=col, lw=2, ls="--", label="validation")
    ax.set_title(models[name].name, loc="left", fontweight="bold"); ax.set_xlabel("epoch"); ax.legend()
    gap = h["accuracy"][-1] - h["val_accuracy"][-1]
    ax.text(0.98, 0.05, f"final train-val gap: {gap:+.3f}", transform=ax.transAxes, ha="right", fontsize=9)
axes[0].set_ylabel("accuracy"); axes[0].set_ylim(0.80, 1.0)
save(fig, "03_training_curves")
""")
md("""
**Reading the curves:** the simple CNN's training accuracy pulls ahead of validation, which is **overfitting**. The improved CNN's validation accuracy stays at or above training accuracy, because Dropout and augmentation make training harder than validation. That's the regularisation doing its job.
""")

md("## 6. Test-set evaluation (10,000 unseen images)")
code("""
rows, probs = [], {}
for name, m in models.items():
    t = time.time(); p = m.predict(X_test, batch_size=512, verbose=0); dt = time.time() - t
    probs[name] = p
    rows.append([m.name, histories[name]["params"], accuracy_score(y_test, p.argmax(1)), histories[name]["train_seconds"] / 60, dt / len(X_test) * 1000])
comp = pd.DataFrame(rows, columns=["model", "parameters", "test_accuracy", "train_minutes_cpu", "ms_per_image"])
comp["errors_per_1000"] = ((1 - comp.test_accuracy) * 1000).round(0)
comp.round(4)
""")
code("""
fig, ax = plt.subplots(figsize=(8, 3.6))
b = ax.barh(comp.model, comp.test_accuracy * 100, color=[GREY, AMBER, PLUM]); ax.bar_label(b, fmt="%.2f%%", padding=4)
ax.set_xlim(80, 100); ax.invert_yaxis(); ax.set_xlabel("Test accuracy (%)")
ax.set_title("Each architecture step cuts the errors", loc="left", fontweight="bold")
save(fig, "04_model_comparison")
best = "cnn_improved"; P = probs[best]; pred = P.argmax(1); conf = P.max(1)
""")
code("""
print(classification_report(y_test, pred, target_names=CLASSES, digits=3))
rep = pd.DataFrame(classification_report(y_test, pred, target_names=CLASSES, output_dict=True)).T.iloc[:10]
""")
code("""
cm = confusion_matrix(y_test, pred)
fig, ax = plt.subplots(figsize=(8.5, 7))
sns.heatmap(cm, annot=True, fmt="d", cmap="Purples", xticklabels=CLASSES, yticklabels=CLASSES, cbar=False, ax=ax, annot_kws={"size": 9})
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); plt.xticks(rotation=40, ha="right")
ax.set_title("Confusion matrix: improved CNN", loc="left", fontweight="bold")
save(fig, "05_confusion_matrix")

off = cm.copy(); np.fill_diagonal(off, 0)
pairs = sorted([(off[i, j], CLASSES[i], CLASSES[j]) for i in range(10) for j in range(10) if off[i, j] > 0], reverse=True)[:6]
pd.DataFrame(pairs, columns=["count", "actual", "predicted_as"])
""")
code("""
wrong = np.where(pred != y_test)[0]
pick = wrong[np.argsort(-conf[wrong])][:16]   # the most *confident* mistakes
fig, axes = plt.subplots(2, 8, figsize=(13, 4.2))
for ax, i in zip(axes.ravel(), pick):
    ax.imshow(X_test_raw[i], cmap="gray_r"); ax.axis("off")
    ax.set_title(f"true: {CLASSES[y_test[i]]}\\npred: {CLASSES[pred[i]]} ({conf[i]:.0%})", fontsize=7.5, color="#B00020")
fig.suptitle("Most confident mistakes: many are ambiguous even for humans", fontweight="bold", x=0.01, ha="left")
save(fig, "06_confident_mistakes")
""")

md("## 7. Business decision: when can we auto-tag without a human?")
code("""
thresholds = np.round(np.arange(0.50, 1.0, 0.01), 2)
cov = np.array([(conf >= t).mean() for t in thresholds])
acc = np.array([(pred[conf >= t] == y_test[conf >= t]).mean() for t in thresholds])
curve = pd.DataFrame({"threshold": thresholds, "auto_tag_share": cov, "accuracy_on_auto_tagged": acc})
target = 0.99
op = curve[curve.accuracy_on_auto_tagged >= target].iloc[0]

fig, ax = plt.subplots(figsize=(8.5, 4.2))
ax.plot(curve.threshold, curve.auto_tag_share * 100, color=PLUM, lw=2.5, label="% of images auto-tagged")
ax.plot(curve.threshold, curve.accuracy_on_auto_tagged * 100, color=MINT, lw=2.5, label="accuracy on auto-tagged images")
ax.axvline(op.threshold, color=AMBER, ls="--"); ax.text(op.threshold - 0.01, 72, f"threshold {op.threshold:.2f}\\n→ {op.auto_tag_share:.0%} auto-tagged\\nat {op.accuracy_on_auto_tagged:.1%} accuracy", fontsize=9, ha="right")
ax.set_ylim(60, 101); ax.set_xlabel("Confidence threshold"); ax.set_ylabel("%"); ax.legend(loc="lower left")
ax.set_title("Accuracy vs automation trade-off", loc="left", fontweight="bold")
save(fig, "07_confidence_threshold")
print(f"At confidence >= {op.threshold:.2f}: {op.auto_tag_share:.1%} of images are auto-tagged with {op.accuracy_on_auto_tagged:.2%} accuracy; "
      f"the remaining {1 - op.auto_tag_share:.1%} go to human review.")
""")
md("""
Instead of accepting 7% errors on everything, the marketplace can **auto-tag only the confident predictions at 99% accuracy** and send the uncertain rest (mostly shirts and tops) to a human reviewer. The model takes care of the easy majority, and people handle the hard cases.
""")

md("## 8. Explainability: Grad-CAM")
code("""
best_model = models[best]
grad_model = keras.Model(best_model.inputs, [best_model.get_layer("block2_conv2").output, best_model.output])

def grad_cam(img):
    x = tf.convert_to_tensor(img[None], dtype=tf.float32)
    with tf.GradientTape() as tape:
        feats, out = grad_model(x, training=False)
        cls = tf.argmax(out[0]); score = out[:, cls]
    grads = tape.gradient(score, feats)
    w = tf.reduce_mean(grads, axis=(1, 2))                       # importance of each feature map
    cam = tf.nn.relu(tf.reduce_sum(feats * w[:, None, None, :], axis=-1))[0].numpy()
    cam = tf.image.resize(cam[..., None], (28, 28)).numpy()[..., 0]
    return cam / (cam.max() + 1e-8), int(cls)

show = [np.where((y_test == c) & (pred == c))[0][0] for c in [0, 1, 3, 5, 6, 7, 8, 9]]
fig, axes = plt.subplots(2, 8, figsize=(13, 3.8))
for j, i in enumerate(show):
    cam, c = grad_cam(X_test[i])
    axes[0, j].imshow(X_test_raw[i], cmap="gray_r"); axes[0, j].set_title(CLASSES[c], fontsize=9); axes[0, j].axis("off")
    axes[1, j].imshow(X_test_raw[i], cmap="gray"); axes[1, j].imshow(cam, cmap="jet", alpha=0.5); axes[1, j].axis("off")
fig.suptitle("Grad-CAM: which regions drove each prediction (red = most important)", fontweight="bold", x=0.01, ha="left")
save(fig, "08_gradcam")
""")

md("## 9. Save results")
code("""
results = {
    "comparison": comp.round(4).to_dict("records"),
    "per_class": rep[["precision", "recall", "f1-score"]].round(3).to_dict("index"),
    "top_confusions": [{"count": int(c), "actual": a, "predicted_as": p} for c, a, p in pairs],
    "threshold": {"t": float(op.threshold), "coverage": float(op.auto_tag_share), "accuracy": float(op.accuracy_on_auto_tagged)},
    "best_test_accuracy": float(accuracy_score(y_test, pred)),
    "epochs": {k: len(v["loss"]) for k, v in histories.items()},
    "best_val": {k: max(v["val_accuracy"]) for k, v in histories.items()},
    "final_gap": {k: v["accuracy"][-1] - v["val_accuracy"][-1] for k, v in histories.items()},
}
json.dump(results, open(BASE / "data/key_results.json", "w"), indent=1, default=float)
c = comp.set_index("model").test_accuracy
print(f"ANN {c.iloc[0]:.2%} → simple CNN {c.iloc[1]:.2%} → improved CNN {c.iloc[2]:.2%}")
print(f"Errors cut by {1 - (1 - c.iloc[2]) / (1 - c.iloc[0]):.0%} vs the dense network")
""")

nb = nbf.v4.new_notebook(); nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
Path(__file__).resolve().parents[1].joinpath("notebooks/fashion_cnn_classifier.ipynb").write_text(nbf.writes(nb))
print("notebook written")
