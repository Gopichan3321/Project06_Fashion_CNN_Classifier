"""
train.py - trains the three models and saves them with their training history.

  python src/train.py            # all three models
  python src/train.py cnn_improved

CPU timings on a 2-core machine: ANN ~1 min, simple CNN ~2 min, improved CNN ~16 min.
With a GPU (Google Colab) the whole run takes about 2 minutes.
"""
import json, os, sys, time
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import keras
from fashion import load_fashion_mnist, prepare, train_val_split, build_ann, build_cnn_simple, build_cnn_improved, MODELS, SEED

keras.utils.set_random_seed(SEED)
MODELS.mkdir(exist_ok=True)
(Xtr, ytr), _ = load_fashion_mnist()
Xtr, ytr, Xval, yval = train_val_split(prepare(Xtr), ytr)

CONFIG = {  # name: (builder, max_epochs, learning rate)
    "ann": (build_ann, 25, 1e-3),
    "cnn_simple": (build_cnn_simple, 10, 1e-3),
    "cnn_improved": (build_cnn_improved, 14, 1e-3),
}
todo = sys.argv[1:] or list(CONFIG)
for name in todo:
    build, epochs, lr = CONFIG[name]
    model = build()
    model.compile(optimizer=keras.optimizers.Adam(lr), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    cbs = [keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True),
           keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5)]
    t = time.time()
    h = model.fit(Xtr, ytr, validation_data=(Xval, yval), epochs=epochs, batch_size=128, callbacks=cbs, verbose=2)
    secs = time.time() - t
    model.save(MODELS / f"{name}.keras")
    hist = {k: [float(v) for v in vals] for k, vals in h.history.items()}
    hist["train_seconds"] = secs; hist["params"] = int(model.count_params())
    json.dump(hist, open(MODELS / f"{name}_history.json", "w"), indent=1)
    print(f"== {name}: best val_acc {max(hist['val_accuracy']):.4f} in {len(hist['loss'])} epochs, {secs/60:.1f} min", flush=True)
