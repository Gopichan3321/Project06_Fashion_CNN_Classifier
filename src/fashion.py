"""
fashion.py - shared helpers: data loading and the three model architectures.
Used by train.py, the notebook and predict.py.
"""
import gzip
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
MODELS = ROOT / "models"
CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
SEED = 42


def _read(path, offset):
    with gzip.open(path) as f:
        return np.frombuffer(f.read(), np.uint8, offset=offset)


def load_fashion_mnist():
    """Returns (X_train, y_train), (X_test, y_test) as uint8 arrays, images 28x28."""
    Xtr = _read(RAW / "train-images-idx3-ubyte.gz", 16).reshape(-1, 28, 28)
    ytr = _read(RAW / "train-labels-idx1-ubyte.gz", 8)
    Xte = _read(RAW / "t10k-images-idx3-ubyte.gz", 16).reshape(-1, 28, 28)
    yte = _read(RAW / "t10k-labels-idx1-ubyte.gz", 8)
    return (Xtr, ytr), (Xte, yte)


def prepare(X):
    """uint8 (n,28,28) -> float32 (n,28,28,1) in [0,1]."""
    return (X.astype("float32") / 255.0)[..., None]


def train_val_split(X, y, val_frac=0.1, seed=SEED):
    """Stratified split so every class keeps the same share in validation."""
    rng = np.random.default_rng(seed)
    val_idx = np.concatenate([rng.choice(np.where(y == c)[0], int(np.sum(y == c) * val_frac), replace=False) for c in np.unique(y)])
    mask = np.zeros(len(y), bool); mask[val_idx] = True
    return X[~mask], y[~mask], X[mask], y[mask]


def build_ann():
    import keras
    from keras import layers
    return keras.Sequential([
        layers.Input((28, 28, 1)), layers.Flatten(),
        layers.Dense(256, activation="relu"), layers.Dropout(0.3),
        layers.Dense(128, activation="relu"), layers.Dropout(0.3),
        layers.Dense(10, activation="softmax"),
    ], name="ANN_baseline")


def build_cnn_simple():
    import keras
    from keras import layers
    return keras.Sequential([
        layers.Input((28, 28, 1)),
        layers.Conv2D(32, 3, activation="relu", padding="same"), layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu", padding="same"), layers.MaxPooling2D(),
        layers.Flatten(), layers.Dense(128, activation="relu"),
        layers.Dense(10, activation="softmax"),
    ], name="CNN_simple")


def build_cnn_improved():
    """Two VGG-style blocks + BatchNorm + Dropout + on-the-fly augmentation."""
    import keras
    from keras import layers
    def block(x, f, name):
        x = layers.Conv2D(f, 3, padding="same", use_bias=False, name=f"{name}_conv1")(x)
        x = layers.BatchNormalization(name=f"{name}_bn")(x)
        x = layers.ReLU(name=f"{name}_relu1")(x)
        x = layers.Conv2D(f, 3, padding="same", activation="relu", name=f"{name}_conv2")(x)
        x = layers.MaxPooling2D(name=f"{name}_pool")(x)
        return layers.Dropout(0.25, name=f"{name}_drop")(x)
    inp = layers.Input((28, 28, 1), name="image")
    x = layers.RandomTranslation(0.08, 0.08, seed=SEED, name="aug_shift")(inp)
    x = layers.RandomFlip("horizontal", seed=SEED, name="aug_flip")(x)
    x = block(x, 32, "block1")
    x = block(x, 64, "block2")
    x = layers.Flatten(name="flatten")(x)
    x = layers.Dense(128, activation="relu", name="dense")(x)
    x = layers.Dropout(0.4, name="dense_drop")(x)
    out = layers.Dense(10, activation="softmax", name="class_probs")(x)
    return keras.Model(inp, out, name="CNN_improved")
