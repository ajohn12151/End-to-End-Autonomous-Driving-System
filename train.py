# train.py
# Keras 3 + TensorFlow 2.17 compatible (NO `tensorflow.keras` imports, NO imgaug)
# Trains an NVIDIA-style behavioral cloning model on Udacity-sim style "track" data.

import os
import glob
import ntpath
import argparse
import random

import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

import tensorflow as tf
from tensorflow import keras


# ----------------------------
# Utils
# ----------------------------
def find_first(pattern: str) -> str:
    hits = glob.glob(pattern, recursive=True)
    if not hits:
        raise FileNotFoundError(f"Could not find: {pattern}")
    return hits[0]


def path_leaf(path: str) -> str:
    head, tail = ntpath.split(str(path))
    return tail


def read_rgb(path: str) -> np.ndarray:
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# ----------------------------
# Dataset loading
# ----------------------------
def load_driving_log(data_dir: str) -> tuple[pd.DataFrame, str]:
    """
    Returns: (dataframe, img_dir)
    Expects:
      - driving_log.csv somewhere under data_dir
      - IMG folder somewhere under data_dir
    """
    driving_log_path = find_first(os.path.join(data_dir, "**", "driving_log.csv"))
    img_dir = find_first(os.path.join(data_dir, "**", "IMG"))

    cols = ["center", "left", "right", "steering", "throttle", "brake", "speed"]
    df = pd.read_csv(driving_log_path, header=None, names=cols)

    # If the first row is a header string row, drop it
    if len(df) > 0 and isinstance(df.iloc[0]["steering"], str):
        df = df.iloc[1:].reset_index(drop=True)

    # Keep only filenames, convert steering to float
    # for c in ["center", "left", "right"]:
    #     df[c] = df[c].apply(path_leaf)

    df["steering"] = df["steering"].astype(float)

    return df, img_dir


def build_image_paths_and_steering(
    df: pd.DataFrame,
    img_dir: str,
    correction: float = 0.15,
    debug_misses: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Expands dataset: center + left + right images with steering correction.
    Robustly resolves CSV image references to actual files in img_dir.

    Handles:
      - CSV with absolute paths or relative paths
      - "IMG/..." or "img\\..." prefixes
      - Extra whitespace
      - Case differences (Windows is case-insensitive but we normalize anyway)
      - Extension mismatches (.jpg vs .png)
    """

    # 1) Build an index of ALL image files under img_dir (fast lookups)
    # Map: lowercase basename -> full path
    img_index: dict[str, str] = {}
    # Also map: lowercase stem (no extension) -> full path (to recover when ext differs)
    stem_index: dict[str, str] = {}

    for root, _, files in os.walk(img_dir):
        for f in files:
            lf = f.lower()
            full = os.path.join(root, f)
            img_index[lf] = full
            stem, _ext = os.path.splitext(lf)
            # Keep first occurrence
            if stem not in stem_index:
                stem_index[stem] = full

    if not img_index:
        print(f"WARNING: No files found under IMG dir: {img_dir}")
        return np.asarray([]), np.asarray([])

    def normalize_csv_ref(x: str) -> str:
        s = str(x).strip().replace("\\", "/")
        # strip common prefixes
        if "img/" in s.lower():
            # keep only after the last img/ occurrence (handles absolute paths containing IMG)
            pos = s.lower().rfind("img/")
            s = s[pos + 4 :]
        return ntpath.basename(s).strip()

    def resolve_one(x: str) -> str | None:
        name = normalize_csv_ref(x)
        lname = name.lower()

        # A) Exact basename match
        if lname in img_index:
            return img_index[lname]

        # B) Try stem match (extension mismatch)
        stem, _ext = os.path.splitext(lname)
        if stem in stem_index:
            return stem_index[stem]

        # C) Try removing spaces in filename (rare but happens)
        lname2 = lname.replace(" ", "")
        if lname2 in img_index:
            return img_index[lname2]
        stem2, _ = os.path.splitext(lname2)
        if stem2 in stem_index:
            return stem_index[stem2]

        return None

    paths: list[str] = []
    steer: list[float] = []

    missing_rows = 0
    miss_examples = []

    for i in range(len(df)):
        row = df.iloc[i]
        s = float(row["steering"])

        c = resolve_one(row["center"])
        l = resolve_one(row["left"])
        r = resolve_one(row["right"])

        # If any of the three are missing, skip row (keeps corrections consistent)
        if c is None or l is None or r is None:
            missing_rows += 1
            if len(miss_examples) < debug_misses:
                miss_examples.append(
                    (
                        str(row["center"]),
                        str(row["left"]),
                        str(row["right"]),
                        c, l, r,
                    )
                )
            continue

        paths.extend([c, l, r])
        steer.extend([s, s + correction, s - correction])

    if missing_rows > 0:
        print(f"Skipped {missing_rows} rows because images were missing/unresolvable.")
        if miss_examples:
            print("First few missing examples (CSV value -> resolved path):")
            for (cc, ll, rr, rc, rl, rr2) in miss_examples:
                print("  center:", cc, "=>", rc)
                print("  left:  ", ll, "=>", rl)
                print("  right: ", rr, "=>", rr2)
                print("  ---")

    paths_np = np.asarray(paths, dtype=object)
    steer_np = np.asarray(steer, dtype=np.float32)
    return paths_np, steer_np



def balance_steering(
    df: pd.DataFrame,
    num_bins: int = 25,
    samples_per_bin: int = 400,
    seed: int = 0,
) -> pd.DataFrame:
    """
    Downsamples bins to reduce straight-driving dominance.
    """
    rng = np.random.default_rng(seed)
    steering = df["steering"].to_numpy()
    hist, bins = np.histogram(steering, num_bins)

    remove_idx = []
    for j in range(num_bins):
        idx = np.where((steering >= bins[j]) & (steering <= bins[j + 1]))[0]
        if len(idx) > samples_per_bin:
            rng.shuffle(idx)
            remove_idx.extend(idx[samples_per_bin:].tolist())

    df2 = df.drop(index=remove_idx).reset_index(drop=True)
    return df2


# ----------------------------
# Augmentations (NumPy/OpenCV only)
# ----------------------------
def pan(image: np.ndarray, limit: float = 0.1) -> np.ndarray:
    h, w = image.shape[:2]
    tx = np.random.uniform(-limit, limit) * w
    ty = np.random.uniform(-limit, limit) * h
    M = np.float32([[1, 0, tx], [0, 1, ty]])
    return cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)


def zoom(image: np.ndarray, scale_range=(1.0, 1.3)) -> np.ndarray:
    h, w = image.shape[:2]
    scale = np.random.uniform(scale_range[0], scale_range[1])
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(resized_image := image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    x1 = max(0, (new_w - w) // 2)
    y1 = max(0, (new_h - h) // 2)
    return resized[y1 : y1 + h, x1 : x1 + w]


def random_brightness(image: np.ndarray, range_=(0.2, 1.2)) -> np.ndarray:
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV).astype(np.float32)
    factor = np.random.uniform(range_[0], range_[1])
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * factor, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)


def random_flip(image: np.ndarray, steering: float) -> tuple[np.ndarray, float]:
    image = cv2.flip(image, 1)
    return image, -steering


def random_augment(image_path: str, steering: float) -> tuple[np.ndarray, float]:
    image = read_rgb(image_path)

    if np.random.rand() < 0.5:
        image = pan(image)
    if np.random.rand() < 0.5:
        image = zoom(image)
    if np.random.rand() < 0.5:
        image = random_brightness(image)
    if np.random.rand() < 0.5:
        image, steering = random_flip(image, steering)

    return image, steering


# ----------------------------
# Preprocess
# ----------------------------
def img_preprocess(img: np.ndarray) -> np.ndarray:
    # crop (remove sky + hood)
    img = img[60:135, :, :]
    # color space
    img = cv2.cvtColor(img, cv2.COLOR_RGB2YUV)
    # blur
    img = cv2.GaussianBlur(img, (3, 3), 0)
    # resize to NVIDIA model input
    img = cv2.resize(img, (200, 66))
    # normalize
    img = img.astype(np.float32) / 255.0
    return img


# ----------------------------
# Generator
# ----------------------------
def batch_generator(image_paths: np.ndarray, steering: np.ndarray, batch_size: int, training: bool):
    n = len(image_paths)
    while True:
        batch_img = []
        batch_steer = []

        for _ in range(batch_size):
            idx = random.randint(0, n - 1)

            if training:
                img, s = random_augment(image_paths[idx], float(steering[idx]))
            else:
                img = read_rgb(image_paths[idx])
                s = float(steering[idx])

            img = img_preprocess(img)
            batch_img.append(img)
            batch_steer.append(s)

        yield np.asarray(batch_img, dtype=np.float32), np.asarray(batch_steer, dtype=np.float32)


# ----------------------------
# Model
# ----------------------------
def nvidia_model() -> keras.Model:
    model = keras.Sequential(
        [
            keras.Input(shape=(66, 200, 3)),
            keras.layers.Conv2D(24, (5, 5), strides=(2, 2), activation="elu"),
            keras.layers.Conv2D(36, (5, 5), strides=(2, 2), activation="elu"),
            keras.layers.Conv2D(48, (5, 5), strides=(2, 2), activation="elu"),
            keras.layers.Conv2D(64, (3, 3), activation="elu"),
            keras.layers.Conv2D(64, (3, 3), activation="elu"),
            keras.layers.Flatten(),
            keras.layers.Dense(100, activation="elu"),
            keras.layers.Dense(50, activation="elu"),
            keras.layers.Dense(10, activation="elu"),
            keras.layers.Dense(1),
        ]
    )
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3), loss="mse")
    return model


def save_loss_plot(history: keras.callbacks.History, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    plt.figure()
    plt.plot(history.history.get("loss", []))
    plt.plot(history.history.get("val_loss", []))
    plt.legend(["training", "validation"])
    plt.title("Loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE")
    path = os.path.join(out_dir, "loss.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved plot: {path}")


# ----------------------------
# Main
# ----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to dataset folder (e.g., track)")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--save-path", default="model.keras")
    parser.add_argument("--plot-dir", default="plots")

    # Optional knobs
    parser.add_argument("--no-balance", action="store_true", help="Disable steering balancing")
    parser.add_argument("--num-bins", type=int, default=25)
    parser.add_argument("--samples-per-bin", type=int, default=400)
    parser.add_argument("--correction", type=float, default=0.15)
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=6)
    args = parser.parse_args()

    np.random.seed(args.seed)
    random.seed(args.seed)
    tf.random.set_seed(args.seed)

    print("TensorFlow:", tf.__version__)
    print("Keras:", keras.__version__)

    df, img_dir = load_driving_log(args.data)
    print("driving_log rows:", len(df))
    print("IMG dir:", img_dir)

    if not args.no_balance:
        df = balance_steering(df, num_bins=args.num_bins, samples_per_bin=args.samples_per_bin, seed=args.seed)
        print("rows after balancing:", len(df))

    image_paths, steerings = build_image_paths_and_steering(df, img_dir, correction=args.correction)
    print("usable images:", len(image_paths))

    if len(image_paths) < 1000:
        print("WARNING: very few images found. Your CSV may reference missing files.")

    X_train, X_val, y_train, y_val = train_test_split(
        image_paths, steerings, test_size=args.val_split, random_state=args.seed
    )

    print(f"Train: {len(X_train)}  Val: {len(X_val)}")

    model = nvidia_model()
    model.summary()

    steps_per_epoch = max(1, len(X_train) // args.batch_size)
    val_steps = max(1, len(X_val) // args.batch_size)

    history = model.fit(
        batch_generator(X_train, y_train, args.batch_size, training=True),
        steps_per_epoch=steps_per_epoch,
        epochs=args.epochs,
        validation_data=batch_generator(X_val, y_val, args.batch_size, training=False),
        validation_steps=val_steps,
        verbose=1,
    )

    save_loss_plot(history, args.plot_dir)

    os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)
    model.save(args.save_path)
    print(f"Saved model: {args.save_path}")


if __name__ == "__main__":
    main()
