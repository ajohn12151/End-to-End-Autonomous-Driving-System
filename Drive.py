"""
Drive.py (modernized)

Trains an end-to-end steering-angle model (NVIDIA architecture) on Udacity-style data:
  <data_dir>/driving_log.csv
  <data_dir>/IMG/*.jpg

Example (CMD):
  python Drive.py --data track --epochs 10 --batch-size 100 --save-path model.h5 --plot-dir plots
"""

import os
import argparse
import random
import ntpath
from typing import Tuple

import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle as sk_shuffle

from imgaug import augmenters as iaa

import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Input, Conv2D, Flatten, Dense
from tensorflow.keras.optimizers import Adam


# ----------------------------
# Data loading helpers
# ----------------------------
def path_leaf(path: str) -> str:
    head, tail = ntpath.split(str(path))
    return tail


def read_driving_log(csv_path: str) -> pd.DataFrame:
    """
    Reads driving_log.csv robustly whether it has headers or not.
    Expected columns: center, left, right, steering, throttle, reverse, speed
    """
    columns = ["center", "left", "right", "steering", "throttle", "reverse", "speed"]

    # Try header mode first (some logs include a header row)
    try:
        df = pd.read_csv(csv_path)
        if all(c in df.columns for c in ["center", "left", "right", "steering"]):
            # Has header
            pass
        else:
            # No header / unexpected; re-read as headerless
            df = pd.read_csv(csv_path, names=columns, header=None)
    except Exception:
        df = pd.read_csv(csv_path, names=columns, header=None)

    # Ensure needed cols exist
    missing = [c for c in ["center", "left", "right", "steering"] if c not in df.columns]
    if missing:
        raise ValueError(f"driving_log.csv is missing columns: {missing}")

    # Clean up whitespace + keep only filename
    df["center"] = df["center"].astype(str).str.strip().apply(path_leaf)
    df["left"] = df["left"].astype(str).str.strip().apply(path_leaf)
    df["right"] = df["right"].astype(str).str.strip().apply(path_leaf)

    # Make steering numeric, drop bad rows
    df["steering"] = pd.to_numeric(df["steering"], errors="coerce")
    df = df.dropna(subset=["steering", "center", "left", "right"]).reset_index(drop=True)

    return df


def balance_steering(
    df: pd.DataFrame, num_bins: int = 25, samples_per_bin: int = 400, seed: int = 42
) -> pd.DataFrame:
    """
    Down-samples overly-common steering bins to reduce straight-driving dominance.
    """
    rng = np.random.default_rng(seed)
    hist, bins = np.histogram(df["steering"], num_bins)

    remove_idx = []
    steering_vals = df["steering"].to_numpy()

    for j in range(num_bins):
        in_bin = np.where((steering_vals >= bins[j]) & (steering_vals <= bins[j + 1]))[0]
        if len(in_bin) > samples_per_bin:
            in_bin = rng.permutation(in_bin)
            remove_idx.extend(in_bin[samples_per_bin:].tolist())

    if remove_idx:
        df = df.drop(index=remove_idx).reset_index(drop=True)

    return df


def build_image_paths_and_angles(
    data_dir: str, df: pd.DataFrame, correction: float = 0.15
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Builds arrays of image paths and steering angles using center/left/right images.
    """
    img_dir = os.path.join(data_dir, "IMG")
    if not os.path.isdir(img_dir):
        raise FileNotFoundError(f"IMG folder not found at: {img_dir}")

    image_paths = []
    steerings = []

    for _, row in df.iterrows():
        center = os.path.join(img_dir, row["center"])
        left = os.path.join(img_dir, row["left"])
        right = os.path.join(img_dir, row["right"])
        steering = float(row["steering"])

        # Add center
        image_paths.append(center)
        steerings.append(steering)

        # Add left/right with correction
        image_paths.append(left)
        steerings.append(steering + correction)

        image_paths.append(right)
        steerings.append(steering - correction)

    return np.asarray(image_paths), np.asarray(steerings, dtype=np.float32)


# ----------------------------
# Augmentation + preprocessing
# ----------------------------
AUG_PAN = iaa.Affine(translate_percent={"x": (-0.1, 0.1), "y": (-0.1, 0.1)})
AUG_ZOOM = iaa.Affine(scale=(1.0, 1.3))
AUG_BRIGHT = iaa.Multiply((0.2, 1.2))


def random_augment(image_bgr: np.ndarray, steering: float) -> Tuple[np.ndarray, float]:
    """
    Applies random augmentations to an image and adjusts steering for horizontal flip.
    Assumes input is BGR (cv2.imread).
    """
    img = image_bgr

    if np.random.rand() < 0.5:
        img = AUG_PAN.augment_image(img)
    if np.random.rand() < 0.5:
        img = AUG_ZOOM.augment_image(img)
    if np.random.rand() < 0.5:
        img = AUG_BRIGHT.augment_image(img)

    if np.random.rand() < 0.5:
        img = cv2.flip(img, 1)
        steering = -steering

    return img, steering


def preprocess_image(image_bgr: np.ndarray) -> np.ndarray:
    """
    Crops, converts color, blurs, resizes, and normalizes.
    Output shape: (66, 200, 3)
    """
    # Crop to remove sky/hood (tuned for Udacity-style images)
    img = image_bgr[60:135, :, :]

    # Convert BGR -> YUV (common for NVIDIA model)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2YUV)

    # Blur
    img = cv2.GaussianBlur(img, (3, 3), 0)

    # Resize to NVIDIA input
    img = cv2.resize(img, (200, 66), interpolation=cv2.INTER_AREA)

    # Normalize to [0,1]
    img = img.astype(np.float32) / 255.0
    return img


def batch_generator(image_paths, steerings, batch_size: int, training: bool):
    """
    Yields batches indefinitely for model.fit(...)
    """
    n = len(image_paths)
    while True:
        batch_images = []
        batch_angles = []

        for _ in range(batch_size):
            idx = random.randint(0, n - 1)
            path = image_paths[idx]
            steering = float(steerings[idx])

            img = cv2.imread(path)
            if img is None:
                # Skip unreadable images
                continue

            if training:
                img, steering = random_augment(img, steering)

            img = preprocess_image(img)
            batch_images.append(img)
            batch_angles.append(steering)

        yield np.asarray(batch_images, dtype=np.float32), np.asarray(batch_angles, dtype=np.float32)


# ----------------------------
# Model
# ----------------------------
def nvidia_model() -> tf.keras.Model:
    """
    Modern NVIDIA-style end-to-end model.
    """
    model = Sequential(
        [
            Input(shape=(66, 200, 3)),
            Conv2D(24, (5, 5), strides=(2, 2), activation="elu"),
            Conv2D(36, (5, 5), strides=(2, 2), activation="elu"),
            Conv2D(48, (5, 5), strides=(2, 2), activation="elu"),
            Conv2D(64, (3, 3), activation="elu"),
            Conv2D(64, (3, 3), activation="elu"),
            Flatten(),
            Dense(100, activation="elu"),
            Dense(50, activation="elu"),
            Dense(10, activation="elu"),
            Dense(1),
        ]
    )
    model.compile(optimizer=Adam(learning_rate=1e-3), loss="mse")
    return model


# ----------------------------
# Plotting
# ----------------------------
def save_loss_plot(history: tf.keras.callbacks.History, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "loss.png")

    plt.figure()
    plt.plot(history.history.get("loss", []))
    if "val_loss" in history.history:
        plt.plot(history.history["val_loss"])
        plt.legend(["train", "val"])
    else:
        plt.legend(["train"])
    plt.title("Loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[OK] Saved plot: {out_path}")


# ----------------------------
# Main
# ----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Dataset folder containing driving_log.csv and IMG/")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--save-path", default="model.h5")
    parser.add_argument("--plot-dir", default="plots")
    parser.add_argument("--num-bins", type=int, default=25)
    parser.add_argument("--samples-per-bin", type=int, default=400)
    parser.add_argument("--correction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data_dir = args.data
    csv_path = os.path.join(data_dir, "driving_log.csv")

    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"driving_log.csv not found at: {csv_path}")

    # Reduce noisy warnings in console if you want:
    pd.set_option("display.max_colwidth", None)

    print(f"[INFO] Loading: {csv_path}")
    df = read_driving_log(csv_path)
    print(f"[INFO] total data: {len(df)}")

    df = balance_steering(df, num_bins=args.num_bins, samples_per_bin=args.samples_per_bin, seed=args.seed)
    print(f"[INFO] remaining after balancing: {len(df)}")

    image_paths, steerings = build_image_paths_and_angles(data_dir, df, correction=args.correction)

    X_train, X_valid, y_train, y_valid = train_test_split(
        image_paths, steerings, test_size=0.2, random_state=args.seed
    )

    print(f"[INFO] Training Samples: {len(X_train)}")
    print(f"[INFO] Valid Samples: {len(X_valid)}")

    model = nvidia_model()
    model.summary()

    # Steps per epoch: tune to dataset size
    steps_per_epoch = max(1, len(X_train) // args.batch_size)
    validation_steps = max(1, len(X_valid) // args.batch_size)

    history = model.fit(
        batch_generator(X_train, y_train, args.batch_size, training=True),
        steps_per_epoch=steps_per_epoch,
        epochs=args.epochs,
        validation_data=batch_generator(X_valid, y_valid, args.batch_size, training=False),
        validation_steps=validation_steps,
        verbose=1,
    )

    # Save artifacts
    os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)
    model.save(args.save_path)
    print(f"[OK] Saved model: {args.save_path}")

    save_loss_plot(history, args.plot_dir)
    print("[DONE] Training complete.")


if __name__ == "__main__":
    main()
