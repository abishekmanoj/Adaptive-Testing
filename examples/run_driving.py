"""
run_driving.py
--------------
Reproduce the Driving (Udacity) results from Table 4 of Yan et al. (2020).

The script requires the Udacity self-driving car challenge dataset.
See README for download instructions.

Usage
-----
    python examples/run_driving.py \
        --model rambo \
        --data_dir ./data/driving \
        --delta 0.05 \
        --candidate_size 10 \
        --executed_size 10

Dataset layout expected
-----------------------
    data/driving/
        Ch2_001/
            center/
                *.jpg
            labels.csv     (columns: filename, angle)
"""

from __future__ import annotations

import argparse
import glob
import os
import random
import sys
import csv

import cv2
import numpy as np
import tensorflow as tf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.distance import FeatureExtractor
from src.image_transforms import ImageTransformer
from src.metamorphic import DrivingOracle
from src.artdl import ARTDL, RandomTesting
from src.evaluate import Evaluator


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

def load_driving_data(
    data_dir: str,
    max_images: int = 200,
) -> tuple[np.ndarray, np.ndarray]:
    """Load driving images and steering angles.

    Parameters
    ----------
    data_dir : str
        Root of the Udacity Ch2 dataset.
    max_images : int
        Limit for tractability during evaluation.

    Returns
    -------
    images : np.ndarray  (N, H, W, 3) uint8
    angles : np.ndarray  (N,) float32
    """
    img_paths = sorted(
        glob.glob(os.path.join(data_dir, "**", "*.jpg"), recursive=True)
    )[:max_images]

    if not img_paths:
        raise FileNotFoundError(
            f"No JPEG images found in {data_dir}.\n"
            "Download the Udacity Challenge 2 dataset from:\n"
            "  https://github.com/udacity/self-driving-car/tree/master"
            "/challenges/challenge-2"
        )

    images = []
    for p in img_paths:
        img = cv2.imread(p)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (200, 66))  # NVIDIA input size
        images.append(img)

    images = np.stack(images)   # (N, 66, 200, 3)
    angles = np.zeros(len(images), dtype=np.float32)  # placeholder; load from CSV

    # Try to load angles from labels.csv
    label_csv = os.path.join(data_dir, "labels.csv")
    if os.path.exists(label_csv):
        name_to_angle: dict[str, float] = {}
        with open(label_csv, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                name_to_angle[os.path.basename(row["filename"])] = float(row["angle"])
        for i, p in enumerate(img_paths):
            angles[i] = name_to_angle.get(os.path.basename(p), 0.0)

    return images, angles


# ---------------------------------------------------------------------------
# Stub models (replace with real Rambo / Autumn weights)
# ---------------------------------------------------------------------------

def build_rambo_stub(input_shape=(66, 200, 3)) -> tf.keras.Model:
    """Minimal NVIDIA-style steering model (stub for demonstration)."""
    inp = tf.keras.Input(shape=input_shape)
    x = tf.keras.layers.Lambda(lambda z: z / 127.5 - 1.0)(inp)
    x = tf.keras.layers.Conv2D(24, 5, strides=2, activation="elu")(x)
    x = tf.keras.layers.Conv2D(36, 5, strides=2, activation="elu")(x)
    x = tf.keras.layers.Conv2D(48, 5, strides=2, activation="elu")(x)
    x = tf.keras.layers.Conv2D(64, 3, activation="elu")(x)
    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(100, activation="elu")(x)
    x = tf.keras.layers.Dense(50,  activation="elu")(x)
    x = tf.keras.layers.Dense(10,  activation="elu")(x)
    out = tf.keras.layers.Dense(1)(x)
    return tf.keras.Model(inp, out, name="rambo_stub")


def build_autumn_stub(input_shape=(66, 200, 3)) -> tf.keras.Model:
    """Simplified Autumn-style steering model (stub for demonstration)."""
    inp = tf.keras.Input(shape=input_shape)
    x = tf.keras.layers.Conv2D(16, 5, strides=2, activation="relu", padding="same")(inp)
    x = tf.keras.layers.Conv2D(32, 5, strides=2, activation="relu", padding="same")(x)
    x = tf.keras.layers.Conv2D(64, 3, activation="relu", padding="same")(x)
    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Dense(512, activation="relu")(x)
    x = tf.keras.layers.Dense(64,  activation="relu")(x)
    out = tf.keras.layers.Dense(1)(x)
    return tf.keras.Model(inp, out, name="autumn_stub")


def load_model(name: str, weights_path: str | None = None) -> tf.keras.Model:
    builders = {"rambo": build_rambo_stub, "autumn": build_autumn_stub}
    if name not in builders:
        raise ValueError(f"Unknown model {name!r}. Choose from {list(builders)}")
    model = builders[name]()
    if weights_path and os.path.exists(weights_path):
        print(f"Loading weights from {weights_path}")
        model.load_weights(weights_path)
    else:
        print(
            f"[WARNING] No pretrained weights found for {name}. "
            "Using random initialisation — results will not match the paper.\n"
            "Download the Udacity community models from:\n"
            "  https://github.com/udacity/self-driving-car/tree/master"
            "/steering-models/community-models/"
        )
    return model


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="ARTDL on Udacity Driving")
    parser.add_argument("--model", choices=["rambo", "autumn"], default="rambo")
    parser.add_argument("--data_dir", default="./data/driving")
    parser.add_argument("--weights", default=None,
                        help="Path to pretrained .weights.h5 file")
    parser.add_argument("--delta", type=float, default=0.05,
                        help="Metamorphic tolerance δ for steering angle")
    parser.add_argument("--max_images", type=int, default=200)
    parser.add_argument("--candidate_size", type=int, default=10)
    parser.add_argument("--executed_size", type=int, default=10)
    parser.add_argument("--min_trials", type=int, default=30)
    parser.add_argument("--max_trials", type=int, default=300)
    parser.add_argument("--layer", default="conv3_2",
                        choices=["conv3_2", "conv4_2"])
    parser.add_argument("--save_dir", default="./results")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Data
    # ------------------------------------------------------------------
    print(f"Loading driving data from {args.data_dir} …")
    try:
        images, angles = load_driving_data(args.data_dir, args.max_images)
    except FileNotFoundError as e:
        print(e)
        sys.exit(1)
    print(f"Loaded {len(images)} images")

    # ------------------------------------------------------------------
    # 2. Model
    # ------------------------------------------------------------------
    model = load_model(args.model, args.weights)

    # ------------------------------------------------------------------
    # 3. Input domain
    # ------------------------------------------------------------------
    print("Building input domain …")
    transformer = ImageTransformer()
    domain_all = transformer.build_input_domain(images, mode="all")
    print(f"Domain size: {len(domain_all)}")

    # ------------------------------------------------------------------
    # 4. Components
    # ------------------------------------------------------------------
    extractor = FeatureExtractor(layer_name=args.layer)
    oracle = DrivingOracle(model=model, delta=args.delta)

    artdl_tester = ARTDL(
        extractor=extractor,
        oracle=oracle,
        candidate_size=args.candidate_size,
        executed_size=args.executed_size,
    )
    rt_tester = RandomTesting(oracle=oracle)

    evaluator = Evaluator(
        artdl_tester=artdl_tester,
        rt_tester=rt_tester,
        domain_factory=lambda: list(domain_all),
        max_trials=args.max_trials,
        min_trials=args.min_trials,
    )

    # ------------------------------------------------------------------
    # 5. Evaluate
    # ------------------------------------------------------------------
    print("\n=== Starting evaluation ===")
    result = evaluator.compare(verbose=True)
    print("\n=== Results ===")
    print(result)

    # ------------------------------------------------------------------
    # 6. Save plots
    # ------------------------------------------------------------------
    plot_path = os.path.join(
        args.save_dir, f"fmeasure_{args.model}_{args.layer}.png"
    )
    Evaluator.plot_comparison(
        result,
        title=f"ARTDL vs RT — {args.model.upper()} on Udacity Driving",
        save_path=plot_path,
        show=False,
    )
    print(f"Plot saved to {plot_path}")


if __name__ == "__main__":
    main()
