"""
run_mnist.py
------------
Reproduce the MNIST results from Table 4 of Yan et al. (2020).

Usage
-----
    python examples/run_mnist.py --model lenet1 --failure_rate 7.65

The script:
1. Downloads MNIST (via tf.keras.datasets).
2. Loads or trains a LeNet-1 / LeNet-4 model.
3. Generates the input domain via image transformations on seed images.
4. Runs ARTDL and RT until the CLT stopping criterion is satisfied.
5. Prints and saves a comparison plot.
"""

from __future__ import annotations

import argparse
import os
import random
import sys

import numpy as np
import tensorflow as tf

# Make src importable when run from repo root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.distance import FeatureExtractor
from src.image_transforms import ImageTransformer
from src.metamorphic import MnistOracle
from src.artdl import ARTDL, RandomTesting
from src.evaluate import Evaluator


# ---------------------------------------------------------------------------
# Model definitions (LeNet-1 and LeNet-4)
# ---------------------------------------------------------------------------

def build_lenet1() -> tf.keras.Model:
    """LeNet-1 architecture for MNIST (LeCun et al. 1998)."""
    model = tf.keras.Sequential([
        tf.keras.layers.Conv2D(4, (5, 5), activation="tanh", input_shape=(28, 28, 1),
                               padding="same"),
        tf.keras.layers.AveragePooling2D((2, 2)),
        tf.keras.layers.Conv2D(12, (5, 5), activation="tanh"),
        tf.keras.layers.AveragePooling2D((2, 2)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(10, activation="softmax"),
    ], name="lenet1")
    model.compile(optimizer="adam",
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def build_lenet4() -> tf.keras.Model:
    """LeNet-4 architecture for MNIST (LeCun et al. 1998)."""
    model = tf.keras.Sequential([
        tf.keras.layers.Conv2D(4, (5, 5), activation="tanh", input_shape=(28, 28, 1),
                               padding="same"),
        tf.keras.layers.AveragePooling2D((2, 2)),
        tf.keras.layers.Conv2D(16, (5, 5), activation="tanh"),
        tf.keras.layers.AveragePooling2D((2, 2)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(120, activation="tanh"),
        tf.keras.layers.Dense(10, activation="softmax"),
    ], name="lenet4")
    model.compile(optimizer="adam",
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def get_or_train_model(
    name: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    weights_dir: str = "./data/weights",
    epochs: int = 5,
) -> tf.keras.Model:
    os.makedirs(weights_dir, exist_ok=True)
    path = os.path.join(weights_dir, f"{name}.weights.h5")

    model = build_lenet1() if name == "lenet1" else build_lenet4()

    if os.path.exists(path):
        print(f"Loading weights from {path}")
        model.load_weights(path)
    else:
        print(f"Training {name} for {epochs} epochs …")
        model.fit(x_train, y_train, epochs=epochs, batch_size=128, verbose=1)
        model.save_weights(path)
        print(f"Weights saved to {path}")

    return model


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="ARTDL on MNIST")
    parser.add_argument("--model", choices=["lenet1", "lenet4"], default="lenet1")
    parser.add_argument("--seed_size", type=int, default=100,
                        help="Number of MNIST test images to use as seeds")
    parser.add_argument("--candidate_size", type=int, default=10,
                        help="n — candidate set size in Algorithm 1")
    parser.add_argument("--executed_size", type=int, default=10,
                        help="m — executed set size in Algorithm 1")
    parser.add_argument("--min_trials", type=int, default=30,
                        help="Minimum repeated trials before CLT check")
    parser.add_argument("--max_trials", type=int, default=500)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--save_dir", default="./results",
                        help="Directory to save plots and results")
    parser.add_argument("--layer", default="conv3_2",
                        choices=["conv3_2", "conv4_2"],
                        help="VGGNet layer for FED computation")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Data
    # ------------------------------------------------------------------
    print("Loading MNIST …")
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train = x_train[..., np.newaxis]   # (60000, 28, 28, 1)
    x_test  = x_test[..., np.newaxis]    # (10000, 28, 28, 1)

    # Select seed images (test split)
    idx = np.random.choice(len(x_test), args.seed_size, replace=False)
    seeds = x_test[idx]                  # uint8 (seed_size, 28, 28, 1)

    # ------------------------------------------------------------------
    # 2. Model
    # ------------------------------------------------------------------
    model = get_or_train_model(args.model, x_train, y_train, epochs=args.epochs)
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test accuracy: {test_acc:.4f}")

    # ------------------------------------------------------------------
    # 3. Build input domain
    # ------------------------------------------------------------------
    print("Building input domain …")
    transformer = ImageTransformer()
    domain_all = transformer.build_input_domain(seeds, mode="all")
    print(f"Input domain size: {len(domain_all)}")

    # ------------------------------------------------------------------
    # 4. Components
    # ------------------------------------------------------------------
    extractor = FeatureExtractor(layer_name=args.layer)
    oracle    = MnistOracle(model=model)

    artdl_tester = ARTDL(
        extractor=extractor,
        oracle=oracle,
        candidate_size=args.candidate_size,
        executed_size=args.executed_size,
    )
    rt_tester = RandomTesting(oracle=oracle)

    def domain_factory():
        return list(domain_all)   # fresh shuffled copy handled inside run()

    # ------------------------------------------------------------------
    # 5. Evaluate
    # ------------------------------------------------------------------
    evaluator = Evaluator(
        artdl_tester=artdl_tester,
        rt_tester=rt_tester,
        domain_factory=domain_factory,
        max_trials=args.max_trials,
        min_trials=args.min_trials,
    )

    print("\n=== Starting evaluation ===")
    result = evaluator.compare(verbose=True)
    print("\n=== Results ===")
    print(result)

    # ------------------------------------------------------------------
    # 6. Save
    # ------------------------------------------------------------------
    plot_path = os.path.join(
        args.save_dir, f"fmeasure_{args.model}_{args.layer}.png"
    )
    Evaluator.plot_comparison(
        result,
        title=f"ARTDL vs RT — {args.model.upper()} on MNIST",
        save_path=plot_path,
        show=False,
    )
    print(f"Plot saved to {plot_path}")

    conv_path = os.path.join(
        args.save_dir, f"convergence_{args.model}_{args.layer}.png"
    )
    Evaluator.plot_convergence(
        result.artdl.samples,
        result.rt.samples,
        save_path=conv_path,
        show=False,
    )
    print(f"Convergence plot saved to {conv_path}")


if __name__ == "__main__":
    main()
