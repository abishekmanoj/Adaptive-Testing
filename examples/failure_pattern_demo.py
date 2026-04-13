"""
failure_pattern_demo.py
-----------------------
Demonstrate the PCA-based failure pattern visualisation (Section V-A).

Run:
    python examples/failure_pattern_demo.py
"""

from __future__ import annotations

import os
import sys

import numpy as np
import tensorflow as tf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.distance import FeatureExtractor
from src.image_transforms import ImageTransformer
from src.metamorphic import MnistOracle
from src.failure_pattern import FailurePatternAnalyser


def main() -> None:
    os.makedirs("./results", exist_ok=True)

    # 1. Load MNIST and a simple model
    print("Loading MNIST …")
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train = x_train[..., np.newaxis]
    x_test  = x_test[..., np.newaxis]

    model = tf.keras.Sequential([
        tf.keras.layers.Conv2D(4,  (5,5), activation="tanh", padding="same",
                               input_shape=(28,28,1)),
        tf.keras.layers.AveragePooling2D(),
        tf.keras.layers.Conv2D(12, (5,5), activation="tanh"),
        tf.keras.layers.AveragePooling2D(),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(10, activation="softmax"),
    ])
    model.compile("adam", "sparse_categorical_crossentropy", ["accuracy"])
    model.fit(x_train, y_train, epochs=3, batch_size=256, verbose=1,
              validation_split=0.1)

    # 2. Generate transformed images & split into failure / non-failure
    print("Generating transformed images …")
    seeds = x_test[:50]  # 50 seed images for speed
    transformer = ImageTransformer(transforms=["brightness", "gaussian_blur",
                                               "translation"])
    oracle = MnistOracle(model=model)

    correct_imgs, failure_imgs = [], []
    for seed in seeds:
        for img, name, params in transformer.generate_random(seed, n=20):
            if oracle.check(seed, img):
                failure_imgs.append(img)
            else:
                correct_imgs.append(img)

    correct_arr = np.stack(correct_imgs[:400]) if correct_imgs else np.zeros((1,28,28,1))
    failure_arr = np.stack(failure_imgs[:400]) if failure_imgs else np.zeros((1,28,28,1))
    print(f"Correct: {len(correct_arr)}, Failure: {len(failure_arr)}")

    # 3. Fit and plot conv3_2 pattern
    print("Fitting PCA on conv3_2 features …")
    extractor  = FeatureExtractor(layer_name="conv3_2")
    analyser   = FailurePatternAnalyser(extractor=extractor, sample_size=200)
    analyser.fit(correct_arr, failure_arr)
    score = analyser.separation_score()
    print(f"Separation score (conv3_2): {score:.3f}")
    analyser.plot(
        title="MNIST Failure Pattern — conv3_2",
        save_path="./results/failure_pattern_conv3_2.png",
        show=False,
    )
    print("Saved ./results/failure_pattern_conv3_2.png")

    # 4. Multi-layer comparison
    print("Generating multi-layer failure pattern plot …")
    analyser.plot_multiple_layers(
        correct_arr, failure_arr,
        layer_names=["conv1_1", "conv2_1", "conv3_2", "conv4_2", "conv5_1"],
        save_path="./results/failure_pattern_all_layers.png",
        show=False,
    )
    print("Saved ./results/failure_pattern_all_layers.png")


if __name__ == "__main__":
    main()
