"""
distance.py
-----------
Feature-based Euclidean Distance (FED) as defined in Section III-B of
Yan et al. (2020).

FED(Ip, Iq) = ||h(Ip) - h(Iq)||_2

where h(·) extracts the flattened output of the conv3_2 layer of a
pretrained VGGNet-16.  The paper found that mid-level layers (conv3_2
and conv4_2) best separate failure-causing inputs from non-failure-
causing inputs because they capture texture and background information.
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import VGG16
from tensorflow.keras.applications.vgg16 import preprocess_input
from tensorflow.keras.models import Model


# ---------------------------------------------------------------------------
# Feature extractor
# ---------------------------------------------------------------------------

class FeatureExtractor:
    """Extract feature vectors from images using a pretrained VGG16.

    The paper uses VGGNet with the conv3_2 layer (default) or conv4_2 layer
    as the feature source.

    Parameters
    ----------
    layer_name : str
        Name of the VGG16 layer whose output is used as the feature vector.
        Paper-recommended choices: ``"block3_conv2"`` (conv3_2) or
        ``"block4_conv2"`` (conv4_2).
    input_shape : tuple
        Spatial size fed into VGGNet.  VGG16 expects at least 32×32 RGB.
    """

    # Map human-friendly names used in the paper to Keras layer names
    LAYER_ALIASES: dict[str, str] = {
        "conv3_2": "block3_conv2",
        "conv4_2": "block4_conv2",
        "conv1_1": "block1_conv1",
        "conv1_2": "block1_conv2",
        "conv2_1": "block2_conv1",
        "conv2_2": "block2_conv2",
        "conv3_1": "block3_conv1",
        "conv3_3": "block3_conv3",
        "conv4_1": "block4_conv1",
        "conv4_3": "block4_conv3",
        "conv5_1": "block5_conv1",
        "conv5_2": "block5_conv2",
        "conv5_3": "block5_conv3",
    }

    def __init__(
        self,
        layer_name: str = "conv3_2",
        input_shape: tuple[int, int] = (224, 224),
    ) -> None:
        keras_layer = self.LAYER_ALIASES.get(layer_name, layer_name)
        self.layer_name = keras_layer
        self.input_shape = input_shape

        base = VGG16(weights="imagenet", include_top=False,
                     input_shape=(*input_shape, 3))
        self._model = Model(
            inputs=base.input,
            outputs=base.get_layer(keras_layer).output,
            name=f"vgg16_{keras_layer}",
        )
        self._model.trainable = False

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _preprocess(self, images: np.ndarray) -> np.ndarray:
        """Resize to VGG input size and apply VGG16 preprocessing.

        Parameters
        ----------
        images : np.ndarray
            Either a single image (H, W, C) or a batch (N, H, W, C).
            Values should be in [0, 255] uint8.
        """
        if images.ndim == 3:
            images = images[np.newaxis]  # add batch dim

        resized = tf.image.resize(images, self.input_shape).numpy()
        # Ensure 3 channels (handles grayscale MNIST)
        if resized.shape[-1] == 1:
            resized = np.repeat(resized, 3, axis=-1)

        return preprocess_input(resized.astype(np.float32))

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract(self, images: np.ndarray) -> np.ndarray:
        """Return flattened feature vectors for one or more images.

        Parameters
        ----------
        images : np.ndarray
            Shape (H, W, C) or (N, H, W, C), dtype uint8 or float32.

        Returns
        -------
        np.ndarray
            Shape (N, D) where D is the flattened feature dimension.
        """
        x = self._preprocess(images)
        features = self._model.predict(x, verbose=0)          # (N, h, w, c)
        return features.reshape(features.shape[0], -1)        # (N, D)

    def extract_single(self, image: np.ndarray) -> np.ndarray:
        """Convenience wrapper — returns a 1-D feature vector."""
        return self.extract(image[np.newaxis] if image.ndim == 3 else image)[0]


# ---------------------------------------------------------------------------
# Distance functions
# ---------------------------------------------------------------------------

def compute_fed(
    extractor: FeatureExtractor,
    image_p: np.ndarray,
    image_q: np.ndarray,
) -> float:
    """Compute FED between two single images.

    Equation (2) from the paper:
        FED(Ip, Iq) = ||h(Ip) - h(Iq)||_2

    Parameters
    ----------
    extractor : FeatureExtractor
    image_p, image_q : np.ndarray
        Individual images, shape (H, W, C).

    Returns
    -------
    float
        Euclidean distance between feature vectors.
    """
    vp = extractor.extract_single(image_p)
    vq = extractor.extract_single(image_q)
    return float(np.linalg.norm(vp - vq))


def compute_fed_matrix(
    extractor: FeatureExtractor,
    images_a: np.ndarray,
    images_b: np.ndarray | None = None,
) -> np.ndarray:
    """Compute a pairwise FED matrix.

    Parameters
    ----------
    extractor : FeatureExtractor
    images_a : np.ndarray
        Batch of images, shape (N, H, W, C).
    images_b : np.ndarray or None
        If None, compute the N×N self-distance matrix for images_a.
        Otherwise compute the N×M matrix between images_a and images_b.

    Returns
    -------
    np.ndarray
        Shape (N, M) or (N, N).
    """
    fa = extractor.extract(images_a)                    # (N, D)
    fb = extractor.extract(images_b) if images_b is not None else fa  # (M, D)

    # Efficient ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a·b
    aa = np.sum(fa ** 2, axis=1, keepdims=True)         # (N, 1)
    bb = np.sum(fb ** 2, axis=1, keepdims=True)         # (M, 1)
    ab = fa @ fb.T                                       # (N, M)
    dist_sq = np.maximum(aa + bb.T - 2 * ab, 0.0)
    return np.sqrt(dist_sq)


def average_fed_to_set(
    extractor: FeatureExtractor,
    candidate: np.ndarray,
    executed_set: np.ndarray,
) -> float:
    """Average FED from a single candidate image to all images in executed_set.

    This is the distance measure used in the ARTDL SELECT_BEST_TEST_DATA
    function (Algorithm 1, line 21).  Note the paper uses the *average*
    distance rather than the minimum used in the original FSCS-ART.

    Parameters
    ----------
    extractor : FeatureExtractor
    candidate : np.ndarray
        Single image, shape (H, W, C).
    executed_set : np.ndarray
        Batch of images, shape (M, H, W, C).

    Returns
    -------
    float
        Average FED from candidate to all images in executed_set.
    """
    vc = extractor.extract_single(candidate)            # (D,)
    ve = extractor.extract(executed_set)                # (M, D)
    dists = np.linalg.norm(ve - vc, axis=1)            # (M,)
    return float(np.mean(dists))
