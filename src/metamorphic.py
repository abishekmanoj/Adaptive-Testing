"""
metamorphic.py
--------------
Metamorphic relations (Section III-D) used as the test oracle.

Because DL systems lack explicit specifications, we cannot directly
determine whether an output is "correct".  Metamorphic testing solves
the oracle problem by checking *relations* between a seed input/output
pair and a transformed input/output pair.

Two oracles are provided:
    - MnistOracle   : classification label must not change under any
                      of the 8 image transformations.
    - DrivingOracle : predicted steering angle must remain within δ of
                      the seed's predicted angle.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


# ---------------------------------------------------------------------------
# Base oracle
# ---------------------------------------------------------------------------

class BaseOracle(ABC):
    """Abstract oracle — implement ``is_failure`` for each domain."""

    @abstractmethod
    def is_failure(
        self,
        seed_image: np.ndarray,
        seed_output: object,
        transformed_image: np.ndarray,
        transformed_output: object,
    ) -> bool:
        """Return True if the DL model output on *transformed_image* violates
        the metamorphic relation with respect to *seed_output*.
        """


# ---------------------------------------------------------------------------
# MNIST oracle
# ---------------------------------------------------------------------------

class MnistOracle(BaseOracle):
    """Oracle for handwritten digit classification.

    Metamorphic relation: the predicted digit label must be the same for
    the seed image and any transformed version of it.

    Parameters
    ----------
    model : callable
        A function / keras Model that accepts an image (or batch) and
        returns the predicted class index (int) or a logit/probability
        array.
    """

    def __init__(self, model) -> None:
        self.model = model

    # ------------------------------------------------------------------

    def predict(self, image: np.ndarray) -> int:
        """Run model and return predicted class index."""
        x = image[np.newaxis].astype(np.float32) / 255.0
        if x.ndim == 3:
            x = x[..., np.newaxis]  # add channel if grayscale
        out = self.model(x)
        if hasattr(out, "numpy"):
            out = out.numpy()
        out = np.array(out)
        if out.ndim > 1:
            return int(np.argmax(out, axis=-1)[0])
        return int(out[0])

    def is_failure(
        self,
        seed_image: np.ndarray,
        seed_output: int,
        transformed_image: np.ndarray,
        transformed_output: int,
    ) -> bool:
        """Return True if the labels differ (metamorphic violation)."""
        return seed_output != transformed_output

    def check(self, seed_image: np.ndarray, transformed_image: np.ndarray) -> bool:
        """Convenience: predict both outputs then check the relation."""
        seed_label = self.predict(seed_image)
        trans_label = self.predict(transformed_image)
        return self.is_failure(seed_image, seed_label, transformed_image, trans_label)


# ---------------------------------------------------------------------------
# Driving oracle
# ---------------------------------------------------------------------------

class DrivingOracle(BaseOracle):
    """Oracle for self-driving steering angle prediction.

    Metamorphic relation: the predicted steering angle for a transformed
    image must be within δ (radians or normalised units) of the seed's
    predicted angle.

    Parameters
    ----------
    model : callable
        A function / keras Model that accepts an image and returns a
        scalar steering angle (float).
    delta : float
        Tolerance threshold.  A difference larger than delta is a failure.
        The paper leaves δ as a configurable parameter.
    """

    def __init__(self, model, delta: float = 0.05) -> None:
        self.model = model
        self.delta = delta

    # ------------------------------------------------------------------

    def predict(self, image: np.ndarray) -> float:
        """Run model and return predicted steering angle."""
        x = image[np.newaxis].astype(np.float32) / 255.0
        out = self.model(x)
        if hasattr(out, "numpy"):
            out = out.numpy()
        out = np.array(out).flatten()
        return float(out[0])

    def is_failure(
        self,
        seed_image: np.ndarray,
        seed_output: float,
        transformed_image: np.ndarray,
        transformed_output: float,
    ) -> bool:
        """Return True if |transformed_output - seed_output| > delta."""
        return abs(transformed_output - seed_output) > self.delta

    def check(self, seed_image: np.ndarray, transformed_image: np.ndarray) -> bool:
        """Convenience: predict both outputs then check the relation."""
        seed_angle = self.predict(seed_image)
        trans_angle = self.predict(transformed_image)
        return self.is_failure(
            seed_image, seed_angle, transformed_image, trans_angle
        )
