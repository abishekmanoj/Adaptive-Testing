"""
image_transforms.py
-------------------
The eight realistic image transformations described in Section IV-B of
Yan et al. (2020) and originally defined in DeepTest (Tian et al., 2018).

Transformations
---------------
1.  Translation      (x, y) in [10,100] step 10
2.  Brightness       bias   in [1, 10]  step 1
3.  Moving blur      (degree, angle)
4.  Averaging blur   kernel size in {3,4,5}
5.  Gaussian blur    kernel size in {3,4,5}
6.  Median blur      aperture linear size in {3,5}
7.  Bilateral blur   (diameter, sigmaColor, sigmaSpace)
8.  Scaling          scale factor (implied; keeps image size via crop/pad)

All transformations are implemented with OpenCV and return uint8 numpy
arrays of the same shape as the input.
"""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, List, Tuple

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Parameter tables (Table 2 / Table 3 in the paper)
# ---------------------------------------------------------------------------

def _translation_params() -> list[dict]:
    """(x, y) in [10,100] step 10."""
    vals = list(range(10, 101, 10))
    return [{"x": x, "y": y} for x, y in itertools.product(vals, vals)]


def _brightness_params() -> list[dict]:
    """bias in [1, 10] step 1."""
    return [{"bias": b} for b in range(1, 11)]


def _moving_blur_params() -> list[dict]:
    """(degree, angle): degree in [1,12], angle in [1,45], step (1,0)."""
    params = []
    for deg in range(1, 13):
        for ang in range(1, 46):
            params.append({"degree": deg, "angle": ang})
    return params


def _averaging_blur_params() -> list[dict]:
    return [{"kernel_size": k} for k in [3, 4, 5]]


def _gaussian_blur_params() -> list[dict]:
    return [{"kernel_size": k} for k in [3, 4, 5]]


def _median_blur_params() -> list[dict]:
    return [{"aperture": a} for a in [3, 5]]


def _bilateral_blur_params() -> list[dict]:
    return [{"diameter": 9, "sigma_color": 75, "sigma_space": 75}]


def _scaling_params() -> list[dict]:
    """Scale factors that keep the image size via centre-crop / pad."""
    return [{"scale": s} for s in [0.9, 0.8, 1.1, 1.2, 1.3]]


# ---------------------------------------------------------------------------
# Individual transform functions
# ---------------------------------------------------------------------------

def apply_translation(image: np.ndarray, x: int = 10, y: int = 10) -> np.ndarray:
    h, w = image.shape[:2]
    M = np.float32([[1, 0, x], [0, 1, y]])
    return cv2.warpAffine(image, M, (w, h))


def apply_brightness(image: np.ndarray, bias: int = 3) -> np.ndarray:
    img = image.astype(np.int32) + bias * 10
    return np.clip(img, 0, 255).astype(np.uint8)


def apply_moving_blur(
    image: np.ndarray, degree: int = 5, angle: float = 45.0
) -> np.ndarray:
    """Motion blur via a rotated line kernel."""
    M = np.zeros((degree, degree), dtype=np.float32)
    M[(degree - 1) // 2, :] = np.ones(degree, dtype=np.float32)
    rot = cv2.getRotationMatrix2D((degree / 2 - 0.5, degree / 2 - 0.5), angle, 1)
    M = cv2.warpAffine(M, rot, (degree, degree))
    M = M / M.sum() if M.sum() != 0 else M
    return cv2.filter2D(image, -1, M)


def apply_averaging_blur(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    k = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
    return cv2.blur(image, (k, k))


def apply_gaussian_blur(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    k = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
    return cv2.GaussianBlur(image, (k, k), 0)


def apply_median_blur(image: np.ndarray, aperture: int = 3) -> np.ndarray:
    a = aperture if aperture % 2 == 1 else aperture + 1
    return cv2.medianBlur(image, a)


def apply_bilateral_blur(
    image: np.ndarray,
    diameter: int = 9,
    sigma_color: float = 75,
    sigma_space: float = 75,
) -> np.ndarray:
    return cv2.bilateralFilter(image, diameter, sigma_color, sigma_space)


def apply_scaling(image: np.ndarray, scale: float = 1.1) -> np.ndarray:
    """Scale and centre-crop/pad to keep original dimensions."""
    h, w = image.shape[:2]
    new_h, new_w = int(h * scale), int(w * scale)
    scaled = cv2.resize(image, (new_w, new_h))

    if scale >= 1.0:
        # Centre crop
        start_y = (new_h - h) // 2
        start_x = (new_w - w) // 2
        return scaled[start_y: start_y + h, start_x: start_x + w]
    else:
        # Centre pad
        pad_y = (h - new_h) // 2
        pad_x = (w - new_w) // 2
        out = np.zeros_like(image)
        out[pad_y: pad_y + new_h, pad_x: pad_x + new_w] = scaled
        return out


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

@dataclass
class TransformSpec:
    name: str
    fn: Callable[..., np.ndarray]
    param_list: list[dict] = field(default_factory=list)

    def sample_params(self) -> dict:
        return random.choice(self.param_list) if self.param_list else {}

    def apply(self, image: np.ndarray, **kwargs: Any) -> np.ndarray:
        return self.fn(image, **kwargs)


_TRANSFORM_REGISTRY: list[TransformSpec] = [
    TransformSpec("translation",     apply_translation,    _translation_params()),
    TransformSpec("brightness",      apply_brightness,     _brightness_params()),
    TransformSpec("moving_blur",     apply_moving_blur,    _moving_blur_params()),
    TransformSpec("averaging_blur",  apply_averaging_blur, _averaging_blur_params()),
    TransformSpec("gaussian_blur",   apply_gaussian_blur,  _gaussian_blur_params()),
    TransformSpec("median_blur",     apply_median_blur,    _median_blur_params()),
    TransformSpec("bilateral_blur",  apply_bilateral_blur, _bilateral_blur_params()),
    TransformSpec("scaling",         apply_scaling,        _scaling_params()),
]


# ---------------------------------------------------------------------------
# ImageTransformer — main public class
# ---------------------------------------------------------------------------

class ImageTransformer:
    """Generate the input domain by applying transformations to seed images.

    Usage
    -----
    >>> transformer = ImageTransformer()
    >>> transformed = transformer.generate_all(seed_image)   # list[np.ndarray]
    >>> sample = transformer.sample(seed_image, n=50)        # list[np.ndarray]
    """

    def __init__(self, transforms: list[str] | None = None) -> None:
        """
        Parameters
        ----------
        transforms : list[str] or None
            Subset of transform names to enable.  If None, all 8 are used.
        """
        if transforms is None:
            self._specs = _TRANSFORM_REGISTRY
        else:
            name_set = set(transforms)
            self._specs = [s for s in _TRANSFORM_REGISTRY if s.name in name_set]

    # ------------------------------------------------------------------

    def generate_all(self, seed: np.ndarray) -> list[tuple[np.ndarray, str, dict]]:
        """Generate *every* (transform, params) combination for a seed image.

        Returns
        -------
        list of (transformed_image, transform_name, params)
        """
        results = []
        for spec in self._specs:
            for params in spec.param_list:
                img = spec.apply(seed, **params)
                results.append((img, spec.name, params))
        return results

    def generate_random(
        self,
        seed: np.ndarray,
        n: int = 1,
    ) -> list[tuple[np.ndarray, str, dict]]:
        """Sample *n* random (transform, params) pairs for a seed image."""
        results = []
        for _ in range(n):
            spec = random.choice(self._specs)
            params = spec.sample_params()
            img = spec.apply(seed, **params)
            results.append((img, spec.name, params))
        return results

    def build_input_domain(
        self,
        seeds: np.ndarray,
        mode: str = "all",
        n_per_seed: int = 50,
    ) -> list[tuple[np.ndarray, np.ndarray, str, dict]]:
        """Build the full input domain from a set of seed images.

        Parameters
        ----------
        seeds : np.ndarray
            Shape (N, H, W, C) or (N, H, W).
        mode : {"all", "random"}
            "all"    — exhaustive enumeration of every (transform, params).
            "random" — sample n_per_seed random transforms per seed.
        n_per_seed : int
            Only used when mode == "random".

        Returns
        -------
        list of (transformed_image, seed_image, transform_name, params)
        """
        domain = []
        for seed in seeds:
            if mode == "all":
                pairs = self.generate_all(seed)
            else:
                pairs = self.generate_random(seed, n=n_per_seed)
            for img, name, params in pairs:
                domain.append((img, seed, name, params))
        return domain
