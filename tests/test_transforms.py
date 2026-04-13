"""
tests/test_transforms.py
Tests for the 8 image transformations (src/image_transforms.py).
"""

import numpy as np
import pytest


def make_image(h: int = 64, w: int = 64, c: int = 3) -> np.ndarray:
    rng = np.random.default_rng(99)
    return (rng.random((h, w, c)) * 255).astype(np.uint8)


TRANSFORM_FNS = [
    ("apply_translation",    {"x": 10, "y": 10}),
    ("apply_brightness",     {"bias": 3}),
    ("apply_moving_blur",    {"degree": 5, "angle": 45.0}),
    ("apply_averaging_blur", {"kernel_size": 3}),
    ("apply_gaussian_blur",  {"kernel_size": 3}),
    ("apply_median_blur",    {"aperture": 3}),
    ("apply_bilateral_blur", {"diameter": 5, "sigma_color": 75, "sigma_space": 75}),
    ("apply_scaling",        {"scale": 1.1}),
]


@pytest.mark.parametrize("fn_name,kwargs", TRANSFORM_FNS)
def test_transform_output_shape(fn_name, kwargs):
    import src.image_transforms as T
    fn = getattr(T, fn_name)
    img = make_image()
    out = fn(img, **kwargs)
    assert out.shape == img.shape, f"{fn_name}: shape mismatch"


@pytest.mark.parametrize("fn_name,kwargs", TRANSFORM_FNS)
def test_transform_output_dtype(fn_name, kwargs):
    import src.image_transforms as T
    fn = getattr(T, fn_name)
    img = make_image()
    out = fn(img, **kwargs)
    assert out.dtype == np.uint8, f"{fn_name}: expected uint8"


def test_transformer_generates_all():
    from src.image_transforms import ImageTransformer
    transformer = ImageTransformer()
    seed = make_image()
    results = transformer.generate_all(seed)
    assert len(results) > 0
    img, name, params = results[0]
    assert img.shape == seed.shape


def test_transformer_generate_random():
    from src.image_transforms import ImageTransformer
    transformer = ImageTransformer()
    seed = make_image()
    results = transformer.generate_random(seed, n=10)
    assert len(results) == 10


def test_build_input_domain():
    from src.image_transforms import ImageTransformer
    transformer = ImageTransformer(transforms=["brightness", "translation"])
    seeds = np.stack([make_image() for _ in range(3)])
    domain = transformer.build_input_domain(seeds, mode="all")
    assert len(domain) > 0
    img, seed, name, params = domain[0]
    assert img.shape == seed.shape
