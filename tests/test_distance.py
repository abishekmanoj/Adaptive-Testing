"""
tests/test_distance.py
Tests for the FED distance metric (src/distance.py).
"""

import numpy as np
import pytest


def make_dummy_images(n: int = 4, h: int = 64, w: int = 64, c: int = 3) -> np.ndarray:
    rng = np.random.default_rng(0)
    return (rng.random((n, h, w, c)) * 255).astype(np.uint8)


class TestFeatureExtractor:
    def setup_method(self):
        from src.distance import FeatureExtractor
        self.ext = FeatureExtractor(layer_name="conv3_2", input_shape=(64, 64))

    def test_extract_single_shape(self):
        img = make_dummy_images(1)[0]
        feat = self.ext.extract_single(img)
        assert feat.ndim == 1
        assert feat.shape[0] > 0

    def test_extract_batch_shape(self):
        imgs = make_dummy_images(4)
        feats = self.ext.extract(imgs)
        assert feats.shape[0] == 4
        assert feats.ndim == 2

    def test_grayscale_input(self):
        rng = np.random.default_rng(1)
        img = (rng.random((28, 28, 1)) * 255).astype(np.uint8)
        feat = self.ext.extract_single(img)
        assert feat.ndim == 1


class TestFED:
    def setup_method(self):
        from src.distance import FeatureExtractor
        self.ext = FeatureExtractor(layer_name="conv3_2", input_shape=(64, 64))

    def test_fed_same_image_is_zero(self):
        from src.distance import compute_fed
        img = make_dummy_images(1)[0]
        dist = compute_fed(self.ext, img, img)
        assert dist == pytest.approx(0.0, abs=1e-3)

    def test_fed_different_images_positive(self):
        from src.distance import compute_fed
        imgs = make_dummy_images(2)
        dist = compute_fed(self.ext, imgs[0], imgs[1])
        assert dist > 0.0

    def test_fed_symmetry(self):
        from src.distance import compute_fed
        imgs = make_dummy_images(2)
        d_pq = compute_fed(self.ext, imgs[0], imgs[1])
        d_qp = compute_fed(self.ext, imgs[1], imgs[0])
        assert d_pq == pytest.approx(d_qp, rel=1e-4)

    def test_fed_matrix_shape(self):
        from src.distance import compute_fed_matrix
        imgs_a = make_dummy_images(3)
        imgs_b = make_dummy_images(5)
        mat = compute_fed_matrix(self.ext, imgs_a, imgs_b)
        assert mat.shape == (3, 5)

    def test_fed_matrix_diagonal_zero(self):
        from src.distance import compute_fed_matrix
        imgs = make_dummy_images(4)
        mat = compute_fed_matrix(self.ext, imgs)
        for i in range(4):
            assert mat[i, i] == pytest.approx(0.0, abs=1e-3)

    def test_average_fed_to_set(self):
        from src.distance import average_fed_to_set
        imgs = make_dummy_images(6)
        dist = average_fed_to_set(self.ext, imgs[0], imgs[1:])
        assert dist > 0.0
