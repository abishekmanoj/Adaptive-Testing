"""
tests/test_artdl.py
Tests for the core ARTDL algorithm and RT baseline.
"""

from __future__ import annotations

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

def make_images(n: int = 10, h: int = 32, w: int = 32, c: int = 3) -> list[np.ndarray]:
    rng = np.random.default_rng(7)
    return [(rng.random((h, w, c)) * 255).astype(np.uint8) for _ in range(n)]


class AlwaysFailOracle:
    """Oracle that always reports a failure on the first query."""
    def check(self, seed, transformed):
        return True


class NeverFailOracle:
    """Oracle that never reports a failure."""
    def check(self, seed, transformed):
        return False


class FailAfterN:
    """Oracle that fails only after n calls."""
    def __init__(self, n: int):
        self.n = n
        self._count = 0

    def check(self, seed, transformed):
        self._count += 1
        return self._count >= self.n


def make_domain(n: int = 20, h: int = 32, w: int = 32, c: int = 3):
    rng = np.random.default_rng(3)
    seeds = [(rng.random((h, w, c)) * 255).astype(np.uint8) for _ in range(n)]
    return [(img, img, "test", {}) for img in seeds]


# ---------------------------------------------------------------------------
# ARTDL tests
# ---------------------------------------------------------------------------

class TestARTDL:
    def _make_tester(self, oracle, **kwargs):
        from src.distance import FeatureExtractor
        from src.artdl import ARTDL
        ext = FeatureExtractor(layer_name="conv3_2", input_shape=(32, 32))
        return ARTDL(extractor=ext, oracle=oracle,
                     candidate_size=3, executed_size=3, **kwargs)

    def test_finds_failure_immediately(self):
        oracle = AlwaysFailOracle()
        tester = self._make_tester(oracle)
        domain = make_domain(5)
        result = tester.run(domain)
        assert result.failure_found
        assert result.f_measure == 1

    def test_no_failure_when_oracle_never_fails(self):
        oracle = NeverFailOracle()
        tester = self._make_tester(oracle, max_tests=10)
        domain = make_domain(15)
        result = tester.run(domain)
        assert not result.failure_found

    def test_fmeasure_equals_failure_position(self):
        n = 5
        oracle = FailAfterN(n)
        tester = self._make_tester(oracle)
        domain = make_domain(20)
        result = tester.run(domain)
        assert result.failure_found
        assert result.f_measure == n

    def test_result_has_failure_image(self):
        oracle = AlwaysFailOracle()
        tester = self._make_tester(oracle)
        domain = make_domain(5)
        result = tester.run(domain)
        assert result.failure_image is not None


# ---------------------------------------------------------------------------
# RandomTesting tests
# ---------------------------------------------------------------------------

class TestRandomTesting:
    def _make_tester(self, oracle, **kwargs):
        from src.artdl import RandomTesting
        return RandomTesting(oracle=oracle, **kwargs)

    def test_finds_failure_immediately(self):
        oracle = AlwaysFailOracle()
        tester = self._make_tester(oracle)
        domain = make_domain(5)
        result = tester.run(domain)
        assert result.failure_found
        assert result.f_measure == 1

    def test_no_failure_when_oracle_never_fails(self):
        oracle = NeverFailOracle()
        tester = self._make_tester(oracle, max_tests=10)
        domain = make_domain(15)
        result = tester.run(domain)
        assert not result.failure_found


# ---------------------------------------------------------------------------
# Metamorphic oracle tests
# ---------------------------------------------------------------------------

class TestMnistOracle:
    def test_same_label_no_failure(self):
        from src.metamorphic import MnistOracle

        class FakeModel:
            def __call__(self, x):
                return np.array([[0, 1, 0, 0, 0, 0, 0, 0, 0, 0]])

        oracle = MnistOracle(model=FakeModel())
        img = np.zeros((28, 28, 1), dtype=np.uint8)
        assert not oracle.is_failure(img, 1, img, 1)

    def test_different_label_is_failure(self):
        from src.metamorphic import MnistOracle

        class FakeModel:
            def __call__(self, x):
                return np.array([[0, 1, 0, 0, 0, 0, 0, 0, 0, 0]])

        oracle = MnistOracle(model=FakeModel())
        img = np.zeros((28, 28, 1), dtype=np.uint8)
        assert oracle.is_failure(img, 1, img, 2)


class TestDrivingOracle:
    def test_within_delta_no_failure(self):
        from src.metamorphic import DrivingOracle
        oracle = DrivingOracle(model=None, delta=0.1)
        assert not oracle.is_failure(None, 0.05, None, 0.10)

    def test_exceeds_delta_is_failure(self):
        from src.metamorphic import DrivingOracle
        oracle = DrivingOracle(model=None, delta=0.1)
        assert oracle.is_failure(None, 0.0, None, 0.5)
