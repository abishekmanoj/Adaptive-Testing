"""
artdl.py
--------
Implementation of Algorithm 1 from Yan et al. (2020).

ARTDL
-----
Inputs:
    executed_data  — non-failure-causing inputs seen so far
    input_data     — full candidate pool (seed × transforms)
    DL             — the model under test (via an oracle)

Output:
    F-measure — number of test cases until the first failure

Key difference from FSCS-ART: uses the *average* FED to the executed set
(not the minimum) to score each candidate.

RandomTesting
-------------
Baseline RT: selects test cases uniformly at random from input_data.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from tqdm import tqdm

from .distance import FeatureExtractor, average_fed_to_set
from .metamorphic import BaseOracle


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class TestResult:
    """Result of a single ARTDL / RT run."""
    f_measure: int          # test cases until first failure (inclusive)
    failure_image: np.ndarray | None = None
    failure_transform: str = ""
    failure_params: dict = field(default_factory=dict)
    failure_found: bool = True


# ---------------------------------------------------------------------------
# ARTDL — Algorithm 1
# ---------------------------------------------------------------------------

class ARTDL:
    """Adaptive Random Testing for Deep Learning Systems.

    Parameters
    ----------
    extractor : FeatureExtractor
        Pre-built feature extractor (conv3_2 of VGGNet by default).
    oracle : BaseOracle
        Domain-specific metamorphic oracle.
    candidate_size : int
        ``n`` in Algorithm 1 — size of the candidate set sampled each round.
    executed_size : int
        ``m`` in Algorithm 1 — size of the executed set sampled each round.
    max_tests : int
        Safety cap on the number of test cases (avoids infinite loops).
    """

    def __init__(
        self,
        extractor: FeatureExtractor,
        oracle: BaseOracle,
        candidate_size: int = 10,
        executed_size: int = 10,
        max_tests: int = 10_000,
    ) -> None:
        self.extractor = extractor
        self.oracle = oracle
        self.n = candidate_size
        self.m = executed_size
        self.max_tests = max_tests

    # ------------------------------------------------------------------
    # SELECT_BEST_TEST_DATA (Algorithm 1, lines 18-27)
    # ------------------------------------------------------------------

    def _select_best(
        self,
        candidates: list[tuple],      # list of (image, seed, name, params)
        executed_images: list[np.ndarray],
    ) -> tuple:
        """Return the candidate with the highest average FED to executed_set."""
        if not executed_images:
            return random.choice(candidates)

        executed_arr = np.stack(executed_images)  # (M, H, W, C)

        best_candidate = None
        best_distance = -1.0

        for item in candidates:
            img = item[0]
            dist = average_fed_to_set(self.extractor, img, executed_arr)
            if dist > best_distance:
                best_distance = dist
                best_candidate = item

        return best_candidate

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(
        self,
        input_domain: list[tuple],     # [(img, seed, transform_name, params), ...]
        seed_outputs: dict | None = None,
        verbose: bool = False,
    ) -> TestResult:
        """Run one ARTDL trial until the first failure is found.

        Parameters
        ----------
        input_domain : list[tuple]
            Full pool of (transformed_image, seed_image, transform_name, params).
        seed_outputs : dict or None
            Pre-computed oracle outputs for seed images, keyed by id(seed).
            If None, the oracle is called on demand.
        verbose : bool
            Show a progress bar.

        Returns
        -------
        TestResult
        """
        pool = list(input_domain)       # mutable copy
        random.shuffle(pool)

        executed_data: list[tuple] = []  # non-failure-causing items tested so far
        executed_images: list[np.ndarray] = []

        counter = 0
        iterator = tqdm(range(self.max_tests), disable=not verbose,
                        desc="ARTDL")

        for _ in iterator:
            if not pool:
                break

            # Sample executed_set (m items from executed_data)
            if len(executed_data) < self.m:
                exec_sample_imgs = executed_images
            else:
                idxs = random.sample(range(len(executed_data)), self.m)
                exec_sample_imgs = [executed_images[i] for i in idxs]

            # Sample candidate_set (n items from pool)
            n_avail = min(self.n, len(pool))
            cand_idxs = random.sample(range(len(pool)), n_avail)
            candidates = [pool[i] for i in cand_idxs]

            # Select best test case
            best = self._select_best(candidates, exec_sample_imgs)
            test_img, seed_img, t_name, t_params = best

            # Oracle check
            is_fail = self.oracle.check(seed_img, test_img)
            counter += 1

            if is_fail:
                return TestResult(
                    f_measure=counter,
                    failure_image=test_img,
                    failure_transform=t_name,
                    failure_params=t_params,
                    failure_found=True,
                )
            else:
                executed_data.append(best)
                executed_images.append(test_img)
                pool.remove(best)

        # No failure found within max_tests
        return TestResult(f_measure=counter, failure_found=False)


# ---------------------------------------------------------------------------
# Random Testing — baseline
# ---------------------------------------------------------------------------

class RandomTesting:
    """Standard Random Testing baseline.

    Uniformly samples from the input domain without any distance guidance.
    """

    def __init__(
        self,
        oracle: BaseOracle,
        max_tests: int = 10_000,
    ) -> None:
        self.oracle = oracle
        self.max_tests = max_tests

    def run(
        self,
        input_domain: list[tuple],
        verbose: bool = False,
    ) -> TestResult:
        pool = list(input_domain)
        random.shuffle(pool)

        iterator = tqdm(pool[: self.max_tests], disable=not verbose,
                        desc="RT")
        counter = 0

        for test_img, seed_img, t_name, t_params in iterator:
            is_fail = self.oracle.check(seed_img, test_img)
            counter += 1
            if is_fail:
                return TestResult(
                    f_measure=counter,
                    failure_image=test_img,
                    failure_transform=t_name,
                    failure_params=t_params,
                    failure_found=True,
                )

        return TestResult(f_measure=counter, failure_found=False)
