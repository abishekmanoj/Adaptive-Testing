"""
evaluate.py
-----------
F-measure evaluation using the Central Limit Theorem stopping criterion
described in Section V-B (Equations 4–5) of Yan et al. (2020).

F-measure is the expected number of test cases generated until the first
failure is detected.  It is the standard metric used to compare ART and RT.

Stopping criterion (95 % confidence, ±5 % accuracy):
    |M| >= (100 · 1.96 · σ / (5 · µ))^2

The Evaluator runs repeated trials, collecting F-measure samples, and stops
automatically when the CLT criterion is met.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

from .artdl import ARTDL, RandomTesting, TestResult


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class EvalStats:
    """Summary statistics for a set of F-measure samples."""
    method: str
    samples: list[int] = field(default_factory=list)

    @property
    def mean(self) -> float:
        return statistics.mean(self.samples) if self.samples else float("nan")

    @property
    def std(self) -> float:
        return statistics.pstdev(self.samples) if self.samples else float("nan")

    @property
    def n(self) -> int:
        return len(self.samples)

    def __repr__(self) -> str:
        return (
            f"EvalStats(method={self.method!r}, n={self.n}, "
            f"mean={self.mean:.2f}, std={self.std:.2f})"
        )


@dataclass
class ComparisonResult:
    artdl: EvalStats
    rt: EvalStats

    @property
    def reduction_ratio(self) -> float:
        """(RT_mean - ARTDL_mean) / RT_mean × 100  (Equation in Table 4)."""
        if self.rt.mean == 0:
            return 0.0
        return (self.rt.mean - self.artdl.mean) / self.rt.mean * 100.0

    def __str__(self) -> str:
        return (
            f"ARTDL  F-measure: {self.artdl.mean:.2f} ± {self.artdl.std:.2f} "
            f"(n={self.artdl.n})\n"
            f"RT     F-measure: {self.rt.mean:.2f} ± {self.rt.std:.2f} "
            f"(n={self.rt.n})\n"
            f"Reduction: {self.reduction_ratio:.2f}%"
        )


# ---------------------------------------------------------------------------
# CLT stopping criterion
# ---------------------------------------------------------------------------

def clt_sample_size(
    mean: float,
    std: float,
    accuracy: float = 5.0,
    confidence: float = 0.95,
) -> int:
    """Minimum sample size from Equation (4) / (5).

    Parameters
    ----------
    mean, std : float
        Current sample statistics.
    accuracy : float
        Desired accuracy r (%), default 5.
    confidence : float
        Confidence level, default 0.95 → z = 1.96.

    Returns
    -------
    int
        Required number of samples.
    """
    if mean == 0:
        return 1
    z_map = {0.90: 1.645, 0.95: 1.96, 0.99: 2.576}
    z = z_map.get(confidence, 1.96)
    return int((100 * z * std / (accuracy * mean)) ** 2) + 1


def _clt_met(samples: list[int], accuracy: float = 5.0) -> bool:
    """Return True once the CLT criterion for 95 % confidence is satisfied."""
    if len(samples) < 2:
        return False
    mu = statistics.mean(samples)
    sigma = statistics.pstdev(samples)
    required = clt_sample_size(mu, sigma, accuracy=accuracy)
    return len(samples) >= required


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------

class Evaluator:
    """Run and compare ARTDL vs RT using the CLT-based stopping criterion.

    Parameters
    ----------
    artdl_tester : ARTDL
    rt_tester : RandomTesting
    domain_factory : callable
        A zero-argument callable that returns a fresh input domain list each
        time it is called.  This allows the domain to be re-shuffled between
        repeated trials without re-generating transforms from scratch.
    max_trials : int
        Hard cap on the number of repeated trials (safety net).
    min_trials : int
        Minimum trials before CLT check starts.
    accuracy : float
        Desired accuracy r (%) for the CLT criterion.
    """

    def __init__(
        self,
        artdl_tester: ARTDL,
        rt_tester: RandomTesting,
        domain_factory: Callable[[], list],
        max_trials: int = 2000,
        min_trials: int = 30,
        accuracy: float = 5.0,
    ) -> None:
        self.artdl_tester = artdl_tester
        self.rt_tester = rt_tester
        self.domain_factory = domain_factory
        self.max_trials = max_trials
        self.min_trials = min_trials
        self.accuracy = accuracy

    # ------------------------------------------------------------------

    def _run_method(
        self,
        use_artdl: bool,
        verbose: bool,
    ) -> EvalStats:
        method_name = "ARTDL" if use_artdl else "RT"
        stats = EvalStats(method=method_name)

        pbar = tqdm(total=self.max_trials,
                    desc=f"Evaluating {method_name}",
                    disable=not verbose)

        for trial in range(self.max_trials):
            domain = self.domain_factory()
            if use_artdl:
                result: TestResult = self.artdl_tester.run(domain)
            else:
                result: TestResult = self.rt_tester.run(domain)

            if result.failure_found:
                stats.samples.append(result.f_measure)
            else:
                # If no failure was found, record the cap value
                stats.samples.append(result.f_measure)

            pbar.update(1)

            if trial + 1 >= self.min_trials and _clt_met(stats.samples, self.accuracy):
                pbar.close()
                return stats

        pbar.close()
        return stats

    # ------------------------------------------------------------------

    def compare(self, verbose: bool = True) -> ComparisonResult:
        """Run both methods until CLT criterion is met.

        Returns
        -------
        ComparisonResult
        """
        artdl_stats = self._run_method(use_artdl=True,  verbose=verbose)
        rt_stats    = self._run_method(use_artdl=False, verbose=verbose)
        return ComparisonResult(artdl=artdl_stats, rt=rt_stats)

    # ------------------------------------------------------------------
    # Plotting
    # ------------------------------------------------------------------

    @staticmethod
    def plot_comparison(
        result: ComparisonResult,
        title: str = "ARTDL vs RT — F-measure Distribution",
        save_path: str | None = None,
        show: bool = True,
    ) -> plt.Figure:
        """Box plot comparing F-measure distributions."""
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.boxplot(
            [result.artdl.samples, result.rt.samples],
            labels=["ARTDL", "RT"],
            patch_artist=True,
            boxprops=dict(facecolor="steelblue", color="navy"),
        )
        ax.set_ylabel("F-measure (test cases to first failure)")
        ax.set_title(
            f"{title}\nReduction: {result.reduction_ratio:.2f}%"
        )
        ax.grid(axis="y", linestyle="--", alpha=0.5)

        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
        if show:
            plt.show()
        return fig

    @staticmethod
    def plot_convergence(
        artdl_samples: list[int],
        rt_samples: list[int],
        save_path: str | None = None,
        show: bool = True,
    ) -> plt.Figure:
        """Running mean of F-measure over repeated trials."""
        fig, ax = plt.subplots(figsize=(9, 5))

        for samples, label, color in [
            (artdl_samples, "ARTDL", "steelblue"),
            (rt_samples,    "RT",    "coral"),
        ]:
            running_mean = np.cumsum(samples) / np.arange(1, len(samples) + 1)
            ax.plot(running_mean, label=label, color=color)

        ax.set_xlabel("Trial")
        ax.set_ylabel("Running mean F-measure")
        ax.set_title("Convergence of F-measure estimates")
        ax.legend()
        ax.grid(linestyle="--", alpha=0.4)

        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
        if show:
            plt.show()
        return fig
