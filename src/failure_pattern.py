"""
failure_pattern.py
------------------
PCA-based failure pattern visualisation (Section V-A of the paper).

The failure pattern shows whether failure-causing inputs form contiguous
regions when projected into 3-D feature space.  If they do, ART can
exploit the structure to find failures faster.

Equations
---------
Equation (3):   Lm = Vm × Pm
    Vm : k-dimensional feature vector
    Pm : projection matrix of size (k, 3)
    Lm : 3-dimensional projected vector
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (needed for 3-D projection)
from sklearn.decomposition import PCA

from .distance import FeatureExtractor


class FailurePatternAnalyser:
    """Analyse and visualise the failure pattern of a DL model.

    Parameters
    ----------
    extractor : FeatureExtractor
        Feature extractor (default: conv3_2 of VGGNet).
    n_components : int
        Target number of PCA dimensions for visualisation (paper uses 3).
    sample_size : int
        Number of images to sample from each set for scalability
        (paper uses 400 from each).
    """

    def __init__(
        self,
        extractor: FeatureExtractor,
        n_components: int = 3,
        sample_size: int = 400,
    ) -> None:
        self.extractor = extractor
        self.n_components = n_components
        self.sample_size = sample_size
        self._pca: PCA | None = None

    # ------------------------------------------------------------------
    # Fit & transform
    # ------------------------------------------------------------------

    def fit(
        self,
        correct_images: np.ndarray,
        failure_images: np.ndarray,
    ) -> None:
        """Fit PCA on the combined feature set.

        Parameters
        ----------
        correct_images : np.ndarray
            Non-failure-causing inputs, shape (N, H, W, C).
        failure_images : np.ndarray
            Failure-causing inputs, shape (M, H, W, C).
        """
        # Sub-sample for tractability
        c_idx = self._subsample_idx(len(correct_images))
        f_idx = self._subsample_idx(len(failure_images))

        self._correct_sample = correct_images[c_idx]
        self._failure_sample = failure_images[f_idx]

        fc = self.extractor.extract(self._correct_sample)   # (n, D)
        ff = self.extractor.extract(self._failure_sample)   # (m, D)

        all_feats = np.vstack([fc, ff])
        self._pca = PCA(n_components=self.n_components)
        self._pca.fit(all_feats)

        self._correct_proj = self._pca.transform(fc)        # (n, 3)
        self._failure_proj = self._pca.transform(ff)        # (m, 3)

    def _subsample_idx(self, n: int) -> np.ndarray:
        size = min(n, self.sample_size)
        return np.random.choice(n, size, replace=False)

    def transform(self, images: np.ndarray) -> np.ndarray:
        """Project images into the fitted PCA space."""
        if self._pca is None:
            raise RuntimeError("Call fit() before transform().")
        feats = self.extractor.extract(images)
        return self._pca.transform(feats)

    # ------------------------------------------------------------------
    # Separation score
    # ------------------------------------------------------------------

    def separation_score(self) -> float:
        """Compute a simple separation metric.

        Returns the fraction of failure-causing inputs whose nearest
        neighbour in feature space is another failure-causing input
        (a high value means good separation — ART is likely to help).
        """
        from sklearn.neighbors import KNeighborsClassifier

        if self._correct_proj is None:
            raise RuntimeError("Call fit() first.")

        X = np.vstack([self._correct_proj, self._failure_proj])
        y = np.array(
            [0] * len(self._correct_proj) + [1] * len(self._failure_proj)
        )
        knn = KNeighborsClassifier(n_neighbors=5)
        knn.fit(X, y)
        preds = knn.predict(X)
        return float(np.mean(preds == y))

    # ------------------------------------------------------------------
    # Visualisation
    # ------------------------------------------------------------------

    def plot(
        self,
        title: str = "Failure Pattern (3-D PCA projection)",
        save_path: str | None = None,
        show: bool = True,
    ) -> plt.Figure:
        """Render a 3-D scatter plot of correct (yellow) and failure (blue)
        inputs — matching the style of Figures 4–7 in the paper.

        Parameters
        ----------
        title : str
            Plot title.
        save_path : str or None
            If given, save the figure to this path.
        show : bool
            If True, call plt.show().

        Returns
        -------
        matplotlib.figure.Figure
        """
        if self._correct_proj is None or self._failure_proj is None:
            raise RuntimeError("Call fit() before plot().")

        fig = plt.figure(figsize=(9, 7))
        ax = fig.add_subplot(111, projection="3d")

        ax.scatter(
            *self._correct_proj.T,
            c="yellow", edgecolors="gray", s=15, alpha=0.7,
            label="Non-failure-causing",
        )
        ax.scatter(
            *self._failure_proj.T,
            c="blue", edgecolors="navy", s=15, alpha=0.7,
            label="Failure-causing",
        )

        ax.set_title(title)
        ax.set_xlabel("PC 1")
        ax.set_ylabel("PC 2")
        ax.set_zlabel("PC 3")
        ax.legend()

        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
        if show:
            plt.show()

        return fig

    def plot_multiple_layers(
        self,
        correct_images: np.ndarray,
        failure_images: np.ndarray,
        layer_names: list[str],
        cols: int = 3,
        save_path: str | None = None,
        show: bool = True,
    ) -> plt.Figure:
        """Plot failure patterns for multiple VGG layers side-by-side.

        Mirrors Figures 5 and 7 in the paper which show patterns for every
        convolutional layer.

        Parameters
        ----------
        correct_images, failure_images : np.ndarray
            Raw image arrays.
        layer_names : list[str]
            Paper-style names, e.g. ["conv1_1", "conv3_2", "conv4_2"].
        cols : int
            Number of subplot columns.
        """
        from .distance import FeatureExtractor

        n = len(layer_names)
        rows = (n + cols - 1) // cols

        fig = plt.figure(figsize=(6 * cols, 5 * rows))

        for idx, layer in enumerate(layer_names):
            ext = FeatureExtractor(layer_name=layer)
            analyser = FailurePatternAnalyser(
                extractor=ext,
                sample_size=self.sample_size,
            )
            analyser.fit(correct_images, failure_images)

            ax = fig.add_subplot(rows, cols, idx + 1, projection="3d")
            ax.scatter(*analyser._correct_proj.T,
                       c="yellow", edgecolors="gray", s=8, alpha=0.6)
            ax.scatter(*analyser._failure_proj.T,
                       c="blue", edgecolors="navy", s=8, alpha=0.6)
            ax.set_title(layer, fontsize=10)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_zticks([])

        fig.suptitle("Failure Patterns — All VGG Layers", fontsize=14)
        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
        if show:
            plt.show()

        return fig
