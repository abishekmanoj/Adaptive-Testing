"""
ARTDL: Adaptive Random Testing for Deep Learning Systems
=========================================================
Implementation of the paper:
    Yan, M., Wang, L., & Fei, A. (2020).
    ARTDL: Adaptive Random Testing for Deep Learning Systems.
    IEEE Access, 8, 3055-3064.
    DOI: 10.1109/ACCESS.2019.2962695
"""

from .distance import FeatureExtractor, compute_fed, compute_fed_matrix
from .image_transforms import ImageTransformer
from .metamorphic import MnistOracle, DrivingOracle
from .artdl import ARTDL, RandomTesting
from .failure_pattern import FailurePatternAnalyser
from .evaluate import Evaluator

__all__ = [
    "FeatureExtractor",
    "compute_fed",
    "compute_fed_matrix",
    "ImageTransformer",
    "MnistOracle",
    "DrivingOracle",
    "ARTDL",
    "RandomTesting",
    "FailurePatternAnalyser",
    "Evaluator",
]
