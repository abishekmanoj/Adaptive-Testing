from setuptools import setup, find_packages

setup(
    name="artdl",
    version="1.0.0",
    description="Adaptive Random Testing for Deep Learning Systems",
    author="Implementation of Yan et al. (2020)",
    packages=find_packages(),
    python_requires=">=3.7",
    install_requires=[
        "tensorflow>=2.4.0",
        "numpy>=1.19.0",
        "opencv-python>=4.5.0",
        "scikit-learn>=0.24.0",
        "matplotlib>=3.3.0",
        "scipy>=1.6.0",
        "tqdm>=4.60.0",
    ],
)
