# ARTDL: Adaptive Random Testing for Deep Learning Systems

A Python implementation of the paper:

> **ARTDL: Adaptive Random Testing for Deep Learning Systems**  
> Min Yan, Li Wang, Aiguo Fei  
> IEEE Access, Volume 8, 2020  
> DOI: [10.1109/ACCESS.2019.2962695](https://doi.org/10.1109/ACCESS.2019.2962695)

---

## Overview

ARTDL is a **black-box testing** method for Deep Learning (DL) systems that improves upon standard Random Testing (RT). It adapts the Adaptive Random Testing (ART) methodology to DL models by:

1. Defining **Feature-based Euclidean Distance (FED)** — a distance metric computed over VGGNet feature maps (conv3_2 layer) rather than raw pixels.
2. Verifying that failure-causing inputs form **contiguous regions** in feature space (failure pattern analysis via PCA).
3. Running the **ARTDL algorithm** — iteratively selecting test cases that are furthest (in FED) from already-executed non-failure-causing inputs.

On average, ARTDL reduces the number of test cases needed to find the first bug by **62.74%** compared to standard RT.

---

## Project Structure

```
artdl/
├── README.md
├── requirements.txt
├── setup.py
├── src/
│   ├── __init__.py
│   ├── distance.py          # Feature-based Euclidean Distance (FED)
│   ├── failure_pattern.py   # PCA-based failure pattern visualisation
│   ├── image_transforms.py  # 8 realistic image transformations
│   ├── metamorphic.py       # Metamorphic relations / oracle
│   ├── artdl.py             # Core ARTDL algorithm
│   └── evaluate.py          # F-measure evaluation & comparison with RT
├── tests/
│   ├── test_distance.py
│   ├── test_transforms.py
│   └── test_artdl.py
└── examples/
    ├── run_mnist.py         # ARTDL on MNIST / LeNet
    └── run_driving.py       # ARTDL on Udacity Driving / Rambo / Autumn
```

---

## Installation

```bash
git clone https://github.com/<your-username>/artdl.git
cd artdl
pip install -r requirements.txt
```

### Requirements

- Python ≥ 3.7
- TensorFlow 2.x (or 1.x with `tf.compat.v1`)
- Keras (bundled with TensorFlow 2.x)
- OpenCV (`cv2`)
- NumPy, SciPy, scikit-learn, Matplotlib

---

## Quick Start

### MNIST Example

```bash
python examples/run_mnist.py \
    --model lenet1 \
    --failure_rate 0.05 \
    --candidate_size 10 \
    --executed_size 10 \
    --repeats 100
```

### Driving Example

```bash
python examples/run_driving.py \
    --model rambo \
    --data_dir ./data/driving \
    --delta 0.05 \
    --candidate_size 10 \
    --executed_size 10 \
    --repeats 100
```

---

## Key Concepts

### Feature-based Euclidean Distance (FED)

Given two images `Ip` and `Iq`, FED is computed as:

```
FED(Ip, Iq) = ||h(Ip) - h(Iq)||_2
```

where `h(·)` extracts the flattened feature map from the **conv3_2** layer of a pre-trained VGGNet. This mid-level representation captures texture and background features — exactly those that correlate with DL model failures.

### ARTDL Algorithm

```
1. Initialise: executed_data = {} (non-failure-causing inputs seen so far)
2. While no failure found:
   a. Sample m inputs  → executed_set
   b. Sample n inputs  → candidate_set
   c. For each candidate, compute avg FED to executed_set
   d. Select candidate with maximum avg FED → test_data
   e. Run DL model on test_data
   f. If failure: stop, record F-measure
   g. Else: add test_data to executed_data
```

### Metamorphic Oracle

Because DL systems lack explicit specifications, we use **metamorphic relations** to decide correctness automatically:

- **MNIST**: A transformed image must receive the same digit label as its seed.
- **Driving**: The predicted steering angle of a transformed image must be within threshold `δ` of the seed's angle.

---

## Reproducing Paper Results

| Model  | Failure Rate | ARTDL F-measure | RT F-measure | Reduction |
|--------|-------------|-----------------|--------------|-----------|
| Rambo  | 2.47%       | 14.37           | 40.5         | 64.52%    |
| Rambo  | 0.52%       | 57.11           | 167.2        | 65.84%    |
| Autumn | 6.32%       | 5.48            | 14.95        | 63.34%    |
| Autumn | 2.93%       | 14.31           | 40.54        | 64.70%    |
| LeNet-1| 7.65%       | 6.82            | 12.94        | 47.30%    |
| LeNet-1| 2.90%       | 15.89           | 33.19        | 52.12%    |
| LeNet-4| 1.41%       | 17.24           | 71.21        | 75.79%    |
| LeNet-4| 0.85%       | 28.67           | 103.86       | 72.40%    |
| **Avg**|             |                 |              | **62.74%**|

---

## Citation

```bibtex
@article{yan2020artdl,
  title     = {ARTDL: Adaptive Random Testing for Deep Learning Systems},
  author    = {Yan, Min and Wang, Li and Fei, Aiguo},
  journal   = {IEEE Access},
  volume    = {8},
  pages     = {3055--3064},
  year      = {2020},
  publisher = {IEEE},
  doi       = {10.1109/ACCESS.2019.2962695}
}
```

---

## REPO AUTHOR

ABISHEK MANOJ
