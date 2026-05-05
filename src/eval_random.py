import torch
import random

def random_ttf(preds, labels, seed=42):
    """
    Simulate random testing until first failure.

    Args:
        preds (Tensor): model predictions for test set [N]
        labels (Tensor): ground truth labels [N]
        seed (int): for reproducibility

    Returns:
        ttf (int): number of images tested before first failure
        failed_index (int): index of the failing image
    """
    indices = list(range(len(preds)))
    random.Random(seed).shuffle(indices)  # shuffle order

    for i, idx in enumerate(indices):
        if preds[idx] != labels[idx]:
            return i + 1, idx   # add 1 because we start counting from 1

    return len(preds), None  # no failure found (unlikely)


if __name__ == "__main__":
    cache = torch.load("artifacts/cifar10_test_cache.pt", map_location="cpu")
    preds = cache["preds"]
    labels = cache["labels"]

    runs = 20
    all_ttf = []

    for seed in range(runs):
        ttf, idx = random_ttf(preds, labels, seed=seed)
        print(f"[Seed {seed}] TTF = {ttf}  (Failure at index: {idx})")
        all_ttf.append(ttf)

    mean_ttf = sum(all_ttf) / len(all_ttf)
    print(f"\n Mean TTF over {runs} runs: {mean_ttf:.2f}")