# src/evaluate_adaptive.py
import torch
import random

def compute_min_distances(exec_feats, cand_feats):
    """
    For each candidate, compute its distance to all executed features,
    return the minimum distance to any executed feature.
    """
    # cdist returns [N_cand, N_exec]
    dists = torch.cdist(cand_feats, exec_feats, p=2)  
    min_dists, _ = dists.min(dim=1)                   
    return min_dists

def adaptive_ttf(features, preds, labels, candidate_batch=256, max_steps=10000, seed=0):
    """
    Adaptive testing until first failure.

    Returns:
        ttf (int): steps until first failure
        fail_index (int): index of failed image
    """
    torch.manual_seed(seed)
    random.seed(seed)

    N = features.shape[0]
    all_indices = list(range(N))
    random.shuffle(all_indices)

    
    executed = []
    for idx in all_indices:
        if preds[idx] == labels[idx]:
            executed.append(idx)
            break

    if not executed:
        return 1, None  

    remaining = [i for i in all_indices if i not in executed]
    exec_feats = features[executed]  
    steps = 1

    while steps < max_steps and remaining:
        batch = remaining[:candidate_batch]
        cand_feats = features[batch]  

        min_dists = compute_min_distances(exec_feats, cand_feats)

        best_idx_in_batch = torch.argmax(min_dists).item()
        pick_idx = batch[best_idx_in_batch]

        if preds[pick_idx] != labels[pick_idx]:
            return steps + 1, pick_idx  

        executed.append(pick_idx)
        exec_feats = torch.vstack([exec_feats, features[pick_idx].unsqueeze(0)])
        remaining.remove(pick_idx)
        steps += 1

    return steps, None  


if __name__ == "__main__":
    cache = torch.load("artifacts/cifar10_test_cache.pt", map_location="cpu")
    features = cache["features"]
    preds    = cache["preds"]
    labels   = cache["labels"]

    runs = 20
    all_ttf = []

    for seed in range(runs):
        ttf, fail_idx = adaptive_ttf(features, preds, labels, seed=seed)
        print(f"[Seed {seed}] TTF = {ttf}  (Failure at index: {fail_idx})")
        all_ttf.append(ttf)

    mean_ttf = sum(all_ttf) / len(all_ttf)
    print(f"\n Mean Adaptive TTF over {runs} runs: {mean_ttf:.2f}")