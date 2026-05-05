import os
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from feature_extractor import ResNet18Features  

def main():
    weights_path = "models/resnet18_cifar.pth"
    out_dir = "artifacts"           
    batch_size = 256
    num_workers = 2
    device = "cuda" if torch.cuda.is_available() else "cpu"

    os.makedirs(out_dir, exist_ok=True)


    test_tfms = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.4914, 0.4822, 0.4465),
                             std=(0.2470, 0.2435, 0.2616))
    ])
    testset = datasets.CIFAR10(root="data", train=False, download=True, transform=test_tfms)
    testloader = DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    model = ResNet18Features(
        num_classes=10,
        weights_path=weights_path,
        l2_normalize=True,   
        device=device
    )


    N = len(testset)         
    D = 512                  
    features = torch.empty((N, D), dtype=torch.float32)
    preds    = torch.empty((N,), dtype=torch.long)
    labels   = torch.empty((N,), dtype=torch.long)

    model.eval()
    idx_start = 0
    with torch.no_grad():
        for images, y in testloader:
            bsz = images.size(0)
            feats, yhat, _ = model(images)  
            features[idx_start:idx_start+bsz] = feats.cpu()
            preds[idx_start:idx_start+bsz]    = yhat.cpu()
            labels[idx_start:idx_start+bsz]   = y
            idx_start += bsz

    
    test_acc = (preds == labels).float().mean().item() * 100.0
    print(f"Saved features for {N} samples. Test accuracy from cache = {test_acc:.2f}%")

    
    torch.save({
        "features": features,   
        "preds": preds,         
        "labels": labels,       
        "l2_normalized": True,
    }, os.path.join(out_dir, "cifar10_test_cache.pt"))

if __name__ == "__main__":
    main()