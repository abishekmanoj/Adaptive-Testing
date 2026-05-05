# smoke_test_feature_extractor.py
import torch
from torchvision import datasets, transforms
from src.feature_extractor import ResNet18Features

# Use the SAME normalization you used for training. CIFAR-10 default is:
test_tfms = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.4914, 0.4822, 0.4465),
                         std=(0.2470, 0.2435, 0.2616))
])

testset = datasets.CIFAR10(root="data", train=False, download=True, transform=test_tfms)
testloader = torch.utils.data.DataLoader(testset, batch_size=64, shuffle=False, num_workers=2)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = ResNet18Features(num_classes=10,
                         weights_path="models/resnet18_cifar.pth",
                         l2_normalize=True,
                         device=device)

images, labels = next(iter(testloader))
feats, preds, logits = model(images)

print("Features shape:", feats.shape)   # expect [64, 512]
print("Preds shape:", preds.shape)      # expect [64]
print("Logits shape:", logits.shape)    # expect [64, 10]
print("Sample preds:", preds[:10].tolist())
print("Sample labels:", labels[:10].tolist())