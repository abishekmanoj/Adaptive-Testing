import torch
import torch.nn as nn
from torchvision import models

class ResNet18Features(nn.Module):
    def __init__(self, num_classes=10, weights_path=None, l2_normalize=True, device="cpu"):
        super().__init__()
        self.backbone = models.resnet18(num_classes=num_classes)
        if weights_path:
            state = torch.load(weights_path, map_location="cpu")
            self.backbone.load_state_dict(state)
        # everything up to (but not including) the final FC
        self.features_part = nn.Sequential(*list(self.backbone.children())[:-1])  # -> [B, 512, 1, 1]
        self.classifier = self.backbone.fc
        self.l2_normalize = l2_normalize
        self.device = torch.device(device)
        self.to(self.device)
        self.eval()

    @torch.no_grad()
    def forward(self, x):
        x = x.to(self.device)
        feats = self.features_part(x).flatten(1)     # [B, 512]
        if self.l2_normalize:
            feats = feats / feats.norm(dim=1, keepdim=True).clamp_min(1e-8)
        logits = self.classifier(feats)              # [B, 10]
        preds = logits.argmax(dim=1)                 # [B]
        return feats, preds, logits