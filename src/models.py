"""A: ResNet34 classifier, B: ResNet34 U-Net, C: smp.Unet + classification head. All: 3-channel input (gray x3), ImageNet encoder."""
import os

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")  # the Xet download path failed for the resnet34 weights
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F


class Classifier(nn.Module):
    """Same encoder and same head (avgpool, dropout 0.2, linear) as smp's aux head in model C."""

    def __init__(self, weights, n_cls=4):
        super().__init__()
        self.encoder = smp.encoders.get_encoder("resnet34", in_channels=3, depth=5, weights=weights)
        self.drop, self.fc = nn.Dropout(0.2), nn.Linear(self.encoder.out_channels[-1], n_cls)

    def forward(self, x):
        f = self.encoder(x)[-1].mean((2, 3))
        return self.fc(self.drop(f)), None


class SegOnly(nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.net = smp.Unet("resnet34", encoder_weights=weights, in_channels=3, classes=1)

    def forward(self, x):
        return None, self.net(x)


class MultiTask(nn.Module):
    def __init__(self, weights, n_cls=4):
        super().__init__()
        self.net = smp.Unet("resnet34", encoder_weights=weights, in_channels=3, classes=1,
                            aux_params={"classes": n_cls, "pooling": "avg", "dropout": 0.2})

    def forward(self, x):
        seg, cls = self.net(x)
        return cls, seg


def build_model(name, pretrained=True):
    w = "imagenet" if pretrained else None
    return {"A": Classifier, "B": SegOnly, "C": MultiTask}[name](w)


def seg_loss(logits, target, has_mask):
    """Dice + BCE per image, averaged over images with a mask only (has_mask: float {0,1} per image)."""
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none").mean((1, 2, 3))
    p = torch.sigmoid(logits)
    inter, s = (p * target).sum((1, 2, 3)), p.sum((1, 2, 3)) + target.sum((1, 2, 3))
    dice = 1 - (2 * inter + 1) / (s + 1)
    return ((bce + dice) * has_mask).sum() / has_mask.sum().clamp(min=1)


def total_loss(model_name, cls, seg, y, mask, has, lam=1.0):
    if model_name == "A":
        return F.cross_entropy(cls, y)
    if model_name == "B":
        return seg_loss(seg, mask, has)
    return F.cross_entropy(cls, y) + lam * seg_loss(seg, mask, has)
