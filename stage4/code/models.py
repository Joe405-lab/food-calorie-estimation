"""Models: a from-scratch CNN baseline, a pretrained ResNet18 and a ViT regressor."""
import torch
import torch.nn as nn
import torchvision.models as tv_models


class SimpleCNN(nn.Module):
    """Three conv blocks + global average pooling + one linear output."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.regressor = nn.Linear(128, 1)

    def forward(self, x):
        x = self.features(x)
        return self.regressor(torch.flatten(x, start_dim=1))


class ResNetCalorie(nn.Module):
    """ImageNet ResNet18 with the classifier replaced by Dropout + Linear(512, 1)."""

    def __init__(self, dropout=0.3, pretrained=True):
        super().__init__()
        weights = tv_models.ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = tv_models.resnet18(weights=weights)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, 1))

    def forward(self, x):
        return self.backbone(x)


class VitCalorie(nn.Module):
    """ImageNet ViT-B/16 with the classification head replaced by Dropout + Linear(768, 1).

    Why Base and not the smaller ViT-S? `vit_small_patch16_224` lives in `timm`, and timm pulls
    its weights from huggingface.co, which is unreachable from this network. torchvision ships
    ViT-B/16 and downloads from download.pytorch.org, which works. Base is ~8x larger than
    ResNet18, so on CPU prefer `--img-size 224 --batch-size 16` and fewer epochs.
    """

    def __init__(self, dropout=0.3, pretrained=True):
        super().__init__()
        weights = tv_models.ViT_B_16_Weights.DEFAULT if pretrained else None
        self.backbone = tv_models.vit_b_16(weights=weights)
        in_features = self.backbone.heads.head.in_features
        self.backbone.heads.head = nn.Sequential(nn.Dropout(dropout),
                                                 nn.Linear(in_features, 1))

    def forward(self, x):
        return self.backbone(x)      # (B, 1), same shape contract as the other models


def build_model(name, dropout=0.3, pretrained=True):
    if name == "simplecnn":
        return SimpleCNN()
    if name == "resnet18":
        return ResNetCalorie(dropout=dropout, pretrained=pretrained)
    if name == "vit_b16":
        return VitCalorie(dropout=dropout, pretrained=pretrained)
    raise ValueError("unknown model: %s" % name)


def set_trainable(model, mode):
    """mode='head' freezes the backbone, 'layer4' unfreezes the last block.

    The names come from ResNet; for the transformer the equivalent of `layer4` is
    the last encoder block plus the final LayerNorm.
    """
    if not hasattr(model, "backbone"):
        return

    backbone = model.backbone
    if isinstance(backbone, tv_models.VisionTransformer):
        last = len(backbone.encoder.layers) - 1
        for pname, p in backbone.named_parameters():
            is_head = pname.startswith("heads")
            is_deep = pname.startswith("encoder.ln") or \
                pname.startswith(f"encoder.layers.{last}.")
            p.requires_grad = is_head if mode == "head" else (is_head or is_deep)
        if mode not in ("head", "layer4"):
            raise ValueError(mode)
        return

    for pname, p in backbone.named_parameters():
        if mode == "head":
            p.requires_grad = "fc" in pname
        elif mode == "layer4":
            p.requires_grad = ("layer4" in pname) or ("fc" in pname)
        else:
            raise ValueError(mode)