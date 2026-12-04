from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn as nn
import torchvision.models as tvm

LABELS = ("Bumblefoot", "Fowlpox", "Healthy", "coryza", "crd")
IMAGE_SIZE = 224


@dataclass(frozen=True)
class BackboneSpec:
    """Everything needed to build one backbone and find its parts."""

    key: str
    label: str
    builder: Callable[..., nn.Module]
    weights: object


BACKBONES: dict[str, BackboneSpec] = {
    "resnet18": BackboneSpec(
        "resnet18", "ResNet-18", tvm.resnet18, tvm.ResNet18_Weights.DEFAULT),
    "efficientnet_b0": BackboneSpec(
        "efficientnet_b0", "EfficientNet-B0", tvm.efficientnet_b0,
        tvm.EfficientNet_B0_Weights.DEFAULT),
    "mobilenet_v3_small": BackboneSpec(
        "mobilenet_v3_small", "MobileNetV3-Small", tvm.mobilenet_v3_small,
        tvm.MobileNet_V3_Small_Weights.DEFAULT),
}


def backbone_label(key: str) -> str:
    return BACKBONES[key].label


def build_model(key: str, num_classes: int = len(LABELS),
               pretrained: bool = True, dropout: float = 0.2) -> nn.Module:
    """Build a backbone with a fresh ``num_classes``-way head."""
    if key not in BACKBONES:
        raise KeyError(f"Unknown backbone {key!r}; choose from {sorted(BACKBONES)}")
    spec = BACKBONES[key]
    model = spec.builder(weights=spec.weights if pretrained else None)

    if key.startswith("resnet"):
        in_features = model.fc.in_features
        model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, num_classes))
    elif key.startswith("efficientnet"):
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
    elif key.startswith("mobilenet"):
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, num_classes)
    else:  
        raise KeyError(f"No head-replacement rule for {key!r}")
    return model


def head_parameters(model: nn.Module, key: str) -> list[nn.Parameter]:
    """Return the parameters of the new classification head."""
    if key.startswith("resnet"):
        return list(model.fc.parameters())
    if key.startswith("efficientnet"):
        return list(model.classifier.parameters())
    if key.startswith("mobilenet"):
        return list(model.classifier.parameters())
    raise KeyError(f"Unknown backbone {key!r}")  


def last_block(model: nn.Module, key: str) -> nn.Module:
    """Return the final convolutional block of the feature extractor."""
    if key.startswith("resnet"):
        return model.layer4
    return model.features[-1]


def configure_trainable(model: nn.Module, key: str, mode: str = "frozen") -> None:
    """Freeze everything, then unfreeze according to ``mode``."""
    if mode not in {"frozen", "last_block", "full"}:
        raise ValueError(f"mode must be frozen|last_block|full, got {mode!r}")

    for parameter in model.parameters():
        parameter.requires_grad_(mode == "full")

    for parameter in head_parameters(model, key):
        parameter.requires_grad_(True)
    if mode in {"last_block", "full"}:
        for parameter in last_block(model, key).parameters():
            parameter.requires_grad_(True)


def parameter_groups(model: nn.Module, key: str, backbone_lr: float,
                     head_lr: float, weight_decay: float) -> list[dict]:
    """AdamW parameter groups: a smaller LR for pretrained weights."""
    head_ids = {id(p) for p in head_parameters(model, key)}
    head, backbone = [], []
    for parameter in model.parameters():
        if not parameter.requires_grad:
            continue
        (head if id(parameter) in head_ids else backbone).append(parameter)
    groups = []
    if backbone:
        groups.append({"params": backbone, "lr": backbone_lr,
                       "weight_decay": weight_decay, "name": "backbone"})
    if head:
        groups.append({"params": head, "lr": head_lr,
                       "weight_decay": weight_decay, "name": "head"})
    return groups


def counts(model: nn.Module) -> dict[str, int]:
    """Total and trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(trainable)}


class FeatureExtractor(nn.Module):
    """Frozen backbone that returns the pooled penultimate representation."""

    def __init__(self, key: str, pretrained: bool = True) -> None:
        super().__init__()
        if key not in BACKBONES:
            raise KeyError(f"Unknown backbone {key!r}")
        model = BACKBONES[key].builder(
            weights=BACKBONES[key].weights if pretrained else None)
        if key.startswith("resnet"):
            self.body = nn.Sequential(*list(model.children())[:-1])
        else:
            self.body = nn.Sequential(model.features, model.avgpool)
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        self.eval()

    @torch.inference_mode()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.flatten(self.body(x), 1)
