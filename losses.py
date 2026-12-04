from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, weight: torch.Tensor | None = None,
                 label_smoothing: float = 0.0) -> None:
        super().__init__()
        if gamma < 0:
            raise ValueError("gamma must be non-negative")
        self.gamma = float(gamma)
        self.label_smoothing = float(label_smoothing)
        self.register_buffer("weight", weight if weight is not None
                             else torch.ones(1))

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        log_prob = F.log_softmax(logits, dim=1)
        log_pt = log_prob.gather(1, target.unsqueeze(1)).squeeze(1)
        pt = log_pt.exp()
        if self.weight.numel() > 1:
            alpha = self.weight.to(logits.device)[target]
        else:
            alpha = 1.0
        loss = -alpha * (1.0 - pt).pow(self.gamma) * log_pt

        if self.label_smoothing > 0:
            smooth = -log_prob.mean(dim=1)
            loss = (1 - self.label_smoothing) * loss + self.label_smoothing * smooth
        return loss.mean()


def build_criterion(loss_name: str, class_weights: torch.Tensor | None,
                    gamma: float = 2.0, label_smoothing: float = 0.0):
    """Return the training criterion named in the run specification."""
    if loss_name == "ce":
        return nn.CrossEntropyLoss(weight=class_weights,
                                   label_smoothing=label_smoothing)
    if loss_name == "focal":
        return FocalLoss(gamma=gamma, weight=class_weights,
                         label_smoothing=label_smoothing)
    raise ValueError(f"Unknown loss {loss_name!r}; choose ce or focal")


def sampler_weights(labels: np.ndarray) -> torch.Tensor:
    """Per-sample weights that equalise class frequency (inverse class count)."""
    counts = np.bincount(labels, minlength=int(labels.max()) + 1).astype(float)
    per_class = np.where(counts > 0, 1.0 / np.maximum(counts, 1.0), 0.0)
    return torch.as_tensor(per_class[labels], dtype=torch.double)


def expected_calibration_error(probabilities: np.ndarray, y_true: np.ndarray,
                               n_bins: int = 15) -> tuple[float, list[dict]]:
    """Top-label ECE and the reliability table behind it."""
    confidence = probabilities.max(axis=1)
    predictions = probabilities.argmax(axis=1)
    correct = (predictions == y_true).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    ece = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        in_bin = (confidence > low) & (confidence <= high)
        count = int(in_bin.sum())
        if count == 0:
            rows.append({"bin_low": round(float(low), 3),
                         "bin_high": round(float(high), 3),
                         "count": 0, "mean_confidence": None,
                         "accuracy": None, "gap": None})
            continue
        mean_confidence = float(confidence[in_bin].mean())
        accuracy = float(correct[in_bin].mean())
        gap = abs(mean_confidence - accuracy)
        ece += count / len(y_true) * gap
        rows.append({"bin_low": round(float(low), 3),
                     "bin_high": round(float(high), 3),
                     "count": count,
                     "mean_confidence": round(mean_confidence, 4),
                     "accuracy": round(accuracy, 4),
                     "gap": round(gap, 4)})
    return float(ece), rows


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def negative_log_likelihood(probabilities: np.ndarray, y_true: np.ndarray) -> float:
    clipped = np.clip(probabilities[np.arange(len(y_true)), y_true], 1e-12, 1.0)
    return float(-np.log(clipped).mean())
