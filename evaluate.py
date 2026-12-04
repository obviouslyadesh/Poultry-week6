from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

DISEASE_LABELS = ("Bumblefoot", "Fowlpox", "coryza", "crd")


def bootstrap_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str],
                       n_boot: int = 500, seed: int = 42) -> dict:
    if n_boot <= 0 or len(y_true) == 0:
        return {"low": None, "high": None, "n_boot": 0}
    rng = np.random.default_rng(seed)
    scores = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        scores.append(f1_score(y_true[idx], y_pred[idx], labels=labels,
                               average="macro", zero_division=0))
    low, high = np.percentile(scores, [2.5, 97.5])
    return {"low": float(low), "high": float(high), "n_boot": n_boot}


def compute_metrics(y_true, y_pred, labels: list[str], n_boot: int = 500,
                    seed: int = 42) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0)
    per_class = {
        label: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i, label in enumerate(labels)
    }
    disease_idx = [i for i, label in enumerate(labels) if label in DISEASE_LABELS]
    healthy_idx = [i for i, label in enumerate(labels) if label == "Healthy"]
    ci = bootstrap_macro_f1(y_true, y_pred, labels, n_boot=n_boot, seed=seed)
    return {
        "n": int(len(y_true)),
        "labels": list(labels),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro",
                                   zero_division=0)),
        "macro_f1_ci95": [ci["low"], ci["high"]],
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted",
                                      zero_division=0)),
        "disease_recall_macro": float(np.mean([recall[i] for i in disease_idx]))
        if disease_idx else None,
        "healthy_precision": float(precision[healthy_idx[0]]) if healthy_idx else None,
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def plot_confusion(metrics: dict, labels: list[str], path: Path, title: str) -> None:
    matrix = np.asarray(metrics["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=25, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    threshold = matrix.max() / 2 if matrix.size else 0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, f"{matrix[i, j]:,}", ha="center", va="center",
                    color="white" if matrix[i, j] > threshold else "#222222", fontsize=9)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_per_class(per_class_by_model: dict[str, dict], labels: list[str],
                   path: Path) -> None:
    metrics = (("precision", "Precision", "#3b6ea5"),
               ("recall", "Recall", "#4c9f70"),
               ("f1", "F1", "#e08a3c"))
    x = np.arange(len(labels))
    width = 0.25
    fig, axes = plt.subplots(1, len(per_class_by_model),
                             figsize=(4.4 * len(per_class_by_model), 4.4),
                             sharey=True, squeeze=False)
    for ax, (model_name, per_class) in zip(axes[0], per_class_by_model.items()):
        for offset, (metric, label, color) in zip((-1, 0, 1), metrics):
            values = [per_class[class_name][metric] for class_name in labels]
            ax.bar(x + offset * width, values, width, label=label, color=color)
        ax.set_xticks(x, labels, rotation=25, ha="right")
        ax.set_ylim(0, 1.02)
        ax.set_title(model_name, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("Score")
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="lower center", ncol=3, frameon=False)
    fig.suptitle("Per-class performance on the validation split")
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def write_metrics(metrics: dict, path: Path) -> None:
    path.write_text(json.dumps(metrics, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True,
                        help="CSV with y_true and y_pred columns")
    parser.add_argument("--out", type=Path, default=Path("reports/eval"))
    parser.add_argument("--labels", default="Bumblefoot,Fowlpox,Healthy,coryza,crd")
    parser.add_argument("--bootstrap", type=int, default=500)
    args = parser.parse_args()

    frame = pd.read_csv(args.predictions)
    missing = {"y_true", "y_pred"} - set(frame.columns)
    if missing:
        raise SystemExit(f"Predictions CSV missing columns: {sorted(missing)}")
    labels = [label.strip() for label in args.labels.split(",") if label.strip()]
    metrics = compute_metrics(frame["y_true"], frame["y_pred"], labels,
                              n_boot=args.bootstrap)
    args.out.mkdir(parents=True, exist_ok=True)
    write_metrics(metrics, args.out / "metrics.json")
    plot_confusion(metrics, labels, args.out / "confusion_matrix.png",
                   "Confusion matrix")
    print(json.dumps({k: metrics[k] for k in
                      ("n", "accuracy", "balanced_accuracy", "macro_f1",
                       "macro_f1_ci95", "disease_recall_macro", "healthy_precision")},
                     indent=2))


if __name__ == "__main__":
    main()
