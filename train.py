from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import LABEL_TO_INDEX, load_manifest, select
from evaluate import compute_metrics, plot_confusion, plot_per_class
from losses import (build_criterion, expected_calibration_error,
                    negative_log_likelihood, sampler_weights, softmax)
from models import (LABELS, backbone_label, build_model, configure_trainable,
                    counts, parameter_groups)

import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image, ImageEnhance, ImageFilter
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
STAGES = ("ablate", "analyse", "report")
WEEK3_LOG = Path("reports/week3/experiment_log.csv")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", default="ablate", choices=(*STAGES, "all"))
    parser.add_argument("--config", type=Path, default=Path("configs/week4.json"))
    parser.add_argument("--only", default="", help="Comma-separated run tags")
    parser.add_argument("--device", default="auto", help="auto | mps | cuda | cpu")
    parser.add_argument("--data-root", type=Path, default=None,
                        help="Override data.data_root (dataset lives outside this repo)")
    return parser.parse_args()


def load_config(path: Path) -> dict:
    if not path.exists():
        raise SystemExit(f"Missing config {path}")
    return json.loads(path.read_text())


def pick_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class ManifestDataset(torch.utils.data.Dataset):
    """Images addressed by the manifest; returns the row index for alignment."""

    def __init__(self, frame: pd.DataFrame, root: Path, transform) -> None:
        self.paths = frame["path"].tolist()
        self.labels = frame["label"].map(LABEL_TO_INDEX).to_numpy(dtype=np.int64)
        self.root = root
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        with Image.open(self.root / self.paths[index]) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, int(self.labels[index]), index


def build_transforms(size: int, augment: str) -> tuple[object, object]:
    normalise = T.Normalize(MEAN, STD)
    valid = T.Compose([T.Resize((size, size), antialias=True),
                       T.ToTensor(), normalise])
    if augment == "none":
        train = T.Compose([T.Resize((size, size), antialias=True),
                           T.ToTensor(), normalise])
    else:
        train = T.Compose([
            T.RandomResizedCrop(size, scale=(0.65, 1.0), ratio=(0.85, 1.18),
                                antialias=True),
            T.RandomHorizontalFlip(),
            T.RandomRotation(12),
            T.ColorJitter(0.2, 0.2, 0.2, 0.03),
            T.ToTensor(), normalise,
        ])
    return train, valid


def make_loader(frame: pd.DataFrame, root: Path, transform, batch_size: int,
                shuffle: bool, num_workers: int, seed: int, sampler=None):
    dataset = ManifestDataset(frame, root, transform)
    if sampler is not None:
        return torch.utils.data.DataLoader(
            dataset, batch_size=batch_size, sampler=sampler,
            num_workers=num_workers, drop_last=False)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle,
        num_workers=num_workers, generator=generator if shuffle else None,
        drop_last=False)


@torch.inference_mode()
def predict_logits(model: nn.Module, loader, device: torch.device) -> np.ndarray:
    """Raw logits in dataset (index) order."""
    model.eval()
    logits = np.zeros((len(loader.dataset), len(LABELS)), dtype=float)
    for images, _, indices in loader:
        logits[indices.numpy()] = model(images.to(device)).cpu().numpy()
    return logits


def cosine_with_warmup(optimizer, total_steps: int, warmup_steps: int):
    def factor(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def run_training(run: dict, cfg: dict, frames: dict, root: Path,
                 device: torch.device, out_dir: Path) -> dict:
    key = run["backbone"]
    size = int(run["img_size"])
    seed = int(run["seed"])
    seed_everything(seed)

    train_frame, valid_frame = frames["train"], frames["valid"]
    train_tf, valid_tf = build_transforms(size, run["augment"])
    num_workers = int(cfg["data"].get("num_workers", 0))
    y_train = train_frame["label"].map(LABEL_TO_INDEX).to_numpy(dtype=np.int64)

    sampler = None
    if run["sampler"] == "weighted":
        sampler = torch.utils.data.WeightedRandomSampler(
            sampler_weights(y_train), num_samples=len(train_frame),
            replacement=True, generator=torch.Generator().manual_seed(seed))

    train_loader = make_loader(train_frame, root, train_tf,
                               int(run["batch_size"]), True, num_workers, seed,
                               sampler=sampler)
    valid_loader = make_loader(valid_frame, root, valid_tf, 128, False,
                               num_workers, seed)

    model = build_model(key, len(LABELS), pretrained=True,
                        dropout=float(run.get("dropout", 0.2)))
    configure_trainable(model, key, run["unfreeze"])
    model.to(device)
    parameter_counts = counts(model)

    class_weights = None
    if run["class_weights"]:
        balanced = compute_class_weight("balanced", classes=np.arange(len(LABELS)),
                                        y=y_train)
        class_weights = torch.tensor(balanced, dtype=torch.float32, device=device)
    criterion = build_criterion(run["loss"], class_weights,
                                gamma=float(run.get("focal_gamma", 2.0)))

    optimizer = torch.optim.AdamW(parameter_groups(
        model, key, backbone_lr=float(run["lr"]), head_lr=float(run["head_lr"]),
        weight_decay=float(run["weight_decay"])))
    epochs = int(run["epochs"])
    total_steps = len(train_loader) * epochs
    warmup_steps = int(len(train_loader) * float(run.get("warmup_epochs", 1.0)))
    scheduler = cosine_with_warmup(optimizer, total_steps, warmup_steps)

    y_valid = valid_frame["label"].map(LABEL_TO_INDEX).to_numpy(dtype=np.int64)
    clean_mask = ~valid_frame["in_cross_split_cluster"].to_numpy(dtype=bool)
    names = np.array(LABELS, dtype=object)

    best_state = copy.deepcopy(model.state_dict())
    best_macro_f1 = -1.0
    best_epoch = 0
    epochs_without_gain = 0
    history: list[dict] = []
    started = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss, seen = 0.0, 0
        for images, targets, _ in train_loader:
            images, targets = images.to(device), targets.to(device)
            loss = criterion(model(images), targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            running_loss += loss.item() * images.size(0)
            seen += images.size(0)

        logits = predict_logits(model, valid_loader, device)
        probabilities = softmax(logits)
        predictions = probabilities.argmax(axis=1)
        val_metrics = compute_metrics(names[y_valid], names[predictions],
                                      list(LABELS), n_boot=0)
        clean_metrics = compute_metrics(names[y_valid][clean_mask],
                                        names[predictions][clean_mask],
                                        list(LABELS), n_boot=0)
        ece, _ = expected_calibration_error(probabilities, y_valid)
        history.append({
            "tag": run["tag"], "epoch": epoch,
            "train_loss": round(running_loss / max(seen, 1), 4),
            "val_macro_f1": round(val_metrics["macro_f1"], 4),
            "val_clean_macro_f1": round(clean_metrics["macro_f1"], 4),
            "val_ece": round(ece, 4),
            "seconds": round(time.time() - started, 1),
        })
        print(f"    epoch {epoch:2d}/{epochs} loss {running_loss / max(seen, 1):.3f} "
              f"val macro-F1 {val_metrics['macro_f1']:.3f} "
              f"(clean {clean_metrics['macro_f1']:.3f}) "
              f"[{time.time() - started:.0f}s]", flush=True)

        if val_metrics["macro_f1"] > best_macro_f1 + 1e-4:
            best_macro_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_gain = 0
        else:
            epochs_without_gain += 1
            if epochs_without_gain >= int(run.get("patience", 4)):
                print(f"    early stop at epoch {epoch}", flush=True)
                break

    model.load_state_dict(best_state)
    logits = predict_logits(model, valid_loader, device)
    checkpoints = out_dir / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(), "labels": list(LABELS),
        "backbone": key, "img_size": size, "config": run,
        "best_epoch": best_epoch, "val_macro_f1": best_macro_f1,
    }, checkpoints / f"{run['tag']}.pt")
    return {
        "logits": logits, "history": history,
        "elapsed": time.time() - started, "best_epoch": best_epoch,
        "epochs_run": len(history), "parameters": parameter_counts,
    }


def per_class_recall(metrics: dict, label: str) -> float | None:
    entry = metrics["per_class"].get(label)
    return None if entry is None else float(entry["recall"])


def score_probabilities(probabilities: np.ndarray, valid_frame: pd.DataFrame,
                        bootstrap: int, seed: int = 42) -> dict:
    names = np.array(LABELS, dtype=object)
    y_true = valid_frame["label"].map(LABEL_TO_INDEX).to_numpy(dtype=np.int64)
    predictions = probabilities.argmax(axis=1)
    clean_mask = ~valid_frame["in_cross_split_cluster"].to_numpy(dtype=bool)
    metrics = compute_metrics(names[y_true], names[predictions], list(LABELS),
                              n_boot=bootstrap, seed=seed)
    clean = compute_metrics(names[y_true][clean_mask], names[predictions][clean_mask],
                            list(LABELS), n_boot=0)
    ece, _ = expected_calibration_error(probabilities, y_true)
    return {
        "metrics": metrics, "clean_macro_f1": clean["macro_f1"], "ece": ece,
        "mean_confidence": float(probabilities.max(axis=1).mean()),
        "nll": negative_log_likelihood(probabilities, y_true),
        "predictions": predictions, "y_true": y_true,
    }


def save_predictions(frame: pd.DataFrame, probabilities: np.ndarray,
                     path: Path) -> None:
    predictions = probabilities.argmax(axis=1)
    output = pd.DataFrame({
        "path": frame["path"].to_numpy(),
        "in_cross_split_cluster": frame["in_cross_split_cluster"].to_numpy(),
        "y_true": frame["label"].to_numpy(),
        "y_pred": [LABELS[i] for i in predictions],
        "confidence": probabilities.max(axis=1),
    })
    for i, label in enumerate(LABELS):
        output[f"p_{label}"] = probabilities[:, i]
    output.to_csv(path, index=False)


def save_run(run: dict, scored: dict, outcome: dict, cfg: dict,
             out_dir: Path) -> dict:
    metrics = scored["metrics"]
    predictions_dir = out_dir / "predictions"
    predictions_dir.mkdir(parents=True, exist_ok=True)
    save_predictions(cfg["_valid_frame"], softmax(outcome["logits"]),
                     predictions_dir / f"{run['tag']}_valid.csv")

    row = {
        "tag": run["tag"], "model": backbone_label(run["backbone"]),
        "backbone": run["backbone"], "loss": run["loss"],
        "focal_gamma": float(run.get("focal_gamma", 0.0)) if run["loss"] == "focal" else 0.0,
        "sampler": run["sampler"], "class_weights": bool(run["class_weights"]),
        "unfreeze": run["unfreeze"], "augment": run["augment"],
        "img_size": int(run["img_size"]), "epochs_requested": int(run["epochs"]),
        "epochs_run": outcome["epochs_run"], "best_epoch": outcome["best_epoch"],
        "lr": float(run["lr"]), "head_lr": float(run["head_lr"]),
        "batch_size": int(run["batch_size"]), "seed": int(run["seed"]),
        "n": metrics["n"], "accuracy": metrics["accuracy"],
        "balanced_accuracy": metrics["balanced_accuracy"],
        "macro_f1": metrics["macro_f1"],
        "macro_f1_ci_low": metrics["macro_f1_ci95"][0],
        "macro_f1_ci_high": metrics["macro_f1_ci95"][1],
        "disease_recall_macro": metrics["disease_recall_macro"],
        "healthy_precision": metrics["healthy_precision"],
        "coryza_recall": per_class_recall(metrics, "coryza"),
        "fowlpox_recall": per_class_recall(metrics, "Fowlpox"),
        "bumblefoot_recall": per_class_recall(metrics, "Bumblefoot"),
        "crd_recall": per_class_recall(metrics, "crd"),
        "healthy_recall": per_class_recall(metrics, "Healthy"),
        "ece": scored["ece"], "nll": scored["nll"],
        "mean_confidence": scored["mean_confidence"],
        "macro_f1_clean_valid": scored["clean_macro_f1"],
        "trainable_parameters": outcome["parameters"]["trainable"],
        "train_seconds": round(outcome["elapsed"], 1),
    }
    runs_dir = out_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    (runs_dir / f"{run['tag']}.json").write_text(json.dumps({
        "tag": run["tag"], "config": run, "metrics": metrics,
        "clean_macro_f1": scored["clean_macro_f1"], "ece": scored["ece"],
        "nll": scored["nll"],
        "train_seconds": round(outcome["elapsed"], 1),
        "best_epoch": outcome["best_epoch"],
        "parameters": outcome["parameters"],
    }, indent=2))
    return row


def append_log(rows: list[dict], path: Path) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    if path.exists():
        existing = pd.read_csv(path)
        existing = existing[~existing["tag"].isin(frame["tag"])]
        frame = pd.concat([existing, frame], ignore_index=True)
    frame = frame.sort_values("tag").reset_index(drop=True)
    frame.to_csv(path, index=False)
    return frame


def save_curves(histories: dict[str, list[dict]], path: Path) -> None:
    rows = [row for history in histories.values() for row in history]
    if row := rows:
        pd.DataFrame(row).to_csv(path, index=False)


def load_selected_model(tag: str, out_dir: Path, device: torch.device):
    path = out_dir / "checkpoints" / f"{tag}.pt"
    if not path.exists():
        raise SystemExit(f"Missing checkpoint {path}; run --stage ablate first.")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(payload["backbone"], len(LABELS), pretrained=False,
                        dropout=float(payload["config"].get("dropout", 0.2)))
    model.load_state_dict(payload["state_dict"])
    model.to(device).eval()
    return model, payload


def select_run(log: pd.DataFrame, cfg: dict) -> str:
    configured = cfg["week4"].get("select_tag") or "auto"
    if configured != "auto":
        return str(configured)
    ranked = log.sort_values(["macro_f1", "disease_recall_macro"],
                             ascending=False)
    return str(ranked.iloc[0]["tag"])


# --- perturbation and TTA views ------------------------------------------------

def pil_view(name: str, size: int):
    """A PIL-level view, applied before resize and normalisation."""
    if name == "identity":
        return lambda image: image
    if name == "hflip":
        return lambda image: image.transpose(Image.FLIP_LEFT_RIGHT)
    if name == "bright_up":
        return lambda image: ImageEnhance.Brightness(image).enhance(1.20)
    if name == "bright_down":
        return lambda image: ImageEnhance.Brightness(image).enhance(0.80)
    if name == "zoom_in":
        return lambda image: image.crop((int(image.width * 0.07),
                                         int(image.height * 0.07),
                                         int(image.width * 0.93),
                                         int(image.height * 0.93))).resize(
            (image.width, image.height), Image.Resampling.BILINEAR)
    if name == "contrast_down":
        return lambda image: ImageEnhance.Contrast(image).enhance(0.75)
    if name == "rotate_10":
        return lambda image: image.rotate(10, resample=Image.Resampling.BILINEAR)

    raise ValueError(f"Unknown view {name!r}")


def build_perturbation(name: str, severity: str, size: int):
    """PIL-level corruptions used in the robustness probe."""
    if name == "brightness":
        factor = {"mild": 0.80, "severe": 0.55}[severity]
        step = lambda image: ImageEnhance.Brightness(image).enhance(factor)
    elif name == "blur":
        radius = {"mild": 1.0, "severe": 2.5}[severity]
        step = lambda image: image.filter(ImageFilter.GaussianBlur(radius))
    elif name == "jpeg":
        quality = {"mild": 50, "severe": 20}[severity]

        def step(image):
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=quality)
            buffer.seek(0)
            return Image.open(buffer).convert("RGB")
    elif name == "crop":
        keep = {"mild": 0.85, "severe": 0.65}[severity]

        def step(image):
            width, height = image.size
            left = int(width * (1 - keep) / 2)
            top = int(height * (1 - keep) / 2)
            return image.crop((left, top, int(width * keep + left),
                               int(height * keep + top))).resize(
                (width, height), Image.Resampling.BILINEAR)
    else:
        raise ValueError(f"Unknown perturbation {name!r}")
    return step


def predict_views(model, frame: pd.DataFrame, root: Path, size: int,
                  device: torch.device, num_workers: int,
                  views: list[str]) -> dict[str, np.ndarray]:
    probabilities = {}
    _, valid_tf = build_transforms(size, "none")
    for name in views:
        view_tf = T.Compose([
            T.Lambda(lambda image, fn=pil_view(name, size): fn(image)),
            valid_tf,
        ])
        loader = make_loader(frame, root, view_tf, 128, False, num_workers, 0)
        probabilities[name] = softmax(predict_logits(model, loader, device))
    return probabilities


# --- calibration ---------------------------------------------------------------

def fit_temperature(logits: np.ndarray, y_true: np.ndarray) -> float:
    """Fit a single temperature by minimising validation NLL (LBFGS)."""
    z = torch.tensor(logits, dtype=torch.float64)
    y = torch.tensor(y_true, dtype=torch.long)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100,
                                  line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        # Bound the temperature so a separable toy batch cannot drive T to zero.
        temperature = torch.exp(log_t).clamp(0.05, 10.0)
        loss = nn.functional.cross_entropy(z / temperature, y)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(torch.exp(log_t).clamp(0.05, 10.0).item())


def calibration_report(logits: np.ndarray, y_true: np.ndarray,
                       n_bins: int, n_folds: int) -> dict:
    """Temperature scaling with cross-fitted held-out probabilities.

    A temperature fitted and evaluated on the same 409 images would overstate
    the gain, so the calibration curve is scored with temperatures fitted on
    four folds and applied to the fifth.
    """
    base = softmax(logits)
    ece_before, table_before = expected_calibration_error(base, y_true, n_bins)
    nll_before = negative_log_likelihood(base, y_true)

    temperature = fit_temperature(logits, y_true)
    full = softmax(logits / temperature)
    ece_full, table_full = expected_calibration_error(full, y_true, n_bins)

    cross_fitted = np.zeros_like(base)
    splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    fold_temperatures = []
    for fit_idx, hold_idx in splitter.split(logits, y_true):
        fold_t = fit_temperature(logits[fit_idx], y_true[fit_idx])
        fold_temperatures.append(fold_t)
        cross_fitted[hold_idx] = softmax(logits[hold_idx] / fold_t)
    ece_after, table_after = expected_calibration_error(cross_fitted, y_true, n_bins)
    nll_after = negative_log_likelihood(cross_fitted, y_true)
    return {
        "temperature": temperature,
        "fold_temperatures": fold_temperatures,
        "temperature_mean": float(np.mean(fold_temperatures)),
        "temperature_sd": float(np.std(fold_temperatures)),
        "ece_before": ece_before, "ece_after": ece_after,
        "ece_before_in_sample": ece_full,
        "nll_before": nll_before, "nll_after": nll_after,
        "mean_confidence_before": float(base.max(axis=1).mean()),
        "mean_confidence_after": float(cross_fitted.max(axis=1).mean()),
        "reliability_before": table_before, "reliability_after": table_after,
        "cross_fitted_probabilities": cross_fitted,
    }


# --- Grad-CAM ------------------------------------------------------------------

def denormalise(tensor: torch.Tensor) -> np.ndarray:
    array = tensor.detach().cpu().numpy().transpose(1, 2, 0)
    array = array * np.array(STD) + np.array(MEAN)
    return np.clip(array, 0.0, 1.0)


def gradcam(model: nn.Module, image: torch.Tensor, target: int,
            layer: nn.Module) -> np.ndarray:
    """Single-image Grad-CAM over the last convolutional feature map."""
    activations: dict[str, torch.Tensor] = {}
    gradients: dict[str, torch.Tensor] = {}

    def forward_hook(_module, _inputs, output):
        activations["value"] = output

    def backward_hook(_module, _grad_input, grad_output):
        gradients["value"] = grad_output[0]

    handle_f = layer.register_forward_hook(forward_hook)
    handle_b = layer.register_full_backward_hook(backward_hook)
    try:
        model.zero_grad(set_to_none=True)
        logits = model(image)
        logits[0, target].backward()
    finally:
        handle_f.remove()
        handle_b.remove()

    weights = gradients["value"].mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * activations["value"]).sum(dim=1, keepdim=True))
    cam = torch.nn.functional.interpolate(
        cam, size=image.shape[-2:], mode="bilinear", align_corners=False)
    cam = cam[0, 0]
    cam = cam - cam.min()
    cam = cam / cam.clamp_min(1e-8).max()
    return cam.detach().cpu().numpy()


def plot_gradcam_grid(entries: list[dict], model: nn.Module, root: Path,
                      size: int, device: torch.device, path: Path,
                      title: str, columns: int = 3) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not entries:
        return
    rows = int(math.ceil(len(entries) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(3.1 * columns, 3.4 * rows),
                             squeeze=False)
    _, valid_tf = build_transforms(size, "none")
    layer = model.features[-1]
    for ax in axes.ravel():
        ax.axis("off")
    for ax, entry in zip(axes.ravel(), entries):
        with Image.open(root / entry["path"]) as image:
            pil = image.convert("RGB")
            tensor = valid_tf(pil).unsqueeze(0).to(device)
        cam = gradcam(model, tensor, int(entry["cam_target"]), layer)
        display = denormalise(tensor[0])
        ax.imshow(display)
        ax.imshow(cam, cmap="jet", alpha=0.45)
        ax.set_title(f"true {entry['true']} / pred {entry['pred']}", fontsize=8)
        ax.axis("off")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# --- report tables -------------------------------------------------------------

def markdown_table(frame: pd.DataFrame) -> str:
    headers = list(frame.columns)
    lines = ["| " + " | ".join(headers) + " |",
             "| " + " | ".join("---" for _ in headers) + " |"]
    for row in frame.itertuples(index=False):
        cells = []
        for value in row:
            if isinstance(value, float):
                cells.append(f"{value:.3f}")
            elif isinstance(value, (int, np.integer)):
                cells.append(f"{value:,}")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def plot_method_comparison(ablation: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ordered = ablation.sort_values("macro_f1")
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(ordered) + 1.8))
    bars = ax.barh(ordered["tag"], ordered["macro_f1"], color="#3b6ea5")
    for bar, low, high in zip(bars, ordered["macro_f1_ci_low"],
                              ordered["macro_f1_ci_high"]):
        ax.errorbar(bar.get_width(), bar.get_y() + bar.get_height() / 2,
                    xerr=[[max(bar.get_width() - low, 0)],
                          [max(high - bar.get_width(), 0)]],
                    fmt="none", ecolor="#222222", capsize=3, linewidth=1)
        ax.text(min(high + 0.008, 0.995), bar.get_y() + bar.get_height() / 2,
                f"{bar.get_width():.3f}", va="center", fontsize=9)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Validation macro F1 (95% bootstrap CI)")
    ax.set_title("Week 4 imbalance ablation")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_rare_class_recall(ablation: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = np.arange(len(ablation))
    width = 0.26
    fig, ax = plt.subplots(figsize=(8.6, 4.0))
    for offset, (column, label, colour) in zip(
            (-1, 0, 1),
            (("coryza_recall", "coryza", "#3b6ea5"),
             ("fowlpox_recall", "Fowlpox", "#e08a3c"),
             ("disease_recall_macro", "All disease", "#4c9f70"))):
        ax.bar(x + offset * width, ablation[column], width, label=label,
               color=colour)
    ax.set_xticks(x, ablation["tag"], rotation=15, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Validation recall")
    ax.set_title("Rare-class recall by imbalance strategy")
    ax.legend(frameon=False, ncol=3, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_reliability(calibration: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    ax.plot([0, 1], [0, 1], linestyle="--", color="#888888", label="Perfect")
    for key, label, colour in (("reliability_before", "Uncalibrated", "#b5442e"),
                               ("reliability_after", "Temperature scaled", "#3b6ea5")):
        rows = [row for row in calibration[key] if row["count"] > 0]
        ax.plot([row["mean_confidence"] for row in rows],
                [row["accuracy"] for row in rows], marker="o", color=colour,
                label=label)
    ax.set_xlabel("Mean predicted confidence")
    ax.set_ylabel("Observed accuracy")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("Reliability diagram (cross-fitted)")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_robustness(robustness: pd.DataFrame, clean_f1: float, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    labels = robustness.apply(
        lambda row: f"{row['perturbation']}\n{row['severity']}", axis=1)
    x = np.arange(len(robustness))
    ax.bar(x, robustness["macro_f1"], color="#3b6ea5", width=0.6)
    ax.axhline(clean_f1, color="#b5442e", linestyle="--", linewidth=1.2,
               label=f"Clean validation {clean_f1:.3f}")
    for position, value in zip(x, robustness["macro_f1"]):
        ax.text(position, value + 0.012, f"{value:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Validation macro F1")
    ax.set_title("Robustness to acquisition perturbations")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# --- stages --------------------------------------------------------------------

def stage_ablate(ctx: dict, args: argparse.Namespace) -> pd.DataFrame:
    cfg = ctx["cfg"]
    runs = cfg["runs"]["ablation"]
    if args.only:
        wanted = {tag.strip() for tag in args.only.split(",") if tag.strip()}
        runs = [run for run in runs if run["tag"] in wanted]
    rows, histories = [], {}
    bootstrap = int(cfg["data"].get("bootstrap", 500))
    for run in runs:
        run = {**cfg["defaults"], **run}
        print(f"[ablate] {run['tag']} — loss={run['loss']} "
              f"gamma={run.get('focal_gamma')} sampler={run['sampler']} "
              f"class_weights={run['class_weights']}", flush=True)
        started = time.time()
        outcome = run_training(run, cfg, ctx["frames"], ctx["root"],
                               ctx["device"], ctx["out_dir"])
        probabilities = softmax(outcome["logits"])
        scored = score_probabilities(probabilities, ctx["frames"]["valid"],
                                     bootstrap, seed=int(run["seed"]))
        rows.append(save_run(run, scored, outcome, ctx, ctx["out_dir"]))
        histories[run["tag"]] = outcome["history"]
        print(f"  {run['tag']}: macro-F1 {scored['metrics']['macro_f1']:.3f} "
              f"| coryza recall {per_class_recall(scored['metrics'], 'coryza'):.3f} "
              f"| ECE {scored['ece']:.3f} "
              f"[{time.time() - started:.0f}s]", flush=True)

    log = append_log(rows, ctx["out_dir"] / "ablation_results.csv")
    save_curves(histories, ctx["out_dir"] / "training_curves.csv")
    plot_method_comparison(log, ctx["out_dir"] / "figures" / "ablation_comparison.png")
    plot_rare_class_recall(log, ctx["out_dir"] / "figures" / "rare_class_recall.png")
    return log


def stage_analyse(ctx: dict, args: argparse.Namespace) -> dict:
    cfg = ctx["cfg"]
    out_dir = ctx["out_dir"]
    valid_frame = ctx["frames"]["valid"]
    root = ctx["root"]
    device = ctx["device"]
    bootstrap = int(cfg["data"].get("bootstrap", 500))
    log = pd.read_csv(out_dir / "ablation_results.csv")
    tag = select_run(log, cfg)
    row = log[log["tag"] == tag].iloc[0]
    print(f"[analyse] selected run {tag} (validation macro-F1 "
          f"{row['macro_f1']:.3f})", flush=True)

    model, payload = load_selected_model(tag, out_dir, device)
    checkpoint_hash = hashlib.sha256(
        (out_dir / "checkpoints" / f"{tag}.pt").read_bytes()).hexdigest()
    print(f"  checkpoint sha256 {checkpoint_hash[:16]}…", flush=True)
    size = int(payload["img_size"])
    _, valid_tf = build_transforms(size, "none")
    y_true = valid_frame["label"].map(LABEL_TO_INDEX).to_numpy(dtype=np.int64)

    clean_loader = make_loader(valid_frame, root, valid_tf, 128, False,
                               int(cfg["data"].get("num_workers", 0)), 0)
    clean_logits = predict_logits(model, clean_loader, device)
    clean_scored = score_probabilities(softmax(clean_logits), valid_frame,
                                       bootstrap, seed=int(row["seed"]))

    # --- test-time augmentation ---
    views = list(cfg["week4"]["tta_views"])
    print(f"  TTA over {len(views)} views: {', '.join(views)}", flush=True)
    view_probabilities = predict_views(model, valid_frame, root, size, device,
                                       int(cfg["data"].get("num_workers", 0)),
                                       views)
    tta_probabilities = np.mean([view_probabilities[name] for name in views], axis=0)
    tta_scored = score_probabilities(tta_probabilities, valid_frame, bootstrap,
                                     seed=int(row["seed"]))
    tta_rows = []
    for name, probabilities in [("none", softmax(clean_logits))] + \
            [(name, view_probabilities[name]) for name in views] + \
            [("mean_of_views", tta_probabilities)]:
        scored = (clean_scored if name == "none" else
                  score_probabilities(probabilities, valid_frame, bootstrap,
                                      seed=int(row["seed"])))
        tta_rows.append({
            "view": name,
            "macro_f1": scored["metrics"]["macro_f1"],
            "macro_f1_ci_low": scored["metrics"]["macro_f1_ci95"][0],
            "macro_f1_ci_high": scored["metrics"]["macro_f1_ci95"][1],
            "accuracy": scored["metrics"]["accuracy"],
            "disease_recall_macro": scored["metrics"]["disease_recall_macro"],
            "coryza_recall": per_class_recall(scored["metrics"], "coryza"),
            "fowlpox_recall": per_class_recall(scored["metrics"], "Fowlpox"),
            "ece": scored["ece"], "mean_confidence": scored["mean_confidence"],
        })
    tta_frame = pd.DataFrame(tta_rows)
    tta_frame.to_csv(out_dir / "tta_results.csv", index=False)
    save_predictions(valid_frame, tta_probabilities,
                     out_dir / "predictions" / f"{tag}_tta_valid.csv")

    # --- calibration ---
    calibration = calibration_report(clean_logits, y_true,
                                     int(cfg["week4"]["temperature_bins"]),
                                     int(cfg["week4"]["temperature_folds"]))
    plot_reliability(calibration, out_dir / "figures" / "reliability.png")
    pd.DataFrame(calibration["reliability_before"]).to_csv(
        out_dir / "reliability_before.csv", index=False)
    pd.DataFrame(calibration["reliability_after"]).to_csv(
        out_dir / "reliability_after.csv", index=False)
    calibrated = calibration.pop("cross_fitted_probabilities")

    # --- robustness ---
    robust_rows = [{
        "perturbation": "clean", "severity": "-", "n": len(y_true),
        "macro_f1": clean_scored["metrics"]["macro_f1"],
        "accuracy": clean_scored["metrics"]["accuracy"],
        "disease_recall_macro": clean_scored["metrics"]["disease_recall_macro"],
        "coryza_recall": per_class_recall(clean_scored["metrics"], "coryza"),
        "fowlpox_recall": per_class_recall(clean_scored["metrics"], "Fowlpox"),
        "ece": clean_scored["ece"],
        "agreement_with_clean": 1.0,
    }]
    clean_predictions = clean_scored["predictions"]
    print("  perturbation suite", flush=True)
    for perturbation, severities in cfg["week4"]["robustness"].items():
        for severity in severities:
            step = build_perturbation(perturbation, severity, size)
            transform = T.Compose([T.Lambda(step), valid_tf])
            loader = make_loader(valid_frame, root, transform, 128, False,
                                 int(cfg["data"].get("num_workers", 0)), 0)
            probabilities = softmax(predict_logits(model, loader, device))
            scored = score_probabilities(probabilities, valid_frame, bootstrap,
                                         seed=int(row["seed"]))
            robust_rows.append({
                "perturbation": perturbation, "severity": severity,
                "n": len(y_true),
                "macro_f1": scored["metrics"]["macro_f1"],
                "accuracy": scored["metrics"]["accuracy"],
                "disease_recall_macro": scored["metrics"]["disease_recall_macro"],
                "coryza_recall": per_class_recall(scored["metrics"], "coryza"),
                "fowlpox_recall": per_class_recall(scored["metrics"], "Fowlpox"),
                "ece": scored["ece"],
                "agreement_with_clean": float(
                    (scored["predictions"] == clean_predictions).mean()),
            })
            print(f"    {perturbation}/{severity}: macro-F1 "
                  f"{scored['metrics']['macro_f1']:.3f} "
                  f"(agreement {robust_rows[-1]['agreement_with_clean']:.3f})",
                  flush=True)
    robustness = pd.DataFrame(robust_rows)
    robustness.to_csv(out_dir / "robustness_results.csv", index=False)
    plot_robustness(robustness[robustness["perturbation"] != "clean"],
                    clean_scored["metrics"]["macro_f1"],
                    out_dir / "figures" / "robustness.png")

    # --- error analysis ---
    analysis = error_analysis(valid_frame, clean_scored, calibrated,
                              out_dir)
    print(f"  errors: {analysis['n_errors']} of {len(y_true)} "
          f"({analysis['error_rate']:.1%})", flush=True)

    # --- Grad-CAM ---
    gradcam_dir = out_dir / "figures"
    class_entries = []
    for class_index, label in enumerate(LABELS):
        indices = np.flatnonzero((clean_scored["y_true"] == class_index)
                                 & (clean_scored["predictions"] == class_index))
        for index in indices[-2:]:
            class_entries.append({
                "path": valid_frame["path"].iloc[index],
                "true": LABELS[clean_scored["y_true"][index]],
                "pred": LABELS[clean_scored["predictions"][index]],
                "cam_target": int(clean_scored["predictions"][index]),
            })
    plot_gradcam_grid(class_entries, model, root, size, device,
                      gradcam_dir / "gradcam_by_class.png",
                      f"Grad-CAM by class — {tag}", columns=5)

    false_negatives = analysis["false_negatives"]
    fn_entries = [{
        "path": record["path"], "true": record["y_true"], "pred": record["y_pred"],
        "cam_target": int(LABEL_TO_INDEX[record["y_pred"]]),
    } for record in false_negatives[:int(cfg["week4"]["gradcam_false_negatives"])]]
    plot_gradcam_grid(fn_entries, model, root, size, device,
                      gradcam_dir / "gradcam_false_negatives.png",
                      "Grad-CAM on the most confident errors", columns=3)

    plot_confusion(clean_scored["metrics"], list(LABELS),
                   out_dir / "figures" / "confusion_selected.png",
                   f"{tag} — validation confusion matrix")
    plot_per_class({tag: clean_scored["metrics"]["per_class"]}, list(LABELS),
                   out_dir / "figures" / "per_class_selected.png")

    summary = {
        "selected_tag": tag,
        "checkpoint_sha256": checkpoint_hash,
        "selected_config": payload["config"],
        "parameters": payload.get("parameters") or
        {"total": int(sum(p.numel() for p in model.parameters()))},
        "clean": {
            "macro_f1": clean_scored["metrics"]["macro_f1"],
            "macro_f1_ci95": clean_scored["metrics"]["macro_f1_ci95"],
            "accuracy": clean_scored["metrics"]["accuracy"],
            "balanced_accuracy": clean_scored["metrics"]["balanced_accuracy"],
            "disease_recall_macro": clean_scored["metrics"]["disease_recall_macro"],
            "healthy_precision": clean_scored["metrics"]["healthy_precision"],
            "per_class": clean_scored["metrics"]["per_class"],
            "clean_macro_f1": clean_scored["clean_macro_f1"],
            "ece": clean_scored["ece"], "nll": clean_scored["nll"],
        },
        "tta": {"views": views,
                "macro_f1": tta_scored["metrics"]["macro_f1"],
                "macro_f1_ci95": tta_scored["metrics"]["macro_f1_ci95"],
                "disease_recall_macro": tta_scored["metrics"]["disease_recall_macro"],
                "coryza_recall": per_class_recall(tta_scored["metrics"], "coryza"),
                "fowlpox_recall": per_class_recall(tta_scored["metrics"], "Fowlpox"),
                "ece": tta_scored["ece"],
                "agreement_with_clean": float(
                    (tta_scored["predictions"] == clean_predictions).mean())},
        "calibration": calibration,
        "robustness": robust_rows,
        "error_analysis": {key: value for key, value in analysis.items()
                           if key != "false_negatives"},
        "false_negatives": false_negatives,
        "validation_only": True,
        "test_split_used": False,
    }
    (out_dir / "final_metrics.json").write_text(json.dumps(summary, indent=2))
    return summary


def error_analysis(valid_frame: pd.DataFrame, scored: dict,
                   calibrated: np.ndarray, out_dir: Path) -> dict:
    predictions = scored["predictions"]
    y_true = scored["y_true"]
    confidence = calibrated.max(axis=1)
    wrong = predictions != y_true
    records = []
    for index, is_wrong in enumerate(wrong):
        if not is_wrong:
            continue
        records.append({
            "path": valid_frame["path"].iloc[index],
            "y_true": LABELS[y_true[index]],
            "y_pred": LABELS[predictions[index]],
            "confidence": float(confidence[index]),
            "calibrated_confidence": float(calibrated[index, predictions[index]]),
            "in_cross_split_cluster": bool(
                valid_frame["in_cross_split_cluster"].iloc[index]),
        })
    records.sort(key=lambda record: -record["calibrated_confidence"])
    pd.DataFrame(records).to_csv(out_dir / "error_analysis.csv", index=False)

    pairs = pd.DataFrame([{
        "pair": f"{record['y_true']} -> {record['y_pred']}",
        "count": 1,
    } for record in records])
    if len(pairs):
        pairs = (pairs.groupby("pair", as_index=False)["count"].sum()
                 .sort_values("count", ascending=False))
    pairs.to_csv(out_dir / "confusion_pairs.csv", index=False)

    bins = np.linspace(0, 1, 6)
    rows = []
    for low, high in zip(bins[:-1], bins[1:]):
        mask = (confidence > low) & (confidence <= high)
        if mask.sum() == 0:
            continue
        rows.append({
            "confidence_low": round(float(low), 2),
            "confidence_high": round(float(high), 2),
            "n": int(mask.sum()),
            "accuracy": float((predictions[mask] == y_true[mask]).mean()),
            "n_errors": int(wrong[mask].sum()),
        })
    pd.DataFrame(rows).to_csv(out_dir / "confidence_bins.csv", index=False)

    return {
        "n_errors": int(wrong.sum()),
        "error_rate": float(wrong.mean()),
        "n_disease_errors": int(sum(1 for record in records
                                   if record["y_true"] != "Healthy")),
        "n_false_negatives": int(sum(
            1 for record in records if record["y_true"] != "Healthy"
            and record["y_pred"] == "Healthy")),
        "n_healthy_called_disease": int(sum(
            1 for record in records if record["y_true"] == "Healthy")),
        "n_duplicate_cluster_errors": int(sum(
            1 for record in records if record["in_cross_split_cluster"])),
        "mean_confidence_correct": float(confidence[~wrong].mean()),
        "mean_confidence_wrong": float(confidence[wrong].mean()) if wrong.any() else None,
        "confusion_pairs": pairs.to_dict("records") if len(pairs) else [],
        "confidence_bins": rows,
        "false_negatives": records,
    }


def stage_report(ctx: dict) -> None:
    cfg = ctx["cfg"]
    out_dir = ctx["out_dir"]
    summary = json.loads((out_dir / "final_metrics.json").read_text())
    ablation = pd.read_csv(out_dir / "ablation_results.csv")
    tta = pd.read_csv(out_dir / "tta_results.csv")
    robustness = pd.read_csv(out_dir / "robustness_results.csv")
    errors = pd.DataFrame(summary["error_analysis"]["confusion_pairs"])
    bins = pd.DataFrame(summary["error_analysis"]["confidence_bins"])

    ablation_table = markdown_table(ablation[[
        "tag", "loss", "focal_gamma", "sampler", "macro_f1", "macro_f1_ci_low",
        "macro_f1_ci_high", "disease_recall_macro", "coryza_recall",
        "fowlpox_recall", "ece"]].round(3))
    tta_table = markdown_table(tta.round(3))
    robustness_table = markdown_table(robustness.round(3))

    week3_log = None
    if WEEK3_LOG.exists():
        week3_log = pd.read_csv(WEEK3_LOG)
        week3_row = week3_log[week3_log["tag"] == "final_mobilenet_standard"]
        week3_text = ("The Week 3 selected model (`final_mobilenet_standard`) "
                      f"scored {float(week3_row.iloc[0]['macro_f1']):.3f} macro F1 "
                      if len(week3_row) else "Week 3 log present")
    else:
        week3_text = ("The Week 3 reference score is 0.937 macro F1 on the same "
                      "validation split")

    clean = summary["clean"]
    tta_summary = summary["tta"]
    calibration = summary["calibration"]
    worst = robustness[robustness["perturbation"] != "clean"].sort_values(
        "macro_f1").iloc[0]

    lines = [
        "# Week 4 — Imbalance, Robustness, and Explainability",
        "",
        "*Auto-generated by `src/week4.py --stage report` from "
        "`configs/week4.json`. Validation split only; the test split was not loaded.*",
        "",
        "## 1. Protocol",
        "",
        "Week 4 keeps the Week 3 selected recipe (MobileNetV3-Small, final block "
        "plus head, 224 px, standard augmentation, 15-epoch budget with early "
        "stopping) and changes one factor at a time to attack the two weakest "
        "classes. Every run is scored on the same 409-image validation split, of "
        "which 348 images are free of cross-split near-duplicates. "
        f"{week3_text}.",
        "",
        "## 2. Imbalance ablation",
        "",
        ablation_table,
        "",
        "![Imbalance ablation](figures/ablation_comparison.png)",
        "",
        "![Rare-class recall](figures/rare_class_recall.png)",
        "",
        "## 3. Test-time augmentation",
        "",
        tta_table,
        "",
        "## 4. Calibration",
        "",
        f"- Fitted temperature: **{calibration['temperature']:.3f}** "
        f"(fold mean {calibration['temperature_mean']:.3f} ± "
        f"{calibration['temperature_sd']:.3f}).",
        f"- ECE before: **{calibration['ece_before']:.3f}**; cross-fitted ECE "
        f"after: **{calibration['ece_after']:.3f}**.",
        f"- NLL before: {calibration['nll_before']:.3f}; after: "
        f"{calibration['nll_after']:.3f}.",
        f"- Mean confidence before: {calibration['mean_confidence_before']:.3f}; "
        f"after: {calibration['mean_confidence_after']:.3f}.",
        "",
        "![Reliability diagram](figures/reliability.png)",
        "",
        "## 5. Robustness",
        "",
        robustness_table,
        "",
        f"Worst condition: **{worst['perturbation']} ({worst['severity']})** at "
        f"macro F1 {worst['macro_f1']:.3f}, against {clean['macro_f1']:.3f} clean.",
        "",
        "![Robustness](figures/robustness.png)",
        "",
        "## 6. Error analysis",
        "",
        f"- {summary['error_analysis']['n_errors']} errors "
        f"({summary['error_analysis']['error_rate']:.1%} of validation).",
        f"- {summary['error_analysis']['n_disease_errors']} disease images "
        "misclassified, of which "
        f"{summary['error_analysis']['n_false_negatives']} were called Healthy "
        "(false negatives).",
        f"- {summary['error_analysis']['n_healthy_called_disease']} Healthy images "
        "flagged as disease.",
        f"- Mean calibrated confidence: correct "
        f"{summary['error_analysis']['mean_confidence_correct']:.3f}, wrong "
        f"{summary['error_analysis']['mean_confidence_wrong']:.3f}.",
        "",
        markdown_table(errors) if len(errors) else "*(no errors)*",
        "",
        markdown_table(bins) if len(bins) else "",
        "",
        "![Confusion matrix](figures/confusion_selected.png)",
        "![Per-class metrics](figures/per_class_selected.png)",
        "",
        "## 7. Explainability",
        "",
        "Grad-CAM is computed on the last convolutional feature map of the selected "
        "MobileNetV3-Small. Two correctly classified examples per class and the "
        "most confident errors are shown.",
        "",
        "![Grad-CAM by class](figures/gradcam_by_class.png)",
        "![Grad-CAM false negatives](figures/gradcam_false_negatives.png)",
        "",
        "## 8. Outcome",
        "",
        f"Selected run: **`{summary['selected_tag']}`** with validation macro F1 "
        f"**{clean['macro_f1']:.3f}** (95% CI {clean['macro_f1_ci95'][0]:.3f}–"
        f"{clean['macro_f1_ci95'][1]:.3f}), disease recall "
        f"{clean['disease_recall_macro']:.3f}, ECE {clean['ece']:.3f}. "
        f"Five-view TTA gives {tta_summary['macro_f1']:.3f} macro F1 "
        f"({tta_summary['macro_f1'] - clean['macro_f1']:+.3f}). Frozen checkpoint "
        f"sha256 `{summary['checkpoint_sha256'][:16]}…`."
        "",
        "## 9. Artifacts",
        "",
        "| File | Contents |",
        "| --- | --- |",
        "| `ablation_results.csv` | Loss / sampler ablation with per-class recall |",
        "| `training_curves.csv` | Per-epoch loss, macro F1, and ECE |",
        "| `tta_results.csv` | Per-view and averaged TTA scores |",
        "| `reliability_before.csv`, `reliability_after.csv` | Reliability tables |",
        "| `robustness_results.csv` | Perturbation suite |",
        "| `error_analysis.csv`, `confusion_pairs.csv` | Misclassified validation images |",
        "| `confidence_bins.csv` | Accuracy by confidence decile |",
        "| `final_metrics.json` | Selected model, calibration, robustness, errors |",
        "| `figures/` | Ablation, recall, reliability, robustness, Grad-CAM, confusion |",
        "",
        "## 10. Limitations",
        "",
        "- The validation split holds 409 images, so confidence intervals span "
        "several points and small ablation differences are not decisive.",
        "- Temperature scaling and thresholds are fitted on validation data; the "
        "cross-fitted ECE is the honest estimate.",
        "- Grad-CAM is a qualitative check, not a segmentation metric.",
        "- The test split remains unopened for the one-time Week 5 evaluation.",
        "",
    ]
    (out_dir / "week4_report.md").write_text("\n".join(lines))
    print(f"Report: {out_dir / 'week4_report.md'}")
    print(f"Metrics: {out_dir / 'final_metrics.json'}")


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    data_root = args.data_root if args.data_root else Path(cfg["data"]["data_root"])
    root = data_root.resolve()
    manifest = load_manifest(Path(cfg["data"]["manifest"]))
    out_dir = Path(cfg["data"]["out_dir"])
    for sub in ("figures", "predictions", "runs", "checkpoints"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    valid_frame = select(manifest, "valid")
    ctx = {
        "cfg": cfg, "root": root, "out_dir": out_dir,
        "device": pick_device(args.device),
        "frames": {"train": select(manifest, "train"), "valid": valid_frame},
        "_valid_frame": valid_frame,
    }
    print(f"Device: {ctx['device']} | train {len(ctx['frames']['train']):,} | "
          f"valid {len(valid_frame):,} | test: not loaded")

    stages = STAGES if args.stage == "all" else (args.stage,)
    for stage in stages:
        print(f"\n=== Stage: {stage} ===")
        if stage == "ablate":
            stage_ablate(ctx, args)
        elif stage == "analyse":
            stage_analyse(ctx, args)
        else:
            stage_report(ctx)
    print("\nWeek 4 pipeline finished.")


if __name__ == "__main__":
    main()
