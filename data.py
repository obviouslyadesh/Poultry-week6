from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

LABELS = ("Bumblefoot", "Fowlpox", "Healthy", "coryza", "crd")
LABEL_TO_INDEX = {label: i for i, label in enumerate(LABELS)}
UNLABELED = "Unlabeled"
SPLITS = ("train", "valid", "test")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("."))
    parser.add_argument("--week1", type=Path, default=Path("reports/week1"))
    parser.add_argument("--out", type=Path, default=Path("reports/week2"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def build_manifest(data_root: Path, week1_dir: Path, out_dir: Path,
                   folds: int, seed: int) -> None:
    inventory_path = week1_dir / "image_inventory.csv"
    clusters_path = week1_dir / "duplicate_clusters.csv"
    if not inventory_path.exists() or not clusters_path.exists():
        raise SystemExit("Missing Week 1 artifacts. Run `python src/eda.py` first.")

    inv = pd.read_csv(inventory_path)
    clusters = pd.read_csv(clusters_path)
    inv["error"] = inv["error"].astype("string").fillna("")
    inv = inv[inv["error"] == ""].copy()
    original_counts = inv.groupby(["split", "label"]).size()

    path_to_cluster: dict[str, int] = {}
    cluster_meta: dict[int, dict] = {}
    for row in clusters.itertuples():
        members = [p.strip() for p in str(row.paths).split("|")]
        for path in members:
            path_to_cluster[path] = int(row.cluster_id)
        cluster_meta[int(row.cluster_id)] = {
            "size": int(row.size),
            "splits": str(row.splits),
            "labels": str(row.labels),
            "n_splits": int(row.n_splits),
        }

    inv["cluster_id"] = inv["path"].map(path_to_cluster).astype("Int64")
    inv["in_cross_split_cluster"] = inv["path"].isin(
        [p for p, cid in path_to_cluster.items() if cluster_meta[cid]["n_splits"] > 1]
    )

    supervised = inv[inv["label"] != UNLABELED].copy()
    quarantine_mask = (supervised["split"] == "train") & supervised["in_cross_split_cluster"]
    quarantine = supervised[quarantine_mask].copy()
    quarantine["reason"] = "train-side member of cross-split near-duplicate cluster"
    quarantine["cluster_size"] = quarantine["cluster_id"].map(
        {cid: m["size"] for cid, m in cluster_meta.items()})
    quarantine["cluster_splits"] = quarantine["cluster_id"].map(
        {cid: m["splits"] for cid, m in cluster_meta.items()})
    quarantine["cluster_labels"] = quarantine["cluster_id"].map(
        {cid: m["labels"] for cid, m in cluster_meta.items()})

    kept = supervised[~quarantine_mask].copy()
    kept["fold"] = -1

    train = kept[kept["split"] == "train"].reset_index(drop=True)

    unique_groups = np.array([
        f"cluster::{int(cluster_id)}" if pd.notna(cluster_id) else f"singleton::{i}"
        for i, cluster_id in enumerate(train["cluster_id"])
    ], dtype=object)
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    fold_ids = np.full(len(train), -1, dtype=int)
    for fold, (_, val_idx) in enumerate(
        splitter.split(np.zeros(len(train)), train["label"], groups=unique_groups)
    ):
        fold_ids[val_idx] = fold
    if (fold_ids < 0).any():
        raise RuntimeError("Some training images were not assigned to a fold")
    kept.loc[kept["split"] == "train", "fold"] = fold_ids

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_columns = [
        "path", "split", "label", "fold", "in_cross_split_cluster", "cluster_id",
        "md5", "width", "height", "brightness", "sharpness",
    ]
    manifest = kept[manifest_columns].sort_values(["split", "label", "path"])
    manifest.to_csv(out_dir / "manifest.csv", index=False)
    quarantine[
        ["path", "split", "label", "cluster_id", "cluster_size", "cluster_splits",
         "cluster_labels", "reason"]
    ].to_csv(out_dir / "quarantine.csv", index=False)

    train_kept = kept[kept["split"] == "train"]
    fold_summary = (train_kept.groupby(["fold", "label"]).size()
                    .unstack(fill_value=0).reindex(columns=list(LABELS), fill_value=0))
    fold_summary.to_csv(out_dir / "fold_summary.csv")
    kept[kept["split"] == "train"].groupby(["fold", "label"]).size().reset_index(
        name="count").to_csv(out_dir / "fold_assignments.csv", index=False)

    kept_counts = kept.groupby(["split", "label"]).size()
    summary = {
        "labels": list(LABELS),
        "original_counts": {f"{s}/{l}": int(v) for (s, l), v in original_counts.items()},
        "quarantined_train": {
            "total": int(len(quarantine)),
            "by_label": {l: int((quarantine["label"] == l).sum()) for l in LABELS},
        },
        "excluded_unlabeled": int((inv["label"] == UNLABELED).sum()),
        "kept_counts": {f"{s}/{l}": int(v) for (s, l), v in kept_counts.items()},
        "kept_totals": {s: int((kept["split"] == s).sum()) for s in SPLITS},
        "clean_valid": int(((kept["split"] == "valid") &
                            (~kept["in_cross_split_cluster"])).sum()),
        "clean_test": int(((kept["split"] == "test") &
                           (~kept["in_cross_split_cluster"])).sum()),
        "leakage_valid": int(((kept["split"] == "valid") &
                              kept["in_cross_split_cluster"]).sum()),
        "leakage_test": int(((kept["split"] == "test") &
                             kept["in_cross_split_cluster"]).sum()),
        "folds": int(folds),
        "fold_sizes": {int(k): int(v) for k, v in
                       train_kept.groupby("fold").size().items()},
        "seed": seed,
        "policy": ("Quarantine train-side members of cross-split near-duplicate "
                   "clusters; keep valid/test intact and report clean-subset metrics."),
    }
    (out_dir / "data_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"Manifest: {out_dir / 'manifest.csv'}")
    print(f"  train {summary['kept_totals']['train']:,} | "
          f"valid {summary['kept_totals']['valid']:,} | test {summary['kept_totals']['test']:,}")
    print(f"  quarantined train images: {len(quarantine)}")
    print(f"  clean valid: {summary['clean_valid']} | clean test: {summary['clean_test']}")
    print(f"  folds: {summary['fold_sizes']}")


def load_manifest(path: Path) -> pd.DataFrame:
    manifest = pd.read_csv(path)
    manifest["fold"] = manifest["fold"].astype(int)
    manifest["in_cross_split_cluster"] = manifest["in_cross_split_cluster"].astype(bool)
    return manifest


def select(manifest: pd.DataFrame, split: str) -> pd.DataFrame:
    return manifest[manifest["split"] == split].reset_index(drop=True)


def load_images(frame: pd.DataFrame, data_root: Path, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Decode and resize images into uint8 NHWC arrays plus integer labels."""
    images = np.empty((len(frame), size, size, 3), dtype=np.uint8)
    for i, relative in enumerate(frame["path"]):
        with Image.open(data_root / relative) as image:
            resized = image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
            images[i] = np.asarray(resized)
    labels = frame["label"].map(LABEL_TO_INDEX).to_numpy(dtype=np.int64)
    return images, labels


def main() -> None:
    args = parse_args()
    build_manifest(args.data_root.resolve(), args.week1, args.out, args.folds, args.seed)


if __name__ == "__main__":
    main()
