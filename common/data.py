"""Shared data helpers: multi-dataset shard loading, normalization, loaders, evaluation.

Supports both image datasets (e.g. Fashion-MNIST, KMNIST) and tabular datasets
(e.g. UCI HAR) by automatically discovering the dataset's meta.json file.
Falls back to legacy Fashion-MNIST defaults when no meta.json is present
(e.g. legacy smoke shards under data/processed/smoke/).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

# Legacy Fashion-MNIST normalization constants (kept for backwards compatibility)
MEAN = 0.2860
STD = 0.3530
DEFAULT_BATCH_SIZE = 64


def alpha_tag(alpha: float) -> str:
    """Format Dirichlet alpha consistently with data/prepare.py."""
    if float(alpha).is_integer():
        return str(int(alpha))
    return f"{float(alpha):g}"


def find_meta_path(path: str | Path) -> Path | None:
    """Walk upward from a shard/dataset path looking for meta.json."""
    cur = Path(path).resolve()
    if cur.is_file():
        cur = cur.parent
    for parent in (cur, *cur.parents):
        candidate = parent / "meta.json"
        if candidate.is_file():
            return candidate
        # Stop at data/processed or repo root boundary
        if parent.name == "processed":
            break
    return None


def load_meta(dataset_or_path: str | Path, data_root: str | Path = "data/processed") -> dict[str, Any]:
    """Load dataset meta.json from a dataset name, directory, or .npz file path."""
    p = Path(dataset_or_path)
    if p.exists():
        meta_path = p if p.name == "meta.json" else find_meta_path(p)
        if meta_path is not None and meta_path.is_file():
            return json.loads(meta_path.read_text(encoding="utf-8"))
    else:
        candidate = Path(data_root) / str(dataset_or_path) / "meta.json"
        if candidate.is_file():
            return json.loads(candidate.read_text(encoding="utf-8"))

    # Legacy Fashion-MNIST fallback
    return {
        "name": "fashion_mnist",
        "display_name": "Fashion-MNIST",
        "modality": "image",
        "input_shape": [1, 28, 28],
        "num_classes": 10,
        "normalization": {"scale": 255.0, "mean": MEAN, "std": STD},
    }


def dataset_paths(
    dataset: str,
    data_root: str | Path = "data/processed",
    seed: int | None = None,
    alpha: float | None = None,
    client_id: str | None = None,
) -> dict[str, Path]:
    """Resolve canonical paths for a prepared dataset and optional Dirichlet shard."""
    root = Path(data_root) / dataset
    out = {
        "root": root,
        "train": root / "train.npz",
        "test": root / "test.npz",
        "meta": root / "meta.json",
        "distributions": root / "distributions.json",
        "manifest": root / "manifest.json",
    }
    if seed is not None and alpha is not None:
        part_dir = root / "dirichlet" / f"seed_{int(seed)}" / f"alpha_{alpha_tag(alpha)}"
        out["partition_dir"] = part_dir
        if client_id is not None:
            out["shard"] = part_dir / f"{client_id}.npz"
    return out


def normalize_features(X: np.ndarray, meta: dict[str, Any] | None = None) -> torch.Tensor:
    """Convert raw numpy features to a normalized float32 tensor.

    - Image modality: (N, H, W) -> (N, 1, H, W) normalized as (x / scale - mean) / std
    - Tabular modality: (N, F) -> (N, F) standardized per feature as (x / scale - mean) / std
    """
    if meta is None:
        modality = "image" if X.ndim == 3 else "tabular"
        norm = {"scale": 255.0, "mean": MEAN, "std": STD} if modality == "image" else {
            "scale": 1.0, "mean": 0.0, "std": 1.0
        }
    else:
        modality = str(meta.get("modality", "image" if X.ndim == 3 else "tabular"))
        norm = meta.get("normalization", {})

    scale = float(norm.get("scale", 255.0 if modality == "image" else 1.0))
    mean = norm.get("mean", MEAN if modality == "image" else 0.0)
    std = norm.get("std", STD if modality == "image" else 1.0)

    x = torch.from_numpy(np.asarray(X, dtype=np.float32))
    if modality == "image":
        if x.ndim == 3:
            x = x.unsqueeze(1)
        elif x.ndim == 2:
            x = x.unsqueeze(0)
        mean_t = torch.as_tensor(mean, dtype=torch.float32)
        std_t = torch.as_tensor(std, dtype=torch.float32)
        if mean_t.ndim == 1 and mean_t.numel() > 1:
            mean_t = mean_t.view(1, -1, 1, 1)
            std_t = std_t.view(1, -1, 1, 1)
    else:
        mean_t = torch.as_tensor(mean, dtype=torch.float32)
        std_t = torch.as_tensor(std, dtype=torch.float32)

    if scale != 1.0:
        x = x / scale
    return (x - mean_t) / std_t


def normalize_images(X: np.ndarray) -> torch.Tensor:
    """Backwards-compatible helper: uint8 (N, 28, 28) -> normalized float32 (N, 1, 28, 28)."""
    x = torch.from_numpy(np.asarray(X, dtype=np.float32)).unsqueeze(1)
    return (x / 255.0 - MEAN) / STD


class Shard(torch.utils.data.Dataset):
    """A labelled dataset slice stored as .npz with arrays X and y.

    Automatically detects modality and normalization from meta.json in parent dirs.
    Pre-normalizes tensors once in memory for fast CPU training across repeated runs.
    """

    def __init__(self, path: str | Path, meta: dict[str, Any] | None = None):
        self.path = str(path)
        self.meta = meta if meta is not None else load_meta(path)
        self.modality = str(self.meta.get("modality", "image"))
        self.num_classes = int(self.meta.get("num_classes", 10))
        with np.load(path) as payload:
            self.X = payload["X"].copy()
            self.y = payload["y"].copy()
        self._X_t = normalize_features(self.X, self.meta)
        self._y_t = torch.from_numpy(self.y.astype(np.int64))

    def __len__(self) -> int:
        return int(self.y.shape[0])

    def __getitem__(self, index: int):
        return self._X_t[index], self._y_t[index]

    def class_counts(self) -> dict[int, int]:
        counts = np.bincount(self.y.astype(np.int64), minlength=self.num_classes)
        return {int(c): int(n) for c, n in enumerate(counts)}

    def normalized_entropy(self) -> float:
        counts = np.bincount(self.y.astype(np.int64), minlength=self.num_classes)
        total = float(counts.sum())
        if total <= 0:
            return 0.0
        p = counts[counts > 0].astype(np.float64) / total
        h = float(-np.sum(p * np.log(p)))
        max_h = float(np.log(self.num_classes))
        return h / max_h if max_h > 0 else 0.0


def load_inputs(path: str | Path, meta: dict[str, Any] | None = None) -> torch.Tensor:
    """Load label-free inputs (e.g. legacy public set): .npz with array X."""
    resolved_meta = meta if meta is not None else load_meta(path)
    with np.load(path) as payload:
        X = payload["X"].copy()
    return normalize_features(X, resolved_meta)


def make_loader(
    path_or_shard: str | Path | Shard,
    batch_size: int = DEFAULT_BATCH_SIZE,
    shuffle: bool = True,
    seed: int | None = None,
):
    from torch.utils.data import DataLoader

    dataset = path_or_shard if isinstance(path_or_shard, Shard) else Shard(path_or_shard)
    generator = None
    if shuffle and seed is not None:
        generator = torch.Generator()
        generator.manual_seed(int(seed))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        generator=generator,
    )


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    path_or_shard: str | Path | Shard,
    batch_size: int = 512,
    return_details: bool = False,
):
    """Evaluate a model on a labelled .npz file or Shard.

    By default returns (mean_loss, accuracy) for backwards compatibility.
    When return_details=True, returns a dict with loss, accuracy, f1_macro,
    precision_macro, recall_macro, and n_samples.
    """
    was_training = model.training
    model.eval()
    loader = make_loader(path_or_shard, batch_size=batch_size, shuffle=False)
    criterion = torch.nn.CrossEntropyLoss(reduction="sum")

    total_loss = 0.0
    correct = 0
    total = 0
    all_preds: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    for x, y in loader:
        logits = model(x)
        total_loss += float(criterion(logits, y))
        preds = logits.argmax(dim=1)
        correct += int((preds == y).sum())
        total += int(y.shape[0])
        if return_details:
            all_preds.append(preds.cpu().numpy())
            all_targets.append(y.cpu().numpy())

    if was_training:
        model.train()

    mean_loss = total_loss / max(total, 1)
    accuracy = correct / max(total, 1)

    if not return_details:
        return mean_loss, accuracy

    from sklearn.metrics import f1_score, precision_score, recall_score

    y_true = np.concatenate(all_targets) if all_targets else np.array([], dtype=np.int64)
    y_pred = np.concatenate(all_preds) if all_preds else np.array([], dtype=np.int64)
    return {
        "loss": mean_loss,
        "accuracy": accuracy,
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "n_samples": total,
    }
