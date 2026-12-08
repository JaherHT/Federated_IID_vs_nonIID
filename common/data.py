"""Shared data helpers: shard loading, normalization, loaders, evaluation."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

# Fashion-MNIST normalization constants (computed once in data/prepare.py from
# the training set, then fixed here so every machine uses identical values).
MEAN = 0.2860
STD = 0.3530
DEFAULT_BATCH_SIZE = 64


def alpha_tag(alpha):
    return f"{float(alpha):g}"


def dataset_paths(dataset, data_root="data/processed", seed=None, alpha=None, client_id=None):
    root=Path(data_root)/dataset
    paths={"root":root, **{name:root/(name+extension) for name,extension in
           (("train",".npz"),("test",".npz"),("public",".npz"),("meta",".json"),("manifest",".json"),("distributions",".json"))}}
    if seed is not None and alpha is not None:
        paths["partition_dir"]=root/"dirichlet"/f"seed_{int(seed)}"/f"alpha_{alpha_tag(alpha)}"
        if client_id is not None:paths["shard"]=paths["partition_dir"]/(str(client_id)+".npz")
    return paths


def load_meta(path, data_root="data/processed"):
    if not Path(path).exists() and (Path(data_root)/path/"meta.json").is_file():
        path=Path(data_root)/path/"meta.json"
    source = Path(path).resolve()
    for folder in (source if source.is_dir() else source.parent, *source.parents):
        candidate = folder / "meta.json"
        if candidate.is_file():
            return json.loads(candidate.read_text(encoding="utf-8-sig"))
        if folder.name == "processed":
            break
    return {"name": "fashion_mnist", "display_name": "Fashion-MNIST", "modality": "image",
            "num_classes": 10, "input_shape": [1, 28, 28],
            "normalization": {"scale": 255., "mean": MEAN, "std": STD}}


def normalize_features(X, meta):
    norm = meta["normalization"]
    x = torch.from_numpy(np.asarray(X, dtype=np.float32))
    if meta["modality"] == "image" and x.ndim == 3:
        x = x.unsqueeze(1)
    if list(x.shape[1:]) != meta["input_shape"]:
        raise ValueError(f"Input shape {list(x.shape[1:])} does not match {meta['input_shape']}")
    mean = torch.as_tensor(norm["mean"], dtype=torch.float32)
    std = torch.as_tensor(norm["std"], dtype=torch.float32)
    if not bool(torch.all(std > 0)):
        raise ValueError("Normalization standard deviations must be positive")
    return (x / float(norm["scale"]) - mean) / std


def normalize_images(X: np.ndarray) -> torch.Tensor:
    """uint8 images (N, 28, 28) -> normalized float32 tensor (N, 1, 28, 28)."""
    x = torch.from_numpy(np.asarray(X, dtype=np.float32)).unsqueeze(1)
    return (x / 255.0 - MEAN) / STD


class Shard:
    """A private training slice: .npz with uint8 arrays X (N, 28, 28) and y (N,).

    The same class reads a labelled eval file; the format is identical on
    purpose.
    """

    def __init__(self, path: str):
        with np.load(path) as payload:
            self.X = payload["X"].copy()
            self.y = payload["y"].copy()
        self.path = str(path)
        self.meta = load_meta(path)
        self.num_classes = int(self.meta["num_classes"])
        self.modality = self.meta["modality"]
        if not len(self.y) or self.X.shape[0] != len(self.y) or self.y.min() < 0 or self.y.max() >= self.num_classes:
            raise ValueError(f"Invalid dataset or labels: {path}")
        self._normalized = normalize_features(self.X, self.meta)
        self._X_t = self._normalized  # Compatibility with upstream verification tools.

    def __len__(self) -> int:
        return int(self.y.shape[0])

    def __getitem__(self, index: int):
        return self._normalized[index], int(self.y[index])

    def class_counts(self) -> dict:
        counts = np.bincount(self.y.astype(np.int64), minlength=self.num_classes)
        return {int(c): int(n) for c, n in enumerate(counts)}

    def normalized_entropy(self):
        counts=np.array(list(self.class_counts().values()),dtype=np.float64)
        probabilities=counts[counts>0]/counts.sum()
        return float(-(probabilities*np.log(probabilities)).sum()/np.log(self.num_classes)) if self.num_classes>1 else 0.


def load_inputs(path: str) -> torch.Tensor:
    """Load only the images (the public set): .npz with X (N, 28, 28)."""
    with np.load(path) as payload:
        X = payload["X"].copy()
    return normalize_features(X, load_meta(path))


def make_loader(path: str, batch_size: int = DEFAULT_BATCH_SIZE, shuffle: bool = True, generator=None):
    from torch.utils.data import DataLoader

    return DataLoader(Shard(path), batch_size=batch_size, shuffle=shuffle, num_workers=0, generator=generator)


@torch.no_grad()
def evaluate(model, path: str, batch_size: int = 512, *, macro_f1=False) -> tuple:
    """Mean cross-entropy loss and accuracy on a labelled .npz file.

    Returns (loss, accuracy), with macro F1 appended when requested.
    """
    model.eval()
    loader = make_loader(path, batch_size=batch_size, shuffle=False)
    criterion = torch.nn.CrossEntropyLoss(reduction="sum")
    total_loss = 0.0
    correct = 0
    total = 0
    classes = loader.dataset.num_classes
    confusion = torch.zeros(classes, classes, dtype=torch.long) if macro_f1 else None
    for x, y in loader:
        logits = model(x)
        predictions = logits.argmax(dim=1)
        total_loss += float(criterion(logits, y))
        correct += int((predictions == y).sum())
        if confusion is not None:
            confusion += torch.bincount(y * classes + predictions, minlength=classes ** 2).reshape(classes, classes)
        total += int(y.shape[0])
    model.train()
    result = (total_loss / max(total, 1), correct / max(total, 1))
    if confusion is not None:
        f1 = 2 * confusion.diag() / (confusion.sum(0) + confusion.sum(1)).clamp(min=1)
        return (*result, f1.mean().item())
    return result
