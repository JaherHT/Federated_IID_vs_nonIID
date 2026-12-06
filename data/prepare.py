"""Prepare the fixed four-client Fashion-MNIST partitions from IDX files.

The supplied c4 IID/non-IID shards are treated as fixed team data and are
validated against the raw training set. Missing c1-c3 shards are derived from
the remaining examples without changing c4. Two thousand official test images
form the unlabeled public set; the remaining eight thousand are held out for
server evaluation. Small smoke fixtures are also created for local checks.
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
CLIENTS = ("c1", "c2", "c3", "c4")
SEED = 2026


def read_idx_images(path: Path) -> np.ndarray:
    with path.open("rb") as stream:
        magic, count, rows, cols = struct.unpack(">IIII", stream.read(16))
        if magic != 2051 or (rows, cols) != (28, 28):
            raise ValueError(f"Unexpected IDX image file: {path}")
        data = np.frombuffer(stream.read(), dtype=np.uint8)
    if data.size != count * rows * cols:
        raise ValueError(f"Truncated IDX image file: {path}")
    return data.reshape(count, rows, cols).copy()


def read_idx_labels(path: Path) -> np.ndarray:
    with path.open("rb") as stream:
        magic, count = struct.unpack(">II", stream.read(8))
        if magic != 2049:
            raise ValueError(f"Unexpected IDX label file: {path}")
        labels = np.frombuffer(stream.read(), dtype=np.uint8).copy()
    if labels.size != count:
        raise ValueError(f"Truncated IDX label file: {path}")
    return labels


def load_fixed_c4(scenario: str, images: np.ndarray, labels: np.ndarray) -> np.ndarray:
    path = PROCESSED / scenario / "c4.npz"
    if not path.exists():
        raise FileNotFoundError(f"Required fixed team shard is missing: {path}")
    with np.load(path) as shard:
        required = {"X", "y", "idx"}
        if not required.issubset(shard.files):
            raise ValueError(f"{path} must contain X, y and idx arrays")
        x, y, indices = shard["X"], shard["y"], shard["idx"].astype(np.int64)
    if len(indices) != 15_000 or len(np.unique(indices)) != 15_000:
        raise ValueError(f"{path} must contain exactly 15,000 unique training indices")
    if indices.min() < 0 or indices.max() >= len(labels):
        raise ValueError(f"Invalid source index in {path}")
    if not np.array_equal(x, images[indices]) or not np.array_equal(y, labels[indices]):
        raise ValueError(f"{path} does not match the local Fashion-MNIST IDX source")
    return indices


def save_shard(path: Path, images: np.ndarray, labels: np.ndarray, indices: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, X=images[indices], y=labels[indices], idx=indices.astype(np.uint32))


def make_noniid_shards(images: np.ndarray, labels: np.ndarray, c4_indices: np.ndarray,
                       rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Allocate three-class shards of 15k while preserving the supplied c4."""
    remaining = np.ones(len(labels), dtype=bool)
    remaining[c4_indices] = False
    by_class = {}
    for label in range(10):
        ids = np.flatnonzero(remaining & (labels == label))
        by_class[label] = rng.permutation(ids)

    # The supplied c4 shard owns classes 7-9 (with the given shard's class-7
    # remainder). Split classes 0-6 and that remainder across c1-c3.
    requested = {
        "c1": {0: 6000, 1: 6000, 2: 3000},
        "c2": {2: 3000, 3: 6000, 4: 6000},
        "c3": {5: 6000, 6: 6000, 7: 3000},
    }
    used = {label: 0 for label in range(10)}
    result = {}
    for client_id, class_counts in requested.items():
        pieces = []
        for label, count in class_counts.items():
            start = used[label]
            stop = start + count
            if stop > len(by_class[label]):
                actual = len(by_class[label]) - start
                raise ValueError(f"Cannot build {client_id} class {label}: need {count}, have {actual}")
            pieces.append(by_class[label][start:stop])
            used[label] = stop
        indices = rng.permutation(np.concatenate(pieces))
        if len(indices) != 15_000:
            raise AssertionError(f"{client_id} shard has {len(indices)} samples")
        result[client_id] = indices

    unassigned = [int(i) for label, ids in by_class.items() for i in ids[used[label]:]]
    if unassigned:
        raise ValueError("The supplied c4 non-IID shard does not match the documented class allocation")
    return result


def prepare(force: bool = False) -> None:
    train_x = read_idx_images(ROOT / "train-images-idx3-ubyte")
    train_y = read_idx_labels(ROOT / "train-labels-idx1-ubyte")
    test_x = read_idx_images(ROOT / "t10k-images-idx3-ubyte")
    test_y = read_idx_labels(ROOT / "t10k-labels-idx1-ubyte")
    if len(train_y) != 60_000 or len(test_y) != 10_000:
        raise ValueError("Expected Fashion-MNIST with 60,000 train and 10,000 test examples")

    c4_iid = load_fixed_c4("iid", train_x, train_y)
    c4_noniid = load_fixed_c4("noniid", train_x, train_y)
    rng = np.random.default_rng(SEED)

    for scenario, c4_indices in (("iid", c4_iid), ("noniid", c4_noniid)):
        out_dir = PROCESSED / scenario
        out_dir.mkdir(parents=True, exist_ok=True)
        if scenario == "iid":
            remaining = np.setdiff1d(np.arange(len(train_y)), c4_indices, assume_unique=False)
            remaining = rng.permutation(remaining)
            other_shards = {cid: remaining[i * 15_000:(i + 1) * 15_000]
                            for i, cid in enumerate(("c1", "c2", "c3"))}
        else:
            other_shards = make_noniid_shards(train_x, train_y, c4_indices, rng)
        for client_id, indices in other_shards.items():
            path = out_dir / f"{client_id}.npz"
            if path.exists() and not force:
                with np.load(path) as existing:
                    matches = (np.array_equal(existing["idx"], indices.astype(np.uint32)) and
                               np.array_equal(existing["X"], train_x[indices]) and
                               np.array_equal(existing["y"], train_y[indices]))
                if not matches:
                    raise FileExistsError(f"Existing shard differs from this build: {path}; use --force only if intended")
                continue
            save_shard(path, train_x, train_y, indices)

    # Shared public images are drawn from the official test pool without labels;
    # all other test examples remain held out for evaluation.
    public_path = PROCESSED / "public.npz"
    if not force and public_path.exists():
        with np.load(PROCESSED / "public.npz") as existing:
            public_x = existing["X"].copy()
        if public_x.shape != (2000, 28, 28):
            raise ValueError("Existing public.npz has unexpected shape; use --force to rebuild")
        test_lookup = {image.tobytes(): i for i, image in enumerate(test_x)}
        try:
            public_ids = np.array([test_lookup[image.tobytes()] for image in public_x], dtype=np.int64)
        except KeyError as exc:
            raise ValueError("Existing public images do not match the local official test set; use --force") from exc
        if len(np.unique(public_ids)) != 2000:
            raise ValueError("Existing public set contains duplicate test images; use --force")
    else:
        public_ids = rng.permutation(len(test_y))[:2000]
        np.savez_compressed(PROCESSED / "public.npz", X=test_x[public_ids])
    eval_ids = np.setdiff1d(np.arange(len(test_y)), public_ids, assume_unique=False)
    eval_path = PROCESSED / "test.npz"
    if eval_path.exists() and not force:
        with np.load(eval_path) as existing:
            if existing["X"].shape != (8000, 28, 28) or existing["y"].shape != (8000,):
                raise ValueError(f"Existing {eval_path} has unexpected shape; use --force to rebuild")
    else:
        np.savez_compressed(eval_path, X=test_x[eval_ids], y=test_y[eval_ids])

    distributions = {}
    for scenario in ("iid", "noniid"):
        distributions[scenario] = {}
        for client_id in CLIENTS:
            with np.load(PROCESSED / scenario / f"{client_id}.npz") as shard:
                counts = np.bincount(shard["y"], minlength=10).astype(int).tolist()
                if len(shard["y"]) != 15_000:
                    raise ValueError(f"{scenario}/{client_id} does not have 15,000 samples")
                distributions[scenario][client_id] = {str(k): v for k, v in enumerate(counts)}
    (PROCESSED / "distributions.json").write_text(json.dumps(distributions, indent=2), encoding="utf-8")
    make_smoke_files(rng)
    print("Fashion-MNIST data prepared and c4 shards validated.")
    print("Each client has 15,000 train samples; test.npz has 8,000 and public.npz has 2,000 unlabeled images.")
    print(f"Class counts: {PROCESSED / 'distributions.json'}")


def make_smoke_files(rng: np.random.Generator) -> None:
    out = PROCESSED / "smoke"
    out.mkdir(parents=True, exist_ok=True)
    source = PROCESSED / "iid" / "c4.npz"
    with np.load(source) as c4:
        x, y = c4["X"], c4["y"]
    for name, start in (("c1", 0), ("c2", 256)):
        np.savez_compressed(out / f"{name}.npz", X=x[start:start + 256], y=y[start:start + 256])
    with np.load(PROCESSED / "public.npz") as public:
        ids = rng.permutation(len(public["X"]))[:128]
        np.savez_compressed(out / "public.npz", X=public["X"][ids])
    with np.load(PROCESSED / "test.npz") as test:
        np.savez_compressed(out / "test.npz", X=test["X"][:512], y=test["y"][:512])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Rebuild generated shards and evaluation files")
    args = parser.parse_args()
    prepare(force=args.force)


if __name__ == "__main__":
    main()
