"""Download and preprocess the 3 benchmark datasets and build Dirichlet partitions.

Datasets:
  1. fashion_mnist  (28x28 grayscale images, 10 classes, 60k train / 10k test)
  2. kmnist         (28x28 grayscale images, 10 classes, 60k train / 10k test)
  3. uci_har        (561 smartphone sensor features, 6 classes, 7,352 train / 2,947 test)

For each dataset, creates under data/processed/<dataset>/:
  train.npz                                       full training set (for traditional ML)
  test.npz                                        shared held-out test set
  meta.json                                       modality, shape, classes, normalization stats
  dirichlet/seed_<S>/alpha_<A>/<client>.npz       disjoint Dirichlet shards (X, y, idx)
  distributions.json                              per-client class counts & heterogeneity metrics
  manifest.json                                   reproducibility metadata & SHA-256 checksums

Run from the repository root:
    python data/prepare.py
    python data/prepare.py --datasets fashion_mnist uci_har --alphas 10 1 0.5 0.1 --seeds 42 123 2026
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import struct
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

DEFAULT_DATASETS = ("fashion_mnist", "kmnist", "uci_har")
DEFAULT_CLIENTS = ("c1", "c2", "c3", "c4")
DEFAULT_ALPHAS = (10.0, 1.0, 0.5, 0.1)
DEFAULT_SEEDS = (42, 123, 2026)

# Legacy smoke-test slice sizes (Fashion-MNIST only, preserves tools/smoke_local.py)
SMOKE_SIZE = 2500
SMOKE_PUBLIC_SIZE = 600
SMOKE_TEST_SIZE = 400

DATASET_SPECS = {
    "fashion_mnist": {
        "display_name": "Fashion-MNIST",
        "modality": "image",
        "input_shape": [1, 28, 28],
        "num_classes": 10,
        "class_names": [
            "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
            "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
        ],
        "urls": [
            "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",
        ],
        "files": {
            "train_images": "train-images-idx3-ubyte.gz",
            "train_labels": "train-labels-idx1-ubyte.gz",
            "test_images": "t10k-images-idx3-ubyte.gz",
            "test_labels": "t10k-labels-idx1-ubyte.gz",
        },
    },
    "kmnist": {
        "display_name": "KMNIST",
        "modality": "image",
        "input_shape": [1, 28, 28],
        "num_classes": 10,
        "class_names": ["o", "ki", "su", "tsu", "na", "ha", "ma", "ya", "re", "wo"],
        "urls": [
            "https://codh.rois.ac.jp/kmnist/dataset/kmnist/",
            "http://codh.rois.ac.jp/kmnist/dataset/kmnist/",
        ],
        "files": {
            "train_images": "train-images-idx3-ubyte.gz",
            "train_labels": "train-labels-idx1-ubyte.gz",
            "test_images": "t10k-images-idx3-ubyte.gz",
            "test_labels": "t10k-labels-idx1-ubyte.gz",
        },
    },
    "uci_har": {
        "display_name": "UCI HAR",
        "modality": "tabular",
        "input_shape": [561],
        "num_classes": 6,
        "class_names": [
            "WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS",
            "SITTING", "STANDING", "LAYING",
        ],
        "urls": [
            "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip",
            "https://archive.ics.uci.edu/ml/machine-learning-databases/00240/UCI%20HAR%20Dataset.zip",
        ],
        "archive_name": "uci_har.zip",
    },
}


def log(message: str) -> None:
    print(f"[prepare] {message}", flush=True)


def alpha_tag(alpha: float) -> str:
    """Format alpha cleanly for directory names and keys: 10.0 -> '10', 0.5 -> '0.5'."""
    if float(alpha).is_integer():
        return str(int(alpha))
    return f"{float(alpha):g}"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(urls: list[str], target: Path, timeout: int = 180) -> str:
    """Download target from the first working URL in urls. Returns the URL used."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size > 0:
        log(f"cached: {target} ({target.stat().st_size:,} bytes)")
        return urls[0]
    last_exc = None
    headers = {"User-Agent": "Mozilla/5.0 (FederatedLearningExam/1.0)"}
    for url in urls:
        log(f"downloading {url}")
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp, open(target, "wb") as out:
                out.write(resp.read())
            if target.stat().st_size == 0:
                raise IOError("downloaded 0 bytes")
            log(f"  -> {target} ({target.stat().st_size:,} bytes)")
            return url
        except Exception as exc:
            last_exc = exc
            log(f"  failed ({exc}); trying fallback if available ...")
            if target.exists():
                target.unlink()
    raise RuntimeError(f"Could not download {target.name} from any URL: {last_exc}")


# ------------------------------------------------------------------ loaders
def _load_idx_images(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as handle:
        raw = handle.read()
    magic, count, rows, cols = struct.unpack(">IIII", raw[:16])
    if magic != 2051:
        raise ValueError(f"{path}: unexpected IDX image magic {magic}")
    return np.frombuffer(raw, dtype=np.uint8, offset=16).reshape(count, rows, cols).copy()


def _load_idx_labels(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as handle:
        raw = handle.read()
    magic, count = struct.unpack(">II", raw[:8])
    if magic != 2049:
        raise ValueError(f"{path}: unexpected IDX label magic {magic}")
    return np.frombuffer(raw, dtype=np.uint8, offset=8).reshape(count).copy()


def load_idx_dataset(name: str, raw_root: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    spec = DATASET_SPECS[name]
    ds_raw = raw_root / name
    # Backwards-compat: reuse fashion-mnist files already in data/raw/ if present
    used_urls = {}
    local_paths = {}
    for key, fname in spec["files"].items():
        legacy_path = raw_root / fname
        target = ds_raw / fname
        if name == "fashion_mnist" and not target.exists() and legacy_path.exists() and legacy_path.stat().st_size > 0:
            target = legacy_path
        else:
            candidate_urls = [base + fname for base in spec["urls"]]
            used_urls[key] = download_file(candidate_urls, target)
        local_paths[key] = target

    X_train = _load_idx_images(local_paths["train_images"])
    y_train = _load_idx_labels(local_paths["train_labels"])
    X_test = _load_idx_images(local_paths["test_images"])
    y_test = _load_idx_labels(local_paths["test_labels"])

    scaled = X_train.astype(np.float32) / 255.0
    mean = float(scaled.mean())
    std = float(scaled.std())
    norm_meta = {
        "scale": 255.0,
        "mean": round(mean, 6),
        "std": round(std, 6),
        "source_urls": used_urls or spec["urls"],
    }
    return X_train, y_train, X_test, y_test, norm_meta


def _extract_uci_har_from_zip(zf: zipfile.ZipFile) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    names = zf.namelist()
    # Outer UCI zip wraps an inner "UCI HAR Dataset.zip"
    nested = [n for n in names if n.lower().endswith("uci har dataset.zip")]
    if nested:
        with zf.open(nested[0]) as inner_bytes:
            with zipfile.ZipFile(io.BytesIO(inner_bytes.read())) as inner_zf:
                return _extract_uci_har_from_zip(inner_zf)

    def find_member(suffix: str) -> str:
        matches = [n for n in names if n.replace("\\", "/").endswith(suffix) and "__MACOSX" not in n]
        if not matches:
            raise FileNotFoundError(f"Missing {suffix!r} inside UCI HAR archive")
        return matches[0]

    def read_matrix(suffix: str) -> np.ndarray:
        with zf.open(find_member(suffix)) as handle:
            return np.loadtxt(handle, dtype=np.float32)

    def read_labels(suffix: str) -> np.ndarray:
        with zf.open(find_member(suffix)) as handle:
            y = np.loadtxt(handle, dtype=np.int64)
        # Original labels are 1..6 -> shift to 0..5
        if y.min() == 1 and y.max() == 6:
            y = y - 1
        return y.astype(np.uint8)

    X_train = read_matrix("train/X_train.txt")
    y_train = read_labels("train/y_train.txt")
    X_test = read_matrix("test/X_test.txt")
    y_test = read_labels("test/y_test.txt")
    return X_train, y_train, X_test, y_test


def load_uci_har(raw_root: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    spec = DATASET_SPECS["uci_har"]
    archive_path = raw_root / "uci_har" / spec["archive_name"]
    used_url = download_file(spec["urls"], archive_path)

    log("parsing UCI HAR archive ...")
    with zipfile.ZipFile(archive_path, "r") as zf:
        X_train, y_train, X_test, y_test = _extract_uci_har_from_zip(zf)

    if not np.isfinite(X_train).all() or not np.isfinite(X_test).all():
        raise ValueError("UCI HAR contains non-finite values")

    # Fit per-feature standardization statistics strictly on training data (no leakage)
    mean = X_train.mean(axis=0, dtype=np.float64)
    std = X_train.std(axis=0, dtype=np.float64)
    std = np.where(std < 1e-8, 1.0, std)

    norm_meta = {
        "scale": 1.0,
        "mean": [round(float(v), 6) for v in mean],
        "std": [round(float(v), 6) for v in std],
        "source_urls": [used_url],
    }
    return X_train.astype(np.float32), y_train, X_test.astype(np.float32), y_test, norm_meta


def load_raw_dataset(name: str, raw_root: Path):
    if name in ("fashion_mnist", "kmnist"):
        return load_idx_dataset(name, raw_root)
    if name == "uci_har":
        return load_uci_har(raw_root)
    raise ValueError(f"Unsupported dataset: {name!r}")


# ------------------------------------------------------ Dirichlet partition
DATASET_SEED_SALT = {
    "fashion_mnist": 1,
    "kmnist": 2,
    "uci_har": 3,
}


def dirichlet_partition(
    y: np.ndarray,
    num_clients: int,
    alpha: float,
    seed: int,
    num_classes: int,
    dataset_salt: int = 0,
    min_samples: int | None = None,
    max_attempts: int = 1000,
) -> tuple[list[np.ndarray], int]:
    """Partition training indices across num_clients via class-wise Dirichlet(alpha).

    Returns (list_of_client_index_arrays, attempts_used).
    Guarantees:
      - Disjoint and exhaustive partition of range(len(y)).
      - Every client receives at least min_samples examples.
      - Independent deterministic draws per (dataset, seed, alpha).
    """
    n_total = len(y)
    if min_samples is None:
        min_samples = max(64, int(0.05 * n_total / num_clients))

    alpha_int = int(round(float(alpha) * 1000))
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(dataset_salt), alpha_int]))
    class_indices = [np.where(y == c)[0] for c in range(num_classes)]

    for attempt in range(1, max_attempts + 1):
        buckets: list[list[np.ndarray]] = [[] for _ in range(num_clients)]
        for idx_c in class_indices:
            if len(idx_c) == 0:
                continue
            perm = rng.permutation(idx_c)
            proportions = rng.dirichlet(np.full(num_clients, float(alpha), dtype=np.float64))
            # Convert proportions to exact split indices summing to len(perm)
            split_pts = (np.cumsum(proportions)[:-1] * len(perm)).astype(int)
            parts = np.split(perm, split_pts)
            for k in range(num_clients):
                if len(parts[k]) > 0:
                    buckets[k].append(parts[k])

        client_arrays = [
            np.concatenate(b).astype(np.uint32) if b else np.empty(0, dtype=np.uint32)
            for b in buckets
        ]
        if min(len(arr) for arr in client_arrays) >= min_samples:
            for arr in client_arrays:
                rng.shuffle(arr)
            # Strict integrity assertion
            merged = np.concatenate(client_arrays)
            if len(merged) != n_total or len(np.unique(merged)) != n_total:
                raise RuntimeError("Dirichlet partition failed disjoint/exhaustive check")
            return client_arrays, attempt

    raise RuntimeError(
        f"Failed to satisfy min_samples={min_samples} for alpha={alpha}, seed={seed} "
        f"after {max_attempts} attempts"
    )


# -------------------------------------------------------- metrics & saving
def class_counts(y: np.ndarray, num_classes: int) -> dict[str, int]:
    counts = np.bincount(y.astype(np.int64), minlength=num_classes)
    return {str(c): int(n) for c, n in enumerate(counts)}


def normalized_entropy(counts: np.ndarray) -> float:
    total = float(counts.sum())
    if total <= 0:
        return 0.0
    p = counts[counts > 0].astype(np.float64) / total
    h = float(-np.sum(p * np.log(p)))
    max_h = float(np.log(len(counts)))
    return h / max_h if max_h > 0 else 0.0


def js_divergence_base2(p_counts: np.ndarray, q_counts: np.ndarray) -> float:
    """Jensen-Shannon divergence (base 2, bounded in [0, 1])."""
    p = p_counts.astype(np.float64) / max(float(p_counts.sum()), 1.0)
    q = q_counts.astype(np.float64) / max(float(q_counts.sum()), 1.0)
    m = 0.5 * (p + q)

    def _kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))

    return 0.5 * _kl(p, m) + 0.5 * _kl(q, m)


def save_npz(path: Path, X: np.ndarray, y: np.ndarray, idx: np.ndarray | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if idx is None:
        np.savez(path, X=X, y=y.astype(np.uint8))
    else:
        np.savez(path, X=X, y=y.astype(np.uint8), idx=idx.astype(np.uint32))


def write_legacy_smoke(
    out_root: Path,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    clients: list[str],
    seed: int = 42,
) -> None:
    """Keep data/processed/smoke/ intact so tools/smoke_local.py continues to pass."""
    rng = np.random.default_rng(seed)
    perm_train = rng.permutation(len(y_train))
    chunks = np.array_split(perm_train, len(clients))
    smoke_dir = out_root / "smoke"
    for cid, idx in zip(clients, chunks):
        small = idx[:SMOKE_SIZE]
        save_npz(smoke_dir / f"{cid}.npz", X_train[small], y_train[small], small)
    perm_test = rng.permutation(len(y_test))
    public_idx = perm_test[:SMOKE_PUBLIC_SIZE]
    eval_idx = perm_test[SMOKE_PUBLIC_SIZE:SMOKE_PUBLIC_SIZE + SMOKE_TEST_SIZE]
    smoke_dir.mkdir(parents=True, exist_ok=True)
    np.savez(smoke_dir / "public.npz", X=X_test[public_idx].astype(np.uint8))
    save_npz(smoke_dir / "test.npz", X_test[eval_idx], y_test[eval_idx])
    log(f"legacy smoke slices written to {smoke_dir}")


def prepare_dataset(
    name: str,
    raw_root: Path,
    out_root: Path,
    clients: list[str],
    alphas: list[float],
    seeds: list[int],
    write_smoke: bool = True,
) -> None:
    spec = DATASET_SPECS[name]
    num_classes = int(spec["num_classes"])
    ds_out = out_root / name

    log(f"=== Preparing dataset: {spec['display_name']} ({name}) ===")
    X_train, y_train, X_test, y_test, norm_meta = load_raw_dataset(name, raw_root)
    log(
        f"loaded {name}: train X={X_train.shape} ({X_train.dtype}), "
        f"test X={X_test.shape}, classes={num_classes}"
    )

    # Save full train & test sets (shared ground truth for Traditional, CenFL, Semi-Decentralized)
    save_npz(ds_out / "train.npz", X_train, y_train)
    save_npz(ds_out / "test.npz", X_test, y_test)

    if name == "fashion_mnist" and write_smoke:
        write_legacy_smoke(out_root, X_train, y_train, X_test, y_test, clients, seed=seeds[0])

    global_counts = np.bincount(y_train.astype(np.int64), minlength=num_classes)
    distributions: dict = {
        "dataset": name,
        "display_name": spec["display_name"],
        "num_classes": num_classes,
        "class_names": spec["class_names"],
        "clients": clients,
        "seeds": seeds,
        "alphas": [alpha_tag(a) for a in alphas],
        "train": {"counts": class_counts(y_train, num_classes), "total": int(len(y_train))},
        "test": {"counts": class_counts(y_test, num_classes), "total": int(len(y_test))},
        "dirichlet": {},
    }

    for seed in seeds:
        seed_key = f"seed_{seed}"
        distributions["dirichlet"][seed_key] = {}
        for alpha in alphas:
            a_tag = alpha_tag(alpha)
            alpha_key = f"alpha_{a_tag}"
            client_indices, attempts = dirichlet_partition(
                y_train,
                num_clients=len(clients),
                alpha=alpha,
                seed=seed,
                num_classes=num_classes,
                dataset_salt=DATASET_SEED_SALT.get(name, 0),
            )

            entry_clients = {}
            entropies = []
            js_divs = []
            totals = []

            for cid, idx in zip(clients, client_indices):
                X_k = X_train[idx]
                y_k = y_train[idx]
                shard_path = ds_out / "dirichlet" / seed_key / alpha_key / f"{cid}.npz"
                save_npz(shard_path, X_k, y_k, idx)

                c_arr = np.bincount(y_k.astype(np.int64), minlength=num_classes)
                ent = normalized_entropy(c_arr)
                js = js_divergence_base2(c_arr, global_counts)
                entropies.append(ent)
                js_divs.append(js)
                totals.append(int(len(y_k)))

                entry_clients[cid] = {
                    "counts": class_counts(y_k, num_classes),
                    "total": int(len(y_k)),
                    "entropy_norm": round(ent, 4),
                    "js_divergence": round(js, 4),
                }

            summary = {
                "alpha": float(alpha),
                "seed": int(seed),
                "attempts": int(attempts),
                "mean_entropy_norm": round(float(np.mean(entropies)), 4),
                "mean_js_divergence": round(float(np.mean(js_divs)), 4),
                "min_samples": int(min(totals)),
                "max_samples": int(max(totals)),
                "std_samples": round(float(np.std(totals)), 2),
            }
            distributions["dirichlet"][seed_key][alpha_key] = {
                "summary": summary,
                "clients": entry_clients,
            }
            log(
                f"  {name} | seed={seed:<4d} | alpha={a_tag:<4s} | "
                f"sizes={totals} | H_norm={summary['mean_entropy_norm']:.3f} | "
                f"JS={summary['mean_js_divergence']:.3f}"
            )

    meta = {
        "name": name,
        "display_name": spec["display_name"],
        "modality": spec["modality"],
        "input_shape": spec["input_shape"],
        "num_classes": num_classes,
        "class_names": spec["class_names"],
        "dtype": str(X_train.dtype),
        "train_size": int(len(y_train)),
        "test_size": int(len(y_test)),
        "normalization": {
            "scale": norm_meta["scale"],
            "mean": norm_meta["mean"],
            "std": norm_meta["std"],
        },
        "source_urls": norm_meta["source_urls"],
        "clients": clients,
        "seeds": seeds,
        "alphas": [float(a) for a in alphas],
    }
    meta_path = ds_out / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    dist_path = ds_out / "distributions.json"
    dist_path.write_text(json.dumps(distributions, indent=2), encoding="utf-8")

    files_sha = {}
    for rel in sorted(ds_out.rglob("*.npz")):
        files_sha[rel.relative_to(ds_out).as_posix()] = sha256(rel)
    manifest = {
        "dataset": name,
        "clients": clients,
        "seeds": seeds,
        "alphas": [float(a) for a in alphas],
        "counts": {
            "train": int(len(y_train)),
            "test": int(len(y_test)),
            "num_shards": len(seeds) * len(alphas) * len(clients),
        },
        "files": files_sha,
    }
    manifest_path = ds_out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log(f"wrote {meta_path}, {dist_path}, {manifest_path} ({len(files_sha)} npz files)")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description="Download datasets and build reproducible Dirichlet partitions"
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=list(DATASET_SPECS.keys()),
        default=list(DEFAULT_DATASETS),
        help="Datasets to prepare (default: all 3)",
    )
    parser.add_argument(
        "--alphas",
        nargs="+",
        type=float,
        default=list(DEFAULT_ALPHAS),
        help="Dirichlet alpha values (default: 10 1 0.5 0.1)",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=list(DEFAULT_SEEDS),
        help="Random seeds for repetitions (default: 42 123 2026)",
    )
    parser.add_argument(
        "--clients",
        nargs="+",
        default=list(DEFAULT_CLIENTS),
        help="Client IDs (default: c1 c2 c3 c4)",
    )
    parser.add_argument("--raw", default="data/raw", help="Raw download cache directory")
    parser.add_argument("--out", default="data/processed", help="Processed output root directory")
    parser.add_argument(
        "--no-smoke",
        action="store_true",
        help="Skip generating legacy smoke files for fashion_mnist",
    )
    args = parser.parse_args(argv)

    raw_root = Path(args.raw)
    out_root = Path(args.out)

    for ds in args.datasets:
        prepare_dataset(
            name=ds,
            raw_root=raw_root,
            out_root=out_root,
            clients=list(args.clients),
            alphas=list(args.alphas),
            seeds=list(args.seeds),
            write_smoke=not args.no_smoke,
        )
    log("all requested datasets prepared successfully.")


if __name__ == "__main__":
    main()
