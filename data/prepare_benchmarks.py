"""Prepare four independent benchmarks without modifying fixed team shards.

python -m data.prepare_benchmarks
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from data.benchmark_sources import (DATASET_SPECS, class_counts, dirichlet_partition,
                                    load_raw_dataset, normalized_entropy, js_divergence_base2, alpha_tag, download_file)

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("fashion_mnist", "kmnist", "uci_har", "mnist")
MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
# Published by keras-team/keras, keras/src/datasets/mnist.py.
MNIST_SHA256 = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"
MNIST_SPEC = {"display_name": "MNIST", "modality": "image", "input_shape": [1, 28, 28],
              "num_classes": 10, "class_names": [str(c) for c in range(10)]}


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def save(path, X, y=None, indices=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    values = {"X": X}
    if y is not None:
        values["y"] = y.astype(np.int64)
    if indices is not None:
        values["idx"] = indices.astype(np.int64)
    np.savez_compressed(path, **values)


def raw_dataset(name, raw_root, mnist_file):
    if name != "mnist":
        return load_raw_dataset(name, raw_root)
    if not mnist_file.is_file():
        if mnist_file != Path.home() / ".keras/datasets/mnist.npz":
            raise FileNotFoundError(f"MNIST local no encontrado: {mnist_file}; revisa --mnist-file")
        mnist_file = raw_root / "mnist/mnist.npz"
        download_file([MNIST_URL], mnist_file)
        if hashlib.sha256(mnist_file.read_bytes()).hexdigest() != MNIST_SHA256:
            raise ValueError("El archivo MNIST descargado no coincide con el SHA-256 oficial de Keras")
    with np.load(mnist_file, allow_pickle=False) as data:
        return data["x_train"].copy(), data["y_train"].copy(), data["x_test"].copy(), data["y_test"].copy(), {
            "source_urls": [MNIST_URL], "source_sha256": hashlib.sha256(mnist_file.read_bytes()).hexdigest()}


def normalization(X, modality):
    if modality == "image":
        return {"scale": 255., "mean": float(X.mean(dtype=np.float64) / 255.),
                "std": max(1e-8, float(X.std(dtype=np.float64) / 255.))}
    return {"scale": 1., "mean": X.mean(axis=0, dtype=np.float64).tolist(),
            "std": np.maximum(X.std(axis=0, dtype=np.float64), 1e-8).tolist()}


def prepare(name, args):
    print(f"[benchmarks] Preparando {name}", flush=True)
    spec = MNIST_SPEC if name == "mnist" else DATASET_SPECS[name]
    X, y, test_X, test_y, source = raw_dataset(name, args.raw, args.mnist_file)
    k = spec["num_classes"]
    if X.shape[0] != len(y) or not np.isfinite(X).all() or not np.isfinite(test_X).all():
        raise ValueError(f"Datos inválidos en {name}")
    if set(np.unique(y)) != set(range(k)) or not set(np.unique(test_y)).issubset(range(k)):
        raise ValueError(f"Etiquetas inválidas en {name}")
    rng = np.random.default_rng(args.public_seed)
    # Stratify the public pool so every class has examples, without touching test.
    public_parts = []
    public_per_class = 200 if spec["modality"] == "image" else 40
    for c in range(k):
        indices = np.flatnonzero(y == c)
        public_parts.append(rng.permutation(indices)[:min(public_per_class, len(indices)//4)])
    public_idx = np.concatenate(public_parts)
    private_idx = np.setdiff1d(np.arange(len(y)), public_idx)
    private_X, private_y = X[private_idx], y[private_idx]
    client_count = getattr(args, "clients", 4)
    clients = [f"c{i}" for i in range(1, client_count + 1)]
    dataset_root = args.out if client_count == 4 else args.out / f"clients_{client_count}"
    folder = dataset_root / name
    folder.mkdir(parents=True, exist_ok=True)
    save(folder / "train.npz", private_X, private_y, private_idx)
    save(folder / "public.npz", X[public_idx], indices=public_idx)
    save(folder / "test.npz", test_X, test_y)
    emitted = [folder / name for name in ("train.npz", "public.npz", "test.npz")]
    meta = {**{key: spec[key] for key in ("display_name", "modality", "input_shape", "num_classes", "class_names")},
            "name": name, "train_size": len(private_y), "public_size": len(public_idx), "test_size": len(test_y),
            "seeds": args.seeds, "alphas": args.alphas, "clients": clients,
            "normalization": normalization(private_X, spec["modality"]),
            "preprocessing": "normalization fitted on private training pool only; public excluded from train; official test untouched",
            "public_seed": args.public_seed, "source_urls": source.get("source_urls"),
            "source_sha256": source.get("source_sha256")}
    write_json(folder / "meta.json", meta)
    distributions = {"dataset": name, "display_name": spec["display_name"], "class_names": spec["class_names"],
                     "num_classes": k, "seeds": args.seeds, "alphas": args.alphas,
                     "clients": clients, "dirichlet": {}, "iid": {}}
    global_counts = np.bincount(private_y.astype(int), minlength=k)
    for seed in args.seeds:
        seed_key = f"seed_{seed}"
        distributions["dirichlet"][seed_key] = {}
        scenarios = [("iid", None, np.array_split(np.random.default_rng(seed).permutation(len(private_y)), client_count))]
        for alpha in args.alphas:
            chunks, _ = dirichlet_partition(private_y, client_count, alpha, seed, k, dataset_salt=DATASETS.index(name)+1)
            scenarios.append(("non-iid", alpha, chunks))
        for partition, alpha, chunks in scenarios:
            relative = Path("iid") / seed_key if partition == "iid" else Path("dirichlet") / seed_key / f"alpha_{alpha_tag(alpha)}"
            entries = {}
            all_idx = np.concatenate(chunks)
            if len(np.unique(all_idx)) != len(private_y) or set(all_idx.tolist()) != set(range(len(private_y))):
                raise ValueError("Partición no disjunta/exhaustiva")
            for cid, indices in zip(clients, chunks):
                counts = class_counts(private_y[indices], k)
                values = np.array(list(counts.values()))
                save(folder / relative / f"{cid}.npz", private_X[indices], private_y[indices], private_idx[indices])
                emitted.append(folder / relative / f"{cid}.npz")
                entries[cid] = {"counts": counts, "total": len(indices), "entropy_norm": normalized_entropy(values),
                                "js_divergence": js_divergence_base2(values, global_counts)}
            summary = {"alpha": alpha, "seed": seed,
                       "mean_entropy_norm": float(np.mean([c["entropy_norm"] for c in entries.values()])),
                       "mean_js_divergence": float(np.mean([c["js_divergence"] for c in entries.values()]))}
            entry = {"clients": entries, "summary": summary}
            if partition == "iid":
                distributions["iid"][seed_key] = entry
            else:
                distributions["dirichlet"][seed_key][f"alpha_{alpha_tag(alpha)}"] = entry
            print(f"[benchmarks] {name} {partition} seed={seed} alpha={alpha}: {[len(i) for i in chunks]}", flush=True)
    write_json(folder / "distributions.json", distributions)
    manifest = {"dataset": name, "seeds": args.seeds, "alphas": args.alphas, "public_seed": args.public_seed,
                "train": len(private_y), "public": len(public_idx), "test": len(test_y), "files": {}}
    for path in sorted(emitted):
        manifest["files"][path.relative_to(folder).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    write_json(folder / "manifest.json", manifest)
    return {"dataset": name, "train": len(private_y), "public": len(public_idx), "test": len(test_y),
            "classes": k, "modality": spec["modality"], "path": str(folder)}


def main():
    parser = argparse.ArgumentParser(description="Preparar los cuatro benchmarks del examen")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--clients", type=int, choices=(4, 8, 16), default=4)
    parser.add_argument("--alphas", nargs="+", type=float, default=[10., 1., .5, .1])
    parser.add_argument("--public-seed", type=int, default=2026)
    parser.add_argument("--raw", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--out", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--mnist-file", type=Path, default=Path.home() / ".keras/datasets/mnist.npz")
    args = parser.parse_args()
    if any(alpha <= 0 for alpha in args.alphas) or any(seed < 0 for seed in args.seeds) or args.public_seed < 0:
        parser.error("Alpha debe ser positivo; las semillas no pueden ser negativas")
    results = [prepare(name, args) for name in args.datasets]
    dataset_root = args.out if args.clients == 4 else args.out / f"clients_{args.clients}"
    inventory = []
    for name in DATASETS:
        folder = dataset_root / name
        if all((folder / f).is_file() for f in ("meta.json", "manifest.json", "train.npz", "public.npz", "test.npz")):
            meta = json.loads((folder / "meta.json").read_text(encoding="utf-8-sig"))
            inventory.append({"dataset": name, "train": meta["train_size"], "public": meta["public_size"],
                              "test": meta["test_size"], "classes": meta["num_classes"],
                              "modality": meta["modality"], "path": str(folder.relative_to(ROOT)) if folder.is_relative_to(ROOT) else str(folder)})
    write_json(dataset_root / "benchmark_inventory.json", {"datasets": inventory})
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
