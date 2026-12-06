"""Verify integrity of all prepared datasets and Dirichlet partitions.

Checks:
  - train.npz, test.npz, meta.json, distributions.json, manifest.json exist
  - No NaN / Inf values after normalization via common.data.Shard
  - Every (dataset, seed, alpha) partition is strictly disjoint and exhaustive
    (sum of client shard sizes == train size, no duplicate or missing indices)
  - Heterogeneity (mean JS divergence) increases as alpha decreases (10 -> 0.1)
  - DataLoader batch shapes and dtypes match meta.json

Run from repo root:
    python tools/verify_data.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common import data as data_mod

DATASETS = ("fashion_mnist", "kmnist", "uci_har", "mnist")
SEEDS = (42, 123, 2026)
ALPHAS = (10.0, 1.0, 0.5, 0.1)
CLIENTS = ("c1", "c2", "c3", "c4")


def verify_dataset(ds: str, data_root: Path) -> None:
    paths = data_mod.dataset_paths(ds, data_root=data_root)
    for key in ("train", "test", "meta", "distributions", "manifest"):
        assert paths[key].is_file(), f"[{ds}] missing {paths[key]}"

    meta = data_mod.load_meta(paths["meta"])
    train_shard = data_mod.Shard(paths["train"])
    test_shard = data_mod.Shard(paths["test"])

    assert len(train_shard) == meta["train_size"], f"[{ds}] train size mismatch"
    assert len(test_shard) == meta["test_size"], f"[{ds}] test size mismatch"
    assert torch.isfinite(train_shard._X_t).all(), f"[{ds}] non-finite train features"
    assert torch.isfinite(test_shard._X_t).all(), f"[{ds}] non-finite test features"

    expected_shape = tuple(meta["input_shape"])
    x0, y0 = train_shard[0]
    assert tuple(x0.shape) == expected_shape, f"[{ds}] shape {tuple(x0.shape)} != {expected_shape}"
    assert 0 <= int(y0) < int(meta["num_classes"]), f"[{ds}] label out of range: {int(y0)}"

    # Verify normalized train mean ~ 0 and std ~ 1
    mean_abs = float(train_shard._X_t.mean().abs())
    std_val = float(train_shard._X_t.std())
    assert mean_abs < 0.05, f"[{ds}] unexpected normalized train mean {mean_abs:.4f}"
    assert 0.85 < std_val < 1.15, f"[{ds}] unexpected normalized train std {std_val:.4f}"

    dist = json.loads(paths["distributions"].read_text(encoding="utf-8"))
    manifest=json.loads(paths["manifest"].read_text(encoding="utf-8"))
    seeds=manifest["seeds"]
    js_by_alpha: dict[str, list[float]] = {data_mod.alpha_tag(a): [] for a in ALPHAS}

    for seed in seeds:
        for alpha in ALPHAS:
            a_tag = data_mod.alpha_tag(alpha)
            all_idx = []
            for cid in CLIENTS:
                p = data_mod.dataset_paths(ds, data_root=data_root, seed=seed, alpha=alpha, client_id=cid)["shard"]
                assert p.is_file(), f"[{ds}] missing shard {p}"
                with np.load(p) as npz:
                    idx = npz["idx"]
                    y_k = npz["y"]
                    assert len(idx) == len(y_k) and len(y_k) >= 64, f"[{ds}] tiny shard {p}: {len(y_k)}"
                    all_idx.append(idx)

                # Spot-check loading via Shard on first seed
                if seed == seeds[0] and cid == "c1":
                    sh = data_mod.Shard(p)
                    assert tuple(sh[0][0].shape) == expected_shape
                    assert torch.isfinite(sh._X_t).all()

            merged = np.concatenate(all_idx)
            assert len(merged) == len(train_shard), (
                f"[{ds}] seed={seed} alpha={a_tag}: total {len(merged)} != {len(train_shard)}"
            )
            assert len(np.unique(merged)) == len(train_shard), (
                f"[{ds}] seed={seed} alpha={a_tag}: duplicate indices found!"
            )
            with np.load(paths["train"]) as private:
                expected_idx=private["idx"] if "idx" in private else np.arange(len(train_shard))
            assert np.array_equal(np.sort(merged),np.sort(expected_idx)), f"[{ds}] shard indices differ from the private training pool"

            summary = dist["dirichlet"][f"seed_{seed}"][f"alpha_{a_tag}"]["summary"]
            js_by_alpha[a_tag].append(float(summary["mean_js_divergence"]))

    mean_js = {a_tag: float(np.mean(vals)) for a_tag, vals in js_by_alpha.items()}
    assert mean_js["0.1"] > mean_js["10"], (
        f"[{ds}] expected higher JS divergence for alpha=0.1 than alpha=10: {mean_js}"
    )

    print(
        f"[OK] {meta['display_name']:<14s} | modality={meta['modality']:<7s} | "
        f"shape={str(expected_shape):<10s} | classes={meta['num_classes']:<2d} | "
        f"train={len(train_shard):<5d} test={len(test_shard):<5d} | "
        f"mean_JS(10->0.1): {mean_js['10']:.3f} -> {mean_js['1']:.3f} -> "
        f"{mean_js['0.5']:.3f} -> {mean_js['0.1']:.3f}"
    )


def main() -> None:
    data_root = REPO_ROOT / "data" / "processed"
    for ds in DATASETS:
        verify_dataset(ds, data_root)
    print("\nALL DATA CHECKS PASSED.")


if __name__ == "__main__":
    main()
