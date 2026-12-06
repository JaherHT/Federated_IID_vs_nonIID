"""Preliminary traditional supervised baseline on each benchmark's private pool.

python -m tools.benchmark_baselines
"""
import argparse
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import csv
import json
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, log_loss
from sklearn.model_selection import train_test_split
from sklearn.exceptions import ConvergenceWarning
from scipy.special import log_expit, logsumexp

from common.data import load_meta, normalize_features

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("fashion_mnist", "kmnist", "uci_har", "mnist")


def sample(path, limit, seed):
    with np.load(path) as data:
        y = data["y"]
        indices = np.arange(len(y))
        if 0 < limit < len(y):
            indices, _ = train_test_split(indices, train_size=limit, stratify=y, random_state=seed)
        return data["X"][indices].copy(), y[indices].copy()


def main():
    parser = argparse.ArgumentParser(description="Baseline tradicional preliminar para cuatro datasets")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--train-limit", type=int, default=3000)
    parser.add_argument("--test-limit", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.train_limit < 10 or args.test_limit < 10:
        parser.error("Los límites deben ser al menos 10")
    out = ROOT / "runs" / f"traditional_baselines_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True)
    results = []
    for name in args.datasets:
        print(f"[baseline] {name}", flush=True)
        folder = ROOT / "data/processed" / name
        meta = load_meta(folder / "train.npz")
        X, y = sample(folder / "train.npz", args.train_limit, args.seed)
        test_X, test_y = sample(folder / "test.npz", args.test_limit, args.seed)
        X = normalize_features(X, meta).numpy().reshape(len(y), -1)
        test_X = normalize_features(test_X, meta).numpy().reshape(len(test_y), -1)
        model = SGDClassifier(loss="log_loss", max_iter=100, tol=1e-3, random_state=args.seed,
                              average=True, learning_rate="adaptive", eta0=.001)
        started = time.perf_counter()
        with warnings.catch_warnings(record=True) as fit_warnings:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(X, y)
        train_seconds = time.perf_counter()-started
        # Same normalized one-vs-rest sigmoids as predict_proba, evaluated in
        # log space so a row of large negative scores cannot become 0/0.
        scores = model.decision_function(test_X)
        log_probabilities = log_expit(scores)
        probabilities = np.exp(log_probabilities-logsumexp(log_probabilities,axis=1,keepdims=True))
        if not np.isfinite(probabilities).all():
            raise ValueError("Non-finite baseline probabilities")
        prediction = model.predict(test_X)
        labels = list(range(meta["num_classes"]))
        result = {"dataset": name, "mode": "traditional", "model": "SGDClassifier(log_loss)",
                  "seed": args.seed, "train_samples": len(y), "test_samples": len(test_y),
                  "accuracy": float(accuracy_score(test_y,prediction)),
                  "f1_macro": float(f1_score(test_y,prediction,labels=labels,average="macro",zero_division=0)),
                  "precision_macro": float(precision_score(test_y,prediction,labels=labels,average="macro",zero_division=0)),
                  "recall_macro": float(recall_score(test_y,prediction,labels=labels,average="macro",zero_division=0)),
                  "test_loss": float(log_loss(test_y,probabilities,labels=labels)),
                  "train_seconds": train_seconds, "iterations": int(model.n_iter_),
                  "learning_rate": "adaptive", "eta0": .001, "max_iter": 100,
                  "converged": not any(issubclass(w.category,ConvergenceWarning) for w in fit_warnings),
                  "preliminary": True}
        results.append(result)
        print(json.dumps(result),flush=True)
        (out / "results.json").write_text(json.dumps(results,indent=2))
        with (out / "results.csv").open("w",newline="",encoding="utf-8") as handle:
            writer=csv.DictWriter(handle,fieldnames=list(result))
            writer.writeheader()
            writer.writerows(results)
    print(f"Resultados preliminares: {out}",flush=True)


if __name__ == "__main__":
    main()
