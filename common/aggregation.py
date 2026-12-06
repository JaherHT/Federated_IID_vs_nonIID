"""Three tensor aggregation methods, usable on a coordinator or elected client."""
import math
import numpy as np

METHODS = ("fedavg", "median", "trimmed_mean")


def aggregate_arrays(arrays, counts, method="fedavg", trim_ratio=.25):
    if method not in METHODS:
        raise ValueError(f"Unknown aggregation method: {method}")
    if not arrays or len(arrays) != len(counts) or any(isinstance(n, bool) or not isinstance(n, int) or n <= 0 for n in counts):
        raise ValueError("Need one positive sample count per update")
    if not 0 <= trim_ratio < .5:
        raise ValueError("trim_ratio must be in [0, .5)")
    first = arrays[0]
    if not isinstance(first, np.ndarray) or any(not isinstance(a, np.ndarray) or a.dtype != np.float32
            or a.shape != first.shape or not np.isfinite(a).all() for a in arrays):
        raise ValueError("Updates must be finite float32 arrays with identical shapes")
    if method == "fedavg":
        result = np.zeros_like(first, dtype=np.float64)
        for array, count in zip(arrays, counts):
            result += array.astype(np.float64) * (count/sum(counts))
    elif method == "median":
        result = np.median(np.stack(arrays), axis=0)
    else:
        ordered = np.sort(np.stack(arrays), axis=0)
        trim = math.floor(len(arrays)*trim_ratio)
        result = ordered[trim:len(arrays)-trim].mean(axis=0, dtype=np.float64)
    return result.astype(np.float32)


def aggregate_payloads(updates, strategy, method="fedavg", trim_ratio=.25):
    if strategy not in {"fedavg", "logits"}:
        raise ValueError("Unknown exchange strategy")
    counts = [u["n_train"] for u in updates]
    key = "delta" if strategy == "fedavg" else "probs"
    payloads = [u[key] for u in updates]
    if key == "delta":
        if not payloads or any(not isinstance(p, dict) or set(p) != set(payloads[0]) for p in payloads):
            raise ValueError("Deltas must have the same parameter keys")
        return {name: aggregate_arrays([p[name] for p in payloads], counts, method, trim_ratio) for name in payloads[0]}
    result = aggregate_arrays(payloads, counts, method, trim_ratio)
    totals = result.sum(axis=1, keepdims=True)
    if (result < 0).any() or (totals <= 0).any():
        raise ValueError("Invalid aggregated probabilities")
    return (result/totals).astype(np.float32)
