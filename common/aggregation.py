"""Tensor aggregation methods shared by the coordinator and elected clients."""
import math
import numpy as np

METHODS = ("fedavg", "median", "trimmed_mean", "geometric_median")
EXAM_METHODS = ("fedavg", "median", "geometric_median")


def geometric_weights(vectors, counts):
    """Smoothed Weiszfeld iterations on complete updates, using sample weights."""
    prior = np.asarray(counts, dtype=np.float64)
    prior /= prior.sum()
    weights = prior.copy()
    estimate = np.sum(vectors * weights[:, None], axis=0)
    for _ in range(20):
        distances = np.linalg.norm(vectors - estimate, axis=1)
        weights = prior / np.maximum(distances, 1e-6)
        weights /= weights.sum()
        next_estimate = np.sum(vectors * weights[:, None], axis=0)
        if np.linalg.norm(next_estimate - estimate) <= 1e-6:
            break
        estimate = next_estimate
    return weights


def validate_arrays(arrays, counts, trim_ratio):
    if not arrays or len(arrays) != len(counts) or any(isinstance(n, bool) or not isinstance(n, int) or n <= 0 for n in counts):
        raise ValueError("Need one positive sample count per update")
    if not 0 <= trim_ratio < .5:
        raise ValueError("trim_ratio must be in [0, .5)")
    first = arrays[0]
    if not isinstance(first, np.ndarray) or any(not isinstance(a, np.ndarray) or a.dtype != np.float32
            or a.shape != first.shape or not np.isfinite(a).all() for a in arrays):
        raise ValueError("Updates must be finite float32 arrays with identical shapes")


def aggregate_arrays(arrays, counts, method="fedavg", trim_ratio=.25):
    if method not in METHODS:
        raise ValueError(f"Unknown aggregation method: {method}")
    validate_arrays(arrays, counts, trim_ratio)
    first = arrays[0]
    if method == "fedavg":
        result = np.zeros_like(first, dtype=np.float64)
        for array, count in zip(arrays, counts):
            result += array.astype(np.float64) * (count/sum(counts))
    elif method == "geometric_median":
        vectors = np.stack(arrays).reshape(len(arrays), -1).astype(np.float64)
        weights = geometric_weights(vectors, counts)
        result = np.sum(vectors * weights[:, None], axis=0).reshape(first.shape)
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
        if method == "geometric_median":
            names = sorted(payloads[0])
            for name in names:
                validate_arrays([p[name] for p in payloads], counts, trim_ratio)
            vectors = np.stack([np.concatenate([p[name].ravel() for name in names]) for p in payloads]).astype(np.float64)
            weights = geometric_weights(vectors, counts)
            return {name: np.sum(np.stack([p[name] for p in payloads]).astype(np.float64)
                                 * weights.reshape((-1,) + (1,) * payloads[0][name].ndim), axis=0).astype(np.float32)
                    for name in names}
        return {name: aggregate_arrays([p[name] for p in payloads], counts, method, trim_ratio) for name in payloads[0]}
    result = aggregate_arrays(payloads, counts, method, trim_ratio)
    totals = result.sum(axis=1, keepdims=True)
    if (result < 0).any() or (totals <= 0).any():
        raise ValueError("Invalid aggregated probabilities")
    return (result/totals).astype(np.float32)
