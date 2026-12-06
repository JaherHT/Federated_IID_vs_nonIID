"""Host resource measurements; no invented fallback percentages."""
import time

try:
    import psutil
    psutil.cpu_percent(interval=None)  # prime the first measurement
except ImportError:
    psutil = None


def sample_resources():
    if psutil is None:
        return {"cpu": None, "ram": None, "sampled_at": time.time(), "available": False}
    return {"cpu": float(psutil.cpu_percent(interval=None)), "ram": float(psutil.virtual_memory().percent),
            "sampled_at": time.time(), "available": True}
