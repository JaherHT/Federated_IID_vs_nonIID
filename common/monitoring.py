"""Best-effort scalar telemetry. Never includes weights, samples or secrets."""
from __future__ import annotations

import json
import logging
import os
import threading
import time
import hashlib
from pathlib import Path


def partition_of(path):
    parts = Path(str(path).replace("\\", "/")).parts
    if any(p.lower() in {"noniid", "non-iid", "non_iid", "dirichlet"} for p in parts):
        return "non-iid"
    return "iid" if "iid" in parts else "unknown"


def dataset_of(path, configured=None):
    if configured:
        return str(configured)
    source = Path(path).resolve()
    for parent in source.parents:
        meta = parent / "meta.json"
        if meta.is_file():
            try:
                value = json.loads(meta.read_text(encoding="utf-8-sig"))
                return value.get("display_name") or value.get("name") or parent.name
            except (OSError, ValueError):
                pass
        if parent.name == "processed":
            # Legacy files have the fixed Fashion-MNIST format.
            return "Fashion-MNIST" if source.parent.name in {"iid", "noniid", "smoke", "processed"} else "unknown"
    return "unknown"


def local_client_monitor(client_id, **fields):
    safe_id = hashlib.sha256(str(client_id).encode()).hexdigest()[:12]
    folder = Path(__file__).resolve().parents[1] / ".monitor" / "clients" / f"{safe_id}_{os.getpid()}"
    return RunMonitor(folder, role="client", client_id=client_id, pid=os.getpid(), **fields)


class RunMonitor:
    def __init__(self, directory: Path, **initial):
        self.path = directory / "live_status.json"
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.state = {"phase": "starting", "round": 0, "clients": {},
                      "started_at": time.time(), **initial}
        self.thread = threading.Thread(target=self._heartbeat, daemon=True)

    def start(self):
        self.update()
        self.thread.start()

    def update(self, **fields):
        with self.lock:
            if "phase" in fields and (fields["phase"] != self.state.get("phase") or fields.get("round", self.state.get("round")) != self.state.get("round")):
                events = self.state.get("phase_history", [])
                self.state["phase_history"] = (events + [{"phase": fields["phase"], "round": fields.get("round", self.state.get("round")), "at": time.time()}])[-100:]
            self.state.update(fields)
            self.state["updated_at"] = time.time()
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                temporary = self.path.with_suffix(f".{os.getpid()}.tmp")
                temporary.write_text(json.dumps(self.state, allow_nan=False), encoding="utf-8")
                for attempt in range(6):
                    try:
                        os.replace(temporary, self.path)
                        break
                    except PermissionError:
                        if attempt == 5:
                            raise
                        time.sleep(0.02)
            except (OSError, ValueError, TypeError) as exc:
                logging.getLogger(__name__).debug("monitor write skipped: %s", exc)

    def client(self, client_id, **fields):
        # The server owns client events; heartbeat only serializes under lock.
        with self.lock:
            clients = {cid: dict(value) for cid, value in self.state["clients"].items()}
            clients[client_id] = {**clients.get(client_id, {}), **fields, "event_at": time.time()}
        self.update(clients=clients)

    def _heartbeat(self):
        while not self.stop_event.wait(2):
            self.update()

    def close(self, reason):
        self.stop_event.set()
        if self.thread.is_alive():
            self.thread.join(timeout=3)
        self.update(phase=reason, finished_at=time.time())
