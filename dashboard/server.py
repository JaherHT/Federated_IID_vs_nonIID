"""Read-only dashboard, with no dependencies beyond Python's standard library.

    python -m dashboard.server --port 8080
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import time
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from common.telemetry import MIB, communication_totals, round_traffic, valid_updates_per_mib

ROOT = Path(__file__).resolve().parents[1]
WEB = Path(__file__).with_name("web")
TERMINAL = {"completed", "interrupted", "error"}
RUN_ARTIFACTS = {"run_config.json", "metrics.csv", "live_status.json"}


def read_json(path):
    # Windows may briefly deny a read while the heartbeat atomically replaces
    # the destination. Retry that transient condition instead of flashing offline.
    for attempt in range(6):
        try:
            return json.loads(path.read_text(encoding="utf-8-sig"))
        except PermissionError:
            if attempt < 5:
                time.sleep(.01)
        except (OSError, ValueError):
            return {}
    return {}


@lru_cache(maxsize=256)
def _csv_cached(path, mtime, size):
    try:
        text = Path(path).read_text(encoding="utf-8-sig")
        # A writer may be halfway through its last row. Only expose flushed lines.
        text = text[:text.rfind("\n") + 1]
        result = []
        for row in csv.DictReader(io.StringIO(text)):
            if None in row or any(v is None for v in row.values()):
                continue
            for key, value in row.items():
                if key in {"client_id", "status", "clipped", "aggregator"}:
                    continue
                if value == "":
                    row[key] = None
                else:
                    try:
                        number = float(value)
                        row[key] = number if math.isfinite(number) else None
                    except ValueError:
                        pass
            result.append(row)
        return result
    except (OSError, csv.Error):
        return []


def read_csv(path):
    try:
        stat = path.stat()
        return _csv_cached(str(path), stat.st_mtime_ns, stat.st_size)
    except OSError:
        return []


def run_state(folder):
    live = read_json(folder / "live_status.json")
    summary = read_json(folder / "summary.json")
    phase = live.get("phase")
    fresh = 0 <= time.time() - live.get("updated_at", 0) < 10
    if phase in TERMINAL:
        status = phase
    elif summary:
        status = summary.get("ended", {}).get("reason", "completed")
    elif fresh:
        status = "live"
    else:
        status = "stale" if live else "archive"
    return status, live, summary


def partition_label(parts):
    values = set(parts.values()) - {"", "unknown"}
    return next(iter(values)) if len(values) == 1 else "mixed" if values else "unknown"


def dataset_inventory():
    root = ROOT / "data/processed"
    result = []
    for folder in sorted(root.iterdir()):
        meta = read_json(folder / "meta.json") if folder.is_dir() else {}
        if not meta:
            continue
        manifest = read_json(folder / "manifest.json")
        declared = manifest.get("files", {})
        count = sum(1 for name in declared if name.endswith(".npz") and (folder / name).is_file()) if declared else sum(1 for _ in folder.rglob("*.npz"))
        result.append({"id": folder.name, "name": meta.get("display_name", folder.name),
                       "path": str(folder), "status": "data_present" if count else "metadata_only",
                       "files": count, "classes": meta.get("num_classes"),
                       "train": meta.get("train_size"), "public": meta.get("public_size"), "test": meta.get("test_size")})
    candidates = [("mnist", "MNIST", Path.home() / ".keras/datasets/mnist.npz"),
                  ("sign_mnist", "Sign Language MNIST", Path.home() / "Downloads/sing_mnist")]
    for identifier, name, path in candidates:
        if any(item["id"] == identifier for item in result):
            continue
        present = path.is_file() if identifier == "mnist" else any(path.rglob("*.csv"))
        if present:
            result.append({"id": identifier, "name": name, "path": str(path),
                           "status": "external_data", "files": 1 if path.is_file() else sum(1 for _ in path.rglob("*.csv")),
                           "classes": 10 if identifier == "mnist" else 24})
    return result


class Repository:
    def __init__(self, runs_root, client_root=None):
        self.runs_root = Path(runs_root).resolve()
        self.client_root = Path(client_root) if client_root is not None else ROOT / ".monitor/clients"
        self._terminal_runs = {}

    def local_clients(self):
        clients = []
        for path in self.client_root.glob("*/live_status.json"):
            payload = read_json(path)
            if not payload:
                continue
            phase = payload.get("phase")
            fresh = 0 <= time.time() - payload.get("updated_at", 0) < 10
            payload["status"] = phase if phase in TERMINAL else phase if fresh else "stale"
            payload["active"] = fresh and phase not in TERMINAL
            clients.append(payload)
        # Keep the latest process for each identity and destination; repeated
        # launches must not turn into a list of obsolete disconnected cards.
        latest = {}
        for client in sorted(clients, key=lambda c: c.get("updated_at", 0), reverse=True):
            key = (client.get("client_id"), client.get("server_host"), client.get("server_port"))
            latest.setdefault(key, client)
        values = list(latest.values())
        active_ids = {c.get("client_id") for c in values if c["active"]}
        inactive_ids = set()
        visible = []
        for client in values:
            cid = client.get("client_id")
            if client["active"]:
                visible.append(client)
            elif cid not in active_ids and cid not in inactive_ids:
                visible.append(client)
                inactive_ids.add(cid)
        return visible

    def folders(self):
        for directory, subdirs, filenames in os.walk(self.runs_root, followlinks=False):
            folder = Path(directory)
            # The experimental runner stores client telemetry beside its server.
            if "server" in subdirs and "clients" in subdirs:
                subdirs.remove("clients")
            found = RUN_ARTIFACTS.intersection(filenames)
            if found and (found != {"live_status.json"} or self.is_run(folder)):
                yield folder

    @staticmethod
    def is_run(folder):
        if (folder / "run_config.json").is_file() or (folder / "metrics.csv").is_file():
            return True
        live = read_json(folder / "live_status.json")
        return bool(live) and live.get("role") != "client"

    def resolve(self, identifier):
        folder = (self.runs_root / identifier).resolve()
        if not folder.is_relative_to(self.runs_root) or not self.is_run(folder):
            raise ValueError("Ejecución inexistente")
        return folder

    def catalog(self):
        result = []
        terminal_runs = {}
        for folder in self.folders():
            try:
                stat = folder.stat()
            except FileNotFoundError:
                continue
            cached = self._terminal_runs.get(folder)
            if cached and cached[0] == stat.st_mtime_ns:
                terminal_runs[folder] = cached
                result.append(cached[1])
                continue
            status, live, summary = run_state(folder)
            meta = read_json(folder / "run_config.json")
            parts = summary.get("client_partitions", meta.get("client_partitions", {}))
            parts.update({cid: c.get("partition", "") for cid, c in live.get("clients", {}).items()})
            entry = {"id": folder.relative_to(self.runs_root).as_posix(),
                           "status": status, "strategy": meta.get("strategy", live.get("strategy", "unknown")),
                           "partition": partition_label(parts), "started_at": meta.get("started_at"),
                           "dataset": meta.get("dataset", live.get("dataset", "unknown")),
                           "architecture": meta.get("config", {}).get("architecture", live.get("architecture", "centralized")),
                           "updated_at": live.get("updated_at", stat.st_mtime)}
            result.append(entry)
            # The monitor replaces its status file atomically. A new heartbeat
            # changes the directory timestamp and invalidates a completed entry.
            if status in TERMINAL:
                terminal_runs[folder] = (stat.st_mtime_ns, entry)
        self._terminal_runs = terminal_runs
        return sorted(result, key=lambda r: (r["status"] == "live", r["updated_at"]), reverse=True)

    def details(self, identifier):
        folder = self.resolve(identifier)
        status, live, summary = run_state(folder)
        meta = read_json(folder / "run_config.json")
        metrics = read_csv(folder / "metrics.csv")
        client_metrics = read_csv(folder / "client_metrics.csv")
        config = meta.get("config", {})
        architecture = config.get("architecture", live.get("architecture", "centralized"))
        communication = communication_totals(metrics) if architecture != "traditional" else {}
        # Work on copies: read_csv caches the original rows across requests.
        enriched = [dict(row) for row in metrics]
        if architecture != "traditional":
            for previous, current in zip(metrics, enriched[1:]):
                traffic = round_traffic(previous, current)
                if traffic is not None:
                    sent, received = traffic
                    current.update(sent_mib=sent/MIB, received_mib=received/MIB,
                                   updates_per_mib=valid_updates_per_mib(current.get("updates_ok"), sent+received))
        ids = set(config.get("expected_client_ids", [])) | set(live.get("clients", {}))
        ids |= {r["client_id"] for r in client_metrics} | set(summary.get("clients_seen", {}))
        clients = []
        for cid in sorted(ids):
            current = live.get("clients", {}).get(cid, {})
            history = [r for r in client_metrics if r["client_id"] == cid]
            last = history[-1] if history else {}
            client_status = current.get("status", "not_connected")
            if status != "live":
                client_status = "stale" if status == "stale" else "archived"
            clients.append({**current, "id": cid, "status": client_status,
                            "partition": current.get("partition") or summary.get("client_partitions", {}).get(cid)
                            or meta.get("client_partitions", {}).get(cid, "unknown"),
                            "architecture": current.get("architecture") or summary.get("clients_seen", {}).get(cid),
                            "n_train": current.get("n_train", last.get("n_train")),
                            "metrics": current.get("metrics", last),
                            "misses": sum(r["status"] != "ok" for r in history),
                            "history": history})
        events = []
        try:
            with (folder / "server.log").open("rb") as handle:
                handle.seek(0, 2)
                handle.seek(max(0, handle.tell() - 24000))
                events = handle.read().decode("utf-8", errors="replace").splitlines()[-60:]
        except OSError:
            pass
        artifacts = [{"name": name, "bytes": (folder / name).stat().st_size}
                     for name in ("metrics.csv", "client_metrics.csv", "summary.json", "metrics.png",
                                  "model_final.pt", "consensus_final.npy") if (folder / name).is_file()]
        # Expose selected configuration values only, never key contents or key paths.
        safe_config = {k: config[k] for k in ("strategy", "rounds", "expected_clients", "expected_client_ids",
                       "min_clients", "start_timeout_s", "round_timeout_s", "training", "model", "dp", "seed", "experiment", "dataset", "architecture", "aggregation") if k in config}
        safe_config["encryption_enabled"] = config.get("encryption", {}).get("enabled", True)
        paths = config.get("paths", {})
        safe_config["test_file"] = paths.get("test_file")
        safe_config["public_file"] = paths.get("public_file")
        return {"id": identifier, "status": status, "live": live, "summary": summary,
                "strategy": meta.get("strategy", live.get("strategy", "unknown")),
                "partition": partition_label({c["id"]: c["partition"] for c in clients}),
                "model": meta.get("model_architecture", live.get("model")),
                "model_params": meta.get("model_params", live.get("model_params")),
                "public_samples": meta.get("public_samples"), "started_at": meta.get("started_at"),
                "dataset": meta.get("dataset", live.get("dataset", "unknown")),
                "architecture": architecture,
                "aggregation_history": live.get("aggregation_history", summary.get("aggregation_history", [])),
                "selection_count": live.get("selection_count", summary.get("selection_count", {})),
                "config": safe_config, "metrics": enriched, "communication": communication, "clients": clients,
                "events": events, "artifacts": artifacts}


def make_handler(repository):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            parsed = urlparse(self.path)
            try:
                if parsed.path == "/api/runs":
                    return self.json({"runs": repository.catalog(), "server_time": time.time()})
                if parsed.path == "/api/live":
                    config = read_json(ROOT / "server/config.json")
                    return self.json({"clients": repository.local_clients(), "server_time": time.time(),
                                      "expected_ids": config.get("expected_client_ids", [])})
                if parsed.path == "/api/datasets":
                    return self.json({"datasets": dataset_inventory()})
                if parsed.path == "/api/run":
                    identifier = parse_qs(parsed.query).get("id", [""])[0]
                    return self.json(repository.details(identifier))
                if parsed.path == "/api/distributions":
                    # Prepared metadata, labelled separately from run measurements.
                    return self.json({"legacy": read_json(ROOT / "data/processed/distributions.json"),
                                      "datasets": {folder.name: read_json(folder / "distributions.json")
                                                   for folder in (ROOT / "data/processed").iterdir()
                                                   if folder.is_dir() and (folder / "meta.json").is_file()}})
                if parsed.path == "/api/download":
                    query = parse_qs(parsed.query)
                    folder = repository.resolve(query.get("id", [""])[0])
                    name = query.get("file", [""])[0]
                    if name not in {"metrics.csv", "client_metrics.csv", "summary.json", "metrics.png"}:
                        raise ValueError("Archivo no disponible")
                    path = (folder / name).resolve()
                    if not path.is_relative_to(repository.runs_root):
                        raise ValueError("Archivo no disponible")
                    return self.send_bytes(path.read_bytes(), "application/octet-stream", name)
                files = {"/": ("index.html", "text/html; charset=utf-8"),
                         "/app.js": ("app.js", "text/javascript; charset=utf-8"),
                         "/styles.css": ("styles.css", "text/css; charset=utf-8"),
                         "/studio.css": ("studio.css", "text/css; charset=utf-8")}
                if parsed.path not in files:
                    return self.json({"error": "No encontrado"}, 404)
                name, mime = files[parsed.path]
                self.send_bytes((WEB / name).read_bytes(), mime)
            except (ValueError, FileNotFoundError):
                self.json({"error": "Recurso no encontrado"}, 404)
            except (OSError, TypeError):
                self.json({"error": "No se pudo leer la ejecución; reintentando en la próxima actualización"}, 503)

        def json(self, payload, status=200):
            self.send_bytes(json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8"),
                            "application/json; charset=utf-8", status=status)

        def send_bytes(self, body, mime, filename=None, status=200):
            try:
                self.send_response(status)
                self.send_header("Content-Type", mime)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                if filename:
                    self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
                self.end_headers()
                self.wfile.write(body)
            except ConnectionError:
                pass

        def log_message(self, *args):
            pass

    return Handler


def main():
    parser = argparse.ArgumentParser(description="Dashboard local de aprendizaje federado")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(Repository(args.runs)))
    print(f"Dashboard: http://{args.host}:{server.server_port} | runs: {args.runs.resolve()}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
