"""Launch a real, reproducible local IID/non-IID Fashion-MNIST experiment.

    python tools/dashboard_experiment.py --partition iid --rounds 5
    python tools/dashboard_experiment.py --partition non-iid --rounds 5

Keep `python -m dashboard.server` running in another terminal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.smoke_local import stop


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")
    return str(path)


def main():
    parser = argparse.ArgumentParser(description="Experimento local real para el dashboard")
    parser.add_argument("--partition", choices=["iid", "non-iid"], default="iid")
    parser.add_argument("--strategy", choices=["fedavg", "logits"], default="fedavg")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--samples-per-client", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--port", type=int, default=5098)
    parser.add_argument("--timeout", type=float, default=900)
    args = parser.parse_args()
    if args.rounds < 1 or args.samples_per_client < 10 or args.timeout <= 0:
        parser.error("Usa rondas >= 1, muestras por cliente >= 10 y timeout > 0")
    os.chdir(ROOT)
    source = ROOT / "data/processed/fashion_mnist"
    if not (source / "train.npz").is_file() or not (source / "test.npz").is_file():
        raise SystemExit("Prepara los datos: python data/prepare.py --datasets fashion_mnist")
    if not (ROOT / "secret.key").exists():
        raise SystemExit("Genera la clave: python tools/gen_key.py")
    clients = ["c1", "c2", "c3", "c4"]
    n = args.samples_per_client * len(clients)
    with np.load(source / "train.npz") as data:
        X, y = data["X"], data["y"]
        if n + 600 > len(y):
            parser.error(f"Máximo {(len(y)-600)//4} muestras por cliente")
        rng = np.random.default_rng(args.seed)
        permutation = rng.permutation(len(y))
        public_indices, train_indices = permutation[:600], permutation[600:600+n]
        pool_hash = hashlib.sha256(train_indices.tobytes() + public_indices.tobytes()).hexdigest()
        if args.partition == "non-iid":
            train_indices = train_indices[np.argsort(y[train_indices], kind="stable")]
        run = ROOT / "runs" / f"dashboard_{args.partition}_{args.strategy}_{datetime.now():%Y%m%d_%H%M%S_%f}"
        inputs = run / "inputs"
        inputs.mkdir(parents=True)
        np.savez(inputs / "public.npz", X=X[public_indices])
        counts = {}
        for cid, indices in zip(clients, np.array_split(train_indices, len(clients))):
            np.savez(inputs / f"{cid}.npz", X=X[indices], y=y[indices], idx=indices)
            counts[cid] = {"total": len(indices), "counts": {str(c): int((y[indices] == c).sum()) for c in range(10)}}
    # Same held-out test file, public examples, pool and initial seeds in both partitions.
    config = {
        "network": {"host": "127.0.0.1", "port": args.port},
        "strategy": args.strategy, "seed": args.seed, "rounds": args.rounds,
        "expected_client_ids": clients, "expected_clients": 4, "min_clients": 4,
        "start_timeout_s": 60, "round_timeout_s": 90,
        "training": {"local_epochs": 1, "kd_epochs": 1, "temperature": 2,
                     "batch_size": 64, "lr": .001, "optimizer": "adam"},
        "model": {"architecture": "cnn", "distill_epochs": 1, "distill_lr": .001},
        "encryption": {"enabled": True, "key_file": "secret.key"},
        "paths": {"public_file": str(inputs / "public.npz"),
                  "test_file": str(source / "test.npz"), "out_dir": str(run / "server_output")},
        "experiment": {"dataset": "fashion_mnist", "partition": args.partition,
                       "seed": args.seed, "pool_sha256": pool_hash, "distributions": counts},
    }
    server_config = write_json(run / "server_config.json", config)
    processes, handles = [], []
    environment = {**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}

    def spawn(arguments, name):
        handle = (run / f"{name}.log").open("wb")
        handles.append(handle)
        process = subprocess.Popen([sys.executable, *arguments], cwd=ROOT, env=environment,
                                   stdout=handle, stderr=subprocess.STDOUT)
        processes.append(process)
        return process

    deadline = time.monotonic() + args.timeout
    try:
        server = spawn(["-m", "server.server", "--config", server_config], "server_console")
        print(f"Experimento: {run}\nDashboard: http://127.0.0.1:8080", flush=True)
        status_file = run / "server_output/live_status.json"
        while not status_file.exists():
            if server.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError(f"El servidor no inició. Consulta {run / 'server_console.log'}")
            time.sleep(.25)
        for index, cid in enumerate(clients):
            cfg = {"server_host": "127.0.0.1", "server_port": args.port, "client_id": cid,
                   "partition": args.partition, "seed": args.seed + index + 1, "architecture": "cnn",
                   "shard_file": str(inputs / f"{cid}.npz"), "public_file": str(inputs / "public.npz"),
                   "encryption": config["encryption"], "out_dir": str(run / "client_out" / cid),
                   "retry_delay_s": 1, "connect_timeout_s": 5, "local_metrics": True}
            path = write_json(run / f"client_{cid}.json", cfg)
            spawn(["-m", "client.client", "--config", path], cid)
        while server.poll() is None:
            if time.monotonic() > deadline:
                raise TimeoutError("Tiempo máximo agotado; revisa los logs del experimento")
            for cid, proc in zip(clients, processes[1:]):
                if proc.poll() not in (None, 0):
                    raise RuntimeError(f"El cliente {cid} falló. Consulta {run / (cid + '.log')}")
            time.sleep(.5)
        if server.returncode != 0:
            raise RuntimeError(f"El servidor falló. Consulta {run / 'server_console.log'}")
        for proc in processes[1:]:
            proc.wait(timeout=30)
            if proc.returncode != 0:
                raise RuntimeError("Un cliente no cerró correctamente; revisa sus logs")
        print("Entrenamiento completado. La ejecución queda disponible en el dashboard.", flush=True)
    except KeyboardInterrupt:
        print("Experimento detenido por el usuario.", flush=True)
    finally:
        for proc in processes:
            stop(proc)
        for handle in handles:
            handle.close()


if __name__ == "__main__":
    main()
