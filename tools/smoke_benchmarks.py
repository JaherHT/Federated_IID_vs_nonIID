"""Real four-process client validation for each prepared benchmark.

python -m tools.smoke_benchmarks --strategy both
These capped runs validate integration; they are not the full experimental study.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from common.aggregation import METHODS

import numpy as np

from tools.smoke_local import stop

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("fashion_mnist", "kmnist", "uci_har", "mnist")


def execute(dataset, strategy, args, suite):
    disconnect = args.disconnect_aggregator
    source = ROOT / "data/processed" / dataset
    run = suite / f"{dataset}_{strategy}"
    inputs = run / "inputs"
    inputs.mkdir(parents=True)
    meta = json.loads((source / "meta.json").read_text())
    (inputs / "meta.json").write_text(json.dumps(meta))
    rng = np.random.default_rng(args.seed)
    for name, cap in (("public", 128), ("test", args.test_limit)):
        with np.load(source / f"{name}.npz") as data:
            idx = rng.permutation(len(data["X"]))[:cap]
            values = {"X": data["X"][idx]}
            if "y" in data:
                values["y"] = data["y"][idx]
            np.savez_compressed(inputs / f"{name}.npz", **values)
    counts = {}
    part = source / "iid" / f"seed_{args.seed}" if args.partition == "iid" else source / "dirichlet" / f"seed_{args.seed}" / f"alpha_{args.alpha:g}"
    for i in range(1, 5):
        cid = f"c{i}"
        with np.load(part / f"{cid}.npz") as data:
            idx = rng.permutation(len(data["X"]))[:args.samples_per_client]
            np.savez_compressed(inputs / f"{cid}.npz", X=data["X"][idx], y=data["y"][idx])
            counts[cid] = {"counts": {str(c): int((data["y"][idx] == c).sum()) for c in range(meta["num_classes"])}, "total": len(idx)}
    arch = "mlp_tabular" if meta["modality"] == "tabular" else "cnn"
    encryption = {"enabled": True, "key_file": "secret.key"}
    config = {"dataset": dataset, "seed": args.seed, "strategy": strategy, "rounds": args.rounds,
              "architecture": args.architecture, "round_delay_s": args.round_delay,
              "aggregation": {"method": args.method, "policy": args.policy, "trim_ratio": .25, "timeout_s": 15},
              "expected_clients": 4, "expected_client_ids": [f"c{i}" for i in range(1, 5)], "min_clients": 4,
              "network": {"host": "127.0.0.1", "port": args.port}, "start_timeout_s": 60, "round_timeout_s": 45,
              "training": {"local_epochs": 1, "kd_epochs": 1, "temperature": 2., "batch_size": 64, "lr": .001},
              "model": {"architecture": arch, "distill_epochs": 1, "distill_lr": .001}, "encryption": encryption,
              "paths": {"public_file": str(inputs / "public.npz"), "test_file": str(inputs / "test.npz"), "out_dir": str(run / "server")},
              "experiment": {"dataset": dataset, "partition": "iid" if args.partition == "iid" else "non-iid",
                             "alpha": args.alpha if args.partition != "iid" else None, "seed": args.seed,
                             "smoke": True, "sample_limit": args.samples_per_client, "test_limit": args.test_limit,
                             "distributions": counts}}
    def write(name, payload):
        path = run / f"{name}.json"
        path.write_text(json.dumps(payload, indent=2))
        return str(path)
    processes, handles = [], []
    env = {**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
    def spawn(arguments, name):
        handle = (run / f"{name}.log").open("wb")
        handles.append(handle)
        process = subprocess.Popen([sys.executable, *arguments], cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
        processes.append(process)
        return process
    try:
        server = spawn(["-m", "server.server", "--config", write("server_config", config)], "server_console")
        for i in range(1, 5):
            cid = f"c{i}"
            cfg = {"dataset": dataset, "seed": args.seed+i, "architecture": arch, "client_id": cid,
                   "server_host": "127.0.0.1", "server_port": args.port, "retry_delay_s": .5, "connect_timeout_s": 1,
                   "shard_file": str(inputs / f"{cid}.npz"), "public_file": str(inputs / "public.npz"),
                   "partition": "iid" if args.partition == "iid" else "non-iid", "encryption": encryption,
                   "out_dir": str(run / "client_out" / cid)}
            module = "tools.disconnect_demo_client" if disconnect and cid == "c1" else "client.client"
            spawn(["-m", module, "--config", write(f"client_{cid}", cfg)], cid)
        deadline = time.monotonic()+180
        while server.poll() is None:
            if time.monotonic() > deadline:
                raise TimeoutError(f"Timeout: {run}")
            if any(p.poll() not in (None, 0, 3) if disconnect and i == 1 else p.poll() not in (None, 0)
                   for i, p in enumerate(processes[1:], 1)):
                raise RuntimeError(f"Client failed: {run}")
            time.sleep(.2)
        if server.returncode != 0:
            raise RuntimeError(f"Server failed: {run / 'server_console.log'}")
        for i, process in enumerate(processes[1:], 1):
            if process.wait(timeout=30) != (3 if disconnect and i == 1 else 0):
                raise RuntimeError(f"Client failed: {run}")
        with (run / "server/metrics.csv").open() as handle:
            metrics = list(csv.DictReader(handle))
        expected_updates = [4]+[3 if disconnect else 4]*(args.rounds-1)
        if len(metrics) != args.rounds+1 or [int(m["updates_ok"]) for m in metrics[1:]] != expected_updates:
            raise AssertionError(f"Missing rounds or updates: {run}")
        if not all(np.isfinite(float(m["test_loss"])) and 0 <= float(m["test_acc"]) <= 1 for m in metrics):
            raise AssertionError("Non-finite metrics")
        if not int(metrics[-1]["bytes_sent_total"]) or not int(metrics[-1]["bytes_received_total"]):
            raise AssertionError("No communication measurements")
        if args.architecture == "delegated":
            summary = json.loads((run / "server/summary.json").read_text())
            completed = [e for e in summary["aggregation_history"] if e["status"] == "completed"]
            if len(completed) != args.rounds or any(m["aggregator"] == "server" or not m["aggregator"] for m in metrics[1:]):
                raise AssertionError("Delegated aggregation did not execute on a client each round")
            if disconnect:
                first = summary["aggregation_history"][0]
                if (first["round"], first["selected"], first["status"]) != (1, "c1", "failed") or completed[0]["selected"] != "c2":
                    raise AssertionError("Expected c1 to disconnect and c2 to complete round one")
                print("RECUPERACIÓN: c1 desconectado, c2 completó la ronda 1", flush=True)
            if args.policy == "round_robin":
                cycle = ["c2", "c3", "c4"] if disconnect else ["c1", "c2", "c3", "c4"]
                if [e["selected"] for e in completed] != [cycle[i%len(cycle)] for i in range(args.rounds)]:
                    raise AssertionError("Round-Robin did not rotate through the active clients")
        else:
            summary=json.loads((run / "server/summary.json").read_text())
            if summary.get("aggregation_history") or any(m["aggregator"]!="server" for m in metrics[1:]):
                raise AssertionError("Centralized mode must always aggregate on the server")
        with np.load(inputs / "test.npz") as test_data:
            test_samples = len(test_data["y"])
        result = {"dataset": dataset, "strategy": strategy, "partition": config["experiment"]["partition"],
                  "architecture": args.architecture, "policy": args.policy if args.architecture=="delegated" else None, "aggregation_method": args.method,
                  "rounds": args.rounds, "clients": 4, "classes": meta["num_classes"], "model": arch,
                  "samples_per_client": args.samples_per_client, "test_samples": test_samples,
                  "accuracy": float(metrics[-1]["test_acc"]), "loss": float(metrics[-1]["test_loss"]),
                  "bytes_sent": int(metrics[-1]["bytes_sent_total"]), "bytes_received": int(metrics[-1]["bytes_received_total"]),
                  "status": "PASS", "run": str(run.relative_to(ROOT))}
        print(json.dumps(result), flush=True)
        return result
    finally:
        for process in processes:
            stop(process)
        for handle in handles:
            handle.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Smoke real de los cuatro datasets")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--strategy", choices=["fedavg", "logits", "both"], default="fedavg")
    parser.add_argument("--partition", choices=["iid", "dirichlet"], default="iid")
    parser.add_argument("--alpha", type=float, default=.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--samples-per-client", type=int, default=128)
    parser.add_argument("--test-limit", type=int, default=512)
    parser.add_argument("--port", type=int, default=5097)
    parser.add_argument("--architecture", choices=["centralized", "delegated"], default="centralized")
    parser.add_argument("--policy", choices=["round_robin", "lottery", "adaptive"], default="adaptive")
    parser.add_argument("--method", choices=METHODS, default="fedavg")
    parser.add_argument("--round-delay", type=float, default=0, help="Optional visible pause between rounds; included in wall time")
    parser.add_argument("--disconnect-aggregator", action="store_true", help="Demo: c1 exits when first elected")
    args = parser.parse_args(argv)
    if min(args.rounds, args.samples_per_client, args.test_limit) <= 0 or args.alpha <= 0:
        parser.error("Los límites, alpha y rondas deben ser positivos")
    if args.disconnect_aggregator and (args.architecture != "delegated" or args.policy != "round_robin"):
        parser.error("La desconexión de prueba requiere modo delegado y Round-Robin")
    os.chdir(ROOT)
    suite = ROOT / "runs" / f"benchmark_smoke_{args.architecture}_{args.policy}_{args.method}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    suite.mkdir(parents=True)
    strategies = ["fedavg", "logits"] if args.strategy == "both" else [args.strategy]
    results = []
    for dataset in args.datasets:
        for strategy in strategies:
            results.append(execute(dataset, strategy, args, suite))
            (suite / "results.json").write_text(json.dumps(results, indent=2))
    print(f"RESULT: PASS | {len(results)} ejecuciones reales | {suite}", flush=True)


if __name__ == "__main__":
    main()
