"""Run the real Centralized Federated Learning (CenFL / FedAvg) system locally across datasets.

Launches the real `server.server` and `client.client` processes over encrypted
localhost TCP for one or more prepared datasets and Dirichlet alphas, verifies
all outputs (metrics.csv, client_metrics.csv, summary.json, model_final.pt,
metrics.png), and prints a comparison table.

Examples:
    # Quick validation on all 3 datasets (alpha=10, 3 rounds, 4 clients)
    python tools/run_cenfl_local.py

    # Compare IID-like (alpha=10) vs non-IID (alpha=0.1) across all 3 datasets
    python tools/run_cenfl_local.py --alphas 10 0.1 --rounds 5

    # Single dataset with custom model and 15 rounds
    python tools/run_cenfl_local.py --datasets uci_har --alphas 0.5 --rounds 15
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common import data as data_mod
from common.model import resolve_model_name

DEFAULT_DATASETS = ("fashion_mnist", "kmnist", "uci_har")
DEFAULT_CLIENTS = ("c1", "c2", "c3", "c4")


def wait_for(path: Path, pattern: str, timeout_s: float) -> bool:
    regex = re.compile(pattern)
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            text = ""
        if regex.search(text):
            return True
        time.sleep(0.4)
    return False


def spawn(args: list[str], log_path: Path) -> tuple[subprocess.Popen, object]:
    handle = open(log_path, "wb")
    proc = subprocess.Popen(
        [sys.executable, *args],
        cwd=str(REPO_ROOT),
        stdout=handle,
        stderr=subprocess.STDOUT,
    )
    return proc, handle


def stop(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)


def wait_exit(proc: subprocess.Popen | None, timeout_s: float = 20.0) -> int | None:
    if proc is None:
        return None
    deadline = time.time() + timeout_s
    while time.time() < deadline and proc.poll() is None:
        time.sleep(0.3)
    return proc.poll()


def run_single(
    dataset: str,
    alpha: float,
    seed: int,
    rounds: int,
    clients: list[str],
    model_arg: str,
    local_epochs: int,
    batch_size: int,
    lr: float,
    port: int,
    round_timeout: float,
    run_dir: Path,
    encrypt: bool,
    timeout_s: float,
) -> dict:
    a_tag = data_mod.alpha_tag(alpha)
    ds_paths = data_mod.dataset_paths(dataset, data_root=REPO_ROOT / "data" / "processed")
    if not ds_paths["test"].is_file():
        raise FileNotFoundError(f"missing test set {ds_paths['test']}; run data/prepare.py first")

    meta = data_mod.load_meta(ds_paths["meta"])
    model_name = resolve_model_name(model_arg, meta)
    server_out = run_dir / "server_output"
    run_dir.mkdir(parents=True, exist_ok=True)

    server_cfg = {
        "network": {"host": "127.0.0.1", "port": port},
        "strategy": "fedavg",
        "seed": seed,
        "rounds": rounds,
        "expected_clients": len(clients),
        "expected_client_ids": clients,
        "min_clients": len(clients),
        "start_timeout_s": 120,
        "round_timeout_s": round_timeout,
        "training": {
            "local_epochs": local_epochs,
            "kd_epochs": 0,
            "temperature": 2.0,
            "batch_size": batch_size,
            "lr": lr,
            "optimizer": "adam",
        },
        "model": {
            "architecture": model_name,
            "distill_epochs": 0,
            "distill_lr": lr,
        },
        "dp": {"enabled": False, "clip_norm": 1.0, "noise_sigma": 0.0, "target_delta": 1e-5},
        "encryption": {"enabled": encrypt, "key_file": "secret.key"},
        "paths": {
            "public_file": None,
            "test_file": str(ds_paths["test"]),
            "out_dir": str(server_out),
        },
    }
    server_cfg_path = run_dir / "server_config.json"
    server_cfg_path.write_text(json.dumps(server_cfg, indent=2), encoding="utf-8")

    client_cfg_paths: dict[str, Path] = {}
    for idx, cid in enumerate(clients):
        shard_path = data_mod.dataset_paths(
            dataset,
            data_root=REPO_ROOT / "data" / "processed",
            seed=seed,
            alpha=alpha,
            client_id=cid,
        )["shard"]
        if not shard_path.is_file():
            raise FileNotFoundError(f"missing shard {shard_path}; run data/prepare.py first")
        client_cfg = {
            "server_host": "127.0.0.1",
            "server_port": port,
            "client_id": cid,
            "architecture": model_name,
            "shard_file": str(shard_path),
            "public_file": None,
            "seed": seed + idx + 1,
            "encryption": {"enabled": encrypt, "key_file": "secret.key"},
            "connect_timeout_s": 5,
            "retry_delay_s": 2,
            "local_metrics": True,
            "training_override": None,
            "log_file": None,
            "out_dir": str(run_dir / "client_out" / cid),
        }
        cfg_path = run_dir / f"client_{cid}_config.json"
        cfg_path.write_text(json.dumps(client_cfg, indent=2), encoding="utf-8")
        client_cfg_paths[cid] = cfg_path

    server_log = server_out / "server.log"
    procs: dict[str, subprocess.Popen] = {}
    handles: list[object] = []
    started = time.time()

    print(
        f"[cenfl] starting {meta['display_name']} ({meta['modality']}, {meta['num_classes']} classes) | "
        f"model={model_name} | alpha={a_tag} seed={seed} | rounds={rounds} clients={clients} port={port}"
    )

    try:
        procs["server"], h = spawn(
            ["-m", "server.server", "--config", str(server_cfg_path)],
            run_dir / "server_console.log",
        )
        handles.append(h)
        if not wait_for(server_log, r"listening on", 60):
            raise RuntimeError(f"server did not start; inspect {run_dir / 'server_console.log'}")

        for cid in clients:
            procs[cid], h = spawn(
                ["-m", "client.client", "--config", str(client_cfg_paths[cid])],
                run_dir / f"client_{cid}_console.log",
            )
            handles.append(h)

        if not wait_for(server_log, r"run starting with clients", 90):
            raise RuntimeError(f"clients did not connect; inspect {run_dir}")

        if not wait_for(server_log, r"RUN FINISHED", timeout_s):
            raise RuntimeError(f"run timed out after {timeout_s:.0f}s; inspect {server_log}")

        server_code = wait_exit(procs["server"])
        client_codes = {cid: wait_exit(procs[cid]) for cid in clients}
        elapsed = time.time() - started

        metrics_path = server_out / "metrics.csv"
        rows = []
        if metrics_path.is_file():
            with open(metrics_path, encoding="utf-8") as f:
                rows = list(csv.DictReader(f))

        summary_path = server_out / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}

        acc0 = float(rows[0]["test_acc"]) if rows else 0.0
        acc_final = float(rows[-1]["test_acc"]) if rows else 0.0
        f1_final = float(rows[-1]["test_f1"]) if rows and rows[-1].get("test_f1") else 0.0
        loss_final = float(rows[-1]["test_loss"]) if rows else 0.0

        artifacts_ok = all(
            (server_out / name).is_file()
            for name in ("metrics.csv", "client_metrics.csv", "summary.json", "model_final.pt", "metrics.png")
        )
        all_exited_ok = server_code == 0 and all(c == 0 for c in client_codes.values())
        rows_ok = len(rows) == rounds + 1
        learned_ok = acc_final > acc0
        passed = all_exited_ok and rows_ok and artifacts_ok and learned_ok

        print(
            f"[cenfl] {'PASS' if passed else 'FAIL'} | {meta['display_name']:<14s} alpha={a_tag:<4s} | "
            f"acc: {acc0:.4f} -> {acc_final:.4f} | f1={f1_final:.4f} | loss={loss_final:.4f} | "
            f"{elapsed:.1f}s | {server_out}"
        )

        return {
            "dataset": dataset,
            "display_name": meta["display_name"],
            "modality": meta["modality"],
            "num_classes": int(meta["num_classes"]),
            "model": model_name,
            "model_params": summary.get("model_params"),
            "alpha": a_tag,
            "seed": seed,
            "rounds": rounds,
            "clients": clients,
            "round0_acc": round(acc0, 6),
            "final_acc": round(acc_final, 6),
            "final_f1": round(f1_final, 6),
            "final_loss": round(loss_final, 6),
            "wall_s": round(elapsed, 2),
            "server_exit": server_code,
            "client_exits": client_codes,
            "artifacts_ok": artifacts_ok,
            "rows_ok": rows_ok,
            "learned_ok": learned_ok,
            "passed": passed,
            "out_dir": str(server_out),
        }
    finally:
        for proc in procs.values():
            stop(proc)
        for h in handles:
            try:
                h.close()
            except OSError:
                pass


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Run local CenFL (FedAvg) across prepared datasets")
    parser.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS),
                        choices=list(DEFAULT_DATASETS))
    parser.add_argument("--alphas", nargs="+", type=float, default=[10.0])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--local-epochs", type=int, default=1, dest="local_epochs")
    parser.add_argument("--batch-size", type=int, default=64, dest="batch_size")
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--clients", nargs="+", default=list(DEFAULT_CLIENTS))
    parser.add_argument("--model", default="auto",
                        help="model preset or 'auto' (cnn for images, mlp_tabular for tabular)")
    parser.add_argument("--port", type=int, default=5110)
    parser.add_argument("--round-timeout", type=float, default=120.0, dest="round_timeout")
    parser.add_argument("--timeout", type=float, default=600.0, help="per-run watchdog timeout (s)")
    parser.add_argument("--out-root", default="runs/cenfl_local", dest="out_root")
    parser.add_argument("--no-encrypt", action="store_true", dest="no_encrypt")
    args = parser.parse_args(argv)

    encrypt = not args.no_encrypt
    if encrypt and not (REPO_ROOT / "secret.key").is_file():
        raise SystemExit("[cenfl] missing secret.key; run `python tools/gen_key.py` first (or pass --no-encrypt)")

    batch_dir = REPO_ROOT / args.out_root / datetime.now().strftime("%Y%m%d_%H%M%S")
    batch_dir.mkdir(parents=True, exist_ok=True)

    results = []
    port = args.port
    for ds in args.datasets:
        for alpha in args.alphas:
            a_tag = data_mod.alpha_tag(alpha)
            run_dir = batch_dir / f"{ds}_alpha{a_tag}_seed{args.seed}"
            res = run_single(
                dataset=ds,
                alpha=alpha,
                seed=args.seed,
                rounds=args.rounds,
                clients=args.clients,
                model_arg=args.model,
                local_epochs=args.local_epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                port=port,
                round_timeout=args.round_timeout,
                run_dir=run_dir,
                encrypt=encrypt,
                timeout_s=args.timeout,
            )
            results.append(res)
            port += 1

    summary_file = batch_dir / "summary_all.json"
    summary_file.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n" + "=" * 102)
    print(
        f"{'Dataset':<15} {'Modality':<8} {'Model':<12} {'Alpha':<6} {'R0 Acc':>8} "
        f"{'Final Acc':>10} {'Final F1':>9} {'Loss':>8} {'Time':>7} {'Status':>7}"
    )
    print("-" * 102)
    for r in results:
        print(
            f"{r['display_name']:<15} {r['modality']:<8} {r['model']:<12} {r['alpha']:<6} "
            f"{r['round0_acc']:>8.4f} {r['final_acc']:>10.4f} {r['final_f1']:>9.4f} "
            f"{r['final_loss']:>8.4f} {r['wall_s']:>6.1f}s {'PASS' if r['passed'] else 'FAIL':>7}"
        )
    print("=" * 102)
    print(f"Summary saved to: {summary_file}")

    all_ok = all(r["passed"] for r in results)
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
