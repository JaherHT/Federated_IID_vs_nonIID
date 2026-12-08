"""Generate independent console configurations for one benchmark and partition.

python -m tools.configure_benchmark --dataset uci_har --partition dirichlet --alpha 0.5
"""
import argparse
import json
from pathlib import Path
from common.aggregation import METHODS

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("fashion_mnist", "kmnist", "uci_har", "mnist")


def configure(dataset, partition="dirichlet", alpha=.5, seed=42, host="127.0.0.1", port=5000, rounds=5, strategy="fedavg",
              architecture="centralized", policy="adaptive", method="fedavg", *, client_count=4):
    if client_count not in (4, 8, 16):
        raise ValueError("client_count debe ser 4, 8 o 16")
    clients = [f"c{i}" for i in range(1, client_count + 1)]
    base = ROOT / "data/processed"
    root = base / dataset if client_count == 4 else base / f"clients_{client_count}" / dataset
    tag = f"seed_{seed}"
    part_dir = root / "iid" / tag if partition == "iid" else root / "dirichlet" / tag / f"alpha_{alpha:g}"
    required = [root / "meta.json", root / "public.npz", root / "test.npz",
                *[part_dir / f"{cid}.npz" for cid in clients]]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Primero ejecuta python -m data.prepare_benchmarks --datasets {dataset} "
                                f"--clients {client_count} --seeds {seed} --alphas {alpha:g}; faltan {missing}")
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8-sig"))
    scenario = f"{partition}_seed{seed}" + (f"_alpha{alpha:g}" if partition != "iid" else "") + f"_{strategy}"
    if architecture != "centralized" or method != "fedavg":
        scenario += f"_{architecture}_{policy}_{method}"
    if client_count != 4:
        scenario += f"_n{client_count}"
    destination = ROOT / "configs/benchmarks" / dataset / scenario
    destination.mkdir(parents=True, exist_ok=True)
    rel = lambda p: p.relative_to(ROOT).as_posix()
    arch = "mlp_tabular" if meta["modality"] == "tabular" else "cnn"
    enc = {"enabled": True, "key_file": "secret.key"}
    manifest = json.loads((root / "manifest.json").read_text())
    distribution = json.loads((root / "distributions.json").read_text())
    entry = distribution["iid"][tag] if partition == "iid" else distribution["dirichlet"][tag][f"alpha_{alpha:g}"]
    server = {"dataset": dataset, "seed": seed, "network": {"host": "0.0.0.0", "port": port}, "strategy": strategy,
              "architecture": architecture, "aggregation": {"method": method, "policy": policy, "trim_ratio": .25, "timeout_s": 15},
              "rounds": rounds, "expected_clients": client_count, "expected_client_ids": clients,
              "min_clients": client_count, "start_timeout_s": 600, "round_timeout_s": 120,
              "training": {"local_epochs": 1, "kd_epochs": 1, "temperature": 2., "batch_size": 64, "lr": .001, "optimizer": "adam"},
              "model": {"architecture": arch, "distill_epochs": 1, "distill_lr": .001}, "encryption": enc,
              "paths": {"public_file": rel(root / "public.npz"), "test_file": rel(root / "test.npz"),
                        "out_root": f"runs/benchmarks/{dataset}/{scenario}"},
              "experiment": {"dataset": dataset, "partition": "iid" if partition == "iid" else "non-iid",
                             "alpha": None if partition == "iid" else alpha, "seed": seed,
                             "pool_sha256": manifest["files"]["train.npz"], "public_sha256": manifest["files"]["public.npz"],
                             "distributions": entry["clients"]}}
    (destination / "server.json").write_text(json.dumps(server, indent=2), encoding="utf-8")
    for i, cid in enumerate(clients, 1):
        cfg = {"server_host": host, "server_port": port, "client_id": cid, "dataset": dataset,
               "partition": "iid" if partition == "iid" else "non-iid", "architecture": arch,
               "seed": seed+i, "shard_file": rel(part_dir / f"{cid}.npz"), "public_file": rel(root / "public.npz"),
               "encryption": enc, "connect_timeout_s": 10, "retry_delay_s": 3,
               "local_metrics": True, "training_override": None}
        (destination / f"client_{cid}.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return destination


def main():
    parser = argparse.ArgumentParser(description="Configuraciones para los cuatro datasets")
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--partition", choices=["iid", "dirichlet"], default="dirichlet")
    parser.add_argument("--alpha", type=float, default=.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--clients", type=int, choices=(4, 8, 16), default=4)
    parser.add_argument("--server-host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--strategy", choices=["fedavg", "logits"], default="fedavg")
    parser.add_argument("--architecture", choices=["centralized", "delegated"], default="centralized")
    parser.add_argument("--policy", choices=["round_robin", "lottery", "adaptive"], default="adaptive")
    parser.add_argument("--method", choices=METHODS, default="fedavg")
    args = parser.parse_args()
    if args.alpha <= 0 or args.rounds < 1:
        parser.error("Alpha y rondas deben ser positivos")
    print(configure(args.dataset, args.partition, args.alpha, args.seed, args.server_host, args.port, args.rounds, args.strategy,
                    args.architecture, args.policy, args.method, client_count=args.clients))


if __name__ == "__main__":
    main()
