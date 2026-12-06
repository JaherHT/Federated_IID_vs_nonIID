"""Generate visual evidence of Dirichlet non-IID partitions across datasets and alphas.

Produces under data/processed/figures/:
  - dirichlet_<dataset>_seed<S>.png   2x2 grid of stacked class distributions per client
                                      for alpha in [10, 1, 0.5, 0.1]
  - heterogeneity_summary.png         mean JS divergence & normalized entropy across
                                      all 3 datasets (averaged over the 3 seeds)

Run from repo root:
    python tools/plot_distributions.py
"""
from __future__ import annotations

import argparse
import json
import sys
from itertools import cycle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.data import alpha_tag

DATASETS = ("fashion_mnist", "kmnist", "uci_har", "mnist")
ALPHAS = (10.0, 1.0, 0.5, 0.1)


def plot_dataset_grid(dist: dict, seed: int, out_path: Path) -> None:
    clients = dist["clients"]
    num_classes = int(dist["num_classes"])
    class_names = dist.get("class_names") or [str(c) for c in range(num_classes)]
    seed_block = dist["dirichlet"][f"seed_{seed}"]

    cmap = plt.get_cmap("tab10")
    colors = [cmap(i % 10) for i in range(num_classes)]

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharey=False)
    axes_flat = axes.ravel()

    x = np.arange(len(clients))
    for ax, alpha in zip(axes_flat, ALPHAS):
        a_tag = alpha_tag(alpha)
        entry = seed_block[f"alpha_{a_tag}"]
        summary = entry["summary"]
        bottom = np.zeros(len(clients), dtype=np.float64)

        for c in range(num_classes):
            vals = np.array([entry["clients"][cid]["counts"][str(c)] for cid in clients], dtype=np.float64)
            ax.bar(x, vals, bottom=bottom, color=colors[c], width=0.58, label=f"{c}: {class_names[c]}")
            bottom += vals

        for idx, cid in enumerate(clients):
            tot = entry["clients"][cid]["total"]
            ax.text(idx, tot + max(bottom) * 0.015, f"{tot:,}", ha="center", va="bottom", fontsize=8)

        ax.set_xticks(x)
        ax.set_xticklabels(clients)
        ax.set_ylabel("Muestras")
        ax.set_ylim(0, max(bottom) * 1.14)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.set_title(
            f"Dirichlet α = {a_tag}  (H_norm={summary['mean_entropy_norm']:.2f}, JS={summary['mean_js_divergence']:.2f})",
            fontsize=10,
            fontweight="bold",
        )

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=min(5, num_classes),
        fontsize=8,
        frameon=True,
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.suptitle(
        f"{dist['display_name']} — Particiones Dirichlet por cliente (seed = {seed})",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.11, 1.0, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_heterogeneity_summary(all_dists: list[dict], out_path: Path) -> None:
    alpha_labels = [alpha_tag(a) for a in ALPHAS]
    x = np.arange(len(alpha_labels))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
    markers = ["o", "s", "^"]

    for dist, marker in zip(all_dists, cycle(markers)):
        seeds = dist["seeds"]
        js_means, js_stds = [], []
        ent_means, ent_stds = [], []
        for a_tag in alpha_labels:
            js_vals = [dist["dirichlet"][f"seed_{s}"][f"alpha_{a_tag}"]["summary"]["mean_js_divergence"] for s in seeds]
            ent_vals = [dist["dirichlet"][f"seed_{s}"][f"alpha_{a_tag}"]["summary"]["mean_entropy_norm"] for s in seeds]
            js_means.append(float(np.mean(js_vals)))
            js_stds.append(float(np.std(js_vals)))
            ent_means.append(float(np.mean(ent_vals)))
            ent_stds.append(float(np.std(ent_vals)))

        ax1.errorbar(x, js_means, yerr=js_stds, marker=marker, capsize=4, linewidth=2, label=dist["display_name"])
        ax2.errorbar(x, ent_means, yerr=ent_stds, marker=marker, capsize=4, linewidth=2, label=dist["display_name"])

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"α={a}" for a in alpha_labels])
    ax1.set_ylabel("Divergencia Jensen-Shannon media (base 2)")
    ax1.set_title("Heterogeneidad entre clientes (mayor = más no-IID)")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend()

    ax2.set_xticks(x)
    ax2.set_xticklabels([f"α={a}" for a in alpha_labels])
    ax2.set_ylabel("Entropía de Shannon normalizada media")
    ax2.set_title("Diversidad de clases local (1.0 = balanceado)")
    ax2.set_ylim(0.0, 1.08)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend()

    fig.suptitle("Heterogeneidad Dirichlet (media ± desv. est. en las semillas registradas)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Plot Dirichlet partition distributions")
    parser.add_argument("--data-root", default="data/processed")
    parser.add_argument("--seed", type=int, default=42, help="Seed to display in per-dataset grids")
    args = parser.parse_args(argv)

    data_root = Path(args.data_root)
    fig_dir = data_root / "figures"
    all_dists = []

    for ds in DATASETS:
        dist_path = data_root / ds / "distributions.json"
        if not dist_path.is_file():
            raise FileNotFoundError(f"Missing {dist_path}; run data/prepare.py first")
        dist = json.loads(dist_path.read_text(encoding="utf-8"))
        all_dists.append(dist)
        out_png = fig_dir / f"dirichlet_{ds}_seed{args.seed}.png"
        plot_dataset_grid(dist, args.seed, out_png)
        print(f"[plot] wrote {out_png}")

    summary_png = fig_dir / "heterogeneity_summary.png"
    plot_heterogeneity_summary(all_dists, summary_png)
    print(f"[plot] wrote {summary_png}")


if __name__ == "__main__":
    main()
