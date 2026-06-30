"""Viability curves: rule-based vs PPO.

Produces two PDF panels: overall mean viability over training, and the PPO
per-resource (food/wood/clay) viability breakdown.
"""

import argparse
import glob
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker


def load_runs(dirs: list[str]) -> list[pd.DataFrame]:
    dfs = []
    for pattern in dirs:
        for d in sorted(glob.glob(pattern)):
            log = os.path.join(d, "training_log.csv")
            if os.path.isfile(log):
                dfs.append(pd.read_csv(log))
    return dfs


def smooth(x, w=5):
    if len(x) < w:
        return x
    return np.convolve(x, np.ones(w) / w, mode="valid")


def plot_band(ax, dfs, col, color, label, smooth_w=5):
    """Plot mean ± std band across runs, with optional smoothing."""
    # Align to shortest run
    min_len = min(len(df) for df in dfs)
    arr = np.stack([df[col].values[:min_len] for df in dfs])  # (n_seeds, T)
    mean = arr.mean(axis=0)
    std  = arr.std(axis=0)

    if smooth_w > 1:
        mean = smooth(mean, smooth_w)
        std  = smooth(std,  smooth_w)

    x = np.arange(len(mean))
    ax.plot(x, mean, color=color, label=label, linewidth=1.8)
    ax.fill_between(x, mean - std, mean + std, alpha=0.2, color=color)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rule_based", nargs="+", default=[])
    p.add_argument("--ppo",        nargs="+", default=[])
    p.add_argument("--out",        default="figures/fig1_viability.pdf")
    p.add_argument("--smooth",     type=int, default=5, help="Smoothing window")
    args = p.parse_args()

    rb_dfs  = load_runs(args.rule_based)
    ppo_dfs = load_runs(args.ppo)

    out_base, out_ext = os.path.splitext(args.out)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    # Panel (a): overall viability — separate PDF
    fig_a, ax = plt.subplots(figsize=(5, 3.5))
    if rb_dfs:
        plot_band(ax, rb_dfs, "mean_reward", color="#e07b39", label="Rule-based", smooth_w=args.smooth)
    if ppo_dfs:
        plot_band(ax, ppo_dfs, "mean_reward", color="#3a7ebf", label="PPO", smooth_w=args.smooth)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Mean viability")
    ax.legend(frameon=False)
    ax.grid(True, alpha=0.3)
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))
    fig_a.tight_layout()
    out_a = f"{out_base}_a{out_ext}"
    fig_a.savefig(out_a, dpi=150, bbox_inches="tight")
    plt.close(fig_a)
    print(f"Saved: {out_a}")

    # Panel (b): PPO per-resource breakdown — separate PDF
    fig_b, ax = plt.subplots(figsize=(5, 3.5))
    colors = {"food_viability": "#e07b39", "wood_viability": "#3a7ebf", "clay_viability": "#6aad6a"}
    labels = {"food_viability": "Food", "wood_viability": "Wood", "clay_viability": "Clay"}
    if ppo_dfs:
        for col, color in colors.items():
            plot_band(ax, ppo_dfs, col, color=color, label=labels[col], smooth_w=args.smooth)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Viability")
    ax.legend(frameon=False)
    ax.grid(True, alpha=0.3)
    fig_b.tight_layout()
    out_b = f"{out_base}_b{out_ext}"
    fig_b.savefig(out_b, dpi=150, bbox_inches="tight")
    plt.close(fig_b)
    print(f"Saved: {out_b}")


if __name__ == "__main__":
    main()
