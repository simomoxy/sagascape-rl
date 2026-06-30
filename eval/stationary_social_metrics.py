"""Social outcome metrics for stationary runs.

Computes efficiency, equality, sustainability, and peace metrics following the
common-pool-resource framework of Perolat et al. (2017). Produces a per-episode
CSV and a 4-panel figure (efficiency, equality, sustainability, peace over time).
"""

import argparse
import glob
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker


def gini_coefficient(x: np.ndarray) -> float:
    """
    Compute Gini coefficient for inequality measurement.
    x: array of values (e.g., viability scores)
    Returns: Gini coefficient in [0, 1], where 0 = perfect equality, 1 = maximal inequality
    """
    if len(x) == 0:
        return 0.0
    x = np.sort(x)
    n = len(x)
    cumulative = np.cumsum(x, dtype=float)
    return (n + 1 - 2 * np.sum(cumulative) / cumulative[-1]) / n if cumulative[-1] > 0 else 0.0


def load_social_metrics(result_dirs: list[str]) -> pd.DataFrame:
    """
    Load social metrics from result directories.
    Returns DataFrame with columns: seed, episode, efficiency, equality, sustainability, peace
    """
    rows = []

    for pattern in result_dirs:
        for result_dir in sorted(glob.glob(pattern)):
            seed = os.path.basename(result_dir).split("_")[-1] if "_" in result_dir else "unknown"

            log_file = os.path.join(result_dir, "training_log.csv")
            if not os.path.isfile(log_file):
                print(f"Warning: {log_file} not found, skipping {result_dir}")
                continue

            log_df = pd.read_csv(log_file)

            # Load community viability arrays (N, 3) per episode
            viability_dir = os.path.join(result_dir, "community_viability")
            if not os.path.isdir(viability_dir):
                print(f"Warning: {viability_dir} not found, equality metrics limited")
                log_df["viability_file"] = None
            else:
                # Match episodes to viability files
                viability_files = {}
                for f in sorted(os.listdir(viability_dir)):
                    if f.endswith(".npy"):
                        ep_num = int(f.split("_")[1].split(".")[0])
                        viability_files[ep_num] = os.path.join(viability_dir, f)

                log_df["viability_file"] = log_df["episode"].map(viability_files)

            # Compute per-episode metrics
            for _, row in log_df.iterrows():
                episode = int(row["episode"])

                # 1. Efficiency: mean viability (already in log)
                efficiency = row["mean_reward"]

                # 2. Equality: distribution of viability across communities
                if row["viability_file"] and os.path.isfile(row["viability_file"]):
                    viability = np.load(row["viability_file"])  # (N, 3)
                    # Aggregate across resources: mean viability per community
                    community_viability = viability.mean(axis=1)  # (N,)
                    survival_rate = (community_viability > 0).mean()  # % communities with positive viability
                    gini = gini_coefficient(community_viability)
                    equality = survival_rate  # Primary metric: survival equality
                    gini_metric = gini  # Secondary: inequality score
                else:
                    equality = np.nan
                    gini_metric = np.nan

                # 3. Sustainability: proxied by mean per-resource viability
                # (high viability = stocks not depleted).
                if row["viability_file"] and os.path.isfile(row["viability_file"]):
                    viability = np.load(row["viability_file"])  # (N, 3)
                    # Sustainability: mean viability across all resources (0 = depleted, 1 = healthy)
                    sustainability = viability.mean()  # Scalar across all communities and resources
                else:
                    sustainability = np.nan

                # 4. Peace: requires per-step trajectory data; left as NaN.
                peace = np.nan

                rows.append({
                    "seed": seed,
                    "episode": episode,
                    "efficiency": efficiency,
                    "equality": equality,
                    "gini": gini_metric,
                    "sustainability": sustainability,
                    "peace": peace,
                })

    return pd.DataFrame(rows)


def smooth(x, w=5):
    """Moving average smoothing."""
    if len(x) < w:
        return x
    return np.convolve(x, np.ones(w) / w, mode="valid")


def plot_metrics_panel(df: pd.DataFrame, output_path: str, smooth_w: int = 5):
    """Create 4-panel figure: efficiency, equality, sustainability, peace."""

    # Group by episode to aggregate across seeds
    grouped = df.groupby("episode").agg({
        "efficiency": ["mean", "std"],
        "equality": ["mean", "std"],
        "sustainability": ["mean", "std"],
        "peace": ["mean", "std"],
    })

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()

    metrics = [
        ("efficiency", "Efficiency (mean viability)", "Mean viability"),
        ("equality", "Equality (survival rate)", "Survival rate"),
        ("sustainability", "Sustainability (resource health)", "Mean resource viability"),
        ("peace", "Peace (low crowding)", "1 - mean crowding"),
    ]

    for idx, (metric, title, ylabel) in enumerate(metrics):
        ax = axes[idx]
        if metric in grouped.columns:
            mean = grouped[(metric, "mean")].values
            std = grouped[(metric, "std")].values

            if smooth_w > 1:
                mean = smooth(mean, smooth_w)
                std = smooth(std, smooth_w)

            x = np.arange(len(mean))
            ax.plot(x, mean, color="#3a7ebf", linewidth=1.8)
            ax.fill_between(x, mean - std, mean + std, alpha=0.2, color="#3a7ebf")

        ax.set_title(f"({chr(97+idx)}) {title}")
        ax.set_xlabel("Episode")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Saved: {output_path}")


def main():
    p = argparse.ArgumentParser(
        description="Compute CPR social outcome metrics for Stationary runs"
    )
    p.add_argument(
        "--dirs",
        nargs="+",
        required=True,
        help="Result directories (e.g., results/E2_seed42 results/E2_seed43)",
    )
    p.add_argument(
        "--out", default="figures/stationary_social_metrics.pdf", help="Output figure path"
    )
    p.add_argument(
        "--csv", default=None, help="Optional: save metrics to CSV file"
    )
    p.add_argument(
        "--smooth", type=int, default=5, help="Smoothing window for plots"
    )
    args = p.parse_args()

    # Load and compute metrics
    df = load_social_metrics(args.dirs)

    if df.empty:
        print("No data found. Check that --dirs point to valid result directories.")
        return

    # Save CSV if requested
    if args.csv:
        df.to_csv(args.csv, index=False)
        print(f"Saved metrics to: {args.csv}")

    # Print summary statistics
    print("\nSocial Outcome Metrics Summary:")
    print("=" * 60)
    for metric in ["efficiency", "equality", "sustainability", "peace"]:
        if metric in df.columns and not df[metric].isna().all():
            mean_val = df[metric].mean()
            std_val = df[metric].std()
            print(f"{metric:15s}: {mean_val:.4f} ± {std_val:.4f}")

    # Plot
    plot_metrics_panel(df, args.out, smooth_w=args.smooth)


if __name__ == "__main__":
    main()
