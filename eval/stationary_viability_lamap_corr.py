"""Per-community viability vs LAMAP (Spearman rho).

For each community, correlates mean viability across the last `tail` episodes
(from community_viability/) with the LAMAP probability at its grid cell.
Spearman rho tests whether communities in LAMAP-preferred landscape positions
achieve systematically higher viability under the learned policy. This is a
post-training metric; LAMAP never enters training (stationary).

Community positions are re-loaded from GIS via build_params_from_gis, so no
extra files beyond result_dir/community_viability/ are needed.
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

try:
    import rasterio
    from rasterio.transform import rowcol
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False


def load_community_viability(result_dir: str, tail: int) -> np.ndarray:
    """Return mean per-community viability (N, 3) over last `tail` episodes."""
    pattern = os.path.join(result_dir, "community_viability", "ep_*.npy")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(
            f"No community_viability/ files in {result_dir}.\n"
            "Re-run training with --save_eval_data to generate them."
        )
    files = files[-tail:]
    arrays = [np.load(f).astype(np.float32) for f in files]  # each (N, 3)
    return np.stack(arrays).mean(axis=0)  # (N, 3)


def sample_lamap_at_positions(lamap_path: str, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """
    Sample LAMAP values at community grid positions.

    rows, cols: integer pixel coordinates in the LAMAP raster (after reproject/resample).
    Returns (N,) float array, NaN-filled where out-of-bounds.
    """
    if not HAS_RASTERIO:
        raise RuntimeError("pip install rasterio")
    with rasterio.open(lamap_path) as src:
        data = src.read(1).astype(np.float32)  # (H_tif, W_tif)
        H_tif, W_tif = data.shape
    data = np.nan_to_num(data, nan=0.0)
    vmin, vmax = data.min(), data.max()
    if vmax > vmin:
        data = (data - vmin) / (vmax - vmin)

    values = np.full(len(rows), np.nan, dtype=np.float32)
    for i, (r, c) in enumerate(zip(rows, cols)):
        if 0 <= r < H_tif and 0 <= c < W_tif:
            values[i] = data[r, c]
    return values


def community_grid_positions(saga_params) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract community row/col positions from SAGAParams.
    terr_flat[n, 0] is the community's own patch (closest in territory by cost).
    We reconstruct (row, col) from the flat index.
    """
    H, W = int(saga_params.H), int(saga_params.W)
    # The settlement patch is the minimum-cost territory entry (first after argsort by cost)
    terr_flat  = np.array(saga_params.terr_flat)   # (N, max_T)
    terr_costs = np.array(saga_params.terr_costs)  # (N, max_T)
    terr_mask  = np.array(saga_params.terr_mask)   # (N, max_T)

    N = terr_flat.shape[0]
    rows = np.zeros(N, dtype=np.int32)
    cols = np.zeros(N, dtype=np.int32)
    for n in range(N):
        valid = terr_mask[n].astype(bool)
        if valid.any():
            # closest valid patch = lowest cost
            idx = np.argmin(np.where(valid, terr_costs[n], np.inf))
            flat = int(terr_flat[n, idx])
        else:
            flat = 0
        rows[n] = flat // W
        cols[n] = flat % W
    return rows, cols


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--result_dir", required=True)
    p.add_argument("--lamap",      required=True, help="Path to LAMAP_roman_imperial.tif")
    p.add_argument("--data_dir",   default=None,  help="Root for GIS data (for build_params_from_gis)")
    p.add_argument("--out",        default="figures/fig3b_viability_lamap.pdf")
    p.add_argument("--tail",       type=int, default=10)
    p.add_argument("--period",     default="roman_imperial")
    args = p.parse_args()

    # Read period from config if available
    cfg_path = os.path.join(args.result_dir, "config.json")
    if os.path.isfile(cfg_path):
        with open(cfg_path) as f:
            cfg = json.load(f)
        args.period = cfg.get("period", args.period)

    # Load community positions from GIS
    print(f"Loading GIS params (period={args.period}) ...")
    from env.data import build_params_from_gis
    saga_params, _, _ = build_params_from_gis(
        period=args.period,
        data_root=args.data_dir,
        expansion_factor=1.0,  # Stationary: no expansion
    )
    rows, cols = community_grid_positions(saga_params)
    print(f"  {len(rows)} communities loaded")

    # Load per-community viability
    viability = load_community_viability(args.result_dir, args.tail)  # (N, 3)
    mean_v = viability.mean(axis=1)   # (N,) scalar viability per community

    # Sample LAMAP at community locations
    # The LAMAP raster and SAGAscape grid may differ in resolution.
    # We scale community (row, col) from the SAGAscape grid to the LAMAP raster.
    print(f"Sampling LAMAP at community positions ...")
    if not HAS_RASTERIO:
        print("rasterio not installed — cannot sample LAMAP. pip install rasterio")
        return

    with rasterio.open(args.lamap) as src:
        H_tif, W_tif = src.height, src.width
    H_sim, W_sim = int(saga_params.H), int(saga_params.W)
    # Scale from simulation grid to LAMAP raster (nearest-neighbour)
    lamap_rows = (rows * H_tif / H_sim).astype(int).clip(0, H_tif - 1)
    lamap_cols = (cols * W_tif / W_sim).astype(int).clip(0, W_tif - 1)
    lamap_vals = sample_lamap_at_positions(args.lamap, lamap_rows, lamap_cols)

    # Align viability to GIS community count (N_max in training may exceed shapefile N)
    N_gis = len(rows)
    viability = viability[:N_gis]
    mean_v    = mean_v[:N_gis]

    # Remove NaN
    valid = ~np.isnan(lamap_vals)
    n_valid = valid.sum()
    print(f"  Valid community-LAMAP pairs: {n_valid}/{len(rows)}")

    # Spearman ρ — overall and per resource
    rho_all, p_all   = spearmanr(mean_v[valid], lamap_vals[valid])
    rho_food, p_food = spearmanr(viability[valid, 0], lamap_vals[valid])
    rho_wood, p_wood = spearmanr(viability[valid, 1], lamap_vals[valid])
    rho_clay, p_clay = spearmanr(viability[valid, 2], lamap_vals[valid])

    print(f"\n{'Metric':<20} {'Spearman ρ':>12} {'p-value':>12}")
    print("-" * 46)
    print(f"{'Mean viability':<20} {rho_all:>12.4f} {p_all:>12.4g}")
    print(f"{'Food viability':<20} {rho_food:>12.4f} {p_food:>12.4g}")
    print(f"{'Wood viability':<20} {rho_wood:>12.4f} {p_wood:>12.4g}")
    print(f"{'Clay viability':<20} {rho_clay:>12.4f} {p_clay:>12.4g}")

    # Figure
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    # Left: scatter mean viability vs LAMAP
    ax = axes[0]
    ax.scatter(lamap_vals[valid], mean_v[valid], s=18, alpha=0.6, edgecolors="k",
               linewidths=0.3, color="#3a7ebf")
    ax.set_xlabel("LAMAP score at community location")
    ax.set_ylabel("Mean viability (last 10 episodes)")
    ax.set_title(f"(a) Viability vs LAMAP\nSpearman ρ = {rho_all:.3f}  (p = {p_all:.3g})")
    ax.grid(True, alpha=0.3)
    ax.axhline(0, color="k", linewidth=0.5, linestyle="--", alpha=0.4)

    # Right: per-resource ρ bar chart
    ax = axes[1]
    resources = ["Mean", "Food", "Wood", "Clay"]
    rhos      = [rho_all, rho_food, rho_wood, rho_clay]
    colors    = ["#555", "#e07b39", "#3a7ebf", "#6aad6a"]
    bars = ax.bar(resources, rhos, color=colors, edgecolor="k", linewidth=0.6)
    ax.axhline(0, color="k", linewidth=0.8)
    ax.set_ylabel("Spearman ρ")
    ax.set_title("(b) Per-resource ρ")
    ax.set_ylim(-1, 1)
    ax.grid(True, axis="y", alpha=0.3)
    for bar, rho in zip(bars, rhos):
        ax.text(bar.get_x() + bar.get_width() / 2, rho + 0.03 * np.sign(rho),
                f"{rho:.3f}", ha="center", va="bottom" if rho >= 0 else "top", fontsize=9)

    fig.suptitle(
        f"E3b: per-community viability vs LAMAP — {os.path.basename(args.result_dir)}",
        fontsize=11,
    )
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"\nSaved: {args.out}")


if __name__ == "__main__":
    main()
