"""Ternary-simplex Pareto figure (stationary).

A 3-panel ternary on the food/wood/clay simplex. Each panel colours the seven
stationary weight vectors by a different evaluation metric:

  (a) Mean reward (the training objective at each weight vector).
  (b) Held-out F1 against confirmed Achaemenid-Hellenistic sites.
  (c) Soft-IoU against the Iron Age Archaic LAMAP surface.

The three rankings need not agree; their disagreement is the equifinality
signal.
"""

import argparse
import glob
import os
import re

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import MaxNLocator
import pandas as pd

# Brand palette
_TEAL       = "#2A5D5B"
_RUST       = "#A3472A"
_PARCHMENT  = "#F5F0E6"
_SAND       = "#D4B896"
_TERRACOTTA = "#C97B63"
_DARK_EARTH = "#3D3B30"
_OLIVE      = "#7C6A0A"

# Reward uses a saturated three-stop ramp from deep teal (most negative)
# through dark earth (mid) to rust (most positive). No near-white midpoint
# means the colorbar reads cleanly even at small heights.
CMAP_REWARD = LinearSegmentedColormap.from_list(
    "brand_reward", [_TEAL, _DARK_EARTH, _RUST])
# Sequential colormap (parchment -> sand -> terracotta -> dark earth).
CMAP_SURFACE = LinearSegmentedColormap.from_list(
    "brand_surface", [_PARCHMENT, _SAND, _TERRACOTTA, _DARK_EARTH])
# Sequential olive ramp for the third panel so the three panels read distinctly.
CMAP_OLIVE = LinearSegmentedColormap.from_list(
    "brand_olive", [_PARCHMENT, _SAND, _OLIVE])


WEIGHT_VECTORS = {
    "food_only": (1.0, 0.0, 0.0),
    "wood_only": (0.0, 1.0, 0.0),
    "clay_only": (0.0, 0.0, 1.0),
    "food_wood": (0.5, 0.5, 0.0),
    "food_clay": (0.5, 0.0, 0.5),
    "wood_clay": (0.0, 0.5, 0.5),
    "equal":     (1.0/3, 1.0/3, 1.0/3),
}

WEIGHT_LABELS = {
    "food_only": "(1,0,0)",
    "wood_only": "(0,1,0)",
    "clay_only": "(0,0,1)",
    "food_wood": "(1/2,1/2,0)",
    "food_clay": "(1/2,0,1/2)",
    "wood_clay": "(0,1/2,1/2)",
    "equal":     "(1/3,1/3,1/3)",
}

# Vertex order: food (left), wood (right), clay (top)
V_FOOD = np.array([0.0, 0.0])
V_WOOD = np.array([1.0, 0.0])
V_CLAY = np.array([0.5, np.sqrt(3) / 2])


def bary_to_cart(w_food, w_wood, w_clay):
    return w_food * V_FOOD + w_wood * V_WOOD + w_clay * V_CLAY


def _load_log(path):
    if not os.path.isfile(path):
        return None
    df = pd.read_csv(path)
    if not pd.api.types.is_numeric_dtype(df["mean_reward"]):
        df = pd.read_csv(path, skiprows=[1])
    return df


def viability_from_dir(seed_dir, tail):
    log = _load_log(os.path.join(seed_dir, "training_log.csv"))
    if log is None or log.empty:
        return None
    t = log.tail(tail)
    return float(t["mean_reward"].mean())


def collect_mean_rewards(e9_root, configs, tail=10):
    """Return dict[config] -> (mean across seeds, std across seeds)."""
    out = {}
    for cfg in configs:
        seed_dirs = []
        for base in sorted(glob.glob(os.path.join(e9_root, "*seed*"))):
            seed_dirs.extend(sorted(glob.glob(os.path.join(base, cfg, "seed*"))))
        per_seed = []
        for sd in seed_dirs:
            v = viability_from_dir(sd, tail)
            if v is not None:
                per_seed.append(v)
        if per_seed:
            out[cfg] = (float(np.mean(per_seed)),
                        float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else 0.0)
    return out


def _draw_simplex_frame(ax):
    triangle = np.vstack([V_FOOD, V_WOOD, V_CLAY, V_FOOD])
    ax.plot(triangle[:, 0], triangle[:, 1],
            color=_DARK_EARTH, linewidth=0.8, zorder=2)
    # Vertex labels with extra spacing so they don't clash with corner points.
    ax.text(*V_FOOD - np.array([0.10, 0.07]), "food",
            ha="right", va="top", fontsize=9,
            color=_DARK_EARTH, fontweight="bold")
    ax.text(*V_WOOD + np.array([0.10, -0.07]), "wood",
            ha="left", va="top", fontsize=9,
            color=_DARK_EARTH, fontweight="bold")
    ax.text(*V_CLAY + np.array([0.0, 0.08]), "clay",
            ha="center", va="bottom", fontsize=9,
            color=_DARK_EARTH, fontweight="bold")
    # Light grid lines at 1/3 and 2/3 (parallel to each side)
    for t in (1.0 / 3, 2.0 / 3):
        a = (1 - t) * V_WOOD + t * V_FOOD
        b = (1 - t) * V_CLAY + t * V_FOOD
        ax.plot([a[0], b[0]], [a[1], b[1]],
                color="#cccccc", linewidth=0.4, linestyle=":", zorder=1)
        a = (1 - t) * V_FOOD + t * V_WOOD
        b = (1 - t) * V_CLAY + t * V_WOOD
        ax.plot([a[0], b[0]], [a[1], b[1]],
                color="#cccccc", linewidth=0.4, linestyle=":", zorder=1)
        a = (1 - t) * V_FOOD + t * V_CLAY
        b = (1 - t) * V_WOOD + t * V_CLAY
        ax.plot([a[0], b[0]], [a[1], b[1]],
                color="#cccccc", linewidth=0.4, linestyle=":", zorder=1)

    ax.set_xlim(-0.22, 1.22)
    ax.set_ylim(-0.18, 1.06)
    ax.set_aspect("equal")
    ax.axis("off")


def _scatter_panel(ax, values, vmin, vmax, cmap):
    """Plot the 7 weight vectors on the simplex coloured by `values`.

    Uses a plain Normalize (no TwoSlopeNorm); the brand_reward cmap is a
    three-stop ramp that already encodes the negative/zero/positive split
    visually, and avoiding TwoSlopeNorm sidesteps a matplotlib tick-locator
    bug that produces empty colorbars.
    """
    norm = Normalize(vmin=vmin, vmax=vmax)
    for cfg, (wf, ww, wc) in WEIGHT_VECTORS.items():
        if cfg not in values:
            continue
        x, y = bary_to_cart(wf, ww, wc)
        ax.scatter(x, y, s=170,
                   c=[values[cfg]], cmap=cmap, norm=norm,
                   edgecolors=_DARK_EARTH, linewidths=0.6, zorder=4)
    return cm.ScalarMappable(norm=norm, cmap=cmap)


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--e9_root", required=True)
    pa.add_argument("--spatial_csv", required=True,
                    help="Output of stationary_spatial_validation.py")
    pa.add_argument("--tail", type=int, default=10)
    pa.add_argument("--out", default="figures/fig5_simplex_panels.pdf")
    args = pa.parse_args()

    rewards = collect_mean_rewards(args.e9_root, list(WEIGHT_VECTORS.keys()),
                                   tail=args.tail)
    spatial = pd.read_csv(args.spatial_csv).set_index("config")

    f1 = {c: float(spatial.loc[c, "f1_mean"]) for c in WEIGHT_VECTORS
          if c in spatial.index}
    iou = {c: float(spatial.loc[c, "iou_mean"]) for c in WEIGHT_VECTORS
           if c in spatial.index}
    rew = {c: rewards[c][0] for c in WEIGHT_VECTORS if c in rewards}

    print("Per-vector summary")
    print(f"  {'config':<10} {'reward':>9} {'F1':>9} {'Soft-IoU':>10}")
    for c in WEIGHT_VECTORS:
        print(f"  {c:<10} "
              f"{rew.get(c, float('nan')):>9.4f} "
              f"{f1.get(c, float('nan')):>9.4f} "
              f"{iou.get(c, float('nan')):>10.4f}")

    fig, axes = plt.subplots(1, 3, figsize=(10.0, 3.5))
    fig.patch.set_facecolor("white")

    rew_vals = list(rew.values())
    rew_min, rew_max = min(rew_vals), max(rew_vals)
    sm0 = _scatter_panel(axes[0], rew, rew_min, rew_max, cmap=CMAP_REWARD)
    _draw_simplex_frame(axes[0])
    axes[0].set_title("(a) Mean reward",
                      fontsize=9, color=_DARK_EARTH)

    f1_vals = list(f1.values())
    sm1 = _scatter_panel(axes[1], f1, min(f1_vals), max(f1_vals),
                         cmap=CMAP_SURFACE)
    _draw_simplex_frame(axes[1])
    axes[1].set_title(r"(b) Held-out $F_1$",
                      fontsize=9, color=_DARK_EARTH)

    iou_vals = list(iou.values())
    sm2 = _scatter_panel(axes[2], iou, min(iou_vals), max(iou_vals),
                         cmap=CMAP_OLIVE)
    _draw_simplex_frame(axes[2])
    axes[2].set_title("(c) Soft-IoU vs LAMAP",
                      fontsize=9, color=_DARK_EARTH)

    def _add_colorbar(ax, sm, fmt):
        cb = fig.colorbar(sm, ax=ax, orientation="horizontal",
                          fraction=0.05, pad=0.04, shrink=0.7,
                          format=fmt)
        cb.locator = MaxNLocator(nbins=4)
        cb.update_ticks()
        cb.ax.tick_params(labelsize=7, colors=_DARK_EARTH)
        cb.outline.set_edgecolor(_DARK_EARTH)
        cb.outline.set_linewidth(0.5)
        return cb

    _add_colorbar(axes[0], sm0, "%+.2f")
    _add_colorbar(axes[1], sm1, "%.3f")
    _add_colorbar(axes[2], sm2, "%.3f")

    fig.tight_layout()
    fig.subplots_adjust(wspace=0.15)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved: {args.out}")


if __name__ == "__main__":
    main()
