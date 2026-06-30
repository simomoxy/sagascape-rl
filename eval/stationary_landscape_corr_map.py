"""Spatial agreement map: LAMAP vs harvest activity.

Produces a 4-panel figure (LAMAP surface; harvest frequency; agreement map
min(lamap, harvest); discovery map harvest - lamap) plus a categorical
4-quadrant classification overlaid on a DEM hillshade. Cells with high harvest
and low LAMAP are model-discovered survey candidates.
"""

import argparse
import glob
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Patch

try:
    import rasterio
    from rasterio.enums import Resampling
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False


def load_lamap(lamap_path: str, target_shape: tuple[int, int]) -> np.ndarray:
    """Load and resample LAMAP TIF to target (H, W), normalise to [0, 1]."""
    if not HAS_RASTERIO:
        raise RuntimeError("pip install rasterio")
    with rasterio.open(lamap_path) as src:
        data = src.read(
            1,
            out_shape=(1, *target_shape),
            resampling=Resampling.bilinear,
        ).squeeze().astype(np.float32)
    data = np.nan_to_num(data, nan=0.0)
    vmin, vmax = data.min(), data.max()
    return (data - vmin) / (vmax - vmin) if vmax > vmin else data


def load_harvest_map(result_dir: str, tail: int) -> np.ndarray:
    """
    Return mean harvest frequency (H, W) summed over food+wood+clay,
    averaged over last `tail` episodes, normalised to [0, 1].
    """
    total = None
    count = 0
    for res in ["food", "wood", "clay"]:
        files = sorted(glob.glob(
            os.path.join(result_dir, "harvest_maps", f"ep_*_{res}.npy")
        ))
        if not files:
            continue
        for f in files[-tail:]:
            arr = np.load(f).astype(np.float32)
            if total is None:
                total = np.zeros_like(arr)
            total += arr
            count += 1

    if total is None or count == 0:
        raise FileNotFoundError(
            f"No harvest_maps/ found in {result_dir}.\n"
            "Re-run training with --save_eval_data."
        )

    total /= count          # mean visit count per patch
    vmax = total.max()
    return total / vmax if vmax > 0 else total   # normalise to [0, 1]


def soft_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.minimum(a, b).sum()
    union = np.maximum(a, b).sum()
    return float(inter / union) if union > 0 else 0.0


def quadrant_fractions(harvest: np.ndarray, lamap: np.ndarray,
                       threshold: float) -> dict:
    """Classify every cell into one of 4 zones."""
    h_hi = harvest >= threshold
    l_hi = lamap   >= threshold
    n    = harvest.size
    return {
        "Q1_confirmed":  float((h_hi &  l_hi).sum() / n),
        "Q2_discovered": float((h_hi & ~l_hi).sum() / n),
        "Q3_lamap_only": float((~h_hi & l_hi).sum() / n),
        "Q4_wilderness": float((~h_hi & ~l_hi).sum() / n),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--result_dir", required=True)
    p.add_argument("--lamap",      required=True)
    p.add_argument("--out",        default="figures/fig3_landscape_corr.pdf")
    p.add_argument("--tail",       type=int,   default=10)
    p.add_argument("--threshold",  type=float, default=0.4,
                   help="Binary threshold for quadrant classification (0–1)")
    args = p.parse_args()

    # Load harvest map first to determine grid shape
    print("Loading harvest maps ...")
    harvest = load_harvest_map(args.result_dir, args.tail)
    H, W = harvest.shape
    print(f"  Grid: {H}×{W}")

    print("Loading LAMAP ...")
    lamap = load_lamap(args.lamap, (H, W))

    # Core maps
    agreement  = np.minimum(harvest, lamap)                 # both high
    discovery  = harvest - lamap                            # harvest > LAMAP

    iou = soft_iou(harvest, lamap)

    quads = quadrant_fractions(harvest, lamap, args.threshold)
    print(f"\nSoft-IoU: {iou:.4f}")
    print(f"\nQuadrant fractions (threshold={args.threshold}):")
    print(f"  Q1 confirmed (both high):          {quads['Q1_confirmed']:.3f}")
    print(f"  Q2 discovered (harvest > LAMAP):   {quads['Q2_discovered']:.3f}  ← survey candidates")
    print(f"  Q3 LAMAP-only (model silent):       {quads['Q3_lamap_only']:.3f}")
    print(f"  Q4 wilderness (both low):           {quads['Q4_wilderness']:.3f}")

    # One PDF per panel; colorbar height matched to plot.
    out_base, out_ext = os.path.splitext(args.out)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    kw = dict(origin="upper", interpolation="nearest")

    def _save_panel(suffix, data, cmap, vmin, vmax, label):
        fig, ax = plt.subplots(figsize=(5, 3))
        im = ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax, **kw)
        ax.axis("off")
        # Colorbar height matches the plot
        from mpl_toolkits.axes_grid1 import make_axes_locatable
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="3%", pad=0.05)
        plt.colorbar(im, cax=cax, label=label)
        fig.tight_layout()
        out_path = f"{out_base}_{suffix}{out_ext}"
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {out_path}")

    _save_panel("a", lamap,     "YlOrRd", 0, 1,         "LAMAP probability")
    _save_panel("b", harvest,   "Blues",  0, 1,         "Harvest frequency")
    _save_panel("c", agreement, "Greens", 0, 1,         "Agreement score")
    _save_panel("d", discovery, "RdBu_r", -0.8, 0.8,    "Harvest $-$ LAMAP")

    # Categorical Q-quadrant map overlaid on the DEM terrain.
    dem_path = os.path.join(os.path.dirname(args.lamap), "..",
                            "features", "dem.tif")
    dem_path = os.path.normpath(dem_path)
    if not os.path.isfile(dem_path):
        # Fall back to a sibling path commonly used in this repo
        dem_path = "data/sagalassos/features/dem.tif"

    h_hi = harvest >= args.threshold
    l_hi = lamap   >= args.threshold
    quad = np.zeros_like(harvest, dtype=np.int8)
    quad[ h_hi &  l_hi] = 1   # Q1 confirmed
    quad[ h_hi & ~l_hi] = 2   # Q2 RL-novel
    quad[~h_hi &  l_hi] = 3   # Q3 LAMAP-only
    quad[~h_hi & ~l_hi] = 4   # Q4 wilderness

    _save_quadrant_panel(f"{out_base}_quadrants{out_ext}", quad, dem_path)


def _save_quadrant_panel(out_path, quad, dem_path):
    """Render the four-quadrant classification on a DEM hillshade background.
    The hillshade is intentionally rendered in grayscale so chromatic colour
    is reserved for the four Q-categories on top.
    """
    from matplotlib.colors import LightSource
    import matplotlib.patches as mpatches

    # Grayscale hillshade background (no chromatic terrain colormap — keeps
    # the legend's four colours unambiguous).
    H, W = quad.shape
    terrain_rgb = None
    if HAS_RASTERIO and os.path.isfile(dem_path):
        with rasterio.open(dem_path) as src:
            dem = src.read(1, out_shape=(1, H, W),
                           resampling=Resampling.bilinear).astype(np.float32)
        dem = np.nan_to_num(dem, nan=0.0)
        ls = LightSource(azdeg=315, altdeg=45)
        hs = ls.hillshade(dem, vert_exag=1.5, dx=100, dy=100)
        # Compress dynamic range so shaded relief is visible but muted, then
        # broadcast to RGB.
        gray = 0.65 + 0.35 * hs   # in [0.65, 1.0]
        terrain_rgb = np.stack([gray, gray, gray], axis=-1)

    # Discrete colours for Q1..Q4 from the project brand palette
    # (brand/identity.py). Q4 is transparent so the hillshade shows through.
    # Q1 uses goldenrod (yellow) for high-contrast distinction from Q3 teal.
    import sys as _sys
    _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _root not in _sys.path:
        _sys.path.insert(0, _root)
    from matplotlib.colors import to_rgb
    try:
        from brand.identity import PRIMARY_PALETTE, SECONDARY_PALLETTE
        c_q1 = to_rgb(SECONDARY_PALLETTE["warning"])     # goldenrod yellow
        c_q2 = to_rgb(PRIMARY_PALETTE[1])                # rust red
        c_q3 = to_rgb(PRIMARY_PALETTE[2])                # deep teal
    except ImportError:
        c_q1, c_q2, c_q3 = (0.85, 0.65, 0.13), (0.64, 0.28, 0.16), (0.16, 0.36, 0.36)
    colours = {
        1: c_q1,
        2: c_q2,
        3: c_q3,
        4: (1.00, 1.00, 1.00),
    }
    overlay = np.zeros((H, W, 4), dtype=np.float32)
    for q, c in colours.items():
        m = quad == q
        if q == 4:
            overlay[m] = (*c, 0.0)
        else:
            overlay[m] = (*c, 0.85)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    if terrain_rgb is not None:
        ax.imshow(terrain_rgb, origin="upper", interpolation="nearest")
    ax.imshow(overlay, origin="upper", interpolation="nearest")
    ax.axis("off")

    handles = [
        mpatches.Patch(color=colours[1], label="Q1 confirmed"),
        mpatches.Patch(color=colours[2], label="Q2 RL-novel (survey targets)"),
        mpatches.Patch(color=colours[3], label="Q3 LAMAP-only"),
        mpatches.Patch(facecolor="none", edgecolor="#888888",
                       label="Q4 wilderness"),
    ]
    ax.legend(handles=handles, loc="lower left", fontsize=8,
              framealpha=0.9, edgecolor="#888888")

    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
