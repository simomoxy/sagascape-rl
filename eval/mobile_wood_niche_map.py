"""Wood-niche spatial visualization.

Side-by-side maps of mean wood harvest density for stationary (equal weights)
and mobile (equal weights), plus a difference map showing where mobility unlocks
new wood-rich locations. Both phases are averaged across the last TAIL episodes
and the seeds, then normalised to a common maximum for visual comparison.
"""

import argparse
import glob
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource, LinearSegmentedColormap, to_rgb
from mpl_toolkits.axes_grid1 import make_axes_locatable

# Allow `from brand.identity import ...` when running the script directly
# (Python adds the script directory to sys.path, not the project root).
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

# Brand diverging colormap: deep teal (negative, stationary abandoned) through
# parchment to rust red (positive, mobile wood niche). Both endpoints contrast
# with the green/yellow DEM terrain background.
try:
    from brand.identity import PRIMARY_PALETTE, SECONDARY_PALLETTE
    BRAND_DIVERGING = LinearSegmentedColormap.from_list(
        "brand_diverging",
        [to_rgb(PRIMARY_PALETTE[2]),                # deep teal
         to_rgb(SECONDARY_PALLETTE["background"]),  # parchment
         to_rgb(PRIMARY_PALETTE[1])],               # rust red
    )
except ImportError:
    BRAND_DIVERGING = "RdBu_r"

try:
    import rasterio
    from rasterio.enums import Resampling
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False

TAIL = 20


def _wood_density_for_seed(seed_dir, tail):
    files = sorted(glob.glob(os.path.join(seed_dir, "harvest_maps", "ep_*_wood.npy")))
    if not files:
        return None
    arrs = [np.load(f).astype(np.float32) for f in files[-tail:]]
    return np.mean(np.stack(arrs), axis=0) if arrs else None


def _phase_density(pattern, tail):
    """Average wood harvest density across all seed dirs matching pattern."""
    seed_dirs = sorted(glob.glob(pattern))
    layers = [_wood_density_for_seed(sd, tail) for sd in seed_dirs]
    layers = [l for l in layers if l is not None]
    if not layers:
        raise FileNotFoundError(f"no wood harvest maps under {pattern}")
    return np.mean(np.stack(layers), axis=0)


def _load_dem_terrain(dem_path, target_shape):
    """Load DEM, resample to target shape, return RGB terrain image (H, W, 3)
    combining the matplotlib 'terrain' colormap with a hillshade.
    """
    if not HAS_RASTERIO or not os.path.isfile(dem_path):
        return None
    with rasterio.open(dem_path) as src:
        dem = src.read(1, out_shape=(1, *target_shape),
                       resampling=Resampling.bilinear).astype(np.float32)
    dem = np.nan_to_num(dem, nan=0.0)
    ls = LightSource(azdeg=315, altdeg=45)
    cmap = plt.get_cmap("terrain")
    rgb = ls.shade(dem, cmap=cmap, vert_exag=1.5, dx=100, dy=100,
                   blend_mode="overlay")
    return rgb[..., :3]


def _mass_centroid(data, sign):
    """Centroid (row, col) of pixels where sign(data)==sign, weighted by |data|.

    Used on the Mobile minus Stationary difference map: sign=-1 picks the
    abandoned-territory mass; sign=+1 picks the wood-niche colonised mass.
    Returns None if no pixels qualify.
    """
    mask = (data * sign) > 0
    if not mask.any():
        return None
    weights = np.abs(data) * mask
    total = float(weights.sum())
    if total <= 0:
        return None
    rr, cc = np.indices(data.shape)
    row = float((rr * weights).sum() / total)
    col = float((cc * weights).sum() / total)
    return row, col


def _save_panel(out_path, data, cmap, vmin, vmax, label,
                terrain=None, draw_flow=False):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    if terrain is not None:
        ax.imshow(terrain, origin="upper", interpolation="nearest")
        scale = max(abs(vmin), abs(vmax)) if vmin < 0 else (vmax if vmax > 0 else 1)
        rel = np.abs(data) / scale
        alpha = np.where(rel > 0.04, 1.0, 0.0)
        im = ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax,
                       origin="upper", interpolation="nearest",
                       alpha=alpha)
    else:
        im = ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax,
                       origin="upper", interpolation="nearest")

    if draw_flow:
        src = _mass_centroid(data, sign=-1)  # abandoned (teal)
        dst = _mass_centroid(data, sign=+1)  # colonised (rust)
        if src is not None and dst is not None:
            sr, sc = src
            dr, dc = dst
            ax.annotate(
                "", xy=(dc, dr), xytext=(sc, sr),
                arrowprops=dict(
                    arrowstyle="-|>,head_width=0.7,head_length=1.0",
                    color="#3D3B30", lw=2.5,
                    shrinkA=12, shrinkB=12,
                    connectionstyle="arc3,rad=-0.18"),
                zorder=10,
            )
            ax.scatter([sc], [sr], s=80, marker="o",
                       facecolor="#2A5D5B", edgecolor="#3D3B30",
                       linewidths=0.8, zorder=11)
            ax.scatter([dc], [dr], s=80, marker="o",
                       facecolor="#A3472A", edgecolor="#3D3B30",
                       linewidths=0.8, zorder=11)
            ax.text(sc, sr - 18, "abandoned",
                    ha="center", va="bottom", fontsize=9,
                    color="#3D3B30",
                    bbox=dict(boxstyle="round,pad=0.2",
                              facecolor="white", edgecolor="none",
                              alpha=0.85),
                    zorder=12)
            ax.text(dc, dr - 18, "wood niche",
                    ha="center", va="bottom", fontsize=9,
                    color="#3D3B30",
                    bbox=dict(boxstyle="round,pad=0.2",
                              facecolor="white", edgecolor="none",
                              alpha=0.85),
                    zorder=12)

    ax.axis("off")
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="2.5%", pad=0.05)
    plt.colorbar(im, cax=cax, label=label)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--p1_root", default="results/stationary",
                    help="Stationary e9 root (uses */equal/seed* under it)")
    pa.add_argument("--p2_root", default="results/mobile",
                    help="Mobile e2b root (uses *seed* under it)")
    pa.add_argument("--out", default="figures/fig6_wood_niche.pdf")
    pa.add_argument("--tail", type=int, default=TAIL)
    pa.add_argument("--dem", default="data/sagalassos/features/dem.tif",
                    help="DEM raster used as hillshade underlay")
    args = pa.parse_args()

    p1 = _phase_density(os.path.join(args.p1_root, "*seed*", "equal", "seed*"),
                        args.tail)
    p2 = _phase_density(os.path.join(args.p2_root, "*seed*"), args.tail)

    print(f"Stationary wood density: max={p1.max():.2f}, sum={p1.sum():.0f}, "
          f"nonzero cells={(p1 > 0).sum()}")
    print(f"Mobile wood density: max={p2.max():.2f}, sum={p2.sum():.0f}, "
          f"nonzero cells={(p2 > 0).sum()}")

    # Percentile-clipped normalisation (98th pct shared across both phases)
    # to keep the dynamic range readable; both maps have a small number of
    # community-centre hotspots that crush linear scaling.
    common_clip = float(np.percentile(np.concatenate([p1[p1 > 0], p2[p2 > 0]]), 98))
    print(f"shared 98th-pct clip: {common_clip:.2f}")
    p1n = np.clip(p1, 0, common_clip) / common_clip
    p2n = np.clip(p2, 0, common_clip) / common_clip

    # Difference map (P2 - P1) on the same clip
    diff = p2n - p1n
    dmax = float(np.max(np.abs(diff)))

    out_base, out_ext = os.path.splitext(args.out)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    terrain = _load_dem_terrain(args.dem, p1.shape)
    if terrain is None:
        print(f"  warning: no DEM terrain ({args.dem})")

    _save_panel(f"{out_base}_p1{out_ext}", p1n, "YlGn", 0, 1,
                "Stationary wood density", terrain=terrain)
    _save_panel(f"{out_base}_p2{out_ext}", p2n, "YlGn", 0, 1,
                "Mobile wood density", terrain=terrain)
    _save_panel(f"{out_base}_diff{out_ext}", diff, BRAND_DIVERGING, -dmax, dmax,
                "Mobile $-$ Stationary", terrain=terrain, draw_flow=False)


if __name__ == "__main__":
    main()
