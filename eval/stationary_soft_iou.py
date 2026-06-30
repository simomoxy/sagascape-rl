"""Spatial overlap between harvested patches and LAMAP.

Outputs three PDF panels (combine via LaTeX subcaption):
  <stem>_a.pdf  LAMAP suitability surface
  <stem>_b.pdf  Harvest frequency (food, last N episodes)
  <stem>_c.pdf  Difference map (harvest minus LAMAP)

Also prints Soft-IoU and Spearman rho between harvest density and LAMAP.
"""

import argparse
import os
import glob
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.stats import spearmanr

try:
    import rasterio
    from rasterio.enums import Resampling
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False

# Brand palette
_TEAL       = "#2A5D5B"
_RUST       = "#A3472A"
_PARCHMENT  = "#F5F0E6"
_SAND       = "#D4B896"
_TERRACOTTA = "#C97B63"
_DARK_EARTH = "#3D3B30"

CMAP_SURFACE = LinearSegmentedColormap.from_list(
    "archaeology", [_PARCHMENT, _SAND, _TERRACOTTA, _DARK_EARTH])
CMAP_HARVEST = LinearSegmentedColormap.from_list(
    "harvest", [_PARCHMENT, _SAND, _TEAL, _DARK_EARTH])
CMAP_DIFF = LinearSegmentedColormap.from_list(
    "diff", [_RUST, _PARCHMENT, _TEAL])


def load_lamap(lamap_path, target_shape):
    if not HAS_RASTERIO:
        raise RuntimeError("rasterio is required: pip install rasterio")
    with rasterio.open(lamap_path) as src:
        data = src.read(
            1,
            out_shape=(1, *target_shape),
            resampling=Resampling.bilinear,
        ).astype(np.float32)
    data = np.nan_to_num(data, nan=0.0)
    vmin, vmax = data.min(), data.max()
    if vmax > vmin:
        data = (data - vmin) / (vmax - vmin)
    return data


def soft_iou(pred, target):
    inter = np.minimum(pred, target).sum()
    union = np.maximum(pred, target).sum()
    return float(inter / union) if union > 0 else 0.0


def spearman_rho(pred, target):
    mask = target.ravel() > 0
    if mask.sum() < 10:
        return float("nan")
    rho, _ = spearmanr(pred.ravel()[mask], target.ravel()[mask])
    return float(rho)


def load_harvest_maps(result_dir, resource, tail):
    pattern = os.path.join(result_dir, "harvest_maps", f"ep_*_{resource}.npy")
    files = sorted(glob.glob(pattern))
    if not files:
        return []
    return [np.load(f).astype(np.float32) for f in files[-tail:]]


def _save_map(data, cmap, vmin, vmax, cbar_label, path, dpi=200):
    H, W = data.shape
    fig_w = 4.2
    fig_h = fig_w * H / W
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    im = ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax,
                   origin="upper", aspect="auto")
    ax.axis("off")
    div = make_axes_locatable(ax)
    cax = div.append_axes("right", size="5%", pad=0.06)
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(cbar_label, fontsize=8, color=_DARK_EARTH)
    cb.ax.tick_params(labelsize=7, colors=_DARK_EARTH)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--result_dir", required=True)
    p.add_argument("--lamap", required=True)
    p.add_argument("--out", default="figures/fig3_soft_iou.pdf")
    p.add_argument("--tail", type=int, default=10)
    args = p.parse_args()

    resources = ["food", "wood", "clay"]
    results = {}

    for res in resources:
        maps = load_harvest_maps(args.result_dir, res, args.tail)
        if not maps:
            print(f"  No harvest maps for {res}")
            results[res] = {"soft_iou": float("nan"), "spearman": float("nan")}
            continue
        H, W = maps[0].shape
        lamap = load_lamap(args.lamap, (H, W))
        mean_map = np.stack(maps).mean(axis=0)
        mx = mean_map.max()
        if mx > 0:
            mean_map = mean_map / mx
        results[res] = {
            "soft_iou": soft_iou(mean_map, lamap),
            "spearman": spearman_rho(mean_map, lamap),
            "mean_map": mean_map,
            "lamap": lamap,
        }

    print(f"\n{'Resource':<10} {'Soft-IoU':>10} {'Spearman rho':>14}")
    print("-" * 37)
    for res in resources:
        r = results[res]
        print(f"{res:<10} {r['soft_iou']:>10.4f} {r['spearman']:>14.4f}")

    res = "food"
    if "mean_map" not in results.get(res, {}):
        return

    r = results[res]
    diff = r["mean_map"] - r["lamap"]
    lim = max(abs(diff.min()), abs(diff.max()))
    stem = os.path.splitext(args.out)[0]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    _save_map(r["lamap"],    CMAP_SURFACE, 0,    1,    "Suitability",     stem + "_a.pdf")
    _save_map(r["mean_map"], CMAP_HARVEST, 0,    1,    "Harvest freq.",   stem + "_b.pdf")
    _save_map(diff,          CMAP_DIFF,   -lim,  lim,  "Harvest - LAMAP", stem + "_c.pdf")


if __name__ == "__main__":
    main()
