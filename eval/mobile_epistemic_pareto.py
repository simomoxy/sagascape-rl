"""Mobile epistemic Pareto front.

Plots the mobile weight-sweep policies on mean-reward (x) vs Soft-IoU (y) axes,
one colour per condition.
"""

import argparse
import glob
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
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
_DARK_EARTH = "#3D3B30"
_OLIVE      = "#7C6A0A"
_TAN        = "#D88C64"
_ORANGE     = "#FA9500"
_PERSIMMON  = "#EB6424"
_TERRACOTTA = "#C97B63"
_OG         = "#8B9556"
_GOLDENROD  = "#DAA520"

# One colour per condition
E7_STYLES = {
    "viability_high":   (_RUST,       "V-high  (0.8, 0.1, 0.1)"),
    "viability_mid":    (_TERRACOTTA, "V-mid   (0.7, 0.2, 0.1)"),
    "step_guided":      (_ORANGE,     "Step    (0.6, 0.2, 0.2)"),
    "balanced":         (_TAN,        "Bal     (0.6, 0.3, 0.1)"),
    "balanced_equal":   (_GOLDENROD,  "Bal=    (0.5, 0.5, 0.0)"),
    "spatial_mid":      (_TEAL,       "S-mid   (0.5, 0.4, 0.1)"),
    "spatial_high":     (_OG,         "S-high  (0.4, 0.5, 0.1)"),
    "spatial_veryhigh": (_OLIVE,      "S-vhigh (0.3, 0.6, 0.1)"),
    "exploratory":      (_PERSIMMON,  "Expl    (0.2, 0.7, 0.1)"),
}

E7_CONFIGS = {
    "viability_high":   (0.8, 0.1, 0.1),
    "viability_mid":    (0.7, 0.2, 0.1),
    "balanced":         (0.6, 0.3, 0.1),
    "balanced_equal":   (0.5, 0.5, 0.0),
    "spatial_mid":      (0.5, 0.4, 0.1),
    "spatial_high":     (0.4, 0.5, 0.1),
    "spatial_veryhigh": (0.3, 0.6, 0.1),
    "step_guided":      (0.6, 0.2, 0.2),
    "exploratory":      (0.2, 0.7, 0.1),
}

SEEDS = [42, 43, 44, 45, 46]
TAIL  = 10


def _load_log(path):
    if not os.path.isfile(path):
        return None
    df = pd.read_csv(path)
    if not pd.api.types.is_numeric_dtype(df["mean_reward"]):
        df = pd.read_csv(path, skiprows=[1])
    return df


def _load_harvest_maps(seed_dir, resource, tail):
    pattern = os.path.join(seed_dir, "harvest_maps", f"ep_*_{resource}.npy")
    files = sorted(glob.glob(pattern))
    return [np.load(f).astype(np.float32) for f in files[-tail:]] if files else []


def _load_lamap(lamap_path, shape):
    if not lamap_path or not os.path.isfile(lamap_path):
        return None
    if not HAS_RASTERIO:
        return None
    with rasterio.open(lamap_path) as src:
        data = src.read(1, out_shape=(1, *shape),
                        resampling=Resampling.bilinear).astype(np.float32)
    data = np.nan_to_num(data, nan=0.0)
    lo, hi = data.min(), data.max()
    return (data - lo) / (hi - lo) if hi > lo else data


def _load_sites(sites_path, shape):
    if not sites_path or not os.path.isfile(sites_path):
        return None
    ext = os.path.splitext(sites_path)[1].lower()
    if ext == ".npy":
        arr = np.load(sites_path).astype(np.float32)
        return (arr > 0).astype(np.float32)
    if ext in (".tif", ".tiff") and HAS_RASTERIO:
        with rasterio.open(sites_path) as src:
            data = src.read(1, out_shape=(1, *shape),
                            resampling=Resampling.nearest).astype(np.float32)
        return (np.nan_to_num(data, nan=0.0) > 0).astype(np.float32)
    return None


def _soft_iou(pred, target):
    inter = np.minimum(pred, target).sum()
    union = np.maximum(pred, target).sum()
    return float(inter / union) if union > 0 else 0.0


def _f1(pred, sites, beta=2.0):
    pred_n = pred / pred.max() if pred.max() > 0 else pred
    tp = np.minimum(pred_n, sites).sum()
    fp = pred_n.sum() - tp
    fn = sites.sum() - tp
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    b2   = beta ** 2
    denom = b2 * prec + rec
    return float((1 + b2) * prec * rec / denom) if denom > 0 else 0.0


def _metrics_for_seed(seed_dir, lamap, sites):
    log = _load_log(os.path.join(seed_dir, "training_log.csv"))
    if log is None or log.empty:
        return None
    tail  = log.tail(TAIL)
    viab  = float(np.nanmean([tail["food_viability"].mean(),
                               tail["wood_viability"].mean(),
                               tail["clay_viability"].mean()]))
    rew   = float(tail["mean_reward"].mean())
    maps  = _load_harvest_maps(seed_dir, "food", TAIL) or \
            _load_harvest_maps(seed_dir, "wood", TAIL)
    f1_v = s_iou = float("nan")
    if maps:
        density = np.stack(maps).mean(axis=0)
        if density.max() > 0:
            density = density / density.max()
        if lamap is not None and lamap.shape == density.shape:
            s_iou = _soft_iou(density, lamap)
        if sites is not None and sites.shape == density.shape:
            f1_v = _f1(density, sites)
    return {"viability": viab, "mean_reward": rew, "f1": f1_v, "soft_iou": s_iou}


def _metrics_for_config(label, e7_dir, lamap, sites):
    records = []
    for seed in SEEDS:
        r = _metrics_for_seed(os.path.join(e7_dir, label, f"seed{seed}"), lamap, sites)
        if r is not None:
            records.append(r)
    if not records:
        return None
    out = {}
    for key in ("viability", "mean_reward", "f1", "soft_iou"):
        vals = [r[key] for r in records if not np.isnan(r[key])]
        out[key] = float(np.mean(vals)) if vals else float("nan")
    return out


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--e7_dir", required=True)
    pa.add_argument("--lamap",  default=None)
    pa.add_argument("--sites",  default=None)
    pa.add_argument("--out",    default="figures/fig6_epistemic_pareto.pdf")
    pa.add_argument("--tail",   type=int, default=10)
    args = pa.parse_args()

    global TAIL
    TAIL = args.tail

    # Determine grid shape from first available harvest map
    lamap = sites = None
    shape = None
    for label in E7_CONFIGS:
        for seed in SEEDS:
            maps = _load_harvest_maps(
                os.path.join(args.e7_dir, label, f"seed{seed}"), "food", 1)
            if maps:
                shape = maps[0].shape
                break
        if shape is not None:
            break

    if shape is not None:
        lamap = _load_lamap(args.lamap, shape) if args.lamap else None
        sites = _load_sites(args.sites, shape) if args.sites else None

    # Collect metrics
    results = {}
    for label in E7_CONFIGS:
        r = _metrics_for_config(label, args.e7_dir, lamap, sites)
        if r is not None:
            results[label] = r
        else:
            print(f"Warning: no data for '{label}'")

    if not results:
        print("No E7 data found.")
        return

    have_iou = any(not np.isnan(v["soft_iou"]) for v in results.values())

    # Console table
    print(f"\n{'Config':<18} {'alpha':>5} {'beta':>5} {'gamma':>5}"
          f"  {'Viability':>10} {'Mean-R':>8}"
          + (f"  {'F1':>8} {'Soft-IoU':>9}" if have_iou else ""))
    print("-" * (65 + (20 if have_iou else 0)))
    for l in sorted(results, key=lambda x: -results[x]["mean_reward"]):
        r = results[l]
        a, b, g = E7_CONFIGS[l]
        line = (f"{l:<18} {a:>5.2f} {b:>5.2f} {g:>5.2f}"
                f"  {r['viability']:>10.4f} {r['mean_reward']:>8.4f}")
        if have_iou:
            f1s  = f"{r['f1']:>8.4f}"      if not np.isnan(r["f1"])      else f"{'n/a':>8}"
            ious = f"{r['soft_iou']:>9.4f}" if not np.isnan(r["soft_iou"]) else f"{'n/a':>9}"
            line += f"  {f1s} {ious}"
        print(line)

    # Plot: mean_reward (x) vs Soft-IoU (y), one color per condition, legend
    y_key  = "soft_iou" if have_iou else "viability"
    y_label = "Soft-IoU against LAMAP" if have_iou else "Mean viability"

    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    fig.patch.set_facecolor("white")

    for label, r in results.items():
        color, leg_label = E7_STYLES.get(label, (_DARK_EARTH, label))
        y_val = r[y_key]
        if np.isnan(y_val):
            continue
        ax.scatter(r["mean_reward"], y_val,
                   s=110, color=color,
                   edgecolors=_DARK_EARTH, linewidths=0.5,
                   zorder=4, label=leg_label)

    ax.set_xlabel("Mean reward", fontsize=10, color=_DARK_EARTH)
    ax.set_ylabel(y_label, fontsize=10, color=_DARK_EARTH)
    ax.tick_params(labelsize=8, colors=_DARK_EARTH)
    for spine in ax.spines.values():
        spine.set_edgecolor("#cccccc")
    ax.grid(True, alpha=0.2, color="#cccccc")

    legend = ax.legend(fontsize=7, loc="upper left", framealpha=0.93,
                       edgecolor="#cccccc", facecolor="white",
                       ncols=1, markerscale=1.1)
    for text in legend.get_texts():
        text.set_color(_DARK_EARTH)

    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=200, bbox_inches="tight")
    print(f"\nSaved: {args.out}")


if __name__ == "__main__":
    main()
