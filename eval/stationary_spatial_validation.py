"""Stationary spatial validation per weight vector.

For each stationary weight vector, averages per-resource harvest density across
the last TAIL training episodes and the seeds, then computes:

  F1 against held-out Achaemenid-Hellenistic site labels (env-aligned,
     dilated by --site_buffer cells to allow positional tolerance).
  Soft-IoU against the iron-age-archaic LAMAP surface.
  Optionally, binarised IoU at additional thresholds (--iou_thresholds) for
     sensitivity analysis.

Writes a summary CSV (one row per weight vector, mean +/- std across seeds) and
a per-seed CSV for downstream Pareto-quality analysis.
"""

import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
import rasterio
from scipy.ndimage import binary_dilation


CONFIGS = [
    "food_only", "wood_only", "clay_only",
    "food_wood", "food_clay", "wood_clay",
    "equal",
]

RESOURCES = ("food", "wood", "clay")
TAIL = 10


def _seed_int(path):
    m = re.search(r"seed(\d+)", path)
    return int(m.group(1)) if m else None


def _load_raster(path):
    with rasterio.open(path) as src:
        a = src.read(1).astype(np.float32)
    return np.nan_to_num(a, nan=0.0)


def _density_for_seed(seed_dir, tail):
    layers = []
    for resource in RESOURCES:
        files = sorted(glob.glob(
            os.path.join(seed_dir, "harvest_maps", f"ep_*_{resource}.npy")))
        if not files:
            continue
        eps = [np.load(f).astype(np.float32) for f in files[-tail:]]
        if eps:
            layers.append(np.mean(np.stack(eps), axis=0))
    if not layers:
        return None
    return np.sum(np.stack(layers), axis=0)


def _soft_iou(pred, target):
    inter = float(np.minimum(pred, target).sum())
    union = float(np.maximum(pred, target).sum())
    return inter / union if union > 0 else 0.0


def _binarised_iou(pred, target, threshold):
    """IoU after binarising both surfaces at `threshold` (in [0,1]).

    Standard hard IoU on the resulting masks.
    """
    p = (pred >= threshold).astype(np.float32)
    t = (target >= threshold).astype(np.float32)
    inter = float((p * t).sum())
    union = float(np.maximum(p, t).sum())
    return inter / union if union > 0 else 0.0


def _f1(pred_norm, sites_binary):
    tp = float(np.minimum(pred_norm, sites_binary).sum())
    fp = float(pred_norm.sum() - tp)
    fn = float(sites_binary.sum() - tp)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0


def _normalise(a):
    m = a.max()
    return a / m if m > 0 else a


def _seed_dirs_for_config(e9_root, config):
    """Walk results/stationary/*seed*/<config>/seed*/training_log.csv."""
    seed_bases = sorted(glob.glob(os.path.join(e9_root, "*seed*")))
    out = []
    for base in seed_bases:
        candidates = sorted(glob.glob(os.path.join(base, config, "seed*")))
        for c in candidates:
            if os.path.isfile(os.path.join(c, "training_log.csv")):
                out.append(c)
    return out


def _compute_for_config(e9_root, config, sites_dilated, lamap, tail, iou_thresholds):
    seed_dirs = _seed_dirs_for_config(e9_root, config)
    rows = []
    for sd in seed_dirs:
        seed = _seed_int(sd)
        density = _density_for_seed(sd, tail)
        if density is None:
            continue
        density = _normalise(density)
        row = {
            "config":   config,
            "seed":     seed,
            "f1":       _f1(density, sites_dilated),
            "soft_iou": _soft_iou(density, lamap),
        }
        for thr in iou_thresholds:
            row[f"iou_at_{thr:.1f}"] = _binarised_iou(density, lamap, thr)
        rows.append(row)
    return rows


def _summarise(df, iou_thresholds):
    out = []
    for c in CONFIGS:
        sub = df[df.config == c]
        if sub.empty:
            continue
        rec = {
            "config":   c,
            "n":        len(sub),
            "f1_mean":  float(sub.f1.mean()),
            "f1_std":   float(sub.f1.std(ddof=1)) if len(sub) > 1 else 0.0,
            "iou_mean": float(sub.soft_iou.mean()),
            "iou_std":  float(sub.soft_iou.std(ddof=1)) if len(sub) > 1 else 0.0,
        }
        for thr in iou_thresholds:
            col = f"iou_at_{thr:.1f}"
            rec[f"{col}_mean"] = float(sub[col].mean())
            rec[f"{col}_std"]  = float(sub[col].std(ddof=1)) if len(sub) > 1 else 0.0
        out.append(rec)
    return pd.DataFrame(out)


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--e9_root", required=True,
                    help="Stationary sweep root containing *seed*/")
    pa.add_argument("--sites",   required=True)
    pa.add_argument("--lamap",   required=True)
    pa.add_argument("--out",     default="figures/stationary_spatial.csv")
    pa.add_argument("--tail",    type=int, default=TAIL)
    pa.add_argument("--site_buffer", type=int, default=3)
    pa.add_argument("--iou_thresholds", type=float, nargs="*",
                    default=[0.3, 0.4, 0.5])
    args = pa.parse_args()

    sites_raw = _load_raster(args.sites)
    sites_binary = (sites_raw > 0).astype(np.float32)
    if args.site_buffer > 0:
        struct = np.ones((2 * args.site_buffer + 1, 2 * args.site_buffer + 1), bool)
        sites_dilated = binary_dilation(sites_binary > 0, structure=struct).astype(np.float32)
    else:
        sites_dilated = sites_binary
    print(f"sites: raw nonzero={int(sites_binary.sum())}, "
          f"dilated (r={args.site_buffer}) nonzero={int(sites_dilated.sum())}, "
          f"shape={sites_binary.shape}")

    lamap = _load_raster(args.lamap)
    if lamap.shape != sites_binary.shape:
        raise ValueError(f"shape mismatch: lamap {lamap.shape} vs sites {sites_binary.shape}")
    lamap = _normalise(lamap)

    all_rows = []
    for config in CONFIGS:
        rows = _compute_for_config(args.e9_root, config, sites_dilated, lamap,
                                   args.tail, args.iou_thresholds)
        if rows:
            all_rows.extend(rows)
        else:
            print(f"  no data: {config}")

    if not all_rows:
        print("No data found.")
        return

    df = pd.DataFrame(all_rows)
    summary = _summarise(df, args.iou_thresholds)

    print(f"\n{'config':<12} {'n':>2} {'F1 mean':>9} {'F1 std':>8} "
          f"{'IoU mean':>9} {'IoU std':>8}")
    for _, r in summary.iterrows():
        print(f"  {r['config']:<10} {int(r['n']):>2} "
              f"{r['f1_mean']:>9.4f} {r['f1_std']:>8.4f} "
              f"{r['iou_mean']:>9.4f} {r['iou_std']:>8.4f}")

    if args.iou_thresholds:
        print("\nBinarised IoU sensitivity (mean across seeds)")
        header = "config".ljust(12) + " ".join(
            f"thr={thr:.1f}".rjust(9) for thr in args.iou_thresholds)
        print(header)
        for _, r in summary.iterrows():
            line = f"  {r['config']:<10} "
            line += " ".join(
                f"{r[f'iou_at_{thr:.1f}_mean']:>7.4f}" for thr in args.iou_thresholds)
            print(line)

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
        summary.to_csv(args.out, index=False)
        df.to_csv(args.out.replace(".csv", "_per_seed.csv"), index=False)
        print(f"\n  written: {args.out}")
        print(f"  per-seed: {args.out.replace('.csv', '_per_seed.csv')}")


if __name__ == "__main__":
    main()
