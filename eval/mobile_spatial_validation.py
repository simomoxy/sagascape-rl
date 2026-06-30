"""Mobile spatial validation per weight condition.

For each mobile weight condition, averages per-resource harvest density across
the last TAIL training episodes and the seeds, then computes:

  F1 against held-out Achaemenid-Hellenistic site labels (env-aligned,
     dilated by --site_buffer cells to allow positional tolerance).
  Soft-IoU against the iron-age-archaic LAMAP surface.

Both metrics use the union-of-resources harvest map (food + wood + clay)
normalised to [0, 1].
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
    "food_high", "wood_high", "clay_high",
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
    """Mean harvest density across resources, last `tail` episodes."""
    layers = []
    for resource in RESOURCES:
        files = sorted(glob.glob(
            os.path.join(seed_dir, "harvest_maps", f"ep_*_{resource}.npy")))
        if not files:
            continue
        eps = []
        for f in files[-tail:]:
            arr = np.load(f).astype(np.float32)
            eps.append(arr)
        if eps:
            layers.append(np.mean(np.stack(eps), axis=0))
    if not layers:
        return None
    return np.sum(np.stack(layers), axis=0)


def _soft_iou(pred, target):
    inter = float(np.minimum(pred, target).sum())
    union = float(np.maximum(pred, target).sum())
    return inter / union if union > 0 else 0.0


def _f1(pred_norm, sites_binary):
    """Continuous-vs-binary F1: pred_norm in [0, 1] interpreted as soft prediction."""
    tp = float(np.minimum(pred_norm, sites_binary).sum())
    fp = float(pred_norm.sum() - tp)
    fn = float(sites_binary.sum() - tp)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0


def _normalise(a):
    m = a.max()
    return a / m if m > 0 else a


def _compute_for_config(e7_root, config, sites_dilated, lamap, tail):
    seed_dirs = sorted(glob.glob(os.path.join(e7_root, config, "seed*")))
    rows = []
    for sd in seed_dirs:
        seed = _seed_int(sd)
        density = _density_for_seed(sd, tail)
        if density is None:
            continue
        density = _normalise(density)
        rows.append({
            "config":   config,
            "seed":     seed,
            "f1":       _f1(density, sites_dilated),
            "soft_iou": _soft_iou(density, lamap),
        })
    return rows


def _summarise(df):
    out = []
    for c in CONFIGS:
        sub = df[df.config == c]
        if sub.empty:
            continue
        out.append({
            "config":       c,
            "n":            len(sub),
            "f1_mean":      float(sub.f1.mean()),
            "f1_std":       float(sub.f1.std(ddof=1)) if len(sub) > 1 else 0.0,
            "iou_mean":     float(sub.soft_iou.mean()),
            "iou_std":      float(sub.soft_iou.std(ddof=1)) if len(sub) > 1 else 0.0,
        })
    return pd.DataFrame(out)


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--e7_root", required=True)
    pa.add_argument("--sites",   required=True)
    pa.add_argument("--lamap",   required=True)
    pa.add_argument("--out",     default="figures/mobile_spatial.csv")
    pa.add_argument("--tail",    type=int, default=TAIL)
    pa.add_argument("--site_buffer", type=int, default=3,
                    help="Dilation radius (cells) applied to site labels for F1 tolerance")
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
        rows = _compute_for_config(args.e7_root, config, sites_dilated, lamap, args.tail)
        if rows:
            all_rows.extend(rows)
        else:
            print(f"  no data: {config}")

    if not all_rows:
        print("No data found.")
        return

    df = pd.DataFrame(all_rows)
    summary = _summarise(df)

    print(f"\n{'config':<12} {'n':>2} {'F1 mean':>9} {'F1 std':>8} "
          f"{'IoU mean':>9} {'IoU std':>8}")
    for _, r in summary.iterrows():
        print(f"  {r['config']:<10} {int(r['n']):>2} "
              f"{r['f1_mean']:>9.4f} {r['f1_std']:>8.4f} "
              f"{r['iou_mean']:>9.4f} {r['iou_std']:>8.4f}")

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
        summary.to_csv(args.out, index=False)
        df.to_csv(args.out.replace(".csv", "_per_seed.csv"), index=False)
        print(f"\n  written: {args.out}")
        print(f"  per-seed: {args.out.replace('.csv', '_per_seed.csv')}")


if __name__ == "__main__":
    main()
