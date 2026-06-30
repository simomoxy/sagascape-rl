"""Per-run and batch harvest-density extractor.

Collapses each run's per-episode harvest_maps/ep_*.npy files into a single
mean-of-last-N-episodes density (combined across resources) plus optional
per-resource splits. Saves alongside training_log.csv as:

    <run_dir>/harvest_density.npy           # (H, W) combined activity
    <run_dir>/harvest_density_food.npy      # (H, W) food only
    <run_dir>/harvest_density_wood.npy      # (H, W) wood only
    <run_dir>/harvest_density_clay.npy      # (H, W) clay only
    <run_dir>/density_summary.json          # n_eps_used, max, range, ...

After extraction the per-episode raw NPYs can be deleted safely; downstream
analyses only consume the aggregated densities.

Handles two filename conventions:
    - ep_NNNNN_<resource>.npy
    - ep_NNNNN_w<food>_<wood>_<clay>_<resource>.npy
"""
import argparse
import json
from pathlib import Path

import numpy as np


RESOURCES = ("food", "wood", "clay")


def parse_run_filename(stem: str):
    """Return (ep_idx, resource) for a harvest_maps filename, or None.

    Discrete: ep_00042_food
    CN:       ep_00042_w033_033_034_food
    """
    parts = stem.split("_")
    if len(parts) < 3 or parts[0] != "ep":
        return None
    try:
        ep_idx = int(parts[1])
    except ValueError:
        return None
    resource = parts[-1]
    if resource not in RESOURCES:
        return None
    return ep_idx, resource


def aggregate_run(run_dir: Path, last_n: int = 20):
    """Walk run_dir/harvest_maps/ and aggregate last_n episodes.

    Returns dict with keys 'combined', 'per_res' (dict), 'n_episodes_used',
    'episode_range'. Returns None if no harvest_maps directory found.
    """
    hm_dir = run_dir / "harvest_maps"
    if not hm_dir.is_dir():
        return None

    # Group files by episode index
    by_ep = {}
    for p in hm_dir.glob("ep_*.npy"):
        parsed = parse_run_filename(p.stem)
        if parsed is None:
            continue
        ep_idx, resource = parsed
        by_ep.setdefault(ep_idx, []).append((resource, p))

    if not by_ep:
        return None

    selected = sorted(by_ep.keys())[-last_n:]

    per_res = {r: None for r in RESOURCES}
    res_counts = {r: 0 for r in RESOURCES}
    for ep in selected:
        for resource, p in by_ep[ep]:
            arr = np.load(p).astype(np.float32)
            per_res[resource] = arr if per_res[resource] is None else per_res[resource] + arr
            res_counts[resource] += 1

    for r in RESOURCES:
        if per_res[r] is not None and res_counts[r] > 0:
            per_res[r] = per_res[r] / res_counts[r]

    contributors = [v for v in per_res.values() if v is not None]
    combined = sum(contributors) if contributors else None

    return {
        "combined": combined,
        "per_res": per_res,
        "n_episodes_used": len(selected),
        "episode_range": (int(min(selected)), int(max(selected))),
        "res_counts": res_counts,
    }


def write_aggregate(run_dir: Path, agg, write_per_resource=True):
    out_combined = run_dir / "harvest_density.npy"
    np.save(out_combined, agg["combined"].astype(np.float32))
    if write_per_resource:
        for r in RESOURCES:
            if agg["per_res"][r] is not None:
                np.save(run_dir / f"harvest_density_{r}.npy",
                        agg["per_res"][r].astype(np.float32))
    summary = {
        "n_episodes_used": agg["n_episodes_used"],
        "episode_range":   agg["episode_range"],
        "res_counts":      agg["res_counts"],
        "max_combined":    float(agg["combined"].max()),
        "max_per_res": {
            r: float(v.max()) for r, v in agg["per_res"].items() if v is not None
        },
        "shape": list(agg["combined"].shape),
    }
    with open(run_dir / "density_summary.json", "w") as f:
        json.dump(summary, f, indent=2)


def process_one(run_dir: Path, last_n: int, overwrite: bool, write_per_resource: bool) -> str:
    target = run_dir / "harvest_density.npy"
    if target.exists() and not overwrite:
        return f"SKIP (exists): {run_dir.name}"
    agg = aggregate_run(run_dir, last_n=last_n)
    if agg is None:
        return f"SKIP (no harvest_maps): {run_dir.name}"
    write_aggregate(run_dir, agg, write_per_resource=write_per_resource)
    sz_mb = target.stat().st_size / 1e6
    return f"  OK: {run_dir.name}  density {agg['combined'].shape}  ({sz_mb:.1f} MB)"


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run_dir", type=Path,
                   help="Process a single run directory")
    g.add_argument("--results_root", type=Path,
                   help="Walk results_root/<campaign>/<run>/ across all campaigns")
    ap.add_argument("--campaigns", nargs="+",
                    default=[],
                    help="Campaign subdirs to walk under results_root")
    ap.add_argument("--last_n", type=int, default=20,
                    help="Aggregate over the last N training episodes")
    ap.add_argument("--overwrite", action="store_true",
                    help="Regenerate even if harvest_density.npy already exists")
    ap.add_argument("--no_per_resource", action="store_true",
                    help="Skip per-resource splits to halve disk usage")
    args = ap.parse_args()

    write_per_res = not args.no_per_resource

    if args.run_dir is not None:
        msg = process_one(args.run_dir, args.last_n, args.overwrite, write_per_res)
        print(msg)
        return

    n_ok = n_skip = 0
    for campaign in args.campaigns:
        camp_dir = args.results_root / campaign
        if not camp_dir.is_dir():
            print(f"SKIP (missing): {camp_dir}")
            continue
        run_dirs = sorted(p for p in camp_dir.iterdir() if p.is_dir())
        print(f"=== {campaign}: {len(run_dirs)} runs ===")
        for run_dir in run_dirs:
            msg = process_one(run_dir, args.last_n, args.overwrite, write_per_res)
            print(msg)
            if msg.startswith("  OK"):
                n_ok += 1
            else:
                n_skip += 1

    print(f"\nDone. {n_ok} written, {n_skip} skipped.")


if __name__ == "__main__":
    main()
