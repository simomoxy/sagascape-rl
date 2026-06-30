"""Bernoulli-per-cell posterior over the seven stationary weight vectors.

For each (config, seed): load harvest density maps (last TAIL episodes, summed
over food/wood/clay), Gaussian-smooth (sigma = 3 px, matching the F1 dilation
tolerance), normalise to [0, 1] and mix with a base rate alpha, then compute the
Bernoulli log-likelihood against the held-out site mask. Per-config
log-likelihoods are aggregated across seeds and normalised into a posterior over
the seven weight vectors.

Companion to eval/coarse_posterior_stationary.py; produces a comparison figure
between the proper likelihood and the F1 stand-in.
"""

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
import rasterio
from scipy.ndimage import gaussian_filter

# Reuse simplex helpers + plotting from the Gibbs script.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coarse_posterior_stationary import (  # noqa: E402
    WEIGHT_VECTORS, _plot_panel, posterior_mean_w,
    _decisive_posterior, PER_SEED_CSV,
)

CONFIGS = [
    "food_only", "wood_only", "clay_only",
    "food_wood", "food_clay", "wood_clay",
    "equal",
]

RESOURCES = ("food", "wood", "clay")
TAIL = 10
SMOOTH_SIGMA = 3.0  # pixels — matches the 3-cell F₁ dilation tolerance


def _load_raster(path):
    with rasterio.open(path) as src:
        a = src.read(1).astype(np.float32)
    return np.nan_to_num(a, nan=0.0)


def _density_for_seed(seed_dir):
    """Sum-over-resource harvest density averaged across last TAIL episodes."""
    layers = []
    for resource in RESOURCES:
        files = sorted(glob.glob(
            os.path.join(seed_dir, "harvest_maps", f"ep_*_{resource}.npy")))
        if not files:
            continue
        eps = [np.load(f).astype(np.float32) for f in files[-TAIL:]]
        if eps:
            layers.append(np.mean(np.stack(eps), axis=0))
    if not layers:
        return None
    return np.sum(np.stack(layers), axis=0)


def _to_probability(harvest, alpha):
    """Smooth → max-normalise → α-mix to bound away from 0 and 1."""
    smoothed = gaussian_filter(harvest, sigma=SMOOTH_SIGMA)
    m = float(smoothed.max())
    p = smoothed / m if m > 0 else smoothed
    return alpha + (1.0 - 2.0 * alpha) * p


def _bernoulli_loglik(p, y):
    """Σ_c [y log p + (1-y) log (1-p)]; no clipping needed if α > 0."""
    return float(np.sum(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def _presence_only_loglik(p, y):
    """Categorical / presence-only log-likelihood used in species
    distribution modeling:

        log L(w) = Σ_{c: y_c = 1} log( p_c(w) / Σ_{c'} p_{c'}(w) )
                 = Σ_{c: y_c = 1} log p_c(w) − n_sites · log Σ_c p_c(w)

    Treats sites as draws from a categorical distribution over cells with
    intensity ∝ p_c(w). Does NOT penalise the policy for predicted activity
    at non-site cells — appropriate for archaeology where 'absence' is
    ambiguous (no survey vs definitively no site).
    """
    eps = 1e-12
    n_sites = float(y.sum())
    if n_sites == 0:
        return 0.0
    log_p = np.log(p + eps)
    log_p_at_sites = float(log_p[y > 0].sum())
    log_total = float(np.log(p.sum() + eps))
    return log_p_at_sites - n_sites * log_total


def _seed_dirs_for_config(e9_root, config):
    seed_bases = sorted(glob.glob(os.path.join(e9_root, "*seed*")))
    out = []
    for base in seed_bases:
        for c in sorted(glob.glob(os.path.join(base, config, "seed*"))):
            if os.path.isdir(os.path.join(c, "harvest_maps")):
                out.append(c)
    return out


def compute_loglik_per_config(e9_root, sites_binary, alpha):
    """Returns DataFrame with both Bernoulli and presence-only log-likelihoods
    per (config, seed)."""
    rows = []
    for config in CONFIGS:
        dirs = _seed_dirs_for_config(e9_root, config)
        if not dirs:
            print(f"WARN: no seed dirs for {config}", file=sys.stderr)
            continue
        for seed_dir in dirs:
            harvest = _density_for_seed(seed_dir)
            if harvest is None:
                continue
            if harvest.shape != sites_binary.shape:
                print(f"SKIP shape mismatch: {seed_dir} has {harvest.shape}, "
                      f"sites {sites_binary.shape}", file=sys.stderr)
                continue
            p = _to_probability(harvest, alpha=alpha)
            rows.append({
                "config": config,
                "seed_dir": seed_dir,
                "ll_bernoulli": _bernoulli_loglik(p, sites_binary),
                "ll_presence":  _presence_only_loglik(p, sites_binary),
            })
    return pd.DataFrame(rows)


def posterior_from_loglik(df, ll_col):
    by_config = df.groupby("config")[ll_col].agg(["mean", "std", "count"])
    by_config = by_config.reindex(CONFIGS)
    log_post = by_config["mean"].values - by_config["mean"].max()
    p = np.exp(log_post)
    p = p / p.sum()
    return by_config, p


def make_figure(p_pres, ew_pres, p_gibbs_f1, ew_gibbs_f1,
                p_gibbs_iou, ew_gibbs_iou, out_path):
    """Three-panel ternary (constant-size dots coloured by posterior mass):

        (a) Presence-only likelihood on held-out sites.
        (b) Gibbs on F1 vs held-out sites (stand-in).
        (c) Gibbs on Soft-IoU vs LAMAP at period T (alternative metric).

    Bernoulli per cell is computed for sensitivity but not shown here: it
    collapses to a single config because the absence term dominates.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.5))
    fig.patch.set_facecolor("white")

    sm0 = _plot_panel(axes[0], CONFIGS, p_pres, ew_pres,
                      "(a) Presence-only on sites")
    sm1 = _plot_panel(axes[1], CONFIGS, p_gibbs_f1, ew_gibbs_f1,
                      r"(b) Gibbs on $F_1$ vs sites")
    sm2 = _plot_panel(axes[2], CONFIGS, p_gibbs_iou, ew_gibbs_iou,
                      r"(c) Gibbs on Soft-IoU vs LAMAP")

    # Per-panel horizontal colorbars (matches fig5 style).
    for ax, sm in zip(axes, (sm0, sm1, sm2)):
        cb = fig.colorbar(sm, ax=ax, orientation="horizontal",
                          fraction=0.05, pad=0.04, shrink=0.7,
                          format="%.2f")
        cb.locator = MaxNLocator(nbins=4)
        cb.update_ticks()
        cb.ax.tick_params(labelsize=7, colors="#3D3B30")
        cb.outline.set_edgecolor("#3D3B30")
        cb.outline.set_linewidth(0.5)

    fig.tight_layout()
    fig.subplots_adjust(wspace=0.15)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--e9_root", default="results/stationary")
    pa.add_argument("--sites",
                    default="data/sagalassos/labels_env/achaemenid_hellenistic_labels_env.tif")
    pa.add_argument("--out", default="figures/fig_bernoulli_posterior.pdf")
    pa.add_argument("--alpha", type=float, default=0.01,
                    help="Base rate to bound predicted probabilities away from 0 and 1")
    pa.add_argument("--no_figure", action="store_true")
    args = pa.parse_args()

    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    e9_root = args.e9_root if os.path.isabs(args.e9_root) else os.path.join(repo, args.e9_root)
    sites_path = args.sites if os.path.isabs(args.sites) else os.path.join(repo, args.sites)

    if not os.path.isdir(e9_root):
        print(f"ERROR: e9 root not found: {e9_root}", file=sys.stderr)
        sys.exit(1)
    if not os.path.isfile(sites_path):
        print(f"ERROR: sites file not found: {sites_path}", file=sys.stderr)
        sys.exit(1)

    print(f"Reading sites: {sites_path}")
    sites = _load_raster(sites_path)
    sites_binary = (sites > 0).astype(np.float32)
    n_sites = int(sites_binary.sum())
    site_rate = float(sites_binary.sum() / sites_binary.size)
    print(f"  shape: {sites_binary.shape}, n_site_cells: {n_sites}, "
          f"rate: {site_rate * 100:.4f}% of grid")

    print(f"\nReading harvest maps from: {e9_root}")
    df = compute_loglik_per_config(e9_root, sites_binary, alpha=args.alpha)
    print(f"  loaded (config, seed) rows: {len(df)}")

    # Bernoulli posterior (naive — absences dominate)
    by_b, p_bern = posterior_from_loglik(df, "ll_bernoulli")
    ew_bern = posterior_mean_w(pd.Series(p_bern, index=CONFIGS), WEIGHT_VECTORS)

    # Presence-only posterior (species-distribution-modeling standard)
    by_p, p_pres = posterior_from_loglik(df, "ll_presence")
    ew_pres = posterior_mean_w(pd.Series(p_pres, index=CONFIGS), WEIGHT_VECTORS)

    def _print_block(name, by_config, posterior, e_w, ll_col):
        print(f"\n══ {name} posterior (α = {args.alpha}) ═══════════════════════")
        print(f"  {'config':<10} {'mean log-lik':>14} {'std':>10} {'n':>3} {'posterior':>10}")
        for cfg, prob in zip(CONFIGS, posterior):
            row = by_config.loc[cfg]
            std_str = f"{row['std']:>10.1f}" if not pd.isna(row['std']) else f"{'n/a':>10}"
            print(f"  {cfg:<10} {row['mean']:>14.1f} {std_str} "
                  f"{int(row['count']):>3} {prob:>10.4f}")
        ess = 1.0 / float((posterior ** 2).sum())
        print(f"  MAP: {CONFIGS[int(np.argmax(posterior))]} (mass = {posterior.max():.3f})  "
              f"E[w] = ({e_w[0]:.3f}, {e_w[1]:.3f}, {e_w[2]:.3f})  ESS = {ess:.2f}/7")

    _print_block("Bernoulli per cell (naive)", by_b, p_bern, ew_bern, "ll_bernoulli")
    _print_block("Presence-only (species-distribution standard)",
                 by_p, p_pres, ew_pres, "ll_presence")

    # Gibbs comparison: F₁ vs sites AND Soft-IoU vs LAMAP at period T
    csv_path = os.path.join(repo, PER_SEED_CSV)
    p_gibbs_f1 = ew_gibbs_f1 = None
    p_gibbs_iou = ew_gibbs_iou = None
    if os.path.isfile(csv_path):
        _, p_gibbs_f1, ew_gibbs_f1, _ = _decisive_posterior(csv_path, "f1")
        _, p_gibbs_iou, ew_gibbs_iou, _ = _decisive_posterior(csv_path, "soft_iou")
        for label, p, ew in (
            ("Gibbs on F₁ (stand-in, sites)", p_gibbs_f1, ew_gibbs_f1),
            ("Gibbs on Soft-IoU (alternative metric, LAMAP T)", p_gibbs_iou, ew_gibbs_iou),
        ):
            print(f"\n══ {label} ════════════════════════")
            print(f"  {'config':<10} {'posterior':>10}")
            for cfg, prob in zip(CONFIGS, p):
                print(f"  {cfg:<10} {prob:>10.4f}")
            ess = 1.0 / float((p ** 2).sum())
            print(f"  MAP: {CONFIGS[int(np.argmax(p))]} (mass = {p.max():.3f})  "
                  f"E[w] = ({ew[0]:.3f}, {ew[1]:.3f}, {ew[2]:.3f})  "
                  f"ESS = {ess:.2f}/7")

    if not args.no_figure and p_gibbs_f1 is not None and p_gibbs_iou is not None:
        out = args.out if os.path.isabs(args.out) else os.path.join(repo, args.out)
        make_figure(p_pres, ew_pres, p_gibbs_f1, ew_gibbs_f1,
                    p_gibbs_iou, ew_gibbs_iou, out)


if __name__ == "__main__":
    main()
