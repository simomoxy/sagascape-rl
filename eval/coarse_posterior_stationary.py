"""Coarse posterior over the weight vector w from the seven grid points.

Reads per-seed F1 and Soft-IoU values from the stationary spatial per-seed CSV,
turns them into a posterior over the seven weight vectors via tempered
likelihoods, prints summary tables, and renders a ternary-simplex figure.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# Brand palette (matches paper figs).
_TEAL       = "#2A5D5B"
_RUST       = "#A3472A"
_PARCHMENT  = "#F5F0E6"
_SAND       = "#D4B896"
_TERRACOTTA = "#C97B63"
_DARK_EARTH = "#3D3B30"
_OLIVE      = "#7C6A0A"

CMAP_POST = LinearSegmentedColormap.from_list(
    "brand_post", [_PARCHMENT, _SAND, _TERRACOTTA, _DARK_EARTH])

# Ternary simplex vertices: food (left), wood (right), clay (top).
V_FOOD = np.array([0.0, 0.0])
V_WOOD = np.array([1.0, 0.0])
V_CLAY = np.array([0.5, np.sqrt(3) / 2])

WEIGHT_VECTORS = {
    "food_only": (1.0, 0.0, 0.0),
    "wood_only": (0.0, 1.0, 0.0),
    "clay_only": (0.0, 0.0, 1.0),
    "food_wood": (0.5, 0.5, 0.0),
    "food_clay": (0.5, 0.0, 0.5),
    "wood_clay": (0.0, 0.5, 0.5),
    "equal":     (1/3, 1/3, 1/3),
}

PER_SEED_CSV = "figures/stationary_spatial_per_seed.csv"


def aggregate(csv_path, metric):
    df = pd.read_csv(csv_path)
    g = df.groupby("config")[metric].agg(["mean", "std"])
    return g.reindex(list(WEIGHT_VECTORS.keys()))


def posterior(metric_means, beta, sign=+1):
    """L(w) ∝ exp(sign · β · m(w)); normalise. sign=-1 if smaller m is better."""
    log_l = sign * beta * metric_means.values
    log_l -= log_l.max()
    l = np.exp(log_l)
    return l / l.sum()


def posterior_mean_w(post_series, weights):
    w_arr = np.array([weights[c] for c in post_series.index])
    return (post_series.values[:, None] * w_arr).sum(axis=0)


def report_metric(name, csv_path, metric_col, sign=+1):
    g = aggregate(csv_path, metric_col)
    sigma_within = float(g["std"].median())
    sigma_between = float(g["mean"].std(ddof=1))
    rng = float(g["mean"].max() - g["mean"].min())

    print(f"\n══ {name} ({metric_col}) ════════════════════════════════════════")
    print(f"  per-config mean ± seed-std (n=5):")
    for cfg in g.index:
        print(f"    {cfg:<10} {g.loc[cfg, 'mean']:.5f} ± {g.loc[cfg, 'std']:.5f}")
    print(f"  σ_within   (median seed-std):       {sigma_within:.5f}")
    print(f"  σ_between  (std across configs):    {sigma_between:.5f}")
    print(f"  range      (max - min):             {rng:.5f}")
    print(f"  separability (range / σ_within):    {rng / sigma_within:.1f}σ")

    betas = {
        "β = 0  (uniform sanity)":    0.0,
        "β = 2 / range  (moderate)":  2.0 / rng if rng > 0 else 0.0,
        "β = 1 / σ_within  (decisive)": 1.0 / sigma_within if sigma_within > 0 else 0.0,
    }

    posts = {label: posterior(g["mean"], beta, sign=sign) for label, beta in betas.items()}

    print("\n  Posterior mass per weight vector:")
    header = f"    {'config':<10}" + "".join(f"  {l:>26}" for l in betas)
    print(header)
    for i, cfg in enumerate(g.index):
        cells = "".join(f"  {posts[label][i]:>26.4f}" for label in betas)
        print(f"    {cfg:<10}{cells}")

    print("\n  Posterior summary:")
    g_idx = g.index
    for label in betas:
        p = posts[label]
        argmax = g_idx[int(np.argmax(p))]
        wm = posterior_mean_w(pd.Series(p, index=g_idx), WEIGHT_VECTORS)
        # Effective sample size (Kish): 1 / sum p_i² ; max=7 (uniform), min=1 (atom)
        ess = 1.0 / float((p ** 2).sum())
        print(f"    {label:<28}  argmax={argmax:<10}  "
              f"E[w]=({wm[0]:.2f},{wm[1]:.2f},{wm[2]:.2f})  ESS={ess:.2f}/7")

    return g, posts, betas


def bary_to_cart(w):
    """Barycentric (food, wood, clay) → cartesian (x, y) on the simplex."""
    return w[0] * V_FOOD + w[1] * V_WOOD + w[2] * V_CLAY


def _draw_simplex(ax):
    """Draw the ternary simplex frame (matches the simplex-panels figure)."""
    triangle = np.vstack([V_FOOD, V_WOOD, V_CLAY, V_FOOD])
    ax.plot(triangle[:, 0], triangle[:, 1],
            color=_DARK_EARTH, linewidth=0.8, zorder=2)
    # Vertex labels (lowercase, bold) with extra spacing.
    ax.text(*V_FOOD - np.array([0.10, 0.07]), "food",
            ha="right", va="top", fontsize=9,
            color=_DARK_EARTH, fontweight="bold")
    ax.text(*V_WOOD + np.array([0.10, -0.07]), "wood",
            ha="left", va="top", fontsize=9,
            color=_DARK_EARTH, fontweight="bold")
    ax.text(*V_CLAY + np.array([0.0, 0.08]), "clay",
            ha="center", va="bottom", fontsize=9,
            color=_DARK_EARTH, fontweight="bold")
    # Dotted grid lines at 1/3 and 2/3 parallel to each side.
    for t in (1.0 / 3, 2.0 / 3):
        for a, b in (
            ((1 - t) * V_WOOD + t * V_FOOD, (1 - t) * V_CLAY + t * V_FOOD),
            ((1 - t) * V_FOOD + t * V_WOOD, (1 - t) * V_CLAY + t * V_WOOD),
            ((1 - t) * V_FOOD + t * V_CLAY, (1 - t) * V_WOOD + t * V_CLAY),
        ):
            ax.plot([a[0], b[0]], [a[1], b[1]],
                    color="#cccccc", linewidth=0.4, linestyle=":", zorder=1)
    ax.set_xlim(-0.22, 1.22)
    ax.set_ylim(-0.18, 1.06)
    ax.set_aspect("equal")
    ax.axis("off")


def _plot_panel(ax, configs, post, e_w, title, vmax=None):
    """Constant-size dots coloured by posterior mass; mean = '+' marker.

    Returns the ScalarMappable so the caller can attach a colorbar.
    Matches the visual conventions of stationary_simplex_panels.py.
    """
    from matplotlib.colors import Normalize
    from matplotlib import cm

    _draw_simplex(ax)

    if vmax is None:
        vmax = max(post) if max(post) > 0 else 1.0
    norm = Normalize(vmin=0.0, vmax=vmax)

    # Constant-size dots; colour encodes posterior mass.
    for cfg, p in zip(configs, post):
        x, y = bary_to_cart(WEIGHT_VECTORS[cfg])
        ax.scatter(x, y, s=170,
                   c=[p], cmap=CMAP_POST, norm=norm,
                   edgecolors=_DARK_EARTH, linewidths=0.6, zorder=4)

    ax.set_title(title, fontsize=9, color=_DARK_EARTH)
    return cm.ScalarMappable(norm=norm, cmap=CMAP_POST)


def _decisive_posterior(csv, metric):
    g = aggregate(csv, metric)
    sigma = float(g["std"].median())
    p = posterior(g["mean"], 1.0 / sigma if sigma > 0 else 0.0)
    e_w = posterior_mean_w(pd.Series(p, index=g.index), WEIGHT_VECTORS)
    return list(g.index), p, e_w, sigma


def make_figure(csv, out_path):
    cfgs_f1, p_f1, ew_f1, s_f1 = _decisive_posterior(csv, "f1")
    cfgs_iou, p_iou, ew_iou, s_iou = _decisive_posterior(csv, "soft_iou")

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.4))
    fig.patch.set_facecolor("white")

    _plot_panel(axes[0], cfgs_f1, p_f1, ew_f1,
                r"(a) Posterior under $F_1$ vs held-out sites")
    _plot_panel(axes[1], cfgs_iou, p_iou, ew_iou,
                r"(b) Posterior under Soft-IoU vs LAMAP ($T$)")

    # Caption strip below: explains bubble size, abbreviations, ×, and means.
    legend_txt = (
        "Bubble area & shading = posterior mass.  "
        r"$\bf{\times}$ = posterior mean $\mathbb{E}[w]$.  "
        "Codes: F=food, W=wood, C=clay; FW/FC/WC=2-mix; EQ=equal."
    )
    means_txt = (
        rf"(a) $\mathbb{{E}}[w]$=({ew_f1[0]:.2f},{ew_f1[1]:.2f},{ew_f1[2]:.2f})  "
        rf"|  (b) $\mathbb{{E}}[w]$=({ew_iou[0]:.2f},{ew_iou[1]:.2f},{ew_iou[2]:.2f})"
    )
    fig.text(0.5, 0.06, legend_txt, ha="center", va="top",
             fontsize=7.0, color=_DARK_EARTH)
    fig.text(0.5, 0.01, means_txt, ha="center", va="top",
             fontsize=7.0, color=_RUST)

    fig.tight_layout(rect=(0.0, 0.10, 1.0, 1.0))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}  (σ_within F₁={s_f1:.5f}, σ_within IoU={s_iou:.5f})")


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--out", default="figures/fig_coarse_posterior.pdf",
                    help="Path for ternary posterior figure (PDF)")
    pa.add_argument("--no_figure", action="store_true",
                    help="Skip figure rendering, only print tables")
    args = pa.parse_args()

    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    csv = os.path.join(repo, PER_SEED_CSV)
    if not os.path.isfile(csv):
        print(f"ERROR: per-seed CSV not found at {csv}", file=sys.stderr)
        sys.exit(1)

    print(f"Reading: {csv}")

    report_metric("F₁ vs held-out sites (DIRECT)", csv, "f1", sign=+1)
    report_metric("Soft-IoU vs LAMAP (T) (INDIRECT)", csv, "soft_iou", sign=+1)

    print("\nNotes:")
    print("  • DIRECT = the data $\\mathcal{D}$ in $p(w|\\mathcal{D})$ is real archaeology.")
    print("  • INDIRECT = the 'data' is another model's prediction (LAMAP).")
    print("  • β=0: uniform — sanity check, should give 1/7 ≈ 0.143 each.")
    print("  • β=2/range: moderate evidence — best-vs-worst gets a likelihood ratio of e² ≈ 7.4.")
    print("  • β=1/σ_within: decisive — uses seed-noise as the natural temperature scale.")
    print("  • ESS = effective # configs supported. ESS≈7 → flat; ESS≈1 → collapsed onto one.")

    if not args.no_figure:
        out = args.out
        if not os.path.isabs(out):
            out = os.path.join(repo, out)
        make_figure(csv, out)


if __name__ == "__main__":
    main()
