"""Stationary resource Pareto front across weight-sweep policies.

Plots the weight-sweep policies (food vs wood vs clay viability) with optional
rule-based and equal-weight PPO baselines. Also computes Pareto-front quality
metrics (3D hypervolume, mean +/- std across seeds) and pairwise Mann-Whitney U
significance tests on per-seed mean reward with Bonferroni correction; metrics
are printed and saved to a CSV alongside the figure.
"""

import argparse
import glob
import os
import re

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import pandas as pd
from scipy.stats import mannwhitneyu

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

# One colour per weight vector (semantic: red=food, green=wood, brown=clay,
# blends for pairs). Marker shape encodes phase (circle = Stationary, square = Mobile).
WEIGHT_COLORS = {
    "food_only": _PERSIMMON,
    "wood_only": _OLIVE,
    "clay_only": _RUST,
    "food_wood": _ORANGE,
    "food_clay": _TAN,
    "wood_clay": _OG,
    "equal":     _TEAL,
    "food_high": _PERSIMMON,
    "wood_high": _OLIVE,
    "clay_high": _RUST,
}

WEIGHT_LABELS = {
    "food_only": "(1, 0, 0)",
    "wood_only": "(0, 1, 0)",
    "clay_only": "(0, 0, 1)",
    "food_wood": "(1/2, 1/2, 0)",
    "food_clay": "(1/2, 0, 1/2)",
    "wood_clay": "(0, 1/2, 1/2)",
    "equal":     "(1/3, 1/3, 1/3)",
    "food_high": "(0.8, 0.1, 0.1)",
    "wood_high": "(0.1, 0.8, 0.1)",
    "clay_high": "(0.1, 0.1, 0.8)",
}

# Phase -> marker shape.
PHASE_MARKERS = {
    "Stationary": "o",
    "Mobile": "s",
}

E9_CONFIGS = {
    "food_only":  (1.00, 0.00, 0.00),
    "wood_only":  (0.00, 1.00, 0.00),
    "clay_only":  (0.00, 0.00, 1.00),
    "food_wood":  (0.50, 0.50, 0.00),
    "food_clay":  (0.50, 0.00, 0.50),
    "wood_clay":  (0.00, 0.50, 0.50),
    "equal":      (1/3,  1/3,  1/3),
}

# Mobile sweep adds *_high variants and (initially) drops wood_clay.
E7_CONFIGS = {
    "food_only":  (1.00, 0.00, 0.00),
    "wood_only":  (0.00, 1.00, 0.00),
    "clay_only":  (0.00, 0.00, 1.00),
    "food_wood":  (0.50, 0.50, 0.00),
    "food_clay":  (0.50, 0.00, 0.50),
    "wood_clay":  (0.00, 0.50, 0.50),
    "equal":      (0.33, 0.33, 0.34),
    "food_high":  (0.80, 0.10, 0.10),
    "wood_high":  (0.10, 0.80, 0.10),
    "clay_high":  (0.10, 0.10, 0.80),
}

# Three projections of the 3-objective space (food/wood/clay viability).
PROJECTIONS = [
    ("food", "wood", "Food viability", "Wood viability"),
    ("food", "clay", "Food viability", "Clay viability"),
    ("wood", "clay", "Wood viability", "Clay viability"),
]

TAIL = 10


def _load_log(path):
    if not os.path.isfile(path):
        return None
    df = pd.read_csv(path)
    if not pd.api.types.is_numeric_dtype(df["mean_reward"]):
        df = pd.read_csv(path, skiprows=[1])
    return df


def viability_from_dir(result_dir):
    log = _load_log(os.path.join(result_dir, "training_log.csv"))
    if log is None or log.empty:
        return None
    tail = log.tail(TAIL)
    return {
        "food": float(tail["food_viability"].mean()),
        "wood": float(tail["wood_viability"].mean()),
        "clay": float(tail["clay_viability"].mean()),
        "mean": float(tail["mean_reward"].mean()),
    }


def mean_viability_across_seeds(seed_dirs):
    records = [viability_from_dir(d) for d in seed_dirs]
    records = [r for r in records if r is not None]
    if not records:
        return None
    keys = ("food", "wood", "clay", "mean")
    return {k: float(np.mean([r[k] for r in records])) for k in keys}


# Per-seed loader (for hypervolume + significance tests)
_SEED_RE = re.compile(r"seed(\d+)")


def _seed_from_path(path):
    m = _SEED_RE.search(os.path.basename(path.rstrip("/"))) or _SEED_RE.search(path)
    return int(m.group(1)) if m else None


def per_seed_records(e9_bases, configs):
    """Return dict[config][seed_int] -> {food, wood, clay, mean}.

    Walks each E9 seed-base directory, finds training_log.csv under each config.
    """
    out = {c: {} for c in configs}
    for base in e9_bases:
        seed = _seed_from_path(base)
        if seed is None:
            continue
        for config in configs:
            csvs = sorted(glob.glob(
                os.path.join(base, config, "**", "training_log.csv"),
                recursive=True,
            ))
            if not csvs:
                continue
            rec = viability_from_dir(os.path.dirname(csvs[0]))
            if rec is not None:
                out[config][seed] = rec
    return out


def per_seed_records_e7(e7_root, configs):
    """Mobile sweep layout: <e7_root>/<config>/seed<N>/training_log.csv.

    Returns dict[config][seed_int] -> rec.
    """
    out = {c: {} for c in configs}
    for config in configs:
        seed_dirs = sorted(glob.glob(os.path.join(e7_root, config, "seed*")))
        for sd in seed_dirs:
            seed = _seed_from_path(sd)
            if seed is None:
                continue
            csv = os.path.join(sd, "training_log.csv")
            if not os.path.isfile(csv):
                continue
            rec = viability_from_dir(sd)
            if rec is not None:
                out[config][seed] = rec
    return out


def mean_points_from_records(records):
    """Collapse dict[config][seed] -> rec into dict[config] -> mean rec."""
    out = {}
    for config, by_seed in records.items():
        if not by_seed:
            continue
        keys = ("food", "wood", "clay", "mean")
        out[config] = {k: float(np.mean([r[k] for r in by_seed.values()]))
                       for k in keys}
    return out


def epsilon_indicator(front_a, front_b):
    """Additive epsilon-indicator I_eps(A, B) on maximisation 3D fronts.

    I_eps(A, B) = max over b in B of min over a in A of max_i (b_i - a_i).
    Smaller is better; I_eps(A, B) <= 0 means A weakly dominates B.

    front_a, front_b: iterables of 3-tuples.
    """
    a_list = [tuple(p) for p in front_a]
    b_list = [tuple(p) for p in front_b]
    if not a_list or not b_list:
        return float("nan")
    worst = -float("inf")
    for b in b_list:
        best = float("inf")
        for a in a_list:
            d = max(b[i] - a[i] for i in range(3))
            if d < best:
                best = d
        if best > worst:
            worst = best
    return worst


# Hypervolume (exact, 3D maximisation)
def _hv_2d(points, ref):
    """2D maximisation hypervolume vs reference (worst) point."""
    pts = [(x, y) for x, y in points if x > ref[0] and y > ref[1]]
    if not pts:
        return 0.0
    pts.sort(key=lambda p: (-p[0], -p[1]))
    nd = []
    best_y = ref[1]
    for x, y in pts:
        if y > best_y:
            nd.append((x, y))
            best_y = y
    nd.sort(key=lambda p: p[0])
    area = 0.0
    prev_x = ref[0]
    for x, y in nd:
        area += (x - prev_x) * (y - ref[1])
        prev_x = x
    return area


def hypervolume_3d(points, ref):
    """Exact 3D maximisation hypervolume by sweeping the third axis.

    points: iterable of 3-tuples (food, wood, clay).
    ref: 3-tuple of reference (worst) values.
    """
    pts = [tuple(p) for p in points if all(p[i] > ref[i] for i in range(3))]
    if not pts:
        return 0.0
    z_vals = sorted({p[2] for p in pts}, reverse=True) + [ref[2]]
    total = 0.0
    for i in range(len(z_vals) - 1):
        z_high, z_low = z_vals[i], z_vals[i + 1]
        active = [(p[0], p[1]) for p in pts if p[2] >= z_high]
        total += _hv_2d(active, ref[:2]) * (z_high - z_low)
    return total


def per_seed_hypervolume(records, ref):
    """Compute HV per seed across the union of configs.

    records: dict[config][seed] -> rec. Returns dict[seed] -> hv.
    """
    seeds = sorted({s for cfg in records.values() for s in cfg.keys()})
    hvs = {}
    for s in seeds:
        pts = []
        for cfg, by_seed in records.items():
            if s in by_seed:
                r = by_seed[s]
                pts.append((r["food"], r["wood"], r["clay"]))
        if pts:
            hvs[s] = hypervolume_3d(pts, ref)
    return hvs


# Pairwise Mann-Whitney with Bonferroni correction
def pairwise_mann_whitney(records, key="mean"):
    """Pairwise two-sided Mann-Whitney U on per-seed values across configs.

    Returns list of (cond_a, cond_b, U, p_raw, p_bonf) sorted by p_bonf asc.
    Bonferroni n = number of comparisons actually run.
    """
    configs = list(records.keys())
    raw = []
    for i in range(len(configs)):
        for j in range(i + 1, len(configs)):
            a = [r[key] for r in records[configs[i]].values()]
            b = [r[key] for r in records[configs[j]].values()]
            if len(a) < 2 or len(b) < 2:
                continue
            U, p = mannwhitneyu(a, b, alternative="two-sided")
            raw.append((configs[i], configs[j], float(U), float(p)))
    n = len(raw)
    out = [(a, b, U, p, min(p * n, 1.0)) for a, b, U, p in raw]
    out.sort(key=lambda r: r[4])
    return out


def _empirical_ref_point(records, margin=0.05):
    """Reference (worst) point: empirical min across all seeds/configs minus margin."""
    food = [r["food"] for cfg in records.values() for r in cfg.values()]
    wood = [r["wood"] for cfg in records.values() for r in cfg.values()]
    clay = [r["clay"] for cfg in records.values() for r in cfg.values()]
    if not food:
        return (-1.0, -1.0, -1.0)
    return (min(food) - margin, min(wood) - margin, min(clay) - margin)


def compute_and_report_metrics(records, out_csv=None):
    """Print + optionally save HV (per-seed mean +/- std) and pairwise MW p-values."""
    ref = _empirical_ref_point(records)
    hvs = per_seed_hypervolume(records, ref)
    hv_vals = list(hvs.values())
    if hv_vals:
        hv_mean = float(np.mean(hv_vals))
        hv_std = float(np.std(hv_vals, ddof=1)) if len(hv_vals) > 1 else 0.0
    else:
        hv_mean = hv_std = 0.0

    print("\n── Hypervolume (3D max, food/wood/clay viability) ───────────────────")
    print(f"  reference point (empirical worst minus 0.05): "
          f"({ref[0]:.3f}, {ref[1]:.3f}, {ref[2]:.3f})")
    print(f"  per-seed HV: " + ", ".join(
        f"seed {s}: {h:.4f}" for s, h in sorted(hvs.items())))
    print(f"  HV mean +/- std (n={len(hv_vals)}): {hv_mean:.4f} +/- {hv_std:.4f}")

    pairs = pairwise_mann_whitney(records, key="mean")
    print(f"\n── Pairwise Mann-Whitney U on per-seed mean reward "
          f"(Bonferroni n={len(pairs)}) ─")
    print(f"  {'cond_a':<12} {'cond_b':<12} {'U':>6} {'p_raw':>9} {'p_bonf':>9}")
    sig_count = 0
    for a, b, U, p, pc in pairs:
        flag = " *" if pc < 0.05 else ""
        sig_count += int(pc < 0.05)
        print(f"  {a:<12} {b:<12} {U:>6.1f} {p:>9.4f} {pc:>9.4f}{flag}")
    print(f"  significant (p_bonf < 0.05): {sig_count}/{len(pairs)}")

    if out_csv:
        os.makedirs(os.path.dirname(os.path.abspath(out_csv)) or ".", exist_ok=True)
        rows = [{
            "metric": "hypervolume_3d",
            "cond_a": "", "cond_b": "",
            "value": hv_mean, "std": hv_std, "n": len(hv_vals),
            "p_raw": "", "p_bonf": "",
            "ref_food": ref[0], "ref_wood": ref[1], "ref_clay": ref[2],
        }]
        for a, b, U, p, pc in pairs:
            rows.append({
                "metric": "mann_whitney_mean_reward",
                "cond_a": a, "cond_b": b,
                "value": U, "std": "", "n": "",
                "p_raw": p, "p_bonf": pc,
                "ref_food": "", "ref_wood": "", "ref_clay": "",
            })
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        print(f"\n  metrics written: {out_csv}")

    return {"hv_mean": hv_mean, "hv_std": hv_std, "ref": ref, "pairs": pairs}


def _projection_paths(base_out):
    """Derive 3 output paths from a base path: <stem>_food_wood.pdf etc."""
    root, ext = os.path.splitext(base_out)
    return {
        ("food", "wood"): f"{root}_food_wood{ext}",
        ("food", "clay"): f"{root}_food_clay{ext}",
        ("wood", "clay"): f"{root}_wood_clay{ext}",
    }


def _save_projection_panels(phases, rule_baseline, out_paths):
    """Render one PDF per 2D projection.

    phases: list of (phase_label, dict[config] -> {food, wood, clay, mean}).
            Each phase gets a distinct marker shape (PHASE_MARKERS).
    rule_baseline: optional {food, wood, clay} for the rule-based baseline,
                   plotted as a star in every panel.
    out_paths: dict[(axis_x, axis_y)] -> output path.
    """
    os.makedirs(os.path.dirname(os.path.abspath(next(iter(out_paths.values())))) or ".",
                exist_ok=True)

    for axis_x, axis_y, label_x, label_y in PROJECTIONS:
        fig, ax = plt.subplots(figsize=(3.6, 3.2))
        fig.patch.set_facecolor("white")

        for phase_label, points in phases:
            marker = PHASE_MARKERS.get(phase_label, "o")
            for config, v in points.items():
                color = WEIGHT_COLORS.get(config, _DARK_EARTH)
                ax.scatter(v[axis_x], v[axis_y],
                           marker=marker, s=70, color=color,
                           edgecolors=_DARK_EARTH, linewidths=0.4,
                           zorder=4)

        if rule_baseline is not None:
            ax.scatter(rule_baseline[axis_x], rule_baseline[axis_y],
                       marker="*", s=170, color=_RUST,
                       edgecolors=_DARK_EARTH, linewidths=0.5,
                       zorder=6)

        ax.axhline(0, color="#bbb", linewidth=0.5, linestyle=":", zorder=1)
        ax.axvline(0, color="#bbb", linewidth=0.5, linestyle=":", zorder=1)
        ax.set_xlabel(label_x, fontsize=9, color=_DARK_EARTH)
        ax.set_ylabel(label_y, fontsize=9, color=_DARK_EARTH)
        ax.tick_params(labelsize=7, colors=_DARK_EARTH)
        for spine in ax.spines.values():
            spine.set_edgecolor("#cccccc")
        ax.grid(True, alpha=0.2, color="#cccccc")

        fig.tight_layout()
        path = out_paths[(axis_x, axis_y)]
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {path}")

    _save_legend(phases, rule_baseline is not None,
                 next(iter(out_paths.values())))


def _save_legend(phases, has_rule, sibling_path):
    """Standalone legend (one colour per weight, one marker per phase)."""
    fig, ax = plt.subplots(figsize=(6.8, 0.9))
    fig.patch.set_facecolor("white")
    ax.axis("off")

    handles = []
    # Weight vectors (colours)
    for config in E9_CONFIGS:
        color = WEIGHT_COLORS.get(config, _DARK_EARTH)
        handles.append(plt.Line2D([0], [0], marker="o", linestyle="",
                                  markersize=7, markerfacecolor=color,
                                  markeredgecolor=_DARK_EARTH,
                                  markeredgewidth=0.4,
                                  label=WEIGHT_LABELS[config]))
    # Phase markers (use a neutral fill so colour doesn't conflict)
    for phase_label, _ in phases:
        marker = PHASE_MARKERS.get(phase_label, "o")
        handles.append(plt.Line2D([0], [0], marker=marker, linestyle="",
                                  markersize=8, markerfacecolor="white",
                                  markeredgecolor=_DARK_EARTH,
                                  markeredgewidth=0.7,
                                  label=phase_label))
    if has_rule:
        handles.append(plt.Line2D([0], [0], marker="*", linestyle="",
                                  markersize=12, markerfacecolor=_RUST,
                                  markeredgecolor=_DARK_EARTH,
                                  markeredgewidth=0.5,
                                  label="Rule-based"))

    leg = ax.legend(handles=handles, loc="center", ncol=5,
                    fontsize=8, framealpha=1.0, edgecolor="#cccccc",
                    facecolor="white", handletextpad=0.4,
                    columnspacing=1.2)
    for text in leg.get_texts():
        text.set_color(_DARK_EARTH)

    root, ext = os.path.splitext(sibling_path)
    # Strip the trailing _food_wood etc. to get a clean stem
    stem = re.sub(r"_(food|wood|clay)_(food|wood|clay)$", "", root)
    out = f"{stem}_legend{ext}"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--e9_dir",  nargs="+", required=True)
    pa.add_argument("--e1_dirs", nargs="*", default=[])
    pa.add_argument("--e2_dirs", nargs="*", default=[])
    pa.add_argument("--e7_root", default=None,
                    help="Mobile sweep root: <root>/<config>/seed<N>/")
    pa.add_argument("--out",     default="figures/fig5_resource_pareto.pdf")
    pa.add_argument("--metrics_out",
                    default="figures/fig5_pareto_metrics.csv",
                    help="CSV path for HV + pairwise Mann-Whitney output")
    pa.add_argument("--tail",    type=int, default=10)
    args = pa.parse_args()

    global TAIL
    TAIL = args.tail

    # Per-seed records: hypervolume + significance tests (stationary)
    p1_records = per_seed_records(args.e9_dir, list(E9_CONFIGS.keys()))
    if any(p1_records.values()):
        compute_and_report_metrics(p1_records, out_csv=args.metrics_out)

    # Mobile sweep records
    p2_records = {}
    if args.e7_root:
        p2_records = per_seed_records_e7(args.e7_root, list(E7_CONFIGS.keys()))
        if any(p2_records.values()):
            print("\n══ Mobile sweep ══")
            p2_metrics_csv = (os.path.splitext(args.metrics_out)[0]
                              + "_mobile.csv") if args.metrics_out else None
            compute_and_report_metrics(p2_records, out_csv=p2_metrics_csv)

    # Stationary mean points (for plotting)
    e9_points = mean_points_from_records(p1_records) if p1_records else {}
    if not e9_points:
        print(f"No Stationary data found under {args.e9_dir}.")
        return

    # Mobile mean points
    e7_points = mean_points_from_records(p2_records) if p2_records else {}

    e1 = mean_viability_across_seeds(args.e1_dirs) if args.e1_dirs else None
    e2 = mean_viability_across_seeds(args.e2_dirs) if args.e2_dirs else None

    # Console table
    print(f"\n{'Phase':<7} {'Config':<12}  {'Food':>7} {'Wood':>7} {'Clay':>7} {'Mean':>7}")
    print("-" * 56)
    for n, v in e9_points.items():
        print(f"{'P1':<7} {n:<12}  {v['food']:>7.4f} {v['wood']:>7.4f} {v['clay']:>7.4f} {v['mean']:>7.4f}")
    for n, v in e7_points.items():
        print(f"{'P2':<7} {n:<12}  {v['food']:>7.4f} {v['wood']:>7.4f} {v['clay']:>7.4f} {v['mean']:>7.4f}")
    if e1:
        print(f"{'rule':<7} {'baseline':<12}  {e1['food']:>7.4f} {e1['wood']:>7.4f} {e1['clay']:>7.4f} {e1['mean']:>7.4f}")
    if e2:
        print(f"{'P1':<7} {'PPO eq':<12}  {e2['food']:>7.4f} {e2['wood']:>7.4f} {e2['clay']:>7.4f} {e2['mean']:>7.4f}")

    # Cross-phase metrics: epsilon indicator on shared weight vectors
    if e9_points and e7_points:
        shared = sorted(set(e9_points) & set(e7_points))
        front_p1 = [(e9_points[c]["food"], e9_points[c]["wood"], e9_points[c]["clay"])
                    for c in shared]
        front_p2 = [(e7_points[c]["food"], e7_points[c]["wood"], e7_points[c]["clay"])
                    for c in shared]
        eps_p1_to_p2 = epsilon_indicator(front_p1, front_p2)
        eps_p2_to_p1 = epsilon_indicator(front_p2, front_p1)
        print(f"\n── Epsilon indicator on shared {len(shared)}-vector intersection ─")
        print(f"  shared: {shared}")
        print(f"  I_eps(P1, P2) = {eps_p1_to_p2:+.4f}  (>0: P1 fails to dominate P2)")
        print(f"  I_eps(P2, P1) = {eps_p2_to_p1:+.4f}  (>0: P2 fails to dominate P1)")

    # Three 2D projections of the 3-objective space
    out_paths = _projection_paths(args.out)
    phases = [("Stationary", e9_points)]
    if e7_points:
        phases.append(("Mobile", e7_points))
    _save_projection_panels(
        phases=phases,
        rule_baseline=e1,
        out_paths=out_paths,
    )


if __name__ == "__main__":
    main()
