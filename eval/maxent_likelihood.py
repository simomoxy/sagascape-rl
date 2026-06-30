"""MaxEnt (Gibbs) likelihood for a held-out site mask.

Treats the trained-policy harvest activity field a_w(x) as a per-cell energy, so
the probability of presence at cell x is

    p(x | w, T) = exp(a_w(x) / T) / Z(w, T)

with Z summed over land cells. The log-likelihood of a held-out site set
D = {x_1, ..., x_n} is

    log L(D | w, T) = sum_i a_w(x_i) / T  -  n * log Z(w, T)

This is the species-distribution-modeling workhorse (Phillips et al. 2006,
Renner et al. 2015): presence-only and threshold-free.

  - maxent_loglik:    scalar log-likelihood given a single activity field.
  - maxent_posterior: normalised posterior mass across candidate fields (one per w).

Activity fields MUST be normalised GLOBALLY across all candidate w before
evaluation. If each policy's activity is normalised independently to [0, 1], the
partition function cancels the inter-policy contrast and the likelihood becomes
uninformative across w. The helper global_normalise() enforces this.
"""
from typing import Dict, Optional

import numpy as np


def global_normalise(activity_per_w: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Divide every activity field by the same scalar (the global max) so
    inter-policy contrast is preserved. Returns a new dict; input untouched.
    """
    if not activity_per_w:
        return {}
    global_max = max(np.nanmax(a) for a in activity_per_w.values())
    if global_max <= 0:
        return {k: np.zeros_like(v) for k, v in activity_per_w.items()}
    return {k: v / global_max for k, v in activity_per_w.items()}


def maxent_loglik(
    activity_field: np.ndarray,
    sites: np.ndarray,
    T: float,
    mask: Optional[np.ndarray] = None,
) -> float:
    """
    Parameters
    ----------
    activity_field : (H, W) float, GLOBALLY normalised harvest activity for one w.
    sites          : (n, 2) integer (row, col) coords of held-out presences.
    T              : scalar temperature > 0.
    mask           : (H, W) bool, True for land cells. None = include every cell.

    Returns
    -------
    log-likelihood = sum_i a(x_i)/T  -  n * log Z(w, T)

    Z(w, T) is computed via log-sum-exp on a/T over the masked support so
    overflow at small T is impossible.
    """
    if T <= 0:
        raise ValueError("T must be positive")
    a = np.asarray(activity_field, dtype=np.float64)
    if mask is None:
        support = a.ravel()
    else:
        support = a[mask.astype(bool)]
    # log Z = log sum exp(a/T) over support
    a_over_T = support / T
    log_Z = float(_logsumexp(a_over_T))

    n_sites = sites.shape[0]
    if n_sites == 0:
        return -n_sites * log_Z  # zero by definition; preserved for sanity

    rows = sites[:, 0].astype(int)
    cols = sites[:, 1].astype(int)
    presence_terms = (a[rows, cols] / T).sum()
    return float(presence_terms - n_sites * log_Z)


def maxent_posterior(
    activity_per_w: Dict[str, np.ndarray],
    sites: np.ndarray,
    T: float,
    mask: Optional[np.ndarray] = None,
    prior: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """Normalised posterior mass over candidate w. With uniform prior this
    reduces to softmax(log L) across the candidate set.

    prior : optional dict {w_label: prior_weight}. Missing keys -> 1.0.
            Pass a Dirichlet sample for a sharpening prior.
    """
    activity_per_w = global_normalise(activity_per_w)
    keys = list(activity_per_w.keys())
    log_lik = np.array([
        maxent_loglik(activity_per_w[k], sites, T, mask) for k in keys
    ])
    if prior is None:
        log_prior = np.zeros_like(log_lik)
    else:
        log_prior = np.array([np.log(prior.get(k, 1.0)) for k in keys])
    log_post = log_lik + log_prior
    # Softmax for numerical stability
    log_post = log_post - log_post.max()
    post = np.exp(log_post)
    post = post / post.sum()
    return {k: float(p) for k, p in zip(keys, post)}


def _logsumexp(x: np.ndarray) -> np.ndarray:
    """Stable log-sum-exp without scipy dependency at import time."""
    m = np.max(x)
    return m + np.log(np.sum(np.exp(x - m)))


# Multi-feature extension over the per-channel activity tensor.
# Energy a(x) = sum_k beta_k * f_k'(x), where f_k' is a per-channel z-score
# computed with POOLED-ACROSS-w stats (same reason global_normalise exists for
# the single-feature case: per-policy normalisation kills inter-w contrast).

def global_zscore_multifeature(
    activity_per_w: Dict[str, np.ndarray],
    sentinel: float = -1.0,
    mask: Optional[np.ndarray] = None,
):
    """Per-channel z-score using stats POOLED across every w in the dict.

    Parameters
    ----------
    activity_per_w : dict {w_label -> (H, W, K) tensor}. K = number of channels.
                     The activity tensor has K=4: [density, first_tick,
                     last_tick, active_ticks].
    sentinel       : value flagging "missing" cells (the tick channels use -1.0
                     for "never harvested"). Sentinel cells are excluded from
                     the pooled mean/std AND imputed to the channel mean
                     (so their post-zscore value is 0, i.e. neutral).
    mask           : (H, W) bool land mask. If given, only land cells contribute
                     to the pooled stats; off-mask cells are zeroed post-zscore.

    Returns
    -------
    standardised : dict {w_label -> (H, W, K) tensor} after per-channel z-score
                   using the POOLED stats (same denominator across every w).
    stats        : dict {"mean": (K,), "std": (K,)} for downstream sanity checks.
    """
    if not activity_per_w:
        return {}, {"mean": np.zeros(0), "std": np.zeros(0)}

    keys = list(activity_per_w.keys())
    K = activity_per_w[keys[0]].shape[-1]

    means = np.zeros(K, dtype=np.float64)
    stds  = np.zeros(K, dtype=np.float64)
    for k in range(K):
        pooled = []
        for w_label in keys:
            arr = np.asarray(activity_per_w[w_label][..., k], dtype=np.float64)
            if mask is not None:
                arr = arr[mask.astype(bool)]
            else:
                arr = arr.ravel()
            valid = arr != sentinel
            pooled.append(arr[valid])
        pooled = np.concatenate(pooled) if pooled else np.zeros(0)
        if pooled.size == 0:
            means[k] = 0.0
            stds[k]  = 1.0
        else:
            means[k] = float(pooled.mean())
            stds[k]  = float(pooled.std())
            if stds[k] < 1e-12:
                stds[k] = 1.0  # degenerate channel; standardisation is identity-ish

    standardised = {}
    for w_label in keys:
        arr = np.asarray(activity_per_w[w_label], dtype=np.float64).copy()
        for k in range(K):
            ch = arr[..., k]
            missing = (ch == sentinel)
            ch_std = (ch - means[k]) / stds[k]
            ch_std[missing] = 0.0  # neutral contribution for never-harvested cells
            if mask is not None:
                ch_std[~mask.astype(bool)] = 0.0
            arr[..., k] = ch_std
        standardised[w_label] = arr

    return standardised, {"mean": means, "std": stds}


def maxent_loglik_multifeature(
    activity_field: np.ndarray,
    sites: np.ndarray,
    T: float,
    beta: Optional[np.ndarray] = None,
    mask: Optional[np.ndarray] = None,
) -> float:
    """Multi-feature MaxEnt log-likelihood with linear energy.

    Parameters
    ----------
    activity_field : (H, W, K) per-channel feature field for one w. Expected to
                     already be standardised (per-channel z-score with pooled
                     stats; see `global_zscore_multifeature`).
    sites          : (n, 2) integer (row, col) presence locations.
    T              : scalar temperature > 0.
    beta           : (K,) per-channel weight. Default = ones(K) (equal mixture
                     after z-score).
    mask           : (H, W) bool land mask. None = include every cell in Z.

    Returns
    -------
    log L = sum_i a(x_i)/T - n * log Z(w, T), where a(x) = sum_k beta_k * f_k(x).

    Reduces to single-feature `maxent_loglik` when K=1 and beta=[1].
    """
    if T <= 0:
        raise ValueError("T must be positive")
    a = np.asarray(activity_field, dtype=np.float64)
    if a.ndim != 3:
        raise ValueError(f"activity_field must be (H, W, K); got shape {a.shape}")
    K = a.shape[-1]
    if beta is None:
        beta = np.ones(K, dtype=np.float64)
    beta = np.asarray(beta, dtype=np.float64)
    if beta.shape != (K,):
        raise ValueError(f"beta shape {beta.shape} != ({K},)")

    energy = np.tensordot(a, beta, axes=([-1], [0]))  # (H, W)

    if mask is None:
        support = energy.ravel()
    else:
        support = energy[mask.astype(bool)]
    log_Z = float(_logsumexp(support / T))

    n_sites = sites.shape[0]
    if n_sites == 0:
        return -n_sites * log_Z

    rows = sites[:, 0].astype(int)
    cols = sites[:, 1].astype(int)
    presence_terms = (energy[rows, cols] / T).sum()
    return float(presence_terms - n_sites * log_Z)


def maxent_posterior_multifeature(
    activity_per_w: Dict[str, np.ndarray],
    sites: np.ndarray,
    T: float,
    beta: Optional[np.ndarray] = None,
    mask: Optional[np.ndarray] = None,
    prior: Optional[Dict[str, float]] = None,
    sentinel: float = -1.0,
) -> Dict[str, float]:
    """Multi-feature posterior over candidate w. Wraps standardisation +
    per-w log-likelihood + softmax with a uniform prior by default.

    `activity_per_w` should map w-label -> (H, W, K) tensor (e.g. the
    activity tensor with K=4)."""
    standardised, _stats = global_zscore_multifeature(
        activity_per_w, sentinel=sentinel, mask=mask
    )
    keys = list(standardised.keys())
    log_lik = np.array([
        maxent_loglik_multifeature(standardised[k], sites, T, beta, mask)
        for k in keys
    ])
    if prior is None:
        log_prior = np.zeros_like(log_lik)
    else:
        log_prior = np.array([np.log(prior.get(k, 1.0)) for k in keys])
    log_post = log_lik + log_prior
    log_post = log_post - log_post.max()
    post = np.exp(log_post)
    post = post / post.sum()
    return {k: float(p) for k, p in zip(keys, post)}


# Sanity check: asserts the global-vs-per-policy normalisation behaviour.
def _smoke_test():
    """Verifies the math:
       1. Posterior puts mass on the field that peaks at the held-out site.
       2. global_normalise preserves inter-field magnitude (different-scale
          fields keep their relative dominance), where per-policy norm would
          wipe it out.
    """
    H, W = 32, 32

    # Case 1: same-scale fields, peak location is the only difference.
    a1 = np.zeros((H, W)); a1[10, 10] = 10.0
    a2 = np.zeros((H, W)); a2[20, 20] = 10.0
    sites = np.array([[10, 10]])
    post = maxent_posterior({"a1": a1, "a2": a2}, sites, T=0.5)
    assert post["a1"] > 0.85, f"posterior should prefer a1, got {post}"

    # Case 2: different-scale fields, same peak location. Global norm preserves
    # the inter-field magnitude (a1 is 10x more confident than a2 at the same
    # cell), while per-policy norm would rescale both to peak=1 and lose it.
    a_big   = np.zeros((H, W)); a_big[10, 10]   = 100.0
    a_small = np.zeros((H, W)); a_small[10, 10] = 1.0
    post_global = maxent_posterior({"big": a_big, "small": a_small}, sites, T=0.5)
    # After global norm: big[site]=1.0, small[site]=0.01 -> strong preference.
    assert post_global["big"] > 0.85, (
        f"global-norm should prefer the higher-magnitude field, got {post_global}"
    )
    # Manually per-policy-normalised: each scaled to peak=1, so both look
    # identical at the site cell.
    a_big_pp   = a_big   / a_big.max()
    a_small_pp = a_small / a_small.max()
    post_perpol = maxent_posterior({"big": a_big_pp, "small": a_small_pp}, sites, T=0.5)
    assert abs(post_perpol["big"] - 0.5) < 0.05, (
        f"per-policy-norm wipes magnitude contrast (~0.5/0.5), got {post_perpol}"
    )

    # Case 3: multi-feature with K=4, density-channel-only beta. Posterior must
    # still pick the field whose density peaks at the site (i.e. equivalent to
    # single-feature when only one beta is nonzero).
    H4, W4 = 16, 16
    a_dense_a = np.zeros((H4, W4, 4)); a_dense_a[5, 5, 0] = 5.0
    a_dense_b = np.zeros((H4, W4, 4)); a_dense_b[12, 12, 0] = 5.0
    sites_mf = np.array([[5, 5]])
    beta_density_only = np.array([1.0, 0.0, 0.0, 0.0])
    post_mf = maxent_posterior_multifeature(
        {"a": a_dense_a, "b": a_dense_b}, sites_mf, T=0.5, beta=beta_density_only,
    )
    assert post_mf["a"] > 0.85, (
        f"density-only beta should prefer field a, got {post_mf}"
    )

    # Case 4: tick-channel beta picks earlier-visit field. first_tick channel
    # has -1 sentinel for never-visited; standardisation imputes to mean.
    a_early = np.full((H4, W4, 4), -1.0); a_early[5, 5, :] = [3.0, 10.0, 50.0, 5.0]
    a_late  = np.full((H4, W4, 4), -1.0); a_late[5, 5, :]  = [3.0, 100.0, 200.0, 5.0]
    # NEGATIVE beta on first_tick = "lower first_tick (visited early) is more
    # informative" -> a_early wins.
    beta_first_neg = np.array([0.0, -1.0, 0.0, 0.0])
    post_tick = maxent_posterior_multifeature(
        {"early": a_early, "late": a_late}, sites_mf, T=0.5, beta=beta_first_neg,
    )
    assert post_tick["early"] > 0.65, (
        f"negative-beta on first_tick should prefer the early-visit field, "
        f"got {post_tick}"
    )

    print("maxent_likelihood smoke test: PASS (incl. multi-feature)")


if __name__ == "__main__":
    _smoke_test()
