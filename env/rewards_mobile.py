"""
Mobile multi-objective reward: viability plus LAMAP-based spatial terms.

  r_total = α·viability + β·Soft-IoU(LAMAP) + γ·LAMAP-proximity

where viability is the Stationary survival reward (mean resource surplus),
Soft-IoU(LAMAP) is the overlap between the community density map and the LAMAP
probability map, and LAMAP-proximity is the LAMAP value at each community's
location. F1 against confirmed sites is an evaluation-only metric, kept out of
training to avoid reward-metric leakage.
"""

import jax
import jax.numpy as jnp


def compute_mobile_reward(
    agent,
    params,
    patch_indices: jnp.ndarray,  # (N,) current community positions
    lamap: jnp.ndarray,          # (H, W) float32 in [0, 1] - LAMAP probability map
    weights: jnp.ndarray,        # (3,) [viability_w, soft_iou_w, proximity_w]
) -> jnp.ndarray:
    """
    Mobile reward: viability + LAMAP-based spatial terms.

    patch_indices (N,) flat community locations, lamap (H, W) in [0, 1],
    weights (3,) = [viability, soft_iou, proximity]. Returns (N,) per-community reward.
    """
    viability = _viability_reward(agent, params)
    soft_iou  = _compute_lamap_soft_iou(patch_indices, lamap, params.H, params.W)
    prox      = _compute_lamap_proximity(patch_indices, lamap, params.H, params.W)

    return weights[0] * viability + weights[1] * soft_iou + weights[2] * prox


def _viability_reward(agent, params) -> jnp.ndarray:
    """Per-community viability (Stationary reward)."""
    safe_food = jnp.where(params.food_req > 0, params.food_req, 1.0)
    safe_wood = jnp.where(params.wood_req > 0, params.wood_req, 1.0)
    safe_clay = jnp.where(params.clay_req > 0, params.clay_req, 1.0)

    v_food = jnp.clip((agent.food_stock - params.food_req) / safe_food, -3.0, 3.0)
    v_wood = jnp.clip((agent.wood_stock - params.wood_req) / safe_wood, -3.0, 3.0)
    v_clay = jnp.clip((agent.clay_stock - params.clay_req) / safe_clay, -3.0, 3.0)

    v = jnp.stack([v_food, v_wood, v_clay], axis=-1)  # (N, 3)
    return jnp.where(agent.active[:, None], v, 0.0).mean(axis=-1)  # (N,)


def _compute_lamap_soft_iou(
    patch_indices: jnp.ndarray,
    lamap: jnp.ndarray,
    H: int,
    W: int,
) -> jnp.ndarray:
    """
    Soft-IoU between community density map and LAMAP.

    Returns scalar broadcast to (N,).
    """
    density = _create_community_density_map(patch_indices, H, W)
    lamap_f = lamap.astype(jnp.float32)
    intersection = jnp.sum(jnp.minimum(density, lamap_f))
    union        = jnp.sum(jnp.maximum(density, lamap_f))
    iou = jnp.where(union > 0, intersection / union, 0.0)
    return jnp.ones(patch_indices.shape[0], dtype=jnp.float32) * iou


def _compute_lamap_proximity(
    patch_indices: jnp.ndarray,
    lamap: jnp.ndarray,
    H: int,
    W: int,
) -> jnp.ndarray:
    """Per-community LAMAP value at current patch location. Returns (N,) in [0, 1]."""
    rows = jnp.clip(patch_indices // W, 0, H - 1)
    cols = jnp.clip(patch_indices % W, 0, W - 1)
    vals = lamap.astype(jnp.float32)[rows, cols]
    return jnp.clip(vals, 0.0, 1.0)


def _create_community_density_map(
    patch_indices: jnp.ndarray,
    H: int,
    W: int,
    sigma_px: float = 5.0,
) -> jnp.ndarray:
    """Normalised (H, W) density map from community positions via scatter-add."""
    flat = jnp.zeros(H * W, dtype=jnp.float32)
    flat = flat.at[patch_indices].add(1.0)
    density = flat.reshape(H, W)
    density_sum = jnp.sum(density)
    return jnp.where(density_sum > 0, density / density_sum, density)
