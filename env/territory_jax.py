"""JIT-compiled territory computation using jaxscape LCP (Mobile, on-the-fly recompute)."""

import jax
import jax.numpy as jnp
from typing import Tuple

try:
    from jaxscape import GridGraph, LCPDistance
    JAXSCAPE_AVAILABLE = True
except ImportError:
    JAXSCAPE_AVAILABLE = False
    print("Warning: jaxscape not available. Install with: pip install jaxscape")


def _create_grid_graph_cached(tobler_flat: jnp.ndarray, H: int, W: int):
    """
    Create a GridGraph from Tobler walking costs (tobler_flat is (H*W,)).

    Edge weights are the average cost of the two connected patches, matching the
    Dijkstra weighting. Returns None if jaxscape is unavailable.
    """
    if not JAXSCAPE_AVAILABLE:
        return None

    tobler_2d = tobler_flat.reshape(H, W)
    grid = GridGraph(grid=tobler_2d, fun=lambda x, y: (x + y) / 2)

    return grid


def compute_territory_jax(
    grid,
    home_patch: int,
    W: int,  # Width of grid (for row/col computation)
    territory_radius: int = 50,
    max_T: int = 8000,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """
    JIT-compiled territory computation for a single community.

    Computes jaxscape LCP distances from home_patch to all patches, then keeps
    those within territory_radius (excluding home), sorted by cost.

    Returns terr_flat (max_T,) int32, terr_costs (max_T,) float32,
    terr_mask (max_T,) bool. max_T fixes the output size for JAX.
    """
    if grid is None:
        return (
            jnp.zeros(max_T, dtype=jnp.int32),
            jnp.zeros(max_T, dtype=jnp.float32),
            jnp.zeros(max_T, dtype=bool),
        )

    # Home flat index → (row, col); accept scalar or 1-element array
    home_patch_scalar = home_patch if jnp.ndim(home_patch) == 0 else home_patch[0]
    home_row = home_patch_scalar // W
    home_col = home_patch_scalar % W

    source_idx = grid.coord_to_index(jnp.array([home_row]), jnp.array([home_col]))

    lcp = LCPDistance()
    dist_to_node = lcp(grid, source_idx)  # (H*W,) or (1, H*W)
    dist_to_node = jnp.squeeze(dist_to_node)

    n_patches = dist_to_node.shape[0]

    # Flat indices → row/col (avoids reshape with traced H, W)
    flat_indices = jnp.arange(n_patches)
    rows = flat_indices // W
    cols = flat_indices % W

    dist_from_home = jnp.sqrt((rows - home_row) ** 2 + (cols - home_col) ** 2)
    in_circle = dist_from_home <= territory_radius

    valid_patches = in_circle & (dist_to_node < jnp.inf) & (dist_to_node > 0)

    home_mask = flat_indices != home_patch_scalar
    valid_patches = valid_patches & home_mask

    n_valid = jnp.sum(valid_patches)

    flat_indices_valid = jnp.where(valid_patches, size=max_T, fill_value=-1)[0]
    costs = jnp.where(valid_patches, size=max_T, fill_value=0.0)[0]

    # Sort by cost (best patches first)
    sorted_order = jnp.argsort(costs)
    flat_indices_sorted = flat_indices_valid[sorted_order]
    costs_sorted = costs[sorted_order]

    mask = flat_indices_sorted >= 0

    return flat_indices_sorted, costs_sorted, mask


def compute_territories_batch(
    grid,
    home_patches: jnp.ndarray,
    H: int,
    W: int,
    territory_radius: int = 50,
    max_T: int = 8000,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """
    Batched territory computation over home_patches (N_max,).

    Returns terr_flat (N_max, max_T), terr_costs (N_max, max_T),
    terr_mask (N_max, max_T).
    """
    N_max = home_patches.shape[0]

    compute_single = jax.vmap(
        lambda home: compute_territory_jax(
            grid, home, H, W, territory_radius, max_T
        ),
        in_axes=(None,)  # grid is not vectorized
    )

    terr_flat, terr_costs, terr_mask = compute_single(home_patches)

    return terr_flat, terr_costs, terr_mask


def create_grid_graph_from_params(params) -> object:
    """Create a jaxscape GridGraph from SAGAParams.tobler_flat (call once at init)."""
    return _create_grid_graph_cached(
        params.tobler_flat,
        params.H,
        params.W,
    )
