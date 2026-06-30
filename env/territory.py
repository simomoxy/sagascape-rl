"""
Territory pre-computation (least-cost catchments) for SAGAscape JAX.

For each community: build a sparse graph over a ±territory_radius subgrid with
edge weights = average Tobler walking time of the two endpoints, run Dijkstra
from the home node, and keep reachable land patches within the circular radius
(excluding the home patch). Results are packed into fixed-size (N, max_T) arrays.
Runs once at startup (pure NumPy/SciPy).

Mobile additions: compute_move_offsets() builds a fixed (dr, dc) candidate table;
dijkstra_single() recomputes one community's territory on demand.
"""

import numpy as np
import jax.numpy as jnp
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


def compute_territories(
    walking_time: np.ndarray,   # (H, W) — Tobler walking-time raster
    land_mask: np.ndarray,      # (H, W) bool
    community_patch_indices: np.ndarray,  # (N,) flat indices into H*W
    H: int,
    W: int,
    territory_radius: int = 50,
    max_T: int = None,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """
    Returns:
        terr_flat  : (N, max_T) int32  — flat patch indices (padded with last valid)
        terr_costs : (N, max_T) float32 — least-cost distances
        terr_mask  : (N, max_T) bool    — True where entry is valid
    """
    N = len(community_patch_indices)

    # Collect per-community results first so we can determine max_T
    all_indices = []
    all_costs   = []

    for n in range(N):
        home_flat = int(community_patch_indices[n])
        c_row, c_col = divmod(home_flat, W)

        if not (0 <= c_row < H and 0 <= c_col < W):
            all_indices.append(np.array([], dtype=np.int32))
            all_costs.append(np.array([], dtype=np.float32))
            continue

        # Bounding box for the subgraph
        r_min = max(0, c_row - territory_radius)
        r_max = min(H, c_row + territory_radius + 1)
        c_min = max(0, c_col - territory_radius)
        c_max = min(W, c_col + territory_radius + 1)

        sub_nrows = r_max - r_min
        sub_ncols = c_max - c_min
        n_nodes   = sub_nrows * sub_ncols

        home_local = (c_row - r_min) * sub_ncols + (c_col - c_min)

        # Build sparse graph (undirected, average-weight edges)
        rows_idx, cols_idx, data = [], [], []

        for lr in range(sub_nrows):
            for lc in range(sub_ncols):
                gr, gc = lr + r_min, lc + c_min
                node_i = lr * sub_ncols + lc
                wt_i   = walking_time[gr, gc]
                if not np.isfinite(wt_i) or wt_i <= 0:
                    wt_i = 1e9

                for nr, nc in [(gr - 1, gc), (gr, gc - 1)]:
                    if not (0 <= nr < H and 0 <= nc < W):
                        continue
                    if not (r_min <= nr < r_max and c_min <= nc < c_max):
                        continue
                    wt_j = walking_time[nr, nc]
                    if not np.isfinite(wt_j) or wt_j <= 0:
                        wt_j = 1e9
                    weight = 0.5 * (wt_i + wt_j)
                    lnr = nr - r_min
                    lnc = nc - c_min
                    node_j = lnr * sub_ncols + lnc
                    rows_idx += [node_i, node_j]
                    cols_idx += [node_j, node_i]
                    data     += [weight, weight]

        graph = csr_matrix((data, (rows_idx, cols_idx)), shape=(n_nodes, n_nodes))
        dist  = dijkstra(graph, indices=home_local, directed=False)

        patch_indices = []
        patch_costs   = []

        for lr in range(sub_nrows):
            for lc in range(sub_ncols):
                gr, gc = lr + r_min, lc + c_min

                # Circular territory
                if (gr - c_row) ** 2 + (gc - c_col) ** 2 > territory_radius ** 2:
                    continue
                if not land_mask[gr, gc]:
                    continue
                if gr == c_row and gc == c_col:
                    continue  # skip home patch (community site itself)

                lcd = dist[lr * sub_ncols + lc]
                if np.isinf(lcd):
                    continue

                patch_indices.append(gr * W + gc)
                patch_costs.append(lcd)

        all_indices.append(np.array(patch_indices, dtype=np.int32))
        all_costs.append(np.array(patch_costs,   dtype=np.float32))

    # Determine max_T
    sizes = [len(x) for x in all_indices]
    if max_T is None:
        max_T = max(sizes) if sizes else 1
    else:
        max_T = max(max_T, max(sizes) if sizes else 1)

    # Pack into fixed-size arrays, padding with the last valid entry
    terr_flat  = np.zeros((N, max_T), dtype=np.int32)
    terr_costs = np.zeros((N, max_T), dtype=np.float32)
    terr_mask  = np.zeros((N, max_T), dtype=bool)

    for n in range(N):
        idx = all_indices[n]
        cst = all_costs[n]
        k   = len(idx)
        if k == 0:
            continue
        terr_flat[n, :k]  = idx
        terr_costs[n, :k] = cst
        terr_mask[n, :k]  = True
        # Pad remainder with last valid entry (cost stays 0 — masked out anyway)
        terr_flat[n, k:]  = idx[-1]
        terr_costs[n, k:] = cst[-1]

    return (
        jnp.array(terr_flat,  dtype=jnp.int32),
        jnp.array(terr_costs, dtype=jnp.float32),
        jnp.array(terr_mask,  dtype=bool),
    )


def compute_move_offsets(move_radius_px: int) -> np.ndarray:
    """
    Generate a fixed offset table for move candidate enumeration.

    Returns a (max_C, 2) int16 array of (dr, dc) offsets within move_radius_px.
    This can be added to any (r, c) coordinate to enumerate its candidate neighbours.

    Args:
        move_radius_px: Move radius in pixels (default ~20 for 2km at 100m/px)

    Returns:
        offsets: (max_C, 2) int16 array of (dr, dc) offsets
    """
    offsets = []
    r2 = move_radius_px ** 2
    for dr in range(-move_radius_px, move_radius_px + 1):
        for dc in range(-move_radius_px, move_radius_px + 1):
            if dr == 0 and dc == 0:
                continue  # skip self
            if dr * dr + dc * dc <= r2:
                offsets.append([dr, dc])
    return np.array(offsets, dtype=np.int16)


def dijkstra_single(
    walking_time: np.ndarray,
    land_mask: np.ndarray,
    home_flat: int,
    H: int,
    W: int,
    territory_radius: int = 50,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Single-source Dijkstra for one community (Mobile on-demand recompute).

    Same algorithm as compute_territories() but for a single community.
    Used when a community moves and its territory must be recomputed outside JIT.

    Args:
        walking_time: (H, W) Tobler walking-time raster
        land_mask: (H, W) bool — True where land (walkable)
        home_flat: int — flat index of the community's home patch
        H, W: grid dimensions
        territory_radius: int — radius for territory computation (default 50 px = 5 km)

    Returns:
        terr_flat: (max_T,) int32 — patch indices (sorted by cost, no padding)
        terr_costs: (max_T,) float32 — least-cost distances
        terr_mask: (max_T,) bool — always True (returned array has no invalid entries)
    """
    c_row, c_col = divmod(home_flat, W)

    if not (0 <= c_row < H and 0 <= c_col < W):
        return (
            np.array([], dtype=np.int32),
            np.array([], dtype=np.float32),
            np.array([], dtype=bool),
        )

    # Bounding box
    r_min = max(0, c_row - territory_radius)
    r_max = min(H, c_row + territory_radius + 1)
    c_min = max(0, c_col - territory_radius)
    c_max = min(W, c_col + territory_radius + 1)

    sub_nrows = r_max - r_min
    sub_ncols = c_max - c_min
    n_nodes = sub_nrows * sub_ncols

    home_local = (c_row - r_min) * sub_ncols + (c_col - c_min)

    # Build sparse graph
    rows_idx, cols_idx, data = [], [], []

    for lr in range(sub_nrows):
        for lc in range(sub_ncols):
            gr, gc = lr + r_min, lc + c_min
            node_i = lr * sub_ncols + lc
            wt_i = walking_time[gr, gc]
            if not np.isfinite(wt_i) or wt_i <= 0:
                wt_i = 1e9

            for nr, nc in [(gr - 1, gc), (gr, gc - 1)]:
                if not (0 <= nr < H and 0 <= nc < W):
                    continue
                if not (r_min <= nr < r_max and c_min <= nc < c_max):
                    continue
                wt_j = walking_time[nr, nc]
                if not np.isfinite(wt_j) or wt_j <= 0:
                    wt_j = 1e9
                weight = 0.5 * (wt_i + wt_j)
                lnr = nr - r_min
                lnc = nc - c_min
                node_j = lnr * sub_ncols + lnc
                rows_idx += [node_i, node_j]
                cols_idx += [node_j, node_i]
                data += [weight, weight]

    graph = csr_matrix((data, (rows_idx, cols_idx)), shape=(n_nodes, n_nodes))
    dist = dijkstra(graph, indices=home_local, directed=False)

    # Collect patches
    patch_indices = []
    patch_costs = []

    for lr in range(sub_nrows):
        for lc in range(sub_ncols):
            gr, gc = lr + r_min, lc + c_min

            if (gr - c_row) ** 2 + (gc - c_col) ** 2 > territory_radius ** 2:
                continue
            if not land_mask[gr, gc]:
                continue
            if gr == c_row and gc == c_col:
                continue

            lcd = dist[lr * sub_ncols + lc]
            if np.isinf(lcd):
                continue

            patch_indices.append(gr * W + gc)
            patch_costs.append(lcd)

    return (
        np.array(patch_indices, dtype=np.int32),
        np.array(patch_costs, dtype=np.float32),
        np.ones(len(patch_indices), dtype=bool),  # all entries valid
    )
