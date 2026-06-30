"""LAMAP probability-surface loading for Mobile observations and rewards."""

import jax
import jax.numpy as jnp
import numpy as np
from pathlib import Path
from typing import Optional, Tuple
import glob


def load_lamap_surface(
    period: str,
    data_root: Optional[Path] = None,
) -> Optional[jnp.ndarray]:
    """
    Load the env-aligned LAMAP probability surface for a period.

    Returns an (H, W) float32 array with probabilities in [0, 1], or None if
    no file is found.
    """
    if data_root is None:
        _HERE = Path(__file__).parent
        _REPO = _HERE.parent
        data_root = _REPO / "data" / "sagalassos"

    lamap_dir = Path(data_root) / "lamap_env"

    canonical = lamap_dir / f"LAMAP_{period}_env_aligned.tif"
    if canonical.exists():
        latest_file = canonical
    else:
        # Fallback: timestamped runs
        files = list(lamap_dir.glob(f"*period={period}_*_lamap.tif"))
        if not files:
            return None
        files.sort(key=lambda p: p.stat().st_mtime)
        latest_file = files[-1]

    try:
        import rasterio
        with rasterio.open(latest_file) as src:
            data = src.read(1).astype(np.float32)

        if data.max() > 1.0:
            data = data / data.max()

        return jnp.array(data, dtype=jnp.float32)

    except Exception as e:
        print(f"Warning: Failed to load LAMAP surface from {latest_file}: {e}")
        return None


def load_lamap_surfaces(
    periods: list,
    data_root: Optional[Path] = None,
) -> dict:
    """Load LAMAP surfaces for multiple periods; returns dict period → (H, W) array."""
    surfaces = {}
    for period in periods:
        surface = load_lamap_surface(period, data_root)
        if surface is not None:
            surfaces[period] = surface
            print(f"Loaded LAMAP surface for {period}: shape={surface.shape}")
        else:
            print(f"No LAMAP surface found for {period}")

    return surfaces


def sample_lamap_at_patches(
    lamap_surface: jnp.ndarray,
    patch_indices: jnp.ndarray,
    W: int,
) -> jnp.ndarray:
    """
    Sample LAMAP probability values at community patch locations.

    lamap_surface (H, W), patch_indices (N,) flat indices, W grid width.
    Returns (N,) float32 probability at each location.
    """
    H = lamap_surface.shape[0]

    rows = patch_indices // W
    cols = patch_indices % W

    rows = jnp.clip(rows, 0, H - 1)
    cols = jnp.clip(cols, 0, W - 1)

    lamap_values = lamap_surface[rows, cols]

    return lamap_values


def compute_target_sites_map(
    period: str,
    data_root: Optional[Path] = None,
) -> Optional[jnp.ndarray]:
    """
    Load the binary site map (True where sites exist) for the F1 metric.

    Returns an (H, W) bool array, or None if no file is found.
    """
    if data_root is None:
        _HERE = Path(__file__).parent
        _REPO = _HERE.parent
        data_root = _REPO / "data" / "sagalassos"

    label_file = Path(data_root) / "labels_env" / f"{period}_labels_env.tif"

    if not label_file.exists():
        return None

    try:
        import rasterio
        with rasterio.open(label_file) as src:
            data = src.read(1)

        sites_map = data > 0  # True where site ID > 0

        return jnp.array(sites_map, dtype=bool)

    except Exception as e:
        print(f"Warning: Failed to load label map from {label_file}: {e}")
        return None


def compute_distance_map(
    sites_map: jnp.ndarray,
    max_distance: float = 50.0,
) -> jnp.ndarray:
    """
    Manhattan distance (pixels) from each patch to the nearest site.

    sites_map (H, W) bool; returns (H, W) float32 clipped to max_distance.
    """
    H, W = sites_map.shape

    rows = jnp.arange(H)
    cols = jnp.arange(W)
    r_grid, c_grid = jnp.meshgrid(rows, cols, indexing='ij')

    site_rows, site_cols = jnp.where(sites_map)

    if site_rows.shape[0] == 0:
        return jnp.full((H, W), max_distance, dtype=jnp.float32)

    def min_distance_to_sites(r, c):
        dr = jnp.abs(r - site_rows)
        dc = jnp.abs(c - site_cols)
        d = dr + dc
        return jnp.min(d)

    distance_map = jax.vmap(jax.vmap(min_distance_to_sites))(r_grid, c_grid)
    distance_map = jnp.clip(distance_map, 0, max_distance)

    return distance_map.astype(jnp.float32)
