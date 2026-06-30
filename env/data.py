"""GIS raster, community, and feature loading; builds SAGAParams from data."""

import numpy as np
import pandas as pd
import rasterio
import rasterio.warp
import rasterio.crs
import jax
import jax.numpy as jnp
from pathlib import Path
from typing import List, Optional
import warnings
import geopandas as gpd

# Territory size cap (None = use full territory)
MAX_T_CAP = None


_HERE = Path(__file__).parent
_REPO = _HERE.parent
_SAGA_DATA = _REPO / "Sagascape" / "data"


def _load_asc(path: str | Path, nodata: float = -9999.0) -> np.ndarray:
    """Load an ASC raster into a float32 array; nodata → 0."""
    with rasterio.open(path) as src:
        arr = src.read(1).astype(np.float32)
        if src.nodata is not None:
            arr[arr == src.nodata] = 0.0
    arr[arr < 0] = 0.0
    return arr

def _adapted_fertility(fertility: np.ndarray) -> np.ndarray:
    """Scale fertility values (matches Sagascape adapted_fertility)."""
    out = np.where(fertility > 3.5, 3.5, fertility * 2.8 / 3.5)
    return np.where(fertility == 0, 0.0, out).astype(np.float32)


def _load_rasters(self) -> None:
    """Load GIS rasters; fall back to synthetic data if unavailable."""
    try:
        altitude = _load_asc(_SAGA_DATA / "Altitude.asc")
        raw_fert = _load_asc(_SAGA_DATA / "Fertility_K.asc")
        fertility_K = _adapted_fertility(raw_fert)
        forest_max = _load_asc(_SAGA_DATA / "ForestMax.asc")
        forest_A = _load_asc(_SAGA_DATA / "ForestA.asc")
        forest_B = _load_asc(_SAGA_DATA / "ForestB.asc")
        clay_raw = _load_asc(_SAGA_DATA / "Clay content_kg_per_ha.asc") / 1000.0
        walking_time = _load_asc(_SAGA_DATA / "Tobler_EPSG32636.asc")
        walking_time = np.where(walking_time <= 0, 1.0, walking_time)
        water = _load_asc(_SAGA_DATA / "lakesAndRiversRasterized.asc")
        land_mask = water < 0
        print(f"Rasters loaded: shape={altitude.shape}")
    except Exception as e:
        warnings.warn(f"Could not load GIS rasters ({e}); using synthetic data.")
        H, W = 100, 100
        altitude = np.random.uniform(300, 2000, (H, W)).astype(np.float32)
        fertility_K = np.random.uniform(0, 3.5, (H, W)).astype(np.float32)
        forest_max = np.random.uniform(50, 200, (H, W)).astype(np.float32)
        forest_A = np.random.uniform(1, 50, (H, W)).astype(np.float32)
        forest_B = np.random.uniform(0.01, 0.1, (H, W)).astype(np.float32)
        clay_raw = np.random.uniform(0, 5, (H, W)).astype(np.float32)
        walking_time = np.ones((H, W), dtype=np.float32)
        land_mask = np.zeros((H, W), dtype=bool)
        
    return altitude, raw_fert, fertility_K, forest_max, forest_A, forest_B, clay_raw, walking_time, water, land_mask 


# Maps period presence column → settlement-type column in the DB
_PERIOD_SETTLE_COL = {
    "EIA":          "EIA Settlement",
    "ARCHAIC":      "ARC SETTLEMENT",
    "ACHAEMENID":   "ACHA SETTLEMENT",
    "HELLENISTIC":  "HELL SETTLMENT",
    "ROM IMPERIAL": "R IMP SETTLEMENT",
    "L ANTIQUE":    "L ANT SETTLEMENT",
    "BYZANTINE":    "BYZ SETTLMENT",
    "OTTOMAN":      "OTTO SETTLEMENT",
}

# Maps settlement-type string → (mean_pop, std_pop)
_SETTLE_POP = {
    "hamlet":           (50,   10),
    "small village":    (200,  50),
    "village":          (500,  100),
    "secondary centre": (750,  150),
    "town":             (1000, 200),
}
_SETTLE_DEFAULT_POP = (100, 20)   # farm, production site, necropolis, unknown


def _draw_population(settle_type, rng: np.random.Generator) -> int:
    """Draw stochastic population from the settlement-type distribution."""
    key = str(settle_type).strip().lower() if pd.notna(settle_type) else ""
    mu, sigma = _SETTLE_POP.get(key, _SETTLE_DEFAULT_POP)
    return max(1, int(round(rng.normal(mu, sigma))))


def load_community_data(rng: np.random.Generator | None = None,
                        data_root: Path | str | None = None) -> dict:
    """
    Load the 32 ABM communities from the SAGAscape shapefile.

    16 IA communities active from tick 0, 6 ACH joining at tick 450,
    10 HELL at tick 650.

    Returns a dict with keys: patch_indices (32,) int32, start_ticks (32,) int32,
    populations (32,) float32, settle_types list[str], site_names list[str].
    """
    _SHP_START_TICKS = {"IA": 0, "ACH": 450, "HELL": 650}

    if rng is None:
        rng = np.random.default_rng()

    root      = Path(data_root) if data_root else _REPO
    saga_data = root / "Sagascape" / "data"
    shp_path  = saga_data / "sagascape-sites-EPSG32636.shp"

    gdf = gpd.read_file(shp_path)

    with rasterio.open(saga_data / "Altitude.asc") as src:
        transform = src.transform
        H, W = src.shape

    patch_indices = []
    start_ticks   = []
    populations   = []
    settle_types  = []
    site_names    = []

    for _, row in gdf.iterrows():
        x, y = row.geometry.x, row.geometry.y
        col = int((x - transform.c) / transform.a)
        r   = int((y - transform.f) / transform.e)
        col = max(0, min(col, W - 1))
        r   = max(0, min(r,   H - 1))

        start = _SHP_START_TICKS.get(str(row["Start"]).strip(), 0)
        stype = str(row["Type"]).strip().lower() if pd.notna(row["Type"]) else "unknown"

        patch_indices.append(r * W + col)
        start_ticks.append(start)
        populations.append(_draw_population(stype, rng))
        settle_types.append(stype)
        site_names.append(str(row["Site"]))

    print(f"  Loaded {len(patch_indices)} communities from shapefile "
          f"(IA={sum(t==0 for t in start_ticks)}, "
          f"ACH={sum(t==450 for t in start_ticks)}, "
          f"HELL={sum(t==650 for t in start_ticks)})")

    return {
        "patch_indices": jnp.array(patch_indices, dtype=jnp.int32),
        "start_ticks":   jnp.array(start_ticks,   dtype=jnp.int32),
        "populations":   jnp.array(populations,   dtype=jnp.float32),
        "settle_types":  settle_types,
        "site_names":    site_names,
    }


def load_community_data_from_db(period_start_ticks: dict | None = None,
                                rng: np.random.Generator | None = None,
                                data_root: Path | str | None = None) -> dict:
    """
    Load community locations from the full survey database (289 sites).
    Used for Mobile period-evolution initialisation, not for Stationary.

    Returns a dict with the same keys as load_community_data.
    """
    if period_start_ticks is None:
        period_start_ticks = {
            "EIA":          0,
            "ARCHAIC":      0,
            "ACHAEMENID":   450,
            "HELLENISTIC":  650,
            "ROM IMPERIAL": 800,
            "L ANTIQUE":    1000,
            "BYZANTINE":    1150,
            "OTTOMAN":      1350,
        }
    if rng is None:
        rng = np.random.default_rng()

    root      = Path(data_root) if data_root else _REPO
    saga_data = root / "Sagascape" / "data"
    db_path   = root / "data" / "sagalassos" / "meta" / "Saga_site_database.xlsx"
    df = pd.read_excel(db_path)

    with rasterio.open(saga_data / "Altitude.asc") as src:
        transform = src.transform
        H, W = src.shape

    east  = pd.to_numeric(df["LOCATION E"], errors="coerce").values
    north = pd.to_numeric(df["LOCATION N"], errors="coerce").values
    cols  = ((east  - transform.c) / transform.a)
    rows  = ((north - transform.f) / transform.e)

    patch_indices = []
    start_ticks   = []
    populations   = []
    settle_types  = []
    site_names    = []

    for i in range(len(df)):
        row, col = rows[i], cols[i]
        if np.isnan(row) or np.isnan(col):
            continue
        row, col = int(row), int(col)
        if not (0 <= row < H and 0 <= col < W):
            continue

        site_start  = None
        settle_type = None
        for period_col, tick in period_start_ticks.items():
            if period_col not in df.columns:
                continue
            val = df[period_col].iloc[i]
            if pd.notna(val) and val > 0:
                site_start = tick
                settle_col = _PERIOD_SETTLE_COL.get(period_col)
                settle_type = df[settle_col].iloc[i] if settle_col in df.columns else None
                break

        if site_start is None:
            continue

        patch_indices.append(row * W + col)
        start_ticks.append(site_start)
        populations.append(_draw_population(settle_type, rng))
        settle_types.append(str(settle_type) if pd.notna(settle_type) else "unknown")
        site_names.append(str(df["SITE NAME"].iloc[i]) if "SITE NAME" in df.columns else "")

    return {
        "patch_indices": jnp.array(patch_indices, dtype=jnp.int32),
        "start_ticks":   jnp.array(start_ticks,   dtype=jnp.int32),
        "populations":   jnp.array(populations,   dtype=jnp.float32),
        "settle_types":  settle_types,
        "site_names":    site_names,
    }


_FEATURES_DATA = _REPO / "data" / "sagalassos" / "features"

# Maps feature name → filename in _FEATURES_DATA
_FEATURE_FILES = {
    "dem":                              "dem.tif",
    "aspect":                           "aspect.tif",
    "slope":                            "slope.tif",
    "curvature":                        "curvature.tif",
    "water":                            "water.tif",
    "hell_distance_to_road":            "hell_distance_to_road.tif",
    "roman_distance_to_road":           "roman_distance_to_road.tif",
    "Achaemenid_Hellenistic_distance_map": "Achaemenid_Hellenistic_distance_map.tif",
    "Roman_Imperial_distance_map":      "Roman_Imperial_distance_map.tif",
    "Late_Antique_distance_map":        "Late_Antique_distance_map.tif",
    "Byzantine_distance_map":           "Byzantine_distance_map.tif",
}


def get_period_features(period: str, bands: List[str] = None,
                        use_historic_data: bool = True) -> List[str]:
    """Return ordered list of feature names for a given period."""
    if bands is None:
        bands = ["dem", "aspect", "slope", "curvature", "water"]

    if not use_historic_data:
        return bands

    additional = {
        "achaemenid_hellenistic": ["hell_distance_to_road",
                                   "Achaemenid_Hellenistic_distance_map"],
        "roman_imperial":         ["hell_distance_to_road", "roman_distance_to_road",
                                   "Roman_Imperial_distance_map"],
        "late_antique":           ["hell_distance_to_road", "roman_distance_to_road",
                                   "Late_Antique_distance_map"],
        "byzantine":              ["hell_distance_to_road", "roman_distance_to_road",
                                   "Byzantine_distance_map"],
        "ottoman":                ["hell_distance_to_road", "roman_distance_to_road",
                                   "Byzantine_distance_map"],
        "late_prehistory":        [],
        "iron_age_archaic":       [],
    }

    if period not in additional:
        raise ValueError(f"Unknown period '{period}'. Choose from: {list(additional)}")
    return bands + additional[period]


def _resample_to_sim_grid(src_path: Path, dst_transform, dst_shape,
                          dst_crs) -> np.ndarray:
    """Load a single-band TIF and resample to the simulation grid."""
    H, W = dst_shape
    dst = np.zeros((H, W), dtype=np.float32)
    with rasterio.open(src_path) as src:
        rasterio.warp.reproject(
            source=rasterio.band(src, 1),
            destination=dst,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            resampling=rasterio.warp.Resampling.bilinear,
        )
        nodata = src.nodata
    if nodata is not None:
        dst[dst == nodata] = 0.0
    dst[~np.isfinite(dst)] = 0.0
    return dst.reshape(-1)   # (H*W,)


def load_features(period: str = "roman_imperial",
                  use_historic_data: bool = True,
                  data_root: Path | str | None = None) -> tuple[jnp.ndarray, List[str]]:
    """
    Load and resample observation features for a period to the simulation
    grid (100 m, shape from Altitude.asc).

    Returns:
        features  : jnp.ndarray of shape (n_bands, H*W) float32
        band_names: list of feature names in band order
    """
    band_names    = get_period_features(period, use_historic_data=use_historic_data)
    root          = Path(data_root) if data_root else _REPO
    saga_data     = root / "Sagascape" / "data"
    features_data = root / "data" / "sagalassos" / "features"

    with rasterio.open(saga_data / "Altitude.asc") as ref:
        dst_crs       = rasterio.crs.CRS.from_epsg(32636)
        dst_transform = ref.transform
        dst_shape     = ref.shape

    arrays = []
    for name in band_names:
        path = features_data / _FEATURE_FILES[name]
        arrays.append(_resample_to_sim_grid(path, dst_transform, dst_shape, dst_crs))

    features = np.stack(arrays, axis=0)   # (n_bands, H*W)
    return jnp.array(features, dtype=jnp.float32), band_names


def _compute_growth_rates(
    original_fertility: np.ndarray,
    regeneration_time: float,
    reserve: float,
) -> np.ndarray:
    """Verhulst logistic growth rates (mirrors Sagascape setup_regeneration())."""
    rates = np.zeros_like(original_fertility)
    K = original_fertility
    mask = K > reserve
    base = 99.0 * K[mask] / reserve - 99.0
    valid = base > 0
    # np.where on a 2D array returns (row_indices, col_indices)
    mask_rows, mask_cols = np.where(mask)
    rates[mask_rows[valid], mask_cols[valid]] = base[valid] ** (-1.0 / regeneration_time)
    return rates

def _compute_growth_rates_jax(K, regen_time, reserve):
    base = 99.0 * K / reserve - 99.0
    valid = (K > reserve) & (base > 0)
    return jnp.where(valid, base ** (-1.0 / regen_time), 0.0)


def _load_lamap_flat(period: str, data_root, H: int, W: int) -> jnp.ndarray:
    """Load LAMAP surface for period, flattened to (H*W,); ones if unavailable."""
    from .lamap import load_lamap_surface
    surface = load_lamap_surface(period, data_root)
    if surface is None:
        print(f"  LAMAP: no surface found for '{period}', using ones (no spatial bias)")
        return jnp.ones(H * W, dtype=jnp.float32)
    if surface.shape != (H, W):
        import jax.image
        surface = jax.image.resize(surface[None, ..., None], (1, H, W, 1), method="linear")[0, :, :, 0]
    print(f"  LAMAP: loaded '{period}' surface {surface.shape} min={float(surface.min()):.3f} max={float(surface.max()):.3f}")
    return surface.flatten()


def build_params_from_gis(
    period: str = "roman_imperial",
    initial_tick: int = 800,
    territory_radius: int = 50,
    use_historic_data: bool = True,   # True: add road/city distance features to obs
                                      # False: SAGAscape 1:1 reproduction (DEM only)
    # Mobile: movement + colonisation
    expansion_factor: float = 2.0,    # N_max = N_start × expansion_factor
    move_radius_px: int = 20,         # move radius in pixels (default 2km at 100m/px)
    # SAGAscape calibration defaults
    bad_harvest_interval: float = 5.0,
    gpg_factor: float = 6.0 / (6.0 - 1.0),  # grain-per-grain-yield / (yield - 1) = 1.2
    clay_threshold: float = 0.5,
    regeneration_time: float = 2.0,  # 2-3 years regeneration (low/intermediate scenarios)
    regeneration_reserve: float = 0.5,
    wood_security_factor: float = 1.0,  # >1.0: wood headroom above requirement
    clay_security_factor: float = 1.0,  # >1.0: clay headroom above requirement
    agriculture_days: int = 250,  # 250-day agricultural season (Columella limit)
    forest_regrowth_lag: int = 6,  # years before fields revert to forest
    active_percentage: float = 10.0,  # low scenario: 10% (intermediate: 25%)
    use_fire: bool = True,
    min_wood_for_fire: float = 0.72,
    kgs_wood_per_kg_clay: float = 0.29,
    seed: int = 0,
    population_scale: float = 1.0,
    data_root: Path | str | None = None,
    use_lamap: bool = False,  # load LAMAP as harvest efficiency multiplier
):
    """
    Load all GIS rasters, compute territories, and return
    (params, features, community_info) ready for reset() + step().

    use_historic_data=False reproduces vanilla SAGAscape (DEM-only observations).
    use_historic_data=True adds period-appropriate road/city distance features.

    data_root: override repo root for GIS data. Defaults to the repo containing
               this file. Structure must mirror the repo: Sagascape/data/,
               data/sagalassos/meta/, data/sagalassos/features/.

    Mobile: expansion_factor and move_radius_px control community lifecycle.
            N_max = N_start × expansion_factor; move_radius_px = max movement
            per tick in pixels.

    Returns
    -------
    params         : SAGAParams
    features       : jnp.ndarray (n_bands, H*W) -- pass to observe()
    community_info : dict  settle_types, populations
    """
    from .territory import compute_territories, compute_move_offsets
    from .sagascape_env_jax import SAGAParams

    root      = Path(data_root) if data_root else _REPO
    saga_data = root / "Sagascape" / "data"

    print("Loading rasters...")
    altitude = _load_asc(saga_data / "Altitude.asc")
    raw_fert = _load_asc(saga_data / "Fertility_K.asc")
    fertility_K = _adapted_fertility(raw_fert)
    forest_max  = _load_asc(saga_data / "ForestMax.asc")
    forest_A    = _load_asc(saga_data / "ForestA.asc")
    forest_B    = _load_asc(saga_data / "ForestB.asc")
    clay_raw    = _load_asc(saga_data / "Clay content_kg_per_ha.asc") / 1000.0  # kg/ha → tonnes/ha
    walking_time = _load_asc(saga_data / "Tobler_EPSG32636.asc")
    walking_time = np.where(walking_time <= 0, 1.0, walking_time)
    water       = _load_asc(saga_data / "lakesAndRiversRasterized.asc")
    fire_return_rate = _load_asc(saga_data / "fire_return_rate.asc") \
        if (saga_data / "fire_return_rate.asc").exists() \
        else np.ones_like(altitude) * 100.0

    H, W = altitude.shape
    land_mask_2d = (water < 0) | (water == 0)

    land_flat    = land_mask_2d.reshape(-1)
    fert_flat    = jnp.array((fertility_K * land_mask_2d).reshape(-1), dtype=jnp.float32)
    forest_max_f = jnp.array((forest_max  * land_mask_2d).reshape(-1), dtype=jnp.float32)
    forest_A_f   = jnp.array((forest_A   * land_mask_2d).reshape(-1), dtype=jnp.float32)
    forest_B_f   = jnp.array((forest_B   * land_mask_2d).reshape(-1), dtype=jnp.float32)
    clay_raw_f   = jnp.array(clay_raw.reshape(-1),                     dtype=jnp.float32)
    frr_flat     = jnp.array(fire_return_rate.reshape(-1),             dtype=jnp.float32)

    print("Loading community data...")
    comm = load_community_data(rng=np.random.default_rng(seed), data_root=root)
    patch_indices = comm["patch_indices"]
    start_ticks   = comm["start_ticks"]
    population    = comm["populations"] * population_scale
    N = len(patch_indices)
    N_max = int(N * expansion_factor)
    print(f"  {N} communities loaded.")
    print(f"  Mobile: N_max = {N_max} (expansion_factor={expansion_factor})")

    print("Computing territories (Dijkstra)...")
    terr_flat, terr_costs, terr_mask = compute_territories(
        walking_time=walking_time,
        land_mask=land_mask_2d,
        community_patch_indices=np.array(patch_indices),
        H=H, W=W,
        territory_radius=territory_radius,
    )
    max_T = terr_flat.shape[1]
    print(f"  max_T = {max_T}")

    # Cap territory size if MAX_T_CAP is set (None = no cap)
    if MAX_T_CAP is not None and max_T > MAX_T_CAP:
        print(f"  CAPPING max_T from {max_T} → {MAX_T_CAP}")
        terr_flat  = terr_flat[:, :MAX_T_CAP]
        terr_costs = terr_costs[:, :MAX_T_CAP]
        terr_mask  = terr_mask[:, :MAX_T_CAP]
        max_T      = MAX_T_CAP
    else:
        print(f"  Using full territory (max_T = {max_T})")

    # Mobile: resize territory arrays to N_max (pad with last valid entry)
    terr_flat_padded  = np.zeros((N_max, max_T), dtype=np.int32)
    terr_costs_padded = np.zeros((N_max, max_T), dtype=np.float32)
    terr_mask_padded  = np.zeros((N_max, max_T), dtype=bool)
    terr_flat_padded[:N]  = terr_flat
    terr_costs_padded[:N] = terr_costs
    terr_mask_padded[:N]  = terr_mask
    # Extra slots: copies of the last community's territory (overwritten when colonised)
    terr_flat_padded[N:]  = terr_flat[-1]
    terr_costs_padded[N:] = terr_costs[-1]
    terr_mask_padded[N:]  = terr_mask[-1]
    terr_flat  = jnp.array(terr_flat_padded,  dtype=jnp.int32)
    terr_costs = jnp.array(terr_costs_padded, dtype=jnp.float32)
    terr_mask  = jnp.array(terr_mask_padded,  dtype=bool)

    # Mobile: move candidate offsets
    print(f"Computing move offsets (radius={move_radius_px} px = {move_radius_px*100} m)...")
    move_offsets_arr = compute_move_offsets(move_radius_px)
    max_C = move_offsets_arr.shape[0]
    print(f"  max_C = {max_C} candidate neighbours")
    move_offsets = jnp.array(move_offsets_arr, dtype=jnp.int16)

    # Flatten Tobler raster for candidate cost approximation
    tobler_flat = jnp.array(walking_time.reshape(-1), dtype=jnp.float32)

    # Sample elevation at each community's settlement patch
    altitude_flat = altitude.reshape(-1)
    community_elevation = altitude_flat[patch_indices]  # (N,) elevation at each settlement

    act_pct       = active_percentage
    food_req      = population * 365.0 * 1.25 / 1000.0  # 1.25 kg/day, in tonnes
    wood_req      = population * (365.0 * 1.25 + 0.0661 * community_elevation) / 695.0  # per-community elevation adjustment
    clay_req      = population * 5.0 / 1000.0  # 5 kg/year, in tonnes
    workdays_base = population * act_pct / 100.0 * 365.0
    food_wd_base  = population * act_pct / 100.0 * float(agriculture_days)

    # Mobile: resize community-level arrays to N_max (pad with zeros)
    food_req_padded      = np.zeros(N_max, dtype=np.float32)
    wood_req_padded      = np.zeros(N_max, dtype=np.float32)
    clay_req_padded      = np.zeros(N_max, dtype=np.float32)
    workdays_base_padded = np.zeros(N_max, dtype=np.float32)
    food_wd_base_padded  = np.zeros(N_max, dtype=np.float32)
    start_tick_padded    = np.full(N_max, 9999, dtype=np.int32)  # Inactive by default
    start_patch_padded   = np.zeros(N_max, dtype=np.int32)
    population_padded    = np.zeros(N_max, dtype=np.float32)

    food_req_padded[:N]      = food_req
    wood_req_padded[:N]      = wood_req
    clay_req_padded[:N]      = clay_req
    workdays_base_padded[:N] = workdays_base
    food_wd_base_padded[:N]  = food_wd_base
    start_tick_padded[:N]    = start_ticks
    start_patch_padded[:N]   = patch_indices
    population_padded[:N]    = population

    food_req      = jnp.array(food_req_padded,      dtype=jnp.float32)
    wood_req      = jnp.array(wood_req_padded,      dtype=jnp.float32)
    clay_req      = jnp.array(clay_req_padded,      dtype=jnp.float32)
    clay_raw      = clay_raw_f  # Spatial raster (H*W,), not per-community
    workdays_base = jnp.array(workdays_base_padded, dtype=jnp.float32)
    food_wd_base  = jnp.array(food_wd_base_padded,  dtype=jnp.float32)
    start_ticks   = jnp.array(start_tick_padded,    dtype=jnp.int32)
    start_patch   = jnp.array(start_patch_padded,   dtype=jnp.int32)
    population    = jnp.array(population_padded,    dtype=jnp.float32)

    growth_rates = _compute_growth_rates_jax(
        fert_flat,
        jnp.float32(regeneration_time),
        jnp.float32(regeneration_reserve),
    )
    regen_time_arr = jnp.full(H * W, regeneration_time, dtype=jnp.float32)
    regen_res_arr  = jnp.full(H * W, regeneration_reserve, dtype=jnp.float32)

    # Observation features are an optional augmentation and are not consumed by
    # the released training or validation paths; skip them if the derived
    # rasters are absent (e.g. running on the original SAGAscape data alone).
    features, band_names = None, []
    if (root / "data" / "sagalassos" / "features").exists():
        print("Loading features...")
        features, band_names = load_features(period, use_historic_data=use_historic_data, data_root=root)
        print(f"  {len(band_names)} bands: {band_names}")

    print("Done.")
    params = SAGAParams(
        H=H, W=W,
        population=population,
        growth_rates=growth_rates,
        bad_harvest_interval=jnp.float32(bad_harvest_interval),
        terr_flat=terr_flat,
        terr_costs=terr_costs,
        terr_mask=terr_mask,
        food_req=food_req,
        wood_req=wood_req,
        clay_req=clay_req,
        clay_raw=clay_raw,
        original_fertility=fert_flat,
        land_mask=jnp.array(land_flat, dtype=bool),
        forest_max=forest_max_f,
        forest_A=forest_A_f,
        forest_B=forest_B_f,
        workdays_base=workdays_base,
        food_workdays_base=food_wd_base,
        gpg_factor=jnp.float32(gpg_factor),
        clay_threshold=jnp.float32(clay_threshold),
        wood_security_factor=jnp.float32(wood_security_factor),
        clay_security_factor=jnp.float32(clay_security_factor),
        regeneration_time=regen_time_arr,
        regeneration_reserve=regen_res_arr,
        agriculture_days=jnp.float32(agriculture_days),
        forest_regrowth_lag=jnp.full(H * W, float(forest_regrowth_lag), dtype=jnp.float32),
        active_percentage=jnp.full(N_max, act_pct, dtype=jnp.float32),
        use_fire=use_fire,
        fire_return_rate=frr_flat,
        min_wood_for_fire=jnp.float32(min_wood_for_fire),
        kgs_wood_per_kg_clay=jnp.float32(kgs_wood_per_kg_clay),
        start_tick=start_ticks,
        start_patch_idx=start_patch,
        # Mobile: movement + colonisation
        N_max=N_max,
        expansion_factor=jnp.float32(expansion_factor),
        move_radius_px=move_radius_px,
        move_work_cost=jnp.float32(0.15),
        colonise_work_cost=jnp.float32(0.30),
        daughter_fraction=jnp.float32(0.30),
        abandon_threshold=jnp.float32(0.8),
        abandon_deficit_streak=3,
        colonise_threshold=jnp.float32(0.7),
        colonise_surplus_mult=jnp.float32(1.5),
        colonise_cooldown_ticks=50,
        colonise_extended_range_mult=jnp.float32(2.0),
        move_offsets=move_offsets,
        tobler_flat=tobler_flat,
        lamap_flat=_load_lamap_flat(period, data_root, H, W) if use_lamap else jnp.ones(H * W, dtype=jnp.float32),
    )
    return params, features, {"settle_types": comm["settle_types"],
                               "populations":  comm["populations"]}