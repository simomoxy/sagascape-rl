# Data

This repository **ships no GIS data**. The code runs out of the box on
synthetic data (`--smoke`). Real-landscape runs and the NetLogo validation
require data you place yourself.

## Core landscape — original SAGAscape data (public)

The environment's dynamics (fertility, forest regeneration, clay, walking
cost) are read from the original **SAGAscape** landscape, published with the
model by Boogers & Daems (2022, *Journal of Computer Applications in
Archaeology*, DOI
[10.5334/jcaa.90](https://journal.caa-international.org/articles/10.5334/jcaa.90)).
Obtain that data from the original SAGAscape distribution and place it in a
`Sagascape/data/` subdirectory at the repository root (i.e.
`sagascape-rl/Sagascape/data/`, a `Sagascape/` folder alongside `env/` and
`data/`, distinct from this `data/sagalassos/` tree):

```
sagascape-rl/Sagascape/data/
  Altitude.asc
  Fertility_K.asc
  ForestMax.asc  ForestA.asc  ForestB.asc
  Clay content_kg_per_ha.asc
  Tobler_EPSG32636.asc
  lakesAndRiversRasterized.asc
  sagascape-sites-EPSG32636.{shp,shx,dbf,prj,cpg}   # 32 community locations
```

With this in place, real-landscape training (`run_stationary.py` /
`run_mobile.py` without `--smoke`) and the NetLogo validation
(`validation/netlogo_validation.py`, `tests/test_netlogo_validation.py`) run.

## Optional derived rasters (not redistributed)

Per-period observation features and LAMAP suitability surfaces are read from
`data/sagalassos/` when present. They are an optional observation augmentation
(not used by the released training or validation paths) plus, for the held-out
evaluation in the paper, confirmed site rasters. These derive from ongoing
survey work and confirmed site locations and are **not redistributed**; they
are available from the authors on reasonable request. Expected layout:

```
data/sagalassos/
  features/      # dem.tif, slope.tif, aspect.tif, curvature.tif, water.tif, *_distance_map.tif
  lamap_env/     # LAMAP suitability surfaces (Mobile / LAMAP-control)
  labels_env/    # binary site rasters for held-out F1 (not redistributed)
```

Period keys used in the paper: `iron_age_archaic` (training) and
`achaemenid_hellenistic` (held-out target).
