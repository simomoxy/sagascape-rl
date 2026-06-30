# Data

This repository **ships no GIS data**. The code runs out of the box on
synthetic data (`--smoke`); the real-landscape runs require GIS rasters that
you supply under this directory.

## Why no data is bundled

The environment inherits its landscape from the original **SAGAscape** model
(Boogers & Daems, 2022, *Journal of Computer Applications in Archaeology*,
DOI [10.5334/jcaa.90](https://journal.caa-international.org/articles/10.5334/jcaa.90)).
That landscape data is published with the original model — obtain it there.

Confirmed archaeological site locations are sensitive and are not
redistributed. The held-out survey additions used for evaluation in the paper
are part of ongoing fieldwork and are available from the authors on reasonable
request.

## Expected layout (for real-landscape runs)

The GIS loader (`env/data.py`, `env/lamap.py`) expects, relative to the repo
root (or a `--data_dir`):

```
data/
  sagalassos/
    features/                     # terrain covariates, 100 m/px GeoTIFFs
      dem.tif  slope.tif  aspect.tif  curvature.tif  water.tif
      <period>_distance_map.tif   # e.g. Achaemenid_Hellenistic_distance_map.tif
    lamap_env/                    # LAMAP suitability surfaces (optional; Mobile/ablation)
      *period=<period>_*_lamap.tif
    labels_env/                   # binary site rasters for held-out F1 (not redistributed)
      <period>_labels_env.tif
  sagascape-sites-EPSG32636.shp   # community/home locations (not redistributed)
```

`<period>` keys used in the paper: `iron_age_archaic` (training) and
`achaemenid_hellenistic` (held-out target).

Without `features/` and the site shapefile, the synthetic `--smoke` path still
runs the full training loop for development and testing.
