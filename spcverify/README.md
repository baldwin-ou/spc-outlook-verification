# spcverify

Area-based verification of SPC convective outlooks and gridded severe-weather guidance
(Nadocast first). This is layer 1 of SPCbench: archived forecasts are converted once into a
common GeoParquet table, `fcst_polygons`, which the verify step reads for every product.

Status (v0.1.0): adapters, the `fcst_polygons` dataset and a first verify step (segments, CWA
cuts, report footprints, tidy tables) are done and tested on sample files and a synthetic case.

## Install (conda-forge)

The package lives in the `spcverify/` folder of the verification repository (VLab GitLab,
mirrored to GitHub).

    conda create -n spcverify -c conda-forge python=3.12 geopandas shapely pyproj pyarrow xarray cfgrib eccodes netcdf4 pytest ipykernel
    conda activate spcverify
    python -m ipykernel install --user --name spcverify     # makes it a JupyterLab kernel
    cd verification/spcverify
    pip install -e .            # editable: Python reads the code from this folder

Updating is `git pull`; restart the Jupyter kernel afterwards. Run `pip install -e .` again only
when `pyproject.toml` changes (new dependencies or version).

## Configure

Copy `config.example.toml` to `config.toml` and set the archive and dataset paths.

## Convert archived forecasts

    # outlooks: Day 1 1630, 2022-2024 (issue dates)
    python -m spcverify.convert outlook --lead day1 --cycle 1630 --start 2022-01-01 --end 2024-12-31

    # Nadocast (HREF-based main archive), 00Z run, 12Z-12Z window
    python -m spcverify.convert nadocast --source href --run 00 --hours 12-35 \
        --fields tornado wind hail --start 2023-01-01 --end 2025-12-31

A file that fails is logged in `convert_log_*.csv` and the run continues. Converting a forecast
again replaces its earlier rows, so reruns are safe.

## The dataset

    {dataset_root}/fcst_polygons/product=<p>/source=<s>/year=<yyyy>/<yyyy-mm>.parquet

One row per band polygon. Columns are documented in `spcverify/schema.py`. Highlights:

- `layer` prob, cig or cat; `sig` 1 for significant-severe probabilities (Nadocast sig_* fields,
  and outlook hatched SIGN stored as a 10%-and-up probability of significant severe).
- `area_km2, m_x, m_y, m_xx, m_yy, m_xy`: area and spatial moments (km, EPSG:5070). They add
  across rows; `spcverify.geom.ellipse()` turns summed moments into centroid and ellipse.
- `mean_prob, mean_prob2, mf_x, mf_y`: probability moments inside each band. Outlooks use the
  step reading (band level); Nadocast uses the actual grid values.
- `status`: ok, no_area or predictability_too_low (a forecast with nothing drawn is one row with
  empty geometry; everything outside drawn contours counts as 0%).

Read and export in Python:

    from spcverify import io
    g = io.read(root, product="spc_outlook", years=[2024], hazard="torn", cycle="1630")
    io.export_geojson(g[g.valid_start == "2024-05-06 16:30Z"], "case.geojson")

## Verify

Once, prepare the CWA file from the NWS shapefile (CONUS offices, borders simplified at 1 km,
parts under 10 km2 dropped). The verification domain is the union of these CWAs: coastal water,
the Great Lakes and land beyond the borders are not verified.

    python -m spcverify.prep cwa --shapefile ~/datasets/w_16ap26/w_16ap26.shp

Verify converted forecasts against the SPC severe database (`svrdb_dir` in config.toml):

    python -m spcverify.verify --product spc_outlook --lead day1 --cycle 1630 --start 2022-01-01 --end 2024-12-31

Tables go to `{dataset_root}/tables/<table>/product=/source=/lead=/year=/<cycle>.parquet`
(`obs_areas` by report source and month). Rerunning a forecast replaces its rows.

- `fcst_summary`: one row per forecast (max levels, number of segments).
- `fcst_segments`: probability band x CIG x hatched flag x CWA (or categorical level x CWA):
  area, spatial moments, band mean_prob / mean_prob2. Segments tile the domain.
- `intersect_areas`: segment x report filter x radius x threshold, km2 of report footprint
  inside the segment (zeros left out).
- `obs_areas`: footprint area (inside the domain) per CWA and for the whole domain (`cwa = "all"`, with the
  report count), once per valid window.
- `obs_reports`: report pieces in the window with their CWA and the highest levels they touch.

Every score is a sum of these rows: over segments, the footprint areas add up to the domain
footprint, and over CWAs to the `all` row (checked in `tests/test_verify.py`).

## Rules the outlook adapter follows

Probabilities from the hazard file; SIGN/CIG from the partner sig*/cig* file (main file only if no
partner exists); features identified by LABEL, never DN; times from VALID/EXPIRE/ISSUE inside the
file; canonical cycles that do not shift with daylight saving time (day2 0600/1730,
day3 0730/1930, days 4-8 1000/2130); the latest reissue is used.

## Tests

    SPCV_OUTLOOK_SAMPLES=/path/to/outlook_examples SPCV_NADOCAST_SAMPLE=/path/to/nadocast_..._tornado_....grib2 \
        python -m pytest -q tests

`tests/test_verify.py` needs no data files.
