# verification

Verification of SPC convective outlooks and related probabilistic severe-weather products (practically perfect hindcasts, machine-learning guidance such as Nadocast) against NCEI Storm Events reports.

Every forecast is verified from exact polygon areas over the whole US domain, and the results are written as tidy CSV files. All scores are computed afterwards from those files, so the expensive geometry runs only once per forecast.

## How it works

1. **Forecast segments.** Each forecast is split into non-overlapping segments, one for each (probability level, CIG level) combination. Together the segments cover the domain exactly once; the area outside every polygon is (0%, CIG 0). Gridded products are first contoured into probability levels and written as polygons.
2. **Observed footprints.** Each report inside the forecast's valid period is buffered by 40 km. The union of those buffers is the observed footprint, built separately for each intensity threshold (EF0+, EF1+, ...; 50+, 56+, ... kt; 1.0+, 1.5+, ... in). The footprints are nested: the EF2+ footprint lies inside the EF1+ footprint.
3. **Areas.** For each segment the verification stores its area (`fcst_area_km2`) and its intersection with each footprint (`intersect_area_km2`); for each forecast, the footprint area (`obs_area_km2`). Every area-based score is a sum of these over any subset of days, regions or segments.

Geometry is done in an equal-area projection (EPSG:5070), snapped to a 1-m grid.

## Notebooks

Run them in this order: convert (only for gridded products), verify, score.

| Notebook | What it does | Input | Output |
| --- | --- | --- | --- |
| `notebooks/convert/do_nadocast_to_geojson.ipynb` | Contours Nadocast GRIB2 probabilities into polygons | Nadocast GRIB2 files | GeoJSON polygons per day and hazard |
| `notebooks/convert/do_cameron_to_geojson.ipynb` | Contours Cameron's PPH/CIG grids into polygons in the PPH file format | daily `YYYYMMDD.json` grids | `{version}/{tornado,wind,hail}/YYYYMMDD1200.geojson` |
| `notebooks/verify/do_verf_outlooks_tidy.ipynb` | Verifies SPC Day-1 outlooks | NAWIPS outlook archive (`.nolyr.geojson`), Storm Events, US outline | tidy CSV files (below) |
| `notebooks/verify/do_verf_pph_tidy.ipynb` | Verifies PPH/CIG polygon files (Chris's, or Cameron's converted grids) | PPH GeoJSON files, Storm Events, US outline | tidy CSV files (below) |
| `notebooks/score/score_outlooks_tidy.ipynb` | Checks, characteristics, scores and intensity charts | the tidy CSV files from a verify run | tables and figures |

Each notebook has a **settings** cell near the top, with a table explaining every setting. Input and output paths are set there; nothing else needs editing. In `do_verf_pph_tidy.ipynb` the choice between Chris's and Cameron's files is the block marked `CHOOSE THE INPUT`.

### Data, not in this repository

- **SPC outlooks:** `/NAWIPS/archive/OUTLOOK/{year}/geojson/` (file names carry the issue time; the latest file for a cycle is used).
- **Storm reports:** NCEI Storm Events "details" files, one per year, from https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/ (use the latest c-date). For a full year include the next year's file too, because the last window ends at 12Z on 1 January.
- **US outline:** `usa_outline.geojson`, the verification domain.
- **PPH and gridded products:** local copies; see each notebook's settings.

## Output files (one folder per product and period)

All hazards are in the same files. Thresholds are values in the `obs_threshold` column, never part of a column name.

| File | One row per | Key columns | Value columns |
| --- | --- | --- | --- |
| `fcst_summary.csv` | day × hazard | date, hazard | product, file, status, valid, expire, issued, forecaster (outlooks), n_features, max_prob, max_cig, domain_km2 |
| `fcst_segments.csv` | day × hazard × segment | date, hazard, seg | prob (%), cig, fcst_area_km2 |
| `intersect_areas.csv` | day × hazard × segment × threshold | date, hazard, seg, obs_threshold | intersect_area_km2 |
| `obs_areas.csv` | day × hazard × threshold | date, hazard, obs_threshold | obs_area_km2, n_reports |
| `obs_reports.csv` | report piece inside the valid period | date, hazard, EVENT_ID | mag, t0, t1, clipped positions, highest prob and cig the piece touches |
| `obs_thresholds.csv` | hazard × threshold | hazard, obs_threshold | units, label, sig (the significant-severe threshold), event_type |
| `run_info.json` | the run | | run time, product, dates, every setting and input file, package versions |

- `seg` links `fcst_segments.csv` to `intersect_areas.csv`.
- Every segment has a row for every threshold (zeros included), so each day's `intersect_area_km2` adds up to its `obs_area_km2`.
- Days with no forecast file appear only in `fcst_summary.csv`, with status `missing`.

## Requirements

Python 3 with numpy, pandas, geopandas, shapely (2.x), matplotlib and requests. The Nadocast converter also uses xarray with cfgrib, pyproj, cartopy, scipy, scikit-learn, seaborn, xesmf and xmltodict. The package versions used for each run are recorded in its `run_info.json`.

## Working with the notebooks in git

Notebooks are committed **without outputs**, so diffs show only code changes and no results or local data end up in the repository. The simplest way to keep it that way is `nbstripout`, which strips outputs automatically on every commit:

```
pip install nbstripout
nbstripout --install        # run once, inside this repository
```

Data, CSV results and figures are excluded by `.gitignore`.
