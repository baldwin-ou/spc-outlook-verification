# verification

Verification of SPC convective outlooks and related probabilistic severe-weather products (practically perfect hindcasts, machine-learning guidance such as Nadocast, SPC's tornado climatology) against storm reports: NCEI Storm Events, or SPC's preliminary reports.

Every forecast is verified from exact polygon areas over the whole US domain, and the results are written as tidy CSV files. All scores are computed afterwards from those files, so the expensive geometry runs only once per forecast.

## How it works

1. **Forecast segments.** Each forecast is split into non-overlapping segments, one for each (probability level, CIG level) combination. Together the segments cover the domain exactly once; the area outside every polygon is (0%, CIG 0). Gridded products are first contoured into probability levels and written as polygons.
2. **Observed footprints.** Each report inside the forecast's valid period is buffered by a radius: 40 km (matching the probability definition, within 25 miles of a point) and 20 km (close to the 40-km grid boxes SPC used for its CIG reference distributions). The union of those buffers is the observed footprint, built separately for each radius and each intensity threshold (EF0+, EF1+, ...; 50+, 56+, ... kt; 1.0+, 1.5+, ... in). The footprints are nested: the EF2+ footprint lies inside the EF1+ footprint.
3. **Report filter.** Each footprint is built twice: from every report (`none`), and from the reports kept by SPC's space/time filter (`spc`: strongest report first, dropping others within 5 mi and 5 min for tornado, 10 mi and 15 min for wind and hail, in the same county).
4. **Areas.** For each segment the verification stores its area (`fcst_area_km2`) and its intersection with each footprint (`intersect_area_km2`); for each footprint, its area (`obs_area_km2`). Every area-based score is a sum of these over any subset of days, regions or segments.

Geometry is done in an equal-area projection (EPSG:5070), snapped to a 1-m grid.

## Notebooks

Run them in this order: convert (only for gridded products), verify, score.

| Notebook | What it does | Input | Output |
| --- | --- | --- | --- |
| `notebooks/convert/do_nadocast_to_geojson.ipynb` | Contours Nadocast GRIB2 probabilities into polygons | Nadocast GRIB2 files | GeoJSON polygons per day and hazard |
| `notebooks/convert/do_cameron_to_geojson.ipynb` | Contours Cameron's PPH/CIG grids into polygons in the PPH file format | daily `YYYYMMDD.json` grids | `{version}/{tornado,wind,hail}/YYYYMMDD1200.geojson` |
| `notebooks/verify/do_verf_outlooks_tidy.ipynb` | Verifies SPC Day 1 outlooks (operational or CondInt) | NAWIPS outlook archive (`.nolyr.geojson`), storm reports, US outline | tidy CSV files (below) |
| `notebooks/verify/do_verf_pph_tidy.ipynb` | Verifies PPH/CIG polygon files (Chris's, or Cameron's converted grids) | PPH GeoJSON files, storm reports, US outline | tidy CSV files (below) |
| `notebooks/verify/do_verf_climo_tidy.ipynb` | Verifies SPC's daily tornado climatology as a forecast, as a reference for skill scores | `torday30_{jjj}_{event}.json` climo files, Storm Events, US outline | tidy CSV files (below) |
| `notebooks/score/score_outlooks_tidy.ipynb` | Checks, characteristics, scores, intensity within CIG levels, and centroids and shapes of forecast areas | the tidy CSV files from a verify run | tables and figures |
| `notebooks/score/summary_figures.ipynb` | Every figure in the PPH/CIG verification summary report, with a data guide to the tidy files and a worked example of slicing them | a `verf_tidy` folder of verify runs (see below) | figures in `verf_tidy/summary_figures/` |

Each notebook has a **settings** cell near the top, with a table explaining every setting. Input and output paths are set there; nothing else needs editing. In `do_verf_pph_tidy.ipynb` the choice between Chris's and Cameron's files is the block marked `CHOOSE THE INPUT`. `REPORT_SOURCE` chooses the reports (`storm_events` or `spc_prelim`) in the outlook and PPH notebooks.

### Data, not in this repository

- **SPC outlooks:** `/NAWIPS/archive/OUTLOOK/{year}/geojson/` (file names carry the issue time; the latest file for a cycle is used).
- **Storm Events:** NCEI Storm Events "details" files, one per year, from https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/ (use the latest c-date). For a full year include the next year's file too, because the last window ends at 12Z on 1 January.
- **SPC preliminary reports:** daily `{YYMMDD}_rpts_{torn,wind,hail}.csv` files from https://www.spc.noaa.gov/climo/reports/, for verifying before Storm Events is published.
- **US outline:** `usa_outline.geojson`, the verification domain.
- **PPH, gridded products and climo files:** local copies; see each notebook's settings.

### The shared `verf_tidy` folder

`summary_figures.ipynb` reads one folder holding the verify runs used in the PPH/CIG summary, plus the few extra files its maps need. This folder can be shared with colleagues together with the notebook; its first section is a data guide that explains every file and column.

| In `verf_tidy` | What it is |
| --- | --- |
| `outlooks_2026_1200/`, `pph_chris_2026_1200/` | 2026 SPC Day 1 outlooks and Chris's PPH (3 Mar – 30 Jun 2026) |
| `condint_2025_1200/`, `pph_cameron_{perfect,target,spccal}_2025/` | 2025 SPC CondInt outlooks and Cameron's three PPH versions |
| `usa_outline.geojson`, `bukovsky_cwa_regions_groups.geojson` | US outline and NWS CWA outlines, for the maps |
| `chris_pph/` | Chris's PPH GeoJSON files (the appendix example uses `tornado/202606171200.geojson`) |

## Output files (one folder per product and period)

All hazards are in the same files. Thresholds are values in the `obs_threshold` column, never part of a column name.

| File | One row per | Key columns | Value columns |
| --- | --- | --- | --- |
| `fcst_summary.csv` | day × hazard | date, hazard | product, file, status, valid, expire, issued, forecaster (outlooks), n_features, max_prob, max_cig, domain_km2 |
| `fcst_segments.csv` | day × hazard × segment | date, hazard, seg | prob (%), cig, fcst_area_km2, cx_km, cy_km, sxx_km2, syy_km2, sxy_km2 |
| `intersect_areas.csv` | day × hazard × report source × filter × radius × segment × threshold | date, hazard, report_source, report_filter, obs_radius_km, seg, obs_threshold | intersect_area_km2 |
| `obs_areas.csv` | day × hazard × report source × filter × radius × threshold | date, hazard, report_source, report_filter, obs_radius_km, obs_threshold | obs_area_km2, n_reports, cx_km, cy_km, sxx_km2, syy_km2, sxy_km2 |
| `obs_reports.csv` | day × hazard × report source × filter × report piece | date, hazard, report_source, report_filter, EVENT_ID | mag, t0, t1, lon_a, lat_a, lon_b, lat_b, kept_spc, prob, cig |
| `obs_thresholds.csv` | hazard × threshold | hazard, obs_threshold | units, label, sig (the significant-severe threshold), event_type |
| `run_info.json` | the run | | run time, product, dates, every setting and input file, package versions |

- `status` is `risk`, `no risk` (an outlook with no contours), `empty file` (a PPH file with no features) or `missing` (no forecast file). Missing days appear only in `fcst_summary.csv`.
- `seg` links `fcst_segments.csv` to `intersect_areas.csv`; segment 0 is the 0% area outside every contour.
- `report_source` is `storm_events` or `spc_prelim`; `report_filter` is `none` or `spc`; `obs_radius_km` is 40 or 20. Each combination is a complete set of rows, so pick one before summing.
- Every segment has a row for every threshold (zeros included), so for one source, filter and radius each day's `intersect_area_km2` adds up to its `obs_area_km2`.
- In `obs_reports.csv`, a tornado track crossing the start or end of the valid period is cut there (`lon_a, lat_a` to `lon_b, lat_b` is the piece kept); `prob` and `cig` are the highest levels the piece touches. Rows with `report_filter == 'spc'` are the reports the filter keeps (`kept_spc`).
- `cx_km, cy_km` are the centroid (km, EPSG:5070) and `sxx_km2, syy_km2, sxy_km2` the second moments about it, per unit area, of each segment or footprint. They combine across pieces that do not overlap, so the centroid and shape of any group of segments can be computed from the rows; see the last section of `score_outlooks_tidy.ipynb`. The climatology notebook does not write these columns yet, and reads Storm Events only.

## Requirements

Python 3 with numpy, pandas, geopandas, shapely (2.x), matplotlib and requests. The Nadocast converter also uses xarray with cfgrib, pyproj, cartopy, scipy, scikit-learn, seaborn, xesmf and xmltodict. The package versions used for each run are recorded in its `run_info.json`.

## Working with the notebooks in git

Notebooks are committed **without outputs**, so diffs show only code changes and no results or local data end up in the repository. The simplest way to keep it that way is `nbstripout`, which strips outputs automatically on every commit:

```
pip install nbstripout
nbstripout --install        # run once, inside this repository
```

Data, CSV results and figures are excluded by `.gitignore`.

This repository is also mirrored on GitHub as `baldwin-ou/spc-outlook-verification`.
