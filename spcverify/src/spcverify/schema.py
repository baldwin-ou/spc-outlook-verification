"""
The fcst_polygons table: one row per forecast band polygon, for every product.

Column meanings
  product        'spc_outlook' or 'nadocast' (later: other guidance)
  version        e.g. 'nawips_geojson' for outlooks, '2022_models' for Nadocast
  source         guidance source: 'spc' for outlooks; 'href' or 'refs' for Nadocast
  field          what the polygons describe: hazard file name for outlooks
                 (torn, wind, hail, prob, cat), Nadocast field (tornado, sig_wind_adj, ...)
  hazard         torn, wind, hail or any
  layer          prob (probability band), cig (CIG level) or cat (categorical level)
  sig            1 if the forecast event is significant severe (Nadocast sig_* fields,
                 outlook hatched SIGN = 10% probability of significant severe), else 0
  lead           day1 ... day8 for outlooks; for guidance, the run's days ahead of valid_start
  cycle          canonical outlook cycle (e.g. 1630) or guidance run with hours (e.g. t00z_f12-35)
  cycle_label    the label in the file name, as written
  issue_time     outlook ISSUE or guidance run time (UTC)
  valid_start, valid_end   valid window (UTC)
  level, next_level        band edges (fractions for prob; integers for cig and cat)
  label          level as text (percent for prob, 'CIG1', 'TSTM', ...)
  status         ok | no_area | predictability_too_low (a status row has empty geometry)
  area_km2, m_x, m_y, m_xx, m_yy, m_xy   area and spatial moments (km, EPSG:5070)
  mean_prob, mean_prob2    area-weighted mean of p and p^2 inside the band (prob layer only;
                           outlooks under the step reading: level and level^2)
  mf_x, mf_y     integral of p*x and p*y (probability-weighted first moments; prob layer only)
  n_cells        grid cells in the band (gridded products)
  adapter, adapter_version, settings   how the row was made (settings as JSON text)
  source_file    input file name
  geometry       band polygon, EPSG:4326
"""
COLUMNS = [
    "product", "version", "source", "field", "hazard", "layer", "sig", "lead", "cycle", "cycle_label",
    "issue_time", "valid_start", "valid_end", "level", "next_level", "label", "status",
    "area_km2", "m_x", "m_y", "m_xx", "m_yy", "m_xy", "mean_prob", "mean_prob2", "mf_x", "mf_y",
    "n_cells", "adapter", "adapter_version", "settings", "source_file", "geometry",
]

# rows describing the same forecast; used to replace a forecast when it is converted again
FORECAST_KEY = ["product", "version", "source", "field", "lead", "cycle", "issue_time", "valid_start"]

LAYERS = {"prob", "cig", "cat"}
STATUSES = {"ok", "no_area", "predictability_too_low"}


def check(gdf):
    """Raise ValueError if gdf does not follow the fcst_polygons schema; return gdf in column order."""
    missing = [c for c in COLUMNS if c not in gdf.columns]
    if missing:
        raise ValueError(f"fcst_polygons rows missing columns {missing}")
    bad = set(gdf["layer"]) - LAYERS
    if bad:
        raise ValueError(f"unknown layer {bad}")
    bad = set(gdf["status"]) - STATUSES
    if bad:
        raise ValueError(f"unknown status {bad}")
    if gdf.crs is None or gdf.crs.to_epsg() != 4326:
        raise ValueError("fcst_polygons geometry must be EPSG:4326")
    ok = gdf[gdf.status == "ok"]
    if (ok.area_km2 <= 0).any():
        raise ValueError("an 'ok' row has zero area")
    return gdf[COLUMNS]
