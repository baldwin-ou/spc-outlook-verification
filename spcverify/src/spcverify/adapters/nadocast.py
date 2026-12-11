"""
Nadocast adapter: GRIB2 probability files -> fcst_polygons rows (probability bands).

Every grid point is a square cell in the GRIB file's Lambert conformal projection.  Each
cell goes into exactly one band (level <= p < next level) and the cells of a band are
merged with shapely.coverage_union_all, so the bands tile the grid exactly: no smoothing,
no simplification.  Each band carries its area, the area-weighted mean of p and p^2, the
probability-weighted first moments (mf_x, mf_y) and its spatial moments.

Valid window: file names label hourly blocks by their start hour, so t00z_f12-35 covers
12Z to 12Z; valid_end = run + endStep + end_offset_hours (default 1).

Optional: coarsen K (average KxK blocks; the old converter used 3) and a mask file
(drop cells outside the CONUS mask).  Both are off by default and recorded in settings.
"""
import json
import os
import re
from datetime import timedelta

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
import xarray as xr
from pyproj import CRS, Transformer

from .. import geom
from ..schema import COLUMNS, check

ADAPTER = "nadocast"
ADAPTER_VERSION = "0.1.0"

NAME_RE = re.compile(
    r"nadocast_(?P<version>.+?)_conus_(?P<field>[a-z_]+?)_(?P<date>\d{8})"
    r"_t(?P<hh>\d{2})z_f(?P<f1>\d+)-(?P<f2>\d+)\.grib2$")
HAZARD = {"tornado": "torn", "wind": "wind", "hail": "hail"}
GRIB_KEYS = ["shortName", "dataDate", "dataTime", "startStep", "endStep", "stepUnits", "gridType",
             "Nx", "Ny", "DxInMetres", "DyInMetres", "LaDInDegrees", "LoVInDegrees",
             "Latin1InDegrees", "Latin2InDegrees", "shapeOfTheEarth", "radius"]


def parse_name(path):
    """version, field, hazard, sig, adj, abs_calib, run hour and forecast hours from the file name."""
    m = NAME_RE.search(os.path.basename(path))
    if m is None:
        raise ValueError(f"not a Nadocast file name: {path}")
    d = m.groupdict()
    parts = d["field"].split("_")
    sig = parts[0] == "sig"
    d.update(hazard=HAZARD[parts[1] if sig else parts[0]], sig=int(sig),
             adj=int("adj" in parts), abs_calib=int("calib" in parts))
    return d


def _grib_keys(path):
    import eccodes
    with open(path, "rb") as fh:
        g = eccodes.codes_grib_new_from_file(fh)
        out = {k: eccodes.codes_get(g, k) for k in GRIB_KEYS}
        if eccodes.codes_grib_new_from_file(fh) is not None:
            raise ValueError(f"{path}: expected one GRIB message")
        eccodes.codes_release(g)
    return out


def read_grib(path, end_offset_hours=1):
    """Probability (fraction, ny x nx), lat, lon (-180..180) and metadata from one Nadocast file."""
    k = _grib_keys(path)
    if k["gridType"] != "lambert" or k["stepUnits"] != 1 or k["shapeOfTheEarth"] != 6:
        raise ValueError(f"{path}: unexpected grid, step units or earth shape")
    ds = xr.open_dataset(path, engine="cfgrib", backend_kwargs={"indexpath": ""})
    var = list(ds.data_vars)
    if len(var) != 1:
        raise ValueError(f"{path}: expected one variable, found {var}")
    da = ds[var[0]]
    prob = da.values.astype(float)
    if da.attrs.get("GRIB_units", "") == "%":
        prob = prob / 100.0
    if np.isnan(prob).any():
        raise ValueError(f"{path}: probability field has missing values")
    lon = ds.longitude.values
    run = pd.Timestamp(f"{k['dataDate']}{k['dataTime']:04d}", tz="UTC")
    k.update(variable=var[0], run_time=run,
             valid_start=run + timedelta(hours=k["startStep"]),
             valid_end=run + timedelta(hours=k["endStep"] + end_offset_hours))
    return prob, ds.latitude.values, np.where(lon > 180, lon - 360, lon), k


def grid_crs(k):
    lon0 = k["LoVInDegrees"] - 360 if k["LoVInDegrees"] > 180 else k["LoVInDegrees"]
    return CRS.from_proj4(f"+proj=lcc +lat_1={k['Latin1InDegrees']} +lat_2={k['Latin2InDegrees']} "
                          f"+lat_0={k['LaDInDegrees']} +lon_0={lon0} +R={k['radius']} +units=m +no_defs")


def cell_edges(lat, lon, k, crs):
    """Cell edges (m) of the regular projected grid; raises if points are not regular to 1 m."""
    x, y = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(lon, lat)
    dx, dy = k["DxInMetres"], k["DyInMetres"]
    ny, nx = lat.shape
    xr_, yr_ = x[0, 0] + dx * np.arange(nx), y[0, 0] + dy * np.arange(ny)
    err = max(np.abs(x - xr_[None, :]).max(), np.abs(y - yr_[:, None]).max())
    if err > 1.0:
        raise ValueError(f"projected grid is not regular (max error {err:.1f} m)")
    return x[0, 0] - dx / 2 + dx * np.arange(nx + 1), y[0, 0] - dy / 2 + dy * np.arange(ny + 1)


def coarsen(prob, xe, ye, k):
    """Average KxK blocks (partial edge blocks average what they have); coarse cells are exact rectangles."""
    if k == 1:
        return prob, xe, ye
    ny, nx = prob.shape
    by, bx = int(np.ceil(ny / k)), int(np.ceil(nx / k))
    pad = np.full((by * k, bx * k), np.nan)
    pad[:ny, :nx] = prob
    c = np.nanmean(pad.reshape(by, k, bx, k), axis=(1, 3))
    return c, xe[np.minimum(np.arange(bx + 1) * k, nx)], ye[np.minimum(np.arange(by + 1) * k, ny)]


def read_nadocast(path, cfg, source="href", mask_path=None):
    """
    Convert one Nadocast GRIB2 file to fcst_polygons rows.

    Inputs
        path      : str    GRIB2 file
        cfg       : dict   settings from spcverify.config.load()
        source    : str    'href' (main archive) or 'refs' (refs/ archive)
        mask_path : str    optional CONUS_nadocast.nc; cells outside are dropped

    Returns
        GeoDataFrame in the fcst_polygons schema (EPSG:4326)
    """
    nc, gc = cfg["nadocast"], cfg["geometry"]
    levels, K = list(nc["levels"]), int(nc["coarsen"])
    name = parse_name(path)
    prob, lat, lon, k = read_grib(path, nc["end_offset_hours"])
    grid = grid_crs(k)
    xe, ye = cell_edges(lat, lon, k, grid)

    keep = None
    if mask_path:
        if K > 1:
            raise ValueError("use a mask or coarsen, not both (the mask is on the fine grid)")
        keep = xr.open_dataset(mask_path)["CONUS"].values > 0.5
        if keep.shape != prob.shape:
            raise ValueError("mask grid differs from the GRIB grid")
    prob, xe, ye = coarsen(prob, xe, ye, K)
    if keep is None:
        keep = np.ones(prob.shape, bool)

    jj, ii = np.nonzero(keep)
    p = prob[jj, ii]
    boxes = shapely.box(xe[ii], ye[jj], xe[ii + 1], ye[jj + 1])
    eq = gpd.GeoSeries(boxes, crs=grid).to_crs(gc["crs_eq"])
    w = eq.area.values / 1e6                                   # true cell area, km2
    cx, cy = eq.centroid.x.values / 1e3, eq.centroid.y.values / 1e3
    band = np.searchsorted(np.asarray(levels[1:]), p, side="right")

    lead_days = (k["valid_start"].normalize() - k["run_time"].normalize()).days + 1
    settings = dict(levels=levels, coarsen=K, mask=os.path.basename(mask_path) if mask_path else None,
                    end_offset_hours=nc["end_offset_hours"], grib_variable=k["variable"],
                    start_step=k["startStep"], end_step=k["endStep"], adj=name["adj"],
                    abs_calib=name["abs_calib"], cell_km=k["DxInMetres"] * K / 1000)
    common = dict(product="nadocast", version=name["version"], source=source, field=name["field"],
                  hazard=name["hazard"], layer="prob", sig=name["sig"], lead=f"day{lead_days}",
                  cycle=f"t{name['hh']}z_f{name['f1']}-{name['f2']}", cycle_label=f"t{name['hh']}z",
                  issue_time=k["run_time"], valid_start=k["valid_start"], valid_end=k["valid_end"],
                  status="ok", adapter=ADAPTER, adapter_version=ADAPTER_VERSION,
                  settings=json.dumps(settings), source_file=os.path.basename(path))
    rows = []
    for b, L in enumerate(levels):
        sel = band == b
        if not sel.any():
            continue
        poly = shapely.coverage_union_all(boxes[sel])
        gs = gpd.GeoSeries([poly], crs=grid)
        if gc.get("segmentize_m"):
            gs = gs.segmentize(gc["segmentize_m"])
        poly_eq = gs.to_crs(gc["crs_eq"]).iloc[0]
        ww, pp = w[sel], p[sel]
        m = geom.moments(poly_eq)
        rows.append(dict(common, level=float(L),
                         next_level=float(levels[b + 1]) if b + 1 < len(levels) else np.nan,
                         label=f"{L * 100:g}", geometry=poly_eq, n_cells=int(sel.sum()),
                         **dict(zip(geom.MOMENT_COLS, m)),
                         mean_prob=float((ww * pp).sum() / ww.sum()),
                         mean_prob2=float((ww * pp * pp).sum() / ww.sum()),
                         mf_x=float((ww * pp * cx[sel]).sum()), mf_y=float((ww * pp * cy[sel]).sum())))
    out = gpd.GeoDataFrame(rows, geometry="geometry", crs=gc["crs_eq"]).to_crs(gc["crs_out"])
    return check(out[COLUMNS])
