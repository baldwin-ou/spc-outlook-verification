"""
Verify step: fcst_polygons + reports -> tidy tables (Parquet).

For each forecast (one product, source, field, lead, cycle, issue and valid window):
  1. Segments: probability bands (level 0 = rest of the domain = union of the CWAs) x CIG level x hatched-SIGN
     flag x CWA, or categorical level x CWA.  Segments do not overlap and cover the domain.
  2. Reports inside the valid window -> footprints (buffers of radius r around each report
     piece), one per intensity threshold, for each report filter and radius.
  3. Tables (keys: product, source, field, hazard, lead, cycle, issue_time, valid_start, ...):
       fcst_summary     one row per forecast
       fcst_segments    one row per segment: levels, cwa, region, area and moments,
                        band mean_prob / mean_prob2
       intersect_areas  segment x report filter x radius x threshold: area inside the footprint
       obs_areas        valid window x hazard x cwa x filter x radius x threshold (once per window)
       obs_reports      report pieces with the forecast levels they touch
     Every quantity is an area or a sum, so any grouping is a sum of rows.

Writes under {dataset_root}/tables/<table>/...; rerunning a forecast replaces its rows.
"""
import argparse
import json
import os
import sys
import time

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from . import config, geom, io as fio, static
from .reports import HAZARDS, any_severe, in_window, load_svrdb, spc_filter
from .schema import FORECAST_KEY

VERSION = "0.1.0"
SEG_KEY = ["product", "source", "field", "hazard", "lead", "cycle", "issue_time", "valid_start"]


# ---------------------------------------------------------------------------- segments
def _bands_from_rows(bands, domain, grid):
    """[(level, geometry, mean_prob, mean_prob2)] for bands (same tuples, geometry already clean)
    clipped to `domain` (here one CWA part), plus level 0 for the part no band covers (mean 0)."""
    if not bands:
        return [(0.0, domain, 0.0, 0.0)]
    out, taken = [], []
    for level, g0, m1, m2 in bands:
        g = geom.polygonal(shapely.intersection(g0, domain), grid)
        if not g.is_empty and g.area > 1.0:
            out.append((level, g, m1, m2))
            taken.append(g)
    rest = geom.overlay(shapely.difference, domain, geom.union(taken, grid), grid) if taken else domain
    if not rest.is_empty and rest.area > 1.0:
        out.append((0.0, rest, 0.0, 0.0))
    return out


def _cross(a, b, grid):
    """All non-empty intersections of two lists of (attrs dict, geometry), using a spatial index.
    Pieces of both lists already lie on the grid, so a plain intersection is used (fast)."""
    tree = shapely.STRtree([g for _, g in b])
    out = []
    for attrs_a, ga in a:
        shapely.prepare(ga)
        for j in tree.query(ga, predicate="intersects"):
            attrs_b, gb = b[j]
            g = geom.polygonal(shapely.intersection(ga, gb), grid)
            if not g.is_empty and g.area > 1.0:
                out.append(({**attrs_a, **attrs_b}, g))
    return out


def _touching(bands, tree, part):
    """The bands (list of tuples) whose geometry intersects part, found with their spatial index."""
    return [bands[i] for i in tree.query(part, predicate="intersects")] if bands else []


def _part_pieces(part, cat, pb, cb, sg, trees, grid):
    """Segments inside one CWA part: list of (attrs, geometry); they tile the part."""
    if cat is not None:
        bands = _bands_from_rows(_touching(cat, trees["cat"], part), part, grid)
        return [(dict(prob=np.nan, mean_prob=np.nan, mean_prob2=np.nan, cig=0, sig=0, cat=int(L)), g)
                for L, g, _, _ in bands]
    pieces = [(dict(prob=float(L), mean_prob=m1, mean_prob2=m2), g)
              for L, g, m1, m2 in _bands_from_rows(_touching(pb, trees["pb"], part), part, grid)]
    cig = _bands_from_rows(_touching(cb, trees["cb"], part), part, grid)
    if len(cig) == 1:                                    # no CIG drawn here
        pieces = [({**a, "cig": 0}, g) for a, g in pieces]
    else:
        pieces = _cross(pieces, [(dict(cig=int(L)), g) for L, g, _, _ in cig], grid)
    if sg.is_empty or not sg.intersects(part):
        pieces = [({**a, "sig": 0}, g) for a, g in pieces]
    else:
        s1 = geom.overlay(shapely.intersection, sg, part, grid)
        s0 = geom.overlay(shapely.difference, part, s1, grid)
        pieces = _cross(pieces, [(dict(sig=k), g) for k, g in ((0, s0), (1, s1)) if not g.is_empty], grid)
    return [({**a, "cat": 0}, g) for a, g in pieces]


def segments(fc, cwa_parts, grid=1.0):
    """
    Segments of one forecast.

    Inputs
        fc        : GeoDataFrame, the fcst_polygons rows of one forecast, in the equal-area CRS
        cwa_parts : GeoDataFrame from static.cwa_partition (its parts tile the domain)
    Returns
        GeoDataFrame: prob, mean_prob, mean_prob2, cig, sig, cat, cwa, region, area_km2, moments,
        geometry (equal-area CRS).  A forecast with nothing drawn is one level-0 segment per CWA.
    Each CWA part is cut separately by the bands that touch it, so drawn areas are clipped to the
    domain by construction and parts away from any band cost one index lookup.
    """
    ok = fc[fc.status == "ok"]
    def as_bands(rows, means=True):                     # rows -> [(level, clean geometry, m1, m2)]
        m1 = rows.mean_prob if means else [np.nan] * len(rows)
        m2 = rows.mean_prob2 if means else [np.nan] * len(rows)
        return [(float(L), geom.clean(g, grid), a, b) for L, g, a, b in zip(rows.level, rows.geometry, m1, m2)]
    tree = lambda bands: shapely.STRtree([b[1] for b in bands]) if bands else None
    if (ok.layer == "cat").any() or (fc.layer == "cat").all():
        cat = as_bands(ok[ok.layer == "cat"], means=False)
        pb = cb = None
        sg = shapely.Polygon()
        trees = {"cat": tree(cat)}
    else:
        cat = None
        pb = as_bands(ok[(ok.layer == "prob") & (ok.sig == 0)])
        cb = as_bands(ok[ok.layer == "cig"], means=False)
        sg = geom.union([geom.clean(g, grid) for g in ok[(ok.layer == "prob") & (ok.sig == 1)].geometry], grid)
        trees = {"pb": tree(pb), "cb": tree(cb)}
    pieces = []
    for c, r, part in zip(cwa_parts.cwa, cwa_parts.region, cwa_parts.geometry):
        pieces += [({**a, "cwa": c, "region": r}, g) for a, g in _part_pieces(part, cat, pb, cb, sg, trees, grid)]
    # pieces with the same attributes (one CWA's parts) become one segment; parts kept for speed
    attrs = pd.DataFrame([a for a, _ in pieces])
    cols = list(attrs.columns)
    seg_id = attrs.fillna(-1).groupby(cols, sort=False).ngroup().to_numpy()
    parts = [shapely.get_parts(g) for _, g in pieces]
    part_seg = np.concatenate([np.full(len(p), i) for i, p in zip(seg_id, parts)])
    part_geom = np.concatenate(parts)
    mom = np.array([geom.moments(g) for g in part_geom])
    n_seg = seg_id.max() + 1
    rows = attrs.groupby(seg_id, sort=True).first().reset_index(drop=True)
    for k, col in enumerate(geom.MOMENT_COLS):
        rows[col] = np.bincount(part_seg, weights=mom[:, k], minlength=n_seg)
    seg_geom = [shapely.multipolygons(part_geom[part_seg == i]) if (part_seg == i).sum() > 1
                else part_geom[part_seg == i][0] for i in range(n_seg)]
    out = gpd.GeoDataFrame(rows, geometry=seg_geom, crs=cwa_parts.crs)
    out.attrs["parts"] = (part_seg, part_geom)
    return out


# ---------------------------------------------------------------------------- observations
def footprints(rep, haz, radius_km, crs_eq, grid=1.0):
    """{threshold: polygon} within radius_km of report pieces at or above each threshold.
    Not clipped: areas are always taken inside segments or CWA parts, which lie in the domain."""
    disks = rep.to_crs(crs_eq).buffer(radius_km * 1000) if len(rep) else gpd.GeoSeries([], crs=crs_eq)
    out = {}
    for thr in HAZARDS[haz]["thresholds"]:
        sel = list(disks[(rep.mag >= thr).to_numpy()].values) if len(rep) else []
        out[thr] = geom.union(sel, grid)
    return out


def _areas_inside(geoms, tree, fp):
    """Area (km2) of each geometry inside fp; only candidates from the spatial index are cut."""
    a = np.zeros(len(geoms))
    if fp.is_empty:
        return a
    idx = tree.query(fp, predicate="intersects")
    if len(idx):
        a[idx] = shapely.area(shapely.intersection(geoms[idx], fp)) / 1e6
    return a


def intersect_rows(segs, fps, grid=1.0):
    """Footprint area inside each segment (zeros left out), per threshold; works on the parts."""
    part_seg, geoms = segs.attrs["parts"]
    tree = shapely.STRtree(geoms)
    rows = []
    for thr, fp in fps.items():
        a = np.bincount(part_seg, weights=_areas_inside(geoms, tree, fp), minlength=len(segs))
        keep = a > 0
        rows.append(pd.DataFrame({"seg": segs.index[keep], "obs_threshold": thr, "intersect_area_km2": a[keep]}))
    return pd.concat(rows, ignore_index=True)


def obs_area_rows(fps, rep, cwa_parts, grid=1.0):
    """Footprint area inside the domain per CWA and in all ('all' row, with report counts),
    per threshold; CWAs with zero area left out."""
    geoms = np.array(list(cwa_parts.geometry), dtype=object)
    tree = shapely.STRtree(geoms)
    rows = []
    for thr, fp in fps.items():
        n = int((rep.mag >= thr).sum()) if len(rep) else 0
        if fp.is_empty:
            rows.append(dict(obs_threshold=thr, cwa="all", region="all", obs_area_km2=0.0, n_reports=n))
            continue
        a = pd.Series(_areas_inside(geoms, tree, fp)).groupby([cwa_parts.cwa, cwa_parts.region]).sum()
        rows.append(dict(obs_threshold=thr, cwa="all", region="all", obs_area_km2=a.sum(), n_reports=n))
        for (c, r), x in a.items():
            if x > 0:
                rows.append(dict(obs_threshold=thr, cwa=c, region=r, obs_area_km2=x, n_reports=np.nan))
    return pd.DataFrame(rows)


def report_rows(rep, segs, cwa_parts, crs_eq):
    """Report pieces with the CWA of their start point and the highest levels they touch."""
    r = rep.to_crs(crs_eq)
    start = gpd.GeoDataFrame(geometry=gpd.points_from_xy(rep.lon_a, rep.lat_a), crs=4326).to_crs(crs_eq)
    c = gpd.sjoin(start, cwa_parts[["cwa", "geometry"]], how="left", predicate="intersects")
    c = c[~c.index.duplicated()]
    j = gpd.sjoin(r[["geometry"]], segs[["prob", "cig", "sig", "cat", "geometry"]], how="left", predicate="intersects")
    best = j.groupby(level=0)[["prob", "cig", "sig", "cat"]].max()
    cols = ["report_id", "hazard", "mag", "mag_type", "t0", "t1", "lon_a", "lat_a", "lon_b", "lat_b", "kept_spc"]
    return pd.DataFrame(r[cols]).assign(cwa=c.cwa.values).join(best)


# ---------------------------------------------------------------------------- writing
def _key_strings(df, key):
    k = df[key].copy()
    for col in k.columns:
        if pd.api.types.is_datetime64_any_dtype(k[col]):
            k[col] = pd.to_datetime(k[col], utc=True).astype("int64")
    return k.astype(str).agg("|".join, axis=1)


def write_replace(df, path, key):
    """Add rows to a Parquet file, replacing rows whose key matches (safe reruns)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):
        old = pd.read_parquet(path)
        old = old[~_key_strings(old, key).isin(set(_key_strings(df, key)))]
        df = pd.concat([old, df], ignore_index=True)
    tmp = path + ".tmp"
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def table_path(root, table, fc_keys):
    """{root}/tables/<table>/product=/source=/lead=/year=/<cycle>.parquet"""
    t = pd.Timestamp(fc_keys["valid_start"])
    return os.path.join(root, "tables", table, f"product={fc_keys['product']}", f"source={fc_keys['source']}",
                        f"lead={fc_keys['lead']}", f"year={t.year}", f"{fc_keys['cycle']}.parquet")


def obs_path(root, table, report_source, valid_start):
    t = pd.Timestamp(valid_start)
    return os.path.join(root, "tables", table, f"report_source={report_source}", f"year={t.year}", f"{t:%Y-%m}.parquet")


# ---------------------------------------------------------------------------- driver
def verify_forecasts(fcst, reports, cwa_parts, cfg, root, report_source="spc_svrdb"):
    """
    Verify a set of forecasts (fcst_polygons rows, EPSG:4326) and write the tables.
    reports: {hazard: standard report table} with a kept_spc column.
    Returns a log DataFrame (one row per forecast).
    """
    vc, crs_eq, grid = cfg["verify"], cfg["geometry"]["crs_eq"], cfg["geometry"]["grid_m"]
    domain_km2 = cwa_parts.area.sum() / 1e6
    fc_all = fcst.to_crs(crs_eq)
    groups = fc_all.groupby(FORECAST_KEY, dropna=False, sort=True)
    log, obs_done = [], set()
    buf = {k: {} for k in ["fcst_summary", "fcst_segments", "intersect_areas", "obs_areas", "obs_reports"]}
    for key, fc in groups:
        keys = dict(zip(FORECAST_KEY, key))
        haz = fc.hazard.iloc[0]
        keys["hazard"] = haz
        t0 = time.time()
        try:
            segs = segments(fc, cwa_parts, grid)
            segs.index.name = "seg"
            rep_all = reports[haz]
            rep = in_window(rep_all, keys["valid_start"], fc.valid_end.iloc[0])
            k = {c: keys[c] for c in SEG_KEY}
            ok = fc[fc.status == "ok"]
            summary = dict(k, valid_end=fc.valid_end.iloc[0], status=fc.status.iloc[0] if (fc.status != "ok").all() else "ok",
                           max_prob=float(ok[(ok.layer == "prob") & (ok.sig == 0)].level.max()) if len(ok) else 0.0,
                           max_cig=float(ok[ok.layer == "cig"].level.max()) if (ok.layer == "cig").any() else 0.0,
                           has_sig=int(((ok.layer == "prob") & (ok.sig == 1)).any()),
                           max_cat=float(ok[ok.layer == "cat"].level.max()) if (ok.layer == "cat").any() else 0.0,
                           n_segments=len(segs), domain_km2=domain_km2, source_file=fc.source_file.iloc[0])
            path_key = dict(keys)
            buf["fcst_summary"].setdefault(table_path(root, "fcst_summary", path_key), []).append(pd.DataFrame([summary]))
            segdf = pd.DataFrame(segs.drop(columns="geometry")).reset_index().assign(**k)
            buf["fcst_segments"].setdefault(table_path(root, "fcst_segments", path_key), []).append(segdf)
            window = (haz, keys["valid_start"], fc.valid_end.iloc[0])
            first_window = window not in obs_done
            for filt in vc["report_filters"]:
                rf = rep if filt == "none" else rep[rep.kept_spc.to_numpy(bool)]
                okey = dict(report_source=report_source, report_filter=filt)
                for radius in vc["obs_radii_km"]:
                    fps = footprints(rf, haz, radius, crs_eq, grid)
                    ia = intersect_rows(segs, fps, grid).assign(**k, **okey, obs_radius_km=radius)
                    buf["intersect_areas"].setdefault(table_path(root, "intersect_areas", path_key), []).append(ia)
                    if first_window:
                        oa = obs_area_rows(fps, rf, cwa_parts, grid).assign(
                            hazard=haz, valid_start=keys["valid_start"], valid_end=fc.valid_end.iloc[0], **okey, obs_radius_km=radius)
                        buf["obs_areas"].setdefault(obs_path(root, "obs_areas", report_source, keys["valid_start"]), []).append(oa)
            if len(rep):
                rr = report_rows(rep, segs, cwa_parts, crs_eq).assign(**k, report_source=report_source)
                buf["obs_reports"].setdefault(table_path(root, "obs_reports", path_key), []).append(rr)
            obs_done.add(window)
            log.append(dict(k, status="ok", n_segments=len(segs), n_reports=len(rep), seconds=round(time.time() - t0, 2)))
        except Exception as e:
            log.append(dict(keys, status="fail", error=str(e)))
            print(f"FAIL {keys['field']} {keys['valid_start']}: {e}")
    # write once per file
    replace_keys = {"fcst_summary": SEG_KEY, "fcst_segments": SEG_KEY, "intersect_areas": SEG_KEY,
                    "obs_reports": SEG_KEY,
                    "obs_areas": ["hazard", "valid_start", "valid_end", "report_source", "report_filter", "obs_radius_km"]}
    for table, files in buf.items():
        for path, frames in files.items():
            write_replace(pd.concat(frames, ignore_index=True), path, replace_keys[table])
    return pd.DataFrame(log)


def write_static_tables(root, cfg, run):
    rows = [dict(hazard=h, obs_threshold=t, units=s["units"], label=l, sig=(t == s["sig"]))
            for h, s in HAZARDS.items() for t, l in zip(s["thresholds"], s["labels"])]
    os.makedirs(os.path.join(root, "tables"), exist_ok=True)
    pd.DataFrame(rows).to_parquet(os.path.join(root, "tables", "obs_thresholds.parquet"), index=False)
    with open(os.path.join(root, "tables", f"run_info_{time.strftime('%Y%m%d%H%M%S')}.json"), "w") as fh:
        json.dump(run, fh, indent=1, default=str)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.toml")
    ap.add_argument("--product", default="spc_outlook")
    ap.add_argument("--source", default=None, help="spc, href, refs (default: all)")
    ap.add_argument("--lead", default="day1")
    ap.add_argument("--cycle", default=None, help="e.g. 1630 or t00z_f12-35 (default: all)")
    ap.add_argument("--fields", nargs="+", default=None)
    ap.add_argument("--start", required=True, help="first valid date")
    ap.add_argument("--end", required=True, help="last valid date")
    ap.add_argument("--reports", default="spc_svrdb")
    a = ap.parse_args(argv)
    cfg = config.load(a.config)
    root, P = cfg["paths"]["dataset_root"], cfg["paths"]
    crs_eq, grid = cfg["geometry"]["crs_eq"], cfg["geometry"]["grid_m"]
    if a.reports != "spc_svrdb":
        sys.exit("only spc_svrdb is wired in so far")
    start, end = pd.Timestamp(a.start, tz="UTC"), pd.Timestamp(a.end, tz="UTC") + pd.Timedelta(days=1)
    years = list(range(start.year, end.year + 1))
    eq = dict(lead=a.lead)
    if a.cycle:
        eq["cycle"] = a.cycle
    fcst = fio.read(root, product=a.product, source=a.source, years=years, **eq)
    vs = pd.to_datetime(fcst.valid_start, utc=True)
    fcst = fcst[(vs >= start) & (vs < end)]
    if a.fields:
        fcst = fcst[fcst.field.isin(a.fields)]
    print(f"{fcst.groupby(FORECAST_KEY).ngroups} forecasts")
    cwa_parts = static.cwa_partition(P["cwa_file"])
    reports = load_svrdb(P["svrdb_dir"], start.tz_localize(None), end.tz_localize(None))
    for haz, r in reports.items():
        r["kept_spc"] = spc_filter(r, haz, crs_eq)
    reports["any"] = any_severe(reports)
    t0 = time.time()
    log = verify_forecasts(fcst, reports, cwa_parts, cfg, root, a.reports)
    run = dict(version=VERSION, args=vars(a), config=cfg, started=time.ctime(t0), seconds=round(time.time() - t0),
               n_forecasts=len(log), n_failed=int((log.status != "ok").sum()) if len(log) else 0,
               domain_km2=cwa_parts.area.sum() / 1e6, n_cwa_pieces=len(cwa_parts))
    write_static_tables(root, cfg, run)
    log.to_csv(os.path.join(root, f"verify_log_{time.strftime('%Y%m%d%H%M%S')}.csv"), index=False)
    print(f"done: {run['n_forecasts'] - run['n_failed']} ok, {run['n_failed']} failed ({run['seconds']} s)")


if __name__ == "__main__":
    main()
