"""
Severe reports: loading, the SPC space/time filter, and cutting reports to a time window.

Standard report table (one row per report), all sources:
  report_id, hazard, mag, mag_type, t0, t1 (UTC), lon0, lat0, lon1, lat1,
  state_fips, county_fips, report_source
Tornadoes are tracks (begin and end point and time); wind and hail are points at t0.
"""
import numpy as np
import pandas as pd
import geopandas as gpd
import shapely

HAZARDS = {
    "torn": dict(units="EF", sig=2, thresholds=[0, 1, 2, 3, 4], labels=["EF0+", "EF1+", "EF2+", "EF3+", "EF4+"]),
    "wind": dict(units="kt", sig=65, thresholds=[50, 56, 65, 74, 83],
                 labels=["50+ kt", "56+ kt", "65+ kt", "74+ kt", "83+ kt"]),
    "hail": dict(units="in", sig=2.0, thresholds=[1.0, 1.5, 2.0, 3.5], labels=["1.0+ in", "1.5+ in", "2.0+ in", "3.5+ in"]),
    # any severe: threshold 0 = any severe report, 1 = any significant report
    "any": dict(units="class", sig=1, thresholds=[0, 1], labels=["any severe", "any significant"]),
}
FILTER_TOL = {"torn": dict(km=5 * 1.609344, minutes=5), "wind": dict(km=10 * 1.609344, minutes=15),
              "hail": dict(km=10 * 1.609344, minutes=15)}
SVRDB_FILES = {"torn": "1950-2025_torn.csv", "wind": "1955-2025_wind.csv", "hail": "1955-2025_hail.csv"}


def load_svrdb(folder, start, end, files=SVRDB_FILES):
    """
    SPC severe weather database (CSV) -> standard report tables {hazard: DataFrame}, for reports
    with begin time in [start - 1 day, end + 2 days] (UTC).

    Rules (design doc, Observations): times are CST (tz = 3) -> UTC = CST + 6 h; tornadoes keep
    only sg = 1 rows (one per tornado), mag -9 counts as EF0, end point from elat/elon (begin
    point if 0); wind and hail are points at the begin time; report id = year + om.
    """
    t_lo, t_hi = pd.Timestamp(start) - pd.Timedelta(days=1), pd.Timestamp(end) + pd.Timedelta(days=2)
    out = {}
    for haz, name in files.items():
        d = pd.read_csv(f"{folder}/{name}", low_memory=False)
        d = d[(d.yr >= t_lo.year) & (d.yr <= t_hi.year)].copy()
        if (d.tz != 3).any():
            raise ValueError(f"{name}: time zone other than CST (tz=3) in the selected years")
        off = pd.Timedelta(hours=6)
        d["t0"] = pd.to_datetime(d.date + " " + d.time) + off
        if haz == "torn":
            d = d[d.sg == 1]
            d["t1"] = pd.to_datetime(d.edat + " " + d.etime) + off
            d["mag"] = d.mag.where(d.mag >= 0, 0)
            d["mag_type"] = "EF"
        else:
            d["t1"] = d["t0"]
            d["mag_type"] = d["mt"].fillna("") if "mt" in d else ""
        d.loc[d.t1 < d.t0, "t1"] = d.loc[d.t1 < d.t0, "t0"]
        d["lon0"], d["lat0"] = d.slon, d.slat
        end_ok = (d.elat != 0) & (d.elon != 0) & (haz == "torn")
        d["lon1"], d["lat1"] = d.elon.where(end_ok, d.slon), d.elat.where(end_ok, d.slat)
        d = d[(d.t0 >= t_lo) & (d.t0 <= t_hi) & (d.lat0 != 0)]
        d["t0"], d["t1"] = d.t0.dt.tz_localize("UTC"), d.t1.dt.tz_localize("UTC")
        lowest = HAZARDS[haz]["thresholds"][0]
        d = d[d.mag >= lowest]
        out[haz] = pd.DataFrame({
            "report_id": d.yr.astype(str) + "-" + d.om.astype(str), "hazard": haz, "mag": d.mag.astype(float),
            "mag_type": d.mag_type, "t0": d.t0, "t1": d.t1, "lon0": d.lon0, "lat0": d.lat0,
            "lon1": d.lon1, "lat1": d.lat1, "state_fips": d.stf, "county_fips": d.f1,
            "report_source": "spc_svrdb"}).reset_index(drop=True)
    return out


def spc_filter(ev, haz, crs_eq="EPSG:5070", same_county=True):
    """
    True for the reports SPC's space/time filter keeps: strongest first (then earliest), each
    kept report drops every other report closer in BOTH distance and time than FILTER_TOL[haz]
    (and, with same_county, in the same state and county).
    """
    n = len(ev)
    kept = np.zeros(n, bool)
    if n == 0:
        return kept
    tol_m, tol_min = FILTER_TOL[haz]["km"] * 1000, FILTER_TOL[haz]["minutes"]
    pts = gpd.GeoSeries(gpd.points_from_xy(ev.lon0, ev.lat0), crs=4326).to_crs(crs_eq)
    x, y = pts.x.to_numpy(), pts.y.to_numpy()
    t = ((ev.t0 - pd.Timestamp("2000-01-01", tz="UTC")).dt.total_seconds() / 60).to_numpy()
    county = (ev.state_fips.astype(str) + "-" + ev.county_fips.astype(str)).to_numpy()
    no_county = (ev.state_fips.isna() | ev.county_fips.isna() | (ev.county_fips == 0)).to_numpy()
    by_time = np.argsort(t, kind="stable")
    t_sorted = t[by_time]
    dropped = np.zeros(n, bool)
    for i in np.lexsort((t, -ev.mag.to_numpy())):
        if dropped[i]:
            continue
        kept[i] = True
        lo = np.searchsorted(t_sorted, t[i] - tol_min, side="right")
        hi = np.searchsorted(t_sorted, t[i] + tol_min, side="left")
        j = by_time[lo:hi]
        near = np.hypot(x[j] - x[i], y[j] - y[i]) < tol_m
        if same_county:
            near &= (county[j] == county[i]) & ~no_county[j] & ~no_county[i]
        dropped[j[near & ~kept[j]]] = True
    return kept


def in_window(ev, t_start, t_end):
    """
    Report pieces inside [t_start, t_end): points kept if t0 is inside; tracks kept if they
    overlap and cut at the window edges by linear interpolation.  GeoDataFrame (EPSG:4326)
    with the columns of ev plus lon_a, lat_a, lon_b, lat_b and a Point or LineString geometry.
    """
    is_point = (ev.t1 <= ev.t0).to_numpy()
    keep = np.where(is_point, (ev.t0 >= t_start) & (ev.t0 < t_end), (ev.t0 < t_end) & (ev.t1 > t_start))
    e = ev[keep].copy()
    if e.empty:
        return gpd.GeoDataFrame(e.assign(lon_a=[], lat_a=[], lon_b=[], lat_b=[]), geometry=[], crs=4326)
    dur = (e.t1 - e.t0).dt.total_seconds().to_numpy()
    ta = e.t0.where(e.t0 > t_start, t_start)
    tb = e.t1.where(e.t1 < t_end, t_end)
    safe = np.where(dur > 0, dur, 1.0)
    wa = np.where(dur > 0, (ta - e.t0).dt.total_seconds().to_numpy() / safe, 0.0)
    wb = np.where(dur > 0, (tb - e.t0).dt.total_seconds().to_numpy() / safe, 0.0)
    e["lon_a"], e["lat_a"] = e.lon0 + wa * (e.lon1 - e.lon0), e.lat0 + wa * (e.lat1 - e.lat0)
    e["lon_b"], e["lat_b"] = e.lon0 + wb * (e.lon1 - e.lon0), e.lat0 + wb * (e.lat1 - e.lat0)
    geoms = [shapely.Point(a, b) if (a == c and b == d) else shapely.LineString([(a, b), (c, d)])
             for a, b, c, d in zip(e.lon_a, e.lat_a, e.lon_b, e.lat_b)]
    return gpd.GeoDataFrame(e, geometry=geoms, crs=4326)


def any_severe(reports):
    """Combine torn/wind/hail tables into the 'any' hazard: mag 1 if significant, else 0."""
    parts = []
    for haz in ("torn", "wind", "hail"):
        r = reports[haz].copy()
        r["mag"] = (r.mag >= HAZARDS[haz]["sig"]).astype(float)
        r["mag_type"] = haz
        parts.append(r)
    return pd.concat(parts, ignore_index=True).assign(hazard="any")
