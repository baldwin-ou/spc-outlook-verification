"""
Verify-step tests on a small synthetic case (no data files needed): two CWAs whose union is the
domain (an L-shape: a 500 x 1000 km and a 500 x 950 km rectangle), nested probability bands with
a hatched SIGN area, and a few reports, one of them near the domain edge.  Checks the invariants that make every score a sum of table rows.
"""
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from spcverify import config, static
from spcverify import verify as V
from spcverify.schema import COLUMNS

EQ = "EPSG:5070"
X0, Y0 = 0.0, 1.5e6                                  # middle of CONUS in EPSG:5070 (m)


def box(x0, y0, x1, y1):
    return shapely.box(X0 + x0 * 1e3, Y0 + y0 * 1e3, X0 + x1 * 1e3, Y0 + y1 * 1e3)   # km


def make_case(tmp_path):
    cwa = gpd.GeoDataFrame({"cwa": ["AAA", "BBB"], "region": ["CR", "SR"]},
                           geometry=[box(0, 0, 500, 1000), box(500, 0, 1000, 950)], crs=EQ)
    cwa_file = str(tmp_path / "cwa.parquet")
    cwa.to_parquet(cwa_file)
    domain = static.load_domain(cwa_file)
    parts = static.cwa_partition(cwa_file)
    t = pd.Timestamp("2024-05-01 12:00", tz="UTC")
    base = dict(product="spc_outlook", version="v1", source="spc", field="torn", hazard="torn", lead="day1",
                cycle="1630", cycle_label="1630", issue_time=t, valid_start=t, valid_end=t + pd.Timedelta(days=1),
                status="ok", adapter="test", adapter_version="0", settings="{}", source_file="synthetic")
    bands = [(0.02, box(200, 200, 800, 800)), (0.05, box(350, 350, 650, 650)), (0.10, box(450, 450, 550, 550))]
    rows = []
    for i, (lev, g) in enumerate(bands):
        inner = bands[i + 1][1] if i + 1 < len(bands) else shapely.Polygon()
        rows.append(dict(base, layer="prob", sig=0, level=lev, geometry=g.difference(inner),
                         mean_prob=lev, mean_prob2=lev ** 2))
    rows.append(dict(base, layer="prob", sig=1, level=0.10, geometry=box(400, 400, 600, 600)))
    fc = gpd.GeoDataFrame([{c: r.get(c, np.nan) for c in COLUMNS if c != "geometry"} for r in rows],
                          geometry=[r["geometry"] for r in rows], crs=EQ).to_crs(4326)
    pts = gpd.GeoSeries([shapely.Point(X0 + x * 1e3, Y0 + y * 1e3) for x, y in
                         [(500, 500), (300, 700), (900, 975), (100, 100)]], crs=EQ).to_crs(4326)
    rep = pd.DataFrame(dict(report_id=["a", "b", "c", "d"], hazard="torn", mag=[2.0, 0.0, 1.0, 0.0],
                            mag_type="EF", t0=t + pd.Timedelta(hours=6), t1=t + pd.Timedelta(hours=6),
                            lon0=pts.x.values, lat0=pts.y.values, lon1=pts.x.values, lat1=pts.y.values,
                            state_fips=40, county_fips=1, report_source="test", kept_spc=True))
    return domain, parts, fc, rep


def test_partition_tiles_domain(tmp_path):
    domain, parts, _, _ = make_case(tmp_path)
    assert set(parts.cwa) == {"AAA", "BBB"}
    assert abs(domain.area / 1e6 - (500 * 1000 + 500 * 950)) < 1e-3
    assert abs(parts.area.sum() / domain.area - 1) < 1e-9
    assert abs(shapely.union_all(parts.geometry.values).area / domain.area - 1) < 1e-9


def test_segments_tile_domain(tmp_path):
    domain, parts, fc, _ = make_case(tmp_path)
    segs = V.segments(fc.to_crs(EQ), parts)
    assert abs(segs.area_km2.sum() / (domain.area / 1e6) - 1) < 1e-6
    hatched = segs[segs.sig == 1].area_km2.sum()
    assert abs(hatched - 200 * 200) < 1.0             # hatched area kept whole
    for lev, km2 in [(0.10, 100 ** 2), (0.05, 300 ** 2 - 100 ** 2), (0.02, 600 ** 2 - 300 ** 2)]:
        assert abs(segs[segs.prob == lev].area_km2.sum() - km2) < 1.0


def test_tables_add_up(tmp_path):
    domain, parts, fc, rep = make_case(tmp_path)
    cfg = config.load()
    cfg["verify"]["obs_radii_km"] = [40]
    cfg["verify"]["report_filters"] = ["none"]
    root = str(tmp_path / "out")
    log = V.verify_forecasts(fc, {"torn": rep}, parts, cfg, root, report_source="test")
    assert (log.status == "ok").all()
    read = lambda t: pd.concat(pd.read_parquet(f) for f in (tmp_path / "out" / "tables" / t).rglob("*.parquet"))
    ia, oa = read("intersect_areas"), read("obs_areas")
    total = ia.groupby("obs_threshold").intersect_area_km2.sum()
    allrow = oa[oa.cwa == "all"].set_index("obs_threshold").obs_area_km2
    bycwa = oa[oa.cwa != "all"].groupby("obs_threshold").obs_area_km2.sum()
    for thr, a in allrow.items():
        if a > 0:
            assert abs(total[thr] / a - 1) < 1e-5      # every footprint km2 lies in exactly one segment
            assert abs(bycwa[thr] / a - 1) < 1e-5      # and in exactly one CWA (1e-5: 1 m grid snapping)
    # EF1+: report a's disk, plus the part of report c's disk inside the domain (c is 25 km
    # outside the top edge of BBB, so only a circular segment of its 40 km disk counts)
    r, d = 40.0, 25.0
    expect = np.pi * r ** 2 + r ** 2 * np.arccos(d / r) - d * np.sqrt(r ** 2 - d ** 2)
    assert abs(allrow[1] / expect - 1) < 0.01
    assert oa[oa.cwa == "all"].set_index("obs_threshold").n_reports.to_dict() == {0: 4, 1: 2, 2: 1, 3: 0, 4: 0}
    # the EF2 report at the centre: a 40 km disk wholly inside the hatched 10% band
    segs = read("fcst_segments").set_index("seg")
    ef2 = ia[ia.obs_threshold == 2].merge(segs[["prob", "sig"]], left_on="seg", right_index=True)
    assert set(ef2.prob) == {0.10} and set(ef2.sig) == {1}
    assert abs(ef2.intersect_area_km2.sum() - np.pi * 40 ** 2) / (np.pi * 40 ** 2) < 0.01


def test_fix_backwards():
    from spcverify.adapters.outlook import fix_backwards
    s, e = pd.Timestamp("2024-03-12 20:00", tz="UTC"), pd.Timestamp("2024-03-12 12:00", tz="UTC")
    assert fix_backwards(s, e) == (pd.Timestamp("2024-03-11 20:00", tz="UTC"), 1)
    s2 = pd.Timestamp("2024-03-11 20:00", tz="UTC")
    assert fix_backwards(s2, e) == (s2, 0)


def test_clean_backwards(tmp_path):
    from spcverify import clean, io
    domain, parts, fc, rep = make_case(tmp_path)
    bad = fc.copy()                                   # same forecast, VALID a day late (as in the archive)
    bad["issue_time"] = bad.issue_time - pd.Timedelta(days=1)
    bad["valid_start"] = bad.valid_start + pd.Timedelta(hours=8)
    bad["valid_end"] = bad.valid_start - pd.Timedelta(hours=8)
    root = str(tmp_path / "out")
    for f in (fc, bad):
        io.write(f, root)
    cfg = config.load()
    cfg["verify"]["obs_radii_km"] = [40]
    cfg["verify"]["report_filters"] = ["none"]
    V.verify_forecasts(pd.concat([fc, bad]), {"torn": rep}, parts, cfg, root, report_source="test")
    found, n = clean.clean_backwards(root, remove=False)
    assert len(found) == 1 and n["fcst_summary"] == 1
    found, n = clean.clean_backwards(root, remove=True)
    again, n2 = clean.clean_backwards(root, remove=False)
    assert len(again) == 0 and n2 == {}
    left = io.read(root)
    assert len(left) == len(fc) and (pd.to_datetime(left.valid_end) > pd.to_datetime(left.valid_start)).all()
    summ = pd.concat(pd.read_parquet(f) for f in (tmp_path / "out" / "tables" / "fcst_summary").rglob("*.parquet"))
    assert len(summ) == 1
