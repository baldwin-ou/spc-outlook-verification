"""
Tests on sample files.  Point these environment variables at your copies:
  SPCV_OUTLOOK_SAMPLES   folder(s) of .nolyr.geojson outlook files, separated by ':'
  SPCV_NADOCAST_SAMPLE   one Nadocast tornado GRIB2 file
Tests whose files are missing are skipped.
"""
import glob
import json
import os

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely

from spcverify import config, geom, io
from spcverify.adapters import nadocast, outlook

CFG = config.load()
OUT_DIRS = os.environ.get("SPCV_OUTLOOK_SAMPLES", "").split(":")
OUTLOOKS = sorted(f for d in OUT_DIRS if d for f in glob.glob(os.path.join(d, "*.nolyr.geojson"))
                  if not os.path.basename(f).startswith(("sig", "cig")))
NADO = os.environ.get("SPCV_NADOCAST_SAMPLE", "")
need_outlooks = pytest.mark.skipif(not OUTLOOKS, reason="no outlook samples")
need_nado = pytest.mark.skipif(not os.path.exists(NADO), reason="no Nadocast sample")


def test_moments_rectangle():
    r = shapely.affinity.rotate(shapely.box(-150e3, -50e3, 150e3, 50e3), 30, origin=(0, 0))
    e = geom.ellipse(*geom.moments(r))
    assert abs(e["a"] - 2 * np.sqrt(7500)) < 1e-6 and abs(e["b"] - 2 * np.sqrt(30000 / 36)) < 1e-6
    assert abs(((e["theta"] - 30) + 90) % 180 - 90) < 1e-6


def test_moments_add_across_pieces():
    a, b = shapely.box(0, 0, 2e3, 1e3), shapely.box(2e3, 0, 3e3, 4e3)
    np.testing.assert_allclose(geom.moments(a) + geom.moments(b), geom.moments(shapely.union(a, b)))


def test_canonical_cycles():
    import pandas as pd
    t = pd.Timestamp("2026-03-13 20:04", tz="UTC")
    assert outlook.canonical_cycle("day2", "0700", t) == "0600"
    assert outlook.canonical_cycle("day3", "0830", t) == "0730"
    assert outlook.canonical_cycle("day4", None, t) == "2130"
    assert outlook.canonical_cycle("day5", None, pd.Timestamp("2026-05-14 09:01", tz="UTC")) == "1000"


@need_outlooks
@pytest.mark.parametrize("path", OUTLOOKS, ids=os.path.basename)
def test_outlook_file(path):
    g = outlook.read_outlook(path, CFG)
    s = json.loads(g.settings.iloc[0])
    assert s["unknown_labels"] == []
    ok = g[g.status == "ok"]
    # bands of one layer and sig flag never overlap
    for _, part in ok.groupby(["layer", "sig"]):
        eq = part.to_crs(5070)
        u = shapely.union_all(eq.geometry.values).area
        assert abs(eq.area.sum() - u) <= 1e-6 * max(u, 1)
    # stored areas match the stored geometry (moments are computed before the geometry is
    # written in lon/lat; the round trip through PROJ changes areas by ~1e-6, 0.2 km2 in 150,000)
    if len(ok):
        np.testing.assert_allclose(ok.area_km2.values, ok.to_crs(5070).area.values / 1e6, rtol=1e-5)
    # a forecast with nothing drawn is one status row
    if (g.status != "ok").any():
        assert len(g) == 1 and g.geometry.iloc[0].is_empty


@need_nado
def test_nadocast_tiles_grid_and_moments_add():
    g = nadocast.read_nadocast(NADO, CFG)
    eq = g.to_crs(5070)
    u = shapely.union_all(eq.geometry.values)
    assert abs(eq.area.sum() - u.area) / u.area < 1e-9                   # no overlaps
    # moments add: summed band moments equal the moments of the union.  Compare centroid and
    # spread (km) rather than raw sums, which partly cancel and carry ~1e-8 relative rounding.
    e_sum, e_union = geom.ellipse(*g[geom.MOMENT_COLS].sum().values), geom.ellipse(*geom.moments(u))
    for k in ("x", "y", "a", "b"):
        assert abs(e_sum[k] - e_union[k]) < 1e-3, k        # within 1 m
    assert (g.mean_prob >= g.level).all()                                # band mean at or above its lower edge
    assert g.valid_end.iloc[0] - g.valid_start.iloc[0] == np.timedelta64(24, "h")


@need_nado
def test_parquet_roundtrip_and_replace(tmp_path):
    g = nadocast.read_nadocast(NADO, CFG)
    io.write(g, tmp_path)
    io.write(g, tmp_path)                                               # rerun replaces, does not duplicate
    r = io.read(tmp_path, product="nadocast")
    assert len(r) == len(g)
    np.testing.assert_allclose(r.sort_values("level").mean_prob.values, g.sort_values("level").mean_prob.values)


@need_outlooks
def test_status_row_survives_parquet(tmp_path):
    for p in OUTLOOKS:
        g = outlook.read_outlook(p, CFG)
        if (g.status != "ok").any():
            io.write(g, tmp_path)
            r = io.read(tmp_path, product="spc_outlook")
            assert r.status.iloc[0] in ("no_area", "predictability_too_low") and r.geometry.iloc[0].is_empty
            return
    pytest.skip("no placeholder outlook in samples")


def test_empty_file_gets_times_from_name(tmp_path):
    """A no-risk file with no features (early 2020) becomes a no_area row with times from its name."""
    for name, start, end in [
        ("hail_day1_1630_20200105161515.nolyr.geojson", "2020-01-05 16:30", "2020-01-06 12:00"),
        ("cat_day1_0100_20200106003000.nolyr.geojson", "2020-01-06 01:00", "2020-01-06 12:00"),
        ("prob_day3_0730_20200105073000.nolyr.geojson", "2020-01-07 12:00", "2020-01-08 12:00"),
    ]:
        p = tmp_path / name
        p.write_text('{"type": "FeatureCollection", "features": []}')
        g = outlook.read_outlook(str(p), CFG)
        assert len(g) == 1 and g.status.iloc[0] == "no_area" and g.geometry.iloc[0].is_empty
        assert g.valid_start.iloc[0] == pd.Timestamp(start, tz="UTC")
        assert g.valid_end.iloc[0] == pd.Timestamp(end, tz="UTC")
        assert json.loads(g.settings.iloc[0])["times_from"] == "file_name"
        io.write(g, tmp_path / "ds")
