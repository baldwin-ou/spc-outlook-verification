"""
Tests for spcverify.scores and spcverify.plots on small synthetic tables written in the same
layout as the verify step (tables/<table>/product=/source=/lead=/year=/<cycle>.parquet).
"""
import os

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pytest

from spcverify import plots, scores
from spcverify.scores import SEG_KEY


def _write(root, table, product, source, cycle, df):
    for year, part in df.groupby(pd.to_datetime(df.valid_start, utc=True).dt.year):
        d = os.path.join(root, "tables", table, f"product={product}", f"source={source}", "lead=day1", f"year={year}")
        os.makedirs(d, exist_ok=True)
        part.to_parquet(os.path.join(d, f"{cycle}.parquet"), index=False)


def _product(root, product, source, cycle, field, days, bands, hour=12):
    """
    bands: list of (prob, mean_prob, mean_prob2, area, intersect) per day, the same every day.
    Writes fcst_segments and intersect_areas for each hazard on each day.
    """
    seg_rows, ia_rows = [], []
    for haz in ["torn", "wind", "hail"]:
        thr = {"torn": 0, "wind": 50, "hail": 1.0}[haz]
        for day in days:
            vs = pd.Timestamp(day, tz="UTC") + pd.Timedelta(hours=hour)
            key = dict(product=product, source=source, field=field, hazard=haz, lead="day1", cycle=cycle,
                       issue_time=vs - pd.Timedelta(hours=1), valid_start=vs)
            for i, (p, m1, m2, a, h) in enumerate(bands):
                seg_rows.append(dict(key, seg=i, prob=p, mean_prob=m1, mean_prob2=m2, cig=0, sig=0, cwa="OUN", area_km2=a))
                if h > 0:
                    for filt in ["none", "spc"]:
                        ia_rows.append(dict(key, seg=i, report_filter=filt, obs_radius_km=40, obs_threshold=thr,
                                            intersect_area_km2=h))
    _write(root, "fcst_segments", product, source, cycle, pd.DataFrame(seg_rows))
    _write(root, "intersect_areas", product, source, cycle, pd.DataFrame(ia_rows))


@pytest.fixture
def root(tmp_path):
    r = str(tmp_path)
    days_a = ["2024-05-01", "2024-05-02", "2024-05-03"]
    days_b = ["2024-05-02", "2024-05-03", "2024-05-04"]
    # outlook-like: step reading (mean_prob = level), 1630 valid start
    _product(r, "spc_outlook", "spc", "1630", "torn", days_a,
             [(0.0, 0.0, 0.0, 900.0, 1.0), (0.02, 0.02, 0.0004, 80.0, 4.0), (0.10, 0.10, 0.01, 20.0, 5.0)], hour=16)
    # gridded-like: band means differ from the levels
    _product(r, "nadocast", "href", "t00z_f12-35", "tornado", days_b,
             [(0.0, 0.001, 0.00002, 850.0, 2.0), (0.02, 0.03, 0.001, 120.0, 5.0), (0.10, 0.12, 0.015, 30.0, 3.0)])
    return r


PRODUCTS = {"outlook": dict(product="spc_outlook", cycle="1630"),
            "nadocast": dict(product="nadocast", cycle="t00z_f12-35")}


def test_common_days(root):
    data = scores.load(root, PRODUCTS, "2024-05-01", "2024-05-31", verbose=False)
    for name in scores.names(data):
        assert sorted(data[name]["torn"].day.dt.day.unique()) == [2, 3]     # 1630Z and 12Z match by date


def test_level_table_and_bs(root):
    data = scores.load(root, PRODUCTS, "2024-05-01", "2024-05-31", verbose=False)
    lt = scores.level_table(data["nadocast"]["wind"])
    assert np.allclose(lt.fcst_area_km2, [1700, 240, 60])
    assert np.allclose(lt.mean_p, [0.001, 0.03, 0.12])
    s = scores.prob_scores(lt)
    A, H = lt.fcst_area_km2.values, lt.intersect_area_km2.values
    bs = (A * lt.mean_p2 - 2 * H * lt.mean_p + H).sum() / A.sum()
    assert np.isclose(s.BS, bs)
    assert np.isclose(s.BS, s.REL - s.RES + s.UNC + s.WBV)                 # exact decomposition
    o = scores.prob_scores(scores.level_table(data["outlook"]["wind"]))
    assert np.isclose(o.WBV, 0) and np.isclose(o.BS, o.REL - o.RES + o.UNC)


def test_contingency_and_bootstrap(root):
    data = scores.load(root, PRODUCTS, "2024-05-01", "2024-05-31", verbose=False)
    ct = scores.contingency(scores.level_table(data["outlook"]["hail"]))
    top = ct[ct.fcst_ge == 0.10].iloc[0]
    assert np.isclose(top.POD, 10 / 20) and np.isclose(top.SR, 10 / 40)
    assert np.isclose(ct[ct.fcst_ge == 0].iloc[0].POD, 1)
    rel = scores.reliability_table(data, n_boot=200)
    assert {"lo", "hi"} <= set(rel.columns)
    r = rel[(rel["product"] == "outlook") & (rel.hazard == "torn") & (rel.prob == 0.10)].iloc[0]
    assert np.isclose(r.lo, 0.25) and np.isclose(r.hi, 0.25)               # identical days: no spread


def test_subset_and_plots(root):
    data = scores.load(root, PRODUCTS, "2024-05-01", "2024-05-31", verbose=False)
    sub = scores.subset(data, start="2024-05-03")
    assert sub["outlook"]["torn"].day.nunique() == 1
    fig, rel = plots.attributes(data, n_boot=50)
    fig2, _ = plots.attributes(data, scale="log", rel=rel)
    fig3, ct = plots.performance(data)
    assert len(fig.axes) >= 3 and len(ct) > 0
    assert len(scores.score_table(data)) == 6
