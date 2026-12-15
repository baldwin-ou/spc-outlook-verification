"""
Scores from the verify tables (fcst_segments + intersect_areas), for comparing products.

Typical use (see notebooks/score/compare_products.ipynb):

    from spcverify import config, scores, plots
    cfg = config.load("config.toml")
    products = {"SPC 1200 outlook": dict(product="spc_outlook", cycle="1200"),
                "Nadocast 00Z": dict(product="nadocast", cycle="t00z_f12-35")}
    data = scores.load(cfg["paths"]["dataset_root"], products, "2022-11-09", "2025-12-31")
    scores.score_table(data)
    plots.attributes(data)

What is scored: every point of the domain on every day is one forecast-observation pair, with
the observation x = 1 inside the footprint of a report (any report within 40 km by default) and
0 outside. Each segment carries its area, the part of it inside the footprint, and the band's
area-weighted mean probability and mean squared probability (mean_prob, mean_prob2), so every
score here is a sum over segments. Outlooks use the step reading (mean_prob = band level);
Nadocast uses its grid values. Probabilities are fractions (0.05 = 5%).

Cases: by default (common=True) a day is kept for a hazard only if every product has a forecast
for it. The day is the date of valid_start (a 1630Z outlook and a 12Z product on the same date
are the same case, although their valid windows differ).
"""
import glob
import os

import numpy as np
import pandas as pd

from .reports import HAZARDS

SEG_KEY = ["product", "source", "field", "hazard", "lead", "cycle", "issue_time", "valid_start"]
HAZ_NAMES = {"torn": "Tornado", "wind": "Wind", "hail": "Hail"}


# ---------------------------------------------------------------- reading

def read_table(root, table, product, cycle, start, end, lead="day1", source=None, columns=None):
    """
    Rows of one verify table for one product and cycle with valid_start in [start, end] (dates, UTC).

    root is the dataset root (the folder holding tables/). Adds a 'day' column: the UTC date of
    valid_start. Raises FileNotFoundError if no file matches.
    """
    start, end = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")
    src = source or "*"
    files = sorted(f for y in range(start.year, end.year + 1) for f in glob.glob(
        os.path.join(root, "tables", table, f"product={product}", f"source={src}",
                     f"lead={lead}", f"year={y}", f"{cycle}.parquet")))
    if not files:
        raise FileNotFoundError(f"no {table} files for product={product} source={src} lead={lead} "
                                f"cycle={cycle} in {start.year}-{end.year} under {root}/tables")
    d = pd.concat((pd.read_parquet(f, columns=columns) for f in files), ignore_index=True)
    t = pd.to_datetime(d.valid_start, utc=True)
    d = d[(t >= start) & (t < end + pd.Timedelta(days=1))].copy()
    d["day"] = pd.to_datetime(d.valid_start, utc=True).dt.normalize()
    return d


def obs_threshold_value(haz, obs_threshold="any"):
    """'any' -> lowest threshold (any report), 'sig' -> significant (EF2+, 65 kt+, 2 in+), or a number."""
    if obs_threshold == "any":
        return HAZARDS[haz]["thresholds"][0]
    if obs_threshold == "sig":
        return HAZARDS[haz]["sig"]
    return obs_threshold


def load(root, products, start, end, hazards=("torn", "wind", "hail"), report_filter="none",
         radius_km=40, obs_threshold="any", common=True, verbose=True):
    """
    Segments of every product, with the area inside the observed footprint, ready for scoring.

    Inputs
        root          : dataset root (cfg["paths"]["dataset_root"])
        products      : {display name: dict(product=, cycle=, lead="day1", source=None)}, in the
                        order they should appear in tables and plots
        start, end    : first and last day (valid_start date, UTC)
        hazards       : hazards to load
        report_filter : 'none' (all reports) or 'spc' (SPC's space/time filter)
        radius_km     : footprint radius (40 for probabilities)
        obs_threshold : 'any', 'sig' or a threshold value (see obs_threshold_value)
        common        : keep only the days, per hazard, that every product has
        verbose       : print the days kept and dropped

    Returns
        {name: {hazard: DataFrame}}: one row per segment with day, prob, mean_prob, mean_prob2,
        cig, sig, cwa, area_km2, intersect_area_km2 (0 where no report footprint touches it),
        plus the forecast key columns. The settings are kept in data["_settings"].
    """
    seg_cols = SEG_KEY + ["seg", "prob", "mean_prob", "mean_prob2", "cig", "sig", "cwa", "area_km2"]
    ia_cols = SEG_KEY + ["seg", "report_filter", "obs_radius_km", "obs_threshold", "intersect_area_km2"]
    raw = {}
    for name, spec in products.items():
        kw = dict(lead=spec.get("lead", "day1"), source=spec.get("source"))
        sg = read_table(root, "fcst_segments", spec["product"], spec["cycle"], start, end, columns=seg_cols, **kw)
        ia = read_table(root, "intersect_areas", spec["product"], spec["cycle"], start, end, columns=ia_cols, **kw)
        ia = ia[(ia.report_filter == report_filter) & (ia.obs_radius_km == radius_km)]
        sg = sg[sg.hazard.isin(hazards)]
        # one forecast per day and hazard: keep the latest issue if a day has more than one
        n_issue = sg.groupby(["hazard", "day"]).issue_time.nunique()
        if (n_issue > 1).any():
            last = sg.groupby(["hazard", "day"]).issue_time.transform("max")
            if verbose:
                print(f"{name}: {(n_issue > 1).sum()} day(s) with more than one issue; keeping the latest")
            sg = sg[sg.issue_time == last]
        raw[name] = (sg, ia)

    data = {name: {} for name in products}
    if verbose:
        print(f"{start} to {end}; reports: filter {report_filter}, {radius_km} km, threshold {obs_threshold}")
    for haz in hazards:
        days = {name: set(sg.loc[sg.hazard == haz, "day"]) for name, (sg, _) in raw.items()}
        keep = set.intersection(*days.values()) if common else set.union(*days.values())
        if verbose:
            dropped = ", ".join(f"{n} {len(d - keep)}" for n, d in days.items())
            print(f"  {HAZ_NAMES.get(haz, haz)}: {len(keep):,d} {'common ' if common else ''}days; dropped: {dropped}")
        thr = obs_threshold_value(haz, obs_threshold)
        keep = list(keep)
        for name, (sg, ia) in raw.items():
            s = sg[(sg.hazard == haz) & sg.day.isin(keep)]
            o = ia[(ia.hazard == haz) & ia.day.isin(keep) & np.isclose(ia.obs_threshold.astype(float), float(thr))]
            s = s.merge(o[SEG_KEY + ["seg", "intersect_area_km2"]], on=SEG_KEY + ["seg"], how="left")
            data[name][haz] = s.fillna({"intersect_area_km2": 0.0})
    data["_settings"] = dict(start=str(start), end=str(end), report_filter=report_filter, radius_km=radius_km,
                             obs_threshold=obs_threshold, common=common, products=dict(products))
    return data


def names(data):
    """Product names in a load() result, in order."""
    return [k for k in data if not k.startswith("_")]


def subset(data, months=None, start=None, end=None):
    """The same cases restricted to some months (e.g. [3, 4, 5, 6]) and/or a date range."""
    out = {}
    for name in names(data):
        out[name] = {}
        for haz, t in data[name].items():
            keep = np.ones(len(t), bool)
            if months:
                keep &= t.day.dt.month.isin(months).to_numpy()
            if start is not None:
                keep &= (t.day >= pd.Timestamp(start, tz="UTC")).to_numpy()
            if end is not None:
                keep &= (t.day <= pd.Timestamp(end, tz="UTC")).to_numpy()
            out[name][haz] = t[keep]
    out["_settings"] = dict(data.get("_settings", {}), months=months, sub_start=start, sub_end=end)
    return out


# ---------------------------------------------------------------- scores

def div(a, b):
    """a / b, or NaN where b is not positive."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(b > 0, a / np.where(b > 0, b, 1), np.nan)


def level_table(t, by=None):
    """
    One row per forecast probability level (one band: the area where the forecast EQUALS that
    level, e.g. 0.02 = inside the 2% contour but outside the 5% contour).

    Columns: (by), prob, fcst_area_km2, intersect_area_km2, obs_freq, mean_p (area-weighted band
    mean probability), mean_p2 (band mean of p^2), days (days the level covers any area).
    """
    t = t[t.prob.notna()]
    p1 = t.mean_prob.fillna(t.prob)
    p2 = t.mean_prob2.fillna(t.prob ** 2)
    keys = (by or []) + ["prob"]
    w = t.assign(_p1a=p1 * t.area_km2, _p2a=p2 * t.area_km2)
    g = w.groupby(keys)[["area_km2", "intersect_area_km2", "_p1a", "_p2a"]].sum()
    g["days"] = w[w.area_km2 > 0].groupby(keys).day.nunique()
    g = g.reset_index().rename(columns={"area_km2": "fcst_area_km2"})
    g["mean_p"] = div(g._p1a, g.fcst_area_km2)
    g["mean_p2"] = div(g._p2a, g.fcst_area_km2)
    g["obs_freq"] = div(g.intersect_area_km2, g.fcst_area_km2)
    g["days"] = g.days.fillna(0).astype(int)
    return g.drop(columns=["_p1a", "_p2a"])[keys + ["mean_p", "mean_p2", "fcst_area_km2", "intersect_area_km2",
                                                   "obs_freq", "days"]]


def prob_scores(lt):
    """
    Brier score and its decomposition, BSS and ROC area from a level table.

    BS is exact for gridded products: within a band, sum of (p - x)^2 = A E[p^2] - 2 H E[p] + H,
    with A the band area and H the part inside the footprint. The decomposition is by band:
        BS = REL - RES + UNC + WBV
    where WBV (within-band variance, area-weighted E[p^2] - E[p]^2) is 0 for outlooks under the
    step reading. ROC: one forecast threshold at each level, from the highest down.
    Returns a pd.Series.
    """
    A = lt.fcst_area_km2.to_numpy(float)
    H = lt.intersect_area_km2.to_numpy(float)
    m1, m2 = lt.mean_p.to_numpy(float), lt.mean_p2.to_numpy(float)
    T, O = A.sum(), H.sum()
    obar = O / T
    ok = A > 0
    bs = (A * m2 - 2 * H * m1 + H)[ok].sum() / T
    ok_k = div(H, A)
    rel = np.nansum(A * (m1 - ok_k) ** 2) / T
    res = np.nansum(A * (ok_k - obar) ** 2) / T
    wbv = np.nansum(A * (m2 - m1 ** 2)) / T
    unc = obar * (1 - obar)
    order = np.argsort(-lt.prob.to_numpy(float))
    pod = np.r_[0, np.cumsum(H[order]) / O] if O > 0 else np.full(len(A) + 1, np.nan)
    pofd = np.r_[0, np.cumsum((A - H)[order]) / (T - O)]
    auc = np.sum(np.diff(pofd) * (pod[1:] + pod[:-1]) / 2)
    return pd.Series(dict(BS=bs, BSS=float(div(unc - bs, unc)), REL=rel, RES=res, UNC=unc, WBV=wbv,
                          obs_freq=obar, mean_fcst=(A * m1).sum() / T, AUC=auc, total_area_km2=T))


def contingency(lt):
    """
    2x2 table and scores at each forecast threshold ("yes" = prob >= fcst_ge), lowest first.
    The lowest threshold (0) is the all-yes row: POD = POFD = 1, SR = CSI = base rate.
    """
    T, O = lt.fcst_area_km2.sum(), lt.intersect_area_km2.sum()
    rows = []
    for p in sorted(lt.prob.unique()):
        yes = lt.prob >= p
        F = lt.fcst_area_km2[yes].sum()
        hits = lt.intersect_area_km2[yes].sum()
        fa, miss = F - hits, O - hits
        cn = T - F - O + hits
        expected = (F * O + (T - F) * (T - O)) / T
        rows.append(dict(fcst_ge=p, xbar=O / T, fcst_area_km2=F, obs_area_km2=O, hits=hits, false_alarms=fa,
                         misses=miss, correct_nulls=cn, POD=float(div(hits, O)), FAR=float(div(fa, F)),
                         SR=float(div(hits, F)), CSI=float(div(hits, F + O - hits)), bias=float(div(F, O)),
                         POFD=float(div(fa, T - O)), HSS=float(div(hits + cn - expected, T - expected))))
    return pd.DataFrame(rows)


def boot_ratio(t, num, den, keys, n_boot=1000, ci=90, seed=0):
    """
    Interval for sum(num) / sum(den) in each group of keys, resampling whole days with replacement
    (the same resamples for every group). ci=90 gives the 5th and 95th percentiles.
    Returns a DataFrame indexed by the group keys, columns lo, hi.
    """
    rng = np.random.default_rng(seed)
    days = pd.DatetimeIndex(np.sort(t.day.unique()))
    nd = len(days)
    W = rng.multinomial(nd, np.full(nd, 1 / nd), size=n_boot) if nd else np.zeros((n_boot, 0))
    q = [(100 - ci) / 2, 100 - (100 - ci) / 2]
    out = {}
    for key, d in t.groupby(keys):
        dd = d.groupby("day")[[num, den]].sum()
        x, y = np.zeros(nd), np.zeros(nd)
        idx = days.get_indexer(dd.index)
        x[idx], y[idx] = dd[num].to_numpy(), dd[den].to_numpy()
        with np.errstate(invalid="ignore", divide="ignore"):
            r = (W @ x) / (W @ y)
        out[key] = np.nanpercentile(r, q) if np.isfinite(r).any() else [np.nan, np.nan]
    res = pd.DataFrame(out, index=["lo", "hi"]).T
    res.index.names = keys
    return res


def reliability(t, n_boot=1000, ci=90, seed=0):
    """level_table(t) with the bootstrap interval of the observed frequency (columns lo, hi)."""
    lt = level_table(t)
    b = boot_ratio(t[t.prob.notna()], "intersect_area_km2", "area_km2", ["prob"], n_boot, ci, seed)
    return lt.merge(b.reset_index(), on="prob", how="left")


def reliability_table(data, n_boot=1000, ci=90, seed=0):
    """reliability() for every product and hazard, one long table (columns product, hazard, ...)."""
    rows = [reliability(t, n_boot, ci, seed).assign(product=name, hazard=haz)
            for name in names(data) for haz, t in data[name].items()]
    out = pd.concat(rows, ignore_index=True)
    return out[["product", "hazard"] + [c for c in out.columns if c not in ("product", "hazard")]]


def score_table(data):
    """prob_scores for every product and hazard, plus the number of days (one row each)."""
    rows = []
    for name in names(data):
        for haz, t in data[name].items():
            rows.append(dict(product=name, hazard=haz, days=t.day.nunique(), **prob_scores(level_table(t))))
    return pd.DataFrame(rows)
