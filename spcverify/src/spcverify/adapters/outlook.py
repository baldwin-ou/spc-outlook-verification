"""
SPC convective outlook adapter: NAWIPS .nolyr.geojson files -> fcst_polygons rows.

Rules (see the design doc, "Reading the outlook files" and "Decisions"):
  1. Probabilities come from the hazard file (torn/wind/hail, or prob for any severe);
     significant areas (SIGN or CIG) come from the partner file (sig*/cig*) when it exists,
     so they are never counted twice.  If the partner file is missing, those in the main
     file are used and the settings say so.
  2. Features are identified by LABEL, never DN.
  3. Placeholders (LABEL '' with DN 0, or 'Predictability Too Low') mark "nothing drawn":
     the forecast is written as one status row with empty geometry.  Everything outside
     the drawn contours is 0% (decision for Days 4-8, applied to all leads).
  4. Times come from inside the file (VALID, EXPIRE, ISSUE, UTC); the canonical cycle is
     derived from the lead and the file label or issue hour.  A file with no features at all
     (seen on no-risk days in early 2020) carries no properties, so its times come from the
     file name (times_from_name) and settings record times_from = "file_name".
  5. Bands: "at or above L" is the union of every polygon with level >= L; the band for L
     is that minus the area at or above the next level.  Bands are not clipped to a domain
     (the verify step clips).
  6. Hatched SIGN is stored as a probability band: 10% (and up) chance of significant severe
     (layer prob, sig 1).  CIG levels are layer cig.  Categorical levels are layer cat.
"""
import glob
import json
import os
import re

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from .. import geom
from ..schema import COLUMNS, check

ADAPTER = "outlook"
ADAPTER_VERSION = "0.1.1"

NAME_RE = re.compile(
    r"^(?P<field>[a-z]+)_(?P<lead>day[1-8])(?:_(?P<label>\d{4}))?_(?P<issued>\d{14})\.nolyr\.geojson$")

HAZARD_OF = {"torn": "torn", "wind": "wind", "hail": "hail", "prob": "any", "cat": "any"}
PARTNERS = {"torn": "torn", "wind": "wind", "hail": "hail", "prob": "prob"}   # sig<x>, cig<x>
CAT_LEVELS = {"TSTM": 1, "MRGL": 2, "SLGT": 3, "ENH": 4, "MDT": 5, "HIGH": 6}
PLACEHOLDER_LABELS = {"PREDICTABILITY TOO LOW"}


def parse_name(path):
    """field, lead, label (or None), issued (pd.Timestamp UTC) from a NAWIPS outlook file name."""
    m = NAME_RE.match(os.path.basename(path))
    if m is None:
        raise ValueError(f"not an outlook file name: {path}")
    d = m.groupdict()
    d["issued"] = pd.Timestamp(d["issued"], tz="UTC")
    return d


def canonical_cycle(lead, label, issued):
    """
    Cycle name that does not shift with daylight saving time.
      day1: the file label (0100, 1200, 1300, 1630, 2000)
      day2: 0600 (labelled 0600 or 0700) or 1730
      day3: 0730 (labelled 0730 or 0830) or 1930
      day4-8: 1000 or 2130, from the issue hour (older files carry no label)
    """
    if lead == "day1":
        return label
    if lead == "day2":
        return "0600" if label in ("0600", "0700") else label
    if lead == "day3":
        return "0730" if label in ("0730", "0830") else label
    return "1000" if issued.hour < 15 else "2130"


def times_from_name(name):
    """
    valid_start, valid_end, issue_time (UTC) for a file with no features, from its name alone.
      day1: valid from the cycle time on the issue date to 12Z the next day
            (0100: 01Z to 12Z on the issue date)
      dayN (N >= 2): 12Z on issue date + N-1 days, to 12Z one day later
    Used only when the file and its partners carry no VALID/EXPIRE/ISSUE.
    """
    issued = name["issued"]
    day = issued.normalize()
    n = int(name["lead"][3:])
    if n == 1:
        cyc = name["label"]
        start = day + pd.Timedelta(hours=int(cyc[:2]), minutes=int(cyc[2:]))
        end = day + pd.Timedelta(hours=12) if cyc == "0100" else day + pd.Timedelta(days=1, hours=12)
    else:
        start = day + pd.Timedelta(days=n - 1, hours=12)
        end = start + pd.Timedelta(days=1)
    return start, end, issued


def fix_backwards(valid_start, valid_end):
    """
    A few archived day1 files carry a VALID one day too late, so the window ends before it starts
    (e.g. issued 2024-03-11 19:45Z, VALID 2024-03-12 20:00Z, EXPIRE 2024-03-12 12:00Z).  Move
    valid_start back by whole days until it is before valid_end.  Returns (valid_start, days moved).
    """
    days = 0
    while valid_start >= valid_end:
        valid_start -= pd.Timedelta(days=1)
        days += 1
    return valid_start, days


def partner_path(path, kind):
    """Path of the sig* or cig* file issued with this hazard file (same lead, label and issue time), or None."""
    d = parse_name(path)
    if d["field"] not in PARTNERS:
        return None
    base = os.path.basename(path).replace(d["field"] + "_", kind + PARTNERS[d["field"]] + "_", 1)
    p = os.path.join(os.path.dirname(path), base)
    return p if os.path.exists(p) else None


def _read(path, crs_eq):
    """Features of a file as (GeoDataFrame in crs_eq, LABEL strings upper-cased); empty file -> empty frame."""
    g = gpd.read_file(path)
    if g.crs is None:
        g = g.set_crs(4326)
    g = g.to_crs(crs_eq)
    labels = g["LABEL"].fillna("").astype(str).str.strip().str.upper() if "LABEL" in g else pd.Series([], dtype=str)
    return g, labels


def _times(g):
    """valid_start, valid_end, issue_time (UTC) from VALID, EXPIRE, ISSUE in the file (None if absent)."""
    if len(g) == 0 or "VALID" not in g:
        return None
    t = lambda c: pd.to_datetime(str(g[c].iloc[0]), format="%Y%m%d%H%M").tz_localize("UTC")
    return t("VALID"), t("EXPIRE"), t("ISSUE")


def _bands(polys, grid):
    """{level: [polygons]} -> {level: band polygon}, band = (>= level) minus (>= next level)."""
    levels = sorted(polys)
    ge = {L: geom.union([p for k, ps in polys.items() if k >= L for p in ps], grid) for L in levels}
    out = {}
    for i, L in enumerate(levels):
        above = ge[levels[i + 1]] if i + 1 < len(levels) else shapely.Polygon()
        b = geom.overlay(shapely.difference, ge[L], above, grid)
        if not b.is_empty:
            out[L] = b
    return out


def read_outlook(path, cfg):
    """
    Convert one outlook (a hazard, prob or cat file plus its partner sig/cig file) to fcst_polygons rows.

    Inputs
        path : str    path of a torn/wind/hail/prob/cat .nolyr.geojson file (not a sig*/cig* file)
        cfg  : dict   settings from spcverify.config.load()

    Returns
        GeoDataFrame in the fcst_polygons schema (EPSG:4326)
    """
    crs_eq, grid = cfg["geometry"]["crs_eq"], cfg["geometry"]["grid_m"]
    name = parse_name(path)
    field, lead = name["field"], name["lead"]
    if field not in HAZARD_OF:
        raise ValueError(f"{path}: convert the hazard/prob/cat file; sig*/cig* files are read as partners")

    g, labels = _read(path, crs_eq)
    times = _times(g)

    # partner files for significant areas
    partners = {k: partner_path(path, k) for k in ("sig", "cig")}
    use_main_sig = field != "cat" and not any(partners.values())
    sig_polys, cig_polys, sig_files = [], {}, []
    for kind, p in partners.items():
        if p is None:
            continue
        sig_files.append(os.path.basename(p))
        pg, pl = _read(p, crs_eq)
        times = times or _times(pg)
        for geo, lab in zip(pg.geometry, pl):
            if geo is None or geo.is_empty:
                continue
            if lab == "SIGN":
                sig_polys.append(geom.clean(geo, grid))
            elif lab.startswith("CIG"):
                cig_polys.setdefault(int(lab[3:]), []).append(geom.clean(geo, grid))

    prob_polys, cat_polys, placeholders, unknown = {}, {}, set(), []
    for geo, lab, dn in zip(g.geometry, labels, g["DN"] if "DN" in g else [None] * len(g)):
        if lab in PLACEHOLDER_LABELS:
            placeholders.add("predictability_too_low")
            continue
        if lab == "":
            placeholders.add("no_area")
            continue
        if geo is None or geo.is_empty:
            continue
        if lab == "SIGN" or lab.startswith("CIG"):
            if use_main_sig:
                if lab == "SIGN":
                    sig_polys.append(geom.clean(geo, grid))
                else:
                    cig_polys.setdefault(int(lab[3:]), []).append(geom.clean(geo, grid))
            continue
        if field == "cat":
            if lab in CAT_LEVELS:
                cat_polys.setdefault(CAT_LEVELS[lab], []).append(geom.clean(geo, grid))
            else:
                unknown.append(lab)
            continue
        try:
            prob_polys.setdefault(round(float(lab), 4), []).append(geom.clean(geo, grid))
        except ValueError:
            unknown.append(lab)

    times_from = "file"
    if times is None:                 # empty file (no features, so no properties): use the name
        times, times_from = times_from_name(name), "file_name"
    valid_start, valid_end, issue_time = times
    valid_start, moved = fix_backwards(valid_start, valid_end)

    settings = dict(partner_files=sig_files, sig_from_main_file=use_main_sig,
                    unknown_labels=sorted(set(unknown)), placeholders=sorted(placeholders),
                    times_from=times_from, valid_start_moved_days=moved)
    common = dict(product="spc_outlook", version="nawips_geojson", source="spc", field=field,
                  hazard=HAZARD_OF[field], lead=lead,
                  cycle=canonical_cycle(lead, name["label"], name["issued"]), cycle_label=name["label"],
                  issue_time=issue_time, valid_start=valid_start, valid_end=valid_end,
                  n_cells=np.nan, adapter=ADAPTER, adapter_version=ADAPTER_VERSION,
                  settings=json.dumps(settings), source_file=os.path.basename(path))

    rows = []

    def add(layer, sig, bands, levels_all, label_fn):
        for L, b in bands.items():
            higher = [k for k in levels_all if k > L]
            m = geom.moments(b)
            r = dict(common, layer=layer, sig=sig, level=float(L),
                     next_level=float(min(higher)) if higher else np.nan,
                     label=label_fn(L), status="ok", geometry=b,
                     **dict(zip(geom.MOMENT_COLS, m)))
            if layer == "prob":       # step reading: every point in the band is at the band level
                r.update(mean_prob=float(L), mean_prob2=float(L) ** 2, mf_x=float(L) * m[1], mf_y=float(L) * m[2])
            else:
                r.update(mean_prob=np.nan, mean_prob2=np.nan, mf_x=np.nan, mf_y=np.nan)
            rows.append(r)

    pb = _bands(prob_polys, grid)
    add("prob", 0, pb, list(prob_polys), lambda L: f"{L * 100:g}")
    if sig_polys:
        add("prob", 1, {0.10: geom.union(sig_polys, grid)}, [0.10], lambda L: "SIGN")
    cb = _bands(cig_polys, grid)
    add("cig", 0, cb, list(cig_polys), lambda L: f"CIG{int(L)}")
    inv_cat = {v: k for k, v in CAT_LEVELS.items()}
    add("cat", 0, _bands(cat_polys, grid), list(cat_polys), lambda L: inv_cat[int(L)])

    if not rows:      # nothing drawn: one status row, so the forecast is on record
        status = "predictability_too_low" if "predictability_too_low" in placeholders else "no_area"
        rows.append(dict(common, layer="cat" if field == "cat" else "prob", sig=0, level=np.nan,
                         next_level=np.nan, label="", status=status, geometry=shapely.Polygon(),
                         **dict(zip(geom.MOMENT_COLS, np.zeros(6))),
                         mean_prob=np.nan, mean_prob2=np.nan, mf_x=np.nan, mf_y=np.nan))

    out = gpd.GeoDataFrame(rows, geometry="geometry", crs=crs_eq).to_crs(cfg["geometry"]["crs_out"])
    return check(out[COLUMNS])


def find_files(root, leads, cycles, start, end, fields=None):
    """
    Outlook files (hazard/prob/cat only) in the NAWIPS archive with issue date in [start, end],
    for the given leads and canonical cycles.  Reissues: only the latest file per field,
    lead, cycle and issue date is kept.

    Inputs
        root   : str   archive root with {year}/geojson subfolders
        leads  : list  e.g. ['day1']
        cycles : list  canonical cycles, e.g. ['1630'], or None for all
        start, end : str or Timestamp   issue dates (inclusive)
        fields : list or None   e.g. ['torn', 'wind', 'hail']; None = all hazard/prob/cat files
    """
    start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    keep = {}
    for year in range(start.year, end.year + 1):
        for lead in leads:
            for p in glob.glob(f"{root}/{year}/geojson/*_{lead}_*.nolyr.geojson"):
                try:
                    d = parse_name(p)
                except ValueError:
                    continue
                if d["field"] not in HAZARD_OF or (fields and d["field"] not in fields):
                    continue
                day = d["issued"].tz_localize(None).normalize()
                if not (start <= day <= end):
                    continue
                cyc = canonical_cycle(d["lead"], d["label"], d["issued"])
                if cycles and cyc not in cycles:
                    continue
                k = (d["field"], d["lead"], cyc, day)
                if k not in keep or d["issued"] > parse_name(keep[k])["issued"]:
                    keep[k] = p
    return sorted(keep.values())
