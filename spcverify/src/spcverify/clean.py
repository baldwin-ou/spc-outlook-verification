"""
Command line: remove forecasts whose valid window ends before it starts.

  python -m spcverify.clean backwards            # list what would be removed
  python -m spcverify.clean backwards --remove   # remove it

A few archived day1 outlook files carry a VALID one day too late (adapter versions before 0.1.1
took it as given).  Their rows sit under the wrong valid_start, so reconverting the file adds the
corrected forecast but leaves the wrong one.  This removes the wrong rows from fcst_polygons and
from every verify table; reconvert and reverify those dates afterwards.
"""
import argparse
import glob
import os

import geopandas as gpd
import pandas as pd

from . import config

SEG_KEY = ["product", "source", "field", "hazard", "lead", "cycle", "issue_time", "valid_start"]
FORECAST_TABLES = ["fcst_summary", "fcst_segments", "intersect_areas", "obs_reports"]


def _backwards(df):
    return pd.to_datetime(df.valid_end, utc=True) <= pd.to_datetime(df.valid_start, utc=True)


def _keys(df, cols):
    k = df[cols].copy()
    for c in ("issue_time", "valid_start"):
        k[c] = pd.to_datetime(k[c], utc=True).astype("int64")
    return k.astype(str).agg("|".join, axis=1)


def _rewrite(path, df, remove):
    if not remove:
        return
    tmp = path + ".tmp"
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def clean_backwards(root, remove=False):
    """
    Find (and with remove=True delete) rows of backwards forecasts.
    Returns a DataFrame with one row per backwards forecast found in fcst_polygons.
    """
    found = []
    for path in sorted(glob.glob(f"{root}/fcst_polygons/**/*.parquet", recursive=True)):
        g = gpd.read_parquet(path)
        bad = _backwards(g)
        if bad.any():
            cols = ["field", "lead", "cycle", "issue_time", "valid_start", "valid_end", "source_file"]
            found.append(g.loc[bad, cols].drop_duplicates())
            _rewrite(path, g[~bad], remove)

    n_rows = {}
    for path in sorted(glob.glob(f"{root}/tables/fcst_summary/**/*.parquet", recursive=True)):
        s = pd.read_parquet(path)
        bad = _backwards(s)
        if not bad.any():
            continue
        keys = set(_keys(s[bad], SEG_KEY))
        for table in FORECAST_TABLES:
            p = path.replace("/fcst_summary/", f"/{table}/")
            if not os.path.exists(p):
                continue
            t = pd.read_parquet(p)
            drop = _keys(t, SEG_KEY).isin(keys)
            n_rows[table] = n_rows.get(table, 0) + int(drop.sum())
            _rewrite(p, t[~drop], remove)
    for path in sorted(glob.glob(f"{root}/tables/obs_areas/**/*.parquet", recursive=True)):
        t = pd.read_parquet(path)
        drop = _backwards(t)
        if drop.any():
            n_rows["obs_areas"] = n_rows.get("obs_areas", 0) + int(drop.sum())
            _rewrite(path, t[~drop], remove)

    out = pd.concat(found, ignore_index=True) if found else pd.DataFrame()
    return out, n_rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["backwards"])
    ap.add_argument("--config", default="config.toml")
    ap.add_argument("--remove", action="store_true", help="remove the rows (default: only list them)")
    a = ap.parse_args(argv)
    root = config.load(a.config)["paths"]["dataset_root"]
    found, n_rows = clean_backwards(root, a.remove)
    print(f"{len(found)} backwards forecasts in fcst_polygons")
    if len(found):
        print(found.sort_values(["valid_start", "field"]).to_string(index=False))
        days = sorted(pd.to_datetime(found.issue_time, utc=True).dt.strftime("%Y-%m-%d").unique())
        print("issue dates to reconvert and reverify:", " ".join(days))
    print("rows in verify tables:", n_rows if n_rows else "none")
    print("removed." if a.remove else "nothing removed (add --remove to remove).")


if __name__ == "__main__":
    main()
