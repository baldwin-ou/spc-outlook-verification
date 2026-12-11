"""
Reading and writing the fcst_polygons GeoParquet dataset, and GeoJSON export.

Layout: {root}/fcst_polygons/product=<p>/source=<s>/year=<yyyy>/<yyyy-mm>.parquet,
one file per product, source and month of valid_start.  Writing a forecast that is already
in its month file replaces it (matched on schema.FORECAST_KEY), so reruns are safe.
"""
import glob
import os

import geopandas as gpd
import pandas as pd

from .schema import COLUMNS, FORECAST_KEY, check


def month_path(root, product, source, valid_start):
    t = pd.Timestamp(valid_start)
    return os.path.join(root, "fcst_polygons", f"product={product}", f"source={source}",
                        f"year={t.year}", f"{t:%Y-%m}.parquet")


def _key_frame(df):
    k = df[FORECAST_KEY].copy()
    for c in ("issue_time", "valid_start"):
        k[c] = pd.to_datetime(k[c], utc=True).astype("int64")
    return k.astype(str).agg("|".join, axis=1)


def write(gdf, root):
    """
    Add fcst_polygons rows to the dataset, replacing any earlier rows of the same forecasts.
    Returns the list of month files written.
    """
    gdf = check(gdf)
    written = []
    month = pd.to_datetime(gdf.valid_start, utc=True).dt.strftime("%Y-%m")
    for (prod, src, _), part in gdf.groupby([gdf["product"], gdf["source"], month]):
        path = month_path(root, prod, src, part.valid_start.iloc[0])
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if os.path.exists(path):
            old = gpd.read_parquet(path)
            old = old[~_key_frame(old).isin(set(_key_frame(part)))]
            part = pd.concat([old, part], ignore_index=True)
        part = gpd.GeoDataFrame(part, geometry="geometry", crs=gdf.crs)
        tmp = path + ".tmp"
        part[COLUMNS].to_parquet(tmp, index=False)
        os.replace(tmp, path)               # never leave a half-written file
        written.append(path)
    return written


def read(root, product=None, source=None, years=None, **equals):
    """
    Read fcst_polygons rows.  product/source/years pick partition folders; any other
    keyword (hazard='torn', lead='day1', cycle='1630', ...) filters rows by equality.
    """
    p = f"product={product}" if product else "product=*"
    s = f"source={source}" if source else "source=*"
    ys = [f"year={y}" for y in years] if years else ["year=*"]
    files = sorted(f for y in ys for f in glob.glob(os.path.join(root, "fcst_polygons", p, s, y, "*.parquet")))
    if not files:
        return gpd.GeoDataFrame(columns=COLUMNS, geometry="geometry", crs=4326)
    df = pd.concat([gpd.read_parquet(f) for f in files], ignore_index=True)
    for c, v in equals.items():
        df = df[df[c] == v]
    return gpd.GeoDataFrame(df, geometry="geometry", crs=4326).reset_index(drop=True)


def export_geojson(gdf, path):
    """Write rows (e.g. one forecast) as GeoJSON, with times as ISO text."""
    g = gdf.copy()
    for c in ("issue_time", "valid_start", "valid_end"):
        g[c] = pd.to_datetime(g[c], utc=True).dt.strftime("%Y-%m-%dT%H:%MZ")
    g.to_file(path, driver="GeoJSON")
    return path
