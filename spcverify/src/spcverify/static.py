"""
Fixed inputs: the CWA file, which also defines the verification domain.

The CWA file is prepared once (prepare_cwa) from the NWS shapefile: offices outside CONUS
dropped, the polygons simplified together as a coverage at 1 km (shared borders stay shared),
islands and other parts under 10 km2 dropped, any small overlaps removed, stored in EPSG:5070 as
GeoParquet.  The verification domain is the union of these CWAs: coastal water, the Great Lakes
and land beyond the borders are outside it, so every piece of the domain belongs to a CWA.
"""
import geopandas as gpd
import numpy as np
import shapely

from . import geom

DROP_CWAS = ["AFC", "AFG", "AJK", "HFO", "GUM", "PPG", "PQE", "PQW", "SJU"]


def load_cwa(cwa_path):
    """The prepared CWA file (GeoDataFrame: cwa, region, geometry in EPSG:5070)."""
    return gpd.read_parquet(cwa_path)


def load_domain(cwa_path, grid=1.0):
    """Verification domain: the union of the CWAs (one polygon or multipolygon, equal-area CRS)."""
    return geom.union(list(load_cwa(cwa_path).geometry), grid)


def prepare_cwa(shapefile, out_path, simplify_m=1000.0, min_part_km2=10.0, drop=DROP_CWAS,
                crs_eq="EPSG:5070", grid=1.0):
    """
    Write the standard CWA file: columns cwa, region, geometry (crs_eq), non-overlapping.
    Borders are simplified together (shared borders stay shared); islands and other parts smaller
    than min_part_km2 are left out (they are then outside the domain).
    """
    c = gpd.read_file(shapefile).to_crs(crs_eq)
    c = c[~c.CWA.isin(drop)].dissolve(by="CWA", as_index=False, aggfunc="first")
    g = shapely.coverage_simplify(shapely.make_valid(c.geometry.values), simplify_m)
    g = [geom.union([p for p in shapely.get_parts(geom.clean(x, grid)) if p.area >= min_part_km2 * 1e6], grid)
         for x in g]
    tree = shapely.STRtree(g)
    done = []
    for i, gi in enumerate(g):                       # remove overlaps with earlier neighbours
        prev = [done[j] for j in tree.query(gi, predicate="intersects") if j < i]
        done.append(geom.overlay(shapely.difference, gi, geom.union(prev, grid), grid) if prev else gi)
    out = gpd.GeoDataFrame({"cwa": c.CWA.values, "region": c.REGION.values}, geometry=done, crs=crs_eq)
    out.to_parquet(out_path, index=False)
    return out


def _subdivide(g, max_vertices=1000, tile_m=200e3):
    """Polygon parts of g, large parts cut by a square grid so no part has many vertices."""
    out = []
    for p in shapely.get_parts(g):
        if shapely.get_num_coordinates(p) <= max_vertices:
            out.append(p)
            continue
        x0, y0, x1, y1 = p.bounds
        xs = np.arange(np.floor(x0 / tile_m) * tile_m, x1, tile_m)
        ys = np.arange(np.floor(y0 / tile_m) * tile_m, y1, tile_m)
        tiles = [shapely.box(x, y, x + tile_m, y + tile_m) for x in xs for y in ys]
        for piece in shapely.intersection(p, np.array(tiles)):
            out.extend(q for q in shapely.get_parts(geom.polygonal(piece)) if q.area > 0)
    return out


def cwa_partition(cwa_path):
    """
    The CWAs as one row per polygon part, large parts cut into 200 km tiles so that no part has
    many vertices (a CWA has several rows; group by cwa).  The rows tile the domain exactly.
    The spatial index over small parts keeps every intersection local, which is what makes the
    verify step fast.
    """
    c = load_cwa(cwa_path)
    rows = [(name, region, p) for name, region, g in zip(c.cwa, c.region, c.geometry) for p in _subdivide(g)]
    out = gpd.GeoDataFrame(rows, columns=["cwa", "region", "geometry"], crs=c.crs)
    return out[out.geometry.area > 0].reset_index(drop=True)
