"""
Geometry helpers: clean overlays on a fixed grid, and area/spatial moments.

Spatial moments are integrals over an area, in km, in the equal-area projection:
    area_km2 = int dA      m_x = int x dA      m_y = int y dA
    m_xx = int x^2 dA      m_yy = int y^2 dA   m_xy = int x y dA
They add across non-overlapping pieces, so the centroid and equivalent ellipse of any
group of pieces come from summed columns (see ellipse()).
"""
import numpy as np
import shapely
from shapely.geometry.polygon import orient

MOMENT_COLS = ["area_km2", "m_x", "m_y", "m_xx", "m_yy", "m_xy"]


def polygonal(g, grid=1.0):
    """Keep only the polygon parts of a geometry (overlays can return lines or points too)."""
    if g is None:
        return shapely.Polygon()
    if g.is_empty or g.geom_type in ("Polygon", "MultiPolygon"):
        return g
    parts = [p for p in shapely.get_parts(g) if p.geom_type in ("Polygon", "MultiPolygon")]
    return shapely.union_all(parts, grid_size=grid) if parts else shapely.Polygon()


def clean(g, grid=1.0):
    """Repair a polygon read from a file: make valid, snap to the grid, keep polygon parts."""
    return polygonal(shapely.set_precision(shapely.make_valid(g), grid), grid)


def union(geoms, grid=1.0):
    """Union of a list of polygons on the grid (empty Polygon for an empty list)."""
    geoms = [g for g in geoms if g is not None and not g.is_empty]
    return polygonal(shapely.union_all(geoms, grid_size=grid), grid) if geoms else shapely.Polygon()


def overlay(fn, a, b, grid=1.0):
    """shapely.intersection or shapely.difference on the grid, keeping polygon parts."""
    return polygonal(fn(a, b, grid_size=grid), grid)


def _ring_moments(xy):
    """Signed area and moments of one closed ring (vertices without the repeated last point)."""
    x, y = xy[:, 0], xy[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    c = x * y1 - x1 * y
    return np.array([
        c.sum() / 2,
        ((x + x1) * c).sum() / 6,
        ((y + y1) * c).sum() / 6,
        ((x * x + x * x1 + x1 * x1) * c).sum() / 12,
        ((y * y + y * y1 + y1 * y1) * c).sum() / 12,
        ((x * y1 + 2 * x * y + 2 * x1 * y1 + x1 * y) * c).sum() / 24,
    ])


def moments(g, scale=1e-3):
    """
    Area and spatial moments of a (multi)polygon, exact for the polygon as given (Green's theorem).
    Coordinates are multiplied by `scale` first (1e-3: metres -> km).
    Returns an array in MOMENT_COLS order; zeros for an empty geometry.
    """
    m = np.zeros(6)
    if g is None or g.is_empty:
        return m
    for p in shapely.get_parts(g):
        if p.geom_type != "Polygon":
            continue
        p = orient(p, 1.0)       # exterior counter-clockwise, holes clockwise
        m += _ring_moments(np.asarray(p.exterior.coords)[:-1] * scale)
        for r in p.interiors:
            m += _ring_moments(np.asarray(r.coords)[:-1] * scale)
    return m


def ellipse(area_km2, m_x, m_y, m_xx, m_yy, m_xy):
    """
    Centroid and equivalent ellipse from summed moments.
    Returns dict: x, y (km), a, b (semi-axes, km), theta (degrees, long axis from +x),
    aspect (a/b), compactness (ellipse area / actual area).
    """
    xb, yb = m_x / area_km2, m_y / area_km2
    cov = np.array([[m_xx / area_km2 - xb * xb, m_xy / area_km2 - xb * yb],
                    [m_xy / area_km2 - xb * yb, m_yy / area_km2 - yb * yb]])
    lam, vec = np.linalg.eigh(cov)
    l2, l1 = np.maximum(lam, 0)
    a, b = 2 * np.sqrt(l1), 2 * np.sqrt(l2)
    theta = np.degrees(np.arctan2(vec[1, 1], vec[0, 1]))
    return dict(x=xb, y=yb, a=a, b=b, theta=theta,
                aspect=a / b if b > 0 else np.inf,
                compactness=np.pi * a * b / area_km2)
