#!/usr/bin/env python3
"""
Convert SPC experimental CIG outlooks (NAWIPS VGF files) to GeoJSON.

In 2025, SPC forecasters drew experimental Day 1 outlooks with CIG levels, saved as VGF files, e.g.
    /NAWIPS/archive/OUTLOOK/2025/CondInt/vgf/torn_condint.20250519062606.1200Z.vgf
    (hazard, issue time 2025-05-19 06:26:06 UTC, cycle 1200Z)

Each file is written as a GeoJSON file in the same form as SPC's production outlook files, so that
do_verf_outlooks_tidy.ipynb reads them unchanged: set its OUTLOOK_ROOT to OUT_ROOT below.

    {OUT_ROOT}/{year}/geojson/{hazard}_day1_{HHMM}_{issue time}.nolyr.geojson

one feature per polygon, with LABEL ('0.02', ..., 'CIG1', 'CIG2'), VALID, EXPIRE and ISSUE (YYYYmmddHHMM, UTC).

How a VGF file is read (with gempakio):
  - each probability contour is a line grouped with a text label ("2%", "5%", ...);
    the line and its label share a group_number
  - each CIG area is a filled line; its fill pattern gives the CIG level (CIG_FILL below)
  - a closed line is the polygon itself
  - an open line (one that runs off the edge of the map) is closed against the US outline: the line
    cuts the outline in two, and the risk area is the part to the RIGHT of the line, following the
    direction it was drawn. This matched SPC's production polygons exactly in every case checked
    (15 Mar 2025 tornado 1300 and 1630, 19 May 2025 hail 1200, 17 Jul 2025 wind 1630).
    If an end of the line stops just short of the border (inside the outline), it is first extended
    straight out along its last segment, by up to EXTEND_DEG, as SPC's software does: on 25 Jul 2025
    (hail 1200) the result matched the production polygon.
  - anything else (an unlabeled line, an unknown fill pattern, an open line that still does not
    cut the US outline) is skipped and listed as a warning, never guessed

Needs: python 3 with pandas, numpy, shapely 2.x and gempakio (pip install gempakio). No Jupyter or geopandas needed.
Run:   python3 condint_to_geojson.py
Writes a summary table, condint_conversion.csv, in OUT_ROOT.
"""
import os, glob, json
import numpy as np
import pandas as pd
import shapely
from shapely.ops import split
from gempakio import VectorGraphicFile

# ---------------------------------- settings ----------------------------------
VGF_DIR  = '/NAWIPS/archive/OUTLOOK/2025/CondInt/vgf'
USA_FILE = os.path.expanduser('~/datasets/usa_outline.geojson')    # the same outline do_verf_outlooks_tidy uses
OUT_ROOT = os.path.expanduser('~/datasets/condint_geojson')     # becomes OUTLOOK_ROOT in do_verf_outlooks_tidy

HAZARDS  = ['torn', 'wind', 'hail']       # file names start with {hazard}_condint
CIG_FILL = {3: 1, 7: 2, 8: 3}             # VGF fill pattern -> CIG level. INFERRED, not documented: in every file
                                          # checked, fill 7 lies inside fill 3 and fill 8 inside fill 7 (15 Mar 2025
                                          # tornado). Confirm with Chris.
EXTEND_DEG = 0.5                          # an open line that ends inside the US outline, within about this
                                          # distance (degrees) of the border, is extended straight out to reach it
# ------------------------------------------------------------------------------


with open(USA_FILE) as f:
    DOMAIN = shapely.make_valid(shapely.union_all([shapely.geometry.shape(ft['geometry']) for ft in json.load(f)['features']]))


def close_open_line(lon, lat):
    """
    Close an open line against the US outline: the part of DOMAIN to the right of the line,
    following the direction it was drawn.

    Returns
        polygon, or None if the line does not cut the outline into pieces
    """
    pts = [(x, y) for x, y in zip(lon, lat)]
    # an end that stops just short of the border (inside the outline) is extended straight out,
    # along its last segment, by up to EXTEND_DEG, so the line cuts the outline
    for end, nxt, pos in [(0, 1, 0), (-1, -2, len(pts))]:
        x0, y0 = pts[end]
        if DOMAIN.contains(shapely.Point(x0, y0)):
            x1, y1 = pts[nxt]
            d = np.hypot(x0 - x1, y0 - y1)
            pts.insert(pos, (x0 + EXTEND_DEG * (x0 - x1) / d, y0 + EXTEND_DEG * (y0 - y1) / d))
    line = shapely.LineString(pts)
    pieces = list(split(DOMAIN, line).geoms)
    if len(pieces) < 2:
        return None
    inside = line.intersection(DOMAIN)                       # the stretches of the line over land
    stretches = list(getattr(inside, 'geoms', [inside]))
    right = set()
    for part in stretches:
        if part.geom_type != 'LineString' or part.length == 0:
            continue
        a = part.interpolate(0.5 * part.length - 0.005)      # direction of the line at its middle
        b = part.interpolate(0.5 * part.length + 0.005)
        tx, ty = b.x - a.x, b.y - a.y
        norm = np.hypot(tx, ty)
        m = part.interpolate(0.5, normalized=True)
        test = shapely.Point(m.x + 0.02 * ty / norm, m.y - 0.02 * tx / norm)   # a point just to the right
        for i, piece in enumerate(pieces):
            if piece.contains(test):
                right.add(i)
    if not right:
        return None
    return shapely.union_all([pieces[i] for i in right])


def read_vgf(path):
    """
    Read the probability and CIG polygons from one VGF outlook file.

    Returns
        polys    : list of (label, polygon) with label like '0.02' or 'CIG1' (polygon in lon/lat)
        warnings : list of str, one for each element that was skipped
        n_open   : number of open lines (closed against the US outline, or skipped)
    """
    vgf = VectorGraphicFile(path)
    texts = {}                                    # group number -> label text, e.g. 6 -> '2%'
    lines = []
    for e in vgf.elements:
        kind = type(e).__name__
        if kind == 'SpecialTextElement':
            texts[e.group_number] = e.text.strip()
        elif kind == 'SpecialLineElement':
            lines.append(e)

    polys, warnings = [], []
    for e in lines:
        if e.closed:
            poly = shapely.make_valid(shapely.Polygon(list(zip(e.lon, e.lat))))
        else:
            poly = close_open_line(e.lon, e.lat)
            if poly is None:
                warnings.append(f'open line that does not cross the US outline (group {e.group_number}), skipped')
                continue
        if e.filled:                                          # a CIG area
            if e.filled in CIG_FILL:
                polys.append((f'CIG{CIG_FILL[e.filled]}', poly))
            else:
                warnings.append(f'unknown fill pattern {e.filled} (group {e.group_number}), skipped')
            continue
        text = texts.get(e.group_number, '')                   # a probability line: label from its group
        if text.endswith('%'):
            polys.append((f'{float(text[:-1]) / 100:.2f}', poly))
        else:
            warnings.append(f'line without a % label (group {e.group_number}, text {text!r}), skipped')
    n_open = sum(not e.closed for e in lines)
    return polys, warnings, n_open


def valid_expire(issue, hhmm):
    """Valid time = cycle time on the issue date; expire = the next 12Z after that."""
    valid = issue.normalize() + pd.Timedelta(hours=int(hhmm[:2]), minutes=int(hhmm[2:]))
    expire = valid.normalize() + pd.Timedelta(hours=12)
    if expire <= valid:
        expire = expire + pd.Timedelta(days=1)
    return valid, expire


rows = []
for haz in HAZARDS:
    for path in sorted(glob.glob(f'{VGF_DIR}/{haz}_condint.*.vgf')):
        name = os.path.basename(path)
        stamp, cycle = name.split('.')[1], name.split('.')[2]              # '20250519062606', '1200Z'
        issue = pd.to_datetime(stamp, format='%Y%m%d%H%M%S')
        hhmm = cycle.rstrip('Z')
        valid, expire = valid_expire(issue, hhmm)

        polys, warnings, n_open = read_vgf(path)
        features = []
        for label, poly in polys:
            features.append({'type': 'Feature',
                             'properties': {'LABEL': label, 'VALID': f'{valid:%Y%m%d%H%M}',
                                            'EXPIRE': f'{expire:%Y%m%d%H%M}', 'ISSUE': f'{issue:%Y%m%d%H%M}',
                                            'SOURCE': name},
                             'geometry': shapely.geometry.mapping(poly)})

        out_dir = f'{OUT_ROOT}/{issue.year}/geojson'
        os.makedirs(out_dir, exist_ok=True)
        out = f'{out_dir}/{haz}_day1_{hhmm}_{stamp}.nolyr.geojson'
        with open(out, 'w') as f:
            json.dump({'type': 'FeatureCollection', 'features': features}, f)

        labels = [label for label, _ in polys]
        rows.append(dict(file=name, hazard=haz, cycle=hhmm, issue=issue, n_open=n_open,
                         n_prob=sum(not l.startswith('CIG') for l in labels),
                         n_cig=sum(l.startswith('CIG') for l in labels),
                         labels=' '.join(labels), warnings='; '.join(warnings)))

if not rows:
    raise SystemExit(f'no files matching {{hazard}}_condint.*.vgf in {VGF_DIR}')

converted = pd.DataFrame(rows)
os.makedirs(OUT_ROOT, exist_ok=True)
converted.to_csv(f'{OUT_ROOT}/condint_conversion.csv', index=False)
print(f'{len(converted)} files converted to {OUT_ROOT}')
print(converted.groupby(['hazard', 'cycle']).size().unstack(fill_value=0))
warned = converted[converted.warnings != '']
if len(warned):
    print(f'\n{len(warned)} files with warnings:')
    print(warned[['file', 'warnings']].to_string(index=False))
else:
    print('no warnings')
print(f'summary table: {OUT_ROOT}/condint_conversion.csv')
